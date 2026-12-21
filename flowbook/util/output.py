import io
import json
from pathlib import Path
import sys
import os
import textwrap
import time
import traceback
import datetime

from attr import dataclass
from flowbook.util.text import strip_ansi
import termcolor
import threading
import atexit
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple, TypedDict


Timing = TypedDict("Timing", {"key": str, "duration": float})
Timings = List[Timing]

try:
    import fcntl as _fcntl
except ImportError:  # Windows: no advisory locking; concurrent writers may still race
    _fcntl = None


def _merge_timings_into_file(path: str, timings: Timings) -> None:
    """Append ``timings`` to the JSON list in ``path`` (created if missing).

    Several processes (pytest-xdist workers, the two kernels of a compare run)
    may share one timings file, so the read-merge-write holds an exclusive
    lock on the file itself; unlocked, concurrent writers interleaved and left
    invalid JSON ("Extra data").

    Uses io.open, not builtins.open: inside a FlowBook kernel the VFS patches
    builtins.open, and the timings must reach the real filesystem rather than
    the overlay, without being recorded as a file write of the running cell.
    """
    try:
        f = io.open(path, "a+")
    except OSError as e:
        log(f"Warning: could not open timings file {path}: {e}")
        return
    with f:
        if _fcntl is not None:
            _fcntl.flock(f.fileno(), _fcntl.LOCK_EX)
        try:
            f.seek(0)
            text = f.read()
            merged: Timings = []
            if text.strip():
                try:
                    merged = json.loads(text)
                    log(f"Output timer data loaded from {path}")
                except json.JSONDecodeError as e:
                    log(f"Warning: could not load timings file {path}: {e}")
                    merged = []
            merged.extend(timings)
            f.seek(0)
            f.truncate()
            json.dump(merged, f, indent=2)
            f.flush()
            log(f"Output timer data saved to {path} ({len(timings)} new entries)")
        finally:
            if _fcntl is not None:
                _fcntl.flock(f.fileno(), _fcntl.LOCK_UN)


class Output:
    def __init__(self, *, timings_file: str | None = None):
        if timings_file is None:
            # Check environment variable first, then fall back to default
            timings_file = os.environ.get(
                "FLOWBOOK_TIMINGS_FILE", "flowbook-times.json"
            )
        self.pending = None
        self.contexts = []
        self.output_contexts = []
        # Don't store file reference - resolve lazily on each write
        self.file = None
        self.lock = threading.RLock()
        self.timings: Timings = []
        self.timings_file = timings_file
        self.quiet = 0
        self.stream = None  # None: sys.__stdout__ (see _get_output_file)
        self._timings_flushed = False  # Prevent double-write
        atexit.register(self._print_timings)

    def _get_output_file(self):
        """
        Get the output file handle.

        Returns the stream set with set_stream(), else sys.__stdout__ (the
        original stdout) so writes bypass any kernel-level sys.stdout
        replacement and reach the terminal that launched the Jupyter Server.
        Requires ipykernel's capture_fd_output to be disabled so fd 1 is not
        piped into IOPub (see the kernel __main__.py modules).
        """
        return self.stream if self.stream is not None else sys.__stdout__

    def set_stream(self, stream) -> None:
        """Send all output to ``stream`` (None restores sys.__stdout__).

        The MCP server uses stderr: over the stdio transport its stdout is
        the JSON-RPC channel, and any other line there is a protocol error.
        """
        self.stream = stream

    def set_timings_file(self, timings_file: str):
        self.timings_file = timings_file

    def _print_timings(self):
        # Prevent double-write (can be called explicitly from do_shutdown and by atexit)
        if self._timings_flushed:
            return
        self._timings_flushed = True

        if self.timings:
            _merge_timings_into_file(self.timings_file, self.timings)

    def add_timing(self, key: str, duration: float):
        with self.lock:
            self.timings.append(Timing(key=key, duration=duration))

    def timing_context(self, *, key: str | None = None, message: str | None = None):
        return self.TimedOutputContext(
            self, key, message, color="cyan", start="[", end="]"
        )

    class TimedOutputContext:
        def __init__(
            self,
            outer,
            key: str | None = None,
            message: str | None = None,
            color="cyan",
            start="",
            end="",
        ):
            self.outer = outer
            self.key = key
            if message is None:
                self.message = None
            else:
                self.message = termcolor.colored(message + "...", color)
            self.color = color
            self.start = termcolor.colored(start, color)
            self.end = termcolor.colored(end, color)

        def __enter__(self):
            with self.outer.lock:
                if self.outer.quiet > 0:
                    self.suppressed = True
                else:
                    self.suppressed = False
                    if self.message is not None:
                        self.outer.print_enter(
                            self.message, start=self.start, end=self.end
                        )
                        self.outer.contexts += [self]
                self.start_time = time.perf_counter()
                self._duration_ms = None
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            with self.outer.lock:
                end_time = time.perf_counter()
                duration = (end_time - self.start_time) * 1000
                self._duration_ms = duration
                if self.suppressed:
                    return
                if self.key is not None:
                    self.outer.timings.append(Timing(key=self.key, duration=duration))
                if self.message is not None:
                    self.outer.contexts.pop()
                    message = f"{termcolor.colored(f'{int(duration)} ms', self.color)}"
                    self.outer.print_exit(message, start=self.start, end=self.end)

        def duration(self) -> float:
            """
            Return elapsed duration in milliseconds.

            Returns:
                Duration in milliseconds as a float.

            Raises:
                ValueError: If called before the context has exited.
            """
            if self._duration_ms is None:
                raise ValueError("Duration not available - context not yet exited")
            return self._duration_ms

    class IndentedOutputContext:
        def __init__(self, outer, message: str, color="cyan", start="[", end="]"):
            self.outer = outer
            self.message = message
            self.color = color
            self.start = start
            self.end = end

        def __enter__(self):
            with self.outer.lock:
                message = termcolor.colored(self.start + self.message, self.color)
                self.outer.print_enter(message)
                self.outer.contexts.append(self)

        def __exit__(self, exc_type, exc_value, traceback):
            with self.outer.lock:
                self.outer.contexts.pop()
                if self.end is not None:
                    message = termcolor.colored(self.end, self.color)
                    self.outer.print_exit(message)

        def write(self, message):
            self.outer.write(message)
            self.outer.flush()

        def flush(self):
            self.outer.flush()

    class FileOutputContext:
        def __init__(self, outer, file_path: str):
            self.outer = outer
            self.file_path = file_path
            self.file = open(self.file_path, "w")

        def __enter__(self):
            with self.outer.lock:
                self.outer.output_contexts.append(self)
                self.outer.log(f"Entering file output context: {self.file_path}\n")

        def __exit__(self, exc_type, exc_value, traceback):
            with self.outer.lock:
                self.file.close()
                self.outer.output_contexts.pop()
                self.outer.log(f"Exiting file output context: {self.file_path}\n")

        def write(self, message):
            message = strip_ansi(message)
            self.file.write(message)
            self.file.flush()

        def flush(self):
            self.file.flush()

    class QuietOutputContext:
        """
        Context manager that suppresses log() and timer output.

        When active, log messages and timer messages are not displayed,
        and timing data is not collected. error() and print() remain visible.

        Can be nested - suppression is active while any QuietOutputContext
        is active.
        """

        def __init__(self, outer):
            self.outer = outer

        def __enter__(self):
            with self.outer.lock:
                self.outer.quiet += 1
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            with self.outer.lock:
                self.outer.quiet -= 1

    def write(self, message):
        file = self._get_output_file()
        file.write(message)
        file.flush()
        for context in self.output_contexts:
            context.write(message)
            context.flush()

    def flush(self):
        if self.pending is not None:
            file = self._get_output_file()
            file.write(self.pending)
            file.write("\n")
            for context in self.output_contexts:
                context.write(self.pending)
                context.write("\n")
            self.pending = None

    def get_pad(self):
        current_time = termcolor.colored(
            f"[{datetime.datetime.now().strftime('%H:%M:%S')}]", "cyan"
        )
        return f"{current_time}" + " " * (1 + self.pad_depth())

    def pad_depth(self):
        return len(self.contexts) * 2

    def print_enter(self, message, start="", end=""):
        self.flush()
        pad = self.get_pad()
        indented = textwrap.indent(f"{start}{message}", pad)
        self.write(indented)
        self.pending = end

    # assume message is one line
    def print_exit(self, message, start="", end=""):
        pad = self.get_pad()
        if self.pending is not None:
            if self.pending != end:
                self.write(f"Pending does not match end: {self.pending} != {end}")
            self.write(" ")
            self.write(message)
            self.write(self.pending)
            self.write("\n")
        else:
            self.write(f"{pad}{start}{message}{end}\n")
        self.pending = None

    def _format_exception(self, e):
        tb = e.__traceback__
        formatted_exception = "\nException:\n"
        formatted_exception += "".join(traceback.format_exception(type(e), e, tb))

        return formatted_exception

    def _print(self, color, args, start="", end=""):
        self.flush()
        start_len = len(start)
        pad = self.get_pad()

        message = " ".join(
            self._format_exception(a) if isinstance(a, Exception) else str(a)
            for a in args
        ).rstrip()

        lines = f"{start}{message}{termcolor.colored(end, color)}".split("\n")
        self.write(f"{pad}{termcolor.colored(lines[0], color)}")
        for line in lines[1:]:
            self.write("\n")
            self.write(f"{pad + (' ' * start_len)}{termcolor.colored(line, color)}")
        self.write("\n")

    def print(self, *args):
        with self.lock:
            self._print("light_yellow", args)

    def log(self, *args):
        with self.lock:
            if self.quiet > 0:
                return
            self._print("cyan", args, start="[", end="]")

    def error(self, *args):
        with self.lock:
            self._print("red", args)


output = Output()


def log(*message):
    output.log(*message)


def error(*message):
    output.error(*message)


def print(*message):
    output.print(*message)


class EmptyContextManager:
    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_value, traceback):
        pass


def timer(*, key: str | None = None, message: str | None = None):
    return output.timing_context(key=key, message=message)


def indent(*, message: str):
    return output.IndentedOutputContext(
        output, message, color="light_yellow", start="", end=None
    )


def quiet():
    """
    Context manager that suppresses log() and timer output.

    When active, log messages and timer messages are not displayed,
    and timing data is not collected. error() and print() remain visible.

    Example:
        with quiet():
            log("This will not be shown")
            with timer(key="test:timer", message="Test"):
                # Timer message and data collection suppressed
                pass
            error("This WILL be shown")
            print("This WILL be shown too")
    """
    return output.QuietOutputContext(output)


def tee_output(file_path: Path | str):
    return output.FileOutputContext(output, str(file_path))


if __name__ == "__main__":
    # Test the logger
    # output = Output()
    with output.timing_context(key="A", message="Main"):
        output.log("This is a log message")

    with output.timing_context(key="A", message="No time"):
        output.log("This is a log message")
        with output.timing_context(key="A", message="Beep"):
            output.log("This is a log message")
            with output.timing_context(key="B", message="Boop"):
                output.print("Real messages")
                output.log("This is a log message")
                output.error("MOo")
            output.log("This is a log message")
        with output.timing_context(key="C", message="Bop"):
            pass
