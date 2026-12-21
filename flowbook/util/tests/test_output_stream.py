"""Output.set_stream: FlowBook's log lines can be sent away from stdout
(the MCP server's stdout is its JSON-RPC channel)."""

import io
import sys

from flowbook.util.output import Output


def test_default_stream_is_original_stdout():
    out = Output(timings_file="unused.json")
    assert out._get_output_file() is sys.__stdout__


def test_set_stream_redirects_log_lines():
    out = Output(timings_file="unused.json")
    buf = io.StringIO()
    out.set_stream(buf)
    out.log("hello from flowbook")
    assert "hello from flowbook" in buf.getvalue()
    out.set_stream(None)
    assert out._get_output_file() is sys.__stdout__


def test_timing_summary_goes_to_the_stream(tmp_path):
    """The summary is logged through the module-level ``output``, the object
    the MCP server redirects."""
    from flowbook.util.output import output

    out = Output(timings_file=str(tmp_path / "times.json"))
    buf = io.StringIO()
    output.set_stream(buf)
    try:
        out.add_timing("k", 1.0)
        out._print_timings()
    finally:
        output.set_stream(None)
    assert "Output timer data saved" in buf.getvalue()
    assert (tmp_path / "times.json").exists()
