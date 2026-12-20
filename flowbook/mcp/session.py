"""
NotebookSession — manages a single (notebook, kernel) pair for the MCP server.

This is the stateful core: it holds the in-memory notebook, a running FlowBook
kernel, and accumulated reproducibility metadata from cell executions.
"""

import ast
import copy
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from queue import Empty
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

from flowbook.cli.helpers import (
    cleanup_kernel,
    save_notebook as cli_save_notebook,
    setup_kernel,
)
from flowbook.kernel_discovery import read_discovery, write_discovery, remove_discovery
from jupyter_core.paths import jupyter_runtime_dir
import urllib.parse
import urllib.request

from flowbook.mcp.jupyter_config import discover_jupyter_server, discover_jupyter_server_root
from flowbook.util.cell_ids import normalize_notebook_alpha, next_insertion_id
from flowbook.server.kernel_helper import KernelHelper, extract_flowbook_metadata
from flowbook.server.kernel_manager import ServerKernelClient
from flowbook.scripts.fix_repro_errors import (
    rename_variable_in_code,
    find_actual_variable_name,
    InplaceRemover,
    prepend_to_cell_source,
    split_cell_magic,
    get_cell_source,
    set_cell_source,
)
from flowbook.tools import reproducibility as _repro
from flowbook.tools.adapters.kernel_controller import KernelController
from flowbook.tools.controller import NoEffectError


# ---------------------------------------------------------------------------
# Metadata formatting
# ---------------------------------------------------------------------------

def format_loc(loc) -> str:
    """Format a ReadLoc/WriteLoc dict (or pre-formatted string) as a human-readable string.

    {"type": "var", "name": "df"} -> "df"
    {"type": "col", "name": "df", "qualifier": "price"} -> "df.price"
    {"type": "struct", "name": "df", "qualifier": "columns"} -> "df[columns]"
    "df['age']" -> "df['age']"  (already formatted, from ReproducibilityError.locations)
    """
    if isinstance(loc, str):
        return loc
    name = loc.get("name", "?")
    loc_type = loc.get("type", "var")
    qualifier = loc.get("qualifier")
    if loc_type == "col" and qualifier:
        return f"{name}.{qualifier}"
    if loc_type == "struct" and qualifier:
        return f"{name}[{qualifier}]"
    return name


def format_loc_list(locs: list) -> str:
    """Format a list of locs as comma-separated readable names."""
    if not locs:
        return "(none)"
    return ", ".join(format_loc(loc) for loc in locs)


def format_error(error: Dict[str, Any]) -> str:
    """Format a reproducibility error dict as a readable string."""
    etype = error.get("error_type", "unknown")
    msg = error.get("message", "")
    locs = error.get("locations", [])
    causer = error.get("causer_cell", "")
    parts = [f"{etype}: {msg}"]
    if locs:
        parts.append(f"  Locations: {format_loc_list(locs)}")
    if causer:
        parts.append(f"  Causer cell: {causer}")
    return "\n".join(parts)


def format_staleness_reasons(reasons: Dict[str, List[Dict[str, Any]]]) -> str:
    """Format staleness reasons dict as readable text."""
    if not reasons:
        return "(none)"
    lines = []
    for cell_id, reason_list in reasons.items():
        reason_strs = []
        for r in reason_list:
            rtype = r.get("type", "unknown")
            loc = r.get("loc", "")
            cause = r.get("cell_id", "")
            s = rtype
            if loc:
                s += f": {loc}"
            if cause:
                s += f" (from cell {cause})"
            reason_strs.append(s)
        lines.append(f"  {cell_id}: {', '.join(reason_strs)}")
    return "\n".join(lines)


def format_flowbook_meta(meta: Dict[str, Any]) -> str:
    """Format raw flowbook metadata into human+LLM-readable text."""
    lines = []

    reads = meta.get("read_locs", [])
    writes = meta.get("write_locs", [])
    changed = meta.get("changed_locs", [])
    errors = meta.get("errors", [])
    stale = meta.get("stale_cells", [])
    reasons = meta.get("staleness_reasons", {})

    lines.append(f"Reads: {format_loc_list(reads)}")
    lines.append(f"Writes: {format_loc_list(writes)}")
    if changed:
        lines.append(f"Changed: {format_loc_list(changed)}")

    if errors:
        lines.append("Errors:")
        for e in errors:
            lines.append(f"  - {format_error(e)}")
    else:
        lines.append("Errors: (none)")

    if stale:
        lines.append(f"Stale cells: {', '.join(stale)}")
        if reasons:
            lines.append(f"Staleness reasons:\n{format_staleness_reasons(reasons)}")
    else:
        lines.append("Stale cells: (none)")

    # Timing
    exec_ms = meta.get("execute_duration_ms")
    code_ms = meta.get("code_duration_ms")
    if exec_ms is not None:
        timing_parts = [f"total={exec_ms:.0f}ms"]
        if code_ms is not None:
            timing_parts.append(f"code={code_ms:.0f}ms")
        lines.append(f"Timing: {', '.join(timing_parts)}")

    return "\n".join(lines)


def _to_str(value) -> str:
    """Convert a value that may be a string or list of strings to a string."""
    if isinstance(value, list):
        return "".join(value)
    return str(value) if value is not None else ""


def format_outputs_text(outputs: List[Dict[str, Any]]) -> str:
    """Extract human-readable text from cell outputs."""
    parts = []
    for output in outputs:
        otype = output.get("output_type", "")
        if otype == "stream":
            parts.append(_to_str(output.get("text", "")))
        elif otype == "execute_result":
            data = output.get("data", {})
            if "text/plain" in data:
                parts.append(_to_str(data["text/plain"]))
        elif otype == "display_data":
            data = output.get("data", {})
            if "text/plain" in data:
                parts.append(_to_str(data["text/plain"]))
            elif "text/html" in data:
                parts.append("[HTML output]")
            elif "image/png" in data:
                parts.append("[Image output]")
        elif otype == "error":
            ename = output.get("ename", "Error")
            evalue = output.get("evalue", "")
            parts.append(f"{ename}: {evalue}")
    return "\n".join(parts) if parts else "(no output)"


def _truncate_dict(d: Dict[str, Any], max_str_len: int = 500) -> Dict[str, Any]:
    """Truncate string values in a dict for log readability."""
    out = {}
    for k, v in d.items():
        if isinstance(v, str) and len(v) > max_str_len:
            out[k] = v[:max_str_len] + "..."
        elif isinstance(v, dict):
            out[k] = _truncate_dict(v, max_str_len)
        elif isinstance(v, list) and len(v) > 20:
            out[k] = v[:20] + [f"... ({len(v)} total)"]
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# NotebookSession
# ---------------------------------------------------------------------------

def default_cell_timeout() -> float:
    """Per-execution timeout in seconds: FLOWBOOK_CELL_TIMEOUT_S, else 300."""
    try:
        return float(os.environ.get("FLOWBOOK_CELL_TIMEOUT_S", "300"))
    except ValueError:
        return 300.0


class NotebookSession:
    """Manages a single notebook + kernel pair."""

    def __init__(self, kernel_name: str = "flowbook_kernel"):
        # Kernel spec to start (or expect when joining). The bench harness
        # passes a stock kernel such as "python3" to get the same session
        # machinery without reproducibility enforcement.
        self.kernel_name = kernel_name
        self.kernel_log_path: Optional[str] = None
        self._kernel_log = None
        self.notebook: Optional[Dict[str, Any]] = None
        self.notebook_path: Optional[str] = None
        self.kernel_manager = None
        self.kernel_client: Optional[ServerKernelClient] = None
        self._owns_kernel: bool = False  # True if we started the kernel
        self._jupyter_server_url: Optional[str] = None
        self._jupyter_token: Optional[str] = None
        self._jupyter_contents_path: Optional[str] = None
        self._last_contents_refresh: float = 0
        self.executed_cells: Set[str] = set()
        self.cell_flowbook_meta: Dict[str, Dict] = {}
        self.cell_status: Dict[str, str] = {}  # cell_id -> "ok" | "error"
        self._stale_cells: Set[str] = set()
        self._continue_after_violation: bool = False
        self._checkpoints: Dict[str, Dict[str, Any]] = {}
        self._event_log: List[Dict[str, Any]] = []
        self._trace: List[Dict[str, Any]] = []  # structured execution trace, see _trace_event
        self._session_start: float = time.time()
        self._last_known_api_sources: Dict[str, str] = {}  # cell_id -> source from last API refresh
        self._conflict_warnings: List[str] = []  # populated by _put_contents_api
        self._push_pending: bool = False  # a Contents API PUT failed; retry before refreshing

    @property
    def is_loaded(self) -> bool:
        return self.notebook is not None

    def _require_loaded(self):
        if not self.is_loaded:
            raise RuntimeError("No notebook loaded. Call load_notebook first.")

    # ------------------------------------------------------------------
    # Event logging
    # ------------------------------------------------------------------

    def log_event(
        self,
        tool: str,
        args: Dict[str, Any],
        result: Any,
        duration_ms: float,
        error: Optional[str] = None,
    ) -> None:
        """Record a tool invocation in the event log."""
        entry = {
            "seq": len(self._event_log),
            "timestamp": time.time(),
            "elapsed_s": round(time.time() - self._session_start, 3),
            "tool": tool,
            "args": args,
            "duration_ms": round(duration_ms, 1),
        }
        if error:
            entry["error"] = error
        else:
            # Truncate large result strings to keep the log manageable
            if isinstance(result, str):
                entry["result"] = result[:2000] + ("..." if len(result) > 2000 else "")
            elif isinstance(result, dict):
                entry["result"] = _truncate_dict(result)
            else:
                entry["result"] = str(result)[:2000]
        self._event_log.append(entry)

    def _trace_event(self, kind: str, **fields: Any) -> Dict[str, Any]:
        """Append a structured record to the execution trace.

        The trace is the raw, untruncated companion to the event log: one
        record per cell execution (``run``), per source edit (``edit``), and
        per structural change (``structure``). ``save_event_log`` writes it
        under ``"trace"``. It exists so an offline consumer can replay a
        session (e.g. reconstruct the stale set at each point) without
        parsing the truncated tool-result strings in ``events``.
        """
        entry: Dict[str, Any] = {
            "kind": kind,
            "seq": len(self._trace),
            "t": time.time(),
        }
        entry.update(fields)
        self._trace.append(entry)
        return entry

    def get_event_log(self) -> List[Dict[str, Any]]:
        """Return the full event log."""
        return list(self._event_log)

    def save_event_log(self, path: Optional[str] = None) -> str:
        """Write the event log to a JSON file.

        Default path: {notebook_stem}-mcp-log.json alongside the notebook.
        """
        if path is None:
            if self.notebook_path:
                stem = self.notebook_path.rsplit(".", 1)[0]
                path = f"{stem}-mcp-log.json"
            else:
                path = "flowbook-mcp-log.json"

        log_doc = {
            "session_start": self._session_start,
            "notebook_path": self.notebook_path,
            "total_events": len(self._event_log),
            "events": self._event_log,
            "trace": self._trace,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(log_doc, f, indent=2, default=str)
        return path

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self, path: str) -> Dict[str, Any]:
        """Load notebook from disk, start or join kernel, assign alpha cell IDs.

        Kernel discovery: checks the Jupyter runtime directory for an existing
        kernel (started by JupyterLab or another MCP session). If found and
        alive, connects as a second client. Otherwise starts a fresh kernel
        and writes a discovery file for others to find.

        Cell ID normalization is skipped when joining an existing session
        to avoid clobbering IDs that JupyterLab is already using.
        """
        # Close any previous session
        if self.is_loaded:
            self.close()

        abs_path = os.path.abspath(os.path.expanduser(path))

        with open(abs_path, "r", encoding="utf-8") as f:
            raw_notebook = json.load(f)

        # Check for existing kernel via discovery file
        discovery = read_discovery(abs_path)

        self.notebook_path = abs_path
        self.executed_cells = set()
        self.cell_flowbook_meta = {}
        self.cell_status = {}
        self._stale_cells = set()
        self._checkpoints = {}
        # The event log and trace span the server session, not one notebook:
        # a reload (e.g. to restart the kernel) must not erase history. A
        # ``load`` trace record marks the boundary.
        if not self._event_log and not self._trace:
            self._session_start = time.time()

        # Reset Contents API state BEFORE kernel/contents setup. If setup for
        # this notebook fails partway, stale config from a previously loaded
        # notebook must not survive — a later _put_contents_api() would PUT
        # this notebook's content over the OLD notebook's Y.js document.
        self._reset_contents_api_state()

        if discovery:
            # Join existing kernel — skip ID normalization to preserve
            # the cell IDs that the other client is already using
            self.notebook = raw_notebook
            self._owns_kernel = False
            self.kernel_manager, self.kernel_client = setup_kernel(
                connection_file=discovery["connection_file"],
                kernel_name=self.kernel_name,
            )
        else:
            # Start fresh — normalize IDs and start our own kernel
            self.notebook = normalize_notebook_alpha(raw_notebook)
            notebook_dir = os.path.dirname(abs_path)
            # The kernel's fd-level output (FlowBook logs via sys.__stdout__)
            # goes to a log file, never to this process's stdout: for the MCP
            # server that is the JSON-RPC channel, and kernel output there
            # corrupts tool responses.
            self._open_kernel_log(abs_path)
            self.kernel_manager, self.kernel_client = setup_kernel(
                connection_file=None,
                kernel_name=self.kernel_name,
                cwd=notebook_dir,
                stdout=self._kernel_log,
                stderr=self._kernel_log,
            )
            self._owns_kernel = True

            # Write discovery file so JupyterLab (or another MCP) can find us
            if self.kernel_manager is not None:
                kernel_pid = getattr(
                    self.kernel_manager.provisioner, "pid", None
                ) or 0
                write_discovery(
                    notebook_path=abs_path,
                    connection_file=self.kernel_manager.connection_file,
                    kernel_name=self.kernel_name,
                    pid=kernel_pid,
                    started_by="mcp",
                )

        cells = self.notebook.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        joined = " (joined existing kernel)" if discovery else ""
        self._trace_event(
            "load", path=abs_path, cell_ids=[c["id"] for c in code_cells],
            joined_existing=discovery is not None, kernel_name=self.kernel_name,
        )

        # Set up Contents API for live sync with JupyterLab
        contents_status = self._setup_contents_api(abs_path)

        return {
            "path": path,
            "total_cells": len(cells),
            "code_cells": len(code_cells),
            "cell_ids": [c["id"] for c in code_cells],
            "joined_existing": discovery is not None,
            "contents_api_connected": self._jupyter_contents_path is not None,
            "info": f"Loaded{joined}{contents_status}",
        }

    def _reset_contents_api_state(self) -> None:
        """Clear all Contents API sync state.

        Called on load() (before setup) and close(). Stale values pointing at
        a previously loaded notebook are dangerous: _put_contents_api() would
        overwrite that notebook's live document with this session's content.
        """
        self._jupyter_server_url = None
        self._jupyter_token = None
        self._jupyter_contents_path = None
        self._last_contents_refresh = 0
        self._last_known_api_sources = {}
        self._push_pending = False

    def _setup_contents_api(self, notebook_abs_path: str) -> str:
        """Configure Contents API for reading live notebook state from JupyterLab.

        With jupyter-collaboration, the Contents API returns the live Y.js
        document state, reflecting JupyterLab edits instantly.

        Returns a status string for the load result message.
        """
        server_url, token = discover_jupyter_server()
        if not server_url:
            return ""

        try:
            server_root = discover_jupyter_server_root()
            if server_root:
                contents_path = os.path.relpath(notebook_abs_path, server_root)
            else:
                contents_path = os.path.basename(notebook_abs_path)

            # Verify the Contents API works with a test request.
            # Quote the path (audit R4): spaces etc. would otherwise produce
            # an invalid URL.
            quoted = urllib.parse.quote(contents_path, safe="/")
            url = f"{server_url}/api/contents/{quoted}?content=0"
            headers = {}
            if token:
                headers["Authorization"] = f"token {token}"
            req = urllib.request.Request(url, headers=headers)
            urllib.request.urlopen(req, timeout=3)

            self._jupyter_server_url = server_url
            self._jupyter_token = token
            self._jupyter_contents_path = contents_path
            return " [live sync]"
        except Exception as e:
            logger.debug(f"Contents API not available: {e}")
            return ""

    def _open_kernel_log(self, notebook_path: str) -> None:
        self._close_kernel_log()
        stem = os.path.splitext(os.path.basename(notebook_path))[0]
        path = os.path.join(jupyter_runtime_dir(), f"flowbook-kernel-{os.getpid()}-{stem}.log")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._kernel_log = open(path, "ab")
            self.kernel_log_path = path
        except OSError:
            self._kernel_log = None
            self.kernel_log_path = None

    def _close_kernel_log(self) -> None:
        if self._kernel_log is not None:
            try:
                self._kernel_log.close()
            except Exception:
                pass
            self._kernel_log = None

    def close(self):
        """Shutdown kernel (if we own it), auto-save log, and clear state.

        If we started the kernel, shuts it down and removes the discovery file.
        If we joined an existing kernel, just disconnects (leaves kernel running).
        """
        # Auto-save event log if there were any events
        if self._event_log and self.notebook_path:
            try:
                self.save_event_log()
            except Exception:
                pass  # best-effort log save on close

        if self._owns_kernel:
            # We started the kernel — shut it down and remove discovery file
            if self.kernel_client or self.kernel_manager:
                cleanup_kernel(self.kernel_client, self.kernel_manager)
            if self.notebook_path:
                remove_discovery(self.notebook_path)
        else:
            # We joined an existing kernel — just disconnect, don't kill it
            if self.kernel_client:
                try:
                    self.kernel_client.stop_channels()
                except Exception:
                    pass
        self._close_kernel_log()

        self.kernel_client = None
        self.kernel_manager = None
        self._owns_kernel = False
        self.notebook = None
        self.notebook_path = None
        self.executed_cells = set()
        self.cell_flowbook_meta = {}
        self.cell_status = {}
        self._stale_cells = set()
        self._checkpoints = {}
        self._reset_contents_api_state()

    # ------------------------------------------------------------------
    # Contents API sync (read live JupyterLab edits)
    # ------------------------------------------------------------------

    def _fetch_contents_api(self) -> Optional[Dict[str, Any]]:
        """Fetch the live notebook from Jupyter Contents API.

        With jupyter-collaboration, this returns the live Y.js document
        state, reflecting JupyterLab edits instantly (not the disk file).

        Returns:
            Notebook dict (nbformat structure), or None on failure.
        """
        if not self._jupyter_server_url or not self._jupyter_contents_path:
            return None
        try:
            # Quote the path (audit R4): spaces etc. would otherwise
            # produce an invalid URL.
            url = (
                f"{self._jupyter_server_url}/api/contents/"
                f"{urllib.parse.quote(self._jupyter_contents_path, safe='/')}"
                f"?content=1&type=notebook"
            )
            headers = {}
            if self._jupyter_token:
                headers["Authorization"] = f"token {self._jupyter_token}"
            req = urllib.request.Request(url, headers=headers)
            resp = urllib.request.urlopen(req, timeout=5)
            data = json.loads(resp.read())
            return data.get("content")
        except Exception as e:
            logger.debug(f"Contents API fetch failed: {e}")
            return None

    def _refresh_from_contents_api(self, force: bool = False) -> None:
        """Refresh in-memory notebook from the Jupyter Contents API.

        Merges cell sources from the API response into self.notebook["cells"],
        preserving MCP-local state (outputs, execution_count, flowbook metadata).
        Also handles structural changes (cells added/deleted/moved in
        JupyterLab), telling the kernel the live order.
        Rate-limited to avoid excessive API calls unless ``force`` is set;
        callers that are about to send a cell order to the shared kernel
        use ``_refresh_live_order`` (force=True) so a JupyterLab move MCP
        has not seen yet is not reverted by MCP's stale order (AUDIT-22).
        Best-effort: without a Jupyter server this is a no-op and the
        in-memory order is used.
        """
        if not self._jupyter_contents_path:
            return
        now = time.time()
        if not force and now - self._last_contents_refresh < 0.2:
            return
        self._last_contents_refresh = now

        # If a previous PUT failed, our local edits never reached the API.
        # Refreshing now would be "API wins" and silently revert them. Retry
        # the push once; if it still fails, skip the refresh so local edits
        # survive until a push succeeds.
        if self._push_pending:
            self._put_contents_api()
            if self._push_pending:
                logger.debug(
                    "Skipping Contents API refresh: a pending local push "
                    "has not yet succeeded"
                )
                return

        api_notebook = self._fetch_contents_api()
        if not api_notebook:
            return

        api_cells_list = api_notebook.get("cells", [])
        api_cells_by_id = {
            c.get("id"): c for c in api_cells_list if c.get("id")
        }

        # Snapshot local cells by ID for lookup during rebuild
        local_cells_by_id = {
            c.get("id"): c for c in self.notebook.get("cells", []) if c.get("id")
        }
        local_ids = set(local_cells_by_id.keys())
        api_ids = set(api_cells_by_id.keys())

        # Update sources for existing cells
        for cell_id in local_ids & api_ids:
            local_cell = local_cells_by_id[cell_id]
            api_source = api_cells_by_id[cell_id].get("source", "")
            if api_source != get_cell_source(local_cell):
                set_cell_source(local_cell, api_source)

        # Snapshot API sources for conflict detection on next PUT
        self._last_known_api_sources = {
            c.get("id"): c.get("source", "")
            for c in api_cells_list if c.get("id")
        }

        # Handle structural changes (cells added, deleted, or reordered)
        added_ids = api_ids - local_ids
        removed_ids = local_ids - api_ids
        api_order = [c.get("id") for c in api_cells_list if c.get("id")]
        local_order = [c.get("id") for c in self.notebook.get("cells", []) if c.get("id")]

        if not added_ids and not removed_ids and api_order == local_order:
            return

        # Rebuild cell list in API order, preserving MCP-local state
        new_cells = []
        for api_cell in api_cells_list:
            cid = api_cell.get("id")
            if cid in local_cells_by_id:
                new_cells.append(local_cells_by_id[cid])
            else:
                new_cells.append(api_cell)

        self.notebook["cells"] = new_cells

        # Notify kernel of the live cell order.
        if self.kernel_client:
            self._send_structure(self.get_cell_order())

        # Clean up tracking for removed cells
        for rid in removed_ids:
            self.executed_cells.discard(rid)
            self.cell_flowbook_meta.pop(rid, None)
            self.cell_status.pop(rid, None)
            self._stale_cells.discard(rid)

    def _refresh_live_order(self) -> None:
        """Re-read the live cell order before sending one to the kernel (AUDIT-22)."""
        self._refresh_from_contents_api(force=True)

    def refresh_from_jupyter(self) -> None:
        """Public API to refresh notebook from JupyterLab (via Contents API)."""
        self._refresh_from_contents_api()

    def set_continue_after_violation(self, enabled: bool) -> None:
        """Configure whether violations reject execution or just report.

        When enabled (True): violations are reported but execution continues,
        cell stays CLEAN. Good for /basic-run where you want a full picture.

        When disabled (False, default): violations cause rollback and the cell
        is rejected. Good for /fix-notebook where you want a clean namespace.
        """
        self._require_loaded()
        self._continue_after_violation = enabled
        # Notification-only send: we don't consume the reply, and it queues
        # behind whatever the shared kernel is currently running, so a long
        # JupyterLab cell blocks MCP for up to this timeout (audit R6) —
        # keep it short.
        KernelHelper.execute_code(
            self.kernel_client,
            "",
            timeout=3,
            store_history=False,
            flowbook_msg={"type": "continue_after_violation", "enabled": enabled},
            on_foreign_msg=self._process_iopub_msg,
        )

    # ------------------------------------------------------------------
    # IOPub polling (catch JupyterLab-initiated executions)
    # ------------------------------------------------------------------

    def _process_iopub_msg(self, msg: Dict[str, Any]) -> None:
        """Process one IOPub message from an external execution.

        Applies flowbook_update metadata (staleness, executed cells) to keep
        MCP's state current when JupyterLab runs cells on the shared kernel.
        Used both by _poll_iopub (drain between tool calls) and as the
        on_foreign_msg handler for KernelHelper.execute_code (messages that
        arrive WHILE an MCP execution is in flight would otherwise be drained
        off the shared IOPub socket and lost).
        """
        msg_type = msg.get("msg_type") or msg.get("header", {}).get("msg_type", "")
        if msg_type != "flowbook_update":
            return
        content = msg.get("content", {})
        # The kernel sends {"flowbook": <protocol msg>}; older callers and
        # tests use {"data": ...}.
        data = content.get("flowbook") or content.get("data") or content
        if not (isinstance(data, dict) and data.get("type") == "metadata"):
            return
        cell_id = data.get("cell_id")
        if cell_id and not self._is_notification_metadata(msg, data):
            self.cell_flowbook_meta[cell_id] = data
            self.executed_cells.add(cell_id)
        # (outputs come via separate IOPub messages, not flowbook_update)
        self._apply_stale_set(data)

    def _apply_stale_set(self, fb_meta: Optional[Dict[str, Any]]) -> None:
        """Adopt the kernel's stale set from a metadata message (AUDIT-23).

        Every ``metadata`` message carries the kernel's ABSOLUTE stale set,
        whatever its ``cell_id`` (an executed cell, an edited cell, or ""
        for structure updates and sync). Replace ours with it, as the
        frontend's StalenessManager does; merging with the old set and
        dropping ``cell_id`` lost cells a ``cell_edited`` had just made
        stale and ignored structure-driven staleness entirely.
        """
        if isinstance(fb_meta, dict) and "stale_cells" in fb_meta:
            self._stale_cells = set(fb_meta.get("stale_cells") or [])

    def _is_notification_metadata(
        self, msg: Dict[str, Any], data: Dict[str, Any]
    ) -> bool:
        """True if ``data`` reports an edit/structure change, not an execution.

        A ``cell_edited`` reply names the edited cell but has no reads,
        writes or timing; storing it would erase the cell's last-execution
        metadata. Frontend notifications arrive as replies to a comm_msg.
        """
        parent_type = msg.get("parent_header", {}).get("msg_type")
        if parent_type == "comm_msg":
            return True
        cell_id = data.get("cell_id")
        looks_empty = not (
            data.get("read_locs") or data.get("write_locs")
            or data.get("changed_locs") or data.get("errors")
            or data.get("execute_duration_ms")
        )
        return looks_empty and cell_id in self.executed_cells

    def _poll_iopub(self) -> None:
        """Drain pending IOPub messages to catch external executions.

        When JupyterLab runs a cell on the shared kernel, the flowbook_update
        messages appear on IOPub. This method processes them to keep MCP's
        staleness and metadata state current.

        Called automatically at the start of get_cell, list_cells, get_status, etc.
        """
        if not self.kernel_client:
            return
        try:
            while True:
                msg = self.kernel_client.get_iopub_msg(timeout=0)
                self._process_iopub_msg(msg)
        except Empty:
            pass  # No more messages — normal
        except Exception as e:
            print(f"IOPub poll error: {e}", file=sys.stderr)

    # ------------------------------------------------------------------
    # Cell access
    # ------------------------------------------------------------------

    def get_cell_order(self) -> List[str]:
        """Return ordered list of code cell IDs."""
        self._require_loaded()
        return [
            c["id"]
            for c in self.notebook["cells"]
            if c.get("cell_type") == "code"
        ]

    def _all_cell_ids(self) -> Set[str]:
        """Return set of all cell IDs in the notebook."""
        return {c.get("id", "") for c in self.notebook.get("cells", [])}

    def _next_insert_id(self, after_id: str) -> str:
        """Generate an insertion ID after the given cell (e.g., B → B1, B2, ...)."""
        return next_insertion_id(after_id, self._all_cell_ids())

    def _find_cell(self, cell_id: str) -> Tuple[int, Dict[str, Any]]:
        """Find cell by ID, return (index_in_cells_list, cell_dict)."""
        self._require_loaded()
        for i, cell in enumerate(self.notebook["cells"]):
            if cell.get("id") == cell_id:
                return i, cell
        raise ValueError(f"Cell not found: {cell_id}")

    def _find_code_cell_index(self, cell_id: str) -> int:
        """Return the index of cell_id among code cells only."""
        for idx, cid in enumerate(self.get_cell_order()):
            if cid == cell_id:
                return idx
        raise ValueError(f"Code cell not found: {cell_id}")

    def get_cell(self, cell_id: str) -> Dict[str, Any]:
        """Get a cell's source, outputs, and flowbook metadata."""
        self._refresh_from_contents_api()
        self._poll_iopub()
        _, cell = self._find_cell(cell_id)
        source = get_cell_source(cell)
        outputs = cell.get("outputs", [])

        result = {
            "cell_id": cell_id,
            "cell_type": cell.get("cell_type", "code"),
            "source": source,
            "outputs_text": format_outputs_text(outputs),
            "execution_count": cell.get("execution_count"),
        }

        fb_meta = self.cell_flowbook_meta.get(cell_id)
        if fb_meta:
            result["flowbook"] = format_flowbook_meta(fb_meta)
            result["flowbook_raw"] = fb_meta

        if cell_id in self._stale_cells:
            result["status"] = "stale"
        elif cell_id in self.executed_cells:
            result["status"] = self.cell_status.get(cell_id, "ok")
        else:
            result["status"] = "unexecuted"

        return result

    def get_next_actionable(self) -> Optional[Dict[str, Any]]:
        """Return the first cell that needs attention.

        Priority: error > violation > stale > unexecuted.
        """
        self._require_loaded()
        self._refresh_from_contents_api()
        self._poll_iopub()
        code_cell_ids = self.get_cell_order()

        # 1. Runtime errors
        for cid in code_cell_ids:
            if self.cell_status.get(cid) == "error":
                cell_info = self.get_cell(cid)
                cell_info["reason"] = "runtime_error"
                return cell_info

        # 2. Reproducibility violations
        for cid in code_cell_ids:
            meta = self.cell_flowbook_meta.get(cid, {})
            errors = meta.get("errors", [])
            if errors:
                cell_info = self.get_cell(cid)
                cell_info["reason"] = "violation"
                cell_info["violation_summary"] = "; ".join(
                    format_error(e) for e in errors
                )
                return cell_info

        # 3. Stale cells
        for cid in code_cell_ids:
            if cid in self._stale_cells:
                cell_info = self.get_cell(cid)
                cell_info["reason"] = "stale"
                return cell_info

        # 4. Unexecuted cells
        for cid in code_cell_ids:
            if cid not in self.executed_cells:
                source = get_cell_source(self._find_cell(cid)[1])
                if source.strip():  # skip empty cells
                    cell_info = self.get_cell(cid)
                    cell_info["reason"] = "unexecuted"
                    return cell_info

        return None  # all clean

    def get_next_actionable_cell_id(self) -> Optional[str]:
        """Return the cell_id of the next actionable cell, or None if all clean."""
        result = self.get_next_actionable()
        if result is None:
            return None
        return result["cell_id"]

    def get_next_run_target(self) -> Optional[str]:
        """Return the next cell the run-until-clean loop should execute.

        Like get_next_actionable, cells with errors or violations take
        priority (the loop retries them once and stops if they persist).
        Stale and unexecuted cells, however, are merged in *document
        order*: the RunToClean algorithm from the paper runs the first
        cell that needs execution, counting never-executed cells as
        stale, so that every cell sees its final inputs before it first
        runs. (Rerunning a later stale cell before an earlier unexecuted
        one can legitimately change the later cell's behavior twice,
        which would trip the rerun footprint check on a perfectly
        deterministic notebook.)
        """
        self._require_loaded()
        self._refresh_from_contents_api()
        self._poll_iopub()
        code_cell_ids = self.get_cell_order()

        for cid in code_cell_ids:
            if self.cell_status.get(cid) == "error":
                return cid

        for cid in code_cell_ids:
            if self.cell_flowbook_meta.get(cid, {}).get("errors"):
                return cid

        for cid in code_cell_ids:
            source = get_cell_source(self._find_cell(cid)[1])
            if not source.strip():
                # Skip empty cells whether stale or unexecuted: running
                # them is a no-op that never clears their staleness, so
                # returning one would loop forever.
                continue
            if cid in self._stale_cells:
                return cid
            if cid not in self.executed_cells:
                return cid

        return None  # all clean

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run_cell(self, cell_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Execute a single cell and return outputs + flowbook metadata.

        ``timeout`` defaults to FLOWBOOK_CELL_TIMEOUT_S (seconds) or 300.
        """
        timeout = default_cell_timeout() if timeout is None else timeout
        self._require_loaded()
        # The execute request carries MCP's cell order, which the kernel
        # adopts; re-read the live order first (AUDIT-22).
        self._refresh_live_order()
        _, cell = self._find_cell(cell_id)
        if cell.get("cell_type") != "code":
            return {"cell_id": cell_id, "error": "Not a code cell"}

        source = get_cell_source(cell)
        if not source.strip():
            return {"cell_id": cell_id, "status": "skipped", "reason": "empty cell"}

        cell_order = self.get_cell_order()
        cell_metadata = {
            "cell_id": cell_id,
            "cell_order": cell_order,
        }

        result = KernelHelper.execute_code(
            self.kernel_client,
            source,
            timeout,
            cell_id=cell_id,
            cell_metadata=cell_metadata,
            actor="ai",  # MCP runs cells on behalf of an LLM
            on_foreign_msg=self._process_iopub_msg,
        )

        # Update cell in notebook
        cell["outputs"] = result["outputs"]
        cell["execution_count"] = result["execution_count"]
        self._put_contents_api()  # Push outputs to JupyterLab via Y.js
        self.executed_cells.add(cell_id)

        # Extract flowbook metadata (shared helper — audit A4)
        fb_meta = extract_flowbook_metadata(result)
        if fb_meta:
            self.cell_flowbook_meta[cell_id] = fb_meta
            # The kernel's stale set is absolute (AUDIT-23).
            self._apply_stale_set(fb_meta)

        # Track execution status
        if result["status"] == "error":
            self.cell_status[cell_id] = "error"
        else:
            self.cell_status[cell_id] = "ok"

        # Structured trace record (raw, untruncated; see _trace_event). ``stdout``
        # is what the cell printed (stream outputs, capped) so an offline consumer
        # can see the values a cell showed at that execution.
        errors = list(fb_meta.get("errors", [])) if fb_meta else []
        stdout = "".join(o.get("text", "") for o in result["outputs"]
                         if o.get("output_type") == "stream" and o.get("name") == "stdout")
        self._trace_event(
            "run",
            cell_id=cell_id,
            source=source,
            source_sha1=hashlib.sha1(source.encode("utf-8")).hexdigest(),
            cell_order=cell_order,
            status=result["status"],
            execution_count=result.get("execution_count"),
            stdout=stdout[:4096],
            stale_cells=sorted(fb_meta.get("stale_cells", [])) if fb_meta else None,
            stale_after=sorted(self._stale_cells),
            errors=errors,
            rejected=bool(errors) and not self._continue_after_violation,
        )

        # Build response
        response = {
            "cell_id": cell_id,
            "status": result["status"],
            "outputs_text": format_outputs_text(result["outputs"]),
        }
        if result.get("error_message"):
            response["error_message"] = result["error_message"]
        if fb_meta:
            response["flowbook"] = format_flowbook_meta(fb_meta)

        return response

    def run_all(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Execute all code cells top-to-bottom.

        NOTE (audit A4): ExecuteCommand.process in
        flowbook/server/commands/execute.py runs a similar per-cell loop.
        The shared metadata-extraction step lives in
        kernel_helper.extract_flowbook_metadata() (used via run_cell). The
        loops intentionally stay separate: this one delegates to run_cell,
        which maintains live session state (stale-cell sets, executed_cells,
        Contents API pushes to JupyterLab), while the server command is a
        stateless one-shot that shapes a ProcessingResult and persists
        violations into the saved notebook's cell metadata.
        """
        self._require_loaded()
        self._refresh_from_contents_api()
        cell_order = self.get_cell_order()

        results = []
        all_errors = []
        all_stale: Set[str] = set()
        total_executed = 0
        overall_status = "success"

        for cell_id in cell_order:
            _, cell = self._find_cell(cell_id)
            source = get_cell_source(cell)
            if not source.strip():
                continue

            cell_result = self.run_cell(cell_id, timeout=timeout)
            results.append(cell_result)
            total_executed += 1

            # Collect violations
            fb_meta = self.cell_flowbook_meta.get(cell_id, {})
            errors = fb_meta.get("errors", [])
            if errors:
                for e in errors:
                    all_errors.append({"cell_id": cell_id, **e})

            # Update stale: add newly stale, remove the cell we just executed
            stale = fb_meta.get("stale_cells", [])
            all_stale.update(stale)
            all_stale.discard(cell_id)  # this cell just ran successfully

            # Stop on runtime error
            if cell_result.get("status") == "error":
                overall_status = "error"
                break

        # Build summary — use _stale_cells which is the authoritative
        # post-execution stale set (already maintained by run_cell)
        final_stale = self._stale_cells & set(cell_order)
        summary_lines = [
            f"Executed {total_executed}/{len(cell_order)} code cells",
            f"Status: {overall_status}",
            f"Violations: {len(all_errors)}",
            f"Stale cells: {len(final_stale)} ({', '.join(sorted(final_stale)) if final_stale else 'none'})",
        ]
        if all_errors:
            summary_lines.append("Violation details:")
            for e in all_errors:
                summary_lines.append(f"  - Cell {e['cell_id']}: {format_error(e)}")

        return {
            "status": overall_status,
            "summary": "\n".join(summary_lines),
            "total_executed": total_executed,
            "total_code_cells": len(cell_order),
            "violations": all_errors,
            "stale_cells": sorted(final_stale),
            "cell_results": results,
        }

    def run_from(self, cell_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Run cell_id and subsequent cells that need execution, stopping on error.

        Refreshes from JupyterLab first to pick up any edits. Skips cells
        that are already clean. Only runs cells that are
        unexecuted, stale, or have violations.

        Args:
            cell_id: Cell to start from.
            timeout: Per-cell timeout in seconds.

        Returns:
            Summary with list of executed cells, skipped count, error cell
            (if any), and violation/stale counts.
        """
        self._require_loaded()
        self._refresh_from_contents_api()
        cell_order = self.get_cell_order()
        try:
            start = cell_order.index(cell_id)
        except ValueError:
            raise ValueError(f"Cell not found in code cell order: {cell_id}")

        executed = []
        skipped = 0
        error_cell = None
        violations = []

        for cid in cell_order[start:]:
            _, cell = self._find_cell(cid)
            source = get_cell_source(cell)
            if not source.strip():
                continue

            # Skip clean cells (executed, not stale, no violations)
            has_violation = bool(self.cell_flowbook_meta.get(cid, {}).get("errors"))
            is_clean = (
                cid in self.executed_cells
                and cid not in self._stale_cells
                and not has_violation
            )
            if is_clean:
                skipped += 1
                continue

            result = self.run_cell(cid, timeout=timeout)
            executed.append(cid)

            # Collect violations
            fb_meta = self.cell_flowbook_meta.get(cid, {})
            for e in fb_meta.get("errors", []):
                violations.append({"cell_id": cid, **e})

            if result.get("status") == "error":
                error_cell = cid
                break

        final_stale = self._stale_cells & set(cell_order)
        return {
            "executed": executed,
            "skipped": skipped,
            "error_cell": error_cell,
            "violations": violations,
            "stale_remaining": len(final_stale),
        }

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def _mark_cell_edited(self, cell_id: str, new_source: Optional[str] = None) -> None:
        """Notify the kernel of a source edit and record it in the trace.

        Every caller (``edit_cell`` and the refactoring tools via
        ``KernelController.write_source``) has already updated the cell's
        source in ``self.notebook``; ``_mark_cell_edited_impl`` holds the
        kernel protocol, this wrapper only adds the ``edit`` trace record.
        """
        executed = cell_id in self.executed_cells
        try:
            self._mark_cell_edited_impl(cell_id, new_source)
        finally:
            source = new_source
            try:
                _, cell = self._find_cell(cell_id)
                source = get_cell_source(cell)
            except Exception:
                pass
            self._trace_event(
                "edit",
                cell_id=cell_id,
                source=source,
                source_sha1=hashlib.sha1((source or "").encode("utf-8")).hexdigest(),
                executed=executed,
                stale_after=sorted(self._stale_cells),
            )

    def _mark_cell_edited_impl(self, cell_id: str, new_source: Optional[str] = None) -> None:
        """Notify the kernel of a source edit ([Inst-Edit]), if previously executed.

        When ``new_source`` is provided, the kernel classifies the edit using the
        cell's AST fingerprint (meaningful vs cosmetic) and we reconcile
        ``_stale_cells`` from its authoritative reply. When omitted (e.g. the
        refactoring tools, which always change semantics), the kernel marks the
        cell stale and we mirror that optimistically — preserving legacy behavior.
        """
        if cell_id not in self.executed_cells:
            return

        # Unlike the notification-only sends (audit R6, timeout=3), this
        # round-trip KEEPS timeout=10: we reconcile staleness from the
        # kernel's reply below, so we must wait for it.
        result = KernelHelper.execute_code(
            self.kernel_client,
            "",
            timeout=10,
            store_history=False,
            flowbook_msg={"type": "cell_edited", "cell_id": cell_id, "source": new_source},
            on_foreign_msg=self._process_iopub_msg,
        )

        # The kernel emits a metadata message only when the edit changes the
        # stale set; its stale_cells is the absolute set (AUDIT-23).
        fb = extract_flowbook_metadata(result)
        self._apply_stale_set(fb)

        if new_source is None:
            # Legacy/refactor path: the edit is always meaningful. Mirror the
            # kernel optimistically even if its reply did not arrive in time.
            self._stale_cells.add(cell_id)
        # Source provided and no metadata reply → cosmetic no-op; leave
        # staleness unchanged.

    def _send_structure(self, cell_order: List[str]) -> None:
        """Send ``notebook_structure`` and adopt the kernel's stale set.

        When the new order makes cells stale (a move, delete or insert), the
        kernel replies with ``cell_id == ""`` metadata carrying the absolute
        stale set; apply it (AUDIT-23). The send queues behind whatever the
        shared kernel is currently running, so a long JupyterLab cell blocks
        MCP for up to this timeout (audit R6) — keep it short. A reply that
        misses the timeout is picked up later by ``_poll_iopub``.
        """
        result = KernelHelper.execute_code(
            self.kernel_client,
            "",
            timeout=3,
            store_history=False,
            flowbook_msg={"type": "notebook_structure", "cell_order": cell_order},
            on_foreign_msg=self._process_iopub_msg,
        )
        self._apply_stale_set(extract_flowbook_metadata(result))

    def _notify_structure(self) -> None:
        """Tell the kernel the current code-cell order (after a structural edit).

        Does NOT re-read the Contents API: callers have just changed the
        in-memory structure (refreshed from the live document at the start
        of the tool) and not yet pushed it, so a re-read here would revert
        MCP's own edit.
        """
        self._send_structure(self.get_cell_order())

    def edit_cell(self, cell_id: str, new_source: str) -> Dict[str, Any]:
        """Update a cell's source and mark it stale if previously executed."""
        self._require_loaded()
        self._refresh_from_contents_api()
        _, cell = self._find_cell(cell_id)
        old_source = get_cell_source(cell)
        set_cell_source(cell, new_source)

        self._mark_cell_edited(cell_id, new_source)
        self._put_contents_api()

        return {
            "cell_id": cell_id,
            "old_source_preview": old_source[:200],
            "new_source_preview": new_source[:200],
            "marked_stale": cell_id in self._stale_cells,
        }

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(self, path: Optional[str] = None) -> str:
        """Save notebook via Contents API (if available) or to disk.

        When a Jupyter server is running with jupyter-collaboration,
        saves via the Contents API which updates the live Y.js document
        and lets the server handle disk persistence. Falls back to
        direct disk write when no server is available or a custom
        path is specified.
        """
        self._require_loaded()
        save_path = path or self.notebook_path
        if not save_path:
            raise ValueError("No path specified and no original path available")

        # Use Contents API when available and saving to original path
        if not path and self._jupyter_contents_path:
            result = self._put_contents_api()
            if result:
                return result

        return cli_save_notebook(self._notebook_for_save(), output_path=save_path)

    def _notebook_for_save(self) -> Dict[str, Any]:
        """The notebook as written to disk. With FLOWBOOK_STALE_OUTPUTS_ON_SAVE=clear
        (opt-in), cells FlowBook considers stale are saved *without* outputs and
        execution count: an out-of-date output must never read as current. The
        session's own copy keeps the outputs, so nothing changes in the kernel."""
        mode = os.environ.get("FLOWBOOK_STALE_OUTPUTS_ON_SAVE", "").strip().lower()
        if mode != "clear" or not self._stale_cells:
            return self.notebook
        nb = copy.deepcopy(self.notebook)
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code" and cell.get("id") in self._stale_cells:
                cell["outputs"] = []
                cell["execution_count"] = None
        return nb

    def _put_contents_api(self) -> Optional[str]:
        """Push the current notebook to JupyterLab via Contents API PUT.

        With jupyter-collaboration, this updates the live Y.js document,
        making MCP edits visible in JupyterLab. The server handles
        disk persistence.

        Before the PUT, checks whether JupyterLab has modified any cells
        since the last API refresh. If a cell was changed by JupyterLab AND
        differs from what MCP is about to send, a warning is logged and
        stored in ``_conflict_warnings``.

        Note: This is best-effort conflict detection, not true conflict
        resolution. A small race window remains between the check and the
        PUT. Full conflict-free editing would require a Y.js client.

        Returns:
            Status message on success, None on failure (caller falls back to disk).
        """
        if not self._jupyter_server_url or not self._jupyter_contents_path:
            return None

        # Check for concurrent JupyterLab edits by comparing what the API
        # has now against what we last saw from it.
        self._conflict_warnings = []
        if self._last_known_api_sources:
            api_notebook = self._fetch_contents_api()
            if api_notebook:
                local_sources = {
                    c["id"]: get_cell_source(c)
                    for c in self.notebook.get("cells", [])
                    if c.get("id") and c.get("cell_type") == "code"
                }
                for api_cell in api_notebook.get("cells", []):
                    cid = api_cell.get("id")
                    if not cid or api_cell.get("cell_type") != "code":
                        continue
                    last_known = self._last_known_api_sources.get(cid)
                    if last_known is None:
                        continue
                    api_source = api_cell.get("source", "")
                    local_source = local_sources.get(cid)
                    if local_source is None:
                        continue
                    # JupyterLab changed this cell AND MCP has something different
                    if api_source != last_known and api_source != local_source:
                        self._conflict_warnings.append(
                            f"Cell {cid}: JupyterLab edited this cell concurrently; "
                            f"MCP's version will overwrite the JupyterLab edit"
                        )
                        logger.warning(
                            "Contents API conflict on cell %s: JupyterLab source "
                            "changed since last refresh, MCP edit may overwrite it",
                            cid,
                        )

        try:
            # Quote the path (audit R4): spaces etc. would otherwise
            # produce an invalid URL.
            url = (
                f"{self._jupyter_server_url}/api/contents/"
                f"{urllib.parse.quote(self._jupyter_contents_path, safe='/')}"
            )
            body = json.dumps({
                "type": "notebook",
                "format": "json",
                "content": self.notebook,
            }).encode()
            headers = {"Content-Type": "application/json"}
            if self._jupyter_token:
                headers["Authorization"] = f"token {self._jupyter_token}"
            req = urllib.request.Request(url, data=body, headers=headers, method="PUT")
            urllib.request.urlopen(req, timeout=10)
            self._push_pending = False
            return self.notebook_path
        except Exception as e:
            # Remember the failure: _refresh_from_contents_api must not pull
            # ("API wins") until a push succeeds, or the unsent local edits
            # would be silently reverted.
            self._push_pending = True
            logger.debug(f"Contents API PUT failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Get current notebook reproducibility status."""
        self._require_loaded()
        self._refresh_from_contents_api()
        self._poll_iopub()
        cell_order = self.get_cell_order()

        violations = []
        stale_with_reasons = {}

        # Determine which cells are actually stale right now:
        # - in _stale_cells (set by run_cell / edit_cell), OR
        # - unexecuted non-empty code cells
        actually_stale = set(self._stale_cells)
        for cid in cell_order:
            if cid not in self.executed_cells:
                source = get_cell_source(self._find_cell(cid)[1])
                if source.strip():
                    actually_stale.add(cid)

        for cid in cell_order:
            meta = self.cell_flowbook_meta.get(cid, {})
            errors = meta.get("errors", [])
            if errors:
                for e in errors:
                    violations.append({"cell_id": cid, **e})

            # Only collect staleness reasons for cells that are STILL stale.
            # Historical reasons (e.g., "never_executed" for a cell that has
            # since been executed) must be filtered out.
            reasons = meta.get("staleness_reasons", {})
            for stale_cid, reason_list in reasons.items():
                if stale_cid in actually_stale:
                    if stale_cid not in stale_with_reasons:
                        stale_with_reasons[stale_cid] = []
                    # Deduplicate: only add reasons not already present
                    existing = {json.dumps(r, sort_keys=True) for r in stale_with_reasons[stale_cid]}
                    for r in reason_list:
                        key = json.dumps(r, sort_keys=True)
                        if key not in existing:
                            stale_with_reasons[stale_cid].append(r)
                            existing.add(key)

        # Merge in edit-stale cells that don't already have reasons
        for cid in self._stale_cells:
            if cid in set(cell_order) and cid not in stale_with_reasons:
                stale_with_reasons[cid] = [{"type": "code_changed"}]

        # Clean = executed cells (in the CURRENT cell order) that are
        # neither error nor stale. Computed as a set difference (audit C9):
        # subtracting counts double-counted cells that were both error and
        # stale, and error entries for since-deleted cells could drive the
        # result negative. Set arithmetic restricted to cell_order is
        # correct by construction (and thus never negative).
        order_set = set(cell_order)
        executed_in_order = self.executed_cells & order_set
        executed_count = len(executed_in_order)
        error_cells = {
            cid for cid in executed_in_order
            if self.cell_status.get(cid) == "error"
        }
        clean_count = len(executed_in_order - error_cells - self._stale_cells)

        lines = [
            f"Notebook: {self.notebook_path}",
            f"Code cells: {len(cell_order)}",
            f"Executed: {executed_count}",
            f"Clean: {clean_count}",
            f"Violations: {len(violations)}",
            f"Stale: {len(stale_with_reasons)}",
        ]

        if violations:
            lines.append("\nViolations:")
            for v in violations:
                lines.append(f"  - Cell {v['cell_id']}: {format_error(v)}")

        if stale_with_reasons:
            lines.append(f"\nStale cells:\n{format_staleness_reasons(stale_with_reasons)}")

        return {
            "summary": "\n".join(lines),
            "violations": violations,
            "stale_cells": stale_with_reasons,
            "executed": executed_count,
            "total_code_cells": len(cell_order),
        }

    # ------------------------------------------------------------------
    # Checkpoint / Restore
    # ------------------------------------------------------------------

    def checkpoint(self) -> str:
        """Snapshot the full notebook cell list. Returns checkpoint_id.

        Deep-copies notebook["cells"] so restore() can undo structural
        changes (deleted/merged/inserted/reordered cells), not just source
        edits.
        """
        self._require_loaded()
        ckpt_id = f"ckpt_{uuid.uuid4().hex[:8]}"
        self._checkpoints[ckpt_id] = {
            "timestamp": time.time(),
            "cells": copy.deepcopy(self.notebook["cells"]),
        }
        return ckpt_id

    def restore(self, checkpoint_id: str) -> Dict[str, Any]:
        """Restore the notebook (sources AND structure) to a checkpoint.

        Replaces notebook["cells"] wholesale with a deep copy of the
        snapshot, so cells deleted or merged since the checkpoint come back
        and cells added since are removed.

        Does NOT restart the kernel. Changed and reinserted cells are marked
        stale so they can be re-run incrementally via run_until_clean() or
        manually.
        """
        self._require_loaded()
        if checkpoint_id not in self._checkpoints:
            raise ValueError(f"Unknown checkpoint: {checkpoint_id}")

        ckpt = self._checkpoints[checkpoint_id]
        snapshot_cells = copy.deepcopy(ckpt["cells"])

        # Diff snapshot against the current notebook.
        current_by_id = {
            c.get("id", ""): c for c in self.notebook["cells"]
        }
        snapshot_ids = {c.get("id", "") for c in snapshot_cells}
        changed_cells = []      # present in both, source differs
        reinserted_cells = []   # in snapshot but deleted since the checkpoint
        for snap_cell in snapshot_cells:
            cid = snap_cell.get("id", "")
            if cid in current_by_id:
                if get_cell_source(current_by_id[cid]) != get_cell_source(snap_cell):
                    changed_cells.append(cid)
            else:
                reinserted_cells.append(cid)
        # Cells added since the checkpoint disappear on restore.
        removed_cells = [
            cid for cid in current_by_id if cid not in snapshot_ids
        ]

        # Replace structure wholesale.
        self.notebook["cells"] = snapshot_cells

        # Best-effort: tell the kernel the restored cell order.
        if self.kernel_client:
            try:
                self._notify_structure()
            except Exception as e:
                logger.debug(f"restore: notify_structure failed: {e}")

        # Changed and reinserted cells go through the same edited-cell path:
        # mark stale (kernel [Inst-Edit] if previously executed) and drop
        # stale flowbook bookkeeping.
        for cid in changed_cells + reinserted_cells:
            self._mark_cell_edited(cid)
            self.cell_flowbook_meta.pop(cid, None)
            self.cell_status.pop(cid, None)

        # Cells removed by the restore: clean up their bookkeeping entirely.
        for cid in removed_cells:
            self.executed_cells.discard(cid)
            self.cell_flowbook_meta.pop(cid, None)
            self.cell_status.pop(cid, None)
            self._stale_cells.discard(cid)

        # Best-effort: push the restored notebook to JupyterLab.
        try:
            self._put_contents_api()
        except Exception as e:
            logger.debug(f"restore: Contents API push failed: {e}")

        restored = changed_cells + reinserted_cells
        return {
            "checkpoint_id": checkpoint_id,
            "cells_restored": len(restored),
            "changed_cells": restored,
            "cells_reinserted": reinserted_cells,
            "cells_removed": removed_cells,
        }

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """List all checkpoints."""
        result = []
        for ckpt_id, ckpt in self._checkpoints.items():
            result.append({
                "checkpoint_id": ckpt_id,
                "timestamp": ckpt["timestamp"],
                "cell_count": len(ckpt["cells"]),
            })
        return result

    # ------------------------------------------------------------------
    # Algorithmic refactoring
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Refactoring tools — thin adapters over the unified handlers in
    # flowbook.tools.reproducibility, run via a KernelController. The shared
    # handlers do the algorithm + per-cell staleness/Contents-API batching;
    # these methods only shape the MCP-facing return dicts and preserve MCP's
    # historically tolerant handling of no-op fixes.
    # ------------------------------------------------------------------

    def alpha_rename(
        self, cell_id: str, old_name: str, new_name: str
    ) -> Dict[str, Any]:
        """Rename a variable from cell_id onwards using AST-based rename."""
        self._require_loaded()
        self._refresh_from_contents_api()
        ctrl = KernelController(self)
        try:
            result = _repro.alpha_rename(
                ctrl, cell_id=cell_id, old_name=old_name, new_name=new_name
            )
            modified = result["modified_cells"]
        except NoEffectError:
            modified = []  # MCP reports a no-op rather than erroring
        ctrl.flush()
        return {
            "old_name": old_name,
            "new_name": new_name,
            "modified_cells": modified,
            "total_modified": len(modified),
        }

    def remove_inplace(self, cell_id: str, variable: str) -> Dict[str, Any]:
        """Convert df.method(inplace=True) to df = df.method() in a cell."""
        self._require_loaded()
        self._refresh_from_contents_api()
        ctrl = KernelController(self)
        try:
            result = _repro.remove_inplace(ctrl, cell_id=cell_id, variable=variable)
        except NoEffectError as exc:
            return {"cell_id": cell_id, "error": str(exc)}
        ctrl.flush()
        return {
            "cell_id": cell_id,
            "variable": result["variable"],
            "methods_fixed": result["methods_fixed"],
            "new_source": result["new_source"],
        }

    def insert_deepcopy(self, cell_id: str, variable: str) -> Dict[str, Any]:
        """Insert deepcopy of variable at top of cell, rename downstream."""
        self._require_loaded()
        self._refresh_from_contents_api()
        ctrl = KernelController(self)
        result = _repro.insert_deepcopy(ctrl, cell_id=cell_id, variable=variable)
        ctrl.flush()
        return {
            "cell_id": cell_id,
            "variable": result["variable"],
            "new_name": result["new_name"],
            "modified_downstream": result["modified_downstream"],
        }

    def mark_diagnostic(self, cell_id: str) -> Dict[str, Any]:
        """Add %diagnostic magic to a cell."""
        self._require_loaded()
        self._refresh_from_contents_api()
        ctrl = KernelController(self)
        try:
            result = _repro.mark_diagnostic(ctrl, cell_id=cell_id)
        except NoEffectError:
            return {"cell_id": cell_id, "already_diagnostic": True}
        ctrl.flush()
        return {"cell_id": cell_id, "new_source_preview": result["new_source"][:200]}

    def merge_cells(self, cell_ids: List[str]) -> Dict[str, Any]:
        """Merge multiple cells into the first one."""
        self._require_loaded()
        self._refresh_live_order()
        ctrl = KernelController(self)
        result = _repro.merge_cells(ctrl, cell_ids=cell_ids)
        ctrl.flush()
        self._trace_event(
            "structure", op="merge_cells", cell_ids=list(cell_ids),
            cell_order=self.get_cell_order(),
        )
        return {
            "merged_cell_id": result["merged_cell_id"],
            "cells_removed": result["cells_removed"],
            "new_source_preview": result["new_source"][:300],
            "new_cell_order": result["new_cell_order"],
        }

    def move_cell(self, cell_id: str, after_cell_id: str) -> Dict[str, Any]:
        """Move a cell to after another cell in the notebook."""
        self._require_loaded()
        self._refresh_live_order()
        ctrl = KernelController(self)
        result = _repro.move_cell(ctrl, cell_id=cell_id, after_cell_id=after_cell_id)
        ctrl.flush()
        self._trace_event(
            "structure", op="move_cell", cell_id=cell_id, after_cell_id=after_cell_id,
            cell_order=self.get_cell_order(),
        )
        return {
            "cell_id": cell_id,
            "moved_after": after_cell_id,
            "new_cell_order": result["new_cell_order"],
        }

    def insert_cell(
        self, after_cell_id: str, source: str, cell_type: str = "code"
    ) -> Dict[str, Any]:
        """Insert a new code/markdown cell after another cell."""
        self._require_loaded()
        self._refresh_live_order()
        ctrl = KernelController(self)
        result = _repro.insert_cell(
            ctrl, after_cell_id=after_cell_id, source=source, cell_type=cell_type
        )
        ctrl.flush()
        self._trace_event(
            "structure", op="insert_cell", cell_id=result.get("new_cell_id"),
            after_cell_id=after_cell_id, cell_type=cell_type, source=source,
            cell_order=self.get_cell_order(),
        )
        return result

    def delete_cell(self, cell_id: str) -> Dict[str, Any]:
        """Remove a cell from the notebook."""
        self._require_loaded()
        self._refresh_live_order()
        ctrl = KernelController(self)
        result = _repro.delete_cell(ctrl, cell_id=cell_id)
        ctrl.flush()
        self._trace_event(
            "structure", op="delete_cell", cell_id=cell_id,
            cell_order=self.get_cell_order(),
        )
        return result
