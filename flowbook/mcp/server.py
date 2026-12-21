"""
FlowBook MCP Server — exposes notebook reproducibility analysis as MCP tools.

27 tools: 18 core (load/close, list/read/read_all/edit cells, run, run_actionable,
run_actionable_cells, get_flowbook_metadata, status, save,
checkpoint/restore, get_next_actionable) + 6 algorithmic refactoring
(alpha_rename, remove_inplace, insert_deepcopy, mark_diagnostic,
merge_cells, move_cell) + 3 log tools (get_log, save_log, print_log).

Every tool invocation is recorded in a JSON event log (auto-saved to
{notebook_stem}-mcp-log.json on close).
"""

import inspect
import json
import os
import sys
import time as _time
from contextlib import asynccontextmanager
from functools import wraps
from typing import Any

from mcp.server.mcpserver import Context, MCPServer

from flowbook.mcp.session import (
    NotebookSession,
    format_error,
    format_flowbook_meta,
    format_loc,
    format_outputs_text,
)
from flowbook.util.cell_index import index_to_alpha
from flowbook.util.footprint import (
    MAX_RERUNS_PER_CELL,
    RunToCleanGuard,
    format_footprint_change,
)


def _get_session(ctx: Context) -> NotebookSession:
    """Extract the NotebookSession from the MCP lifespan context."""
    return ctx.request_context.lifespan_context["session"]


def _cell_label(session: NotebookSession, cell_id: str) -> str:
    """Position label for display: ``#12`` (1-based place in code-cell order).

    IDs are alpha (``A``, ``AX``) and positions used to be alpha too (``@AY``),
    which drift apart by one after every insert and look alike; agents passed
    the label where an ID was required and overwrote the wrong cell. A numeric
    position cannot be mistaken for an ID.
    """
    order = session.get_cell_order()
    try:
        return f"#{order.index(cell_id) + 1}"
    except ValueError:
        return cell_id


# Cell output shown inline by run_cell/read_cell is capped so a single chatty
# cell can't flood the model's context. Large outputs keep their head AND tail
# (column headers + summary rows survive) with the middle elided behind an
# obvious banner; the full text is always retrievable via get_cell_output.
_OUTPUT_HEAD_CHARS = 2000
_OUTPUT_TAIL_CHARS = 2000


def _format_cell_output(output_text: str, cell_id: str) -> str:
    """Render a cell's output for an MCP result string.

    Returns ``""`` for empty output, ``"\\nOutput:\\n<text>"`` for small output,
    or a head + banner + tail block for large output. The banner makes
    truncation impossible to miss and tells the client how to page the rest.
    """
    text = (output_text or "").strip()
    if not text:
        return ""

    total = len(text)
    if total <= _OUTPUT_HEAD_CHARS + _OUTPUT_TAIL_CHARS:
        return f"\nOutput:\n{text}"

    head = text[:_OUTPUT_HEAD_CHARS]
    tail = text[-_OUTPUT_TAIL_CHARS:]
    hidden = total - _OUTPUT_HEAD_CHARS - _OUTPUT_TAIL_CHARS
    banner = (
        f"\n\n‹‹‹ ⚠ OUTPUT TRUNCATED — {hidden} of {total} chars hidden "
        f"(showing first {_OUTPUT_HEAD_CHARS} + last {_OUTPUT_TAIL_CHARS}). "
        f"Get the full text with "
        f"get_cell_output(cell_id='{cell_id}', offset={_OUTPUT_HEAD_CHARS}) ›››\n\n"
    )
    return f"\nOutput:\n{head}{banner}{tail}"


def _logged_tool(fn):
    """Decorator that logs every tool call to the session event log.

    Captures: tool name, arguments (excluding ctx), result text,
    duration, and any errors. The log is JSON-serializable.
    """
    sig = inspect.signature(fn)
    param_names = [
        p for p in sig.parameters if p != "ctx"
    ]

    @wraps(fn)
    def wrapper(*args, **kwargs):
        # Bind arguments to figure out which is ctx vs tool args
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        ctx = bound.arguments.get("ctx")
        tool_args = {k: v for k, v in bound.arguments.items() if k != "ctx"}

        # Serialize args (handle lists, etc.)
        safe_args = {}
        for k, v in tool_args.items():
            if isinstance(v, (str, int, float, bool, type(None))):
                safe_args[k] = v
            elif isinstance(v, list):
                safe_args[k] = v
            else:
                safe_args[k] = str(v)

        t0 = _time.time()
        error_str = None
        result = None
        try:
            result = fn(*args, **kwargs)
            return result
        except Exception as exc:
            error_str = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            duration_ms = (_time.time() - t0) * 1000
            session = _get_session(ctx) if ctx else None
            if session:
                session.log_event(
                    tool=fn.__name__,
                    args=safe_args,
                    result=result,
                    duration_ms=duration_ms,
                    error=error_str,
                )

    return wrapper


@asynccontextmanager
async def lifespan(server: MCPServer):
    """Manage a single NotebookSession for the server's lifetime."""
    session = NotebookSession()
    try:
        yield {"session": session}
    finally:
        session.close()


mcp = MCPServer(
    "flowbook",
    instructions=(
        "FlowBook MCP server for Jupyter notebook reproducibility analysis. "
        "Load a notebook, run cells, inspect violations, apply fixes, and save."
    ),
    lifespan=lifespan,
)


# =====================================================================
# Core tools (1-14)
# =====================================================================


@mcp.tool()
@_logged_tool
def load_notebook(path: str, ctx: Context) -> str:
    """Load a notebook from disk and start a FlowBook kernel.

    The notebook is normalized (4-char cell IDs) and a FlowBook kernel is
    started with violation reporting enabled. Any previously loaded notebook
    is closed first.

    Args:
        path: Path to a .ipynb file (absolute or relative to cwd).
    """
    session = _get_session(ctx)
    abs_path = os.path.abspath(path)
    result = session.load(abs_path)
    ids = ", ".join(result["cell_ids"])
    joined = " [joined existing kernel]" if result.get("joined_existing") else ""
    live = " [live sync]" if result.get("contents_api_connected") else ""
    return f"Loaded {result['code_cells']} code cells ({result['total_cells']} total){joined}{live}: {ids}"


@mcp.tool()
@_logged_tool
def continue_after_violation(enabled: bool, ctx: Context) -> str:
    """Configure whether violations reject execution or just report.

    When True: violations are reported but execution continues and the
    cell stays CLEAN.  Use this for analysis runs (/basic-run) where you
    want a full picture of all violations without halting.

    When False (default after load): violations cause rollback — the cell
    is rejected and the namespace is restored to pre-execution state.
    Use this for fix runs (/fix-notebook) where you need a clean namespace.

    Args:
        enabled: True to continue after violations, False to reject.
    """
    session = _get_session(ctx)
    session.set_continue_after_violation(enabled)
    mode = "continue (report only)" if enabled else "reject (rollback)"
    return f"Violation mode: {mode}"


@mcp.tool()
@_logged_tool
def close_notebook(ctx: Context) -> str:
    """Close the current notebook and shutdown the kernel."""
    session = _get_session(ctx)
    if not session.is_loaded:
        return "No notebook is loaded."
    path = session.notebook_path
    session.close()
    return f"Closed: {path}"


@mcp.tool()
@_logged_tool
def list_cells(ctx: Context) -> str:
    """List all cells with index, ID, type, first line, and status.

    Status is one of: unexecuted, ok, error, stale.
    """
    session = _get_session(ctx)
    session._require_loaded()
    session.refresh_from_jupyter()
    lines = []
    code_idx = 0
    for cell in session.notebook["cells"]:
        cid = cell.get("id", "?")
        ctype = cell.get("cell_type", "?")
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        first_line = source.split("\n")[0][:60] if source.strip() else "(empty)"

        if ctype == "code":
            label = index_to_alpha(code_idx)
            if cid in session._stale_cells:
                status = "stale"
            elif session.cell_status.get(cid) == "error":
                status = "error"
            elif cid in session.executed_cells:
                status = "ok"
            else:
                status = "—"

            fb_meta = session.cell_flowbook_meta.get(cid, {})
            viol = " !" if fb_meta.get("errors") else ""

            lines.append(f"{label} [{cid}] {status}{viol}: {first_line}")
            code_idx += 1
        else:
            lines.append(f"[ ] {cid} ({ctype}): {first_line}")

    return "\n".join(lines)


@mcp.tool()
@_logged_tool
def get_all_cell_sources(ctx: Context) -> str:
    """Return the source code of all code cells in one response.

    Each cell is shown with its position (#n), its ID in brackets, and status,
    separated by clear boundary markers. Tools take the ID, never the position. This is much cheaper than calling get_cell
    for each cell individually when you need to see the full notebook.
    """
    session = _get_session(ctx)
    session._require_loaded()
    session.refresh_from_jupyter()
    cell_order = session.get_cell_order()
    if not cell_order:
        return "No code cells in notebook."

    parts = []
    for idx, cid in enumerate(cell_order):
        label = f"#{idx + 1}"
        _, cell = session._find_cell(cid)
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)

        if cid in session._stale_cells:
            status = "stale"
        elif session.cell_status.get(cid) == "error":
            status = "error"
        elif cid in session.executed_cells:
            status = "ok"
        else:
            status = "—"

        parts.append(f"── {label} [{cid}] ({status}) ──\n{source}")

    return "\n\n".join(parts)


@mcp.tool()
@_logged_tool
def read_cell(cell_id: str, ctx: Context) -> str:
    """Read a cell's full source code, outputs, and flowbook metadata.

    Args:
        cell_id: The 4-character cell ID.
    """
    session = _get_session(ctx)
    result = session.get_cell(cell_id)
    label = _cell_label(session, cell_id)

    line = f"{label} [{result['cell_id']}] ({result.get('status', '?')})"
    line += f"\n>>> {result['source']}"

    line += _format_cell_output(result.get("outputs_text", ""), result["cell_id"])

    if "flowbook" in result:
        line += f"\n{result['flowbook']}"

    return line


@mcp.tool()
@_logged_tool
def get_cell_output(
    cell_id: str, ctx: Context, offset: int = 0, limit: int = 4000
) -> str:
    """Page through a cell's full, untruncated output text.

    run_cell / run_actionable_cell / read_cell show only a head+tail preview of
    large outputs. Use this to retrieve the rest: it returns ``limit`` chars of
    the full output starting at ``offset``, with the total length and the next
    offset so you can walk the whole thing.

    Args:
        cell_id: The cell ID.
        offset: 0-based character offset to start from (default 0).
        limit: Max characters to return (default 4000).
    """
    session = _get_session(ctx)
    label = _cell_label(session, cell_id)
    result = session.get_cell(cell_id)  # raises ValueError if the cell is absent
    full = (result.get("outputs_text", "") or "").strip()
    total = len(full)

    if total == 0:
        return f"Cell {label} [{cell_id}] has no output."
    if limit <= 0:
        return "limit must be positive."
    offset = max(0, offset)
    if offset >= total:
        return f"offset {offset} is past end of output ({total} chars total)."

    chunk = full[offset : offset + limit]
    end = offset + len(chunk)
    header = f"Output of {label} [{cell_id}] — chars {offset}–{end} of {total}"
    if end < total:
        header += f" (more: get_cell_output(cell_id='{cell_id}', offset={end}))"
    return f"{header}\n{chunk}"


@mcp.tool()
@_logged_tool
def get_next_actionable_cell(ctx: Context) -> str:
    """Get the first cell that needs attention.

    Priority: runtime error > reproducibility violation > stale > unexecuted.
    Returns the cell's source, ID, and reason it needs attention.
    Returns "all clean" if every cell is executed and clean.
    """
    session = _get_session(ctx)
    result = session.get_next_actionable()
    if result is None:
        return "All clean."

    label = _cell_label(session, result['cell_id'])
    line = f"{label} [{result['cell_id']}]: {result['reason']}"
    if "violation_summary" in result:
        line += f" — {result['violation_summary']}"
    line += f"\n>>> {result['source']}"

    return line


@mcp.tool()
@_logged_tool
def edit_cell_source(cell_id: str, new_source: str, ctx: Context) -> str:
    """Replace a cell's source code.

    If the cell was previously executed, it is automatically marked stale
    in the FlowBook kernel (matching the frontend's edit detection behavior).

    Args:
        cell_id: The 4-character cell ID.
        new_source: The new source code for the cell.
    """
    session = _get_session(ctx)
    result = session.edit_cell(cell_id, new_source)
    label = _cell_label(session, cell_id)
    stale_note = " (marked stale)" if result["marked_stale"] else ""
    return (
        f"Updated cell {label} [{result['cell_id']}]{stale_note}\n"
        f"New source preview: {result['new_source_preview']}"
    )


@mcp.tool()
@_logged_tool
def run_cell(cell_id: str, ctx: Context) -> str:
    """Execute a single cell and return outputs + flowbook metadata.

    Args:
        cell_id: The cell ID to execute.
    """
    session = _get_session(ctx)
    result = session.run_cell(cell_id)
    label = _cell_label(session, cell_id)

    line = f"{label} [{result['cell_id']}]: {result['status']}"
    if result.get("error_message"):
        line += f" — {result['error_message']}"

    line += _format_cell_output(result.get("outputs_text", ""), result["cell_id"])

    if "flowbook" in result:
        line += f"\n{result['flowbook']}"

    return line


@mcp.tool()
@_logged_tool
def run_all_cells(ctx: Context) -> str:
    """Execute all code cells top-to-bottom with reproducibility tracking.

    Returns per-cell results with flowbook metadata, an aggregate violation
    list, and the final stale cell list. Stops on the first runtime error.
    """
    session = _get_session(ctx)
    result = session.run_all()
    n = result["total_executed"]
    total = result["total_code_cells"]
    violations = result["violations"]
    stale = result["stale_cells"]
    status = result["status"]

    line = f"Executed {n}/{total} code cells"
    if status == "error":
        line += " (stopped on error)"
    line += f" | {len(violations)} violations | {len(stale)} stale"

    if violations:
        for e in violations:
            etype = e.get("error_type", "?")
            cid = e.get("cell_id", "?")
            label = _cell_label(session, cid)
            locs = e.get("locations", [])
            loc_str = ", ".join(format_loc(l) for l in locs) if locs else ""
            line += f"\n  {label} [{cid}]: {etype}"
            if loc_str:
                line += f" [{loc_str}]"

    return line


@mcp.tool()
@_logged_tool
def run_from(cell_id: str, ctx: Context) -> str:
    """Run from a cell through the end of the notebook, stopping on error.

    Executes cell_id and all subsequent non-empty code cells in order.
    Stops on the first runtime error or rejected violation.

    Args:
        cell_id: Cell ID to start from.
    """
    session = _get_session(ctx)
    result = session.run_from(cell_id)
    start_label = _cell_label(session, cell_id)
    n = len(result["executed"])
    v = len(result["violations"])
    s = result["stale_remaining"]
    sk = result["skipped"]
    line = f"Ran {n} cells from {start_label} [{cell_id}]"
    if sk:
        line += f" ({sk} clean skipped)"
    if result["error_cell"]:
        err_label = _cell_label(session, result['error_cell'])
        line += f" | error at {err_label} [{result['error_cell']}]"
    line += f" | {v} violations | {s} stale"
    if result["violations"]:
        for e in result["violations"]:
            etype = e.get("error_type", "?")
            cid = e.get("cell_id", "?")
            label = _cell_label(session, cid)
            locs = e.get("locations", [])
            loc_str = ", ".join(format_loc(l) for l in locs) if locs else ""
            line += f"\n  {label} [{cid}]: {etype}"
            if loc_str:
                line += f" [{loc_str}]"
    return line


@mcp.tool()
@_logged_tool
def get_flowbook_metadata(cell_id: str, ctx: Context) -> str:
    """Return reproducibility metadata for a specific cell.

    Shows read/write locations, errors, staleness, and timing information
    from the cell's most recent execution.

    Args:
        cell_id: The 4-character cell ID.
    """
    session = _get_session(ctx)
    session._require_loaded()
    label = _cell_label(session, cell_id)
    meta = session.cell_flowbook_meta.get(cell_id)
    if meta is None:
        return f"Cell {label} [{cell_id}] has not been executed yet — no metadata available."
    return f"{label} [{cell_id}]:\n{format_flowbook_meta(meta)}"


@mcp.tool()
@_logged_tool
def run_actionable_cell(ctx: Context) -> str:
    """Find and run the next actionable cell.

    Finds the first cell needing attention (error > violation > stale >
    unexecuted), runs it, and returns the result. Returns "All clean" if
    no cells need attention.
    """
    session = _get_session(ctx)
    next_id = session.get_next_actionable_cell_id()
    if next_id is None:
        return "All clean — no actionable cells."
    label = _cell_label(session, next_id)
    result = session.run_cell(next_id)

    line = f"Ran {label} [{result['cell_id']}]: {result['status']}"
    if result.get("error_message"):
        line += f" — {result['error_message']}"

    line += _format_cell_output(result.get("outputs_text", ""), result["cell_id"])

    if "flowbook" in result:
        line += f"\n{result['flowbook']}"

    return line


@mcp.tool()
@_logged_tool
def run_actionable_cells(ctx: Context) -> str:
    """Run all actionable cells in sequence until the notebook is clean.

    Implements the RunToClean algorithm from the formal development:
    repeatedly execute the first cell that needs execution in notebook
    order, recording the set of cells already executed this call. If a
    cell is executed a second time and marks an earlier cell stale
    (it dropped a write that the earlier cell must now restore), the
    loop may never terminate, so it emits a warning at that cell and
    continues; the sweep stops with a potential non-termination error
    only once a cell has run more than MAX_RERUNS_PER_CELL times.
    Also stops on:
    - Hard errors (execution exceptions): always stops
    - Violations: stops only if continue_after_violation is False

    Deterministic cells never trigger the warning, and neither do cells
    that write varying values (e.g. random numbers) to a fixed set of
    variables — a rerun marks backward only when the set of variables
    it writes shrinks, never because values changed.

    Returns a summary with the number of cells run and the final status.
    """
    session = _get_session(ctx)
    session._require_loaded()

    cells_ran = []
    violations_seen = []
    error_cell = None
    guard = RunToCleanGuard()
    nontermination = None
    rerun_warnings = []
    warned_cells = set()
    # The per-cell cap is the primary stop for rerun instability; this
    # global cap is a backstop for many-cell rerun cycles.
    n_cells = len(session.get_cell_order())
    max_runs = max(25, n_cells * (n_cells + 3))

    while len(cells_ran) < max_runs:
        next_id = session.get_next_run_target()
        if next_id is None:
            break

        result = session.run_cell(next_id)
        label = _cell_label(session, next_id)
        cells_ran.append(f"{label} [{next_id}]")

        # Check for hard error — always stop
        if result.get("status") == "error":
            error_cell = next_id
            break

        # Check for violations — stop if continue_after_violation is False
        # (a rejected run is rolled back, so its footprint is not recorded)
        fb_meta = session.cell_flowbook_meta.get(next_id, {})
        errors = fb_meta.get("errors", [])
        if errors and not session._continue_after_violation:
            for e in errors:
                violations_seen.append({"cell_id": next_id, **e})
            break

        # RunToClean check: a re-executed cell marking an earlier cell
        # stale means the sweep may never terminate — warn and continue.
        report = guard.note_run(next_id, fb_meta, session.get_cell_order())
        if report is not None:
            warned_cells.add(next_id)
            marked = ", ".join(
                f"{_cell_label(session, m)} [{m}]"
                for m in report["backward_stale"]
            )
            warning = (
                f"warning: rerun of {label} [{next_id}] re-marked {marked} "
                f"stale (run {report['run_count']}/{MAX_RERUNS_PER_CELL}); "
                "continuing"
            )
            if "prev_writes" in report:
                warning += (
                    f". {format_footprint_change(report).capitalize()}."
                )
            rerun_warnings.append(warning)

        # Per-cell run cap: the hard stop for potential non-termination.
        if guard.cap_exceeded(next_id):
            nontermination = {
                "cell_id": next_id,
                "label": label,
                "run_count": guard.run_count(next_id),
                **(report or {}),
            }
            break

        if errors:
            for e in errors:
                violations_seen.append({"cell_id": next_id, **e})

    # Build summary
    n = len(cells_ran)
    line = f"Ran {n} cells"
    if error_cell:
        err_label = _cell_label(session, error_cell)
        line += f" | error at {err_label} [{error_cell}]"
    line += f" | {len(violations_seen)} violations"

    # Final status from get_status
    status = session.get_status()
    stale_count = len(status["stale_cells"])
    line += f" | {stale_count} stale"

    for warning in rerun_warnings:
        line += f"\n{warning}"

    if nontermination:
        cid = nontermination["cell_id"]
        count = nontermination["run_count"]
        line += (
            f"\nPOTENTIAL NON-TERMINATION at {nontermination['label']} [{cid}]: "
            f"this cell ran {count} times in one sweep "
            f"(limit {MAX_RERUNS_PER_CELL})"
        )
        if cid in warned_cells:
            marked = ", ".join(
                f"{_cell_label(session, m)} [{m}]"
                for m in nontermination.get("backward_stale", [])
            )
            line += (
                f" and its re-runs kept marking earlier cell(s) {marked} "
                "stale, so repeatedly running stale cells may never make "
                "the notebook clean."
            )
            if "prev_writes" in nontermination:
                line += (
                    f" {format_footprint_change(nontermination).capitalize()}."
                )
            line += (
                " Varying values are fine, but the set of variables a cell "
                "reads and writes must be the same on every run. "
                "Rerun to retry."
            )
        elif warned_cells:
            line += (
                " without the notebook reaching a clean state; the "
                "warnings above name the cell(s) whose re-runs kept "
                "marking earlier cells stale. Rerun to retry."
            )
        else:
            line += (
                " without the notebook reaching a clean state "
                "(possible untracked nondeterminism). Rerun to retry."
            )
    elif error_cell is None and not violations_seen and stale_count == 0:
        line += "\nAll clean!"
    elif len(cells_ran) >= max_runs and stale_count > 0:
        line += (
            f"\nStopped after {max_runs} runs without reaching a clean state "
            "(possible untracked nondeterminism)."
        )

    if violations_seen:
        for e in violations_seen:
            cid = e.get("cell_id", "?")
            vlabel = _cell_label(session, cid)
            etype = e.get("error_type", "?")
            locs = e.get("locations", [])
            loc_str = ", ".join(format_loc(l) for l in locs) if locs else ""
            line += f"\n  {vlabel} [{cid}]: {etype}"
            if loc_str:
                line += f" [{loc_str}]"

    if cells_ran:
        line += f"\nCells: {', '.join(cells_ran)}"

    return line


@mcp.tool()
@_logged_tool
def get_status(ctx: Context) -> str:
    """Get the notebook's current reproducibility status.

    Shows: which cells are stale (with reasons), current violations,
    execution counts. Does not run anything — reads from accumulated state.
    """
    session = _get_session(ctx)
    result = session.get_status()
    n_exec = result["executed"]
    n_total = result["total_code_cells"]
    violations = result["violations"]
    stale = result["stale_cells"]

    line = f"{n_exec}/{n_total} executed | {len(violations)} violations | {len(stale)} stale"

    if violations:
        for v in violations:
            etype = v.get("error_type", "?")
            cid = v.get("cell_id", "?")
            label = _cell_label(session, cid)
            locs = v.get("locations", [])
            loc_str = ", ".join(format_loc(l) for l in locs) if locs else ""
            line += f"\n  {label} [{cid}]: {etype}"
            if loc_str:
                line += f" [{loc_str}]"

    if stale:
        for cid, reasons in stale.items():
            label = _cell_label(session, cid)
            reason_strs = []
            for r in reasons:
                rtype = r.get("type", "?")
                loc = r.get("loc", "")
                s = rtype
                if loc:
                    s += f": {loc}"
                reason_strs.append(s)
            line += f"\n  {label} [{cid}] stale: {', '.join(reason_strs)}"

    return line


@mcp.tool()
@_logged_tool
def save_notebook(ctx: Context, path: str = "") -> str:
    """Save the notebook to disk.

    Args:
        path: Output path. If empty, saves to the original path.
    """
    session = _get_session(ctx)
    save_path = path if path else None
    saved = session.save(save_path)
    return f"Saved: {saved}"


@mcp.tool()
@_logged_tool
def get_notebook_path(ctx: Context) -> str:
    """Return the currently loaded notebook's file path."""
    session = _get_session(ctx)
    if not session.is_loaded:
        return "No notebook is loaded."
    return session.notebook_path


@mcp.tool()
@_logged_tool
def checkpoint(ctx: Context) -> str:
    """Create a snapshot of the current notebook state.

    Captures all cells (sources AND structure) so you can restore later if
    a fix attempt makes things worse. Returns a checkpoint ID to use with
    restore().
    """
    session = _get_session(ctx)
    ckpt_id = session.checkpoint()
    return f"Checkpoint created: {ckpt_id}"


@mcp.tool()
@_logged_tool
def restore(checkpoint_id: str, ctx: Context) -> str:
    """Restore the notebook to a previous checkpoint.

    Reverts both cell sources and notebook structure to the snapshot:
    cells deleted or merged since the checkpoint are reinserted in their
    original positions, and cells added since are removed. The kernel is
    NOT restarted. Changed and reinserted cells are marked stale so they
    can be re-run incrementally.

    Args:
        checkpoint_id: The checkpoint ID returned by checkpoint().
    """
    session = _get_session(ctx)
    result = session.restore(checkpoint_id)
    changed = ", ".join(result["changed_cells"]) or "none"
    return f"Restored {result['cells_restored']} cells (stale: {changed})"


@mcp.tool()
@_logged_tool
def list_checkpoints(ctx: Context) -> str:
    """List all saved checkpoints."""
    session = _get_session(ctx)
    ckpts = session.list_checkpoints()
    if not ckpts:
        return "No checkpoints saved."
    lines = []
    for c in ckpts:
        lines.append(f"  {c['checkpoint_id']} (cells: {c['cell_count']})")
    return "Checkpoints:\n" + "\n".join(lines)


# =====================================================================
# Algorithmic refactoring tools (15-20)
# =====================================================================


@mcp.tool()
@_logged_tool
def alpha_rename(cell_id: str, old_name: str, new_name: str, ctx: Context) -> str:
    """Rename a variable from a cell onwards using AST-based transformation.

    This is the primary fix for backward mutations and variable reuse.
    Renames all occurrences of old_name to new_name in the target cell
    and every code cell after it in the notebook. Uses AST parsing for
    reliability (won't miss references in comprehensions, f-strings, etc.).

    Args:
        cell_id: Cell ID where renaming starts.
        old_name: Current variable name to rename.
        new_name: New variable name.
    """
    session = _get_session(ctx)
    result = session.alpha_rename(cell_id, old_name, new_name)
    label = _cell_label(session, cell_id)
    if result["total_modified"] == 0:
        return f"No occurrences of '{old_name}' found from cell {label} [{cell_id}] onwards."
    mod_labels = [f"{_cell_label(session, c)} [{c}]" for c in result['modified_cells']]
    return (
        f"Renamed '{result['old_name']}' → '{result['new_name']}'\n"
        f"Modified {result['total_modified']} cells: {', '.join(mod_labels)}"
    )


@mcp.tool()
@_logged_tool
def remove_inplace(cell_id: str, variable: str, ctx: Context) -> str:
    """Convert df.method(inplace=True) to df = df.method() in a cell.

    This fixes UNRECOVERABLE_MUTATION violations caused by pandas inplace
    operations. Uses AST transformation with regex fallback.

    Args:
        cell_id: Cell ID containing the inplace operation.
        variable: The DataFrame variable name (e.g., "df").
    """
    session = _get_session(ctx)
    result = session.remove_inplace(cell_id, variable)
    if "error" in result:
        return f"Error: {result['error']}"
    label = _cell_label(session, result['cell_id'])
    return (
        f"Removed inplace=True for '{result['variable']}' in cell {label} [{result['cell_id']}]\n"
        f"Methods fixed: {', '.join(result['methods_fixed'])}\n"
        f"New source:\n{result['new_source']}"
    )


@mcp.tool()
@_logged_tool
def insert_deepcopy(cell_id: str, variable: str, ctx: Context) -> str:
    """Insert a deepcopy of a variable at the top of a cell and rename downstream.

    Inserts `import copy; {var}_copy = copy.deepcopy({var})` and renames
    all uses of the variable in the target cell and all downstream cells.
    Useful for in-place variable reassignment.

    Args:
        cell_id: Cell ID where the copy should be inserted.
        variable: Variable name to copy.
    """
    session = _get_session(ctx)
    result = session.insert_deepcopy(cell_id, variable)
    label = _cell_label(session, result['cell_id'])
    downstream = result.get("modified_downstream", [])
    ds_labels = [f"{_cell_label(session, c)} [{c}]" for c in downstream] if downstream else []
    return (
        f"Inserted deepcopy: {result['variable']} → {result['new_name']} in cell {label} [{result['cell_id']}]\n"
        f"Downstream cells renamed: {', '.join(ds_labels) if ds_labels else 'none'}"
    )


@mcp.tool()
@_logged_tool
def mark_diagnostic(cell_id: str, ctx: Context) -> str:
    """Add %diagnostic magic to a cell to exclude it from tracking.

    Use this for inspection/visualization cells (e.g., df.info(), df.head())
    that read variables but don't contribute to computation. This prevents
    them from creating false backward mutation violations.

    Args:
        cell_id: Cell ID to mark as diagnostic.
    """
    session = _get_session(ctx)
    result = session.mark_diagnostic(cell_id)
    label = _cell_label(session, cell_id)
    if result.get("already_diagnostic"):
        return f"Cell {label} [{cell_id}] is already marked as diagnostic."
    return f"Marked cell {label} [{cell_id}] as diagnostic.\nPreview: {result['new_source_preview']}"


@mcp.tool()
@_logged_tool
def merge_cells(cell_ids: list[str], ctx: Context) -> str:
    """Merge multiple cells into the first one.

    Concatenates the source code of all specified cells into the first cell
    and removes the rest from the notebook. Useful for consolidating
    tightly coupled steps that transform the same variable in turn.

    Args:
        cell_ids: List of cell IDs to merge (in notebook order).
    """
    session = _get_session(ctx)
    result = session.merge_cells(cell_ids)
    merged_label = _cell_label(session, result['merged_cell_id'])
    removed_labels = [f"{_cell_label(session, c)} [{c}]" for c in result['cells_removed']]
    return (
        f"Merged into cell {merged_label} [{result['merged_cell_id']}]\n"
        f"Removed cells: {', '.join(removed_labels)}\n"
        f"New source preview:\n{result['new_source_preview']}"
    )


@mcp.tool()
@_logged_tool
def move_cell(cell_id: str, after_cell_id: str, ctx: Context) -> str:
    """Move a cell to after another cell in the notebook.

    Useful for moving diagnostic/inspection cells after transformations
    to resolve backward mutation violations.

    Args:
        cell_id: Cell ID to move.
        after_cell_id: Cell ID to place it after.
    """
    session = _get_session(ctx)
    result = session.move_cell(cell_id, after_cell_id)
    moved_label = _cell_label(session, result['cell_id'])
    after_label = _cell_label(session, result['moved_after'])
    order_labels = [f"{_cell_label(session, c)}" for c in result['new_cell_order']]
    return (
        f"Moved cell {moved_label} [{result['cell_id']}] to after {after_label} [{result['moved_after']}]\n"
        f"New cell order: {', '.join(order_labels)}"
    )


@mcp.tool()
@_logged_tool
def insert_cell(
    after_cell_id: str, source: str, ctx: Context, cell_type: str = "code"
) -> str:
    """Insert a new cell directly after another cell.

    Use this to build up a notebook from a conversation: add a code cell with
    analysis or a markdown cell with narration/conclusions. The new cell is
    inserted unrun; execute it with run_cell when ready.

    Args:
        after_cell_id: Cell ID to insert after (may be a code OR markdown cell).
        source: Source content for the new cell.
        cell_type: 'code' (default) or 'markdown'.
    """
    session = _get_session(ctx)
    result = session.insert_cell(after_cell_id, source, cell_type=cell_type)
    after_label = _cell_label(session, after_cell_id)
    return (
        f"Inserted {result['cell_type']} cell [{result['new_cell_id']}] "
        f"after {after_label} [{result['after_cell_id']}]"
    )


@mcp.tool()
@_logged_tool
def delete_cell(cell_id: str, ctx: Context) -> str:
    """Delete a cell from the notebook.

    Use this to remove an exploratory cell that turned out to be a dead end
    (typically after restoring a checkpoint). Distil the rejected approach into
    a markdown note rather than leaving dead code behind.

    Args:
        cell_id: The cell ID to remove.
    """
    session = _get_session(ctx)
    label = _cell_label(session, cell_id)
    result = session.delete_cell(cell_id)
    return f"Deleted cell {label} [{result['cell_id']}]"


# =====================================================================
# Log tool (21)
# =====================================================================


@mcp.tool()
@_logged_tool
def get_log(ctx: Context) -> str:
    """Return the full session event log as JSON.

    Every tool call is recorded with: sequence number, timestamp, elapsed
    time, tool name, arguments, result (truncated), and duration. The log
    is also auto-saved to {notebook}-mcp-log.json when the session closes.
    """
    session = _get_session(ctx)
    events = session.get_event_log()
    if not events:
        return "No events logged yet."
    return json.dumps(events, indent=2, default=str)


@mcp.tool()
@_logged_tool
def save_log(ctx: Context, path: str = "") -> str:
    """Save the session event log to a JSON file.

    Args:
        path: Output path. If empty, saves to {notebook_stem}-mcp-log.json.
    """
    session = _get_session(ctx)
    save_path = path if path else None
    saved = session.save_event_log(save_path)
    return f"Log saved: {saved} ({len(session.get_event_log())} events)"


@mcp.tool()
@_logged_tool
def print_log(ctx: Context) -> str:
    """Print the session event log in a human-readable format.

    Shows a compact timeline of every tool call with elapsed time, duration,
    tool name, and a short result summary.
    """
    session = _get_session(ctx)
    events = session.get_event_log()
    if not events:
        return "No events logged yet."

    lines = [f"{len(events)} events:"]

    for e in events:
        seq = e.get("seq", "?")
        elapsed = e.get("elapsed_s", 0)
        dur_ms = e.get("duration_ms", 0)
        tool = e.get("tool", "?")
        err = e.get("error")

        if err:
            result_str = f"ERROR: {err[:60]}"
        else:
            raw = e.get("result", "")
            if isinstance(raw, str):
                first = next((l.strip() for l in raw.split("\n") if l.strip()), "")
                result_str = first[:60]
            else:
                result_str = str(raw)[:60]

        prefix = "!" if err else " "
        lines.append(f"{prefix}{seq} {elapsed:>5.1f}s {dur_ms:>5.0f}ms {tool} → {result_str}")

    return "\n".join(lines)


# =====================================================================
# Entry point
# =====================================================================


def main():
    """Entry point for the flowbook_mcp console script."""
    # stdout is the JSON-RPC channel of the stdio transport: FlowBook's own
    # log and timing lines (including the timing summary written at exit) go
    # to stderr instead.
    from flowbook.util.output import output

    output.set_stream(sys.stderr)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
