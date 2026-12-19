"""
Paper-conformance audit: kernel-side protocol regression tests.

Strict xfails encoding the correct behavior; see AUDIT_REPORT.md. The frontend
counterparts are in src/flowbook/tests/audit_repros.spec.ts.
"""
import pytest

from flowbook.kernel.flowbook_client import FlowbookKernelClient
from flowbook.kernel.tests.test_conformance_realkernel import Session


def query_stale(s):
    """Kernel's authoritative stale set via the 'sync' protocol message."""
    s._drain()
    s.kc.set_cell_order(s.order)
    mid = s.kc.send_flowbook_command({"type": "sync"})
    stale = None
    while True:
        m = s.kc.get_iopub_msg(timeout=60)
        if m["parent_header"].get("msg_id") != mid:
            continue
        if m["msg_type"] == "flowbook_update":
            fb = m["content"].get("flowbook", {})
            if fb.get("type") == "metadata":
                stale = fb["stale_cells"]
        if m["msg_type"] == "status" and m["content"]["execution_state"] == "idle":
            return stale


@pytest.fixture
def sessions():
    made = []
    yield lambda cells: made.append(Session(cells)) or made[-1]
    for s in made:
        s.close()


@pytest.mark.xfail(strict=True, reason="AUDIT-20: a cell that raises skips the enforcer; without cell_edited it stays CLEAN with its old read/write sets")
def test_exception_in_rerun_of_new_source_leaves_cell_clean(sessions):
    """Kernel skips the enforcer when a cell raises; if the client did not
    (yet) send cell_edited -- 1 s debounce, moved cell, background tab, reload,
    or any non-FlowBook client -- the cell stays CLEAN with its OLD R/W while
    showing new source + traceback.  All-clean but inconsistent."""
    s = sessions({"A": "x = 1", "B": "y = x + 1", "C": "print(y)"})
    for c in "ABC":
        s.run(c)
    s.cells["B"] = "y = x + 100\nraise ValueError('boom')"   # no cell_edited
    s.run("B")
    stale = query_stale(s)
    fresh = sessions(s.cells)
    for c in "ABC":
        fresh.run(c)
    # Today: stale == [] and C shows '2' while a fresh run gives NameError.
    assert stale != [] or s.outputs == fresh.outputs


@pytest.mark.xfail(strict=True, reason="AUDIT-21: _execute_without_enforcer drops writes without BackwardStale")
def test_comment_only_rerun_skips_backward_staleness(sessions):
    """_execute_without_enforcer (empty/comment-only/!shell/%diagnostic/
    allow-listed magic) only propagates FORWARD staleness for dropped writes;
    the earlier writer of x is not marked stale (paper: BackwardStale)."""
    s = sessions({"A": "x = 1", "B": "x = 2", "C": "print(x)"})
    for c in "ABC":
        s.run(c)
    s.run("B", "# x = 2")          # with cell_edited, exactly as the frontend
    s.run("C")
    stale = query_stale(s)
    fresh = sessions(s.cells)
    for c in "ABC":
        fresh.run(c)
    # Today: stale == [], C shows '2', fresh run shows '1'.
    assert stale != [] or s.outputs == fresh.outputs



@pytest.mark.xfail(strict=True, reason="AUDIT-22: the kernel adopts whichever client's cell order arrives last; a stale order from a second client silently undoes a move")
def test_second_client_stale_order_silently_reverts_move(sessions):
    """Shared kernel: last notebook_structure wins.  JupyterLab moves reader R
    above writer W (kernel correctly marks R stale); MCP, with a stale copy
    (order W,R), runs R and its cell_order resets the kernel's order -> R is
    CLEAN, JupyterLab is told stale_cells == [] although in the user's
    notebook R reads y defined below it."""
    s = sessions({"W": "y = 1", "R": "print(y)"})
    s.run("W"); s.run("R")
    s.order = ["R", "W"]
    s.kc.set_cell_order(s.order)
    s.kc.send_flowbook_command({"type": "notebook_structure", "cell_order": s.order})
    s._drain()
    mcp = FlowbookKernelClient(connection_file=s.km.connection_file)
    mcp.load_connection_file(); mcp.start_channels(); mcp.wait_for_ready(timeout=60)
    try:
        mcp.set_cell_order(["W", "R"])            # MCP's stale view
        mid = mcp.execute("print(y)", cell_id="R")
        stale_reported = None
        while True:
            m = mcp.get_iopub_msg(timeout=60)
            if m["parent_header"].get("msg_id") != mid:
                continue
            if m["msg_type"] == "flowbook_update" and m["content"]["flowbook"].get("type") == "metadata":
                stale_reported = m["content"]["flowbook"]["stale_cells"]
            if m["msg_type"] == "status" and m["content"]["execution_state"] == "idle":
                break
        # This metadata is broadcast to JupyterLab too (order R,W on screen).
        assert stale_reported and "R" in stale_reported
    finally:
        mcp.stop_channels()
