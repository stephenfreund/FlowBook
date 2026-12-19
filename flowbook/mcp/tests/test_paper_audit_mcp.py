"""
Paper-conformance audit: MCP session staleness bookkeeping (shared kernel).

Strict xfails encoding the correct behavior; see AUDIT_REPORT.md (AUDIT-23).
"""
import os
import time

import nbformat
import pytest

from flowbook.kernel.flowbook_client import FlowbookKernelClient


def _mcp_session(tmpdir):
    from flowbook.mcp.session import NotebookSession
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(src) for src in ["x = 1", "y = x + 1", "print(y)"]]
    p = os.path.join(tmpdir, "nb.ipynb")
    nbformat.write(nb, p)
    s = NotebookSession()
    s.load(p)
    s.run_all()
    jl = FlowbookKernelClient(connection_file=s.kernel_manager.connection_file)
    jl.load_connection_file()
    jl.start_channels()
    jl.wait_for_ready(timeout=60)
    jl.set_cell_order(s.get_cell_order())
    return s, jl


def _jl_send(jl, msg):
    mid = jl.send_flowbook_command(msg)
    while True:
        m = jl.get_iopub_msg(timeout=60)
        if (m["parent_header"].get("msg_id") == mid and m["msg_type"] == "status"
                and m["content"]["execution_state"] == "idle"):
            return


@pytest.mark.xfail(strict=True, reason="AUDIT-23: MCP removes the cell named in metadata from its stale set, dropping the cell JupyterLab just edited")
def test_mcp_drops_cell_edited_by_jupyterlab(tmp_path):
    """NotebookSession._process_iopub_msg computes (stale | new) - {cell_id};
    the kernel's cell_edited metadata has cell_id == the edited cell, so MCP
    removes exactly the cell that just became stale."""
    s, jl = _mcp_session(str(tmp_path))
    try:
        A, B, C = s.get_cell_order()
        _jl_send(jl, {"type": "cell_edited", "cell_id": B, "source": "y = x + 1000"})
        time.sleep(0.5)
        s.get_status()
        assert B in s._stale_cells          # kernel reports stale_cells == [B]
    finally:
        jl.stop_channels()
        s.close()


@pytest.mark.xfail(strict=True, reason="AUDIT-23: MCP ignores metadata with cell_id \"\" (structure updates)")
def test_mcp_ignores_structure_metadata(tmp_path):
    """Structure-update metadata has cell_id == '' and is ignored by
    _process_iopub_msg, so staleness caused by a JupyterLab delete/move never
    reaches MCP (get_status says Stale: 0; kernel says [B])."""
    s, jl = _mcp_session(str(tmp_path))
    try:
        A, B, C = s.get_cell_order()
        jl.set_cell_order([B, C])
        _jl_send(jl, {"type": "notebook_structure", "cell_order": [B, C]})
        time.sleep(0.5)
        s.get_status()
        assert B in s._stale_cells
    finally:
        jl.stop_channels()
        s.close()
