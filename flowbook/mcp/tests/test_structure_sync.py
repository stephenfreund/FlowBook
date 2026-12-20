"""MCP <-> kernel cell-order and stale-set synchronisation.

- AUDIT-23 (plan 5.5): every ``metadata`` message, including ``cell_id == ""``
  structure updates and ``cell_edited`` replies, carries the kernel's absolute
  stale set; MCP adopts it.
- AUDIT-22 (plan 5.6): before every execute and structure send, MCP re-reads
  the live order from the Contents API, so a JupyterLab move it has not seen
  is not reverted by its stale copy of the order.
- Plan 5.8: ``move_cell`` sends the new order to the kernel, which applies its
  move rule (a reader moved above its writer becomes stale).
"""
import copy
import os
import time
from unittest.mock import MagicMock, patch

import nbformat
import pytest

from flowbook.kernel.flowbook_client import FlowbookKernelClient
from flowbook.mcp.session import NotebookSession
from flowbook.server.kernel_helper import KernelHelper, extract_flowbook_metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _code_cell(cell_id, source):
    return {
        "id": cell_id, "cell_type": "code", "source": source,
        "metadata": {}, "outputs": [], "execution_count": None,
    }


def _fb_update(data, parent_type="execute_request"):
    """A flowbook_update IOPub message in the shape the kernel sends."""
    return {
        "msg_type": "flowbook_update",
        "header": {"msg_type": "flowbook_update"},
        "parent_header": {"msg_id": "foreign", "msg_type": parent_type},
        "content": {"flowbook": data},
    }


def _real_session(tmpdir, sources):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(src) for src in sources]
    p = os.path.join(tmpdir, "nb.ipynb")
    nbformat.write(nb, p)
    s = NotebookSession()
    s.load(p)
    return s


def _second_client(s):
    """A second ZMQ client on the shared kernel (stands in for JupyterLab)."""
    jl = FlowbookKernelClient(connection_file=s.kernel_manager.connection_file)
    jl.load_connection_file()
    jl.start_channels()
    jl.wait_for_ready(timeout=60)
    return jl


def _jl_send(jl, msg):
    mid = jl.send_flowbook_command(msg)
    while True:
        m = jl.get_iopub_msg(timeout=60)
        if (m["parent_header"].get("msg_id") == mid and m["msg_type"] == "status"
                and m["content"]["execution_state"] == "idle"):
            return


def _kernel_view(s):
    """The kernel's authoritative (stale_cells, cell_order) via 'sync'."""
    result = KernelHelper.execute_code(
        s.kernel_client, "", timeout=30, store_history=False,
        flowbook_msg={"type": "sync"},
    )
    fb = extract_flowbook_metadata(result)
    assert fb is not None, "kernel sent no metadata for sync"
    return set(fb.get("stale_cells") or []), list(fb.get("cell_order") or [])


def _attach_fake_contents_api(s, monkeypatch):
    """Point the session at a fake Contents API; return the live notebook dict
    the fake serves (mutate it to simulate JupyterLab edits)."""
    live = copy.deepcopy(s.notebook)
    s._jupyter_server_url = "http://fake-jupyter"
    s._jupyter_contents_path = "nb.ipynb"
    s._push_pending = False
    monkeypatch.setattr(s, "_fetch_contents_api", lambda: copy.deepcopy(live))
    monkeypatch.setattr(s, "_put_contents_api", lambda: None)
    return live


# ---------------------------------------------------------------------------
# AUDIT-23: absolute stale set (unit, no kernel)
# ---------------------------------------------------------------------------

class TestAbsoluteStaleSet:
    def _session(self):
        s = NotebookSession()
        s.notebook = {"cells": [_code_cell(c, "pass") for c in "ABC"]}
        return s

    def test_structure_metadata_replaces_stale_set(self):
        s = self._session()
        s._stale_cells = {"A", "C"}
        s._process_iopub_msg(_fb_update(
            {"type": "metadata", "cell_id": "", "stale_cells": ["B"]}))
        assert s._stale_cells == {"B"}
        assert "" not in s.executed_cells
        assert "" not in s.cell_flowbook_meta

    def test_executed_cell_metadata_replaces_stale_set(self):
        s = self._session()
        s._stale_cells = {"A"}
        s._process_iopub_msg(_fb_update({
            "type": "metadata", "cell_id": "A", "stale_cells": ["C"],
            "read_locs": [], "write_locs": [{"type": "var", "name": "x"}],
        }))
        assert s._stale_cells == {"C"}
        assert "A" in s.executed_cells
        assert s.cell_flowbook_meta["A"]["write_locs"]

    def test_cell_edited_reply_keeps_cell_stale_and_its_metadata(self):
        s = self._session()
        prior = {"type": "metadata", "cell_id": "B", "stale_cells": [],
                 "read_locs": [{"type": "var", "name": "x"}], "write_locs": []}
        s.executed_cells.add("B")
        s.cell_flowbook_meta["B"] = prior
        s._process_iopub_msg(_fb_update(
            {"type": "metadata", "cell_id": "B", "stale_cells": ["B"],
             "read_locs": [], "write_locs": [], "changed_locs": []},
            parent_type="comm_msg",
        ))
        assert s._stale_cells == {"B"}
        assert s.cell_flowbook_meta["B"] is prior   # last execution kept

    def test_legacy_data_shape_still_accepted(self):
        s = self._session()
        s._process_iopub_msg({
            "msg_type": "flowbook_update",
            "content": {"data": {"type": "metadata", "cell_id": "",
                                 "stale_cells": ["A"]}},
        })
        assert s._stale_cells == {"A"}


# ---------------------------------------------------------------------------
# AUDIT-22: re-read the live order before execute (unit, no kernel)
# ---------------------------------------------------------------------------

class TestLiveOrderBeforeExecute:
    def test_run_cell_rereads_order_inside_rate_limit_window(self):
        s = NotebookSession()
        s.notebook = {"cells": [_code_cell("W", "y = 1"), _code_cell("R", "print(y)")]}
        s.notebook_path = "/abs/nb.ipynb"
        s.kernel_client = MagicMock()
        s._jupyter_server_url = "http://fake-jupyter"
        s._jupyter_contents_path = "nb.ipynb"
        # A refresh "just happened": the rate limit alone would skip the GET.
        s._last_contents_refresh = time.time()
        live = {"cells": [_code_cell("R", "print(y)"), _code_cell("W", "y = 1")]}

        calls = []

        def fake_execute(kc, code, timeout=30.0, **kw):
            calls.append(kw)
            return {"outputs": [], "execution_count": 1, "status": "ok",
                    "flowbook_messages": []}

        with patch.object(s, "_fetch_contents_api", return_value=live), \
                patch.object(s, "_put_contents_api", return_value=None), \
                patch("flowbook.mcp.session.KernelHelper.execute_code",
                      side_effect=fake_execute):
            s.run_cell("R")

        # The structure send and the execute both carry the LIVE order.
        sent_orders = [
            (kw.get("flowbook_msg") or {}).get("cell_order")
            or (kw.get("cell_metadata") or {}).get("cell_order")
            for kw in calls
        ]
        assert sent_orders and all(o == ["R", "W"] for o in sent_orders)
        exec_call = [kw for kw in calls if kw.get("cell_id") == "R"][-1]
        assert exec_call["cell_metadata"]["cell_order"] == ["R", "W"]

    def test_run_cell_without_jupyter_server_uses_in_memory_order(self):
        s = NotebookSession()
        s.notebook = {"cells": [_code_cell("W", "y = 1"), _code_cell("R", "print(y)")]}
        s.kernel_client = MagicMock()
        calls = []

        def fake_execute(kc, code, timeout=30.0, **kw):
            calls.append(kw)
            return {"outputs": [], "execution_count": 1, "status": "ok",
                    "flowbook_messages": []}

        with patch("flowbook.mcp.session.KernelHelper.execute_code",
                   side_effect=fake_execute):
            s.run_cell("R")
        assert calls[-1]["cell_metadata"]["cell_order"] == ["W", "R"]


# ---------------------------------------------------------------------------
# Real shared kernel
# ---------------------------------------------------------------------------

def test_jupyterlab_move_not_reverted_by_mcp_execute(tmp_path, monkeypatch):
    """AUDIT-22: JupyterLab moves reader R above writer W (kernel marks R
    stale). MCP's in-memory order is still W,R. When MCP then runs R it must
    send the live order R,W, not revert the move and report R clean."""
    s = _real_session(str(tmp_path), ["y = 1", "print(y)"])
    jl = None
    try:
        s.run_all()
        W, R = s.get_cell_order()
        live = _attach_fake_contents_api(s, monkeypatch)

        # JupyterLab moves R above W: document order and kernel order change.
        live["cells"] = [live["cells"][1], live["cells"][0]]
        jl = _second_client(s)
        jl.set_cell_order([R, W])
        _jl_send(jl, {"type": "notebook_structure", "cell_order": [R, W]})
        assert s.get_cell_order() == [W, R]          # MCP has not seen it yet

        s.run_cell(R)

        assert s.get_cell_order() == [R, W]
        stale, order = _kernel_view(s)
        assert order == [R, W]                       # move not reverted
        assert R in stale                            # R reads y defined below
        assert R in s._stale_cells
    finally:
        if jl is not None:
            jl.stop_channels()
        s.close()


def test_move_cell_reader_above_writer_marks_reader_stale(tmp_path):
    """Plan 5.8: MCP move_cell sends the new order, so the kernel's move rule
    marks the reader (now above its writer) stale, and MCP mirrors it."""
    s = _real_session(str(tmp_path), ["y = 1", "print(y)"])
    try:
        s.run_all()
        W, R = s.get_cell_order()
        assert not s._stale_cells

        result = s.move_cell(W, after_cell_id=R)
        assert result["new_cell_order"] == [R, W]

        stale, order = _kernel_view(s)
        assert order == [R, W]
        assert R in stale
        assert R in s._stale_cells          # MCP adopted the kernel's set
    finally:
        s.close()
