"""
Paper-conformance audit: fast unit-level regression tests for the enforcer.

These drive ReproducibilityEnforcer directly (no kernel), mirroring the
real-kernel scenarios in test_paper_audit_realkernel.py so a fix can be
checked quickly. Strict xfails mark behavior that diverges from the paper /
Lean formalization today; see AUDIT_REPORT.md for the issue numbers.
"""

import pandas as pd
import pytest

from flowbook.kernel.tests.conftest import ReproducibilityTestHelper


@pytest.fixture
def h():
    return ReproducibilityTestHelper()


def test_rollback_after_rejected_rerun_keeps_edited_cell_stale(h):
    h.set_cell_order(["A", "B"])
    h.execute_cell("A", {}, {"x": 0}, writes={"x"})
    h.execute_cell("B", {"x": 0}, {"x": 0}, reads={"x"})
    h.sdc.mark_cell_edited("B")
    assert "B" in h.sdc.get_stale_cells()
    r = h.execute_cell("B", {"x": 0}, {"x": 1}, reads={"x"}, writes={"x"})
    assert r.has_errors()
    h.sdc.rollback_last_check()
    assert "B" in h.sdc.get_stale_cells()


def test_rollback_restores_never_executed_reason(h):
    h.set_cell_order(["A", "B", "C"])
    h.execute_cell("A", {}, {"x": 0}, writes={"x"})
    h.execute_cell("B", {"x": 0}, {"x": 0}, reads={"x"})
    before = {r.type.value for r in h.sdc._notebook_state.get_reasons("C")}
    h.execute_cell("C", {"x": 0}, {"x": 1}, reads={"x"}, writes={"x"})
    h.sdc.rollback_last_check()
    after = {r.type.value for r in h.sdc._notebook_state.get_reasons("C")}
    assert after == before == {"never_executed"}


def test_move_marks_write_write_overlap_and_moved_cell_stale(h):
    h.set_cell_order(["M", "X", "Z"])
    h.execute_cell("M", {}, {"y": 1}, writes={"y"})
    h.execute_cell("X", {"y": 1}, {"y": 2}, writes={"y"})
    h.execute_cell("Z", {"y": 2}, {"y": 2}, reads={"y"})
    assert h.sdc.get_stale_cells() == []
    h.set_cell_order(["X", "M", "Z"])
    stale = set(h.sdc.get_stale_cells())
    # [Inst-Move-Down] = [Inst-Delete] M (X and Z overlap M's writes) then
    # [Inst-Insert] a fresh stale M.
    assert {"M", "X", "Z"} <= stale


def test_write_above_read_has_no_ambient_exemption(h):
    h.set_cell_order(["A", "B"])
    h.execute_cell("A", {}, {"y": 1}, writes={"y"})          # A writes y, not x
    r = h.execute_cell("B", {"x": 5, "y": 1}, {"x": 5, "y": 1}, reads={"x"})
    assert any(e.error_type.value == "write_before_read" for e in r.errors)


def test_write_above_read_checks_columns(h):
    """A creates df with column a; B (later deleted) added column c; C reads
    df['c']. After the delete, nothing above C produces df['c']."""
    df_a = pd.DataFrame({"a": [1]})
    df_b = df_a.copy()
    df_b["c"] = [2]
    h.set_cell_order(["A", "B", "C"])
    h.execute_cell("A", {}, {"df": df_a}, writes={"df"})
    h.execute_cell("B", {"df": df_a}, {"df": df_b}, column_writes={"df": {"c"}})
    h.execute_cell("C", {"df": df_b}, {"df": df_b}, reads={"df"}, column_reads={"df": {"c"}})
    h.set_cell_order(["A", "C"])                             # delete B; df['c'] stays
    r = h.execute_cell("C", {"df": df_b}, {"df": df_b}, reads={"df"}, column_reads={"df": {"c"}})
    assert any(e.error_type.value == "write_before_read" for e in r.errors)


def test_no_write_after_read_considers_stale_cells(h):
    h.set_cell_order(["A", "B", "C"])
    h.execute_cell("A", {}, {"x": 1}, writes={"x"})
    h.execute_cell("B", {"x": 1}, {"x": 1}, reads={"x"})
    h.sdc.mark_cell_edited("B")
    r = h.execute_cell("C", {"x": 1}, {"x": 2}, writes={"x"})
    assert any(e.error_type.value == "no_write_after_read" for e in r.errors)


def test_delete_marks_forward_readers_stale(h):
    """[Inst-Delete] ForwardStale holds today (regression guard)."""
    h.set_cell_order(["A", "B"])
    h.execute_cell("A", {}, {"x": 1}, writes={"x"})
    h.execute_cell("B", {"x": 1}, {"x": 1}, reads={"x"})
    h.set_cell_order(["B"])
    assert h.sdc.get_stale_cells() == ["B"]
