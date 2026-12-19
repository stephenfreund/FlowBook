"""
Paper-conformance audit: regression tests driven through a real flowbook_kernel.

Each test encodes behavior the paper (FlowBook, Sections 3-4) and the Lean
formalization (lean-proofs/FlowBook/Analysis.lean) require. Tests for
behavior the implementation gets wrong today are strict xfails: they flag the
day a fix lands (remove the marker then). See AUDIT_REPORT.md for the issue
numbers referenced below.

The central check is the paper's guarantee (Section 3.6): whenever FlowBook
reports every cell clean, every cell's last output equals its output in a
fresh top-to-bottom run of the notebook's current sources.
"""

import os

import pytest

from flowbook.kernel.tests.test_conformance_realkernel import (  # noqa: F401
    assert_output_consistent,
    notebook,
    rejected,
)


def _sync(s):
    """Run a no-op cell so the kernel reports its current stale set."""
    if "_SYNC" not in s.cells:
        s.cells["_SYNC"] = "pass"
        s.order.append("_SYNC")
    s.run("_SYNC")


def _set_order(s, order):
    s.order = list(order)
    for cid in list(s.cells):
        if cid not in s.order:
            del s.cells[cid]
            s.outputs.pop(cid, None)
    # Keep s.cells in document order: assert_output_consistent's fresh run
    # executes the cells in dict order.
    s.cells = {cid: s.cells[cid] for cid in s.order}
    s.kc.set_cell_order(s.order)
    s._drain()


# ---------------------------------------------------------------------------
# Soundness: all clean, yet outputs differ from a top-to-bottom run
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="AUDIT-1: MOVE ignores write-write overlap and never marks "
                                       "the moved cell stale (paper: move = delete + insert)")
def test_move_past_cell_writing_same_variable(notebook):
    s = notebook({"M": "y = 1", "X": "y = 2", "Z": "print(y)"})
    for c in "MXZ":
        s.run(c)
    _set_order(s, ["X", "M", "Z"])          # move M below X
    _sync(s)
    assert_output_consistent(notebook, s)


@pytest.mark.xfail(strict=True, reason="AUDIT-2: WriteAboveRead exempts names present in the "
                                       "namespace, so a read of a name no cell above writes passes")
def test_read_of_name_no_longer_written_after_edit(notebook):
    s = notebook({"A": "x = 5"})
    s.run("A")
    s.run("A", "y = 1")                      # A no longer writes x; x stays in the store
    s.cells["B"] = "print(x)"
    s.order.append("B")
    s.run("B")
    assert rejected(s, "B") or not s.all_clean()
    if s.all_clean():
        assert_output_consistent(notebook, s)


@pytest.mark.xfail(strict=True, reason="AUDIT-2: a read of a name written only by a deleted cell "
                                       "is accepted")
def test_read_of_name_whose_only_writer_was_deleted(notebook):
    s = notebook({"A": "x = 5"})
    s.run("A")
    _set_order(s, [])                        # delete A
    s.cells["B"] = "print(x)"
    _set_order(s, ["B"])
    s.run("B")
    assert rejected(s, "B") or not s.all_clean()
    if s.all_clean():
        assert_output_consistent(notebook, s)


@pytest.mark.xfail(strict=True, reason="AUDIT-3: dropped Col(df,c) write does not mark the cell "
                                       "that created df stale (Var vs Col is not a ▷▷ conflict)")
def test_dropped_column_write_marks_creator_stale(notebook):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'c': [1, 2]})",
                  "B": "df['c'] = [10, 20]",
                  "C": "print(df['c'].sum())"})
    for c in "ABC":
        s.run(c)
    s.run("B", "df['d'] = [0, 0]")           # B stops writing df['c']
    s.run("C")
    assert_output_consistent(notebook, s)


@pytest.mark.xfail(strict=True, reason="AUDIT-4: element-wise df.loc updates are accepted as column "
                                       "writes; the paper's Figure 5a scenario ends all clean")
def test_figure5a_elementwise_update_scenario(notebook):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'x': [0, 0, 0]})",
                  "B": "df.loc[0, 'x'] = 4",
                  "C": "df.loc[1, 'x'] = 5",
                  "D": "print(df['x'].tolist())"})
    for c in "ABCD":
        s.run(c)
    s.run("C", "df.loc[2, 'x'] = 6")
    s.run("D")
    if s.all_clean():
        assert_output_consistent(notebook, s)


_ELEMENTWISE_XFAIL = pytest.mark.xfail(
    strict=True, reason="AUDIT-4: paper Section 4 / Figure 5b: element-wise updates are rejected "
                        "and full-column assignment is required")


@pytest.mark.parametrize("update", [
    pytest.param("df.loc[0, 'x'] = 4", marks=_ELEMENTWISE_XFAIL),
    pytest.param("df.iloc[0, 0] = 4", marks=_ELEMENTWISE_XFAIL),
    "df.at[0, 'x'] = 4",                     # rejected today (as the paper says)
])
def test_elementwise_update_rejected(notebook, update):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'x': [0, 0, 0]})", "B": update})
    s.run("A")
    s.run("B")
    assert rejected(s, "B")


@pytest.mark.xfail(strict=True, reason="AUDIT-5: NoReadBeforeWrite uses only the later cell's diff, "
                                       "which omits a rebinding to an unchanged value")
def test_read_above_writer_whose_rerun_left_value_unchanged(notebook):
    s = notebook({"L": "import random\ny = 2\nt = random.random()"})
    s.run("L")
    s.run("L")                               # y rebound to the same value; t changes
    s.cells["E"] = "print(y)"
    _set_order(s, ["E", "L"])                # E inserted above L
    s.run("E")
    assert rejected(s, "E") or not s.all_clean()
    if s.all_clean():
        assert_output_consistent(notebook, s)


@pytest.mark.xfail(strict=True, reason="AUDIT-6: code executed without a cell id (e.g. a console "
                                       "attached to the notebook kernel) bypasses all checks")
def test_execution_without_cell_id_is_not_invisible(notebook):
    s = notebook({"A": "x = 1", "B": "print(x)"})
    s.run("A")
    s.run("B")
    s.kc.execute("x = 99")                   # no cell_id, as a console would send
    s._drain()
    s.run("B")
    if s.all_clean():
        assert_output_consistent(notebook, s)


@pytest.mark.xfail(strict=True, reason="AUDIT-7: native I/O (pyarrow) bypasses the open() "
                                       "interposition, so file reads/writes are not tracked")
def test_native_file_write_conflicts_with_earlier_read(notebook):
    s = notebook({
        "A": "import pyarrow as pa, pyarrow.parquet as pq\n"
             "pq.write_table(pa.table({'a': [1]}), 'audit_native.parquet')",
        "B": "print(pq.read_table('audit_native.parquet').column('a').to_pylist())",
        "C": "pq.write_table(pa.table({'a': [5]}), 'audit_native.parquet')",
    })
    try:
        for c in "ABC":
            s.run(c)
        s.run("B")
        if s.all_clean():
            assert_output_consistent(notebook, s)
        else:
            assert rejected(s, "C")
    finally:
        if os.path.exists("audit_native.parquet"):
            os.remove("audit_native.parquet")


@pytest.mark.xfail(strict=True, reason="AUDIT-7: only paths under the kernel's cwd are tracked")
def test_file_outside_working_directory_is_tracked(notebook, tmp_path):
    p = str(tmp_path / "f.txt")
    s = notebook({"A": f"open({p!r}, 'w').write('one')",
                  "B": f"print(open({p!r}).read())",
                  "C": f"open({p!r}, 'w').write('two')"})
    for c in "ABC":
        s.run(c)
    assert rejected(s, "C")


@pytest.mark.xfail(strict=True, reason="AUDIT-8: DataFrame.to_parquet to a fresh file is reported "
                                       "as NO_READ_AND_WRITE and rejected (false positive)")
def test_to_parquet_fresh_file_is_accepted(notebook):
    s = notebook({"A": "import pandas as pd",
                  "B": "pd.DataFrame({'a': [1]}).to_parquet('audit_fresh.parquet')"})
    try:
        s.run("A")
        s.run("B")
        assert not rejected(s, "B"), s.violations["B"]
    finally:
        if os.path.exists("audit_fresh.parquet"):
            os.remove("audit_fresh.parquet")


# ---------------------------------------------------------------------------
# Rejection / rollback bookkeeping
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="AUDIT-9: rollback restores a CellStatus object that check() "
                                       "mutated in place, so an edited cell becomes CLEAN")
def test_rejected_rerun_of_edited_cell_stays_stale(notebook):
    s = notebook({"A": "x = 0", "B": "print(x)"})
    s.run("A")
    s.run("B")
    s.run("B", "x = x + 1")                  # edit; rerun is rejected (NoReadAndWrite)
    assert rejected(s, "B")
    _sync(s)
    assert "B" in s.stale


@pytest.mark.xfail(strict=True, reason="AUDIT-10: the metadata sent with a rejection carries "
                                       "stale_cells=[]; the frontend replaces its stale set with it")
def test_rejection_metadata_reports_current_stale_cells(notebook):
    s = notebook({"A": "x = 0", "B": "print(x)", "N": "pass", "C": "x = x + 1"})
    s.run("A")
    s.run("B")
    s.run("C")                               # rejected; N has never run, so it is stale
    assert rejected(s, "C")
    assert "N" in s.stale


@pytest.mark.xfail(strict=True, reason="AUDIT-11: restoring a checkpoint deletes variables that "
                                       "could not be checkpointed (generators, iterators, ...)")
def test_uncopyable_variable_survives_unrelated_error(notebook):
    s = notebook({"A": "g = (i for i in range(3))",
                  "K": "print('g' in list(get_ipython().user_ns.keys()))",
                  "B": "1/0"})
    s.run("A")
    assert s.run("K") == "True"
    s.run("B")                               # unrelated exception -> rollback
    assert s.run("K") == "True"


# ---------------------------------------------------------------------------
# Divergence from the paper's predicate definitions
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="AUDIT-12: NoWriteAfterRead only considers CLEAN earlier "
                                       "cells; paper/Lean use every earlier cell's read set")
def test_write_of_location_read_by_stale_earlier_cell_rejected(notebook):
    s = notebook({"A": "x = 1", "B": "print(x)", "C": "x = 2"})
    s.run("A")
    s.run("B")
    s.cells["B"] = "print(x, 'edited')"
    s.kc.send_flowbook_command({"type": "cell_edited", "cell_id": "B"})
    s._drain()
    s.run("C")
    assert rejected(s, "C")


# ---------------------------------------------------------------------------
# Paper claims that hold today (regression guards)
# ---------------------------------------------------------------------------

def test_figure2_read_and_write_of_column_rejected(notebook):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'pm25': [1.0, 2.0]})",
                  "B": "df['pm25'].mean()",
                  "C": "df['pm25'] = df['pm25'] * 1.8"})
    s.run("A")
    s.run("B")
    s.run("C")
    assert set(s.violations["C"]) >= {"no_read_and_write", "no_write_after_read"}


def test_function_reading_global_is_tracked(notebook):
    s = notebook({"A": "def f():\n    return x", "B": "x = 1", "C": "print(f())"})
    for c in "ABC":
        s.run(c)
    s.run("B", "x = 2")
    assert "C" in s.stale


def test_rebinding_frame_marks_column_adder_stale(notebook):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'a': [1]})",
                  "B": "df['c'] = 1", "C": "print(df['a'].sum())"})
    for c in "ABC":
        s.run(c)
    s.run("A")
    assert {"B", "C"} <= set(s.stale)


def test_del_of_variable_read_above_rejected(notebook):
    s = notebook({"A": "x = 1", "B": "print(x)", "C": "del x"})
    for c in "ABC":
        s.run(c)
    assert rejected(s, "C")
    assert s.run("B") == "1"
