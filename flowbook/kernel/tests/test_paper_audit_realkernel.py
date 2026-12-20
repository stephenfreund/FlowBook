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


def _run_until_clean(s, limit=20):
    """Progress (paper §3.6): repeatedly run the first stale cell."""
    for _ in range(limit):
        _sync(s)
        stale = [c for c in s.stale if c != "_SYNC"]
        if not stale:
            return
        s.run(stale[0])
        if rejected(s, stale[0]):
            raise AssertionError(f"stuck at {stale[0]}: {s.violations[stale[0]]}")
    raise AssertionError("no progress")


def _set_order(s, order):
    s.set_order(order)


# ---------------------------------------------------------------------------
# Soundness: all clean, yet outputs differ from a top-to-bottom run
# ---------------------------------------------------------------------------

def test_move_past_cell_writing_same_variable(notebook):
    s = notebook({"M": "y = 1", "X": "y = 2", "Z": "print(y)"})
    for c in "MXZ":
        s.run(c)
    _set_order(s, ["X", "M", "Z"])          # move M below X
    _sync(s)
    assert "M" in s.stale and "Z" in s.stale  # move = delete + insert
    _run_until_clean(s)
    assert_output_consistent(notebook, s)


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


def test_dropped_column_write_marks_creator_stale(notebook):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'c': [1, 2]})",
                  "B": "df['c'] = [10, 20]",
                  "C": "print(df['c'].sum())"})
    for c in "ABC":
        s.run(c)
    s.run("B", "df['d'] = [0, 0]")           # B stops writing df['c']
    s.run("C")
    _sync(s)
    assert "A" in s.stale                     # A must restore df['c']
    _run_until_clean(s)
    assert_output_consistent(notebook, s)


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


@pytest.mark.parametrize("update", [
    "df.loc[0, 'x'] = 4",
    "df.iloc[0, 0] = 4",
    "df.at[0, 'x'] = 4",
])
def test_elementwise_update_rejected(notebook, update):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'x': [0, 0, 0]})", "B": update})
    s.run("A")
    s.run("B")
    assert rejected(s, "B")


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


def test_execution_without_cell_id_is_not_invisible(notebook):
    s = notebook({"A": "x = 1", "B": "print(x)"})
    s.run("A")
    s.run("B")
    s.kc.execute("x = 99")                   # no cell_id, as a console would send
    s._drain()
    s.run("B")
    if s.all_clean():
        assert_output_consistent(notebook, s)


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


def test_file_outside_working_directory_is_tracked(notebook, tmp_path):
    p = str(tmp_path / "f.txt")
    s = notebook({"A": f"open({p!r}, 'w').write('one')",
                  "B": f"print(open({p!r}).read())",
                  "C": f"open({p!r}, 'w').write('two')"})
    for c in "ABC":
        s.run(c)
    assert rejected(s, "C")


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

def test_rejected_rerun_of_edited_cell_stays_stale(notebook):
    s = notebook({"A": "x = 0", "B": "print(x)"})
    s.run("A")
    s.run("B")
    s.run("B", "x = x + 1")                  # edit; rerun is rejected (NoReadAndWrite)
    assert rejected(s, "B")
    _sync(s)
    assert "B" in s.stale


def test_rejection_metadata_reports_current_stale_cells(notebook):
    s = notebook({"A": "x = 0", "B": "print(x)", "N": "pass", "C": "x = x + 1"})
    s.run("A")
    s.run("B")
    s.run("C")                               # rejected; N has never run, so it is stale
    assert rejected(s, "C")
    assert "N" in s.stale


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


# ---------------------------------------------------------------------------
# 3.13: reads after the cell's own write (FlowBookEval false positives)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("after", [
    "df.head()",
    "print(df)",
    "df.to_csv('audit_own_write.csv', index=False)",
    "df.isnull().sum()",
    "df.shape",
    "df.apply(lambda r: r['a'], axis=1)",
])
def test_read_after_own_column_write_accepted(notebook, after):
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})",
                  "B": "df['b'] = [7, 8]\n" + after})
    try:
        s.run("A")
        s.run("B")
        assert not rejected(s, "B"), s.violations["B"]
    finally:
        if os.path.exists("audit_own_write.csv"):
            os.remove("audit_own_write.csv")


def test_row_apply_after_own_new_column_writes_accepted(notebook):
    # hbvx shape: several row-wise applies, each adding a column; the lambdas
    # use named columns, and isnull() reads the column set after the writes
    s = notebook({"A": "import pandas as pd\ndfs = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})",
                  "B": "dfs['x'] = dfs.apply(lambda r: r['a'] + r['b'], axis=1)\n"
                       "dfs['z'] = dfs.apply(lambda r: r['a'] + r['x'], axis=1)\n"
                       "dfs.isnull().sum()"})
    s.run("A")
    s.run("B")
    assert not rejected(s, "B"), s.violations["B"]


def test_whole_row_apply_between_own_column_writes_rejected(notebook):
    # r.sum() reads the whole row, x included, before z is written: rerunning B
    # alone sums the previous run's z too (z = [8, 12], then [16, 24])
    s = notebook({"A": "import pandas as pd\ndfs = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})",
                  "B": "dfs['x'] = dfs.apply(lambda r: r['a'] + r['b'], axis=1)\n"
                       "dfs['z'] = dfs.apply(lambda r: r.sum(), axis=1)\n"
                       "dfs.isnull().sum()"})
    s.run("A")
    s.run("B")
    assert s.violations["B"] == ["no_read_and_write"]


def test_column_set_read_before_own_write_still_rejected(notebook):
    # Rerunning B alone would see the column it added: a real hazard
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})",
                  "B": "df[f'c{len(df.columns)}'] = 0"})
    s.run("A")
    s.run("B")
    assert rejected(s, "B")


def _locs(s, cid, kind):
    return {(l["type"], l["name"]) for l in s.write_locs.get(cid, []) if l["type"] == kind}


def test_inplace_column_rename_is_a_column_set_write(notebook):
    # CR-3: rename(columns=..., inplace=True) writes Cols(d) and the labels,
    # not Rows(d). Every change is a recorded write, so it is a recoverable
    # mutation and the cell is accepted (it was rejected, as a Rows write).
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'a': [1], 'b': [2]})",
                  "B": "df.rename(columns={'b': 'c'}, inplace=True)"})
    s.run("A")
    s.run("B")
    assert ("cols", "df") in _locs(s, "B", "cols")
    assert not _locs(s, "B", "rows")
    assert not rejected(s, "B"), s.violations["B"]


def test_index_assignment_is_a_rows_write(notebook):
    # DataFrame._set_axis takes the BlockManager axis (columns = 0, index = 1)
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})",
                  "B": "df.index = ['x', 'y']"})
    s.run("A")
    s.run("B")
    assert ("rows", "df") in _locs(s, "B", "rows")
    assert not _locs(s, "B", "cols")


# ---------------------------------------------------------------------------
# Phase 4: tracking-only file system by default (D-C)
# ---------------------------------------------------------------------------

def test_rejected_cell_file_write_is_undone(notebook, tmp_path):
    keep = tmp_path / "keep.txt"
    keep.write_text("before")
    new = tmp_path / "new.txt"
    s = notebook({"A": "x = 0",
                  "B": f"open({str(keep)!r}, 'w').write('after')\n"
                       f"open({str(new)!r}, 'w').write('new')\n"
                       "x = x + 1"})          # NoReadAndWrite: rejected
    s.run("A")
    s.run("B")
    assert rejected(s, "B")
    assert keep.read_text() == "before"
    assert not new.exists()


def test_accepted_cell_writes_real_file(notebook, tmp_path):
    p = tmp_path / "out.txt"
    s = notebook({"A": f"open({str(p)!r}, 'w').write('hi')"})
    s.run("A")
    assert p.read_text() == "hi"          # not held in an overlay


def test_joblib_and_matplotlib_smoke(notebook):
    pytest.importorskip("joblib")
    pytest.importorskip("matplotlib")
    s = notebook({
        "A": "from joblib import Parallel, delayed\n"
             "r = Parallel(n_jobs=2)(delayed(abs)(-i) for i in range(4))",
        "B": "import matplotlib\nmatplotlib.use('agg')\nimport matplotlib.pyplot as plt\n"
             "fig = plt.figure(); plt.plot(r); plt.close(fig)\nprint(sum(r))",
    })
    s.run("A")
    out = s.run("B")
    assert not s.violations.get("A") and not s.violations.get("B"), s.violations
    assert "6" in out


# ---------------------------------------------------------------------------
# Column reads: which cell above created the frame (_uncovered_column_reads)
# ---------------------------------------------------------------------------

_AB = ("import pandas as pd\na = pd.DataFrame({'x': [1], 'y': [2]})\n"
       "b = pd.DataFrame({'x': [1], 'z': [2]})")
_D = "import pandas as pd\nd = pd.DataFrame({'x': [1]})"
_ADD_Y = "\ndef add_y(f):\n    f['y'] = 1\n    return f"


@pytest.mark.parametrize("cells", [
    # every display moves _, __ and ___ to other frames
    [_AB, "b", "a"],
    [_AB, "b", "a", "s = 1\ns", "print(a['y'].sum())"],
    # a rebound name does not hold the frame the earlier cell gave it
    [_AB, "t = b", "t = a\nprint(a['y'].sum())"],
    [_AB, "t = b", "t = a\nprint(t['y'].sum())"],
    # columns a cell adds to an existing frame that then gets another name
    [_D, "t = d", "d['y'] = 1", "u = d", "print(u['y'].sum())"],
    [_D + _ADD_Y, "t = add_y(d)", "print(d['y'].sum())"],
    [_D + _ADD_Y, "t = add_y(d)", "print(t['y'].sum())"],
    [_D, "d.rename(columns={'x': 'y'}, inplace=True)\nt = d", "print(t['y'].sum())"],
], ids=["display", "display-later-read", "rebound-read-source", "rebound-read-name", "alias-after-add",
        "helper-read-source", "helper-read-name", "rename-alias"])
def test_column_of_frame_made_above_is_not_undefined(notebook, cells):
    ids = "ABCDEF"[:len(cells)]
    s = notebook(dict(zip(ids, cells)))
    for c in ids:
        s.run(c)
        assert not rejected(s, c), s.violations[c]
        assert "Error" not in s.outputs[c]


@pytest.mark.parametrize("cells", [
    [_D, "d['y'] = 1", "print(d['y'].sum())"],
    [_D, "d = pd.DataFrame({'x': [1], 'y': [2]})", "print(d['y'].sum())"],
    [_D, "d['y'] = 1", "pd.DataFrame({'q': [1]})", "print(d['y'].sum())"],
    # a second name for the frame does not vouch for the deleted cell's column
    [_D, "d['y'] = 1", "t = d", "print(d['y'].sum())"],
    [_D, "d['y'] = 1", "t = d", "print(t['y'].sum())"],
    [_D, "d['y'] = 1", "t = d", "u = t", "print(u['y'].sum())"],
    [_D + _ADD_Y, "t = add_y(d)", "u = d", "print(u['y'].sum())"],
], ids=["added", "rebound", "display-between", "alias-read-source", "alias-read-name", "alias-chain", "helper"])
def test_column_added_only_by_deleted_cell_is_undefined(notebook, cells):
    ids = "ABCDEF"[:len(cells)]
    s = notebook(dict(zip(ids, cells)))
    for c in ids[:-1]:
        s.run(c)
        assert not rejected(s, c), s.violations[c]
    _set_order(s, [c for c in ids if c != "B"])  # delete B
    s.run(ids[-1])
    assert "write_before_read" in str(s.violations.get(ids[-1]))


# BackwardStale: the cell that must restore a location is the one that created it


@pytest.mark.parametrize("cells, gone", [
    ([_D, "d['x'] = 9", "print(d['x'].sum())"], "B"),
    # a second name for the frame cannot restore its columns
    ([_D, "t = d", "d['x'] = 9", "print(d['x'].sum())"], "C"),
    # nor can a cell that displayed another frame (_ moves on)
    ([_AB, "b", "a['x'] = 9", "a"], "C"),
    ([_AB, "t = b", "a['x'] = 9", "t = a\nprint(t['x'].sum())"], "C"),
], ids=["plain", "alias-between", "display-between", "rebound-between"])
@pytest.mark.parametrize("how", ["delete", "edit"])
def test_dropped_column_write_restored_by_creator(notebook, cells, gone, how):
    ids = "ABCDEF"[:len(cells)]
    s = notebook(dict(zip(ids, cells)))
    for c in ids:
        s.run(c)
        assert not rejected(s, c), s.violations[c]
    if how == "delete":
        _set_order(s, [c for c in ids if c != gone])
    else:
        s.run(gone, "pass")
    _sync(s)
    assert "A" in s.stale
    _run_until_clean(s)
    assert_output_consistent(notebook, s)


# Configuration magics are written by the cell that has them (T8)


@pytest.mark.parametrize("magic", ["%precision 3", "%load_ext autoreload",
                                   "%config InlineBackend.figure_format = 'png'"])
def test_configuration_magic_above_is_not_undefined(notebook, magic):
    s = notebook({"A": magic, "B": "x = 1.23456", "C": "x"})
    for c in "ABC":
        s.run(c)
        assert not rejected(s, c), s.violations[c]


def test_configuration_magic_below_is_forward_contamination(notebook):
    s = notebook({"A": "x = 1.23456\nx", "B": "%precision 3"})
    s.run("A")
    s.run("B")
    s.run("A")
    assert rejected(s, "A")


def test_cudf_pandas_cells_are_tracked(notebook):
    """Loading cudf.pandas turns pandas' internal classes into proxies; tracking must survive that."""
    pytest.importorskip("cudf.pandas")
    s = notebook({"L": "%load_ext cudf.pandas",
                  "A": "import pandas as pd\nd = pd.DataFrame({'x': [1, 2]})",
                  "B": "print(d['x'].sum())",
                  "C": "d['x'] = d['x'] + 1"})
    for c in "LAB":
        s.run(c)
        assert not rejected(s, c), s.violations[c]
    assert s.write_locs["A"]
    s.run("C")
    assert rejected(s, "C")


# A selection by column names has those columns whatever else the source has (T1, T2)

_FRAMES = "import pandas as pd, numpy as np\nd = pd.DataFrame({'x': [1., 2.], 's': [2., 3.]})\nF = ['x', 's']"


@pytest.mark.parametrize("use", [
    "q = d[F].copy()\nq[F] = (q[F] - q[F].mean()) / q[F].std()",
    "q = d[F]\nprint(q)",
    "r = d[F].mean()",
    "q = d[F].copy()\nr = np.asarray(q)",
    "q = d.loc[d['x'] > 1, F].copy()\nr = np.asarray(q)",
    "r = d.loc[0, 'x']",
    "r = d.at[0, 'x']",
    "d.loc[d['x'] > 1, F]",
    "r = d.groupby('x')[['s']].mean()\nprint(r)",
    "r = d.groupby('x')[['s']].agg(['mean', 'std'])\nprint(r)",
    "r = d.groupby('x')[['s']].transform('mean').sum()",
    "q = d[pd.Index(F)] * 2",
])
def test_using_a_selection_does_not_read_the_column_set(notebook, use):
    s = notebook({"A": _FRAMES, "B": use, "C": "d['new'] = 1"})
    for c in "ABC":
        s.run(c)
        assert not rejected(s, c), s.violations[c]


@pytest.mark.parametrize("use", [
    "r = d.mean()",
    "print(d)",
    "q = d.copy()\nr = q - 1",
    "q = d[d['x'] > 0]\nr = q.sum()",
    "q = d[[True, False]]\nr = q.sum()",
    "q = d.loc[:, 'x':]\nr = q.sum()",
    "q = d[d.columns]\nr = q.sum()",
    "r = d.groupby('x').mean()\nprint(r)",
    "q = d.loc[d['x'] > 0]\nprint(q)",
    "r = d.loc[:, d.columns].sum()",
    "r = d.iloc[:, :-1]",
    "r = d.iloc[0, -1]",
    "r = d.iloc[0]",
    "r = d.iat[0, -1]",
    "r = d.loc[:, 'x':]",
    "r = d.loc[d['x'] > 1]",
    "r = d.loc[:, lambda q: q.columns]",
])
def test_using_all_columns_still_reads_the_column_set(notebook, use):
    s = notebook({"A": _FRAMES, "B": use, "C": "d['new'] = 1"})
    for c in "AB":
        s.run(c)
        assert not rejected(s, c), s.violations[c]
    s.run("C")
    assert rejected(s, "C")


def test_column_read_through_a_selection_still_conflicts(notebook):
    s = notebook({"A": _FRAMES, "B": "q = d[F].copy()\nr = q.sum()", "C": "d['s'] = 0"})
    s.run("A")
    s.run("B")
    s.run("C")
    assert rejected(s, "C")


@pytest.mark.parametrize("read", ["d.at[0, 's']", "d.iat[0, 1]", "d.loc[0, 's']", "d.loc[:, 'x':]", "d.iloc[0]"])
def test_indexer_reads_the_column_it_returns(notebook, read):
    s = notebook({"A": _FRAMES, "B": f"r = {read}", "C": "d['s'] = 0"})
    s.run("A")
    s.run("B")
    s.run("C")
    assert rejected(s, "C")


@pytest.mark.parametrize("create", [
    "d.loc[d['x'] > 1, 'g'] = 1",
    "for v in (1, 2):\n    d.loc[d['x'] == v, 'g'] = v",
    "d.loc[d['x'] > 1, ['g', 'h']] = 1",
    "d.at[0, 'g'] = 1",
])
def test_creating_a_column_by_rows_reads_only_that_column(notebook, create):
    s = notebook({"A": _FRAMES, "B": create, "C": "d['new'] = 1"})
    s.run("A")
    s.run("B")
    assert s.violations["B"] == ["no_read_and_write"]
    s = notebook({"A": _FRAMES, "B": "d['g'] = 0.0\nd['h'] = 0.0\n" + create, "C": "d['new'] = 1"})
    for c in "ABC":
        s.run(c)
        assert not rejected(s, c), s.violations[c]


def test_creating_a_whole_column_with_loc_reads_nothing(notebook):
    s = notebook({"A": _FRAMES, "B": "d.loc[:, 'g'] = 1", "C": "d['new'] = 1", "D": "r = d['g'].sum()"})
    for c in "ABCD":
        s.run(c)
        assert not rejected(s, c), s.violations[c]


def test_reading_underscore_is_not_a_change_of_it(notebook):
    s = notebook({"A": "_ = [1, 2, 3]", "B": "x = _[0]", "C": "print(_)", "D": "y = _[1]", "E": "_ = 5"})
    for c in "ABCD":
        s.run(c)
        assert not rejected(s, c), s.violations[c]
    s.run("E")
    assert rejected(s, "E")


_KEPT = ["r = d[d['x'] > 1]", "r = d[:1]", "r = d.copy()", "r = d.sort_values('x')", "r = d.drop(columns='x')",
         "r = {'k': d[d['x'] > 1]}", "r = d.head(1)", "r = d.reset_index()", "r = d.stack()",
         "class O: pass\nr = O()\nr.f = d[d['x'] > 1]", "r = (lambda q: q[q.x > 1])(d)"]


@pytest.mark.parametrize("change", ["d['new'] = 1", "d['s'] = 0.0"])
@pytest.mark.parametrize("keep", _KEPT)
def test_a_kept_frame_read_all_it_holds(notebook, keep, change):
    s = notebook({"A": _FRAMES, "B": keep, "C": change})
    for c in "AB":
        s.run(c)
        assert not rejected(s, c), s.violations[c]
    s.run("C")
    assert rejected(s, "C")


@pytest.mark.parametrize("use", [
    "r = d[d['x'] > 1]['x'].mean()",
    "r = len(d[d['x'] > 1])",
    "r = d.sort_values('x')['x'].tolist()",
    "r = d[['x']].copy()",
    "t = d[d['x'] > 1]\nr = t['x'].sum()\ndel t",
])
def test_a_temporary_frame_read_only_what_was_used(notebook, use):
    s = notebook({"A": _FRAMES, "B": use, "C": "d['new'] = 1", "D": "d['s'] = 0.0"})
    for c in "ABCD":
        s.run(c)
        assert not rejected(s, c), s.violations[c]


def test_a_frame_kept_before_an_own_write_holds_the_old_columns(notebook):
    s = notebook({"A": _FRAMES, "B": "r = d.copy()\nd['s'] = 0.0"})
    s.run("A")
    s.run("B")
    assert rejected(s, "B")
    s = notebook({"A": _FRAMES, "B": "d['n'] = 0\nr = d.copy()"})
    for c in "AB":
        s.run(c)
        assert not rejected(s, c), s.violations[c]
