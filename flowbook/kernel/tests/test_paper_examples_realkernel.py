"""
The paper's figures, driven through a real ``flowbook_kernel``.

``test_paper_examples.py`` checks the same scenarios against the enforcer with
hand-written read/write sets; this file runs the actual cell code, so the
kernel's own tracking decides the read and write sets. Each test follows the
figure's cell layout (document order) and its bracketed execution order.

Figure 5a (element-wise updates) and the move/delete scenarios live in
``test_paper_audit_realkernel.py`` next to the audit findings they exercise.
"""

import pytest

from flowbook.kernel.tests.test_conformance_realkernel import (  # noqa: F401
    assert_output_consistent,
    notebook,
    rejected,
)

LOAD = "import pandas as pd\ndf = pd.DataFrame({'pm25': [10.0, 12.0, 14.0]})"


def _sync(s):
    """Run a no-op cell at the bottom so the kernel reports its stale set."""
    if "_SYNC" not in s.cells:
        s.cells["_SYNC"] = "pass"
        s.order.append("_SYNC")
    s.run("_SYNC")
    return set(s.stale) - {"_SYNC"}


# ---------------------------------------------------------------------------
# Figure 2: the air-quality notebook
# ---------------------------------------------------------------------------

def test_figure2_motivating_example(notebook):
    s = notebook({"A": LOAD,
                  "B": "print(df['pm25'].mean())",
                  "C": "df['pm25'] = df['pm25'] * 1.8",
                  "D": "print(df['pm25'].tolist())"})
    # Panel 1: A, B, D run; then the new cell C overwrites df["pm25"].
    s.run("A"); mean = s.run("B"); s.run("D")
    s.run("C")
    assert rejected(s, "C")
    assert set(s.violations["C"]) >= {"no_read_and_write", "no_write_after_read"}
    assert s.run("B") == mean                      # store unchanged

    # Panel 2: C writes a fresh column; D is edited but not yet run.
    s.run("C", "df['pm25_cal'] = df['pm25'] * 1.8")
    assert not rejected(s, "C")
    s.cells["D"] = "print(df['pm25_cal'].tolist())"
    s.kc.send_flowbook_command({"type": "cell_edited", "cell_id": "D"})
    s._drain()
    assert "D" in _sync(s)
    s.run("D")
    assert _sync(s) == set()

    # Panel 3: editing and rerunning C marks D stale; rerunning D repairs it.
    s.run("C", "df['pm25_cal'] = df['pm25'] * 1.85")
    assert not rejected(s, "C")
    assert "D" in _sync(s)
    s.run("D")
    assert _sync(s) == set()
    assert_output_consistent(notebook, s)


# ---------------------------------------------------------------------------
# Figure 3: one scenario per predicate
# ---------------------------------------------------------------------------

def test_figure3_1_no_read_and_write(notebook):
    s = notebook({"A": "x = 0", "B": "x = x + 1"})
    s.run("A"); s.run("B")
    assert "no_read_and_write" in s.violations["B"]


_FIG32 = {"C": "import pandas as pd\ndf = pd.DataFrame({'y': [1]})",
          "D": "print(df.head())"}


def test_figure3_2_unwritten_read_leaves_cell_stale(notebook):
    s = notebook(dict(_FIG32))
    s.run("D")                                     # @C has not been run
    assert s.outputs["D"] == "<NameError>"
    assert "D" in _sync(s)


@pytest.mark.xfail(strict=True, reason="AUDIT-25: a read of a never-defined name ends in a plain "
                                       "NameError with no WriteAboveRead report (Fig. 3.2 shows one)")
def test_figure3_2_write_above_read_reported(notebook):
    s = notebook(dict(_FIG32))
    s.run("D")
    assert "write_before_read" in s.violations["D"]


def test_figure3_3_no_read_above_write(notebook):
    s = notebook({"E": "print(df['y'].sum())",
                  "F": "import pandas as pd\ndf = pd.DataFrame({'y': [1, 2, 3]})"})
    s.run("F"); s.run("E")
    assert "no_read_before_write" in s.violations["E"]


def test_figure3_4_no_write_below_read(notebook):
    s = notebook({"G": "a = [1, 2, 3]", "H": "print(sum(a))", "I": "a = 100"})
    s.run("G"); s.run("H"); s.run("I")
    assert "no_write_after_read" in s.violations["I"]
    assert s.run("H") == "6"                       # rolled back


# ---------------------------------------------------------------------------
# Figure 4: staleness propagation
# ---------------------------------------------------------------------------

def test_figure4_1_forward_stale_write_read(notebook):
    s = notebook({"J": "x = 100", "K": "print(x)"})
    s.run("J"); s.run("K")
    s.run("J", "x = 9999")
    assert "K" in _sync(s)
    s.run("K")
    assert_output_consistent(notebook, s)


def test_figure4_2_forward_stale_write_write(notebook):
    s = notebook({"L": "y = 10", "M": "y = 20"})
    s.run("M"); s.run("L")
    assert "M" in _sync(s)
    s.run("M")
    assert_output_consistent(notebook, s)


def test_figure4_3_forward_stale_delete(notebook):
    s = notebook({"N": "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})",
                  "O": "print(df['a'].sum())"})
    s.run("N"); s.run("O")
    s.set_order(["O"])                             # delete @N
    assert "O" in _sync(s)


def test_figure4_4_backward_stale(notebook):
    s = notebook({"P": "z = 0", "Q": "z = 99", "R": "print(z)"})
    s.run("P"); s.run("Q"); s.run("R")
    s.run("Q", "other = 99")
    stale = _sync(s)
    assert {"P", "R"} <= stale
    s.run("P"); s.run("R")
    assert _sync(s) == set()
    assert_output_consistent(notebook, s)


# ---------------------------------------------------------------------------
# Figure 1, panel 3: the compounding gain cannot happen under FlowBook
# ---------------------------------------------------------------------------

def test_figure1_compounding_gain_is_blocked(notebook):
    s = notebook({"A": LOAD, "B": "print(df['pm25'].mean())",
                  "C": "df['pm25'] = df['pm25'] * 1.8",
                  "D": "print(df['pm25'].tolist())"})
    s.run("A"); s.run("B"); s.run("C")
    assert rejected(s, "C")
    s.run("D")
    assert s.outputs["D"] == "[10.0, 12.0, 14.0]"  # gain never applied


@pytest.mark.parametrize("gain", ["1.8", "1.85"])
def test_figure2_fresh_column_rerun_is_consistent(notebook, gain):
    s = notebook({"A": LOAD, "B": "print(df['pm25'].mean())",
                  "C": "df['pm25_cal'] = df['pm25'] * 1.8",
                  "D": "print(df['pm25_cal'].tolist())"})
    for c in "ABCD":
        s.run(c)
    s.run("C", f"df['pm25_cal'] = df['pm25'] * {gain}")
    s.run("C")                                     # rerun twice: no compounding
    s.run("D")
    assert _sync(s) == set()
    assert_output_consistent(notebook, s)
