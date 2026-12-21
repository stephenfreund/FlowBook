"""
Regression tests: a structural read made after the cell's own column write is
not a read-before-write of that column.

``df['c'] = v; df.head()`` was rejected with ``no_read_and_write: df['c']``:
head() is a Cols(df) read, and Col(df, c) ▷ Cols(df). But the read observed the
cell's own write of c, so c's membership is the same on a rerun.
ColumnAccessTracker.record_read already skips columns the cell wrote; the
structural tracker now records, per DataFrame, the columns written before every
column-structure read (TrackingData.structural_reads_post_col_writes), and
NoReadAndWrite ignores Col(d, c) ▷ Cols(d) for those columns only.

Also covered: DataFrame.insert reads the column before writing it (it raises if
the column exists), so ``df.insert(0, 'c', 1)`` alone is a NoReadAndWrite
violation — previously clean, although a rerun raises.

The cells run real code through TrackingDict, then the enforcer.
FORMAL_DEVELOPMENT.md §3.2.
"""

import builtins

import pandas as pd
import pytest

from flowbook.kernel.models import ErrorType
from flowbook.kernel.reproducibility_enforcer import (
    PRE_CHECKPOINT_PREFIX,
    ReproducibilityEnforcer,
)
from flowbook.kernel_support.memory_checkpoint import MemoryCheckpoints
from flowbook.kernel_support.tracking import TrackingDict

SETUP = "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})"


class Notebook:
    """Runs cells the way the kernel does: TrackingDict namespace, pre-checkpoint, check()."""

    def __init__(self, order):
        self.checkpoints = MemoryCheckpoints()
        self.enforcer = ReproducibilityEnforcer(self.checkpoints)
        self.enforcer.set_cell_order(order)
        self.td = TrackingDict({})

    def tracking(self, cell_id, src):
        with self.td.track_execution(cell_id=cell_id):
            exec(src, {"__builtins__": builtins}, self.td)
        return self.td.get_tracking_data()

    def run(self, cell_id, src):
        name = f"{PRE_CHECKPOINT_PREFIX}{cell_id}"
        self.checkpoints.save(name, self.td._real_ns, max_size_mb=None)
        tracking = self.tracking(cell_id, src)
        return self.enforcer.check(
            cell_id, self.checkpoints.saved[name], self.td._real_ns, tracking
        )


def _nrw_locations(result):
    return sorted(
        loc
        for e in result.errors
        if e.error_type == ErrorType.NO_READ_AND_WRITE
        for loc in e.locations
    )


def _run_after_setup(src, setup=SETUP):
    nb = Notebook(["s", "c"])
    assert not nb.run("s", setup).has_errors()
    return nb.run("c", src)


class TestTrackingRecordsPostWriteColumns:

    def test_head_after_write(self):
        nb = Notebook(["c"])
        nb.td["df"] = pd.DataFrame({"a": [1, 2]})
        t = nb.tracking("c", "df['c'] = 1\ndf.head()")
        assert t.structural_reads_post_col_writes == {"df": {"c"}}

    def test_read_before_write_empties_the_set(self):
        """The set is an intersection over all column-structure reads."""
        nb = Notebook(["c"])
        nb.td["df"] = pd.DataFrame({"a": [1, 2]})
        t = nb.tracking("c", "x = df.columns\ndf['c'] = 1\ndf.head()")
        assert "df" not in t.structural_reads_post_col_writes

    def test_only_columns_written_before_the_read(self):
        nb = Notebook(["c"])
        nb.td["df"] = pd.DataFrame({"a": [1, 2]})
        t = nb.tracking("c", "df['c'] = 1\ndf.head()\ndf['d'] = 2")
        assert t.structural_reads_post_col_writes == {"df": {"c"}}

    def test_rows_only_read_does_not_constrain(self):
        """len(df) maps to Rows(df), not Cols(df); it does not narrow the set."""
        nb = Notebook(["c"])
        nb.td["df"] = pd.DataFrame({"a": [1, 2]})
        t = nb.tracking("c", "n = len(df)\ndf['c'] = 1\ndf.head()")
        assert t.structural_reads_post_col_writes == {"df": {"c"}}


class TestNoReadAndWrite:

    @pytest.mark.parametrize("src", [
        "df['c'] = df['a'] * 2",
        "df['c'] = df['a'] * 2\ndf.head()",
        "df['c'] = 1\nx = list(df.columns)",
        "df['c'] = 1\nfor k in df: pass",
        "df['c'] = 1\ndf.describe()",
        "df['c'] = 1\nd = df.dtypes",
        "df[['c', 'd']] = 1\ndf.head()",
        "df.loc[:, 'c'] = 1\ndf.head()",
        "df['c'] = 1\nx = df.columns\ndf.head()",
        "n = len(df)\ndf['c'] = 1\ndf.head()",
    ])
    def test_structural_read_after_own_write_is_clean(self, src):
        assert _nrw_locations(_run_after_setup(src)) == []

    @pytest.mark.parametrize("src, locations", [
        # The read sees the column structure before c exists; a rerun sees c.
        ("df.head()\ndf['c'] = 1", ["df['c']"]),
        ("x = df.columns\ndf['c'] = 1\ndf.head()", ["df['c']"]),
        # d is written after the read: a rerun's head() shows d.
        ("df['c'] = 1\ndf.head()\ndf['d'] = 2", ["df['d']"]),
        # A real read-before-write of the column itself is unaffected.
        ("df['a'] = df['a'] + 1\ndf.head()", ["df['a']"]),
    ])
    def test_real_violations_still_flagged(self, src, locations):
        assert _nrw_locations(_run_after_setup(src)) == locations

    def test_insert_reads_the_column_it_inserts(self):
        """A rerun of insert() raises 'cannot insert c, already exists'."""
        assert _nrw_locations(_run_after_setup("df.insert(0, 'c', 1)")) == ["df['c']"]
        assert _nrw_locations(_run_after_setup("df.insert(0, 'c', 1)\ndf.head()")) == ["df['c']"]

    def test_insert_with_duplicates_flagged(self):
        """With allow_duplicates a rerun adds a second copy of c."""
        src = "df.insert(0, 'c', 1, allow_duplicates=True)\ndf.head()"
        assert _nrw_locations(_run_after_setup(src)) == ["df['c']"]


class TestAliases:
    """The exemption follows the object, not the name."""

    SETUP_ALIAS = SETUP + "\nt = df"

    def test_read_through_alias_after_write(self):
        result = _run_after_setup("df['c'] = 1\nt.head()", setup=self.SETUP_ALIAS)
        assert _nrw_locations(result) == []

    def test_alias_read_before_write_still_flagged(self):
        result = _run_after_setup("t.head()\ndf['c'] = 1\ndf.head()", setup=self.SETUP_ALIAS)
        # The column write is credited to both names of the frame.
        assert _nrw_locations(result) == ["df['c']", "t['c']"]


class TestReadStaysInReadSet:
    """Only NoReadAndWrite changes: the Cols(d) read still links the cell to
    the cells that shape d's other columns."""

    def test_forward_stale_when_cell_above_adds_column(self):
        nb = Notebook(["s", "x", "c"])
        assert not nb.run("s", SETUP).has_errors()
        result_c = nb.run("c", "df['c'] = 1\ndf.head()")
        assert not result_c.has_errors()
        result_x = nb.run("x", "df['z'] = 1")
        assert "c" in result_x.stale_cells

    def test_no_read_before_write_when_cell_below_adds_column(self):
        nb = Notebook(["s", "c", "y"])
        assert not nb.run("s", SETUP).has_errors()
        assert not nb.run("y", "df['z'] = 1").has_errors()
        result_c = nb.run("c", "df['c'] = 1\ndf.head()")
        assert any(e.error_type == ErrorType.NO_READ_BEFORE_WRITE for e in result_c.errors)


class TestColumnSetWrites:
    """A Cols(d) write (column set or a dtype changed in place) before every
    Cols(d) read is the cell's own result too (structural_reads_post_cols_write).
    The cases read only the column set: a read of another column's values is
    still paired with the Cols(d) write (Cols(d) ▷ Col(d, x)), as before."""

    def test_rename_then_read_is_clean(self):
        assert _nrw_locations(_run_after_setup(
            "df.rename(columns={'a': 'z'}, inplace=True)\nx = list(df.columns)")) == []

    def test_read_then_rename_flagged(self):
        result = _run_after_setup("x = list(df.columns)\ndf.rename(columns={'a': 'z'}, inplace=True)")
        assert _nrw_locations(result) == ["df (cols changed)", "df['a']", "df['z']"]

    def test_dtype_change_then_read_is_clean(self):
        assert _nrw_locations(_run_after_setup("df['b'] = 1.5\nd = df.dtypes")) == []

    def test_read_then_dtype_change_flagged(self):
        assert _nrw_locations(_run_after_setup("d = df.dtypes\ndf['b'] = 1.5")) == [
            "df (cols changed)", "df['b']"]


class TestStalenessKeepsTheRead:
    """The Cols(d) read after the cell's own write still links the cell to the
    cells that shape d's other columns (it was dropped before)."""

    def test_stale_after_column_added_above_via_whole_frame_read(self):
        nb = Notebook(["s", "x", "c"])
        assert not nb.run("s", SETUP).has_errors()
        assert not nb.run("c", "df['c'] = 1\nprint(df)").has_errors()
        result_x = nb.run("x", "df['z'] = 1")
        assert "c" in result_x.stale_cells

    def test_unrelated_cell_does_not_stale(self):
        nb = Notebook(["s", "x", "c"])
        assert not nb.run("s", SETUP).has_errors()
        assert not nb.run("c", "df['c'] = 1\ndf.head()").has_errors()
        result_x = nb.run("x", "y = 1")
        assert "c" not in result_x.stale_cells


class TestAttributeAssignment:
    """``df.c = v`` on an existing column: pandas' __setattr__ looks c up only to
    choose between assigning the column and setting an attribute, then overwrites
    the whole column. The lookup is a membership test, recorded as a Col(df, c)
    read (TrackingData.column_membership_reads); NoReadAndWrite does not pair it
    with the cell's own write of c while c is still a column after the cell."""

    def test_tracking_marks_membership_read(self):
        nb = Notebook(["c"])
        nb.td["df"] = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        t = nb.tracking("c", "df.b = df.a + 1")
        assert t.column_reads_before_writes == {"df": {"a", "b"}}
        assert t.column_membership_reads == {"df": {"b"}}
        assert t.structural_reads == {}

    def test_attribute_assignment_is_clean(self):
        assert _nrw_locations(_run_after_setup("df.b = df.a + 1")) == []
        assert _nrw_locations(_run_after_setup("df.b = df.a + 1\ndf.head()")) == []

    def test_attribute_assignment_assigns_the_column(self):
        nb = Notebook(["s", "c"])
        assert not nb.run("s", SETUP).has_errors()
        nb.run("c", "df.b = df.a + 1")
        assert list(nb.td._real_ns["df"]["b"]) == [2, 3, 4]

    def test_reading_the_values_still_flagged(self):
        assert _nrw_locations(_run_after_setup("df.b = df.b + 1")) == ["df['b']"]
        assert _nrw_locations(_run_after_setup("y = df['b'].sum()\ndf.b = 1")) == ["df['b']"]

    def test_column_gone_after_cell_still_flagged(self):
        """A rerun finds no column b, so it sets an attribute instead."""
        assert _nrw_locations(_run_after_setup("df.b = 1\ndel df['b']")) == ["df['b']"]

    def test_new_attribute_is_not_a_column_access(self):
        result = _run_after_setup("df.zz = [1, 2, 3]")
        assert _nrw_locations(result) == []

    def test_membership_read_stays_in_read_set(self):
        """The cell still depends on the cell that created b."""
        nb = Notebook(["s", "x", "c"])
        assert not nb.run("s", SETUP).has_errors()
        assert not nb.run("c", "df.b = df.a + 1").has_errors()
        result_x = nb.run("x", "df['b'] = 0")
        assert "c" in result_x.stale_cells

    def test_attribute_assignment_after_reading_values_flagged(self):
        """A read of b's values before the assignment is not a probe."""
        assert _nrw_locations(_run_after_setup("y = df.b.sum()\ndf.b = y")) == ["df['b']"]

    def test_attribute_assignment_through_alias(self):
        result = _run_after_setup("t.b = t.a + 1", setup=SETUP + "\nt = df")
        assert _nrw_locations(result) == []


class TestOtherCellsWriteOfOwnColumn:
    """Another cell's write of a column c that the reader had itself written
    before every Cols(d) read does not conflict with that read: the reader's
    own c is what it saw (locations.wlocs_conflict_rlocs_of_cell). Applies to
    WriteAboveRead's backward check, NoReadAboveWrite and staleness. Writes of
    other columns, and Cols(d) writes, still conflict."""

    OWN_THEN_DERIVED = "df['r'] = df['a'] * 2\nsub = df[df['a'] > 1]\nm = sub['r'].mean()"
    OWN_EXISTING = "df['b'] = df['a'] * 2\nsub = df[df['a'] > 1]\nm = sub['b'].mean()"

    def _below(self, reader, writer):
        nb = Notebook(["s", "b", "c"])
        assert not nb.run("s", SETUP).has_errors()
        assert not nb.run("b", reader).has_errors()
        return nb.run("c", writer)

    def test_later_write_of_own_column_is_clean(self):
        # georgekoussa c10/c11: write r, read it through a derived frame; a later cell rewrites r
        result = self._below(self.OWN_THEN_DERIVED, "df['r'] = df['a'] * 3")
        assert not result.has_errors(), result.errors
        assert "b" not in result.stale_cells

    def test_cell_above_adding_other_column_still_stales(self):
        nb = Notebook(["s", "x", "b"])
        assert not nb.run("s", SETUP).has_errors()
        assert not nb.run("b", self.OWN_EXISTING).has_errors()
        result_x = nb.run("x", "df['z'] = 1")
        assert "b" in result_x.stale_cells

    def test_later_write_after_head_is_clean(self):
        result = self._below("df['r'] = 1\nh = df.head()", "df['r'] = 2")
        assert not result.has_errors(), result.errors

    def test_later_write_of_another_column_still_flagged(self):
        result = self._below(self.OWN_THEN_DERIVED, "df['a'] = df['a'] + 1")
        assert any(e.error_type == ErrorType.NO_WRITE_AFTER_READ for e in result.errors)

    def test_later_new_column_still_flagged(self):
        result = self._below("df['r'] = 1\nh = df.head()", "df['z'] = 2")
        assert any(e.error_type == ErrorType.NO_WRITE_AFTER_READ for e in result.errors)

    def test_cell_below_writing_own_column_is_not_read_before_write(self):
        nb = Notebook(["s", "b", "c"])
        assert not nb.run("s", SETUP).has_errors()
        # b exists already, so c writes its values only (adding a column is a Cols(d) write)
        assert not nb.run("c", "df['b'] = 5").has_errors()
        result = nb.run("b", self.OWN_EXISTING)
        assert not any(e.error_type == ErrorType.NO_READ_BEFORE_WRITE for e in result.errors), result.errors

    def test_cell_above_writing_own_column_is_no_forward_stale(self):
        nb = Notebook(["s", "x", "b"])
        assert not nb.run("s", SETUP).has_errors()
        assert not nb.run("x", "df['b'] = 5").has_errors()
        assert not nb.run("b", self.OWN_EXISTING).has_errors()
        result_x = nb.run("x", "df['b'] = 6")
        # both cells write df['b'] (write overlap); the read itself gives no reason
        reasons = result_x.staleness_reasons.get("b", [])
        assert not [r for r in reasons if r["type"] == "forward_stale"], reasons
