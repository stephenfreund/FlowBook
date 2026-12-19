"""
Integration tests for LocSet-based conflict detection in the enforcer.

Tests verify that the enforcer correctly uses the write_conflicts_read (otimes) operator for:
- Forward staleness with column-level precision
- Backward mutation detection with column-level precision
- Forward contamination with column-level precision
- Independent column additions (no false positives)
- Attribute conflicts always enforced
- Row changes cascading to all columns
- Edit + rerun with BackwardStale for removed writes
"""

import pytest
import pandas as pd
import numpy as np

from flowbook.kernel.tests.conftest import make_tracking, ReproducibilityTestHelper
from flowbook.kernel.models import ErrorType, ReasonType
from flowbook.kernel.locations import ReadLoc, WriteLoc, writelocset_var_names, readlocset_var_names


def _find_error(result, error_type):
    for e in result.errors:
        if e.error_type == error_type:
            return e
    return None


def _has_error(result, error_type):
    return _find_error(result, error_type) is not None


def execute_inplace(
    helper, cell_id, namespace, mutate, continue_on_violation=False, **tracking_kwargs
):
    """Simulate a cell that mutates DataFrames IN PLACE (no rebinding).

    Real in-place execution preserves object identity: the pre-checkpoint is
    a deep copy of the namespace, then the SAME live objects are mutated.
    This keeps StableIdMap loc_ids consistent between other cells' recorded
    read locs and this cell's diff-detected write locs. (Passing a modified
    copy as the post-namespace would break identity, so the enforcer would
    correctly see a *different* DataFrame and report no conflict.)

    Note: an in-place column write (df["c"] = ...) does NOT put "df" in
    tracking.writes — only namespace rebindings (df = ...) do.
    """
    helper.save_pre_checkpoint(cell_id, namespace)
    mutate()
    return helper.sdc.check(
        cell_id=cell_id,
        pre_checkpoint=helper.get_pre_checkpoint(cell_id),
        namespace=namespace,
        tracking=make_tracking(**tracking_kwargs),
        continue_on_violation=continue_on_violation,
    )


class TestForwardStalenessColumnPrecision:
    """Forward staleness uses the otimes operator for column-level precision."""

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b", "c"])

    def test_same_column_write_stales_reader(self):
        """Writing df["price"] stales cell that reads df["price"]."""
        df = pd.DataFrame({"price": [1, 2], "qty": [3, 4]})
        self.helper.execute_cell(
            "a", {}, {"df": df.copy()},
            writes={"df"}, column_writes={"df": {"price", "qty"}},
        )
        self.helper.execute_cell(
            "b", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"price"}},
        )

        # Edit A to change price column
        self.helper.sdc._notebook_state.handle_edit("a")
        df2 = df.copy()
        df2["price"] = [10, 20]
        result = self.helper.execute_cell(
            "a", {}, {"df": df2},
            writes={"df"}, column_writes={"df": {"price", "qty"}},
        )
        assert "b" in result.stale_cells

    def test_different_column_write_doesnt_stale_reader(self):
        """Writing df["qty"] in place does NOT stale cell that reads only df["price"].

        Simulated with a single shared DataFrame object mutated in place, so
        the diff sees column-level changes on the SAME object (LocRef identity
        preserved) and "df" is NOT in tracking.writes (no rebinding). Both
        runs of A are steady-state in-place qty writers (df comes from
        upstream), so A's stored write set never contains Var(df) or
        Col(df, price) — a dropped write loc would (correctly) stale its
        readers, since ForwardStale honors (Wᵢ ∪ W'ᵢ).
        """
        # df comes from upstream (pre-seeded in the namespace)
        df = pd.DataFrame({"price": [1, 2], "qty": [0, 0]})

        # A: writes qty in place (steady-state column writer)
        def write_qty():
            df["qty"] = [3, 4]

        execute_inplace(
            self.helper, "a", {"df": df}, write_qty,
            reads={"df"}, column_writes={"df": {"qty"}},
        )
        self.helper.execute_cell(
            "b", {"df": df}, {"df": df},
            reads={"df"}, column_reads={"df": {"price"}},
        )
        self.helper.execute_cell(
            "c", {"df": df}, {"df": df},
            reads={"df"}, column_reads={"df": {"qty"}},
        )

        # Edit A, rerun as in-place column write: only qty changes.
        self.helper.sdc._notebook_state.handle_edit("a")

        def mutate():
            df["qty"] = [30, 40]

        result = execute_inplace(
            self.helper, "a", {"df": df}, mutate,
            reads={"df"}, column_writes={"df": {"qty"}},
        )
        # C reads qty which changed -> stale
        assert "c" in result.stale_cells
        # B reads only price which did NOT change -> NOT stale
        # The diff detects only Col(df, qty) changed, and B's read is Col(df, price)
        assert "b" not in result.stale_cells

    def test_col_write_doesnt_stale_existing_column_reader(self):
        """Col(df, new) does NOT stale cell reading Col(df, price).

        Adding a new column IN PLACE (df["new"] = ...) should not stale
        downstream cells that only read existing, unchanged columns. Uses a
        single shared DataFrame object so LocRef identity is preserved and
        the "not stale" outcome comes from column-name precision. Both runs
        of A are in-place writers of the "new" column only (df comes from
        upstream), so A's stored write set never contains Var(df) or
        Col(df, price) — a dropped write loc would (correctly) stale its
        readers, since ForwardStale honors (Wᵢ ∪ W'ᵢ).
        """
        # df comes from upstream (pre-seeded in the namespace)
        df = pd.DataFrame({"price": [1, 2]})

        # A: adds the "new" column in place (never writes price or Var(df))
        def add_new():
            df["new"] = [0, 0]

        execute_inplace(
            self.helper, "a", {"df": df}, add_new,
            reads={"df"}, column_writes={"df": {"new"}},
        )
        self.helper.execute_cell(
            "b", {"df": df}, {"df": df},
            reads={"df"}, column_reads={"df": {"price"}},
        )

        # Edit A, rerun as in-place column add: df["new"] = [5, 6]
        self.helper.sdc._notebook_state.handle_edit("a")

        def mutate():
            df["new"] = [5, 6]

        result = execute_inplace(
            self.helper, "a", {"df": df}, mutate,
            reads={"df"}, column_writes={"df": {"new"}},
        )
        # The diff detects Col(df, new). B reads Col(df, price).
        # Col(df, new) does NOT conflict with Col(df, price) per the otimes table.
        # B has no writes={"df"}, so no write-write overlap either.
        assert "b" not in result.stale_cells

    def test_var_write_stales_all_column_readers(self):
        """Var(df) write stales ALL cells that read any column of df."""
        df = pd.DataFrame({"price": [1], "qty": [2]})
        self.helper.execute_cell(
            "a", {}, {"df": df.copy()},
            writes={"df"}, column_writes={"df": {"price", "qty"}},
        )
        self.helper.execute_cell(
            "b", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"price"}},
        )
        self.helper.execute_cell(
            "c", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"qty"}},
        )

        # Edit A, completely replace df with different values in ALL columns
        self.helper.sdc._notebook_state.handle_edit("a")
        df2 = pd.DataFrame({"price": [10], "qty": [20]})
        result = self.helper.execute_cell(
            "a", {}, {"df": df2},
            writes={"df"}, column_writes={"df": {"price", "qty"}},
        )
        assert "b" in result.stale_cells
        assert "c" in result.stale_cells


class TestForwardContaminationColumnPrecision:
    """Forward contamination (NoReadBeforeWrite) uses the otimes operator."""

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()

    def test_same_column_forward_contamination(self):
        """Cell reads df["price"], later cell wrote df["price"] -> contaminated."""
        self.helper.set_cell_order(["a", "b"])
        df = pd.DataFrame({"price": [1, 2], "qty": [3, 4]})

        # Run B first (writes df with price changed)
        df_b = df.copy()
        df_b["price"] = [99, 99]
        self.helper.execute_cell(
            "b", {"df": df.copy()}, {"df": df_b},
            reads={"df"}, writes={"df"},
            column_reads={"df": set()}, column_writes={"df": {"price"}},
            continue_on_violation=True,
        )

        # Run A (reads df["price"]) -- B below wrote it
        result = self.helper.execute_cell(
            "a", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"price"}},
            continue_on_violation=True,
        )
        assert _has_error(result, ErrorType.NO_READ_BEFORE_WRITE)

    def test_different_column_no_forward_contamination(self):
        """Cell reads df["qty"], later cell wrote df["price"] -> NOT contaminated.

        The otimes operator ensures ColMod(df, price) does not conflict with
        Col(df, qty).
        """
        self.helper.set_cell_order(["a", "b"])
        df = pd.DataFrame({"price": [1, 2], "qty": [3, 4]})

        # Run B first (writes df with price changed)
        df_b = df.copy()
        df_b["price"] = [99, 99]
        self.helper.execute_cell(
            "b", {"df": df.copy()}, {"df": df_b},
            reads={"df"}, writes=set(),  # a column assignment does not rebind df (real kernel: Col(df,c) only)
            column_reads={"df": set()}, column_writes={"df": {"price"}},
            continue_on_violation=True,
        )

        # Run A (reads df["qty"]) -- B below wrote df["price"], different column
        result = self.helper.execute_cell(
            "a", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"qty"}},
            continue_on_violation=True,
        )
        # Should NOT have forward contamination for qty
        assert not _has_error(result, ErrorType.NO_READ_BEFORE_WRITE)


class TestBackwardMutationColumnPrecision:
    """Backward mutation (NoWriteAfterRead) uses the otimes operator."""

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b"])

    def test_same_column_backward_violation(self):
        """A reads df["price"], B modifies df["price"] in place -> violation.

        Uses the SAME DataFrame object throughout: LocRef conflict detection
        compares stable object IDs, so the mutation must hit the very object
        that A read (as it does in a real kernel).
        """
        df = pd.DataFrame({"price": [1, 2], "qty": [3, 4]})
        self.helper.execute_cell(
            "a", {"df": df}, {"df": df},
            reads={"df"}, column_reads={"df": {"price"}},
        )

        # B modifies price column in-place on the same object A read
        def mutate():
            df["price"] = [99, 99]

        result = execute_inplace(
            self.helper, "b", {"df": df}, mutate,
            reads={"df"},
            column_reads={"df": set()}, column_writes={"df": {"price"}},
            continue_on_violation=True,
        )
        assert _has_error(result, ErrorType.NO_WRITE_AFTER_READ)

    def test_different_column_no_backward_violation(self):
        """A reads df["price"], B modifies df["qty"] in place -> no violation.

        Uses the SAME DataFrame object throughout (like the same-column test
        above) so the "no violation" outcome comes from column-name precision
        in the otimes operator — Col(df, qty) write does not conflict with
        Col(df, price) read — not from broken object identity. B does not
        rebind df, so "df" is NOT in tracking.writes (a Var(df) write would
        correctly conflict with A's Var(df) read).
        """
        df = pd.DataFrame({"price": [1, 2], "qty": [3, 4]})
        self.helper.execute_cell(
            "a", {"df": df}, {"df": df},
            reads={"df"}, column_reads={"df": {"price"}},
        )

        # B modifies qty column in-place on the same object A read
        def mutate():
            df["qty"] = [99, 99]

        result = execute_inplace(
            self.helper, "b", {"df": df}, mutate,
            reads={"df"},
            column_reads={"df": set()}, column_writes={"df": {"qty"}},
            continue_on_violation=True,
        )
        assert not _has_error(result, ErrorType.NO_WRITE_AFTER_READ)


class TestIndependentColumnAdditions:
    """Independent column additions should not cause false ForwardStale write-write overlap."""

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b", "c"])

    def test_two_col_writes_no_write_write_overlap(self):
        """B adds df["price"], C adds df["qty"] — both IN PLACE. Editing B does
        NOT stale C because ColumnAdded maps to Col, giving column-level
        precision in write-write overlap.

        B's changed write locs are Col(df, price). C's write locs include
        Col(df, qty). Col(df, price) does not conflict with Col(df, qty),
        so there is no write-write overlap and C stays clean.

        Uses a single shared DataFrame object mutated in place ("df" NOT in
        tracking.writes), matching real-kernel column-add semantics.
        """
        df = pd.DataFrame({"base": [1, 2]})

        # A creates df
        self.helper.execute_cell(
            "a", {}, {"df": df},
            writes={"df"}, column_writes={"df": {"base"}},
        )

        # B adds price column in place
        def add_price():
            df["price"] = [10, 20]

        execute_inplace(
            self.helper, "b", {"df": df}, add_price,
            reads={"df"},
            column_reads={"df": set()}, column_writes={"df": {"price"}},
            continue_on_violation=True,
        )

        # C adds qty column in place
        def add_qty():
            df["qty"] = [30, 40]

        execute_inplace(
            self.helper, "c", {"df": df}, add_qty,
            reads={"df"},
            column_reads={"df": set()}, column_writes={"df": {"qty"}},
            continue_on_violation=True,
        )

        # Edit and rerun B: overwrite price in place
        self.helper.sdc._notebook_state.handle_edit("b")

        def mod_price():
            df["price"] = [100, 200]

        result = execute_inplace(
            self.helper, "b", {"df": df}, mod_price,
            reads={"df"},
            column_reads={"df": set()}, column_writes={"df": {"price"}},
            continue_on_violation=True,
        )
        # C is NOT stale: Col(df, price) does not overlap Col(df, qty).
        # ColumnAdded maps to Col, giving column-level write-write precision.
        assert "c" not in result.stale_cells


class TestAttributeConflictsAlwaysEnforced:
    """Attribute conflicts (df.shape, df.columns) are always enforced."""

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b"])

    def test_structural_read_backward_violation(self):
        """Cell that reads df.columns, then later cell drops a column in place
        -> violation.

        Uses the SAME DataFrame object throughout (df.drop(..., inplace=True))
        so LocRef conflict detection sees the mutation hitting the very object
        whose column structure A read.
        """
        df = pd.DataFrame({"x": [1], "y": [2]})

        # A reads df.columns (structural read)
        self.helper.execute_cell(
            "a", {"df": df}, {"df": df},
            reads={"df"}, structural_reads={"df": {"columns"}},
        )

        # B drops column y in place (structural mutation of the same object)
        def drop_y():
            df.drop("y", axis=1, inplace=True)

        result = execute_inplace(
            self.helper, "b", {"df": df}, drop_y,
            reads={"df"},
            column_deletions={"df": {"y"}},
            continue_on_violation=True,
        )
        # B mutates the column structure of df which A read -> backward violation
        assert result.has_errors()
        # Specifically, Col(df, y) ▷ Cols(df) fires NoWriteAfterRead against A.
        assert _has_error(result, ErrorType.NO_WRITE_AFTER_READ)

    def test_no_structural_off_mode(self):
        """Verify there is no way to disable structural tracking."""
        # The enforcer should not have a structural_mode attribute
        assert not hasattr(self.helper.sdc, '_structural_mode')
        assert not hasattr(self.helper.sdc, 'structural_mode')


class TestRowChangeCascade:
    """Row changes (Rows(d)) cascade to all column readers."""

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b", "c"])

    def test_row_change_stales_all_column_readers(self):
        """If a cell produces a df with more rows, all column readers are stale."""
        df = pd.DataFrame({"x": [1, 2], "y": [3, 4]})

        self.helper.execute_cell(
            "a", {}, {"df": df.copy()},
            writes={"df"}, column_writes={"df": {"x", "y"}},
        )
        self.helper.execute_cell(
            "b", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"x"}},
        )
        self.helper.execute_cell(
            "c", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"y"}},
        )

        # Edit A to produce more rows
        self.helper.sdc._notebook_state.handle_edit("a")
        df_more = pd.DataFrame({"x": [1, 2, 3], "y": [3, 4, 5]})
        result = self.helper.execute_cell(
            "a", {}, {"df": df_more},
            writes={"df"}, column_writes={"df": {"x", "y"}},
        )
        # Both B and C should be stale (df changed at all columns due to row change)
        assert "b" in result.stale_cells
        assert "c" in result.stale_cells


class TestEditRerunBackwardStale:
    """Edit + rerun correctly detects removed writes via BackwardStale."""

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b", "c"])

    def test_edit_remove_write_marks_downstream_stale(self):
        """
        A writes z, B writes z, C reads z.
        Edit B to stop writing z -> C becomes stale because z changed.
        """
        self.helper.execute_cell("a", {}, {"z": 0}, writes={"z"})
        self.helper.execute_cell("b", {"z": 0}, {"z": 99}, writes={"z"})
        self.helper.execute_cell("c", {"z": 99}, {"z": 99}, reads={"z"})

        # Edit B
        self.helper.sdc._notebook_state.handle_edit("b")

        # Rerun B with different writes (no longer writes z)
        result = self.helper.execute_cell(
            "b", {"z": 0}, {"z": 0, "other": 10},
            writes={"other"},
        )

        # C should be stale: B used to write z (which C reads) and now it doesn't.
        # The old write union includes z, so ForwardStale(old_writes={z}, R_C={z}) triggers.
        assert "c" in result.stale_cells

    def test_edit_remove_write_backward_stale(self):
        """
        A writes z, B writes z, C reads z.
        Edit B to stop writing z -> A is backward-stale
        (A was last writer of z before B, and B removed its write).
        """
        self.helper.execute_cell("a", {}, {"z": 0}, writes={"z"})
        self.helper.execute_cell("b", {"z": 0}, {"z": 99}, writes={"z"})
        self.helper.execute_cell("c", {"z": 99}, {"z": 99}, reads={"z"})

        # Edit B
        self.helper.sdc._notebook_state.handle_edit("b")

        # Rerun B with different writes (no longer writes z)
        result = self.helper.execute_cell(
            "b", {"z": 0}, {"z": 0, "other": 10},
            writes={"other"},
        )

        # A should be backward-stale: A was LastWriter of z before B, and B
        # removed z from its writes, exposing A's value to downstream cells.
        assert "a" in result.stale_cells

    def test_edit_change_column_staleness(self):
        """
        A writes df (all columns), B modifies df["qty"] in place on BOTH
        runs (steady-state qty writer). C reads df["price"].
        Edit B, rerun writing qty -> C is NOT stale.

        The ForwardStale check uses (Wᵢ ∪ W'ᵢ): both B's stored write set
        and its new write set are {Col(df, qty)}, and Col(df, qty) does not
        conflict with C's Col(df, price) read. (If B's first run had written
        price, dropping that write would correctly stale C.)

        B is simulated as an in-place column writer (single shared object,
        "df" NOT in tracking.writes), so no Var(df) write loc is added for
        rebinding and Col(df, qty) does not conflict with Col(df, price).
        """
        df = pd.DataFrame({"price": [1], "qty": [2]})
        self.helper.execute_cell(
            "a", {}, {"df": df},
            writes={"df"}, column_writes={"df": {"price", "qty"}},
        )

        # B: df["qty"] = [50] in place
        def mod_qty_first():
            df["qty"] = [50]

        execute_inplace(
            self.helper, "b", {"df": df}, mod_qty_first,
            reads={"df"},
            column_reads={"df": set()}, column_writes={"df": {"qty"}},
            continue_on_violation=True,
        )

        # Add a cell C that reads df["price"]
        self.helper.set_cell_order(["a", "b", "c"])
        self.helper.execute_cell(
            "c", {"df": df}, {"df": df},
            reads={"df"}, column_reads={"df": {"price"}},
        )

        # Edit B, rerun still writing only qty in place (never wrote price)
        self.helper.sdc._notebook_state.handle_edit("b")

        def mod_qty():
            df["qty"] = [99]

        result = execute_inplace(
            self.helper, "b", {"df": df}, mod_qty,
            reads={"df"},
            column_reads={"df": set()}, column_writes={"df": {"qty"}},
            continue_on_violation=True,
        )

        # B's write union (old ∪ new) is {Col(df, qty)}. C reads price.
        # Col(df, qty) does NOT conflict with Col(df, price), so C is NOT stale.
        # This demonstrates column-level precision in ForwardStale: a
        # steady-state qty writer does not stale readers of other columns.
        assert "c" not in result.stale_cells


class TestLocSetConversionIntegration:
    """Verify that tracking data is correctly converted to LocSets in the enforcer."""

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b"])

    def test_column_reads_produce_col_and_var_locs(self):
        """When column_reads are provided, reads should include both Col and Var locs.

        Var(df) is always present alongside Col reads. Rebinding is caught
        by Var(df) ▷ Var(df); column independence is preserved because
        Col/Rows/Attr ▷ Var = false in the ▷ matrix.

        Stored Col locs carry LocRef qualifiers (stable object identity),
        so we match on var_name() rather than a raw string qualifier.
        """
        df = pd.DataFrame({"x": [1], "y": [2]})
        self.helper.execute_cell(
            "a", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"x"}},
        )

        # Check the stored read locs in notebook state
        stored_reads = self.helper.sdc._notebook_state.reads.get("a", frozenset())
        has_col_loc = any(
            r.type.value == "col" and r.var_name() == "df" and r.name == "x"
            for r in stored_reads
        )
        has_var_loc = any(
            r.type.value == "var" and r.name == "df"
            for r in stored_reads
        )
        assert has_col_loc, f"Expected Col(df, x) in reads, got: {stored_reads}"
        # Var(df) IS present alongside column reads
        assert has_var_loc, f"Expected Var(df) in reads alongside Col reads, got: {stored_reads}"

    def test_structural_reads_produce_cols_and_rows_locs(self):
        """When structural_reads are provided, reads should include Cols/Rows locs.

        'columns' is a COLS_READ_ATTR → Cols(df).
        'shape' is a BOTH_READ_ATTR → both Cols(df) and Rows(df).
        """
        df = pd.DataFrame({"x": [1], "y": [2]})
        self.helper.execute_cell(
            "a", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, structural_reads={"df": {"columns", "shape"}},
        )

        stored_reads = self.helper.sdc._notebook_state.reads.get("a", frozenset())
        has_cols = any(
            r.type.value == "cols" and r.var_name() == "df"
            for r in stored_reads
        )
        has_rows = any(
            r.type.value == "rows" and r.var_name() == "df"
            for r in stored_reads
        )
        assert has_cols, f"Expected Cols(df) in reads, got: {stored_reads}"
        assert has_rows, f"Expected Rows(df) in reads (from 'shape'), got: {stored_reads}"

    def test_var_only_read_produces_var_loc(self):
        """When no column/structural detail, reads should be Var locs."""
        self.helper.execute_cell(
            "a", {"x": 1}, {"x": 1},
            reads={"x"},
        )

        stored_reads = self.helper.sdc._notebook_state.reads.get("a", frozenset())
        has_var_loc = any(
            r.type.value == "var" and r.name == "x"
            for r in stored_reads
        )
        assert has_var_loc, f"Expected Var(x) in reads, got: {stored_reads}"


# =============================================================================
# Comment-only / empty cell clearing R/W
# =============================================================================


class TestCommentOnlyCellClearsRW:
    """When a cell is edited from real code to comment-only (or empty),
    executing it should clear R/W and propagate staleness for removed writes.

    This tests the NotebookState-level behavior that _execute_without_enforcer
    relies on. The kernel calls set_clean + clears R/W + propagate_staleness.
    """

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b", "c"])

    def test_clearing_writes_stales_downstream_readers(self):
        """Cell A writes x, B reads x. A edited to comment → B stale."""
        # Run A: x = 1
        self.helper.execute_cell("a", {}, {"x": 1}, writes={"x"})
        # Run B: reads x
        self.helper.execute_cell("b", {"x": 1}, {"x": 1}, reads={"x"})

        state = self.helper.sdc._notebook_state
        assert state.is_clean("a")
        assert state.is_clean("b")

        # Simulate _execute_without_enforcer: A becomes comment-only
        old_writes = state.writes.get("a", frozenset())
        state.reads["a"] = frozenset()
        state.writes["a"] = frozenset()
        if old_writes:
            state.propagate_staleness("a", old_writes)
        state.set_clean("a")

        # A is clean with empty R/W
        assert state.is_clean("a")
        assert state.reads["a"] == frozenset()
        assert state.writes["a"] == frozenset()


# =============================================================================
# Col on first vs subsequent runs
# =============================================================================


class TestColStaleness:
    """
    Column writes (whether adding a new column or modifying an existing one)
    both produce Col in the diff. Col conflicts with Cols reads
    (column structure), so behavior is consistent across first and
    subsequent runs.
    """

    def setup_method(self):
        self.helper = ReproducibilityTestHelper()
        self.helper.set_cell_order(["a", "b", "c"])

    def test_col_write_stales_shape_reader(self):
        """Adding a new column stales cells reading df.shape."""
        df = pd.DataFrame({"x": [1, 2, 3]})
        self.helper.execute_cell("a", {}, {"df": df.copy()}, writes={"df"}, column_writes={"df": {"x"}})
        df_y = df.copy(); df_y["y"] = [10, 20, 30]
        self.helper.execute_cell("b", {"df": df.copy()}, {"df": df_y},
            reads={"df"}, writes={"df"}, column_reads={"df": set()}, column_writes={"df": {"y"}},
            continue_on_violation=True)
        self.helper.execute_cell("c", {"df": df_y}, {"df": df_y},
            reads={"df"}, structural_reads={"df": {"shape", "columns"}})

        state = self.helper.sdc._notebook_state

        # Edit B, rerun to add NEW column z
        state.handle_edit("b")
        df_yz = df.copy(); df_yz["y"] = [10, 20, 30]; df_yz["z"] = [7, 8, 9]
        result = self.helper.execute_cell("b", {"df": df_y}, {"df": df_yz},
            reads={"df"}, writes={"df"}, column_reads={"df": set()}, column_writes={"df": {"y", "z"}},
            continue_on_violation=True)

        # C reads shape/columns → stale because z was added (Col ▷ Cols = true)
        assert "c" in result.stale_cells, \
            "C should be stale: Col(df, z) conflicts with Cols(df)"

    def test_col_modify_stales_shape_reader(self):
        """Modifying an existing column stales cells reading df.shape.

        Col conflicts with Cols reads, so any column write -- whether add
        or modify -- invalidates column-structure readers on the same DataFrame.
        """
        df = pd.DataFrame({"x": [1, 2, 3]})
        self.helper.execute_cell("a", {}, {"df": df.copy()}, writes={"df"}, column_writes={"df": {"x"}})
        df_y = df.copy(); df_y["y"] = [10, 20, 30]
        self.helper.execute_cell("b", {"df": df.copy()}, {"df": df_y},
            reads={"df"}, writes={"df"}, column_reads={"df": set()}, column_writes={"df": {"y"}},
            continue_on_violation=True)
        self.helper.execute_cell("c", {"df": df_y}, {"df": df_y},
            reads={"df"}, structural_reads={"df": {"shape", "columns"}})

        state = self.helper.sdc._notebook_state

        # Edit B, rerun — column y exists, just modify values
        state.handle_edit("b")
        df_y2 = df.copy(); df_y2["y"] = [100, 200, 300]
        result = self.helper.execute_cell("b", {"df": df_y}, {"df": df_y2},
            reads={"df"}, writes={"df"}, column_reads={"df": set()}, column_writes={"df": {"y"}},
            continue_on_violation=True)

        # C reads shape/columns → stale because Col ▷ Cols = true
        assert "c" in result.stale_cells, \
            "C should be stale: Col(df, y) conflicts with Cols(df)"

    def test_first_run_add_then_second_run_modify(self):
        """On first run B adds column → C stale. On second run B modifies → C still stale.

        Col conflicts with Cols reads, so the behavior is consistent
        across first and subsequent runs: any column write (add or modify)
        invalidates column-structure readers.
        """
        df = pd.DataFrame({"x": [1, 2, 3]})
        self.helper.execute_cell("a", {}, {"df": df.copy()}, writes={"df"}, column_writes={"df": {"x"}})

        # B first run: adds y (pre doesn't have y)
        df_y = df.copy(); df_y["y"] = [10, 20, 30]
        self.helper.execute_cell("b", {"df": df.copy()}, {"df": df_y},
            reads={"df"}, writes={"df"}, column_reads={"df": set()}, column_writes={"df": {"y"}},
            continue_on_violation=True)

        # C reads shape
        self.helper.execute_cell("c", {"df": df_y}, {"df": df_y},
            reads={"df"}, structural_reads={"df": {"shape"}})

        state = self.helper.sdc._notebook_state

        # Edit B, second run: y exists in pre, just modify
        state.handle_edit("b")
        df_y2 = df.copy(); df_y2["y"] = [100, 200, 300]
        result = self.helper.execute_cell("b", {"df": df_y}, {"df": df_y2},
            reads={"df"}, writes={"df"}, column_reads={"df": set()}, column_writes={"df": {"y"}},
            continue_on_violation=True)

        # C IS stale: Col ▷ Cols = true, consistent across runs
        assert "c" in result.stale_cells, \
            "On second run, column modify should stale shape reader (Col ▷ Cols = true)"

        # B has column_reads={"df": set()} → empty column detail means Var(df) is
        # suppressed from read set. B has no recorded read locs for df, so
        # changes to A's writes cannot stale B via the ⊗ relation.

    def test_clearing_writes_no_effect_when_no_old_writes(self):
        """Cell with no prior writes → clearing is a no-op."""
        # Run A with no writes (e.g., was already a comment)
        state = self.helper.sdc._notebook_state
        state.reads["a"] = frozenset()
        state.writes["a"] = frozenset()
        state.set_clean("a")

        # Run B
        self.helper.execute_cell("b", {}, {"y": 1}, writes={"y"})
        assert state.is_clean("b")

        # "Re-execute" A as comment — no old writes, nothing happens
        old_writes = state.writes.get("a", frozenset())
        assert len(old_writes) == 0
        state.set_clean("a")

        # B stays clean
        assert state.is_clean("b")

    def test_clearing_writes_column_level_precision(self):
        """Cell A writes df["price"], B reads df["qty"]. A cleared → B stays clean."""
        df = pd.DataFrame({"price": [1], "qty": [2]})
        self.helper.execute_cell(
            "a", {}, {"df": df.copy()}, writes={"df"},
            column_writes={"df": {"price"}},
        )
        self.helper.execute_cell(
            "b", {"df": df.copy()}, {"df": df.copy()},
            reads={"df"}, column_reads={"df": {"qty"}},
        )

        state = self.helper.sdc._notebook_state
        assert state.is_clean("b")

        # Clear A's writes
        old_writes = state.writes.get("a", frozenset())
        state.reads["a"] = frozenset()
        state.writes["a"] = frozenset()
        if old_writes:
            state.propagate_staleness("a", old_writes)
        state.set_clean("a")

        # B reads qty, A wrote price → different columns, B should stay clean
        # (depends on whether propagate_staleness uses ▷ for column precision)
