"""
Stress: the four validity predicates, staleness propagation, structural
operations (edit / insert / delete / move) and rollback, end to end.

Most tests finish with ``nb.assert_rerun_consistent()``: once the notebook
reports no stale cells, replaying it in a fresh kernel must reproduce every
recorded output and the final namespace. That is the guarantee the
predicates exist to provide, so it is checked directly rather than inferred
from the enforcer's own bookkeeping.
"""

import random

import pytest

NRW = "no_read_and_write"
WBR = "write_before_read"
NRBW = "no_read_before_write"
NWAR = "no_write_after_read"
UM = "unrecoverable_mutation"


# =============================================================================
# Each predicate, triggered by real code
# =============================================================================


class TestNoReadAndWrite:

    def test_rejected_and_rolled_back(self, nb):
        nb.cells(a="x = 1", b="x = x + 1")
        nb.run("a").ok()
        nb.run("b").rejected_only(NRW)
        assert nb.value("x") == 1

    def test_repeated_attempts_never_accumulate(self, nb):
        nb.cells(a="x = 1", b="x = x * 10")
        nb.run("a").ok()
        for _ in range(3):
            nb.run("b").rejected(NRW)
        assert nb.value("x") == 1

    def test_fix_by_renaming_is_clean(self, nb):
        nb.cells(a="x = 1", b="x = x + 1")
        nb.run("a").ok()
        nb.run("b").rejected(NRW)
        nb.edit("b", "x2 = x + 1")
        nb.run("b").ok()
        nb.assert_rerun_consistent()


class TestWriteBeforeRead:

    def test_reading_never_defined_name_is_name_error(self, nb):
        nb.run("a", "y = undefined_thing + 1").python_error("NameError")
        assert not nb.defined("y")

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: _check_write_before_read exempts any name present in the namespace "
        "('ambient'), even one only a since-edited cell ever wrote. Editing "
        "`x = 1` into `y = x + 1` is accepted with every cell clean, but a "
        "fresh rerun raises NameError."))
    def test_edit_away_own_definition_then_read_it(self, nb):
        nb.cells(a="w = 0", b="x = 1")
        nb.run_all()
        nb.edit("b", "y = x + 1")
        r = nb.run("b")
        assert r.status == "error" or nb.stale(), r.describe()
        if r.status == "ok":
            nb.assert_rerun_consistent()

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: after deleting the only cell that wrote x, x lingers in the "
        "namespace and counts as 'ambient', so rerunning the stale reader is "
        "accepted and the notebook is all-clean, yet a fresh rerun raises "
        "NameError."))
    def test_delete_only_writer_then_rerun_reader(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        nb.set_order(["b"])
        assert "b" in nb.stale()
        r = nb.run("b")
        if r.status == "ok" and not nb.stale():
            nb.assert_rerun_consistent()
        else:
            r.rejected(WBR)

    def test_delete_writer_with_earlier_writer_still_present(self, nb):
        nb.cells(a0="x = 0", a="x = 1", b="y = x")
        nb.run_all()
        nb.set_order(["a0", "b"])
        stale = nb.stale()
        assert "b" in stale
        nb.run_stale()
        assert nb.stale() == []
        assert nb.value("y") == 0
        nb.assert_rerun_consistent()


class TestNoReadBeforeWrite:

    def test_reader_run_after_later_writer(self, nb):
        nb.cells(a="x = 1", b="y = x", c="x = 2")
        nb.run("a").ok()
        nb.run("c").ok()
        r = nb.run("b").rejected(NRBW)
        assert "x" in r.violation_locs(NRBW)
        assert not nb.defined("y")

    def test_moving_reader_above_writer(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        nb.set_order(["b", "a"])
        assert "b" in nb.stale()
        nb.run("b").rejected(NRBW)

    def test_moving_back_restores_clean(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        nb.set_order(["b", "a"])
        nb.set_order(["a", "b"])
        nb.run_stale()
        nb.assert_rerun_consistent()


class TestNoWriteAfterRead:

    def test_redefinition_after_reader(self, nb):
        nb.cells(a="x = 1", b="y = x", c="x = 2")
        nb.run("a").ok()
        nb.run("b").ok()
        r = nb.run("c").rejected(NWAR)
        assert "x" in r.violation_locs(NWAR)
        assert nb.value("x") == 1

    def test_writer_above_reader_is_fine(self, nb):
        nb.cells(a="x = 1", b="x = 2", c="y = x")
        nb.run_all()
        assert nb.value("y") == 2
        nb.assert_rerun_consistent()

    def test_mutation_after_reader(self, nb):
        nb.cells(a="lst = [1]", b="n = len(lst)", c="lst.append(2)")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(NWAR, NRW, UM)
        assert nb.value("lst") == [1]

    def test_rebinding_name_to_equal_value_after_reader(self, nb):
        """Rebinding is a write even when the new value is equal: a later
        edit to the writer would otherwise silently diverge."""
        nb.cells(a="x = 1", b="y = x", c="x = 1")
        nb.run("a").ok()
        nb.run("b").ok()
        r = nb.run("c")
        if r.status == "ok":
            nb.assert_rerun_consistent()
        else:
            r.rejected(NWAR)


class TestContinueAfterViolation:

    def test_violation_accepted_when_enabled(self, nb):
        nb.cells(a="x = 1", b="x = x + 1")
        nb.run("a").ok()
        nb.set_continue_after_violation(True)
        r = nb.run("b")
        assert r.status == "ok", r.describe()
        assert NRW in r.predicates
        assert all(v.get("accepted") for v in r.violations)
        assert nb.value("x") == 2  # not rolled back

    def test_toggle_back_off_rejects_again(self, nb):
        nb.cells(a="x = 1", b="x = x + 1")
        nb.run("a").ok()
        nb.set_continue_after_violation(True)
        nb.run("b")
        nb.set_continue_after_violation(False)
        nb.run("b").rejected(NRW)
        assert nb.value("x") == 2


# =============================================================================
# Staleness propagation
# =============================================================================


class TestForwardStaleness:

    def test_reader_goes_stale_when_writer_reruns_changed(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        nb.edit("a", "x = 2")
        assert "a" in nb.stale()
        assert "code_changed" in nb.reasons("a")
        nb.run("a").ok()
        assert "b" in nb.stale()
        assert "forward_stale" in nb.reasons("b")
        nb.run("b").ok()
        assert nb.value("y") == 2
        nb.assert_rerun_consistent()

    def test_staleness_is_transitive_through_reruns(self, nb):
        nb.cells(a="x = 1", b="y = x * 2", c="z = y + 1", d="w = 0")
        nb.run_all()
        nb.edit("a", "x = 5")
        nb.run("a").ok()
        assert "b" in nb.stale()
        assert "d" not in nb.stale()
        nb.run("b").ok()
        assert "c" in nb.stale()
        nb.run("c").ok()
        assert nb.value("z") == 11
        nb.assert_rerun_consistent()

    def test_unrelated_cells_stay_clean(self, nb):
        nb.cells(a="x = 1\np = 0", b="y = x", c="q = p")
        nb.run_all()
        nb.edit("a", "x = 2\np = 0")
        nb.run("a").ok()
        assert "b" in nb.stale()
        if "c" not in nb.stale():
            nb.run("b").ok()
            nb.assert_rerun_consistent()

    def test_later_writer_overlap_goes_stale(self, nb):
        """a and b both write x; rerunning a clobbers b's x, so b must rerun."""
        nb.cells(a="x = 1", b="x = 2", c="y = x")
        nb.run_all()
        nb.edit("a", "x = 10")
        nb.run("a").ok()
        assert "b" in nb.stale()
        nb.run_stale()
        assert nb.value("y") == 2
        nb.assert_rerun_consistent()


class TestBackwardStaleness:

    def test_last_writer_stops_writing(self, nb):
        """b was the last writer of x; once b stops writing x the namespace
        holds b's stale value, so a (the remaining writer) must rerun."""
        nb.cells(a="x = 1", b="x = 2")
        nb.run_all()
        nb.edit("b", "other = 3")
        nb.run("b").ok()
        assert "a" in nb.stale()
        assert "backward_stale" in nb.reasons("a")
        nb.run("a").ok()
        assert nb.value("x") == 1
        nb.assert_rerun_consistent()

    def test_delete_last_writer(self, nb):
        nb.cells(a="x = 1", b="x = 2", c="y = x")
        nb.run_all()
        nb.set_order(["a", "c"])
        stale = nb.stale()
        assert "c" in stale
        nb.run_stale()
        assert nb.value("y") == 1
        nb.assert_rerun_consistent()


# =============================================================================
# Edits
# =============================================================================


class TestEdits:

    @pytest.mark.parametrize("cosmetic", [
        "x = 1  # comment",
        "x  =  1",
        "# leading comment\nx = 1",
        "x = 1\n\n\n",
        "x = (1)",
    ])
    def test_cosmetic_edit_keeps_cell_clean(self, nb, cosmetic):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        stale = nb.edit("a", cosmetic)
        assert stale == []
        nb.assert_rerun_consistent()

    @pytest.mark.parametrize("meaningful", ["x = 2", "x = 1.0", "x = '1'", "x = 1\nz = 0", "x = -1"])
    def test_meaningful_edit_marks_stale(self, nb, meaningful):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        assert "a" in nb.edit("a", meaningful)

    def test_edit_then_revert_clears(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        assert "a" in nb.edit("a", "x = 2")
        assert nb.edit("a", "x = 1") == []
        nb.assert_rerun_consistent()

    def test_edit_reader_only_stales_reader(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        assert nb.edit("b", "y = x + 100") == ["b"]

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: check() takes the rollback snapshot, then clear_pre_execution_reasons "
        "drops CODE_CHANGED; CellStateSnapshot has no `reasons` field, so "
        "rollback_last_check cannot restore it. A rejected rerun of an edited "
        "cell leaves it reported CLEAN with source that never committed."))
    def test_rejected_rerun_keeps_cell_stale(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        nb.edit("b", "y = x\nx = x + 1")
        nb.run("b").rejected(NRW)
        assert "b" in nb.stale()
        assert nb.value("y") == 1
        assert nb.edit("b", "y = x") == []
        nb.assert_rerun_consistent()

    def test_unparseable_edit_marks_stale(self, nb):
        nb.cells(a="x = 1")
        nb.run_all()
        assert "a" in nb.edit("a", "x = = 1")


# =============================================================================
# Insert / delete / move
# =============================================================================


class TestStructure:

    def test_insert_new_cell_only_new_cell_is_stale(self, nb):
        """Inserting a cell stales nothing but the never-executed newcomer."""
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        nb.sources["n"] = "z = 0"
        assert nb.set_order(["a", "n", "b"]).get("stale_cells") == ["n"]
        assert nb.reasons("n") == {"never_executed"}
        nb.run("n").ok()
        nb.assert_rerun_consistent()

    def test_insert_and_run_new_writer_between(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        nb.sources["n"] = "x = 5"
        nb.set_order(["a", "n", "b"])
        r = nb.run("n")
        # n rebinds x read by b below it: b must rerun (or n is rejected).
        if r.status == "ok":
            assert "b" in nb.stale()
            nb.run("b").ok()
            assert nb.value("y") == 5
            nb.assert_rerun_consistent()
        else:
            r.rejected()

    def test_delete_reader_is_harmless(self, nb):
        nb.cells(a="x = 1", b="y = x")
        nb.run_all()
        assert nb.set_order(["a"]).get("stale_cells") == []

    def test_move_independent_cells(self, nb):
        nb.cells(a="x = 1", b="y = 2", c="z = x + y")
        nb.run_all()
        nb.set_order(["b", "a", "c"])
        nb.run_stale()
        nb.assert_rerun_consistent()

    def test_move_writer_below_reader(self, nb):
        nb.cells(a="x = 1", b="y = x", c="z = 0")
        nb.run_all()
        nb.set_order(["b", "c", "a"])
        assert "b" in nb.stale()
        nb.run("b").rejected(NRBW)

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: _handle_moves only checks write▷read conflicts between crossed "
        "cells. Swapping two writers of x marks nothing stale, so the session "
        "keeps x=2/y=2 while a fresh top-to-bottom run yields x=1/y=1."))
    def test_swap_two_writers_of_same_name(self, nb):
        nb.cells(a="x = 1", b="x = 2", c="y = x")
        nb.run_all()
        nb.set_order(["b", "a", "c"])
        nb.run_stale()
        nb.assert_rerun_consistent()


# =============================================================================
# Random walks over a functional pipeline
# =============================================================================


PIPELINE = {
    "c0": "base = {k}",
    "c1": "scale = {k} + 1",
    "c2": "xs = [base * i for i in range(5)]",
    "c3": "ys = [v * scale for v in xs]",
    "c4": "total = sum(ys)",
    "c5": "label = f'total={{total}} scale={{scale}}'",
    "c6": "print(label)",
}


@pytest.mark.parametrize("seed", range(6))
def test_random_edit_and_run_walk(nb, seed):
    """Random edits and out-of-order runs; rejections are fine, but once the
    stale cells are rerun in document order the notebook must be clean and
    rerun consistent."""
    rng = random.Random(seed)
    consts = {cid: 1 for cid in PIPELINE}
    nb.cells(**{cid: src.format(k=1) for cid, src in PIPELINE.items()})
    nb.run_all()

    for _ in range(12):
        cid = rng.choice(nb.order)
        if "{k}" in PIPELINE[cid] and rng.random() < 0.5:
            consts[cid] = rng.randint(0, 9)
            nb.edit(cid, PIPELINE[cid].format(k=consts[cid]))
        r = nb.run(cid)
        assert r.status == "ok" or r.rejected_flag, r.describe()

    for _ in range(len(nb.order) + 1):
        stale = nb.stale()
        if not stale:
            break
        first = next(c for c in nb.order if c in stale)
        nb.run(first).ok()
    assert nb.stale() == []
    nb.assert_rerun_consistent()


@pytest.mark.parametrize("seed", range(4))
def test_random_order_permutation_then_repair(nb, seed):
    """Shuffle a notebook of independent writers and one aggregator; repair
    by running stale cells top-down. Any acceptance must be sound."""
    rng = random.Random(100 + seed)
    nb.cells(p="p = 1", q="q = 2", r="r = 3", s="s = p + q + r")
    nb.run_all()
    order = ["p", "q", "r"]
    rng.shuffle(order)
    nb.set_order(order + ["s"])
    nb.run_stale()
    nb.assert_rerun_consistent()
