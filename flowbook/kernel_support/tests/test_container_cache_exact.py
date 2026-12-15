"""
Regression tests: the large primitive-container cache must never report a
changed container as unchanged.

Before the fix, the cache compared stored hashes:
- are_primitive_containers_equal() compared the stored hash of an original with
  the stored hash of its copy (the same number), so an in-place change to the
  live original was invisible to the diff;
- _deepcopy_* reused a cached copy whenever hash(content) matched, and
  hash(-1) == hash(-2), hash(1) == hash(1.0), so a changed container could be
  checkpointed as its stale copy.

Now both use an exact identity check against the cached shallow copy.
"""

import pytest

from flowbook.kernel_support.deepcopy import (
    _LARGE_LIST_THRESHOLD,
    are_primitive_containers_equal,
    clear_container_cache,
    deepcopy,
    is_primitive_container,
)
from flowbook.kernel_support.diff import Diff

N = max(_LARGE_LIST_THRESHOLD, 1500)


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_container_cache()
    yield
    clear_container_cache()


def _diff_reports_change(snapshot, live):
    d = Diff(strict=False, report_close=False, atol=0, rtol=0)
    return bool(d.diff({"x": snapshot}, {"x": live}, None).differences)


# ---------------------------------------------------------------------------
# Diff fast path: in-place change of the live original after checkpointing
# ---------------------------------------------------------------------------

def _mutators():
    def lst_item(x):
        x[0] = 999_999

    def lst_last(x):
        x[-1] = -1

    def lst_int_to_float(x):
        x[1] = float(x[1])  # 1 -> 1.0: equal, but a different value type

    def lst_zero_sign(x):
        x[0] = -0.0  # 0 -> -0.0

    def set_swap(x):
        x.discard(5)
        x.add(10**9)

    def set_int_to_float(x):
        x.discard(7)
        x.add(7.0)

    def dict_value(x):
        x[3] = -3

    def dict_int_to_float(x):
        x[4] = 4.0

    return [
        ("list item", lambda: list(range(N)), lst_item),
        ("list last", lambda: list(range(N)), lst_last),
        ("list int->float", lambda: list(range(N)), lst_int_to_float),
        ("list 0->-0.0", lambda: [0.0] * N, lst_zero_sign),
        ("set swap", lambda: set(range(N)), set_swap),
        ("set int->float", lambda: set(range(N)), set_int_to_float),
        ("dict value", lambda: {i: i for i in range(N)}, dict_value),
        ("dict int->float", lambda: {i: i for i in range(N)}, dict_int_to_float),
    ]


# Value changes the full (non-strict) diff reports. Cross-type equal values
# (1 -> 1.0, 0.0 -> -0.0) are treated as unchanged by Diff(strict=False) by
# design, with or without the cache; for those the cache must still decline its
# shortcut so the full comparison decides.
_CROSS_TYPE = {"list int->float", "list 0->-0.0", "set int->float", "dict int->float"}


@pytest.mark.parametrize("name,make,mutate", _mutators(), ids=[m[0] for m in _mutators()])
def test_diff_sees_in_place_change(name, make, mutate):
    live = make()
    snapshot = deepcopy({"x": live}, {})["x"]
    assert snapshot is not live
    mutate(live)
    assert not are_primitive_containers_equal(snapshot, live)
    assert not are_primitive_containers_equal(live, snapshot)
    if name not in _CROSS_TYPE:
        assert _diff_reports_change(snapshot, live), name


@pytest.mark.parametrize("make", [lambda: list(range(N)), lambda: {i: str(i) for i in range(N)}],
                         ids=["list", "dict"])
def test_fast_path_still_used_when_unchanged(make):
    live = make()
    snapshot = deepcopy({"x": live}, {})["x"]
    assert are_primitive_containers_equal(snapshot, live)
    assert are_primitive_containers_equal(live, snapshot)
    assert not _diff_reports_change(snapshot, live)


def test_unchanged_set_never_reported_changed():
    # set.copy() may iterate in a different order (e.g. str elements); then the
    # fast path declines and the full comparison decides. Either way: no change.
    for live in (set(range(N)), {f"s{i}" for i in range(N)}):
        clear_container_cache()
        snapshot = deepcopy({"x": live}, {})["x"]
        assert not _diff_reports_change(snapshot, live)


def test_unrelated_containers_not_shortcut():
    a, b = list(range(N)), list(range(N))
    deepcopy({"a": a}, {})
    assert not are_primitive_containers_equal(a, b)


# ---------------------------------------------------------------------------
# Copy reuse: a changed container must get a fresh copy, even on hash collision
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "before,after",
    [
        ([-1] * N, [-2] * N),                          # hash(-1) == hash(-2)
        (list(range(N)), [float(v) for v in range(N)]),  # hash(i) == hash(float(i))
        ([1] * N, [True] * N),                         # hash(1) == hash(True)
    ],
    ids=["-1->-2", "int->float", "1->True"],
)
def test_list_copy_not_reused_on_hash_collision(before, after):
    live = list(before)
    first = deepcopy(live, {})
    live[:] = after                      # same object, same length, equal hash
    second = deepcopy(live, {})
    assert second is not first
    assert [type(v) for v in second] == [type(v) for v in after]
    assert second == after


def test_set_copy_not_reused_on_collision():
    live = set(range(N))
    first = deepcopy(live, {})
    live.discard(3)
    live.add(3.0)                        # equal element, different type
    second = deepcopy(live, {})
    assert second is not first
    assert any(type(v) is float for v in second)


def test_dict_copy_not_reused_on_collision():
    live = {i: -1 for i in range(N)}
    first = deepcopy(live, {})
    for k in live:
        live[k] = -2                     # hash(-1) == hash(-2)
    second = deepcopy(live, {})
    assert second is not first
    assert set(second.values()) == {-2}


def test_unchanged_copy_is_reused():
    live = list(range(N))
    assert deepcopy(live, {}) is deepcopy(live, {})
    d = {i: i for i in range(N)}
    assert deepcopy(d, {}) is deepcopy(d, {})


def test_is_primitive_container_tracks_changes():
    live = list(range(N))
    deepcopy(live, {})
    assert is_primitive_container(live)
    live[0] = [1, 2]                     # now holds a mutable element
    assert not is_primitive_container(live)


# ---------------------------------------------------------------------------
# Enforcer level: a rerun of the same cell must still catch the mutation
# ---------------------------------------------------------------------------

def _run_c_twice(mutate_on_second_run):
    from flowbook.kernel.tests.conftest import ReproducibilityTestHelper, make_tracking

    h = ReproducibilityTestHelper()
    h.set_cell_order(["a", "b", "c"])
    x = list(range(N))
    ns = {"x": x}
    h.execute_cell("a", {}, ns, writes={"x"})
    h.execute_cell("b", ns, ns, reads={"x"})
    h.execute_cell("c", ns, ns, reads={"x"})          # c: read-only first run
    h.save_pre_checkpoint("c", ns)                     # c again, right after itself
    mutate_on_second_run(x)
    return h.sdc.check(
        cell_id="c",
        pre_checkpoint=h.get_pre_checkpoint("c"),
        namespace=ns,
        tracking=make_tracking(reads={"x"}),
    )


def test_same_cell_rerun_catches_in_place_mutation():
    def mutate(x):
        x[0] = -999

    result = _run_c_twice(mutate)
    kinds = {e.error_type.name for e in result.errors}
    assert "NO_WRITE_AFTER_READ" in kinds or "UNRECOVERABLE_MUTATION" in kinds, kinds


def test_same_cell_rerun_without_mutation_is_clean():
    result = _run_c_twice(lambda x: None)
    assert not result.errors
