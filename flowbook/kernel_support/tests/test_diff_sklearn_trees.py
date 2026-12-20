"""Comparing sklearn tree models: every real change is found, and a refit on the same data is not a change."""
import copy
import gc

import numpy as np
import pytest

from flowbook.kernel_support.diff import Diff

pytest.importorskip("sklearn")
from sklearn.ensemble import (  # noqa: E402
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

_rng = np.random.default_rng(0)
X = _rng.normal(size=(200, 6))
Y = (X[:, 0] + _rng.normal(size=200) > 0).astype(int)
X_OTHER = X[::-1] * [1, -1, 1, 1, -1, 1]

MODELS = {
    "tree": lambda s: DecisionTreeClassifier(max_depth=4, max_features=2, random_state=s),
    "forest": lambda s: RandomForestClassifier(10, max_depth=4, random_state=s),
    "regressor": lambda s: RandomForestRegressor(10, max_depth=4, random_state=s),
    "extra": lambda s: ExtraTreesClassifier(10, max_depth=4, random_state=s),
    "boosting": lambda s: GradientBoostingClassifier(n_estimators=10, subsample=0.5, random_state=s),
    "isolation": lambda s: IsolationForest(n_estimators=10, random_state=s),
}
each_model = pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)


def changed(pre, post):
    # as the kernel compares a checkpoint with the namespace
    return set(Diff(strict=False, report_close=False, atol=0, rtol=0).diff(pre, post).differences)


@each_model
def test_retrained_models_are_found_after_unchanged_ones(make):
    """A model compared after others must not be skipped because its unpacked state reuses their memory."""
    for rep in range(5):
        pre = {f"m{i}": make(10 * rep + i).fit(X, Y) for i in range(10)}
        post = copy.deepcopy(pre)
        for i in (7, 8, 9):
            post[f"m{i}"] = make(10 * rep + i).fit(X_OTHER, Y)
        assert changed(pre, post) == {"m7", "m8", "m9"}


@each_model
def test_refit_on_the_same_data_is_no_change(make):
    for rep in range(5):
        pre = {"m": make(rep).fit(X, Y)}
        post = copy.deepcopy(pre)
        junk = [np.full(n, 173, dtype=np.uint8) for n in range(64, 8192, 64)]  # leftovers for the next fit to find
        del junk
        post["m"].fit(X, Y)
        assert changed(pre, post) == set()


def _with_node(tree, field, node, value):
    """A copy of a fitted tree whose node has another value in one field."""
    out = copy.deepcopy(tree)
    state = out.tree_.__getstate__()
    nodes = state["nodes"].copy()
    assert nodes[field][node] != value
    nodes[field][node] = value
    out.tree_.__setstate__({**state, "nodes": nodes})
    return out


def test_only_the_unset_field_of_leaves_is_ignored():
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, Y)
    nodes = tree.tree_.__getstate__()["nodes"]
    split, leaf = 0, int(np.flatnonzero(nodes["left_child"] == -1)[0])
    flip = lambda n: 0 if nodes["missing_go_to_left"][n] else 1
    assert changed({"m": tree}, {"m": _with_node(tree, "missing_go_to_left", leaf, flip(leaf))}) == set()
    assert changed({"m": tree}, {"m": _with_node(tree, "missing_go_to_left", split, flip(split))}) == {"m"}
    assert changed({"m": tree}, {"m": _with_node(tree, "impurity", leaf, 0.123)}) == {"m"}


class _Unpacked:
    """Like a C extension type: neither __dict__ nor useful __slots__; its state is built when asked for."""

    __slots__ = ()
    values: dict = {}

    def __getstate__(self):
        return [list(_Unpacked.values[id(self)])]


def test_state_built_for_the_comparison_is_not_taken_for_an_earlier_one():
    """The same, without sklearn: short-lived states of one size, so their addresses are reused at once."""
    pre, post = [_Unpacked() for _ in range(50)], [_Unpacked() for _ in range(50)]
    _Unpacked.values = {id(o): [i, 0] for i, o in enumerate(pre)} | {id(o): [i, i % 2] for i, o in enumerate(post)}
    gc.disable()
    try:
        got = changed({f"v{i}": o for i, o in enumerate(pre)}, {f"v{i}": o for i, o in enumerate(post)})
    finally:
        gc.enable()
    assert got == {f"v{i}" for i in range(50) if i % 2}


def test_nothing_is_kept_after_the_comparison():
    d = Diff()
    d.diff({"m": DecisionTreeClassifier().fit(X, Y)}, {"m": DecisionTreeClassifier().fit(X, Y)})
    assert not d._compared_objects and not d.id_map_a and not d.id_map_b and not d._compared_pairs
