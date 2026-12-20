"""
Stress: in-place mutation, aliasing, and the checkpoint/diff machinery that
detects them (deep copy, alias index, OPT_ACCESSED_VARS_ONLY, rollback).

A cell that changes a value an earlier cell produced, without rebinding the
name, must be rejected (UNRECOVERABLE_MUTATION / NoReadAndWrite /
NoWriteAfterRead) and its effect rolled back. Mutations confined to values
the cell itself created are fine.
"""

import pytest

NRW = "no_read_and_write"
NWAR = "no_write_after_read"
UM = "unrecoverable_mutation"
MUTATION = (NRW, UM, NWAR)


# =============================================================================
# Every in-place mutation API on builtin containers
# =============================================================================


KEY_ORDER_BUG = (
    "BUG (minor): key-order-only mutations are invisible to the diff, which "
    "compares mappings with order-insensitive equality; OrderedDict equality "
    "is order-sensitive, and list(d)/repr(d) observe order for every dict.")

MUTATIONS = [
    # (id, setup in cell a, mutation in cell b, expression, expected value after rollback)
    ("list_append", "v = [1, 2]", "v.append(3)", "v", [1, 2]),
    ("list_extend", "v = [1, 2]", "v.extend([3])", "v", [1, 2]),
    ("list_insert", "v = [1, 2]", "v.insert(0, 0)", "v", [1, 2]),
    ("list_pop", "v = [1, 2]", "v.pop()", "v", [1, 2]),
    ("list_remove", "v = [1, 2]", "v.remove(1)", "v", [1, 2]),
    ("list_clear", "v = [1, 2]", "v.clear()", "v", [1, 2]),
    ("list_sort", "v = [2, 1]", "v.sort()", "v", [2, 1]),
    ("list_reverse", "v = [1, 2]", "v.reverse()", "v", [1, 2]),
    ("list_setitem", "v = [1, 2]", "v[0] = 9", "v", [1, 2]),
    ("list_slice_assign", "v = [1, 2]", "v[:] = [7]", "v", [1, 2]),
    ("list_delitem", "v = [1, 2]", "del v[0]", "v", [1, 2]),
    ("list_iadd", "v = [1, 2]", "w = v\nw += [3]", "v", [1, 2]),
    ("list_imul", "v = [1, 2]", "w = v\nw *= 2", "v", [1, 2]),
    ("dict_setitem", "v = {'a': 1}", "v['b'] = 2", "v", {"a": 1}),
    ("dict_update", "v = {'a': 1}", "v.update(b=2)", "v", {"a": 1}),
    ("dict_pop", "v = {'a': 1}", "v.pop('a')", "v", {"a": 1}),
    ("dict_popitem", "v = {'a': 1}", "v.popitem()", "v", {"a": 1}),
    ("dict_setdefault_new", "v = {'a': 1}", "v.setdefault('b', 2)", "v", {"a": 1}),
    ("dict_delitem", "v = {'a': 1}", "del v['a']", "v", {"a": 1}),
    ("dict_clear", "v = {'a': 1}", "v.clear()", "v", {"a": 1}),
    ("dict_ior", "v = {'a': 1}", "w = v\nw |= {'b': 2}", "v", {"a": 1}),
    ("set_add", "v = {1}", "v.add(2)", "sorted(v)", [1]),
    ("set_discard", "v = {1}", "v.discard(1)", "sorted(v)", [1]),
    ("set_update", "v = {1}", "v.update({2})", "sorted(v)", [1]),
    ("set_ior", "v = {1}", "w = v\nw |= {2}", "sorted(v)", [1]),
    ("bytearray_setitem", "v = bytearray(b'ab')", "v[0] = 120", "bytes(v)", b"ab"),
    ("nested_list_in_dict", "v = {'k': [1]}", "v['k'].append(2)", "v", {"k": [1]}),
    ("nested_dict_in_list", "v = [{'a': 1}]", "v[0]['a'] = 2", "v", [{"a": 1}]),
    ("deeply_nested", "v = {'a': {'b': {'c': [1]}}}", "v['a']['b']['c'][0] = 5", "v", {"a": {"b": {"c": [1]}}}),
    ("list_in_tuple", "v = ([1], 2)", "v[0].append(9)", "v", ([1], 2)),
    ("mutation_via_function", "v = [1]\ndef push(lst):\n    lst.append(0)", "push(v)", "v", [1]),
    ("mutation_via_map", "v = [[1], [2]]", "list(map(lambda l: l.append(0), v))", "v", [[1], [2]]),
    ("mutation_in_comprehension", "v = [[1], [2]]", "[l.clear() for l in v]", "v", [[1], [2]]),
    ("mutation_in_for_loop", "v = [[1], [2]]", "for l in v:\n    l.append(0)", "v", [[1], [2]]),
    ("deque_append", "import collections\nv = collections.deque([1])", "v.append(2)", "list(v)", [1]),
    pytest.param("ordered_dict_move", "import collections\nv = collections.OrderedDict(a=1, b=2)", "v.move_to_end('a')", "list(v)", ["a", "b"],
                 marks=pytest.mark.xfail(strict=True, reason=KEY_ORDER_BUG)),
    ("counter_update", "import collections\nv = collections.Counter('ab')", "v.update('a')", "dict(v)", {"a": 1, "b": 1}),
    ("defaultdict_read_inserts", "import collections\nv = collections.defaultdict(list)", "n = len(v['missing'])", "dict(v)", {}),
    ("array_module", "import array\nv = array.array('i', [1])", "v.append(2)", "v.tolist()", [1]),
]


def _params(rows):
    out = []
    for m in rows:
        if hasattr(m, "marks"):  # pytest.param(id-string, *values, marks=...)
            out.append(pytest.param(*m.values[1:], id=m.values[0], marks=m.marks))
        else:
            out.append(pytest.param(*m[1:], id=m[0]))
    return out


def _plain(rows):
    """Same rows with expected-failure marks dropped (for the positive test)."""
    return [pytest.param(*p.values, id=p.id) for p in _params(rows)]


@pytest.mark.parametrize("setup,mutation,expr,expected", _params(MUTATIONS))
def test_in_place_mutation_rejected_and_rolled_back(nb, setup, mutation, expr, expected):
    nb.cells(a=setup, b=mutation)
    nb.run("a").ok()
    r = nb.run("b")
    r.rejected_any(*MUTATION)
    assert nb.value(expr) == expected, "mutation survived rollback"


@pytest.mark.parametrize("setup,mutation,expr,expected", _plain(MUTATIONS))
def test_mutating_own_fresh_value_is_fine(nb, setup, mutation, expr, expected):
    """The same mutation on a value created in the same cell is rerun
    consistent and must be accepted."""
    nb.cells(a=setup + "\n" + mutation)
    nb.run("a").ok()
    nb.run("a").ok()
    nb.assert_rerun_consistent()


# =============================================================================
# Aliasing: two names (or containers) sharing one object
# =============================================================================


FUNCTION_STATE_BUG = (
    "BUG: state reachable only through a function object (mutable default "
    "arguments, closure cells) is not compared by the diff, so a cell that "
    "calls such a function and mutates that state is accepted, and rerunning "
    "it drifts.")


class TestAliasing:

    def test_mutation_through_alias_name(self, nb):
        nb.cells(a="v = [1]\nw = v", b="w.append(2)")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)
        assert nb.value("v") == [1] and nb.value("w") == [1]
        assert nb.value("v is w") is True, "rollback broke aliasing"

    def test_alias_created_in_later_cell(self, nb):
        nb.cells(a="v = [1]", b="w = v", c="w.append(2)")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        assert nb.value("v") == [1]
        assert nb.value("v is w") is True

    def test_shared_inner_object_mutated_through_other_container(self, nb):
        """Deep alias: v and d share an inner list; c touches only d."""
        nb.cells(a="inner = [1]\nv = {'k': inner}\nd = {'k': inner}", b="n = len(v['k'])", c="d['k'].append(2)")
        nb.run("a").ok()
        nb.run("b").ok()
        r = nb.run("c")
        r.rejected_any(*MUTATION)
        assert nb.value("v") == {"k": [1]}
        assert nb.value("v['k'] is d['k'] is inner") is True

    def test_deep_alias_under_accessed_vars_only_disabled(self, nb_factory):
        """The same scenario with OPT_ACCESSED_VARS_ONLY off must agree."""
        nb = nb_factory(FLOWBOOK_OPT_ACCESSED_VARS_ONLY="0")
        nb.cells(a="inner = [1]\nv = {'k': inner}\nd = {'k': inner}", b="n = len(v['k'])", c="d['k'].append(2)")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        assert nb.value("v") == {"k": [1]}

    def test_alias_via_object_attribute(self, nb):
        nb.cells(
            a="class Box:\n    pass\nshared = [1]\nb1 = Box()\nb1.items = shared",
            b="n = len(shared)",
            c="b1.items.append(2)",
        )
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        assert nb.value("shared") == [1]

    def test_rebinding_alias_is_not_mutation(self, nb):
        nb.cells(a="v = [1]\nw = v", b="w = [2]")
        nb.run("a").ok()
        r = nb.run("b")
        # b rebinds w (which a wrote) — not a mutation of v.
        if r.status == "ok":
            assert nb.value("v") == [1]
            nb.assert_rerun_consistent()

    def test_copy_breaks_alias(self, nb):
        nb.cells(a="v = [1]", b="w = list(v)\nw.append(2)", c="import copy\nz = copy.deepcopy(v)\nz.append(3)")
        nb.run_all()
        assert nb.value("v") == [1]
        nb.assert_rerun_consistent()

    def test_self_referential_structure(self, nb):
        nb.cells(a="v = [1]\nv.append(v)", b="n = len(v)", c="v[0] = 2")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        assert nb.value("v[0]") == 1
        assert nb.value("v[1] is v") is True

    @pytest.mark.xfail(strict=True, reason=FUNCTION_STATE_BUG)
    def test_mutation_of_function_default_argument(self, nb):
        """A mutable default is state hidden inside a function object: each
        call grows it, so a cell calling acc() is not rerun consistent."""
        nb.cells(a="def acc(x, store=[]):\n    store.append(x)\n    return len(store)", b="n = acc(1)")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)

    @pytest.mark.xfail(strict=True, reason=FUNCTION_STATE_BUG)
    def test_closure_cell_mutation(self, nb):
        src = (
            "def make():\n"
            "    count = [0]\n"
            "    def tick():\n"
            "        count[0] += 1\n"
            "        return count[0]\n"
            "    return tick\n"
            "tick = make()"
        )
        nb.cells(a=src, b="t = tick()")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)


# =============================================================================
# numpy
# =============================================================================


NUMPY_MUTATIONS = [
    ("setitem", "a[0] = 9"),
    ("slice_setitem", "a[1:] = 0"),
    ("bool_mask_setitem", "a[a > 1] = 0"),
    ("fancy_setitem", "a[[0, 2]] = 7"),
    ("iadd", "a += 1"),
    ("imul_alias", "b = a\nb *= 2"),
    ("sort", "a.sort()"),
    ("fill", "a.fill(0)"),
    ("ufunc_out", "np.add(a, 1, out=a)"),
    ("view_setitem", "view = a[:2]\nview[0] = 100"),
    ("reshape_view_setitem", "m = a.reshape(1, 3)\nm[0, 0] = 5"),
    ("put", "np.put(a, [0], [5])"),
    ("random_shuffle", "np.random.default_rng(0).shuffle(a)"),
    ("resize_inplace", "a.resize(3, refcheck=False)\na[0] = 5"),
]


@pytest.mark.parametrize("mutation", [m[1] for m in NUMPY_MUTATIONS], ids=[m[0] for m in NUMPY_MUTATIONS])
def test_numpy_in_place_mutation(nb, mutation):
    nb.cells(a="import numpy as np\na = np.array([3, 1, 2])", b=mutation)
    nb.run("a").ok()
    nb.run("b").rejected_any(*MUTATION)
    assert nb.value("a.tolist()") == [3, 1, 2]


def test_numpy_view_of_other_variable(nb):
    """b is a view of a; mutating b changes a."""
    nb.cells(a="import numpy as np\na = np.arange(4)\nb = a[:2]", c="n = int(a.sum())", d="b[0] = 50")
    nb.run("a").ok()
    nb.run("c").ok()
    nb.run("d").rejected_any(*MUTATION)
    assert nb.value("a.tolist()") == [0, 1, 2, 3]


def test_numpy_rollback_preserves_view_relationship(nb):
    nb.cells(a="import numpy as np\na = np.arange(4)\nb = a[:2]", d="b[0] = 50")
    nb.run("a").ok()
    nb.run("d").rejected_any(*MUTATION)
    nb.run("e", "a[1] = 99\n").rejected_any(*MUTATION)
    # After rollback b must still view a (or at least hold the same values).
    assert nb.value("b.tolist()") == [0, 1]


def test_numpy_nan_array_rerun_not_a_change(nb):
    """NaN != NaN must not make an untouched array look mutated."""
    nb.cells(a="import numpy as np\na = np.array([1.0, np.nan])", b="s = float(np.nansum(a))")
    nb.run_all()
    nb.run("b").ok()
    nb.assert_rerun_consistent()


def test_numpy_rng_state_advanced_is_mutation(nb):
    nb.cells(a="import numpy as np\nrng = np.random.default_rng(0)", b="draw = rng.random()")
    nb.run("a").ok()
    nb.run("b").rejected_any(*MUTATION)


def test_numpy_legacy_global_seed_reproducible(nb):
    nb.cells(a="import numpy as np\nnp.random.seed(0)\ndraw = np.random.rand()")
    nb.run("a").ok()
    nb.run("a").ok()
    nb.assert_rerun_consistent()


@pytest.mark.xfail(strict=True, reason=(
    "Global RNG state (random / np.random module state) lives in modules, which "
    "are never checkpointed: a cell drawing from the unseeded global RNG gets a "
    "different value on every fresh rerun but is reported clean."))
def test_global_random_module_state(nb):
    nb.cells(a="import random\nrandom.seed(1)", b="draw = random.random()")
    nb.run_all()
    nb.run("b").ok()  # second draw differs from the first
    nb.assert_rerun_consistent()


# =============================================================================
# Uncopyable / opaque objects
# =============================================================================


class TestUncopyable:

    def test_generator_read_blocked_after_cell(self, nb):
        """Generators cannot be deep-copied: FlowBook keeps the object but
        blocks reads (paper semantics: warn + block) until rebound."""
        nb.cells(a="g = (i for i in range(3))", b="first = next(g)")
        nb.run("a").ok()
        r = nb.run("b")
        assert r.status == "error", r.describe()
        assert "g" in (r.evalue or "") or r.rejected_flag

    def test_generator_rebinding_lifts_block(self, nb):
        nb.cells(a="g = (i for i in range(3))", b="g = iter([1, 2])", c="first = next(iter(list(g)))")
        nb.run("a").ok()
        nb.run("b").ok()
        r = nb.run("c")
        assert r.status == "ok" or r.rejected_flag, r.describe()

    def test_generator_consumed_within_cell_is_fine(self, nb):
        nb.run("a", "g = (i for i in range(3))\nfirst = next(g)\nrest = list(g)").ok()
        assert nb.value("rest") == [1, 2]

    def test_threading_lock(self, nb):
        nb.cells(a="import threading\nlock = threading.Lock()", b="with lock:\n    v = 1")
        nb.run("a").ok()
        r = nb.run("b")
        assert r.status == "ok" or r.status == "error", r.describe()

    def test_open_file_handle_read_blocked(self, nb):
        nb.cells(a="with open('f.txt', 'w') as fh:\n    fh.write('hi')", b="f = open('f.txt')", c="txt = f.read()")
        nb.run("a").ok()
        nb.run("b").ok()
        r = nb.run("c")
        assert r.status == "error", "reading an uncheckpointable file handle should be blocked\n" + r.describe()

    def test_lambda_and_function_objects_copy_fine(self, nb):
        nb.cells(a="f = lambda v: v + 1\ndef g(v):\n    return f(v) * 2", b="out = g(1)")
        nb.run_all()
        assert nb.value("out") == 4
        nb.assert_rerun_consistent()


# =============================================================================
# Objects with unusual equality / copy semantics
# =============================================================================


class TestUnusualObjects:

    def test_object_whose_eq_raises(self, nb):
        src = (
            "class Weird:\n"
            "    def __init__(self):\n"
            "        self.v = 1\n"
            "    def __eq__(self, other):\n"
            "        raise TypeError('no eq')\n"
            "    __hash__ = object.__hash__\n"
            "w = Weird()"
        )
        nb.cells(a=src, b="n = w.v", c="w.v = 2")
        nb.run("a").ok()
        nb.run("b").ok()
        nb.run("c").rejected_any(*MUTATION)
        assert nb.value("w.v") == 1

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: rolling back a rejected cell that mutated an object with a "
        "user-defined __deepcopy__ deletes the variable from the namespace "
        "(data loss) instead of restoring the checkpoint copy."))
    def test_object_with_custom_deepcopy(self, nb):
        src = (
            "import copy\n"
            "class Sticky:\n"
            "    def __init__(self):\n"
            "        self.items = []\n"
            "    def __deepcopy__(self, memo):\n"
            "        new = Sticky()\n"
            "        new.items = list(self.items)\n"
            "        return new\n"
            "s = Sticky()"
        )
        nb.cells(a=src, b="s.items.append(1)")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)
        assert nb.defined("s"), "rollback deleted `s`"
        assert nb.value("s.items") == []

    @pytest.mark.xfail(strict=True, reason=(
        "LIMITATION: a __deepcopy__ that returns self makes the checkpoint "
        "alias the live object, so the diff sees no change and `obj.v += 1` "
        "is accepted on every rerun."))
    def test_object_whose_deepcopy_lies(self, nb):
        """A __deepcopy__ that returns self defeats checkpointing; mutation
        must still be caught (or reads blocked), never silently accepted."""
        src = (
            "class Liar:\n"
            "    def __init__(self):\n"
            "        self.v = 1\n"
            "    def __deepcopy__(self, memo):\n"
            "        return self\n"
            "obj = Liar()"
        )
        nb.cells(a=src, b="obj.v += 1")
        nb.run("a").ok()
        r = nb.run("b")
        assert r.status == "error", "mutation of non-copyable object accepted\n" + r.describe()

    def test_float_negative_zero_vs_zero(self, nb):
        nb.cells(a="v = [0.0]", b="v[0] = -0.0")
        nb.run("a").ok()
        r = nb.run("b")
        # -0.0 == 0.0: the diff may treat this as no change; either way the
        # outcome must be sound.
        if r.status == "ok" and not nb.stale():
            nb.assert_rerun_consistent(compare_namespace=False)

    def test_float_tiny_change_detected(self, nb):
        nb.cells(a="v = [1.0]", b="v[0] = 1.0 + 1e-9")
        nb.run("a").ok()
        r = nb.run("b")
        if r.status == "ok":
            pytest.fail("float mutation of 1e-9 was not detected (tolerance too loose?)\n" + r.describe())

    def test_nan_in_list_untouched_not_a_change(self, nb):
        nb.cells(a="v = [float('nan'), 1]", b="n = len(v)")
        nb.run_all()
        nb.run("b").ok()
        nb.assert_rerun_consistent(compare_namespace=False)

    def test_int_vs_bool_vs_float_type_change(self, nb):
        nb.cells(a="v = [1]", b="v[0] = True")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)
        assert nb.value("type(v[0]).__name__") == "int"

    @pytest.mark.xfail(strict=True, reason=KEY_ORDER_BUG)
    def test_dict_order_change_is_mutation(self, nb):
        nb.cells(a="v = {'a': 1, 'b': 2}", b="x = v.pop('a')\nv['a'] = x")
        nb.run("a").ok()
        r = nb.run("b")
        r.rejected_any(*MUTATION)
        assert nb.value("list(v)") == ["a", "b"]

    def test_large_list_mutation_detected(self, nb):
        nb.cells(a="v = list(range(200000))", b="v[123456] = -1")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)
        assert nb.value("v[123456]") == 123456

    def test_large_list_tail_append_detected(self, nb):
        nb.cells(a="v = list(range(200000))", b="v.append(-1)")
        nb.run("a").ok()
        nb.run("b").rejected_any(*MUTATION)
        assert nb.value("len(v)") == 200000

    def test_string_and_tuple_immutables_rebinding(self, nb):
        nb.cells(a="s = 'ab'\nt = (1, 2)", b="s2 = s + 'c'\nt2 = t + (3,)")
        nb.run_all()
        assert nb.value("s") == "ab"
        nb.assert_rerun_consistent()

    def test_datetime_objects(self, nb):
        nb.cells(a="import datetime\nd = datetime.date(2020, 1, 1)", b="d2 = d + datetime.timedelta(days=1)")
        nb.run_all()
        nb.assert_rerun_consistent()
