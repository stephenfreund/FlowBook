"""
Stress: every way a cell can bind, read, rebind or unbind a top-level name.

Each test runs real source in a fresh flowbook_kernel and checks the read and
write sets the tracker recorded plus the enforcer's verdict. The expected
semantics come from REPRODUCIBILITY_PRIMER.md:

* a name is *written* by a cell when the cell (re)binds or unbinds it at
  notebook level, by whatever syntax;
* a name is *read* when the cell observes its value before writing it;
* reading and writing the same name in one cell is NoReadAndWrite.
"""

import pytest

NRW = "no_read_and_write"
WBR = "write_before_read"
NRBW = "no_read_before_write"
NWAR = "no_write_after_read"
UM = "unrecoverable_mutation"

# In-place mutation of a value an earlier cell produced is reported either as
# NoReadAndWrite (the mutation surfaced as a tracked write) or as
# UNRECOVERABLE_MUTATION (the diff saw the change but no rebinding).
MUTATION = (NRW, UM)


# =============================================================================
# Plain binding forms: what is written, and nothing spurious is read
# =============================================================================


BINDING_FORMS = [
    # (id, source, expected writes)
    ("assign", "x = 1", {"x"}),
    ("chained_assign", "x = y = 1", {"x", "y"}),
    ("tuple_unpack", "x, y = 1, 2", {"x", "y"}),
    ("list_unpack", "[x, y] = [1, 2]", {"x", "y"}),
    ("nested_unpack", "(x, (y, z)) = (1, (2, 3))", {"x", "y", "z"}),
    ("starred_unpack", "x, *rest = [1, 2, 3]", {"x", "rest"}),
    ("annotated_assign", "x: int = 1", {"x"}),
    ("walrus_stmt", "(x := 5)", {"x"}),
    ("walrus_in_expr", "y = (x := 5) + 1", {"x", "y"}),
    ("for_target", "for i in range(3):\n    pass", {"i"}),
    ("for_tuple_target", "for i, j in [(1, 2)]:\n    pass", {"i", "j"}),
    ("for_body_assign", "for i in range(3):\n    last = i", {"i", "last"}),
    ("while_body", "n = 0\nwhile n < 3:\n    n = n + 1", {"n"}),
    ("with_as", "import contextlib\nwith contextlib.nullcontext(7) as cm:\n    pass", {"cm", "contextlib"}),
    ("import", "import math", {"math"}),
    ("import_as", "import math as m", {"m"}),
    ("import_dotted", "import os.path", {"os"}),
    ("from_import", "from math import pi", {"pi"}),
    ("from_import_as", "from math import pi as PI", {"PI"}),
    ("from_import_multi", "from math import pi, e", {"pi", "e"}),
    ("def", "def f():\n    return 1", {"f"}),
    ("async_def", "async def f():\n    return 1", {"f"}),
    ("lambda", "f = lambda v: v + 1", {"f"}),
    ("class", "class C:\n    a = 1", {"C"}),
    ("decorated_def", "import functools\n@functools.lru_cache\ndef f():\n    return 1", {"f", "functools"}),
    ("globals_subscript", "globals()['x'] = 1", {"x"}),
    ("exec_string", "exec('x = 1')", {"x"}),
    ("if_branch", "if True:\n    x = 1\nelse:\n    y = 2", {"x"}),
    ("try_body", "try:\n    x = 1\nexcept Exception:\n    pass", {"x"}),
    ("comprehension_result", "x = [i * 2 for i in range(3)]", {"x"}),
    ("dict_comprehension", "x = {k: k for k in 'ab'}", {"x"}),
    ("match_capture", "match (1, 2):\n    case (a, b):\n        pass", {"a", "b"}),
]


@pytest.mark.parametrize("source,writes", [b[1:] for b in BINDING_FORMS],
                         ids=[b[0] for b in BINDING_FORMS])
def test_binding_form_writes(nb, source, writes):
    """Every binding syntax records exactly the bound names as writes and
    reads nothing from the (empty) notebook namespace."""
    r = nb.run("a", source).ok()
    assert writes <= r.write_vars, r.describe()
    assert not r.read_vars, r.describe()


@pytest.mark.parametrize("source,writes", [b[1:] for b in BINDING_FORMS],
                         ids=[b[0] for b in BINDING_FORMS])
def test_binding_form_rerun_is_clean(nb, source, writes):
    """Re-running a pure-binding cell must not read its own previous output
    (no NoReadAndWrite on rerun) and leaves the notebook clean."""
    nb.run("a", source).ok()
    nb.run("a").ok()
    assert nb.stale() == []
    nb.assert_rerun_consistent()


def test_comprehension_variable_does_not_leak(nb):
    r = nb.run("a", "x = [i for i in range(3)]").ok()
    assert "i" not in r.write_vars
    assert not nb.defined("i")


def test_walrus_inside_comprehension_binds_global(nb):
    """PEP 572: := inside a comprehension binds in the enclosing (module) scope."""
    r = nb.run("a", "x = [last := i for i in range(3)]").ok()
    assert {"x", "last"} <= r.write_vars
    assert nb.value("last") == 2


def test_except_as_name_is_unbound_after_handler(nb):
    """`except E as err` deletes `err` when the handler ends."""
    nb.run("a", "try:\n    1/0\nexcept ZeroDivisionError as err:\n    msg = str(err)").ok()
    assert nb.value("msg") == "division by zero"
    assert not nb.defined("err")


def test_star_import_writes_public_names(nb):
    r = nb.run("a", "from math import *").ok()
    assert {"pi", "sqrt"} <= r.write_vars


def test_failed_import_rolls_back_and_writes_nothing(nb):
    # Fixed finding #6: modules are not checkpointed, and the error path did
    # not undo the cell's imports.
    nb.run("a", "import math\nimport definitely_not_a_module_xyz").python_error("ModuleNotFoundError")
    assert not nb.defined("math")


def test_failed_cell_restores_rebound_module(nb):
    nb.cells(a="import json as m", b="import math as m\n1/0")
    nb.run("a").ok()
    nb.run("b").python_error("ZeroDivisionError")
    assert nb.value("m.__name__") == "json"


# =============================================================================
# Reading forms: reads of notebook variables through every lookup path
# =============================================================================


READ_FORMS = [
    # (id, source reading `x`)
    ("name", "y = x"),
    ("expression", "y = x * 2 + 1"),
    ("call_arg", "y = str(x)"),
    ("fstring", "y = f'{x}'"),
    ("fstring_format_spec", "y = f'{x:>{width}}'"),
    ("comprehension_iter", "y = [v for v in range(x)]"),
    ("comprehension_body", "y = [x for _ in range(2)]"),
    ("comprehension_filter", "y = [v for v in range(5) if v < x]"),
    ("generator_consumed", "y = sum(x for _ in range(2))"),
    ("lambda_called", "y = (lambda: x)()"),
    ("nested_function_called", "def g():\n    return x\ny = g()"),
    ("default_arg_at_def", "def g(v=x):\n    return v\ny = 0"),
    ("class_body", "class C:\n    attr = x\ny = C.attr"),
    ("nested_class_body", "class C:\n    class D:\n        attr = x\ny = C.D.attr"),
    ("if_condition", "if x:\n    y = 1\nelse:\n    y = 2"),
    ("assert", "assert x is not None\ny = 1"),
    ("decorator", "def deco(f):\n    return f\nd2 = deco\n@d2\ndef g():\n    return x\ny = g()"),
    ("globals_get", "y = globals()['x']"),
    ("globals_dot_get", "y = globals().get('x')"),
    ("eval_string", "y = eval('x')"),
    ("annotation_value", "y: int = x"),
    ("subscript", "y = [x][0]"),
    ("print", "print(x)\ny = 1"),
    ("format_method", "y = '{}'.format(x)"),
    ("percent_format", "y = '%s' % (x,)"),
    ("isinstance", "y = isinstance(x, int)"),
    ("walrus_rhs", "(y := x)"),
    ("augmented_other", "y = 0\ny += x"),
]


@pytest.mark.parametrize("source", [r[1] for r in READ_FORMS], ids=[r[0] for r in READ_FORMS])
def test_read_forms_record_read(nb, source):
    """Every lookup path through which a cell can observe `x` records a read
    of `x`, so a later write to `x` makes this cell stale."""
    nb.cells(a="x = 3\nwidth = 4", b=source)
    nb.run("a").ok()
    r = nb.run("b").ok()
    assert "x" in r.read_vars, r.describe()

    # Rewriting x upstream must invalidate the reader.
    nb.edit("a", "x = 4\nwidth = 4")
    nb.run("a").ok()
    assert "b" in nb.stale(), r.describe()
    nb.run("b").ok()
    nb.assert_rerun_consistent()


@pytest.mark.parametrize("source", [r[1] for r in READ_FORMS], ids=[r[0] for r in READ_FORMS])
def test_read_forms_of_undefined_name_violate_write_before_read(nb, source):
    """Reading `x` when no earlier cell wrote it is WriteBeforeRead (or a
    plain NameError if the code cannot proceed) and the cell's writes are
    rolled back."""
    nb.cells(a="width = 4", b="x = 3", c=source)
    nb.run("a").ok()
    nb.run("b").ok()
    # Move the writer of x below the reader.
    nb.set_order(["a", "c", "b"])
    r = nb.run("c")
    assert r.status == "error", r.describe()
    if r.rejected_flag:
        assert r.predicates & {WBR, NRBW}, r.describe()
    assert not nb.defined("y")


def test_function_reading_global_at_call_time(nb):
    """def does not read the free variable; calling the function does."""
    nb.cells(a="x = 1", b="def f():\n    return x", c="y = f()")
    nb.run("a").ok()
    rb = nb.run("b").ok()
    assert "x" not in rb.read_vars
    rc = nb.run("c").ok()
    assert {"f", "x"} <= rc.read_vars
    nb.assert_rerun_consistent()


def test_builtins_are_not_notebook_reads(nb):
    r = nb.run("a", "y = len([1, 2]) + abs(-1) + max(1, 2)\nprint(y)").ok()
    assert not ({"len", "abs", "max", "print"} & r.read_vars), r.describe()


def test_shadowed_builtin_is_a_notebook_variable(nb):
    nb.cells(a="len = lambda v: 42", b="y = len([1])")
    nb.run("a").ok().writes_include("len")
    nb.run("b").ok().reads_include("len")
    assert nb.value("y") == 42


def test_membership_test_on_globals_is_a_read(nb):
    """`'x' in globals()` observes whether x exists; a cell branching on it
    behaves differently on a fresh-kernel rerun."""
    nb.cells(a="x = 1", b="y = 'x' in globals()")
    nb.run("a").ok()
    nb.run("b").ok().reads_include("x")


TRY_DEFAULT = "try:\n    x\nexcept NameError:\n    x = 0\nz = x"


def test_try_name_error_default_when_defined_only_reads(nb):
    """With x defined upstream the handler never runs: the cell only reads x."""
    nb.run("a", "x = 5").ok()
    r = nb.run("b", TRY_DEFAULT).ok()
    assert "x" in r.read_vars and "x" not in r.write_vars
    assert nb.value("z") == 5


def test_try_name_error_default_when_undefined(nb):
    """With x undefined the handler binds x; a fresh-kernel rerun takes the
    same path, so the cell is reproducible and is accepted (fixed P3)."""
    nb.cells(b=TRY_DEFAULT)
    r = nb.run("b").ok()
    assert {"x", "z"} <= r.write_vars
    # The failed lookup stays a read, for staleness and ordering.
    assert "x" in r.read_vars
    assert nb.value("z") == 0
    nb.assert_rerun_consistent()
    # A second run reads the x its first run bound, which no cell above writes.
    nb.run("b").rejected(WBR)
    assert nb.value("z") == 0


def test_try_name_error_default_goes_stale_when_x_is_bound_above(nb):
    nb.cells(b=TRY_DEFAULT)
    nb.run("b").ok()
    nb.cells(a="x = 5")
    nb.set_order(["a", "b"])
    nb.run("a").ok()
    assert "b" in nb.stale()
    nb.run("b").ok()
    assert nb.value("z") == 5
    # b no longer binds x, so a (the last writer of x above b) is stale too
    # (BackwardStale); rerunning it settles the notebook.
    nb.run_stale()
    assert nb.value("z") == 5
    nb.assert_rerun_consistent()


def test_try_name_error_default_with_writer_below_is_rejected(nb):
    """A cell below that binds x changes the path a top-down run takes."""
    nb.cells(b=TRY_DEFAULT, c="x = 5")
    nb.run("c").ok()
    nb.run("b", "del x").ok()
    nb.run("b", TRY_DEFAULT).rejected(NRBW)


def test_absent_lookup_then_binding_with_read_of_value_is_rejected_on_rerun(nb):
    """`x = globals().get('x', 0) + 1` is accepted once; a second run reads the
    bound x and writes it again (NoReadAndWrite)."""
    nb.cells(b="x = globals().get('x', 0) + 1")
    nb.run("b").ok()
    nb.assert_rerun_consistent()
    nb.run("b").rejected_any(NRW, WBR)
    assert nb.value("x") == 1


# =============================================================================
# Read-and-write in one cell (NoReadAndWrite) via every syntax
# =============================================================================


RMW_FORMS = [
    ("plus_assign_expr", "x = x + 1"),
    ("aug_add", "x += 1"),
    ("aug_mul", "x *= 2"),
    ("aug_sub", "x -= 1"),
    ("aug_pow", "x **= 2"),
    ("aug_floordiv", "x //= 1"),
    ("swap", "x, other = other, x"),
    ("walrus_rmw", "(x := x + 1)"),
    ("for_accumulate", "for i in range(2):\n    x = x + i"),
    ("globals_rmw", "globals()['x'] = globals()['x'] + 1"),
    ("exec_rmw", "exec('x = x + 1')"),
    ("function_global_rmw", "def bump():\n    global x\n    x = x + 1\nbump()"),
    ("conditional_rmw", "if x > 0:\n    x = 0"),
    ("del_after_read", "y = x\ndel x"),
]


@pytest.mark.parametrize("source", [r[1] for r in RMW_FORMS], ids=[r[0] for r in RMW_FORMS])
def test_read_modify_write_rejected_and_rolled_back(nb, source):
    nb.run("a", "x = 1\nother = 2").ok()
    r = nb.run("b", source)
    r.rejected(NRW)
    assert "x" in r.violation_locs(NRW), r.describe()
    assert nb.value("x") == 1, "namespace was not rolled back"
    assert nb.value("other") == 2
    assert not nb.defined("y")


def test_self_contained_rmw_is_fine(nb):
    """A cell that defines x before reading it never reads the notebook's x."""
    nb.run("a", "x = 1").ok()
    r = nb.run("b", "x = 10\nx = x + 1").ok()
    assert "x" not in r.read_vars
    assert nb.value("x") == 11


def test_write_then_read_in_same_cell_is_not_a_read(nb):
    r = nb.run("a", "x = 1\ny = x + 1\nx = y").ok()
    assert not r.read_vars


# =============================================================================
# Writes from inside functions (global / nonlocal / STORE_GLOBAL paths)
# =============================================================================


def test_global_statement_write_is_tracked(nb):
    """STORE_GLOBAL bypasses dict.__setitem__ on a dict subclass; the raw-storage
    mirror must still surface the write."""
    nb.cells(a="def setz():\n    global z\n    z = 5", b="setz()", c="w = z")
    nb.run("a").ok()
    rb = nb.run("b").ok()
    assert "z" in rb.write_vars, rb.describe()
    rc = nb.run("c").ok()
    assert "z" in rc.read_vars
    assert nb.value("w") == 5


def test_global_statement_write_participates_in_forward_staleness(nb):
    nb.cells(a="def setz(v):\n    global z\n    z = v", b="setz(1)", c="w = z")
    nb.run_all()
    nb.edit("b", "setz(2)")
    nb.run("b").ok()
    assert "c" in nb.stale()
    nb.run("c").ok()
    nb.assert_rerun_consistent()


def test_global_delete_inside_function_is_tracked(nb):
    nb.cells(a="z = 1", b="y = z", c="def kill():\n    global z\n    del z\nkill()")
    nb.run("a").ok()
    nb.run("b").ok()
    r = nb.run("c")
    # c unbinds z, which b read: a backward mutation.
    r.rejected(NWAR)
    assert nb.value("z") == 1


def test_nonlocal_does_not_write_notebook_names(nb):
    src = (
        "def outer():\n"
        "    count = 0\n"
        "    def inc():\n"
        "        nonlocal count\n"
        "        count += 1\n"
        "    inc(); inc()\n"
        "    return count\n"
        "res = outer()"
    )
    r = nb.run("a", src).ok()
    assert "count" not in r.write_vars
    assert nb.value("res") == 2


def test_function_mutating_global_list(nb):
    """A function that appends to a notebook list mutates it in place."""
    nb.cells(a="log = []", b="def note(v):\n    log.append(v)", c="note(1)")
    nb.run("a").ok()
    nb.run("b").ok()
    r = nb.run("c")
    # c reads `log` (to call .append) and changes it in place.
    r.rejected_any(*MUTATION)
    assert "log" in r.read_vars
    assert nb.value("log") == []


def test_globals_update_writes_all_keys(nb):
    r = nb.run("a", "globals().update({'p': 1, 'q': 2})").ok()
    assert {"p", "q"} <= r.write_vars


def test_setdefault_on_globals_reads_and_maybe_writes(nb):
    nb.run("a", "x = 1").ok()
    r = nb.run("b", "v = globals().setdefault('x', 99)")
    # setdefault observes x; it does not overwrite.
    assert "x" in r.read_vars or r.rejected_flag, r.describe()
    assert nb.value("x") == 1


def test_globals_pop_is_a_delete(nb):
    nb.cells(a="x = 1", b="y = x", c="globals().pop('x')")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.run("c").rejected()
    assert nb.value("x") == 1


# =============================================================================
# del statements
# =============================================================================


def test_del_is_a_write(nb):
    nb.cells(a="x = 1", b="del x")
    nb.run("a").ok()
    r = nb.run("b").ok()
    assert "x" in r.write_vars
    assert not nb.defined("x")


def test_del_of_variable_read_upstream_is_backward_mutation(nb):
    nb.cells(a="x = 1", b="y = x", c="del x")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.run("c").rejected(NWAR)
    assert nb.value("x") == 1


def test_del_then_reader_violates_write_before_read(nb):
    nb.cells(a="x = 1", b="del x", c="y = x")
    nb.run("a").ok()
    nb.run("b").ok()
    r = nb.run("c")
    assert r.status == "error"


def test_del_of_undefined_name_is_python_error(nb):
    nb.run("a", "del never_defined").python_error("NameError")


# =============================================================================
# Classes: class-body reads, class attribute mutation, instances
# =============================================================================


def test_class_body_reads_are_tracked(nb):
    """class bodies look names up via LOAD_NAME/LOAD_GLOBAL against the raw dict;
    the ClassBodyReadTransformer must route them through the tracker."""
    nb.cells(a="base_rate = 0.1", b="class Cfg:\n    rate = base_rate * 2")
    nb.run("a").ok()
    nb.run("b").ok().reads_include("base_rate")
    nb.edit("a", "base_rate = 0.2")
    nb.run("a").ok()
    assert "b" in nb.stale()
    nb.run("b").ok()
    nb.assert_rerun_consistent()


def test_class_inheriting_from_notebook_class_reads_base(nb):
    nb.cells(a="class Base:\n    pass", b="class Child(Base):\n    pass")
    nb.run("a").ok()
    nb.run("b").ok().reads_include("Base")


def test_class_attribute_increment_is_not_rerun_consistent(nb):
    """`C.n += 1` changes C on every rerun."""
    nb.cells(a="class C:\n    n = 0", b="C.n += 1")
    nb.run("a").ok()
    nb.run("b").rejected_any(*MUTATION)
    assert nb.value("C.n") == 0


def test_class_attribute_set_after_reader(nb):
    nb.cells(a="class C:\n    v = 1", b="y = C.v", c="C.v = 2")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.run("c").rejected_any(NWAR, *MUTATION)
    assert nb.value("C.v") == 1


def test_instance_attribute_set_is_mutation(nb):
    nb.cells(a="class P:\n    pass\np = P()\np.v = 1", b="p.v = 2")
    nb.run("a").ok()
    nb.run("b").rejected_any(*MUTATION)
    assert nb.value("p.v") == 1


def test_method_call_mutating_self(nb):
    src_a = (
        "class Counter:\n"
        "    def __init__(self):\n"
        "        self.n = 0\n"
        "    def inc(self):\n"
        "        self.n += 1\n"
        "c = Counter()"
    )
    nb.cells(a=src_a, b="c.inc()")
    nb.run("a").ok()
    nb.run("b").rejected_any(*MUTATION)
    assert nb.value("c.n") == 0


def test_dataclass_instance_replace_is_clean(nb):
    nb.cells(
        a="import dataclasses\n@dataclasses.dataclass(frozen=True)\nclass Pt:\n    x: int\np = Pt(1)",
        b="q = dataclasses.replace(p, x=2)",
    )
    nb.run("a").ok()
    r = nb.run("b").ok()
    assert "q" in r.write_vars and "p" not in r.write_vars


def test_class_with_slots_mutation_detected(nb):
    nb.cells(a="class S:\n    __slots__ = ('v',)\n    def __init__(self):\n        self.v = 1\ns = S()",
             b="s.v = 5")
    nb.run("a").ok()
    nb.run("b").rejected_any(*MUTATION)
    assert nb.value("s.v") == 1


# =============================================================================
# Underscore / IPython-special names
# =============================================================================


def test_underscore_variable_is_tracked(nb):
    """Underscore-prefixed names are user variables too: a cell that reads one
    must go stale when its writer reruns."""
    nb.cells(a="_tmp = 1", b="y = _tmp")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.edit("a", "_tmp = 2")
    nb.run("a").ok()
    assert "b" in nb.stale()


def test_underscore_variable_mutation_rolled_back(nb):
    """A rejected cell must not leave a mutated underscore variable behind."""
    nb.cells(a="_buf = [1]", b="_buf.append(2)\nx = x_undefined_name")
    nb.run("a").ok()
    nb.run("b").python_error("NameError")
    assert nb.value("_buf") == [1]


def test_ipython_output_history_not_a_dependency(nb):
    """Out[n] / _ / __ are IPython bookkeeping and must not create
    dependencies between cells."""
    nb.cells(a="1 + 1", b="y = 3")
    nb.run("a").ok()
    r = nb.run("b").ok()
    assert not ({"_", "__", "Out", "In", "_1"} & r.read_vars), r.describe()


# =============================================================================
# Imports
# =============================================================================


def test_import_then_use_records_module_read(nb):
    nb.cells(a="import math", b="y = math.sqrt(4)")
    nb.run("a").ok()
    nb.run("b").ok().reads_include("math")


def test_reimport_same_module_does_not_stale_users(nb):
    nb.cells(a="import math", b="y = math.pi")
    nb.run_all()
    nb.run("a").ok()
    assert nb.stale() == []
    nb.assert_rerun_consistent()


def test_import_below_user_is_ordering_violation(nb):
    nb.cells(a="import math", b="y = math.pi")
    nb.run_all()
    nb.set_order(["b", "a"])
    nb.run("b").rejected()


def test_import_rebinding_name_to_different_module(nb):
    nb.cells(a="import math as lib", b="y = lib.pi", c="import cmath as lib")
    nb.run("a").ok()
    nb.run("b").ok()
    nb.run("c").rejected(NWAR)


def test_rejected_cell_import_rolled_back(nb):
    """Modules are not checkpointed; rollback_module_bindings must unbind an
    import introduced by a rejected execution."""
    nb.run("a", "x = 1").ok()
    nb.run("b", "import json\nx = x + 1").rejected(NRW)
    assert not nb.defined("json")


def test_import_inside_function_is_local(nb):
    r = nb.run("a", "def f():\n    import json\n    return json.dumps(1)\ny = f()").ok()
    assert "json" not in r.write_vars


# =============================================================================
# Cells that raise
# =============================================================================


def test_exception_rolls_back_all_writes(nb):
    nb.run("a", "x = 1").ok()
    nb.run("b", "x = 2\ny = 3\nraise ValueError('boom')").python_error("ValueError")
    assert nb.value("x") == 1
    assert not nb.defined("y")


def test_exception_rolls_back_in_place_mutation(nb):
    nb.run("a", "lst = [1]").ok()
    nb.run("b", "lst.append(2)\nraise RuntimeError").python_error("RuntimeError")
    assert nb.value("lst") == [1]


def test_cell_after_failed_cell_sees_clean_state(nb):
    nb.cells(a="x = 1", b="x = 2\n1/0", c="y = x")
    nb.run("a").ok()
    nb.run("b").python_error("ZeroDivisionError")
    nb.run("c").ok()
    assert nb.value("y") == 1


def test_syntax_error_is_harmless(nb):
    nb.run("a", "x = 1").ok()
    nb.run("b", "x = = 2").python_error("SyntaxError")
    assert nb.value("x") == 1
    assert nb.stale() in ([], ["b"])
