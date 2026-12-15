"""
State held by notebook-defined functions must be visible to the diff.

A function carries mutable state in its default arguments (__defaults__,
__kwdefaults__) and its closure cells. Calling it can change that state
without rebinding any variable, so before the fix a notebook like

    A: def f(acc=[]): acc.append(1); return len(acc)
    B: print(f())

was accepted with every cell clean, although rerunning B printed 2 where a
fresh run prints 1. The checkpoint already deep-copied defaults and closures;
the diff now compares them (Diff._compare_function_state).
"""

import pytest

from flowbook.kernel_support.deepcopy import clear_container_cache, deepcopy
from flowbook.kernel_support.diff import Diff


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_container_cache()
    yield
    clear_container_cache()


def notebook_ns(src):
    """Run src as notebook code: functions get __module__ == '__main__'."""
    ns = {"__name__": "__main__"}
    exec(src, ns)
    return ns


def diff_after(ns, name, action):
    """Checkpoint ns[name], run action(ns), and diff checkpoint vs live."""
    snapshot = deepcopy(ns[name], {})
    action(ns)
    d = Diff(strict=False, report_close=False, atol=0, rtol=0)
    return d.diff({name: snapshot}, {name: ns[name]}, None).differences


MUTABLE_DEFAULT = "def f(acc=[]):\n    acc.append(1)\n    return len(acc)"
KW_DEFAULT = "def f(*, seen={}):\n    seen[len(seen)] = 1\n    return len(seen)"
CLOSURE_ITEM = ("def make():\n    c = [0]\n    def inc():\n        c[0] += 1\n        return c[0]\n"
                "    return inc\ninc = make()")
CLOSURE_NONLOCAL = ("def make():\n    n = 0\n    def inc():\n        nonlocal n\n        n += 1\n"
                    "        return n\n    return inc\ninc = make()")


@pytest.mark.parametrize("src,name", [
    (MUTABLE_DEFAULT, "f"),
    (KW_DEFAULT, "f"),
    (CLOSURE_ITEM, "inc"),
    (CLOSURE_NONLOCAL, "inc"),
], ids=["default", "kwdefault", "closure-item", "closure-nonlocal"])
def test_call_that_changes_function_state_is_a_difference(src, name):
    ns = notebook_ns(src)
    assert diff_after(ns, name, lambda ns: ns[name]())


@pytest.mark.parametrize("src,name", [
    (MUTABLE_DEFAULT, "f"),
    (CLOSURE_ITEM, "inc"),
    (CLOSURE_NONLOCAL, "inc"),
], ids=["default", "closure-item", "closure-nonlocal"])
def test_unchanged_function_state_is_no_difference(src, name):
    ns = notebook_ns(src)
    assert not diff_after(ns, name, lambda ns: None)


def test_closure_cell_set_after_checkpoint_is_a_difference():
    # `late` is a free variable of get() that is still unassigned (empty cell).
    ns = notebook_ns("def make():\n    def get():\n        return late\n"
                     "    def set_(v):\n        nonlocal late\n        late = v\n"
                     "    late_setter.append(set_)\n    return get\n    late = None\n"
                     "late_setter = []\nget = make()")
    assert diff_after(ns, "get", lambda ns: ns["late_setter"][0](5))


def test_redefinition_is_not_compared():
    # A new code object is a rebinding, tracked as a write elsewhere.
    ns = notebook_ns(MUTABLE_DEFAULT)
    snapshot = deepcopy(ns["f"], {})
    exec("def f(acc=[1, 2]):\n    return 0", ns)
    d = Diff(strict=False, report_close=False, atol=0, rtol=0)
    assert not d.diff({"f": snapshot}, {"f": ns["f"]}, None).differences


def test_library_functions_are_out_of_scope():
    ns = {"__name__": "somelib"}
    exec(MUTABLE_DEFAULT, ns)
    assert not diff_after(ns, "f", lambda ns: ns["f"]())


def test_recursive_closure_terminates():
    ns = notebook_ns("def make():\n    seen = []\n    def walk(k):\n        seen.append(k)\n"
                     "        return walk(k - 1) if k else len(seen)\n    return walk\nwalk = make()")
    assert diff_after(ns, "walk", lambda ns: ns["walk"](3))
    assert not diff_after(ns, "walk", lambda ns: None)


# ---------------------------------------------------------------------------
# Enforcer level: the call is rejected as an unrecoverable mutation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("src,name", [(MUTABLE_DEFAULT, "f"), (CLOSURE_NONLOCAL, "inc")],
                         ids=["default", "closure-nonlocal"])
def test_enforcer_rejects_call_that_changes_function_state(src, name):
    from flowbook.kernel.tests.conftest import ReproducibilityTestHelper, make_tracking

    h = ReproducibilityTestHelper()
    h.set_cell_order(["a", "b"])
    ns = notebook_ns(src)
    h.execute_cell("a", {}, ns, writes={name})
    h.save_pre_checkpoint("b", ns)
    ns[name]()
    result = h.sdc.check(cell_id="b", pre_checkpoint=h.get_pre_checkpoint("b"),
                         namespace=ns, tracking=make_tracking(reads={name}))
    kinds = {e.error_type.name for e in result.errors}
    assert kinds & {"UNRECOVERABLE_MUTATION", "NO_READ_AND_WRITE"}, kinds
