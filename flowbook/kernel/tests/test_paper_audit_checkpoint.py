"""
Paper-conformance audit: checkpoint, diff and rollback regression tests.

Each test asserts the behavior the paper requires (Sections 4.1, 4.3, 4.4) and
is a strict xfail today; see AUDIT_REPORT.md (AUDIT-13 .. AUDIT-19).
"""
import functools
import os

import pytest

from flowbook.kernel.tests.test_conformance_realkernel import Session
from flowbook.kernel_support.memory_checkpoint import MemoryCheckpoint, MemoryCheckpoints



@pytest.fixture
def notebook():
    sessions = []

    def make(cells):
        s = Session(cells)
        sessions.append(s)
        return s

    yield make
    for s in sessions:
        s.close()


def _fresh(make, cells):
    f = make(cells)
    for c in f.order:
        f.run(c)
    out = dict(f.outputs)
    f.close()
    return out


def _mutate_then_reread(make, A, B, C):
    """A allocates, B reads, C mutates A's object in place; rerun B.

    Correct behaviour: C is rejected (invalid mutation of earlier-allocated
    data, paper §4.1) and B reruns with its original output.  If C is accepted
    we additionally require the all-clean guarantee to hold.
    """
    cells = {"A": A, "B": B, "C": C}
    s = make(cells)
    s.run("A"); first = s.run("B"); s.run("C")
    rejected = bool(s.violations["C"])
    again = s.run("B")
    clean = s.all_clean()
    s.close()
    fresh = _fresh(make, cells)
    return rejected, first, again, clean, fresh


IN_PLACE_CASES = {
    # (A, B, C) -- every C mutates an object A allocated, undetected by the diff
    "dict_key_reorder": ("d = {'a': 1, 'b': 2}", "print(d)", "d['a'] = d.pop('a')"),
    "list_int_to_float": ("L = [1, 2]", "print(L)", "L[0] = L[0] * 1.0"),
    "list_int_to_np_int64": ("import numpy as np\nL = [1, 2]", "print(L)", "L[0] = np.int64(L[0])"),
    "list_negative_zero": ("L = [0.0]", "print(L)", "L[0] = -L[0]"),
    "ndarray_negative_zero": ("import numpy as np\nx = np.zeros(2)", "print(x)", "np.negative(x, out=x)"),
    "df_index_name": ("import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})", "print(df)", "df.index.name = 'id'"),
    "df_columns_name": ("import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})", "print(df)", "df.columns.name = 'c'"),
    "df_index_dtype": ("import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})", "print(df)",
                       "df.index = df.index.astype(float)"),
    "df_attrs": ("import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})", "print(sorted(df.attrs))",
                 "df.attrs['src'] = 'x'"),
    "bound_method_alias": ("L = [1]\nap = L.append", "print(L)", "ap(2)"),
    "functools_partial_alias": ("import functools\nL = [1]\np = functools.partial(list.append, L)",
                                "print(L)", "p(2)"),
}


@pytest.mark.xfail(strict=True, reason="AUDIT-13/14: in-place mutation undetected by the diff (==-equal values, key order, -0.0, index/columns name, attrs) or by the alias walk (bound methods, partials)")
@pytest.mark.parametrize("case", sorted(IN_PLACE_CASES))
def test_undetected_in_place_mutation(notebook, case):
    rejected, first, again, clean, fresh = _mutate_then_reread(notebook, *IN_PLACE_CASES[case])
    # Today: C accepted, all cells clean, B reruns with a different output.
    assert rejected or not clean or again == fresh["B"], (
        f"ALL CLEAN but B={again!r} vs fresh {fresh['B']!r}")
    assert rejected, "in-place mutation of earlier-allocated data must be rejected (§4.1)"


@pytest.mark.xfail(strict=True, reason="AUDIT-13: Diff(strict=False) and == comparison treat 1/1.0, 0.0/-0.0, reordered dicts and renamed indexes as unchanged")
def test_unit_diff_misses_equal_but_different_values():
    """Unit level: MemoryCheckpoint.diff reports no difference."""
    import numpy as np
    import pandas as pd
    muts = {
        "L": ([1], lambda o: o.__setitem__(0, 1.0)),
        "Z": ([0.0], lambda o: o.__setitem__(0, -0.0)),
        "D": ({"a": 1, "b": 2}, lambda o: o.__setitem__("a", o.pop("a"))),
        "A": (np.zeros(3), lambda o: o.__setitem__(0, -0.0)),
        "I": (pd.DataFrame({"a": [1]}), lambda o: setattr(o.index, "name", "id")),
    }
    missed = []
    for name, (obj, m) in muts.items():
        ns = {name: obj}
        cps = MemoryCheckpoints(); cps.save("pre", ns)
        m(obj)
        if not MemoryCheckpoint.diff(cps.get("pre"), ns).differences:
            missed.append(name)
    assert missed == []


@pytest.mark.xfail(strict=True, reason="AUDIT-14: alias index does not look inside bound methods or functools.partial")
def test_alias_index_sees_through_bound_methods_and_partials():
    for mk in (lambda L: L.append, lambda L: functools.partial(list.append, L)):
        L = [1]
        ns = {"L": L, "ap": mk(L)}
        cps = MemoryCheckpoints(); cps.save("pre", ns)
        assert "L" in cps.get("pre").get_aliases_for_vars({"ap"}, log_aliases=False)


@pytest.mark.xfail(strict=True, reason="AUDIT-15: restore breaks numpy view aliasing (paper 4.3: checkpoints preserve aliases)")
def test_rollback_preserves_numpy_view_aliasing(notebook):
    cells = {"G": "import numpy as np\nb = np.zeros(4)\nv = b[:2]",
             "H": "print(np.shares_memory(b, v))",
             "X": "raise ValueError('boom')"}
    s = notebook(cells)
    s.run("G"); s.run("H"); s.run("X")           # exception -> rollback
    s.run("X", "z = 1")                           # fix the failing cell
    s.run("H")
    assert s.all_clean()
    cur = dict(s.outputs); s.close()
    fresh = _fresh(notebook, {**cells, "X": "z = 1"})
    assert cur == fresh                           # today H prints False vs True


@pytest.mark.xfail(strict=True, reason="AUDIT-16: taking a checkpoint converts object columns of the live DataFrame")
def test_checkpoint_does_not_change_live_object_dtype(notebook):
    s = notebook({
        "A": "import pandas as pd\nfrom decimal import Decimal\n"
             "m = pd.DataFrame({'p': [Decimal('0.1'), Decimal('0.2')]})\nprint(repr(m.p.sum()))",
        "B": "print(repr(m.p.sum()))",
        "C": "big = pd.DataFrame({'n': pd.Series([2**62, 2**62 + 1], dtype=object)})",
        "D": "print((big.n + big.n).tolist())",
    })
    for c in "ABCD":
        s.run(c)
    assert s.outputs["B"] == s.outputs["A"] == "Decimal('0.3')"   # today: np.float64(0.30000000000000004)
    assert s.outputs["D"] == str([2**63, 2**63 + 2])              # today: Int64 overflow, negative numbers


@pytest.mark.xfail(strict=True, reason="AUDIT-17: reading an object-dtype Series is reported as UNRECOVERABLE_MUTATION")
def test_read_of_object_series_is_not_a_mutation(notebook):
    s = notebook({"E": "import pandas as pd\ns2 = pd.Series([1, 2.5], dtype=object)",
                  "F": "print(s2.dtype)"})
    s.run("E"); s.run("F")
    assert s.violations["F"] == []                # today: ['unrecoverable_mutation']
    assert s.run("F") == "object"                 # today: 'float64' after rollback


@pytest.mark.xfail(strict=True, reason="AUDIT-18: truncated diffs are reported as UNRECOVERABLE_MUTATION even for rebinding")
def test_rebinding_with_many_changed_values_is_not_a_mutation(notebook):
    s = notebook({"A": "d = {i: i for i in range(20)}",
                  "B": "d = {i: -i for i in range(20)}",
                  "C": "import pandas as pd, numpy as np\ndf = pd.DataFrame(np.zeros((3, 200)))",
                  "D": "df = pd.DataFrame(np.ones((3, 200)))"})
    for c in "ABCD":
        s.run(c)
    assert s.violations["B"] == []                # today: ['unrecoverable_mutation'] (truncated diff)
    assert s.violations["D"] == []
    s.run("A", "d = {i: 2 * i for i in range(20)}")   # editing + rerunning the defining cell
    assert s.violations["A"] == []


@pytest.mark.xfail(strict=True, reason="AUDIT-19: internal provenance object stored in df.attrs breaks to_parquet and attrs")
def test_df_attrs_not_polluted_by_provenance(notebook, tmp_path):
    path = str(tmp_path / "repro_attrs.parquet")
    s = notebook({"A": "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})\nprint(sorted(df.attrs))",
                  "B": f"df.to_parquet({path!r})\nprint('ok')"})
    s.run("A"); s.run("B")
    assert s.outputs["A"] == "[]"                 # today: ['_flowbook_provenance']
    assert s.outputs["B"] == "ok"                 # today: <TypeError> (not JSON serializable)
