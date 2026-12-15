"""
The ndarray diff locates differing elements vectorized (chunked numpy masks)
instead of one Python call per element. These tests pin that it reports
exactly the elements the per-element definition (_scalars_equal for float /
complex, _compare_values otherwise) would, and that one changed element in a
large array is found quickly (it took ~12 s for a 30M-element array before).
"""

import time

import numpy as np
import pytest

from flowbook.kernel_support.diff import Diff, _scalars_equal


def _diff(a, b, rtol=0, atol=0, max_diffs=None):
    d = Diff(strict=False, report_close=False, atol=atol, rtol=rtol)
    if max_diffs is not None:
        d.max_diffs_per_container = max_diffs
    return d._compare_ndarray(a, b, "x")


def _reported(node):
    if node is None:
        return []
    return sorted(k for k in node.children if k.startswith("[("))


def _expected_float(a, b, rtol, atol, limit):
    out = []
    fa, fb = a.ravel(), b.ravel()
    for i in range(fa.size):
        if not _scalars_equal(fa[i], fb[i], rtol, atol):
            out.append(f"[{tuple(int(x) for x in np.unravel_index(i, a.shape))}]")
            if len(out) >= limit:
                break
    return sorted(out)


@pytest.mark.parametrize("rtol,atol", [(0, 0), (1e-6, 0), (0, 1e-3)])
@pytest.mark.parametrize("shape", [(1000,), (40, 25), (5, 8, 25)])
def test_float_matches_per_element_definition(rtol, atol, shape):
    rng = np.random.default_rng(0)
    a = rng.random(shape)
    a.ravel()[[3, 50, 77]] = np.nan
    b = a.copy()
    flat = b.ravel()
    flat[[1, 9, 400, 999 % flat.size]] += 1.0            # real changes
    flat[[2]] += 1e-9                                    # within some tolerances
    flat[[3]] = 0.5                                      # NaN -> value
    flat[[60]] = np.nan                                  # value -> NaN
    d = Diff(strict=False, report_close=False, atol=atol, rtol=rtol)
    expected = _expected_float(a, b, rtol, atol, d.max_diffs_per_container)
    assert _reported(_diff(a, b, rtol, atol)) == expected


def test_complex_matches_per_element_definition():
    a = np.arange(2000, dtype=np.complex128)
    b = a.copy()
    b[[5, 1500]] += 1j
    assert _reported(_diff(a, b)) == ["[(1500,)]", "[(5,)]"]


@pytest.mark.parametrize("dtype", [np.int64, np.int8, np.uint16, np.bool_])
def test_non_float_numeric(dtype):
    a = (np.arange(3000) % 2).astype(dtype) if dtype is np.bool_ else np.arange(3000).astype(dtype)
    b = a.copy()
    b[[0, 2999]] = (~a[[0, 2999]]) if dtype is np.bool_ else a[[0, 2999]] + 1
    assert _reported(_diff(a, b)) == ["[(0,)]", "[(2999,)]"]


def test_datetime_and_strings():
    a = np.array(["2020-01-01", "NaT", "2020-01-03"], dtype="datetime64[D]")
    b = a.copy()
    b[2] = np.datetime64("2021-01-03")
    assert _reported(_diff(a, b)) == ["[(2,)]"]
    s = np.array(["a", "b", "c"])
    t = s.copy()
    t[1] = "z"
    assert _reported(_diff(s, t)) == ["[(1,)]"]


def test_object_dtype_still_compared_per_element():
    a = np.array([1, "x", 2.5, None], dtype=object)
    b = a.copy()
    b[2] = 3.5
    assert _reported(_diff(a, b)) == ["[(2,)]"]


def test_truncates_at_max_diffs_in_order():
    a = np.zeros(10_000)
    b = a + 1.0
    node = _diff(a, b, max_diffs=7)
    assert node.truncated
    assert _reported(node) == sorted(f"[({i},)]" for i in range(7))


def test_one_change_in_large_array_is_fast():
    a = np.random.default_rng(1).random(10_000_000)
    b = a.copy()
    b[-1] = -1.0
    t = time.perf_counter()
    node = _diff(a, b)
    elapsed = time.perf_counter() - t
    assert _reported(node) == ["[(9999999,)]"]
    assert elapsed < 2.0, elapsed       # was ~4 s per 10M elements per-element
