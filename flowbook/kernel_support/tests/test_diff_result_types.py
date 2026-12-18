"""
Regression tests: every diff of a changed value reports a difference instead of raising.

Diff helpers that wrap a nested comparison into a ValueComparison must turn whatever the nested comparison
returned (ValueComparison, CompoundDiff, dict, str) into a message string. A non-string message made pydantic
raise a ValidationError inside the enforcer's check(), so the check of the whole cell aborted.
"""

import numpy as np
import pandas as pd
import pytest

from flowbook.kernel_support.diff import Diff as _Diff


def Diff():
    """A Diff configured as the kernel's checkpoint diff is (memory_checkpoint.py)."""
    return _Diff(strict=False, report_close=False, atol=0, rtol=0)


def _frames():
    a = pd.DataFrame({"date": [1, 1, 2], "v": [1.0, 2.0, 3.0]})
    return a, {
        "added column": a.assign(v2=5),
        "changed values": a.assign(v=[9.0, 2.0, 3.0]),
        "dropped column": a[["date"]].assign(w=1),
    }


@pytest.mark.parametrize("change", ["added column", "changed values", "dropped column"])
def test_dataframe_groupby_over_changed_frame_reports_difference(change):
    a, changed = _frames()
    result = Diff().diff({"g": a.groupby("date")}, {"g": changed[change].groupby("date")})
    assert "g" in result.differences


def test_series_groupby_over_changed_column_reports_difference():
    a, changed = _frames()
    result = Diff().diff({"g": a.groupby("date")["v"]}, {"g": changed["changed values"].groupby("date")["v"]})
    assert "g" in result.differences


def test_groupby_over_equal_frame_reports_no_difference():
    a, _ = _frames()
    result = Diff().diff({"g": a.groupby("date")}, {"g": a.copy().groupby("date")})
    assert "g" not in result.differences


def test_list_vs_array_with_complex_elements_reports_difference():
    # elements of complex dtype compare as a CompoundDiff, which has no .message
    import numpy as np
    result = Diff().diff({"x": [1 + 1j, 2j]}, {"x": np.array([1 + 1j, 3j])})
    assert "x" in result.differences


@pytest.mark.parametrize("before, after, expected", [
    (np.arange(4), np.arange(6), "Shape: "),
    ([1, 2], [1, 2, 3], "Length: "),
])
def test_change_descriptions_name_structural_changes(before, after, expected):
    from flowbook.kernel.reproducibility_enforcer import _extract_change_descriptions
    result = Diff().diff({"x": before}, {"x": after})
    assert any(d.startswith(expected) for d in _extract_change_descriptions(result, {}))


@pytest.mark.parametrize("before, after", [
    (pd.Series([[1], [2]]), pd.Series([[1], [3]])),      # elements are lists
    (pd.Series([1 + 1j]), pd.Series([2 + 1j])),          # complex elements
    (pd.Series([{"a": 1}]), pd.Series([{"a": 2}])),      # elements are dicts
])
def test_change_detector_sees_series_with_container_elements(before, after):
    from flowbook.kernel.change_detector import detect_changes
    assert detect_changes(Diff().diff({"s": before}, {"s": after}))


@pytest.mark.parametrize("before, after", [
    (pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"a": ["1", "2"]})),             # int -> str
    (pd.DataFrame({"a": ["x", "y"]}), pd.DataFrame({"a": [0, 1]})),             # label encoding
    (pd.DataFrame({"a": ["x", "y"]}), pd.DataFrame({"a": pd.Categorical(["x", "y"])})),
])
def test_change_detector_sees_column_dtype_change(before, after):
    from flowbook.kernel.change_detector import detect_changes
    from flowbook.kernel.changes import DtypeChanged
    changes = detect_changes(Diff().diff({"df": before}, {"df": after}))
    assert any(isinstance(c, DtypeChanged) and c.column == "a" for c in changes)


def test_tiny_float_difference_message_has_no_tolerance_note(monkeypatch):
    from flowbook.kernel_support.types import ValueComparison
    monkeypatch.delenv("FLOWBOOK_CHECK_TOLERANCE", raising=False)
    v = ValueComparison(status="different", value1=1.0, value2=1.0 + 1e-12, message="m")
    assert v.message == "m"
