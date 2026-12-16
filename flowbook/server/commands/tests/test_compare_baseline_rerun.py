"""Tests for compare_baseline rerun overhead measurement."""

import pytest
from unittest.mock import MagicMock, patch
from dataclasses import asdict

from flowbook.server.commands.compare_baseline import (
    RerunOverheadMeasurement,
    RerunOverheadResult,
    measure_rerun_overhead,
)


class TestRerunOverheadDataclasses:
    """Test the rerun overhead dataclasses."""

    def test_rerun_overhead_measurement_defaults(self):
        """RerunOverheadMeasurement has correct defaults."""
        m = RerunOverheadMeasurement(
            iteration=0,
            cell_id="a",
            cell_index=0,
            checkpoint_ms=10.0,
            check_ms=7.0,
            total_overhead_ms=17.0,
        )
        assert m.iteration == 0
        assert m.cell_id == "a"
        assert m.cell_index == 0
        assert m.checkpoint_ms == 10.0
        assert m.check_ms == 7.0
        assert m.total_overhead_ms == 17.0
        assert m.checkpoint_by_var == {}
        assert m.checkpoint_var_costs == {}

    def test_rerun_overhead_result_defaults(self):
        """RerunOverheadResult has correct defaults."""
        r = RerunOverheadResult(
            rerun_n=3,
            quartile_indices=[0, 2, 4],
        )
        assert r.rerun_n == 3
        assert r.quartile_indices == [0, 2, 4]
        assert r.measurements == []

    def test_rerun_overhead_result_with_measurements(self):
        """RerunOverheadResult stores measurements correctly."""
        m1 = RerunOverheadMeasurement(
            iteration=0, cell_id="a", cell_index=0,
            checkpoint_ms=10.0, check_ms=7.0, total_overhead_ms=17.0,
        )
        m2 = RerunOverheadMeasurement(
            iteration=1, cell_id="a", cell_index=0,
            checkpoint_ms=12.0, check_ms=7.0, total_overhead_ms=19.0,
        )
        r = RerunOverheadResult(
            rerun_n=2,
            quartile_indices=[0],
            measurements=[m1, m2],
        )
        assert len(r.measurements) == 2
        assert r.measurements[0].checkpoint_ms == 10.0
        assert r.measurements[1].checkpoint_ms == 12.0


class TestQuartileIndexCalculation:
    """Test quartile index calculation logic."""

    def test_quartile_indices_single_cell(self):
        """With 1 cell, quartile index is [0]."""
        # Mock kernel client
        mock_client = MagicMock()
        code_cells = [{"id": "a"}]

        result = measure_rerun_overhead(mock_client, code_cells, rerun_n=0)
        # With rerun_n=0, should return empty result but with correct quartile_indices
        assert result.quartile_indices == [0]
        assert result.measurements == []

    def test_quartile_indices_empty(self):
        """With 0 cells, quartile indices is []."""
        mock_client = MagicMock()
        code_cells = []

        result = measure_rerun_overhead(mock_client, code_cells, rerun_n=1)
        assert result.quartile_indices == []
        assert result.measurements == []

    def test_quartile_indices_five_cells(self):
        """With 5 cells (0,1,2,3,4), quartile indices are [0,1,2,3,4]."""
        mock_client = MagicMock()
        code_cells = [{"id": f"cell_{i}"} for i in range(5)]

        result = measure_rerun_overhead(mock_client, code_cells, rerun_n=0)
        # K=5, (K-1)=4
        # 0, 4//4=1, 4//2=2, 3*4//4=3, 4
        assert result.quartile_indices == [0, 1, 2, 3, 4]

    def test_quartile_indices_ten_cells(self):
        """With 10 cells, quartile indices are [0, 2, 4, 6, 9]."""
        mock_client = MagicMock()
        code_cells = [{"id": f"cell_{i}"} for i in range(10)]

        result = measure_rerun_overhead(mock_client, code_cells, rerun_n=0)
        # K=10, (K-1)=9
        # 0, 9//4=2, 9//2=4, 3*9//4=6, 9
        assert result.quartile_indices == [0, 2, 4, 6, 9]

    def test_quartile_indices_two_cells(self):
        """With 2 cells, quartile indices are [0, 1]."""
        mock_client = MagicMock()
        code_cells = [{"id": "a"}, {"id": "b"}]

        result = measure_rerun_overhead(mock_client, code_cells, rerun_n=0)
        # K=2, (K-1)=1
        # 0, 1//4=0, 1//2=0, 3*1//4=0, 1 -> unique: {0, 1}
        assert result.quartile_indices == [0, 1]


class TestMeasureRerunOverheadFunction:
    """Test the measure_rerun_overhead function behavior."""

    def test_no_measurements_when_rerun_n_zero(self):
        """No measurements when rerun_n is 0."""
        mock_client = MagicMock()
        code_cells = [{"id": "a"}, {"id": "b"}, {"id": "c"}]

        result = measure_rerun_overhead(mock_client, code_cells, rerun_n=0)
        assert result.rerun_n == 0
        assert result.measurements == []

    def test_measurement_count_matches_iterations_times_quartiles(self):
        """Number of measurements = rerun_n * len(quartile_indices)."""
        mock_client = MagicMock()

        # Setup mock to return overhead data
        def mock_get_iopub_msg(timeout=1.0):
            return {
                'parent_header': {'msg_id': mock_client.execute.return_value},
                'header': {'msg_type': 'display_data'},
                'content': {
                    'metadata': {
                        'flowbook': {
                            'rerun_overhead': {
                                'cell_id': 'test',
                                'checkpoint_ms': 1.0,
                                'check_ms': 0.7,
                                'total_overhead_ms': 1.7,
                                'checkpoint_by_var': {},
                                'checkpoint_var_costs': {},
                            }
                        }
                    }
                },
            }

        mock_client.execute.return_value = "msg_1"
        mock_client.get_iopub_msg.side_effect = mock_get_iopub_msg

        code_cells = [{"id": f"cell_{i}"} for i in range(5)]
        result = measure_rerun_overhead(mock_client, code_cells, rerun_n=2, timeout=1.0, mode="simulated")

        # 5 cells -> 5 quartile indices [0,1,2,3,4]
        # 2 iterations * 5 quartiles = 10 measurements
        expected_count = 2 * 5
        assert len(result.measurements) == expected_count


class TestRealRerunMode:
    """--rerun-mode=real re-executes the cells and classifies each rerun."""

    def test_classify(self):
        from flowbook.server.commands.compare_baseline import _classify_rerun

        ok = {"state_duration_ms": 1.0, "check_duration_ms": 1.0, "error": None,
              "predicate_violations": [], "changed_locs": []}
        assert _classify_rerun(ok) == "unchanged"
        assert _classify_rerun({**ok, "changed_locs": [{"type": "var", "name": "x"}]}) == "state_changing"
        assert _classify_rerun({**ok, "predicate_violations": [{"predicate": "no_read_and_write"}],
                                "changed_locs": [{"type": "var", "name": "x"}]}) == "violating"
        assert _classify_rerun({**ok, "error": "Traceback"}) == "error"
        assert _classify_rerun({**ok, "state_duration_ms": None, "error": "Timeout"}) == "error"

    def test_error_outcome_records_exception(self):
        from flowbook.server.commands.compare_baseline import _measure_real_reruns

        tb = ("\x1b[0;31m---------------------------------------------------------------\x1b[0m\n"
              "\x1b[0;31mValueError\x1b[0m: columns overlap but no suffix specified\n")
        timings = [
            {"state_duration_ms": None, "check_duration_ms": None, "code_duration_ms": 0.0,
             "error": tb, "predicate_violations": []},
            {"state_duration_ms": 2.0, "check_duration_ms": 1.0, "code_duration_ms": 1.0,
             "error": None, "predicate_violations": [], "changed_locs": []},
        ]
        result = RerunOverheadResult(rerun_n=1, quartile_indices=[0, 1], mode="real")
        cells = [{"id": "a", "source": "df = df.join(f)"}, {"id": "b", "source": "print(df)"}]
        with patch("flowbook.server.commands.compare_baseline.execute_cell_flowbook",
                   side_effect=timings):
            _measure_real_reruns(MagicMock(), cells, [0, 1], 1, 60.0, result)
        err, ok = result.measurements
        assert err.outcome == "error"
        assert err.error == "ValueError: columns overlap but no suffix specified"
        assert ok.outcome == "unchanged" and ok.error is None

    def test_unknown_mode_rejected(self):
        import pytest

        with pytest.raises(ValueError):
            measure_rerun_overhead(MagicMock(), [{"id": "a"}], rerun_n=1, mode="bogus")

    def test_extraction_and_summary(self):
        from flowbook.cli.compare_overhead import extract_rerun_overhead_data, rerun_outcome_summary

        raw = [{"rerun_overhead": {"mode": "real", "measurements": [
            {"total_overhead_ms": 10.0, "checkpoint_ms": 6.0, "check_ms": 4.0, "mode": "real", "outcome": "unchanged"},
            {"total_overhead_ms": 30.0, "checkpoint_ms": 20.0, "check_ms": 10.0, "mode": "real", "outcome": "violating"},
            {"total_overhead_ms": 0.0, "checkpoint_ms": 0.0, "check_ms": 0.0, "mode": "real", "outcome": "empty"},
            {"total_overhead_ms": 0.0, "checkpoint_ms": 0.0, "check_ms": 0.0, "mode": "real", "outcome": "error"},
            {"total_overhead_ms": 0.0, "checkpoint_ms": 0.0, "check_ms": 0.0, "mode": "real", "outcome": "error"},
        ]}}, {"rerun_overhead": {"measurements": [   # old files: no mode/outcome
            {"total_overhead_ms": 5.0, "checkpoint_ms": 3.0, "check_ms": 2.0},
        ]}}]
        data = extract_rerun_overhead_data(raw)
        assert data.total_overhead_ms == [10.0, 30.0, 5.0]
        assert data.outcomes == ["unchanged", "violating", "simulated"]
        assert data.modes == ["real", "real", "simulated"]
        assert data.excluded == {"empty": 1, "error": 2}
        summary = rerun_outcome_summary(data)
        assert summary["all"]["n"] == 3 and summary["violating"]["max"] == 30.0

    def test_real_reruns_on_kernel(self):
        """End to end: rerun cells on a real flowbook_kernel."""
        from flowbook.server.commands.compare_baseline import run_flowbook_timing

        nb = {"cells": [
            {"cell_type": "code", "id": "a", "source": "x = list(range(5000))"},
            {"cell_type": "code", "id": "b", "source": "print(len(x))"},
            {"cell_type": "code", "id": "c", "source": "acc = []"},
            {"cell_type": "code", "id": "d", "source": "acc.append(1)"},
        ]}
        _, rerun = run_flowbook_timing(nb, cell_timeout=120, rerun_n=2, rerun_mode="real")
        assert rerun.mode == "real"
        assert len(rerun.measurements) == 2 * 4
        by_cell = {}
        for m in rerun.measurements:
            assert m.mode == "real"
            assert m.outcome in {"unchanged", "state_changing", "violating"}
            assert m.total_overhead_ms == m.checkpoint_ms + m.check_ms > 0
            by_cell.setdefault(m.cell_id, set()).add(m.outcome)
        assert by_cell["b"] == {"unchanged"}
        assert by_cell["d"] == {"violating"}          # reads and writes acc
