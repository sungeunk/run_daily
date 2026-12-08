"""Tests for the viewer's chart y-axis scaling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

DAILY_DIR = Path(__file__).resolve().parent.parent
if str(DAILY_DIR) not in sys.path:
    sys.path.insert(0, str(DAILY_DIR))

pytestmark = pytest.mark.dev_only

# app.py runs Streamlit at import time only under `streamlit run`; importing the
# module itself is safe and gives access to the pure helpers.
from viewer.app import (DEFAULT_Y_SCALE, Y_SCALE_OPTIONS,  # noqa: E402
                        _benchmark_comparison, _benchmark_figure,
                        _newest_first, _stable_y_range)


class TestBenchmarkComparison:
    def test_baseline_is_matched_by_machine_series_and_unit(self):
        frame = pd.DataFrame([
            ["base-a", "A", "llama", "INT4", 32, 128, "2nd", "ms", 10.0],
            ["new-a", "A", "llama", "INT4", 32, 128, "2nd", "ms", 8.0],
            ["new-a", "A", "llama", "INT4", 64, 128, "2nd", "ms", 7.0],
            ["new-b", "B", "llama", "INT4", 32, 128, "2nd", "ms", 5.0],
            ["new-c", "A", "llama", "INT4", 32, 128, "2nd", "s", 1.0],
        ], columns=["run_id", "machine", "model", "precision", "in_token",
                    "out_token", "exec_mode", "unit", "value"])
        result = _benchmark_comparison(frame, ("base-a",))
        matched = result[result["run_id"].eq("new-a") & result["in_token"].eq(32)]
        assert matched.iloc[0]["baseline_value"] == 10.0
        assert matched.iloc[0]["improvement_pct"] == pytest.approx(20.0)
        assert result["baseline_value"].notna().sum() == 2

    def test_throughput_duplicates_and_invalid_baselines(self):
        frame = pd.DataFrame([
            ["base", "A", "model", "FP16", 0, 0, "batch:1", "FPS", 100.0],
            ["new", "A", "model", "FP16", 0, 0, "batch:1", "FPS", 110.0],
            ["new", "A", "model", "FP16", 0, 0, "batch:1", "FPS", 130.0],
            ["base", "A", "other", "FP16", 0, 0, "pipeline", "ms", 0.0],
            ["new", "A", "other", "FP16", 0, 0, "pipeline", "ms", 5.0],
        ], columns=["run_id", "machine", "model", "precision", "in_token",
                    "out_token", "exec_mode", "unit", "value"])
        result = _benchmark_comparison(frame, ("base",))
        current = result[result["run_id"].eq("new") & result["model"].eq("model")]
        assert current.iloc[0]["value"] == 120.0
        assert current.iloc[0]["improvement_pct"] == pytest.approx(20.0)
        assert result[result["model"].eq("other")]["baseline_value"].isna().all()

    def test_empty_input(self):
        assert _benchmark_comparison(pd.DataFrame(), ()).empty


class TestBenchmarkFigure:
    @pytest.mark.parametrize("relative", [False, True])
    def test_reference_line_and_build_metadata(self, relative: bool):
        frame = pd.DataFrame({
            "run_id": ["base", "new"], "machine": ["A", "A"],
            "model": ["llama", "llama"], "precision": ["INT4", "INT4"],
            "in_token": [32, 32], "out_token": [128, 128],
            "exec_mode": ["2nd", "2nd"], "unit": ["ms", "ms"],
            "value": [10.0, 8.0], "ov_version": ["release", "nightly"],
            "ts": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        })
        compared = _benchmark_comparison(frame, ("base",))
        figure = _benchmark_figure(compared, relative=relative, y_scale=0.1)
        assert figure.data[0].customdata[1][0] == "nightly"
        if relative:
            assert list(figure.data[0].y) == pytest.approx([0.0, 20.0])
            assert figure.layout.shapes[0].y0 == 0
        else:
            assert list(figure.data[0].y) == [10.0, 8.0]
            assert list(figure.data[1].y) == [10.0, 10.0]
            assert figure.data[1].showlegend is False
            assert figure.data[0].legendgroup == figure.data[1].legendgroup
            assert figure.data[0].line.color == figure.data[1].line.color


def test_benchmark_tab_keeps_selected_models_with_different_token_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.testing.v1 import AppTest
    from viewer import app as viewer_app

    runs = pd.DataFrame({
        "run_id": ["base-a", "new-a", "base-b", "new-b"],
        "machine": ["A", "A", "B", "B"],
        "ts": pd.to_datetime(["2026-01-01", "2026-01-02"] * 2),
        "stamp": ["20260101_0000", "20260102_0000"] * 2,
        "ov_version": ["release", "nightly"] * 2, "ov_build": ["1", "2"] * 2,
        "purpose": ["daily"] * 4,
    })
    rows = []
    for run in runs.itertuples():
        for model, precision, in_token in [
            ("model-a", "INT4", 32), ("model-b", "INT4", 32),
            ("model-c", "FP16", 64),
        ]:
            rows.append({
                "run_id": run.run_id, "ts": run.ts, "ov_version": run.ov_version,
                "model": model, "precision": precision, "in_token": in_token,
                "out_token": 128, "exec_mode": "2nd", "unit": "ms",
                "value": 10.0 if run.machine == "A" else 1000.0,
            })
            monkeypatch.setattr(viewer_app, "cached_machines", lambda *args: ["A", "B"])
            monkeypatch.setattr(viewer_app, "cached_cohort",
                    lambda machine, *args: runs[runs["machine"].eq(machine)])
            monkeypatch.setattr(viewer_app, "cached_runs",
                    lambda machine, *args: runs[runs["machine"].eq(machine)])
    monkeypatch.setattr(viewer_app, "cached_exclusions", lambda *args: pd.DataFrame())
    monkeypatch.setattr(viewer_app, "cached_benchmark_perf", lambda *args: pd.DataFrame(rows))
    app = AppTest.from_string(
        "from viewer.app import _tab_benchmark_trends\n"
        "_tab_benchmark_trends({'v': None, 'y_scale': 0.1})",
    ).run()
    assert not app.exception
    charts = app.get("plotly_chart")
    assert len(charts) == 2
    ranges = sorted(json.loads(chart.proto.spec)["layout"]["yaxis"]["range"]
                    for chart in charts)
    assert ranges[0][1] < ranges[1][0]
    assert all(len(json.loads(chart.proto.spec)["data"]) == 2 for chart in charts)
    app.radio[0].set_value("Models on one machine").run()
    assert not app.exception
    assert set(app.dataframe[0].value["model"]) == {"model-a", "model-b", "model-c"}
    models = next(control for control in app.multiselect if control.label == "Models")
    models.set_value(["model-c"]).run()
    assert not app.exception
    assert set(app.dataframe[0].value["model"]) == {"model-c"}
    assert set(app.dataframe[0].value["precision"]) == {"FP16"}


class TestStableYRange:
    def test_flat_series_gets_minimum_span(self):
        # 998..1003 on a 1000 ms series is scatter, not a regression: the axis
        # must not zoom in until it fills the plot.
        values = pd.Series([998.0, 1003.0, 1000.0, 1001.0])
        low, high = _stable_y_range(values, 0.05)
        assert high - low == pytest.approx(1000.5 * 0.10, rel=1e-6)
        assert low < 998.0 and high > 1003.0

    def test_real_move_expands_beyond_minimum(self):
        values = pd.Series([1000.0, 1400.0])
        low, high = _stable_y_range(values, 0.05)
        # Data span (400) dominates the 10% floor (120).
        assert high - low == pytest.approx(400 * 1.10, rel=1e-6)
        assert low <= 1000.0 and high >= 1400.0

    def test_tighter_scale_gives_smaller_span(self):
        values = pd.Series([1000.0, 1001.0])
        tight = _stable_y_range(values, 0.01)
        wide = _stable_y_range(values, 0.25)
        assert (tight[1] - tight[0]) < (wide[1] - wide[0])

    def test_auto_defers_to_plotly(self):
        assert _stable_y_range(pd.Series([1.0, 2.0]), "auto") is None

    def test_zero_based_starts_at_zero(self):
        low, high = _stable_y_range(pd.Series([10.0, 20.0]), "zero")
        assert low == 0.0
        assert high >= 20.0

    def test_positive_series_never_goes_negative(self):
        low, _ = _stable_y_range(pd.Series([1.0, 1.1]), 0.25)
        assert low >= 0.0

    def test_empty_series_has_no_range(self):
        assert _stable_y_range(pd.Series([], dtype="float64"), 0.05) is None

    def test_all_nan_series_has_no_range(self):
        assert _stable_y_range(pd.Series([None, None], dtype="float64"),
                               0.05) is None


class TestScaleOptions:
    def test_default_is_available(self):
        assert DEFAULT_Y_SCALE in Y_SCALE_OPTIONS

    def test_every_option_produces_a_usable_setting(self):
        values = pd.Series([100.0, 101.0])
        for label, scale in Y_SCALE_OPTIONS.items():
            result = _stable_y_range(values, scale)
            if scale == "auto":
                assert result is None, label
            else:
                assert result is not None and result[1] > result[0], label


class TestNewestFirst:
    def test_orders_by_timestamp_descending(self):
        frame = pd.DataFrame({
            "ts": pd.to_datetime(["2026-01-01", "2026-01-03", "2026-01-02"]),
            "stamp": ["a", "c", "b"],
        })
        assert list(_newest_first(frame)["stamp"]) == ["c", "b", "a"]

    def test_falls_back_to_stamp_when_ts_absent(self):
        frame = pd.DataFrame({"stamp": ["20260101_0100", "20260103_0100",
                                        "20260102_0100"]})
        assert list(_newest_first(frame)["stamp"]) == [
            "20260103_0100", "20260102_0100", "20260101_0100"]

    def test_reverses_when_no_time_column(self):
        frame = pd.DataFrame({"x": [1, 2, 3]})
        assert list(_newest_first(frame)["x"]) == [3, 2, 1]

    def test_empty_frame_is_returned_unchanged(self):
        frame = pd.DataFrame(columns=["ts"])
        assert _newest_first(frame).empty
