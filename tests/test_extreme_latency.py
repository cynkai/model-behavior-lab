from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from statistics import median

import numpy as np
import pytest
from typer.testing import CliRunner

from mblab import stats
from mblab.analysis import AnalysisSettings, analyze
from mblab.cli import app
from mblab.formatting import position_text, seconds
from mblab.study import Study

from .conftest import make_record, write_records


@pytest.mark.parametrize("values", [[0.005, 0.03], [0.0, 5e-324], [5e-324, 1e-323]])
def test_reported_medians_match_the_comparison_statistic(values):
    expected = median(values)
    comparison = stats.bootstrap_median_diff(values, [0.0], resamples=37)
    assert comparison is not None
    assert stats.describe(values)["median"] == comparison.estimate == expected


def test_small_positive_seconds_remain_distinct_from_a_measured_zero():
    assert seconds(-0.0) == seconds(0.0) == "0.0 s"
    assert seconds(0.001) == "0.001 s"
    assert seconds(0.049) == "0.049 s"
    assert float(seconds(5e-324).split()[0]) == 5e-324
    assert seconds(None) == "—"


@pytest.mark.parametrize("value", [1e308, np.finfo(float).max])
@pytest.mark.parametrize("budget", [1, 13, 262144])
def test_large_finite_medians_preserve_difference_and_batch_limits(
    monkeypatch: pytest.MonkeyPatch, value: float, budget: int
) -> None:
    monkeypatch.setattr(stats, "_BOOTSTRAP_ELEMENTS", budget)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        equal = stats.bootstrap_median_diff([value] * 6, [value] * 6, resamples=37)
        positive = stats.bootstrap_median_diff([value] * 6, [0.0] * 6, resamples=37)
        position = stats.bootstrap_position(
            [value] * 6, [0.0] * 6, [value] * 6, statistic="median", resamples=37
        )
    assert equal == stats.Interval(0, 0, 0)
    assert positive == stats.Interval(value, value, value)
    assert position == stats.Interval(1, 1, 1)


def test_percentiles_of_opposing_finite_resamples_do_not_overflow() -> None:
    # Seed 206 draws medians giving differences [-1e308, +1e308].
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        interval = stats.bootstrap_median_diff([0, 1e308], [0, 1e308], resamples=2, seed=206)
    assert interval is not None
    assert interval.estimate == 0
    assert interval.low == pytest.approx(-9.5e307)
    assert interval.high == pytest.approx(9.5e307)


def test_unrepresentable_position_has_no_estimate_or_interval() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert stats.bootstrap_position([1e308], [0], [1e-308], statistic="median") is None
        assert (
            stats.bootstrap_position([1e308] * 2, [1e308] * 2, [1e308] * 2, statistic="median")
            is None
        )
        result = stats.bootstrap_position(
            [1e308] * 2, [0] * 2, [1e-308, 1e308], statistic="median", resamples=37
        )
    assert result is not None and result.estimate == 2
    assert math.isnan(result.low) and math.isnan(result.high)


@pytest.mark.parametrize("condition,default", [(1e-100, 0.0), (0.0, 1e-100)])
def test_position_underflow_cannot_masquerade_as_the_default_reference(condition, default):
    assert stats.bootstrap_position([condition], [default], [1e300], statistic="median") is None


def test_underflow_in_a_draw_withholds_only_the_position_interval():
    def position(minimum):
        return stats.bootstrap_position(
            [minimum, 1e200], [0.0], [1e300], statistic="median", resamples=37
        )

    # Some draws select the smaller measurement twice. A true zero is usable.
    exact = position(0.0)
    assert exact is not None and exact.low == 0.0 and exact.high > 0.0
    lost = position(1e-100)
    assert lost is not None and lost.estimate == exact.estimate == 5e199 / 1e300
    assert math.isnan(lost.low) and math.isnan(lost.high)
    assert position_text(lost) == "5e-101 (no interval)"


def test_position_preserves_representable_subnormals_and_exact_zero():
    for value in (0.0, 5e-324):
        iv = stats.bootstrap_position([value], [0.0], [1.0], statistic="median", resamples=37)
        assert iv == stats.Interval(value, value, value)
    assert position_text(stats.Interval(-0.0, -1e-7, 0.0001)) == "0.00 [-1e-07, 0.0001]"


def test_near_zero_position_display_matches_explanation(study_dir, definition, plan):
    values = {"A": 0.0, "B": 1.0, "C": 1e-7, "D": 0.0}
    records = [
        make_record(definition, plan, run.run_id, latency_seconds=values[run.condition_id])
        for run in plan.runs
    ]
    study = Study(study_dir, definition, plan, records, [])
    result = analyze(study, AnalysisSettings(equivalence_fraction=1e-8, bootstrap_resamples=37))
    assessment = next(item for item in result.overrides if item.condition_id == "C")
    metric = next(m for m in assessment.metrics if m.metric == "median response time")
    assert position_text(metric.position) == "1e-07 [1e-07, 1e-07]"
    assert "at 1e-07 on a scale" in metric.explanation


def test_cli_analysis_keeps_finite_extreme_latency_intervals(
    study_dir: Path, definition, plan
) -> None:
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            latency_seconds=1e308 if run.condition_id in {"A", "D"} else 0,
        )
        for run in plan.runs
    ]
    write_records(study_dir, records)
    output = study_dir / "analysis.json"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = CliRunner().invoke(app, ["analyze", "-s", str(study_dir), "--json", str(output)])
    assert result.exit_code == 0, result.exception
    raw = output.read_text()
    assert "Infinity" not in raw and "NaN" not in raw
    analysis = json.loads(raw)
    comparisons = [row for row in analysis["comparisons"] if row["metric"] == "latency_median"]
    assert len(comparisons) == 6
    for row in comparisons:
        expected = ((row["condition_a"] in {"A", "D"}) - (row["condition_b"] in {"A", "D"})) * 1e308
        assert (row["difference"], row["low"], row["high"]) == (expected,) * 3
        assert row["status"] == ("difference_observed" if expected else "no_clear_difference")


def test_report_displays_the_nonzero_medians_behind_a_small_difference(study_dir, definition, plan):
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            latency_seconds=0.001 if run.condition_id == "A" else 0.002,
        )
        for run in plan.runs
    ]
    write_records(study_dir, records)
    result = CliRunner().invoke(app, ["report", "-s", str(study_dir)])
    assert result.exit_code == 0, result.output
    report = (study_dir / "reports/report.md").read_text(encoding="utf-8")
    assert "0.001 s (n=18)" in report and "0.002 s (n=18)" in report
    assert "−0.001 s [−0.001, −0.001]" in report
