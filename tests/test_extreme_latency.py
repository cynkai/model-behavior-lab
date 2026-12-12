from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from mblab import stats
from mblab.cli import app

from .conftest import make_record, write_records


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
