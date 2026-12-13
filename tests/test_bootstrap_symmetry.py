from __future__ import annotations

import random
from statistics import median, quantiles

import pytest

from mblab import stats
from mblab.analysis import analyze
from mblab.plan import generate_plan
from mblab.report import render_report
from mblab.study import Study

from .conftest import FIXED_NOW, make_record


@pytest.mark.parametrize("budget", [13, 262_144])
def test_median_difference_matches_independent_draws_in_both_directions(monkeypatch, budget):
    # The canonical samples have different lengths. Draw all of the first sample's
    # medians, then the second's, using Python's independent sampling implementation.
    a, b = [2, 3, 6, 7, 9], [4, 5, 5, 10, 11, 12]
    rng = random.Random(145)
    draws = 73
    left = [median(rng.choices(a, k=len(a))) for _ in range(draws)]
    right = [median(rng.choices(b, k=len(b))) for _ in range(draws)]
    limits = quantiles([x - y for x, y in zip(left, right, strict=True)], n=40, method="inclusive")

    monkeypatch.setattr(stats, "_BOOTSTRAP_ELEMENTS", budget)
    first = stats.bootstrap_median_diff(a, b, resamples=draws, seed=145)
    assert first is not None
    assert (first.estimate, first.low, first.high) == pytest.approx(
        (median(a) - median(b), limits[0], limits[-1])
    )
    rng.shuffle(a)
    rng.shuffle(b)
    assert stats.bootstrap_median_diff(a, b, resamples=draws, seed=145) == first
    assert stats.bootstrap_median_diff(b, a, resamples=draws, seed=145) == stats.Interval(
        -first.estimate, -first.high, -first.low
    )


def test_identical_samples_retain_uncertainty_from_both_bootstrap_tails():
    sample = [1, 2, 3, 4, 5, 6, 7]
    # Independent draws have percentile limits of -3 and +2 for this seed.
    forward = stats.bootstrap_median_diff(sample, sample[::-1], seed=1, resamples=37)
    assert forward == stats.Interval(0.0, -3.0, 3.0)
    assert stats.bootstrap_median_diff(sample[::-1], sample, seed=1, resamples=37) == forward


def test_opposite_overrides_and_pairwise_report_use_the_same_reference_interval(
    tmp_path, definition
):
    definition.demo = True
    plan = generate_plan(definition, seed=20261119, now=FIXED_NOW)
    records = []
    for condition in "ABCD":
        times = [20, 20, 20, 10, 20, 10, 20, 20] if condition == "B" else [10] * 8
        runs = [run for run in plan.runs if run.condition_id == condition][:8]
        records.extend(
            make_record(
                definition, plan, run.run_id, latency_seconds=seconds, data_origin="synthetic"
            )
            for run, seconds in zip(runs, times, strict=True)
        )
    study = Study(tmp_path, definition, plan, records, [])
    result = analyze(study)
    data = result.to_dict()
    pair = next(
        row
        for row in data["comparisons"]
        if (row["metric"], row["condition_a"], row["condition_b"]) == ("latency_median", "A", "B")
    )
    assert pair["status"] == "no_clear_difference"
    metrics = {
        item["condition_id"]: m
        for item in data["override_assessments"]
        for m in item["metrics"]
        if m["metric"] == "median response time"
    }
    assert metrics["C"]["references_difference"] == {
        "estimate": -pair["difference"],
        "low": -pair["high"],
        "high": -pair["low"],
    }
    assert metrics["D"]["references_difference"] == {
        "estimate": pair["difference"],
        "low": pair["low"],
        "high": pair["high"],
    }
    assert {m["verdict"] for m in metrics.values()} == {"references_not_distinguishable"}
    report = render_report(result, study, now=FIXED_NOW)
    assert (
        sum(
            line.startswith("| median response time |")
            and line.endswith("| references not distinguishable |")
            for line in report.splitlines()
        )
        == 2
    )
