"""Collection order needs a valid registered sequence and visible exceptions."""

from __future__ import annotations

from datetime import timedelta
from math import nextafter

import pytest

from mblab.analysis import analyze
from mblab.formatting import counted_rate, pct, pct_ci
from mblab.report import render_report
from mblab.study import Study
from mblab.validate import order_adherence

from .conftest import FIXED_NOW, make_record


@pytest.mark.parametrize("damage", ["sequence", "snapshot", "truncated"])
def test_invalid_registration_cannot_support_order_claims(study_dir, definition, plan, damage):
    records = [
        make_record(definition, plan, run.run_id, timestamp=FIXED_NOW - timedelta(minutes=i))
        for i, run in enumerate(plan.runs[:3])
    ]
    if damage == "sequence":
        plan.runs[0].sequence = plan.runs[1].sequence
    elif damage == "snapshot":
        plan.definition_snapshot["title"] += " changed"
    else:
        plan.runs.pop()

    for rows in (records, records[::-1]):
        study = Study(study_dir, definition, plan, rows, [])
        assert order_adherence(study) is None
        result = analyze(study)
        assert result.plan_corrupt
        assert result.to_dict()["order_adherence"] is None
        assert not any(issue.code == "order_deviation" for issue in result.validation.issues)
        report = render_report(result, study)
        assert "plan_corrupt" in report
        assert "followed the planned" not in report


@pytest.mark.parametrize(("reverse", "label"), [(False, "99.96%"), (True, "0.04%")])
def test_one_exception_is_visible_in_order_summary_and_limitation(
    study_dir, definition, plan, reverse, label
):
    minutes = list(range(len(plan.runs)))
    minutes[0], minutes[1] = minutes[1], minutes[0]
    if reverse:
        minutes.reverse()
    records = [
        make_record(definition, plan, run.run_id, timestamp=FIXED_NOW + timedelta(minutes=i))
        for run, i in zip(plan.runs, minutes, strict=True)
    ]
    study = Study(study_dir, definition, plan, records, [])
    result = analyze(study)
    concordant = 1 if reverse else 2555
    assert result.to_dict()["order_adherence"] == {
        "discordant": 2556 - concordant,
        "pairs": 2556,
        "share": concordant / 2556,
    }
    (issue,) = [issue for issue in result.validation.issues if issue.code == "order_deviation"]
    assert f"followed for {label} of run pairs" in issue.message
    assert issue.severity == ("warning" if reverse else "info")
    report = render_report(result, study)
    assert f"{label} followed the planned order" in report
    assert f"followed the planned random order for {label}" in report


def test_rates_and_intervals_reserve_endpoints_for_exact_values():
    assert pct(0) == "0%" and pct(1) == "100%"
    assert pct(None) == pct(float("nan")) == "—"
    assert counted_rate(200, 201, 200 / 201) == "200/201 (99.5%)"
    assert pct_ci(1 / 201, 200 / 201) == "0.5–99.5%"
    assert pct(nextafter(0, 1)) != "0%"
    assert pct(nextafter(1, 0)) != "100%"


def test_benchmark_shares_retain_tenths_and_distinguish_extreme_values():
    from mblab.benchmark import _share

    assert _share(1, 3) == "33.3%"
    assert _share(1, 2556) == "0.04%"
    assert _share(2555, 2556) == "99.96%"
    assert _share(2556, 2556) == "100%"
