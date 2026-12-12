from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.stats import Interval
from mblab.study import Study

from .test_analysis import _populate


@pytest.mark.parametrize("state", ["unavailable", "estimate_only", "bounded"])
def test_cli_exports_position_in_agreement_with_report(study_dir, definition, plan, state):
    study = _populate(
        study_dir,
        definition,
        plan,
        {"A": state == "unavailable", "B": True, "C": True, "D": False},
        {"A": 5, "B": 100, "C": 50, "D": 5},
        data_origin="synthetic",
    )
    metric_name = "median response time" if state == "bounded" else "accuracy"
    metric = next(
        m
        for o in analyze(study).overrides
        if o.condition_id == "C"
        for m in o.metrics
        if m.metric == metric_name
    )
    output = study_dir / "analysis.json"
    report = study_dir / "report.md"
    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "-s", str(study_dir), "--json", str(output)])
    assert result.exit_code == 0, result.exception
    result = runner.invoke(app, ["report", "-s", str(study_dir), "--out", str(report)])
    assert result.exit_code == 0, result.exception
    raw = output.read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    payload = json.loads(raw)
    exported = next(
        m
        for o in payload["override_assessments"]
        if o["condition_id"] == "C"
        for m in o["metrics"]
        if m["metric"] == metric_name
    )["position"]
    if state == "unavailable":
        assert metric.position is None and exported is None
        display = "—"
    elif state == "estimate_only":
        assert metric.position is not None
        assert math.isnan(metric.position.low) and math.isnan(metric.position.high)
        assert exported == {"estimate": 1.0, "low": None, "high": None}
        display = "1.00 (no interval)"
    else:
        assert metric.position is not None
        iv = metric.position
        assert exported == {"estimate": iv.estimate, "low": iv.low, "high": iv.high}
        assert all(math.isfinite(value) for value in exported.values())
        display = f"{iv.estimate:.2f} [{iv.low:.2f}, {iv.high:.2f}]"
    rows = [
        line for line in report.read_text().splitlines() if line.startswith(f"| {metric_name} |")
    ]
    assert rows and rows[0].split("|")[7].strip() == display


@pytest.mark.parametrize("field", ["references_diff", "vs_default", "vs_override", "position"])
def test_assessment_intervals_encode_nonfinite_values_as_null(study_dir, definition, plan, field):
    study = _populate(study_dir, definition, plan, {"A": False, "B": True, "C": True, "D": False})
    analysis = analyze(Study.load(study.root))
    metric = analysis.overrides[0].metrics[0]
    analysis.overrides[0].metrics[0] = replace(
        metric, **{field: Interval(math.inf, math.nan, -math.inf)}
    )
    payload = analysis.to_dict()
    json.dumps(payload, allow_nan=False)
    key = {
        "references_diff": "references_difference",
        "vs_default": "vs_default_reference",
        "vs_override": "vs_per_message_reference",
        "position": "position",
    }[field]
    assert payload["override_assessments"][0]["metrics"][0][key] == {
        "estimate": None,
        "low": None,
        "high": None,
    }
