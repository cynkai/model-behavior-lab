from __future__ import annotations

import csv
import json

import pytest
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.plan import generate_plan
from mblab.report import render_report
from mblab.study import Study, save_plan

from .conftest import FIXED_NOW, make_record, write_records


@pytest.mark.parametrize("pilot,demo", [(True, False), (False, True), (True, True)])
def test_clearing_working_flags_keeps_registration_in_analysis_and_exports(
    study_dir, definition, pilot, demo
):
    # The working YAML has both flags off. Only the plan retains their original values.
    definition.pilot, definition.demo = pilot, demo
    plan = generate_plan(definition, now=FIXED_NOW)
    save_plan(plan, study_dir / "plan.json")
    origin = "synthetic" if demo else "observed"
    record = make_record(definition, plan, plan.runs[0].run_id, data_origin=origin)
    write_records(study_dir, [record])
    study = Study.load(study_dir)
    analysis = analyze(study)
    data = analysis.to_dict()
    assert data["pilot"] is pilot and data["synthetic_data"] is demo
    assert "mixed_data_origin" not in {i.code for i in analysis.validation.errors}
    report = render_report(analysis, study, now=FIXED_NOW)
    assert ("PILOT DATA" in report) == pilot
    assert ("SYNTHETIC DEMO DATA" in report) == demo
    if demo:
        assert "observed in a pilot" not in report and "real observations collected" not in report
        sources = [c.source for c in analysis.claims if c.category == "observation"]
        assert sources and all("synthetic" in s for s in sources)

    for fmt in ("csv", "json"):
        path = study_dir / f"results.{fmt}"
        result = CliRunner().invoke(
            app, ["export", "-s", str(study_dir), "--format", fmt, "--out", str(path)]
        )
        assert result.exit_code == 0, result.output
        assert ("PILOT DATA" in result.output) == pilot
        assert ("SYNTHETIC DEMO DATA" in result.output) == demo
        if fmt == "csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                (row,) = csv.DictReader(handle)
            assert row["pilot"] == str(pilot) and row["synthetic_data"] == str(demo)
        else:
            (row,) = json.loads(path.read_bytes())
            assert row["pilot"] is pilot and row["synthetic_data"] is demo
        assert row["data_origin"] == origin
        assert "recorded_by" not in row


def test_empty_registered_demo_warns_even_without_synthetic_rows(study_dir, definition):
    definition.demo = True
    save_plan(generate_plan(definition, now=FIXED_NOW), study_dir / "plan.json")
    for command in (["status"], ["analyze"], ["grade", "agreement"], ["export"]):
        result = CliRunner().invoke(app, [*command, "-s", str(study_dir)])
        assert result.exit_code == 0, result.output
        assert "SYNTHETIC DEMO DATA" in result.output


def test_environment_keeps_only_placed_recorders_including_protocol_exclusions(study_dir):
    study = Study.load(study_dir)
    definition, plan = study.definition, study.require_plan()
    valid, excluded, foreign, duplicate = [
        make_record(definition, plan, run.run_id, recorded_by=name)
        for run, name in zip(plan.runs[:4], ("Alice", "Bob", "Hidden1", "Hidden2"), strict=True)
    ]
    excluded.protocol_deviation = "interruption"
    foreign.run_id = "unknown"
    study.records = [valid, excluded, foreign, duplicate, duplicate]
    analysis = analyze(study)
    assert analysis.environment["recorders"] == ["Alice", "Bob"]
    report = render_report(analysis, study, now=FIXED_NOW)
    for name in ("Hidden1", "Hidden2"):
        assert name not in report and name not in str(analysis.to_dict())

    original = definition.platform
    definition.platform = "web"
    assert original != definition.platform
    analysis = analyze(study)
    assert analysis.environment["recorded_runs"] == 0
    assert analysis.environment["recorders"] == []
    assert analysis.environment["platform"] == original
    assert f"| Platform | {original} |" in render_report(analysis, study, now=FIXED_NOW)


def test_unverified_snapshot_cannot_invent_flags_or_environment(study_dir):
    study = Study.load(study_dir)
    study.require_plan().definition_snapshot.update(pilot=True, demo=True, service="unverified")
    result = analyze(study)
    assert result.plan_corrupt
    assert not result.pilot and not result.synthetic
    assert result.environment["service"] == study.definition.service
