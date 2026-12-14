"""Analysis JSON and user-facing banners share the saved settings comparison."""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.plan import generate_plan
from mblab.report import render_report
from mblab.study import Study, save_plan

from .test_analysis import _populate

DEFAULTS = {"confidence": 0.95, "min_n": 5, "equivalence_fraction": 0.5}


def _edit(root, **changes):
    source = root / "experiment.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["analysis"].update(changes)
    source.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.mark.parametrize(
    "working,flags,changed",
    [
        ({}, [], []),
        ({"min_n": 7}, ["--min-n", "5"], []),
        ({"confidence": 0.9}, ["--confidence", "0.95"], []),
        ({}, ["--confidence", "0.9"], ["confidence"]),
        ({"min_n": 7, "equivalence_fraction": 0.25}, [], ["min_n", "equivalence_fraction"]),
    ],
)
def test_json_separates_the_applied_settings_from_definition_edits(
    study_dir, working, flags, changed
):
    _edit(study_dir, **working)
    output = study_dir / "analysis.json"
    cli = CliRunner().invoke(app, ["analyze", "-s", str(study_dir), "--json", str(output), *flags])
    assert cli.exit_code == 0, cli.output
    payload = json.loads(output.read_bytes())
    registration = payload["analysis_registration"]
    assert registration["status"] == ("changed" if changed else "matched")
    assert registration["registered"] == DEFAULTS
    assert registration["changed_fields"] == changed
    assert registration["definition_matches"] is (not working)
    assert (
        registration["definition_sha256"] == Study.load(study_dir).require_plan().definition_sha256
    )
    assert ("not the pre-registered analysis" in cli.output) == bool(changed)
    report = CliRunner().invoke(app, ["report", "-s", str(study_dir), *flags])
    assert report.exit_code == 0, report.output
    text = (study_dir / "reports/report.md").read_text(encoding="utf-8")
    assert ("NOT THE PRE-REGISTERED ANALYSIS" in text) == bool(changed)


@pytest.mark.parametrize("damage", ["absent", "snapshot", "matrix"])
def test_no_setting_baseline_from_missing_or_corrupt_plan(study_dir, damage):
    study = Study.load(study_dir)
    plan = study.require_plan()
    if damage == "absent":
        study.plan_path.unlink()
    else:
        if damage == "snapshot":
            plan.definition_snapshot["analysis"]["confidence"] = 0.88
        else:
            plan.runs.pop()
        save_plan(plan, study.plan_path)
    study = Study.load(study_dir)
    result = analyze(study)
    registration = result.to_dict()["analysis_registration"]
    assert registration == {
        "status": "unplanned" if damage == "absent" else "invalid_plan",
        "registered": None,
        "changed_fields": None,
        "definition_matches": None,
        "definition_sha256": None,
    }
    assert "confidence 0.95 instead of 0.88" not in render_report(result, study)
    assert not any("instead of 0.88" in lim.text for lim in result.limitations)


def test_saved_defaults_are_a_real_baseline(study_dir):
    study = Study.load(study_dir)
    study.definition.analysis = None
    save_plan(generate_plan(study.definition), study.plan_path)
    _edit(study_dir, min_n=8)
    registration = analyze(Study.load(study_dir)).to_dict()["analysis_registration"]
    assert registration["registered"] == DEFAULTS
    assert registration["changed_fields"] == ["min_n"]


@pytest.mark.parametrize("per_message", [True, False])
def test_explanations_do_not_call_a_changed_margin_registered(
    study_dir, definition, plan, per_message
):
    _populate(
        study_dir,
        definition,
        plan,
        {"A": False, "B": True, "C": per_message, "D": not per_message},
    )
    _edit(study_dir, equivalence_fraction=0.25)
    study = Study.load(study_dir)
    result = analyze(study)
    for output in (json.dumps(result.to_dict(), ensure_ascii=False), render_report(result, study)):
        assert "±25%" in output
        assert "pre-registered equivalence margin" not in output
