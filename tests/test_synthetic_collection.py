from __future__ import annotations

import pytest
from typer.testing import CliRunner

from mblab.api_runner import check_api_study, held_runs, next_to_send
from mblab.cli import app
from mblab.exchange import merge_records
from mblab.plan import generate_plan
from mblab.study import Study, StudyError, parse_definition, save_plan, template_text

from .conftest import FIXED_NOW, make_record, write_records


def _register(root, definition, *, clear_demo=False):
    plan = generate_plan(definition, now=FIXED_NOW)
    save_plan(plan, root / "plan.json")
    if clear_demo:
        definition.demo = False
    (root / "experiment.yaml").write_text(definition.model_dump_json(), encoding="utf-8")
    return Study.load(root)


def _synthetic_study(root, definition, source):
    definition.demo = source != "synthetic record"
    study = _register(root, definition, clear_demo=source == "removed flag")
    if source != "synthetic record":
        return study
    plan = study.require_plan()
    fields = {}
    if definition.execution_method == "official_api":
        fields = {
            "latency_method": "client_timer",
            "confounders": {},
            "api_reported": {"input_tokens": 10},
        }
    record = make_record(definition, plan, plan.runs[0].run_id, data_origin="synthetic", **fields)
    write_records(root, [record])
    return Study.load(root)


@pytest.mark.parametrize("source", ["demo", "removed flag", "synthetic record"])
def test_record_refuses_synthetic_studies_before_entry(tmp_path, definition, source):
    study = _synthetic_study(tmp_path, definition, source)
    result = CliRunner().invoke(app, ["record", "-s", str(tmp_path), "--no-copy-prompt"])
    assert result.exit_code == 2, result.output
    assert "synthetic" in result.output.lower()
    assert Study.load(tmp_path).records == study.records


@pytest.mark.parametrize("source", ["demo", "removed flag", "synthetic record"])
def test_api_preflight_and_preview_reject_synthetic_studies(tmp_path, source):
    definition = parse_definition(template_text("openai-reasoning-effort"))
    study = _synthetic_study(tmp_path, definition, source)

    with pytest.raises(StudyError, match=r"(?i)synthetic"):
        check_api_study(study)
    with pytest.raises(StudyError, match=r"(?i)synthetic"):
        next_to_send(study, held_runs(study))
    result = CliRunner().invoke(app, ["run-api", "-s", str(tmp_path), "--dry-run"])
    assert result.exit_code == 2, result.output
    assert "synthetic" in result.output.lower()
    assert Study.load(tmp_path).records == study.records


def test_observed_api_pilot_can_still_preview(tmp_path):
    definition = parse_definition(template_text("openai-reasoning-effort"))
    definition.pilot = True
    study = _register(tmp_path, definition)
    assert check_api_study(study) == study.plan
    result = CliRunner().invoke(app, ["run-api", "-s", str(tmp_path), "--dry-run", "--limit", "1"])
    assert result.exit_code == 0, result.output
    assert not study.records_path.exists()


def test_working_demo_flag_cannot_turn_observed_registration_into_a_demo(
    study_dir, definition, plan
):
    record = make_record(definition, plan, plan.runs[0].run_id)
    source = study_dir / "observed.jsonl"
    source.write_text(record.model_dump_json() + "\n")
    definition.demo = True
    (study_dir / "experiment.yaml").write_text(definition.model_dump_json())
    study = Study.load(study_dir)
    for options in (["--dry-run"], []):
        result = CliRunner().invoke(app, ["import", str(source), "-s", str(study_dir), *options])
        assert result.exit_code == 2 and "demo" in result.output
        with pytest.raises(StudyError, match="demo"):
            merge_records(study, [record], replace=False, dry_run=bool(options))
        assert not study.records_path.exists()


def test_repair_checks_final_origins_without_blocking_replacement(study_dir, definition, plan):
    original, extra = [make_record(definition, plan, run.run_id) for run in plan.runs[:2]]
    stale = Study.load(study_dir)
    write_records(study_dir, [original.model_copy(update={"data_origin": "synthetic"})])
    before = stale.records_path.read_bytes()
    with pytest.raises(StudyError, match="synthetic"):
        merge_records(stale, [extra], replace=False, dry_run=False)
    assert stale.records_path.read_bytes() == before
    merge_records(stale, [original, extra], replace=True, dry_run=False)
    assert Study.load(study_dir).records == [original, extra]


@pytest.mark.parametrize("demo", [False, True])
def test_direct_merge_protects_origin_and_allows_matching_restores(tmp_path, definition, demo):
    definition.demo = demo
    study = _register(tmp_path, definition)
    plan = study.require_plan()
    origin = "synthetic" if demo else "observed"
    record = make_record(definition, plan, plan.runs[0].run_id, data_origin=origin)
    merge_records(study, [record], replace=False, dry_run=False)
    before = study.records_path.read_bytes()

    wrong = record.model_copy(update={"data_origin": "observed" if demo else "synthetic"})
    for dry_run in (True, False):
        with pytest.raises(StudyError, match=r"(?i)synthetic"):
            merge_records(study, [wrong], replace=True, dry_run=dry_run)
        assert study.records_path.read_bytes() == before
        assert not (tmp_path / "records.jsonl.bak").exists()

    restored = record.model_copy(update={"notes": "corrected"})
    merge_records(study, [restored], replace=True, dry_run=False)
    assert Study.load(tmp_path).records == [restored]
