from __future__ import annotations

import csv

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import merge_records
from mblab.study import Study, StudyError, save_plan, write_jsonl

from .conftest import make_record


@pytest.mark.parametrize("command", ["next", "record", "template", "import", "dry-run"])
def test_corrupt_manual_plan_stops_collection_before_output(study_dir, definition, plan, command):
    record = make_record(definition, plan, plan.runs[0].run_id)
    incoming = study_dir / "incoming.jsonl"
    write_jsonl(incoming, [record])
    template = study_dir / "sheet.csv"
    template.write_bytes(b"prior sheet")
    save_plan(plan.model_copy(update={"runs": plan.runs[:-1]}), study_dir / "plan.json")
    args = {
        "next": ["next"],
        "record": ["record", "--no-copy-prompt"],
        "template": ["template", "--out", str(template)],
        "import": ["import", str(incoming)],
        "dry-run": ["import", str(incoming), "--dry-run"],
    }[command]

    result = CliRunner().invoke(app, [*args, "-s", str(study_dir)])

    assert result.exit_code == 2, result.output
    assert "registered run matrix" in result.output and "mblab validate" in result.output
    assert template.read_bytes() == b"prior sheet"
    assert not (study_dir / "records.jsonl").exists()
    assert not (study_dir / "exports").exists()


@pytest.mark.parametrize("dry_run", [True, False])
def test_merge_checks_registration_even_for_existing_records(study_dir, definition, plan, dry_run):
    record = make_record(definition, plan, plan.runs[0].run_id)
    path = study_dir / "records.jsonl"
    write_jsonl(path, [record])
    before = path.read_bytes()
    plan.runs[0].block += 1
    save_plan(plan, study_dir / "plan.json")

    with pytest.raises(StudyError, match="registered condition"):
        merge_records(Study.load(study_dir), [record], replace=True, dry_run=dry_run)

    assert path.read_bytes() == before
    assert not (study_dir / "records.jsonl.bak").exists()


def test_status_keeps_progress_without_inviting_collection(study_dir, plan):
    plan.runs.pop()
    save_plan(plan, study_dir / "plan.json")
    result = CliRunner().invoke(app, ["status", "-s", str(study_dir)])
    assert result.exit_code == 0, result.output
    assert "recorded" in result.output.lower() and "mblab validate" in result.output
    assert "Next run:" not in result.output


def test_removed_task_is_reported_before_template_write(study_dir):
    path = study_dir / "experiment.yaml"
    config = yaml.safe_load(path.read_text())
    config["tasks"].pop()
    path.write_text(yaml.safe_dump(config))
    result = CliRunner().invoke(app, ["template", "-s", str(study_dir)])
    assert result.exit_code == 2 and "missing" in result.output, result.output
    assert not (study_dir / "exports" / "entry-template.csv").exists()


def test_custom_order_keeps_registered_prompt_and_warns_about_edits(study_dir, plan):
    path = study_dir / "experiment.yaml"
    config = yaml.safe_load(path.read_text())
    registered = config["tasks"][0]["prompt"]
    config["tasks"][0]["prompt"] += " Please check your work."
    path.write_text(yaml.safe_dump(config))
    for n, run in enumerate(reversed(plan.runs), 1):
        run.run_id = f"custom-{n}"
        run.sequence = n
    save_plan(plan, study_dir / "plan.json")
    target = study_dir / "sheet.csv"
    result = CliRunner().invoke(app, ["template", "-s", str(study_dir), "--out", str(target)])
    assert result.exit_code == 0, result.output
    assert "registered prompts" in result.output
    with target.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["run_id"] for row in rows] == [f"custom-{n}" for n in range(1, len(rows) + 1)]
    assert {row["prompt_text"] for row in rows if row["task_id"] == config["tasks"][0]["id"]} == {
        registered
    }
