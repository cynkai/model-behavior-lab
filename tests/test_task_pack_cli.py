from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from mblab.cli import app
from mblab.study import Study


def test_exported_tasks_replace_template_tasks_without_reading_run_data(
    manual_study: Path, tmp_path: Path
) -> None:
    runner = CliRunner()
    # Export depends on the definition alone.
    (manual_study / "records.jsonl").write_text("damaged private records\n", encoding="utf-8")
    exported = runner.invoke(app, ["tasks", "export", "-s", str(manual_study)])
    assert exported.exit_code == 0, exported.output
    data = json.loads(exported.output)
    assert set(data) == {"schema_version", "tasks"}
    assert data["tasks"][-1]["id"] == "T7"
    assert "damaged private records" not in exported.output
    pack = tmp_path / "pack.json"
    pack.write_text(exported.output, encoding="utf-8")
    target = tmp_path / "new"
    created = runner.invoke(
        app,
        ["init", str(target), "--template", "openai-reasoning-effort", "--task-pack", str(pack)],
    )
    assert created.exit_code == 0, created.output
    new_study = Study.load(target)
    assert new_study.definition.execution_method == "official_api"
    assert [t.model_dump(mode="json") for t in new_study.definition.tasks] == data["tasks"]
    assert not new_study.records_path.exists()
    assert runner.invoke(app, ["plan", "-s", str(target)]).exit_code == 0
    assert "T7" in {run.task_id for run in Study.load(target).require_plan().runs}


def test_task_pack_rejects_invalid_answers_before_creating_study(
    study_dir: Path, tmp_path: Path
) -> None:
    runner = CliRunner()
    exported = runner.invoke(app, ["tasks", "export", "-s", str(study_dir)])
    assert exported.exit_code == 0
    data = json.loads(exported.output)
    data["tasks"][0]["reference_answer"] = "Incorrect answer"
    pack = tmp_path / "bad.json"
    pack.write_text(json.dumps(data), encoding="utf-8")
    target = tmp_path / "new"
    result = runner.invoke(app, ["init", str(target), "--task-pack", str(pack)])
    assert result.exit_code == 2, result.output
    assert not target.exists()


def test_task_pack_cannot_override_a_planned_study(study_dir: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    exported = runner.invoke(app, ["tasks", "export", "-s", str(study_dir)])
    assert exported.exit_code == 0
    pack = tmp_path / "pack.json"
    pack.write_text(exported.output, encoding="utf-8")
    before = {p.name: p.read_bytes() for p in study_dir.iterdir()}
    result = runner.invoke(app, ["init", str(study_dir), "--task-pack", str(pack), "--force"])
    assert result.exit_code == 2, result.output
    assert "fresh or unplanned" in result.output
    assert {p.name: p.read_bytes() for p in study_dir.iterdir()} == before
