from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.study import Study, write_lock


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

    preflight = runner.invoke(app, ["tasks", "validate", str(pack)])
    assert preflight.exit_code == 2, preflight.output
    assert "incompatible with the study definition" in preflight.output
    assert "Incorrect answer" not in preflight.output
    assert not target.exists()


@pytest.mark.parametrize(
    "template", ["chatgpt-model-selection-override", "openai-reasoning-effort"]
)
def test_validate_selected_tasks_without_writing_study(
    study_dir: Path, tmp_path: Path, template: str
) -> None:
    runner = CliRunner()
    selected = runner.invoke(
        app,
        ["tasks", "export", "-s", str(study_dir), "--task", "T3", "--task", "T1", "--task", "T3"],
    )
    assert selected.exit_code == 0, selected.output
    assert [task["id"] for task in json.loads(selected.stdout)["tasks"]] == ["T1", "T3"]
    pack = tmp_path / "pack.json"
    pack.write_text(selected.stdout, encoding="utf-8")
    before = set(tmp_path.iterdir())
    checked = runner.invoke(app, ["tasks", "validate", str(pack), "--template", template])
    assert checked.exit_code == 0, checked.output
    assert checked.stdout == f"Valid task pack: 2 task(s) for {template}.\n"
    assert pack.read_text(encoding="utf-8") == selected.stdout
    assert set(tmp_path.iterdir()) == before

    target = tmp_path / "new"
    created = runner.invoke(
        app, ["init", str(target), "--template", template, "--task-pack", str(pack)]
    )
    assert created.exit_code == 0, created.output
    assert [task.id for task in Study.load(target).definition.tasks] == ["T1", "T3"]


def test_unknown_selection_prints_no_partial_pack(study_dir: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mblab",
            "tasks",
            "export",
            "-s",
            str(study_dir),
            "--task",
            "T1",
            "--task",
            "typo",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "Unknown task ID(s): 'typo'" in result.stderr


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


def test_pack_cannot_be_its_own_output(study_dir: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    exported = runner.invoke(app, ["tasks", "export", "-s", str(study_dir)])
    assert exported.exit_code == 0, exported.output
    target = tmp_path / "copy"
    target.mkdir()
    pack = target / "experiment.yaml"
    pack.write_text(exported.output, encoding="utf-8")
    before = pack.read_bytes()
    result = runner.invoke(app, ["init", str(target), "--task-pack", str(pack), "--force"])
    assert result.exit_code == 2, result.output
    assert "must be separate files" in result.output
    assert pack.read_bytes() == before


def test_plan_reads_updated_tasks_after_entering_write_lock(monkeypatch, tmp_path: Path) -> None:
    runner = CliRunner()
    target = tmp_path / "new"
    initialized = runner.invoke(app, ["init", str(target)])
    assert initialized.exit_code == 0, initialized.output
    definition = target / "experiment.yaml"
    updated = yaml.safe_load(definition.read_text(encoding="utf-8"))
    updated["tasks"] = [dict(updated["tasks"][0], id="Imported")]

    @contextmanager
    def update_before_lock(root: Path, purpose: str):
        # Simulate the initializer winning the lock immediately before the planner.
        with write_lock(root, "init"):
            definition.write_text(yaml.safe_dump(updated), encoding="utf-8")
        with write_lock(root, purpose):
            yield

    monkeypatch.setattr("mblab.cli.write_lock", update_before_lock)
    planned = runner.invoke(app, ["plan", "-s", str(target)])
    assert planned.exit_code == 0, planned.output
    study = Study.load(target)
    assert study.definition.sha256() == study.require_plan().definition_sha256
    assert {r.task_id for r in study.require_plan().runs} == {"Imported"}
