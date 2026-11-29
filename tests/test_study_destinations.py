from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.demo import create_demo_study
from mblab.pilot import create_pilot_study
from mblab.schema import ManualGrade
from mblab.study import LOCK_FILE, Study, StudyError, write_jsonl

from .conftest import FIXED_NOW, make_record, write_records


def _files(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}


def _command(kind: str, source: Path, target: Path) -> list[str]:
    if kind == "pilot":
        return ["pilot", "-s", str(source), "--out", str(target), "--force", "--repetitions", "2"]
    return ["demo", str(target), "--force", "--seed", "42"]


@pytest.mark.parametrize("alias", [False, True])
def test_pilot_cannot_overwrite_its_source(study_dir, tmp_path, alias):
    target = study_dir
    if alias:
        target = tmp_path / "alias"
        target.symlink_to(study_dir, target_is_directory=True)
    before = _files(study_dir)
    result = CliRunner().invoke(app, _command("pilot", study_dir, target))
    assert result.exit_code == 2, result.output
    assert "source" in result.output
    assert _files(study_dir) == before


def test_pilot_in_current_directory_uses_sibling_destination(study_dir, monkeypatch):
    monkeypatch.chdir(study_dir)
    result = CliRunner().invoke(app, ["pilot"])
    assert result.exit_code == 0, result.output
    assert Study.load(study_dir.with_name("study-pilot")).definition.pilot


def test_pilot_directory_cannot_be_a_reserved_source_file(study_dir):
    before = _files(study_dir)
    result = CliRunner().invoke(
        app, _command("pilot", study_dir, study_dir / "records.jsonl" / "p")
    )
    assert result.exit_code == 2, result.output
    assert _files(study_dir) == before and not (study_dir / "records.jsonl").exists()


@pytest.mark.parametrize("kind", ["demo", "pilot"])
def test_force_preserves_ordinary_registered_study(kind, study_dir, manual_study):
    before = _files(manual_study)
    result = CliRunner().invoke(app, _command(kind, study_dir, manual_study))
    assert result.exit_code == 2, result.output
    assert _files(manual_study) == before


def test_force_preserves_study_when_registered_kind_differs_from_definition(study_dir, tmp_path):
    target = tmp_path / "demo"
    create_demo_study(target)
    plan = json.loads((target / "plan.json").read_bytes())
    plan["definition_snapshot"]["demo"] = False
    (target / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    before = _files(target)
    result = CliRunner().invoke(app, _command("demo", study_dir, target))
    assert result.exit_code == 2 and "different study" in result.output
    assert _files(target) == before


def test_incomplete_registration_is_not_overwritten(study_dir, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    orphan = target / "records.jsonl"
    orphan.write_bytes(b"recovered observation")
    before = _files(target)
    result = CliRunner().invoke(app, _command("demo", study_dir, target))
    assert result.exit_code == 2 and "complete plan" in result.output
    assert _files(target) == before


@pytest.mark.parametrize("name", ["records.jsonl", "grades.jsonl", "api-unrecorded.jsonl"])
def test_pilot_force_preserves_collected_or_damaged_data(study_dir, name):
    pilot, target = create_pilot_study(study_dir)
    if name == "records.jsonl":
        plan = pilot.require_plan()
        write_records(target, [make_record(pilot.definition, plan, plan.runs[0].run_id)])
    else:
        (target / name).write_bytes(
            b'{"run_id":"held"}\n' if name.startswith("api") else b"bad\xff"
        )
    before = _files(target)
    result = CliRunner().invoke(app, _command("pilot", study_dir, target))
    assert result.exit_code == 2, result.output
    assert name in result.output
    assert _files(target) == before


@pytest.mark.parametrize("name", ["records.jsonl", "grades.jsonl", "api-unrecorded.jsonl"])
def test_demo_force_preserves_observations_grades_and_held_responses(tmp_path, name):
    target = tmp_path / "demo"
    demo = create_demo_study(target)
    if name == "records.jsonl":
        observed = demo.records[0].model_copy(update={"data_origin": "observed"})
        write_records(target, [*demo.records[1:], observed])
    elif name == "grades.jsonl":
        grade = ManualGrade(
            run_id=demo.records[0].run_id,
            points=1,
            max_points=2,
            grader_id="reviewer",
            blind=True,
            graded_at=FIXED_NOW,
        )
        write_jsonl(target / name, [grade])
    else:
        (target / name).write_bytes(b'{"run_id":"held"}\n')
    before = _files(target)
    result = CliRunner().invoke(app, _command("demo", target, target))
    assert result.exit_code == 2, result.output
    assert name in result.output
    assert _files(target) == before


def test_demo_refresh_preserves_a_record_with_ambiguous_origin(tmp_path):
    target = tmp_path / "demo"
    demo = create_demo_study(target)
    # A decoder keeping the last member would classify this observation as synthetic.
    row = demo.records[0].model_dump_json()
    demo.records_path.write_text('{"data_origin":"observed",' + row[1:] + "\n", encoding="utf-8")
    before = _files(target)

    result = CliRunner().invoke(app, _command("demo", target, target))

    assert result.exit_code == 2 and "records.jsonl:1" in result.output
    assert _files(target) == before


def test_demo_preserves_observations_in_records_backup(tmp_path):
    target = tmp_path / "demo"
    demo = create_demo_study(target)
    observed = demo.records[0].model_copy(update={"data_origin": "observed"})
    write_jsonl(target / "records.jsonl.bak", [observed])
    before = _files(target)
    result = CliRunner().invoke(app, _command("demo", target, target))
    assert result.exit_code == 2 and "records.jsonl.bak" in result.output
    assert _files(target) == before


@pytest.mark.parametrize("kind", ["demo", "pilot"])
def test_force_preserves_unrelated_files_and_refreshes_matching_study(kind, study_dir, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    note = target / "notes.txt"
    note.write_bytes(b"keep me")
    if kind == "demo":
        create_demo_study(target, force=True)
    else:
        create_pilot_study(study_dir, target, force=True)
    before = _files(target)
    result = CliRunner().invoke(app, _command(kind, study_dir, target))
    assert result.exit_code == 0, result.output
    updated = Study.load(target)
    if kind == "demo":
        assert updated.records and all(r.data_origin == "synthetic" for r in updated.records)
        assert before["records.jsonl"] != updated.records_path.read_bytes()
    else:
        assert updated.definition.repetitions == 2 and len(updated.require_plan().runs) == 48
    assert note.read_bytes() == b"keep me"


@pytest.mark.parametrize("kind", ["demo", "pilot"])
@pytest.mark.parametrize("dangling", [False, True])
def test_generation_refuses_symlinked_study_files(kind, dangling, study_dir, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    external = tmp_path / "external"
    if not dangling:
        external.write_bytes(b"untouched")
    link = target / "experiment.yaml"
    link.symlink_to(external)
    result = CliRunner().invoke(app, _command(kind, study_dir, target))
    assert result.exit_code == 2, result.output
    assert link.is_symlink() and list(target.iterdir()) == [link]
    if dangling:
        assert not external.exists()
    else:
        assert external.read_bytes() == b"untouched"


@pytest.mark.parametrize("kind", ["demo", "pilot"])
def test_generation_respects_study_lock(kind, study_dir, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    lock = target / LOCK_FILE
    lock.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}))
    before = _files(target)
    result = CliRunner().invoke(app, _command(kind, study_dir, target))
    assert result.exit_code == 2 and "being written" in result.output
    assert _files(target) == before


@pytest.mark.parametrize("existing", [False, True])
def test_generation_rolls_back_if_publication_fails(existing, tmp_path, monkeypatch):
    target = tmp_path / "demo"
    target.mkdir()
    if existing:
        create_demo_study(target)
    before = _files(target)
    replace = os.replace

    def fail_plan(src, dst):
        if Path(dst) == target / "plan.json":
            raise OSError("cannot publish plan")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_plan)
    with pytest.raises(StudyError, match="cannot publish plan"):
        create_demo_study(target, seed=42, force=True)
    assert _files(target) == before
