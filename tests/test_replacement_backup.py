"""A record correction must never write through another file's name."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import merge_records
from mblab.study import Study, StudyError

from .conftest import make_record


@pytest.fixture
def correction(study_dir, definition, plan):
    record = make_record(definition, plan, plan.runs[0].run_id)
    original = b"\r\n" + record.model_dump_json().encode() + b"\r\n\xffunreadable"
    (study_dir / "records.jsonl").write_bytes(original)
    return Study.load(study_dir), record.model_copy(update={"notes": "correction"})


@pytest.mark.parametrize("alias", ["symlink", "hardlink", "same", "dangling", "cycle", "directory"])
def test_preview_and_save_refuse_unsafe_backup(correction, tmp_path, alias):
    study, replacement = correction
    backup = study.root / "records.jsonl.bak"
    target = study.plan_path
    match alias:
        case "symlink":
            backup.symlink_to(target)
        case "hardlink":
            os.link(target, backup)
        case "same":
            os.link(study.records_path, backup)
        case "dangling":
            target = study.grades_path
            backup.symlink_to(target)
        case "cycle":
            backup.symlink_to(backup.name)
        case "directory":
            backup.mkdir()
            target = backup / "records.jsonl"
            target.write_bytes(b"unrelated file")
    source = tmp_path / "correction.jsonl"
    source.write_text(replacement.model_dump_json(), encoding="utf-8")
    before = study.records_path.read_bytes()
    target_before = target.read_bytes() if target.exists() else None
    inode = backup.lstat().st_ino
    for options in (["--dry-run"], []):
        result = CliRunner().invoke(
            app,
            ["import", str(source), "-s", str(study.root), "--replace", *options],
            env={"COLUMNS": "250"},
        )
        assert result.exit_code == 2 and backup.name in result.output
        assert study.records_path.read_bytes() == before and backup.lstat().st_ino == inode
        assert (target.read_bytes() if target.exists() else None) == target_before


@pytest.mark.parametrize("name", ["records.jsonl", "records.jsonl.bak"])
@pytest.mark.parametrize("linked_input", ["grades.jsonl", "api-unrecorded.jsonl"])
def test_another_input_may_not_point_back_to_a_write_destination(correction, name, linked_input):
    study, replacement = correction
    alias = study.root / linked_input
    alias.symlink_to(name)
    before = study.records_path.read_bytes()
    for preview in (True, False):
        with pytest.raises(StudyError, match=linked_input):
            merge_records(study, [replacement], replace=True, dry_run=preview)
        assert study.records_path.read_bytes() == before and alias.is_symlink()
        assert not (study.root / "records.jsonl.bak").exists()


@pytest.mark.parametrize("replace", [True, False])
@pytest.mark.parametrize("hardlink", [True, False])
def test_linked_record_log_is_not_replaced_or_appended(correction, tmp_path, hardlink, replace):
    study, replacement = correction
    external = tmp_path / "external"
    study.records_path.rename(external)
    if hardlink:
        os.link(external, study.records_path)
    else:
        study.records_path.symlink_to(external)
    before = external.read_bytes()
    if not replace:
        plan = study.require_plan()
        replacement = make_record(study.definition, plan, plan.runs[1].run_id)
    for preview in (True, False):
        with pytest.raises(StudyError, match=r"records\.jsonl"):
            merge_records(study, [replacement], replace=replace, dry_run=preview)
        assert study.records_path.samefile(external) and external.read_bytes() == before
        assert not (study.root / "records.jsonl.bak").exists()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failed", ["records.jsonl.bak", "records.jsonl"])
def test_failed_publication_preserves_both_files(correction, monkeypatch, existing, failed):
    study, replacement = correction
    if existing:
        (study.root / "records.jsonl.bak").write_bytes(b"prior backup\xff")
    before = {p: p.read_bytes() for p in study.root.iterdir()}
    publish = os.replace

    def fail(source, destination):
        if Path(destination) == study.root / failed:
            raise OSError("simulated failure")
        publish(source, destination)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(StudyError, match="simulated failure"):
        merge_records(study, [replacement], replace=True, dry_run=False)
    assert {p: p.read_bytes() for p in study.root.iterdir()} == before


def test_interrupt_after_replacement_keeps_the_immediate_previous_ledger(correction, monkeypatch):
    study, replacement = correction
    backup = study.root / "records.jsonl.bak"
    backup.write_bytes(b"prior backup")
    original = study.records_path.read_bytes()
    publish = os.replace

    def interrupt(source, destination):
        publish(source, destination)
        if Path(destination) == study.records_path:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        merge_records(study, [replacement], replace=True, dry_run=False)
    assert Study.load(study.root).records == [replacement]
    assert backup.read_bytes() == original


def test_replacement_rotates_exact_original_bytes_only_on_save(correction):
    study, replacement = correction
    backup = study.root / "records.jsonl.bak"
    backup.write_bytes(b"prior backup")
    before = study.records_path.read_bytes()
    merge_records(study, [replacement], replace=True, dry_run=True)
    assert backup.read_bytes() == b"prior backup"
    merge_records(study, [replacement], replace=True, dry_run=False)
    assert backup.read_bytes() == before
    assert study.records == [replacement]
    assert b"\xffunreadable" in study.records_path.read_bytes()
