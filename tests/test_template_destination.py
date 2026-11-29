from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import write_template_csv
from mblab.plan import generate_plan
from mblab.study import Study, StudyError, save_plan


def _fill_template(path: Path) -> None:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(response_text="My only recorded answer", notes="Not imported yet")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_template_cli_preserves_filled_default_destination(study_dir):
    runner = CliRunner()
    args = ["template", "-s", str(study_dir)]
    assert runner.invoke(app, args).exit_code == 0
    target = study_dir / "exports" / "entry-template.csv"
    _fill_template(target)
    before = (target.read_bytes(), target.stat().st_mtime_ns)

    result = runner.invoke(app, args)

    assert result.exit_code == 2, result.output
    assert "--force" in result.output and "--out" in result.output
    assert (target.read_bytes(), target.stat().st_mtime_ns) == before


def test_template_cli_leaves_identical_blank_template_untouched(study_dir):
    runner = CliRunner()
    args = ["template", "-s", str(study_dir)]
    assert runner.invoke(app, args).exit_code == 0
    target = study_dir / "exports" / "entry-template.csv"
    before = (target.read_bytes(), target.stat().st_mtime_ns)

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert (target.read_bytes(), target.stat().st_mtime_ns) == before


def test_template_refuses_replacing_blank_sheet_from_earlier_plan(study_dir):
    target = study_dir / "exports" / "entry-template.csv"
    study = Study.load(study_dir)
    write_template_csv(study, target)
    before = target.read_bytes()
    save_plan(generate_plan(study.definition, seed=42), study.plan_path)

    with pytest.raises(StudyError, match="--force"):
        write_template_csv(Study.load(study_dir), target)

    assert target.read_bytes() == before


@pytest.mark.parametrize("force", [False, True])
def test_template_cli_allows_fresh_destination_or_explicit_replacement(study_dir, force):
    runner = CliRunner()
    args = ["template", "-s", str(study_dir)]
    assert runner.invoke(app, args).exit_code == 0
    original = study_dir / "exports" / "entry-template.csv"
    blank = original.read_bytes()
    _fill_template(original)
    filled = original.read_bytes()
    target = original if force else study_dir / "fresh.csv"

    result = runner.invoke(app, [*args, "--force"] if force else [*args, "--out", str(target)])

    assert result.exit_code == 0, result.output
    assert target.read_bytes() == blank
    assert original.read_bytes() == (blank if force else filled)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("reserved", ["plan.json", "records.jsonl"])
def test_template_force_cannot_replace_or_create_study_inputs(study_dir, force, reserved):
    target = study_dir / reserved
    before = target.read_bytes() if target.exists() else None
    args = ["template", "-s", str(study_dir), "--out", str(target)]

    result = CliRunner().invoke(app, [*args, "--force"] if force else args)

    assert result.exit_code == 2, result.output
    assert "study input" in result.output
    assert (target.read_bytes() if target.exists() else None) == before


@pytest.mark.parametrize("force", [False, True])
def test_template_rejects_directory_destination_with_actionable_error(study_dir, tmp_path, force):
    target = tmp_path / "entries"
    target.mkdir()
    marker = target / "existing.csv"
    marker.write_bytes(b"keep this answer")
    args = ["template", "-s", str(study_dir), "--out", str(target)]

    result = CliRunner().invoke(app, [*args, "--force"] if force else args)

    assert result.exit_code == 2, result.output
    assert "not a regular file" in result.output and "--out" in result.output
    assert marker.read_bytes() == b"keep this answer"


@pytest.mark.parametrize("identical", [False, True])
def test_template_publishing_preserves_concurrently_created_destination(
    study_dir, tmp_path, monkeypatch, identical
):
    study = Study.load(study_dir)
    target = tmp_path / "concurrent.csv"
    real_link = os.link
    competing_content = b"response_text\r\nMy only recorded answer\r\n"

    def create_destination_then_link(source, destination):
        target.write_bytes(Path(source).read_bytes() if identical else competing_content)
        real_link(source, destination)

    monkeypatch.setattr("mblab.study.os.link", create_destination_then_link)

    if identical:
        assert write_template_csv(study, target) == len(study.require_plan().runs)
    else:
        with pytest.raises(StudyError, match="--force"):
            write_template_csv(study, target)
        assert target.read_bytes() == competing_content
    assert not list(tmp_path.glob(".mblab-output-*"))


def test_template_force_preserves_prior_file_when_generation_fails(
    study_dir, tmp_path, monkeypatch
):
    target = tmp_path / "filled.csv"
    target.write_bytes(b"original response\r\n")

    def fail_cell(value):
        raise OSError("simulated spreadsheet generation failure")

    monkeypatch.setattr("mblab.exchange.to_cell", fail_cell)

    with pytest.raises(OSError, match="simulated"):
        write_template_csv(Study.load(study_dir), target, force=True)

    assert target.read_bytes() == b"original response\r\n"
    assert not list(tmp_path.glob(".mblab-output-*"))
