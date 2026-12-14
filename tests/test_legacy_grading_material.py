from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.grading import export_blind_sheet, import_blind_sheet
from mblab.study import Study

from .conftest import write_records


def _legacy_pair(study: Study, *columns: str) -> tuple[Path, Path]:
    sheet, key, _ = export_blind_sheet(study)
    data = json.loads(key.read_bytes())
    del data["sheet_id"], data["literal_grader_fields"]
    key.write_text(json.dumps(data), encoding="utf-8")
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["grading_id", "points", *columns], extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "points": "2"})
    return sheet, key


@pytest.mark.parametrize("options", [[], ["--dry-run"], ["--resume"], ["--dry-run", "--resume"]])
def test_changed_response_rejects_entire_legacy_batch(
    manual_study: Path, options: list[str]
) -> None:
    study = Study.load(manual_study)
    sheet, key = _legacy_pair(study, "response_text")
    run_id = json.loads(key.read_bytes())["entries"]["G002"]
    for record in study.records:
        if record.run_id == run_id:
            record.response_text = "Private corrected answer"
    write_records(study.root, study.records)
    before = {p: p.read_bytes() for p in study.root.rglob("*") if p.is_file()}

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(study.root), "--grader", "A", *options]
    )

    assert result.exit_code == 2, result.output
    assert "row 3: response_text" in result.output and "Private" not in result.output
    assert before == {p: p.read_bytes() for p in study.root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "column", ["task_id", "task_title", "rubric", "max_points", "pass_threshold", "prompt_text"]
)
def test_partial_legacy_sheet_checks_every_supplied_field(manual_study: Path, column: str) -> None:
    study = Study.load(manual_study)
    sheet, key = _legacy_pair(study, column)
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["grading_id", "points", column])
        writer.writerow(["G001", "2", "1" if column in {"max_points", "pass_threshold"} else "old"])
        writer.writerow(["G002", "2", ""])
        writer.writerow(["G003", "", "ignored"])

    result = import_blind_sheet(study, sheet, key, grader_id="A")

    assert not result.grades and result.skipped_blank == 1
    assert len(result.errors) == 2 and all(column in error for error in result.errors)


@pytest.mark.parametrize("columns", [(), ("response_text", "max_points", "pass_threshold")])
def test_legacy_sheet_accepts_omissions_and_spreadsheet_formatting(
    manual_study: Path, columns: tuple[str, ...]
) -> None:
    study = Study.load(manual_study)
    for record in study.records:
        record.response_text = "- step one\r\n- step two"
    sheet, key = _legacy_pair(study, *columns)
    sheet.write_text(sheet.read_text().replace(",2,2\n", ",2.0,2.00\n"))

    result = import_blind_sheet(study, sheet, key, grader_id="A")

    assert not result.errors and len(result.grades) == len(study.records)
    assert all(grade.material_sha256 is None for grade in result.grades)


def test_identified_sheet_still_requires_complete_material(manual_study: Path) -> None:
    study = Study.load(manual_study)
    sheet, key, _ = export_blind_sheet(study)
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["grading_id", "sheet_id", "points"])
        writer.writerow(["G001", json.loads(key.read_bytes())["sheet_id"], "2"])

    result = import_blind_sheet(study, sheet, key, grader_id="A")

    assert not result.grades and result.errors
    assert "task_id" in result.errors[0]
