"""A renamed grading column must not silently change the saved grade."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.grading import export_blind_sheet, import_blind_sheet
from mblab.study import Study

from .test_grade_resume import save_first_grade, write_sheet


def _export(study: Study) -> tuple[Path, Path, list[dict[str, str]]]:
    sheet, key, _ = export_blind_sheet(study)
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return sheet, key, rows


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize(
    "field,typo,value",
    [
        ("grader_id", "grader_ids", "private-rater"),
        ("notes", "noets", "private feedback"),
        ("points", "point", "1.625"),
    ],
)
def test_unknown_grading_column_blocks_entire_batch(
    manual_study: Path, field: str, typo: str, value: str, resume: bool
) -> None:
    study = Study.load(manual_study)
    sheet, key, rows = _export(study)
    rows[0].update(points="2", grader_id="default")
    if resume:
        study = save_first_grade(study, sheet, key, rows)
    rows[0]["grader_id"] = ""
    rows[1]["points"] = "1"
    rows[2]["points"] = "2"
    for row in rows:
        # Keep the required points header when a second column contains a score.
        row[typo] = "" if field == "points" else row.pop(field)
    rows[2][typo] = value
    if field == "points":
        rows[2]["points"] = ""
    write_sheet(sheet, rows)
    ledger = study.grades_path
    before = ledger.read_bytes() if resume else None
    args = ["grade", "import", str(sheet), "-s", str(manual_study), "--grader", "default"]
    if resume:
        args.append("--resume")
    for options in (["--dry-run"], []):
        result = CliRunner().invoke(app, [*args, *options])
        assert result.exit_code == 2, result.output
        assert "row 4:" in result.output and typo in result.output
        assert value not in result.output
        assert (ledger.read_bytes() if ledger.exists() else None) == before


@pytest.mark.parametrize("legacy", [False, True])
def test_empty_extra_column_and_unmarked_legacy_annotations_are_safe(
    manual_study: Path, legacy: bool
) -> None:
    study = Study.load(manual_study)
    sheet, key, rows = _export(study)
    if legacy:
        data = json.loads(key.read_bytes())
        del data["sheet_id"], data["literal_grader_fields"]
        key.write_text(json.dumps(data), encoding="utf-8")
    for row in rows:
        if legacy:
            del row["sheet_id"]
        row["extra"] = "legacy annotation" if legacy else " \t"
    rows[0]["points"] = "1"
    write_sheet(sheet, rows)

    result = import_blind_sheet(study, sheet, key, grader_id="default")

    assert not result.errors and len(result.grades) == 1
    assert result.grades[0].grader_id == "default"
    assert result.skipped_blank == len(rows) - 1
