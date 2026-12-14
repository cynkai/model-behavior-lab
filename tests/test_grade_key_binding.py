"""Keep exported ratings with their registered plan and one response per grading ID."""

from __future__ import annotations

import csv
import json
from datetime import timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.grading import export_blind_sheet, import_blind_sheet
from mblab.plan import generate_plan
from mblab.study import Study, StudyError, save_plan

from .conftest import FIXED_NOW, write_records
from .test_grade_resume import ResumeSheet, save_first_grade, write_sheet


@pytest.fixture
def rated_sheet(manual_study: Path) -> ResumeSheet:
    study = Study.load(manual_study)
    # Identical responses make the grading material alone insufficient to identify a run.
    for record in study.records:
        record.response_text = "The trip took 265 minutes."
    write_records(manual_study, study.records)
    sheet, key, _ = export_blind_sheet(study)
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))[:2]
    rows[0].update(points="1", grader_id="first")
    rows[1].update(points="2", grader_id="second")
    write_sheet(sheet, rows)
    return study, sheet, key, rows


def test_only_private_key_carries_plan_hash(rated_sheet: ResumeSheet) -> None:
    study, sheet, key, _ = rated_sheet
    digest = study.require_plan().sha256()
    assert json.loads(key.read_bytes())["plan_sha256"] == digest
    public = sheet.read_text(encoding="utf-8-sig")
    assert digest not in public and "plan_sha256" not in public


def test_independently_generated_plan_rejects_matching_sheet(rated_sheet: ResumeSheet) -> None:
    study, sheet, _, _ = rated_sheet
    other = generate_plan(study.definition, now=FIXED_NOW - timedelta(days=1))
    assert other.runs == study.require_plan().runs
    save_plan(other, study.plan_path)

    for options in (["--dry-run"], []):
        result = CliRunner().invoke(
            app, ["grade", "import", str(sheet), "-s", str(study.root), *options]
        )
        assert result.exit_code == 2, result.output
        assert "different run plan" in result.output
        assert not study.grades_path.exists()


@pytest.mark.parametrize("issue", ["missing", "null", "nonstring", "bad_digest"])
def test_new_key_requires_valid_plan_hash(rated_sheet: ResumeSheet, issue: str) -> None:
    study, sheet, key, _ = rated_sheet
    data = json.loads(key.read_bytes())
    data.pop("plan_sha256", None)
    if issue != "missing":
        data["plan_sha256"] = {"null": None, "nonstring": 123, "bad_digest": "z" * 64}[issue]
    key.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(StudyError, match="plan_sha256"):
        import_blind_sheet(study, sheet, key)


def test_ambiguous_key_cannot_combine_ratings_on_resume(rated_sheet: ResumeSheet) -> None:
    study, sheet, key, rows = rated_sheet
    study = save_first_grade(study, sheet, key, rows)
    before = study.grades_path.read_bytes()
    write_sheet(sheet, rows)
    data = json.loads(key.read_bytes())
    entries = data["entries"]
    entries[rows[1]["grading_id"]] = entries[rows[0]["grading_id"]]
    key.write_text(json.dumps(data), encoding="utf-8")

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(study.root), "--resume"]
    )

    assert result.exit_code == 2, result.output
    assert "same run" in result.output
    assert study.grades_path.read_bytes() == before


@pytest.mark.parametrize("version", ["current", "previous", "unmarked"])
def test_multiple_graders_can_still_rate_one_grading_id(
    rated_sheet: ResumeSheet, version: str
) -> None:
    study, sheet, key, rows = rated_sheet
    data = json.loads(key.read_bytes())
    if version != "current":
        data.pop("plan_sha256", None)
        if version == "previous":
            data["sheet_id"] = "sheet-" + "a" * 32
            for row in rows:
                row["sheet_id"] = data["sheet_id"]
        else:
            del data["sheet_id"], data["literal_grader_fields"]
            for row in rows:
                del row["sheet_id"]
        key.write_text(json.dumps(data), encoding="utf-8")
    rows[1]["grading_id"] = rows[0]["grading_id"]
    write_sheet(sheet, rows)

    result = import_blind_sheet(study, sheet, key)

    assert not result.errors
    assert [grade.grader_id for grade in result.grades] == ["first", "second"]
    assert {grade.run_id for grade in result.grades} == {data["entries"][rows[0]["grading_id"]]}
