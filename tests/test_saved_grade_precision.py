from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.grading import export_blind_sheet, import_blind_sheet
from mblab.schema import ManualGrade
from mblab.study import Study, read_jsonl

from .conftest import FIXED_NOW


@pytest.mark.parametrize("field", ["points", "max_points"])
@pytest.mark.parametrize(
    "value", [True, False, "1.99999999999999999", Decimal("1.99999999999999999"), 9007199254740993]
)
def test_manual_grade_rejects_lossy_values_before_serialization(field, value):
    fields = {"points": 0, "max_points": 1e20, field: value}
    with pytest.raises(ValidationError, match=field):
        ManualGrade(run_id="A:T7:r1", grader_id="g", blind=True, graded_at=FIXED_NOW, **fields)


def test_manual_grade_accepts_exact_decimal_inputs():
    grade = ManualGrade(
        run_id="A:T7:r1",
        grader_id="g",
        points=Decimal("0.1000"),
        max_points=Decimal("2.00"),
        blind=True,
        graded_at=FIXED_NOW,
    )
    assert grade.points == 0.1 and grade.max_points == 2


def _line(points: str, maximum: str = "2") -> str:
    grade = ManualGrade(
        run_id="A:T7:r1", grader_id="g", points=2, max_points=2, blind=True, graded_at=FIXED_NOW
    )
    fields = grade.model_dump(mode="json") | {"points": "POINTS", "max_points": "MAXIMUM"}
    return json.dumps(fields).replace('"POINTS"', points).replace('"MAXIMUM"', maximum)


def test_scale_mismatch_shows_the_difference_in_validation_and_report(manual_study):
    (manual_study / "grades.jsonl").write_text(_line("1", "2.0000001"))
    runner = CliRunner()
    result = runner.invoke(app, ["validate", "-s", str(manual_study)])
    message = "grade uses max_points=2.0000001, task T7 uses 2."
    assert result.exit_code == 1
    assert message in " ".join(result.output.split())
    report = runner.invoke(app, ["report", "-s", str(manual_study)])
    assert report.exit_code == 0, report.output
    assert message in (manual_study / "reports" / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "field,token",
    [
        ("points", "1.99999999999999999"),
        ("points", '"1.99999999999999999"'),
        ("points", "2.0000000000000001"),
        ("points", "1e-400"),
        ("points", "-1e-400"),
        ("points", "true"),
        ("points", "false"),
        ("max_points", "true"),
        ("max_points", "2.0000000000000001"),
        ("max_points", '"2.0000000000000001"'),
        ("max_points", "9007199254740993"),
    ],
)
def test_unrepresentable_grade_isolated_to_its_line(tmp_path: Path, field: str, token: str):
    path = tmp_path / "grades.jsonl"
    bad = _line(token) if field == "points" else _line("1", token)
    path.write_text("\n".join([_line("0.1"), bad, _line('"1.50"', '"2.00"'), _line("5e-324")]))

    grades, errors = read_jsonl(path, ManualGrade)

    assert [g.points for g in grades] == [0.1, 1.5, 5e-324]
    assert len(errors) == 1 and errors[0].line == 2
    assert field in errors[0].message


def test_inexact_saved_grade_cannot_turn_a_failure_into_a_pass(manual_study: Path):
    ledger = manual_study / "grades.jsonl"
    ledger.write_text(_line("1.99999999999999999"))
    result = analyze(Study.load(manual_study))
    assert any(issue.code == "unreadable_line" for issue in result.validation.errors)
    assert result.conditions["n_scored"].sum() == 0
    assert result.grading_agreement[0].graded_runs == 0


@pytest.mark.parametrize("options", [[], ["--dry-run"], ["--resume"], ["--resume", "--dry-run"]])
@pytest.mark.parametrize("damage", ["rounded", "unreadable"])
def test_grade_import_requires_a_readable_ledger(manual_study: Path, options, damage):
    study = Study.load(manual_study)
    sheet, key, _ = export_blind_sheet(study)
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(points="2", grader_id="reviewer")
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (grade,) = import_blind_sheet(study, sheet, key).grades
    data = grade.model_dump(mode="json")
    if damage == "unreadable":
        data["graded_at"] = "bad-time"
    else:
        data["points"] = "1.99999999999999999"
    before = json.dumps(data).encode()
    study.grades_path.write_bytes(before)

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(manual_study), *options]
    )

    assert result.exit_code == 2, result.output
    assert "grades.jsonl" in result.output and "validate" in result.output
    assert study.grades_path.read_bytes() == before
