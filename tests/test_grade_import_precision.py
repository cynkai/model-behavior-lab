from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.grading import SHEET_COLUMNS, export_blind_sheet
from mblab.records import parse_decimal
from mblab.study import Study


def fill_sheet(sheet: Path, changes: dict[str, str]) -> None:
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(points="1", grader_id="grader")
    rows[0].update(changes)
    rows[1].update(points="2", grader_id="grader")
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("points", "2.0000000000000001"),
        ("points", "0.99999999999999999"),
        ("points", "1.00000000000000001"),
        ("points", "0.10000000000000001"),
        ("points", "1e-400"),
        ("points", "-1e-400"),
        ("points", "1e-999999999"),
        ("points", "1e999999999"),
        ("points", "1e999999999999999999999"),
        ("points", "NaN"),
        ("points", "sNaN"),
        ("points", "Infinity"),
        ("points", "1,000"),
        ("points", "1__0"),
        ("max_points", "2.0000000000000001"),
        ("pass_threshold", "1.99999999999999999"),
    ],
)
def test_cli_rejects_inexact_sheet_without_committing_any_rows(
    manual_study: Path, column: str, value: str
) -> None:
    study = Study.load(manual_study)
    sheet, _, _ = export_blind_sheet(study)
    fill_sheet(sheet, {column: value})

    result = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])

    assert result.exit_code == 2, result.output
    assert "row 2:" in result.output
    assert column in result.output
    assert "no grades were imported" in result.output
    assert not study.grades_path.exists()


@pytest.mark.parametrize("points", ["0.1", "1.50", "1,5", "15e-1", "0", "2.0000", "5e-324"])
def test_cli_preserves_equivalent_decimal_formats_in_numeric_json(
    manual_study: Path, points: str
) -> None:
    study = Study.load(manual_study)
    sheet, _, _ = export_blind_sheet(study)
    fill_sheet(sheet, {"points": points, "max_points": "2,0", "pass_threshold": "20e-1"})

    result = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])

    assert result.exit_code == 0, result.output
    rows = [
        json.loads(line, parse_float=Decimal) for line in study.grades_path.read_text().splitlines()
    ]
    assert len(rows) == 2
    assert rows[0]["points"] == Decimal(points.replace(",", "."))


def test_non_grade_decimal_parser_retains_float_semantics() -> None:
    values = ("1e-400", "0.99999999999999999", "12,5")

    observed = [parse_decimal(value, "duration") for value in values]

    assert observed == [0.0, 1.0, 12.5]
