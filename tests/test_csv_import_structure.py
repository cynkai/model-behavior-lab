import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.csvcells import read_csv_sheet
from mblab.grading import export_blind_sheet
from mblab.study import Study, StudyError


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("id,value, value", "duplicate column 'value'"),
        ("id, ", "empty column"),
        ("name,value", "missing required column 'id'"),
        ("", "missing header"),
        ("id,value\n1", "received 1"),
        ("id,value\n1,some,text", "received 3"),
        ('id,value\n1,"unfinished', "invalid CSV"),
    ],
)
def test_invalid_csv_structure(tmp_path, text, message):
    sheet = tmp_path / "sheet.csv"
    sheet.write_text(text, encoding="utf-8")
    with pytest.raises(StudyError, match=message):
        read_csv_sheet(sheet, ("id",))


def test_quoted_cells_optional_columns_and_blank_lines(tmp_path):
    sheet = tmp_path / "sheet.csv"
    sheet.write_bytes(b'\xef\xbb\xbfnote, id \r\n\r\n"line 1, with ""quotes""\r\nline 2",abc\r\n')
    names, rows = read_csv_sheet(sheet, ("id",))
    assert names == ["note", "id"]
    assert rows == [{"note": 'line 1, with "quotes"\r\nline 2', "id": "abc"}]


@pytest.mark.parametrize(
    ("second", "message"),
    [
        ("B:T1:r1,v1,2026-03-10T12:00:00Z,first,second,third", "received 6"),
        ('B:T1:r1,v1,2026-03-10T12:00:00Z,"unfinished', "invalid CSV"),
        ("B:T1:r1,,,,operator saw a refusal", "timestamp is required"),
    ],
)
def test_invalid_observation_after_valid_row_preserves_ledger(study_dir, tmp_path, second, message):
    sheet = tmp_path / "observations.csv"
    sheet.write_text(
        "run_id,client_version,timestamp,response_text,notes\n"
        f"A:T1:r1,v1,2026-03-10T12:00:00Z,original,\n{second}\n",
        encoding="utf-8",
    )
    path = Study.load(study_dir).records_path
    previous = path.read_bytes() if path.exists() else None

    result = CliRunner().invoke(app, ["import", str(sheet), "-s", str(study_dir)])

    assert result.exit_code == 2, result.output
    assert message in result.output
    assert (path.read_bytes() if path.exists() else None) == previous


def test_grade_import_refuses_two_points_columns(manual_study: Path):
    study = Study.load(manual_study)
    sheet, _, _ = export_blind_sheet(study)
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        columns, *rows = csv.reader(handle)
    for row in rows:
        row[columns.index("points")] = "2"
        row.append("0")
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows([[*columns, "points"], *rows])

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(manual_study), "--grader", "grader"]
    )

    assert result.exit_code == 2, result.output
    assert "duplicate column 'points'" in result.output
    assert not study.grades_path.exists()
