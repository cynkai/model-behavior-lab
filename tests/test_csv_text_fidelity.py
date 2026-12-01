from __future__ import annotations

import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.csvcells import read_csv_sheet
from mblab.grading import export_blind_sheet
from mblab.study import Study, StudyError, write_jsonl


@pytest.mark.parametrize(
    "response",
    ["\rFirst line\r\nSecond line\n", "한" * 140_000],
    ids=["mixed-newlines", "long-unicode"],
)
def test_entry_csv_keeps_the_entire_response(study_dir: Path, response: str) -> None:
    study = Study.load(study_dir)
    path = study_dir / "entry.csv"
    run_id = study.require_plan().runs[0].run_id
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run_id", "timestamp", "client_version", "response_text"])
        writer.writerow([run_id, "2026-11-19T12:10:00+09:00", "test", response])

    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir)])

    assert result.exit_code == 0, result.output
    assert Study.load(study_dir).records[0].response_text == response


def test_import_can_read_literal_answers_from_a_handwritten_csv(study_dir: Path) -> None:
    study = Study.load(study_dir)
    path = study_dir / "custom.csv"
    run = study.require_plan().runs[0]
    path.write_text(
        f"run_id,timestamp,client_version,response_text\n{run.run_id},2026-11-19T12:00:00Z,test,''\n"
    )
    runner = CliRunner()
    result = runner.invoke(app, ["import", str(path), "-s", str(study_dir), "--literal-entry-text"])
    assert result.exit_code == 0, result.output
    assert Study.load(study_dir).records[0].response_text == "''"

    path = study_dir / "empty.json"
    path.write_text("[]")
    invalid = runner.invoke(
        app, ["import", str(path), "-s", str(study_dir), "--literal-entry-text"]
    )
    assert invalid.exit_code == 2 and "requires a CSV" in invalid.output


@pytest.mark.parametrize("convert_newlines", [False, True])
def test_long_blind_sheet_with_escaped_carriage_return_is_importable(
    manual_study: Path, convert_newlines: bool
) -> None:
    study = Study.load(manual_study)
    response = "\rQuoted answer\r\n" + "x" * 140_000
    record = study.records[0].model_copy(update={"response_text": response})
    write_jsonl(study.records_path, [record])
    sheet, _, _ = export_blind_sheet(Study.load(manual_study))
    # Fill the last three empty cells while preserving the exported response and CSV quoting.
    data = sheet.read_bytes()
    assert data.endswith(b",,,\r\n")
    filled = data[:-5] + b",2,g,\r\n"
    if convert_newlines:
        filled = filled.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    sheet.write_bytes(filled)

    result = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])

    assert result.exit_code == 0, result.output
    (grade,) = Study.load(manual_study).grades
    assert grade.run_id == record.run_id and grade.points == 2


@pytest.mark.parametrize("malformed", [False, True])
def test_csv_field_limit_is_restored_after_reading(tmp_path: Path, malformed: bool) -> None:
    path = tmp_path / "sheet.csv"
    path.write_bytes(b"col\n" + (b'"' if malformed else b"") + b"r" * 140_000)
    original = csv.field_size_limit()
    if malformed:
        with pytest.raises(StudyError, match="unexpected end of data"):
            read_csv_sheet(path, ("col",))
    else:
        _, rows = read_csv_sheet(path, ("col",))
        assert len(rows[0]["col"]) == 140_000
    assert csv.field_size_limit() == original
