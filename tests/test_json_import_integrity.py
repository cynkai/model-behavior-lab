from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import import_file
from mblab.grading import SHEET_COLUMNS, export_blind_sheet
from mblab.study import Study

from .conftest import make_record, write_records


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".ndjson"])
@pytest.mark.parametrize(
    ("field", "ambiguous"),
    [
        ("response_text", '"response_text":"first","response_text":"second"'),
        ("response_text", '"response_text":"first","response_\\u0074ext":"first"'),
        ("confounders", '"confounders":{"memory":"enabled","memory":"disabled"}'),
        ("notes", '"notes":NaN'),
        ("notes", '"notes":Infinity'),
        ("notes", '"notes":-Infinity'),
        ("notes", '"notes":'),
    ],
)
def test_record_import_rejects_ambiguous_json_without_writes(
    study_dir: Path, suffix: str, field: str, ambiguous: str
) -> None:
    # Given an existing observation and a batch with one good and one ambiguous record.
    study = Study.load(study_dir)
    record = make_record(study.definition, study.require_plan(), "A:T1:r1")
    write_records(study_dir, [record])
    before = study.records_path.read_bytes()
    good = make_record(study.definition, study.require_plan(), "A:T2:r1").model_dump_json()
    raw = record.model_dump(mode="json")
    raw.pop(field)
    bad = json.dumps(raw)[:-1] + "," + ambiguous + "}"
    path = study_dir / ("incoming" + suffix)
    path.write_text(
        "[" + good + "," + bad + "]" if suffix == ".json" else good + "\n\n" + bad,
        encoding="utf-8",
    )

    # When the real import command attempts to replace the existing observation.
    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir), "--replace"])

    # Then parsing fails before any observation or backup is written.
    assert result.exit_code == 2, result.output
    assert "not valid JSON" in result.output
    assert study.records_path.read_bytes() == before
    assert not study.records_path.with_suffix(".jsonl.bak").exists()


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".ndjson"])
@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_record_import_preserves_unicode_inside_strings(
    study_dir: Path, suffix: str, separator: str
) -> None:
    # Given valid JSON containing characters that str.splitlines treats as separators.
    study = Study.load(study_dir)
    response = f"First{separator}second"
    record = make_record(study.definition, study.require_plan(), "A:T1:r1", response_text=response)
    text = record.model_dump_json()
    path = study_dir / ("incoming" + suffix)
    path.write_text("[" + text + "]" if suffix == ".json" else text + "\n", encoding="utf-8")

    # When the real command imports the document.
    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir)])

    # Then the exact response reaches the observation store.
    assert result.exit_code == 0, result.output
    assert json.loads(study.records_path.read_text(encoding="utf-8"))["response_text"] == response


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize(
    "bad", ['{"notes":', '{"notes":1,"notes":2}', "\u2028", "\u2029", "\u0085"]
)
def test_jsonl_errors_use_physical_lines_and_collect_all_diagnostics(
    study_dir: Path, newline: str, bad: str
) -> None:
    # Given a good record, a blank line, malformed JSON, and an invalid record.
    study = Study.load(study_dir)
    record = make_record(
        study.definition, study.require_plan(), "A:T1:r1", response_text="one\u2028two"
    )
    path = study_dir / "incoming.jsonl"
    path.write_bytes(
        (record.model_dump_json() + newline * 2 + bad + newline + "{}").encode("utf-8")
    )

    # When the importer parses the batch.
    result = import_file(study, path)

    # Then both errors use physical line numbers and the valid record remains available.
    assert len(result.errors) == 2
    assert result.errors[0].startswith("line 3: not valid JSON:")
    assert result.errors[1].startswith("item 4:")
    assert result.records == [record]


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("ambiguity", ["entries", "mapping", "escaped_mapping", "constant"])
def test_grade_import_rejects_ambiguous_keys_without_writes(
    manual_study: Path, legacy: bool, ambiguity: str
) -> None:
    # Given a filled sheet and a modern or legacy key with ambiguous JSON members.
    study = Study.load(manual_study)
    sheet, key, _ = export_blind_sheet(study)
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(points="2", grader_id="grader")
    data = json.loads(key.read_text(encoding="utf-8"))
    columns = SHEET_COLUMNS
    if legacy:
        del data["sheet_id"]
        columns = [column for column in SHEET_COLUMNS if column != "sheet_id"]
        for row in rows:
            del row["sheet_id"]
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    entries = data.pop("entries")
    data.pop("created_at")
    first = json.dumps(entries["G001"])
    alterations = {
        "entries": '"entries":{},"entries":' + json.dumps(entries),
        "mapping": '"entries":{"G001":' + first + ',"G001":' + first + "}",
        "escaped_mapping": '"entries":{"G001":' + first + ',"G\\u003001":' + first + "}",
        "constant": '"entries":' + json.dumps(entries) + ',"created_at":NaN',
    }
    key.write_text(json.dumps(data)[:-1] + "," + alterations[ambiguity] + "}", encoding="utf-8")
    records_before = study.records_path.read_bytes()

    # When the real grading command loads that key.
    result = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])

    # Then no grade is misassigned or saved, and observations remain unchanged.
    assert result.exit_code == 2, result.output
    assert "JSON" in result.output
    assert not study.grades_path.exists()
    assert study.records_path.read_bytes() == records_before
