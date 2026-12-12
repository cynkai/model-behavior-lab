from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.csvcells import to_cell
from mblab.exchange import (
    LITERAL_ENTRY_FIELDS,
    import_file,
    read_csv_rows,
    row_to_record,
    write_template_csv,
)
from mblab.grading import export_blind_sheet, import_blind_sheet
from mblab.plan import generate_plan
from mblab.schema import ExperimentDefinition
from mblab.scoring import score_record
from mblab.study import Study, save_plan, template_text, write_jsonl


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("text", ["''", "'=literal", "'@reviewer", "''quoted"])
def test_generated_entry_preserves_authored_text(study_dir: Path, text: str) -> None:
    # Given a generated template whose blank fields the researcher fills directly.
    data = yaml.safe_load(template_text())
    memory = next(c for c in data["confounders"] if c["id"] == "memory")
    memory["allowed_values"].append(text)
    (study_dir / "experiment.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    save_plan(generate_plan(ExperimentDefinition.model_validate(data)), study_dir / "plan.json")
    study = Study.load(study_dir)
    path = study_dir / "entry.csv"
    write_template_csv(study, path)
    rows = _read_rows(path)
    rows[0].update(
        timestamp="2026-11-19T12:10:00+09:00",
        client_version="test",
        response_text=text,
        observed_model_label=text,
        observed_label_location=text,
        thinking_text=text,
        notes=text,
        recorded_by=text,
        **{"confounder.memory": text},
    )
    _write_rows(path, rows)
    parsed = import_file(study, path)
    assert parsed.errors == []
    assert parsed.records[0].response_text == text

    # When the actual CLI imports the filled template.
    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir)])

    # Then every authored textual field retains its literal apostrophes.
    assert result.exit_code == 0, result.output
    (record,) = Study.load(study_dir).records
    for field in (
        "response_text",
        "observed_model_label",
        "observed_label_location",
        "thinking_text",
        "notes",
        "recorded_by",
    ):
        assert getattr(record, field) == text
    assert record.confounders["memory"] == text


def test_python_empty_string_answer_keeps_correct_score(tmp_path: Path) -> None:
    # Given an exact-match task accepting the literal Python empty string expression.
    data = yaml.safe_load(template_text())
    data["tasks"] = [
        {
            "id": "T1",
            "title": "Empty string",
            "prompt": "'=literal prompt",
            "reference_answer": "''",
            "scoring": {"method": "exact_match", "accepted": ["''"], "extract": "full_response"},
        }
    ]
    definition = ExperimentDefinition.model_validate(data)
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    save_plan(generate_plan(definition), tmp_path / "plan.json")
    study = Study.load(tmp_path)
    path = tmp_path / "entry.csv"
    write_template_csv(study, path)
    rows = _read_rows(path)
    assert rows[0]["prompt_text"] == to_cell(definition.tasks[0].prompt)
    rows[0].update(timestamp="2026-11-19T12:10:00+09:00", client_version="test", response_text="''")
    _write_rows(path, rows)

    # When imported through the CLI.
    result = CliRunner().invoke(app, ["import", str(path), "-s", str(tmp_path)])

    # Then the stored answer still passes the actual scorer.
    assert result.exit_code == 0, result.output
    (record,) = Study.load(tmp_path).records
    assert record.response_text == "''"
    assert record.prompt_text == definition.tasks[0].prompt
    assert score_record(definition.tasks[0], record).correct


@pytest.mark.parametrize("literal", [False, True])
def test_unmarked_entry_decoding_is_explicit(study_dir: Path, literal: bool) -> None:
    # Given a hand-written CSV with no template hash markers.
    study = Study.load(study_dir)
    path = study_dir / "unmarked.csv"
    _write_rows(
        path,
        [
            {
                "run_id": study.require_plan().runs[0].run_id,
                "timestamp": "2026-11-19T12:10:00+09:00",
                "client_version": "test",
                "response_text": "''",
                "notes": "'=note",
            }
        ],
    )

    # When the caller selects legacy decoding or literal authored input.
    result = import_file(study, path, literal_entry_text=literal)

    # Then old encoded records keep their default while literal mode is lossless.
    assert result.errors == []
    assert result.records[0].response_text == ("''" if literal else "'")
    assert result.records[0].notes == ("'=note" if literal else "=note")


def test_exported_results_keep_legacy_decoding(study_dir: Path) -> None:
    # Given records exported with spreadsheet protection.
    study = Study.load(study_dir)
    path = study_dir / "entry.csv"
    write_template_csv(study, path)
    rows = _read_rows(path)
    rows[0].update(timestamp="2026-11-19T12:10:00+09:00", client_version="test", response_text="''")
    _write_rows(path, rows)
    imported = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir)])
    assert imported.exit_code == 0, imported.output
    exported = CliRunner().invoke(app, ["export", "--format", "csv", "-s", str(study_dir)])
    assert exported.exit_code == 0, exported.output

    # When reading the protected result cells without the literal opt-in.
    rows = read_csv_rows(study_dir / "exports" / "results.csv")

    # Then its encoded response is decoded exactly once.
    assert rows[0]["response_text"] == "''"


def test_modern_grading_preserves_distinct_quoted_graders(manual_study: Path) -> None:
    # Given two graders with distinct literal IDs and notes on the same response.
    sheet, _, _ = export_blind_sheet(Study.load(manual_study))
    row = _read_rows(sheet)[0]
    rows = [dict(row, points="2", grader_id=grader, notes="''") for grader in ("@alice", "'@alice")]
    _write_rows(sheet, rows)

    # When the actual grading CLI imports both rows.
    result = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])

    # Then neither grader is collapsed and their notes remain literal.
    assert result.exit_code == 0, result.output
    grades = Study.load(manual_study).grades
    assert {grade.grader_id for grade in grades} == {"@alice", "'@alice"}
    assert [grade.notes for grade in grades] == ["''", "''"]


@pytest.mark.parametrize("changed", [False, True])
def test_blind_response_decoding_still_checks_material(manual_study: Path, changed: bool) -> None:
    # Given generated blind material with a literal leading apostrophe.
    study = Study.load(manual_study)
    record = study.records[0].model_copy(update={"response_text": "''"})
    write_jsonl(study.records_path, [record])
    sheet, _, _ = export_blind_sheet(Study.load(manual_study))
    rows = _read_rows(sheet)
    assert rows[0]["response_text"] == "'''"
    rows[0].update(points="2", grader_id="reviewer", notes="''")
    if changed:
        rows[0]["response_text"] = "''"
    _write_rows(sheet, rows)

    # When a grader imports unchanged or edited material.
    result = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])

    # Then only the original response is accepted.
    assert (result.exit_code == 0) is not changed, result.output
    assert len(Study.load(manual_study).grades) == (0 if changed else 1)
    if changed:
        assert "response_text does not match" in result.output


def test_legacy_blind_sheet_keeps_encoded_authored_cells(manual_study: Path) -> None:
    # Given an old sheet/key without sheet_id and encoded grader text.
    sheet, key, _ = export_blind_sheet(Study.load(manual_study))
    row = _read_rows(sheet)[0]
    del row["sheet_id"]
    row.update(points="2", grader_id="''@alice", notes="'''")
    _write_rows(sheet, [row])
    key_data = json.loads(key.read_text())
    del key_data["sheet_id"]
    del key_data["literal_grader_fields"]
    key.write_text(json.dumps(key_data), encoding="utf-8")

    # When importing an explicitly legacy sheet.
    result = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])

    # Then the established decoding remains available.
    assert result.exit_code == 0, result.output
    (grade,) = Study.load(manual_study).grades
    assert grade.grader_id == "'@alice"
    assert grade.notes == "''"


@pytest.mark.parametrize("literal", [False, True])
def test_historic_hashed_templates_keep_their_decoding(study_dir: Path, literal: bool) -> None:
    # Given a pre-marker template that still carries its plan/definition hashes.
    study = Study.load(study_dir)
    path = study_dir / "old-entry.csv"
    write_template_csv(study, path)
    rows = _read_rows(path)
    for row in rows:
        del row[LITERAL_ENTRY_FIELDS]
    rows[0].update(timestamp="2026-11-19T12:10:00+09:00", client_version="test", response_text="''")
    _write_rows(path, rows)

    # When importing with the default or explicit literal text option.
    result = import_file(study, path, literal_entry_text=literal)

    # Then historic defaults are stable and opt-in interpretation is explicit.
    assert result.errors == []
    assert result.records[0].response_text == ("''" if literal else "'")


def test_historic_modern_grading_replay_is_idempotent(manual_study: Path) -> None:
    # Given a modern pre-marker key and a previously imported encoded grader ID.
    sheet, key, _ = export_blind_sheet(Study.load(manual_study))
    key_data = json.loads(key.read_text())
    del key_data["literal_grader_fields"]
    key.write_text(json.dumps(key_data), encoding="utf-8")
    row = _read_rows(sheet)[0]
    row.update(points="2", grader_id="'@alice", notes="''")
    _write_rows(sheet, [row])
    first = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])
    assert first.exit_code == 0, first.output
    ledger = manual_study / "grades.jsonl"
    original = ledger.read_bytes()

    # When resuming the same historical sheet after upgrading.
    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "--resume", "-s", str(manual_study)]
    )

    # Then no differently quoted duplicate grader is appended.
    assert result.exit_code == 0, result.output
    assert ledger.read_bytes() == original
    (grade,) = Study.load(manual_study).grades
    assert grade.grader_id == "@alice"
    assert grade.notes == "'"


@pytest.mark.parametrize("marker", ["", "false", "1"])
def test_entry_marker_is_validated_on_filled_rows(study_dir: Path, marker: str) -> None:
    # Given a filled template whose literal interpretation marker was changed.
    study = Study.load(study_dir)
    path = study_dir / "entry.csv"
    write_template_csv(study, path)
    rows = _read_rows(path)
    rows[0].update(timestamp="2026-11-19T12:10:00+09:00", client_version="test", response_text="''")
    rows[0][LITERAL_ENTRY_FIELDS] = marker
    _write_rows(path, rows)

    # When the file is imported.
    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir)])

    # Then no records are written with an ambiguous interpretation.
    assert result.exit_code != 0
    assert LITERAL_ENTRY_FIELDS in result.output
    assert Study.load(study_dir).records == []


@pytest.mark.parametrize("marker", [False, "true", 1, None])
def test_grading_key_literal_marker_requires_true(
    manual_study: Path, marker: bool | str | int | None
) -> None:
    # Given a key whose marker is not the JSON boolean true.
    sheet, key, _ = export_blind_sheet(Study.load(manual_study))
    key_data = json.loads(key.read_text())
    key_data["literal_grader_fields"] = marker
    key.write_text(json.dumps(key_data), encoding="utf-8")

    # When the grading importer reads it.
    result = CliRunner().invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])

    # Then malformed mode metadata cannot silently select a decoding policy.
    assert result.exit_code != 0
    assert "invalid grading key" in result.output
    assert Study.load(manual_study).grades == []


@pytest.mark.parametrize("partial", [False, True])
def test_entry_skips_empty_rows_but_rejects_partial_rows(study_dir: Path, partial: bool) -> None:
    # Given a full-width blank spreadsheet row or one with an orphaned answer.
    study = Study.load(study_dir)
    path = study_dir / "blank.csv"
    _write_rows(
        path, [{"run_id": " ", "timestamp": "\t", "response_text": "answer" if partial else " "}]
    )

    # When reading the row.
    result = import_file(study, path)

    # Then only genuinely empty rows are skipped.
    assert result.records == []
    assert result.skipped_blank == (0 if partial else 1)
    assert bool(result.errors) is partial
    if partial:
        assert "missing run_id" in result.errors[0]


@pytest.mark.parametrize("marked,literal", [(True, False), (False, True), (False, False)])
def test_declared_changed_prompt_preserves_literal_text(
    study_dir: Path, marked: bool, literal: bool
) -> None:
    # Given an observer replacing the prompt and explicitly recording a deviation.
    study = Study.load(study_dir)
    path = study_dir / "entry.csv"
    write_template_csv(study, path)
    rows = _read_rows(path)
    if not marked:
        for row in rows:
            del row[LITERAL_ENTRY_FIELDS]
    changed_prompt = "'@changed\r\nNext line\rEnd\n"
    rows[0].update(
        timestamp="2026-11-19T12:10:00+09:00",
        client_version="test",
        response_text="answer",
        prompt_text=changed_prompt,
        protocol_deviation="Changed prompt",
    )
    _write_rows(path, rows)

    # When the import CLI interprets a marked, opt-in, or legacy entry sheet.
    result = CliRunner().invoke(
        app,
        [
            "import",
            str(path),
            "-s",
            str(study_dir),
            *(["--literal-entry-text"] if literal else []),
        ],
    )

    # Then authored prompts preserve exact bytes in literal mode, while legacy stays stable.
    assert result.exit_code == 0, result.output
    (record,) = Study.load(study_dir).records
    assert record.prompt_text == (changed_prompt if marked or literal else changed_prompt[1:])


def test_direct_row_conversion_preserves_authored_prompt(study_dir: Path) -> None:
    # Given a caller supplying a raw authored prompt and opting into literal input.
    study = Study.load(study_dir)
    row = {
        "run_id": study.require_plan().runs[0].run_id,
        "timestamp": "2026-11-19T12:10:00+09:00",
        "client_version": "test",
        "response_text": "''",
        "prompt_text": "'@changed\r\n",
        "protocol_deviation": "Changed prompt",
    }

    # When converting the row directly.
    record = row_to_record(row, study, None, literal_entry_text=True)

    # Then the public conversion seam retains the author's prompt and response.
    assert record is not None
    assert record.prompt_text == row["prompt_text"]
    assert record.response_text == row["response_text"]


def test_literal_custom_csv_keeps_a_prompt_that_looks_spreadsheet_protected(tmp_path: Path) -> None:
    data = yaml.safe_load(template_text())
    data["tasks"][0]["prompt"] = "=planned prompt"
    definition = ExperimentDefinition.model_validate(data)
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    plan = generate_plan(definition)
    save_plan(plan, tmp_path / "plan.json")
    run = next(run for run in plan.runs if run.task_id == definition.tasks[0].id)
    csv_path = tmp_path / "custom.csv"
    changed_prompt = "'=planned prompt"
    _write_rows(
        csv_path,
        [
            {
                "run_id": run.run_id,
                "timestamp": "2026-11-19T12:10:00+09:00",
                "client_version": "test",
                "response_text": "answer",
                "prompt_text": changed_prompt,
                "protocol_deviation": "Typed a leading apostrophe",
            }
        ],
    )

    result = CliRunner().invoke(
        app, ["import", str(csv_path), "-s", str(tmp_path), "--literal-entry-text"]
    )

    assert result.exit_code == 0, result.output
    assert Study.load(tmp_path).records[0].prompt_text == changed_prompt


@pytest.mark.parametrize("changed", [False, True])
def test_generated_rubric_remains_protected_and_verified(manual_study: Path, changed: bool) -> None:
    # Given a rubric starting with literal formula-like text.
    study = Study.load(manual_study)
    task = study.definition.tasks[-1]
    task.scoring.rubric = "'=literal rubric"
    sheet, key, _ = export_blind_sheet(study)
    rows = _read_rows(sheet)
    assert rows[0]["rubric"] == "''=literal rubric"
    rows[0].update(points="2", grader_id="'@reviewer", notes="''")
    if changed:
        rows[0]["rubric"] = "'=literal rubric"
    _write_rows(sheet, rows)

    # When importing protected or changed rubric material.
    result = import_blind_sheet(study, sheet, key)

    # Then generation and material validation retain their existing guarantees.
    assert bool(result.errors) is changed
    assert len(result.grades) == (0 if changed else 1)
    if changed:
        assert "rubric does not match" in result.errors[0]
