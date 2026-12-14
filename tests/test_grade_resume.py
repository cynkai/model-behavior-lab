from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.grading import SHEET_COLUMNS, export_blind_sheet, import_blind_sheet
from mblab.study import Study, StudyError, write_jsonl

ResumeSheet = tuple[Study, Path, Path, list[dict[str, str]]]


@pytest.fixture
def resume_sheet(manual_study: Path) -> ResumeSheet:
    study = Study.load(manual_study)
    sheet, key, _ = export_blind_sheet(study)
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.update(points="1", grader_id="grader", notes="Original note")
    return study, sheet, key, rows


def write_sheet(sheet: Path, rows: list[dict[str, str]]) -> None:
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_first_grade(study: Study, sheet: Path, key: Path, rows: list[dict[str, str]]) -> Study:
    write_sheet(sheet, rows[:1])
    imported = import_blind_sheet(study, sheet, key, now=datetime(2026, 1, 1, tzinfo=UTC))
    assert not imported.errors
    write_jsonl(study.grades_path, imported.grades)
    return Study.load(study.root)


def test_linked_grades_block_preview_and_save(resume_sheet: ResumeSheet, tmp_path: Path) -> None:
    study, sheet, _, rows = resume_sheet
    write_sheet(sheet, rows)
    external = tmp_path / "external.jsonl"
    study.grades_path.symlink_to(external)
    for options in (["--dry-run"], []):
        result = CliRunner().invoke(
            app, ["grade", "import", str(sheet), "-s", str(study.root), *options]
        )
        assert result.exit_code == 2 and "grades.jsonl" in result.output
        assert not external.exists()


def test_resume_completes_partial_sheet_and_exact_retry_preserves_ledger(
    resume_sheet: ResumeSheet,
) -> None:
    study, sheet, key, rows = resume_sheet
    study = save_first_grade(study, sheet, key, rows)
    original = study.grades_path.read_bytes()
    timestamp = study.grades[0].graded_at
    rows[0].update(points="1.00", grader_id=" grader ", notes=" Original note ")
    write_sheet(sheet, rows)

    imported = import_blind_sheet(study, sheet, key, resume=True)

    assert not imported.errors
    assert imported.skipped_existing == 1
    assert len(imported.grades) == len(rows) - 1
    assert study.grades_path.read_bytes() == original
    assert study.grades[0].graded_at == timestamp
    write_jsonl(study.grades_path, [*study.grades, *imported.grades])
    before = study.grades_path.read_bytes()
    retry = import_blind_sheet(Study.load(study.root), sheet, key, resume=True)
    assert not retry.errors and not retry.grades
    assert retry.skipped_existing == len(rows)
    assert study.grades_path.read_bytes() == before
    assert Study.load(study.root).grades[0].graded_at == timestamp


def test_default_import_still_rejects_saved_grade(resume_sheet: ResumeSheet) -> None:
    study, sheet, key, rows = resume_sheet
    study = save_first_grade(study, sheet, key, rows)

    result = import_blind_sheet(study, sheet, key)

    assert result.errors and not result.grades
    assert result.skipped_existing == 0


def test_cli_resume_appends_remaining_grades_and_retry_preserves_bytes(
    resume_sheet: ResumeSheet,
) -> None:
    study, sheet, key, rows = resume_sheet
    study = save_first_grade(study, sheet, key, rows)
    original = study.grades_path.read_bytes()
    original_time = study.grades[0].graded_at
    write_sheet(sheet, rows)
    args = ["grade", "import", str(sheet), "-s", str(study.root), "--resume"]

    completed = CliRunner().invoke(app, args)
    after_completion = study.grades_path.read_bytes()
    retry = CliRunner().invoke(app, args)

    assert completed.exit_code == retry.exit_code == 0, completed.output + retry.output
    assert after_completion.startswith(original)
    assert study.grades_path.read_bytes() == after_completion
    saved = Study.load(study.root).grades
    assert len(saved) == len(rows)
    assert saved[0].graded_at == original_time


@pytest.mark.parametrize("field,value", [("points", "2"), ("notes", "Changed note")])
def test_resume_rejects_changed_values_atomically(
    resume_sheet: ResumeSheet, field: str, value: str
) -> None:
    study, sheet, key, rows = resume_sheet
    study = save_first_grade(study, sheet, key, rows)
    before = study.grades_path.read_bytes()
    rows[0][field] = value
    write_sheet(sheet, rows)

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(study.root), "--resume"]
    )

    assert result.exit_code == 2, result.output
    assert "no grades were imported" in result.output
    assert study.grades_path.read_bytes() == before


@pytest.mark.parametrize("kind", ["ledger", "incoming_saved", "incoming_new"])
def test_resume_rejects_ambiguous_duplicates(resume_sheet: ResumeSheet, kind: str) -> None:
    study, sheet, key, rows = resume_sheet
    study = save_first_grade(study, sheet, key, rows)
    if kind == "ledger":
        write_jsonl(study.grades_path, [study.grades[0], study.grades[0]])
    else:
        rows.append(rows[0 if kind == "incoming_saved" else 1].copy())
    write_sheet(sheet, rows)
    before = study.grades_path.read_bytes()

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(study.root), "--resume"]
    )

    assert result.exit_code == 2, result.output
    assert "no grades were imported" in result.output
    assert study.grades_path.read_bytes() == before


@pytest.mark.parametrize(
    "field,value", [("material_sha256", None), ("blind", False), ("max_points", 3)]
)
def test_resume_rejects_legacy_or_changed_saved_grade(
    resume_sheet: ResumeSheet, field: str, value: bool | int | None
) -> None:
    study, sheet, key, rows = resume_sheet
    study = save_first_grade(study, sheet, key, rows)
    write_jsonl(study.grades_path, [study.grades[0].model_copy(update={field: value})])
    write_sheet(sheet, rows)
    before = study.grades_path.read_bytes()

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(study.root), "--resume"]
    )

    assert result.exit_code == 2, result.output
    assert "no grades were imported" in result.output
    assert study.grades_path.read_bytes() == before


@pytest.mark.parametrize("fresh_export", [False, True])
def test_resume_rejects_changed_material_even_with_fresh_sheet(
    resume_sheet: ResumeSheet, fresh_export: bool
) -> None:
    study, sheet, key, rows = resume_sheet
    study = save_first_grade(study, sheet, key, rows)
    before = study.grades_path.read_bytes()
    for record in study.records:
        record.response_text = "Changed response"
    write_jsonl(study.records_path, study.records)
    if fresh_export:
        sheet, key, _ = export_blind_sheet(study, study.root / "new-round")
        with sheet.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row.update(points="1", grader_id="grader", notes="Original note")
    write_sheet(sheet, rows)

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(study.root), "--resume"]
    )

    assert result.exit_code == 2, result.output
    assert "no grades were imported" in result.output
    assert study.grades_path.read_bytes() == before


def test_resume_rejects_legacy_sheet_for_saved_verified_grade(resume_sheet: ResumeSheet) -> None:
    study, sheet, key, rows = resume_sheet
    study = save_first_grade(study, sheet, key, rows)
    for row in rows:
        row.pop("sheet_id")
    data = json.loads(key.read_text())
    data.pop("sheet_id")
    data.pop("literal_grader_fields")
    key.write_text(json.dumps(data))
    write_sheet(sheet, rows)

    result = import_blind_sheet(study, sheet, key, resume=True)

    assert result.errors and result.skipped_existing == 0


def test_resume_allows_new_grades_from_legacy_sheet(resume_sheet: ResumeSheet) -> None:
    study, sheet, key, rows = resume_sheet
    for row in rows:
        row.pop("sheet_id")
    data = json.loads(key.read_text())
    data.pop("sheet_id")
    data.pop("literal_grader_fields")
    key.write_text(json.dumps(data))
    write_sheet(sheet, rows)

    result = import_blind_sheet(study, sheet, key, resume=True)

    assert not result.errors
    assert len(result.grades) == len(rows)
    assert all(grade.material_sha256 is None for grade in result.grades)


@pytest.mark.parametrize("raw", [b"{broken\n", b"\xff\n", b'{"run_id":"unknown"}\n'])
def test_resume_rejects_unreadable_ledger_before_new_grades(
    resume_sheet: ResumeSheet, raw: bytes
) -> None:
    study, sheet, _key, rows = resume_sheet
    write_sheet(sheet, rows)
    study.grades_path.write_bytes(raw)

    result = CliRunner().invoke(
        app, ["grade", "import", str(sheet), "-s", str(study.root), "--resume"]
    )

    assert result.exit_code == 2, result.output
    assert "grades.jsonl" in result.output
    assert study.grades_path.read_bytes() == raw


def test_grade_import_skips_entirely_blank_full_width_rows(resume_sheet: ResumeSheet) -> None:
    study, sheet, key, rows = resume_sheet
    rows.insert(0, dict.fromkeys(SHEET_COLUMNS, " \t "))
    write_sheet(sheet, rows)

    result = import_blind_sheet(study, sheet, key)

    assert not result.errors
    assert len(result.grades) == len(rows) - 1
    assert result.skipped_blank == 1


def test_grade_import_still_checks_sheet_id_on_nonempty_unscored_rows(
    resume_sheet: ResumeSheet,
) -> None:
    study, sheet, key, rows = resume_sheet
    rows[0].update(sheet_id="", points="")
    write_sheet(sheet, rows)

    with pytest.raises(StudyError, match="different exports"):
        import_blind_sheet(study, sheet, key)
