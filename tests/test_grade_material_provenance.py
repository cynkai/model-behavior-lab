from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from mblab import scoring, validate
from mblab.agreement import summarize_agreement
from mblab.exchange import merge_records
from mblab.grading import export_blind_sheet, import_blind_sheet
from mblab.schema import ManualGrade, ManualScoring, RunRecord, Task
from mblab.scoring import score_record
from mblab.study import Study, StudyError, write_jsonl
from mblab.validate import validate_study


def fill_sheet(sheet: Path) -> None:
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["points"] = "2"
        row["grader_id"] = "grader"
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def imported_study(root: Path) -> Study:
    study = Study.load(root)
    sheet, key, _ = export_blind_sheet(study)
    fill_sheet(sheet)
    imported = import_blind_sheet(study, sheet, key)
    assert not imported.errors
    write_jsonl(study.grades_path, imported.grades)
    return Study.load(root)


def test_cli_imported_grades_cannot_follow_a_changed_rubric(manual_study: Path) -> None:
    def cli(*args: str) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "mblab", *args], capture_output=True, text=True, check=False
        )
        (manual_study / ("-".join(args[:2]) + ".log")).write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr

    cli("grade", "export", "-s", str(manual_study))
    sheet = manual_study / "grading" / "blind-sheet.csv"
    fill_sheet(sheet)
    cli("grade", "import", str(sheet), "-s", str(manual_study))
    before = (manual_study / "grades.jsonl").read_bytes()
    definition = manual_study / "experiment.yaml"
    data = yaml.safe_load(definition.read_text())
    data["tasks"][-1]["scoring"]["rubric"] = "2 = includes an explicit citation; 0 = missing"
    definition.write_text(yaml.safe_dump(data))
    output = manual_study / "analysis.json"
    cli("analyze", "-s", str(manual_study), "--json", str(output))
    result = json.loads(output.read_text())
    assert all(row["n_scored"] == 0 for row in result["conditions"])
    assert result["grading_agreement"][0]["graded_runs"] == 0
    study = Study.load(manual_study)
    record = study.records[0]
    score = score_record(study.definition.task(record.task_id), record, study.grades)
    assert score.status == "pending_manual"
    assert any(issue.code == "grade_material_mismatch" for issue in validate_study(study).errors)
    assert summarize_agreement(study)[0].graded_runs == 0
    assert study.grades_path.read_bytes() == before


def test_changed_material_excludes_only_affected_grades(manual_study: Path) -> None:
    study = imported_study(manual_study)
    record = study.records[0]
    original_task = study.definition.task(record.task_id)
    changed_task = original_task.model_copy(
        update={"scoring": original_task.scoring.model_copy(update={"rubric": "New rubric"})}
    )
    study.definition.tasks[-1] = changed_task
    fresh_sheet, fresh_key, _ = export_blind_sheet(study, manual_study / "round-two")
    fill_sheet(fresh_sheet)
    with fresh_sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["grader_id"] = "second-grader"
        row["points"] = "1"
    with fresh_sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    imported = import_blind_sheet(study, fresh_sheet, fresh_key)
    assert not imported.errors
    study.grades.extend(imported.grades)
    score = score_record(changed_task, record, study.grades)
    assert score.n_graders == 1 and score.score == 0.5
    assert score.correct is False
    agreement = summarize_agreement(study)[0]
    assert agreement.graded_runs == 6 and agreement.multi_rated_runs == 0
    assert agreement.pairs == 0


def test_spreadsheet_line_endings_preserve_material_identity(manual_study: Path) -> None:
    study = Study.load(manual_study)
    study.records[0].response_text = "First line\r\nSecond line"
    write_jsonl(study.records_path, study.records)
    study = imported_study(manual_study)
    record = study.records[0].model_copy(update={"response_text": "First line\nSecond line"})
    task = study.definition.task(record.task_id)
    assert score_record(task, record, study.grades).correct is True


@pytest.mark.parametrize("changed", ["rubric", "pass_threshold", "title", "prompt", "response"])
def test_verified_grades_require_the_original_material(manual_study: Path, changed: str) -> None:
    study = imported_study(manual_study)
    record = study.records[0]
    task = study.definition.task(record.task_id)
    assert score_record(task, record, study.grades).correct is True
    if changed in {"rubric", "pass_threshold"}:
        value = "A different rubric" if changed == "rubric" else 1
        task = task.model_copy(update={"scoring": task.scoring.model_copy(update={changed: value})})
    elif changed == "title":
        task = task.model_copy(update={"title": "Different task instruction"})
    else:
        field = "prompt_text" if changed == "prompt" else "response_text"
        record = record.model_copy(update={field: "Changed material"})
    assert score_record(task, record, study.grades).status == "pending_manual"


def test_nonmaterial_metadata_preserves_verified_grades(manual_study: Path) -> None:
    study = imported_study(manual_study)
    record = study.records[0].model_copy(update={"notes": "Corrected metadata"})
    task = study.definition.task(record.task_id).model_copy(update={"difficulty": "hard"})
    assert score_record(task, record, study.grades).correct is True
    assert study.grades[0].model_dump()["material_sha256"]


def test_legacy_sheet_and_grade_do_not_claim_verified_material(manual_study: Path) -> None:
    study = Study.load(manual_study)
    sheet, key, _ = export_blind_sheet(study)
    fill_sheet(sheet)
    key_data = json.loads(key.read_text())
    key_data.pop("sheet_id")
    key_data.pop("literal_grader_fields")
    key.write_text(json.dumps(key_data))
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.pop("sheet_id")
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = import_blind_sheet(study, sheet, key)
    assert not result.errors
    assert all("material_sha256" not in grade.model_dump() for grade in result.grades)
    record = study.records[0]
    assert score_record(study.definition.task(record.task_id), record, result.grades).correct


def test_material_digest_is_validated_and_round_trips(manual_study: Path) -> None:
    grade = imported_study(manual_study).grades[0]
    assert ManualGrade.model_validate_json(grade.model_dump_json()) == grade
    with pytest.raises(ValidationError):
        ManualGrade.model_validate({**grade.model_dump(), "material_sha256": "invalid"})


def test_mixed_legacy_and_verified_grades_keep_legacy_semantics(manual_study: Path) -> None:
    study = imported_study(manual_study)
    record = study.records[0]
    task = study.definition.task(record.task_id)
    original = next(grade for grade in study.grades if grade.run_id == record.run_id)
    legacy = original.model_copy(
        update={"material_sha256": None, "grader_id": "legacy-grader", "points": 1}
    )
    changed = task.model_copy(
        update={"scoring": task.scoring.model_copy(update={"rubric": "Changed rubric"})}
    )
    result = score_record(changed, record, [original, legacy])
    assert result.n_graders == 1 and result.score == 0.5


def test_verified_grades_preserve_record_replacement_protection(manual_study: Path) -> None:
    study = imported_study(manual_study)
    before = study.records_path.read_bytes(), study.grades_path.read_bytes()
    replacement = study.records[0].model_copy(update={"response_text": "Corrected response"})
    with pytest.raises(StudyError, match="grad"):
        merge_records(study, [replacement], replace=True, dry_run=False)
    assert (study.records_path.read_bytes(), study.grades_path.read_bytes()) == before


def test_hashing_is_skipped_for_legacy_grades_and_cached_during_validation(
    manual_study: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = imported_study(manual_study)
    original = scoring.grading_material_sha256
    hashed_runs: list[str] = []

    def tracked(task: Task, rule: ManualScoring, record: RunRecord) -> str:
        hashed_runs.append(record.run_id)
        return original(task, rule, record)

    monkeypatch.setattr(scoring, "grading_material_sha256", tracked)
    monkeypatch.setattr(validate, "grading_material_sha256", tracked)
    study.grades.extend(
        grade.model_copy(update={"grader_id": "second-grader"}) for grade in list(study.grades)
    )
    validate_study(study)
    assert len(hashed_runs) == len(study.records)
    assert len(set(hashed_runs)) == len(hashed_runs)
    for grade in study.grades:
        grade.material_sha256 = None
    hashed_runs.clear()
    validate_study(study)
    summarize_agreement(study)
    for record in study.records:
        score_record(study.definition.task(record.task_id), record, study.grades)
    assert hashed_runs == []
