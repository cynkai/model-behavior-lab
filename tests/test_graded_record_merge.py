from __future__ import annotations

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import merge_records
from mblab.schema import ManualGrade
from mblab.study import Study, StudyError, write_jsonl

from .conftest import FIXED_NOW, make_record


@pytest.fixture
def graded_study(manual_study):
    study = Study.load(manual_study)
    grade = ManualGrade(
        run_id=study.records[0].run_id,
        points=2,
        max_points=2,
        grader_id="g1",
        blind=True,
        graded_at=FIXED_NOW,
    )
    # A grade was imported after the caller loaded the study.
    write_jsonl(study.grades_path, [grade])
    return study


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("field", ["prompt_text", "response_text", "declared deviation"])
def test_import_rejects_batch_changing_graded_material(graded_study, tmp_path, dry_run, field):
    study = graded_study
    original = study.records[0]
    added = make_record(study.definition, study.require_plan(), "B:T7:r1")
    incoming = tmp_path / "incoming.jsonl"
    change = (
        {"prompt_text": "new material", "protocol_deviation": "wrong question"}
        if field == "declared deviation"
        else {field: "new material"}
    )
    write_jsonl(incoming, [added, original.model_copy(update=change)])
    records_before = study.records_path.read_bytes()
    grades_before = study.grades_path.read_bytes()
    backup = study.records_path.with_suffix(".jsonl.bak")
    backup.write_bytes(b"earlier backup\n")

    args = ["import", str(incoming), "-s", str(study.root), "--replace"]
    result = CliRunner().invoke(app, [*args, "--dry-run"] if dry_run else args)

    assert result.exit_code == 2, result.output
    assert original.run_id in result.output and "grade" in result.output
    assert study.records_path.read_bytes() == records_before
    assert study.grades_path.read_bytes() == grades_before
    assert backup.read_bytes() == b"earlier backup\n"


@pytest.mark.parametrize("originals", ["missing", "conflicting", "ambiguous", "other_task"])
def test_merge_requires_a_unique_matching_original_for_a_graded_id(graded_study, originals):
    study = graded_study
    original = study.records[0]
    copies = {
        "missing": [],
        "conflicting": [original.model_copy(update={"response_text": "other response"}), original],
        "ambiguous": [original, original],
        "other_task": [original.model_copy(update={"task_id": "T1"})],
    }[originals]
    write_jsonl(study.records_path, copies)
    before = study.records_path.read_bytes()

    with pytest.raises(StudyError, match=original.run_id):
        merge_records(study, [original], replace=bool(copies), dry_run=False)

    assert study.records_path.read_bytes() == before
    assert not study.records_path.with_suffix(".jsonl.bak").exists()


def test_merge_accepts_metadata_correction_and_ungraded_response_change(graded_study):
    study = graded_study
    graded, ungraded = study.records[:2]
    corrected = graded.model_copy(update={"notes": "verified timestamp"})
    changed = ungraded.model_copy(update={"response_text": "corrected transcript"})
    grades_before = study.grades_path.read_bytes()

    result = merge_records(study, [corrected, changed], replace=True, dry_run=False)

    assert result.replaced == [graded.run_id, ungraded.run_id]
    assert study.records[:2] == [corrected, changed]
    assert study.grades_path.read_bytes() == grades_before


@pytest.mark.parametrize("corrupt", [b"{truncated", b'{"run_id":null}'])
def test_unidentified_grades_block_an_unverifiable_addition(graded_study, corrupt):
    study = graded_study
    study.grades_path.write_bytes(corrupt)
    added = make_record(study.definition, study.require_plan(), "B:T7:r1")
    before = study.records_path.read_bytes()

    with pytest.raises(StudyError, match=r"grades\.jsonl"):
        merge_records(study, [added], replace=False, dry_run=False)

    assert study.records_path.read_bytes() == before
    assert study.grades_path.read_bytes() == corrupt


def test_damaged_grade_with_known_id_only_protects_its_own_material(graded_study):
    study = graded_study
    graded, ungraded = study.records[:2]
    study.grades_path.write_text('{"run_id":"' + graded.run_id + '"}\n', encoding="utf-8")
    changed = ungraded.model_copy(update={"response_text": "corrected transcript"})
    result = merge_records(study, [changed], replace=True, dry_run=False)
    assert result.replaced == [ungraded.run_id]

    with pytest.raises(StudyError, match=graded.run_id):
        merge_records(study, [graded.model_copy(update={"prompt_text": "new"})], True, False)


def test_unidentified_grade_allows_verifiable_metadata_corrections(graded_study):
    study = graded_study
    study.grades_path.write_bytes(b"damaged\xff\n")
    corrected = study.records[0].model_copy(update={"notes": "timing checked"})

    result = merge_records(study, [corrected], replace=True, dry_run=False)

    assert result.replaced == [corrected.run_id]
    assert study.records[0] == corrected
    assert study.grades_path.read_bytes() == b"damaged\xff\n"


@pytest.mark.parametrize(
    ("prompt", "answer", "accepted"),
    [
        ("a\nb", "a\nb\nc", True),
        ("a b", "a\nb\nc", False),
        ("a\nb", "a\nb\nc ", False),
    ],
)
def test_graded_text_comparison_allows_only_newline_conversion(
    graded_study, prompt, answer, accepted
):
    study = graded_study
    original = study.records[0].model_copy(
        update={"prompt_text": "a\rb", "response_text": "a\r\nb\rc"}
    )
    write_jsonl(study.records_path, [original])
    changed = original.model_copy(update={"prompt_text": prompt, "response_text": answer})
    if accepted:
        result = merge_records(study, [changed], replace=True, dry_run=False)
        assert result.replaced == [changed.run_id]
    else:
        with pytest.raises(StudyError, match=changed.run_id):
            merge_records(study, [changed], replace=True, dry_run=False)
