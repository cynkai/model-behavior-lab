from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mblab.analysis import analyze
from mblab.comparison import compare_studies
from mblab.plan import generate_plan
from mblab.schema import ExperimentDefinition, RunPlan
from mblab.study import Study, StudyError
from mblab.validate import validate_study

from .conftest import FIXED_NOW, make_record


@pytest.mark.parametrize("existing", [False, True])
def test_comparison_rejects_same_study_root(study_dir: Path, existing: bool) -> None:
    # Given the same root, including supported in-memory study roots.
    left = Study.load(study_dir)
    if not existing:
        left = replace(left, root=study_dir / "uncreated")
    right = replace(left)
    # When / Then the direct comparison rejects duplicated evidence.
    with pytest.raises(StudyError, match="two different study directories"):
        compare_studies(left, right)


def test_comparison_rejects_case_alias_of_existing_directory(study_dir: Path) -> None:
    # Given different spellings that identify the same physical directory.
    alias = study_dir.with_name(study_dir.name.upper())
    if not alias.exists():
        pytest.skip("Requires a case-insensitive filesystem")
    assert alias.samefile(study_dir)
    # When / Then the library boundary rejects duplicated evidence too.
    with pytest.raises(StudyError, match="two different study directories"):
        compare_studies(Study.load(study_dir), Study.load(alias))


def test_keeps_outcome_denominators_separate_when_collection_is_incomplete(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given: only the right collection has an incorrect answer for T2.
    left = Study(
        tmp_path / "left",
        definition,
        plan,
        [
            make_record(definition, plan, "A:T1:r1"),
            make_record(definition, plan, "A:T1:r2", response_text="No answer line"),
            make_record(definition, plan, "A:T1:r3", response_status="refused"),
            make_record(definition, plan, "A:T2:r1", protocol_deviation="wrong selection"),
        ],
        [],
    )
    right = Study(
        tmp_path / "right",
        definition,
        plan,
        [
            make_record(definition, plan, "A:T1:r1"),
            make_record(definition, plan, "A:T2:r1", response_text="ANSWER: 2027-02-28"),
        ],
        [],
    )
    # When
    result = compare_studies(left, right)
    # Then
    a = result["conditions"][0]
    assert a["left"] == {
        "planned_runs": 18,
        "recorded_runs": 4,
        "excluded_runs": 1,
        "pending_manual": 0,
        "scored_runs": 2,
        "scored_tasks": 1,
        "task_scored_runs": {"T1": 2, "T2": 0, "T3": 0, "T4": 0, "T5": 0, "T6": 0},
        "correct_runs": 1,
        "accuracy": 0.5,
        "success_denominator": 3,
        "success_rate": pytest.approx(1 / 3),
    }
    assert a["right"]["accuracy"] == 0.5
    assert a["right"]["success_rate"] == 0.5
    assert a["right"]["scored_tasks"] == 2
    assert a["right"]["task_scored_runs"]["T2"] == 1
    assert result["total_tasks"] == 6
    assert result["left"]["recorded_runs"] == 4
    assert result["right"]["recorded_runs"] == 2
    assert [row["condition_id"] for row in result["conditions"]] == ["A", "B", "C", "D"]
    assert a["model_selection"] == "Instant"
    assert a["message_override"] is None
    assert result["conditions"][2]["message_override"] == "Pro"


def test_returns_null_rates_when_neither_study_has_observations(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given
    empty = Study(tmp_path, definition, plan, [], [])
    # When
    result = compare_studies(empty, replace(empty, root=tmp_path / "right"))
    # Then
    assert result["synthetic_data"] is False
    assert result["overlapping_included_records"] == 0
    assert result["left"]["first_recorded_at"] is None
    assert result["left"]["last_recorded_at"] is None
    assert result["left"]["client_versions"] == {}
    assert result["left"]["planned_runs"] == 72
    for condition in result["conditions"]:
        for side in ("left", "right"):
            assert condition[side]["accuracy"] is None
            assert condition[side]["success_rate"] is None
            assert condition[side]["success_denominator"] == 0
            assert condition[side]["scored_tasks"] == 0
    json.dumps(result, allow_nan=False)


def test_counts_only_matching_full_included_records(tmp_path, definition, plan):
    later = datetime(2400, 1, 1, tzinfo=UTC)
    records = [
        make_record(definition, plan, run.run_id, timestamp=later, recorded_at=later)
        for run in plan.runs[:6]
    ]
    records[1].recorded_at = None
    records[-1].protocol_deviation = "excluded"
    copies = [record.model_copy() for record in records]
    zone = FIXED_NOW.tzinfo
    copies[0].timestamp = later.astimezone(zone)
    copies[0].recorded_at = later.astimezone(zone)
    copies[2].timestamp = later + timedelta(microseconds=1)
    copies[3].recorded_at = later + timedelta(microseconds=1)
    copies[4].notes = "separate observation"

    left = Study(tmp_path / "left", definition, plan, records, [])
    right = replace(left, root=tmp_path / "right", records=list(reversed(copies)))
    result = compare_studies(left, right)

    assert result["overlapping_included_records"] == 2
    assert result["left"]["recorded_runs"] == result["right"]["recorded_runs"] == 6


def test_client_version_counts_group_missing_labels_and_preserve_raw_observations(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    labels = [" v1 ", "v1", " UNKNOWN ", "  ", "excluded-version"]
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            client_version=label,
            protocol_deviation="wrong setting" if label == "excluded-version" else None,
        )
        for run, label in zip(plan.runs, labels, strict=False)
    ]
    study = Study(tmp_path, definition, plan, records, [])
    summary = analyze(study)
    result = compare_studies(study, replace(study, root=tmp_path / "other"))

    assert summary.environment["client_versions"] == {"v1": 2, "unknown": 2, "excluded-version": 1}
    assert result["left"]["client_versions"] == {"v1": 2, "unknown": 2}
    assert summary.results["client_version"].tolist() == labels


def test_omits_pending_manual_grades_from_both_denominators(manual_study: Path) -> None:
    # Given
    study = Study.load(manual_study)
    # When
    result = compare_studies(study, replace(study, root=manual_study / "right"))
    # Then
    a = result["conditions"][0]["left"]
    assert a["recorded_runs"] == a["pending_manual"] == 3
    assert a["scored_runs"] == a["success_denominator"] == 0
    assert a["accuracy"] is None and a["success_rate"] is None
    assert a["task_scored_runs"]["T7"] == 0
    assert result["total_tasks"] == 7


def test_comparison_rejects_send_time_after_the_utc_calendar(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    record = make_record(definition, plan, "A:T1:r1", timestamp="9999-12-31T23:55:00-01:00")
    study = Study(tmp_path, definition, plan, [record], [])

    with pytest.raises(StudyError, match="UTC date range"):
        compare_studies(study, replace(study, root=tmp_path / "right"))


def test_metadata_uses_included_sent_times_and_warning_codes(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given: recorded_at is identical, but sent timestamps differ in time and offset.
    first = FIXED_NOW.astimezone(UTC)
    last = FIXED_NOW + timedelta(hours=1)
    records = [
        make_record(definition, plan, "A:T1:r1", timestamp=last, client_version="v2"),
        make_record(
            definition,
            plan,
            "A:T1:r2",
            timestamp=first,
            client_version="unknown",
            response_status="refused",
        ),
        make_record(
            definition,
            plan,
            "A:T1:r3",
            timestamp="0001-01-01T00:05:00+01:00",
            client_version="excluded-version",
            protocol_deviation="wrong selection",
        ),
    ]
    study = Study(tmp_path, definition, plan, records, [])
    warnings = validate_study(study).warnings
    # When
    result = compare_studies(study, replace(study, root=tmp_path / "right"))
    # Then
    summary = result["left"]
    assert summary["first_recorded_at"] == first.isoformat()
    assert summary["last_recorded_at"] == last.astimezone(UTC).isoformat()
    assert summary["client_versions"] == {"unknown": 1, "v2": 1}
    assert summary["warnings"]["unknown_client_version"] == 1
    assert sum(summary["warnings"].values()) == len(warnings)
    assert summary["definition_sha256"] == definition.sha256()
    encoded = json.dumps(result, allow_nan=False)
    for record in records:
        assert record.run_id not in encoded
        assert record.prompt_text not in encoded
        assert record.response_text not in encoded
    assert result["overlapping_included_records"] == 2
    assert set(result) == {
        "synthetic_data",
        "overlapping_included_records",
        "total_tasks",
        "left",
        "right",
        "conditions",
    }


def test_marks_comparison_when_records_are_synthetic(
    tmp_path: Path, definition: ExperimentDefinition
) -> None:
    # Given
    definition = definition.model_copy(update={"demo": True})
    plan = generate_plan(definition, now=FIXED_NOW)
    record = make_record(definition, plan, "A:T1:r1", data_origin="synthetic")
    synthetic = Study(tmp_path, definition, plan, [record], [])
    # When
    result = compare_studies(synthetic, replace(synthetic, root=tmp_path / "right"))
    # Then
    assert result["synthetic_data"] is True


def test_refuses_validation_errors_before_returning_counts(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given
    record = make_record(definition, plan, "A:T1:r1")
    invalid = Study(tmp_path, definition, plan, [record, record], [])
    valid = Study(tmp_path / "right", definition, plan, [], [])
    # When / Then
    with pytest.raises(StudyError):
        compare_studies(invalid, valid)
