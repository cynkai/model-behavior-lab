from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, timedelta
from pathlib import Path

import pytest

from mblab.plan import generate_plan
from mblab.schema import ExperimentDefinition, RunPlan
from mblab.study import Study, StudyError
from mblab.trend import summarize_trend
from mblab.validate import validate_study

from .conftest import FIXED_NOW, make_record


def test_trend_rejects_send_time_before_the_utc_calendar(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    record = make_record(definition, plan, "A:T1:r1", timestamp="0001-01-01T00:05:00+01:00")
    study = Study(tmp_path, definition, plan, [record], [])

    with pytest.raises(StudyError, match="UTC date range"):
        summarize_trend(study)


def test_separates_scoring_and_success_when_runs_are_missing_or_failed(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given
    records = [
        make_record(definition, plan, "A:T1:r1"),
        make_record(definition, plan, "A:T1:r2", response_text="No answer line"),
        make_record(definition, plan, "A:T1:r3", response_status="refused"),
        make_record(definition, plan, "A:T2:r1", response_status="error"),
        make_record(definition, plan, "A:T2:r2", response_status="incomplete"),
        make_record(definition, plan, "A:T2:r3", protocol_deviation="wrong selection"),
    ]
    # When
    result = summarize_trend(Study(tmp_path, definition, plan, records, []))
    # Then
    assert (result["planned_runs"], result["recorded_runs"], result["excluded_runs"]) == (72, 6, 1)
    cohort = result["versions"][0]
    assert cohort["included_runs"] == 5
    assert cohort["conditions"][0] == {
        "condition_id": "A",
        "included_runs": 5,
        "pending_manual": 0,
        "scored_runs": 2,
        "correct_runs": 1,
        "accuracy": 0.5,
        "success_denominator": 5,
        "success_rate": 0.2,
        "scored_tasks": 1,
        "task_scored_runs": {"T1": 2, "T2": 0, "T3": 0, "T4": 0, "T5": 0, "T6": 0},
    }
    assert [row["condition_id"] for row in cohort["conditions"]] == ["A", "B", "C", "D"]
    empty = cohort["conditions"][1]
    assert empty["included_runs"] == empty["success_denominator"] == empty["scored_runs"] == 0
    assert empty["accuracy"] is None and empty["success_rate"] is None


def test_excludes_pending_manual_grades_from_denominators(manual_study: Path) -> None:
    # Given
    study = Study.load(manual_study)
    # When
    result = summarize_trend(study)
    # Then
    row = result["versions"][0]["conditions"][0]
    assert row["pending_manual"] == row["included_runs"] == 3
    assert row["scored_runs"] == row["success_denominator"] == row["scored_tasks"] == 0
    assert row["accuracy"] is None and row["success_rate"] is None
    assert row["task_scored_runs"]["T7"] == 0


def test_normalizes_unknown_labels_and_excludes_deviation_versions(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given: unknown is chronologically first but must be listed last.
    labels = ["  UnKnOwN  ", " ", " v2 ", "v2", "V2", "excluded"]
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            client_version=label,
            timestamp=FIXED_NOW + timedelta(hours=index),
            protocol_deviation="wrong selection" if label == "excluded" else None,
        )
        for index, (run, label) in enumerate(zip(plan.runs, labels, strict=False))
    ]
    # When
    result = summarize_trend(Study(tmp_path, definition, plan, records, []))
    # Then
    assert [(row["client_version"], row["included_runs"]) for row in result["versions"]] == [
        ("v2", 2),
        ("V2", 1),
        (None, 2),
    ]
    assert result["overlapping_versions"] == []


def test_detects_inclusive_interleaving_windows_in_utc(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given: vA spans vB; vC begins exactly when vA ends, with mixed offsets.
    observations = [("vA", 0), ("vA", 4), ("vB", 1), ("vB", 3), ("vC", 4), ("vD", 5)]
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            client_version=version,
            timestamp=(FIXED_NOW + timedelta(hours=hour)).astimezone(UTC)
            if index % 2
            else FIXED_NOW + timedelta(hours=hour),
        )
        for index, (run, (version, hour)) in enumerate(zip(plan.runs, observations, strict=False))
    ]
    # When
    result = summarize_trend(Study(tmp_path, definition, plan, list(reversed(records)), []))
    # Then
    assert [row["client_version"] for row in result["versions"]] == ["vA", "vB", "vC", "vD"]
    assert result["overlapping_versions"] == [["vA", "vB"], ["vA", "vC"]]
    assert result["versions"][0]["first_recorded_at"] == "2026-11-19T01:00:00+00:00"
    assert result["versions"][0]["last_recorded_at"] == "2026-11-19T05:00:00+00:00"


def test_breaks_equal_start_time_ties_by_version_label(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given
    records = [
        make_record(definition, plan, run.run_id, client_version=label, timestamp=FIXED_NOW)
        for run, label in zip(plan.runs, ["z", "a", "unknown"], strict=False)
    ]
    # When
    result = summarize_trend(Study(tmp_path, definition, plan, records, []))
    # Then
    assert [row["client_version"] for row in result["versions"]] == ["a", "z", None]
    assert result["overlapping_versions"] == [["a", "z"]]


def test_empty_study_has_planned_totals_without_invented_cohorts(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given
    study = Study(tmp_path, definition, plan, [], [])
    # When
    result = summarize_trend(study)
    # Then
    assert result["planned_runs"] == 72
    assert result["recorded_runs"] == result["excluded_runs"] == 0
    assert result["versions"] == result["overlapping_versions"] == []
    assert result["total_tasks"] == 6
    json.dumps(result, allow_nan=False)


def test_returns_warning_codes_without_private_record_contents(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given
    record = make_record(
        definition, plan, "A:T1:r1", client_version="unknown", notes="private-note"
    )
    study = Study(tmp_path / "private-study-path", definition, plan, [record], [])
    expected = Counter(issue.code for issue in validate_study(study).warnings)
    # When
    result = summarize_trend(study)
    # Then
    assert result["warnings"] == expected
    assert result["warnings"]["unknown_client_version"] == 1
    assert "missing_runs" not in result["warnings"]
    assert result["definition_sha256"] == definition.sha256()
    encoded = json.dumps(result, allow_nan=False)
    for secret in [
        record.run_id,
        record.prompt_text,
        record.response_text,
        record.notes,
        str(study.root),
    ]:
        assert secret not in encoded


def test_marks_synthetic_data(tmp_path: Path, definition: ExperimentDefinition) -> None:
    # Given
    definition = definition.model_copy(update={"demo": True})
    plan = generate_plan(definition, now=FIXED_NOW)
    record = make_record(definition, plan, "A:T1:r1", data_origin="synthetic")
    # When
    result = summarize_trend(Study(tmp_path, definition, plan, [record], []))
    # Then
    assert result["synthetic_data"] is True


def test_rejects_duplicate_records_before_returning_counts(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Given
    record = make_record(definition, plan, "A:T1:r1")
    study = Study(tmp_path, definition, plan, [record, record], [])
    # When / Then
    with pytest.raises(StudyError):
        summarize_trend(study)


@pytest.mark.parametrize("field,value", [("pilot", True), ("execution_method", "official_api")])
def test_rejects_ineligible_studies(
    tmp_path: Path, definition: ExperimentDefinition, field: str, value: str | bool
) -> None:
    # Given
    definition = definition.model_copy(update={field: value})
    study = Study(tmp_path, definition, None, [], [])
    # When / Then
    with pytest.raises(StudyError):
        summarize_trend(study)


def test_rejects_an_unregistered_study(tmp_path: Path, definition: ExperimentDefinition) -> None:
    # Given
    study = Study(tmp_path, definition, None, [], [])
    # When / Then
    with pytest.raises(StudyError):
        summarize_trend(study)
