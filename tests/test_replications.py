from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, assert_never
from zoneinfo import ZoneInfo

import pytest

from mblab import replications
from mblab.comparison import Counts, StudySummary, compare_studies, summarize_study
from mblab.comparison_protocol import validate_manual_study
from mblab.plan import generate_plan
from mblab.replications import summarize_replications
from mblab.schema import ExperimentDefinition
from mblab.study import Study, StudyError
from mblab.validate import ValidationReport

from .conftest import FIXED_NOW, make_record


@pytest.fixture
def collections(tmp_path: Path, definition: ExperimentDefinition) -> list[Study]:
    studies = []
    for index in range(4):
        current = definition.model_copy(deep=True)
        studies.append(
            Study(tmp_path / str(index), current, generate_plan(current, now=FIXED_NOW), [], [])
        )
    return studies


def test_uses_unweighted_rates_and_separate_coverage(collections: list[Study]) -> None:
    # Given: accuracy is 1, 1/2, null, null; success is 1, 1/3, 0, null.
    first, second, third, _ = collections
    first.records = [make_record(first.definition, first.require_plan(), "A:T1:r1")]
    second.records = [
        make_record(second.definition, second.require_plan(), "A:T1:r2"),
        make_record(second.definition, second.require_plan(), "A:T2:r1", response_text="bad"),
        make_record(second.definition, second.require_plan(), "A:T2:r2", response_status="refused"),
        make_record(
            second.definition, second.require_plan(), "A:T1:r3", protocol_deviation="excluded"
        ),
    ]
    third.records = [
        make_record(third.definition, third.require_plan(), "A:T2:r3", response_status="error")
    ]
    # When
    result = summarize_replications(collections)
    # Then
    a = result["conditions"][0]
    assert a["accuracy"] == {
        "median": 0.75,
        "min": 0.5,
        "max": 1.0,
        "studies_with_rate": 2,
        "studies_without_rate": 2,
    }
    assert a["success_rate"] == {
        "median": pytest.approx(1 / 3),
        "min": 0.0,
        "max": 1.0,
        "studies_with_rate": 3,
        "studies_without_rate": 1,
    }
    counts = a["studies"][1]["counts"]
    assert counts["recorded_runs"] == 4
    assert counts["excluded_runs"] == 1
    assert counts["scored_runs"] == 2
    assert counts["success_denominator"] == 3
    assert counts["scored_tasks"] == 2
    assert counts["task_scored_runs"] == {"T1": 1, "T2": 1, "T3": 0, "T4": 0, "T5": 0, "T6": 0}
    assert [study["study_index"] for study in result["studies"]] == [1, 2, 3, 4]
    assert [study["recorded_runs"] for study in result["studies"]] == [1, 4, 1, 0]
    assert len({study["experiment_id"] for study in result["studies"]}) == 1
    assert result["independence_verified"] is False
    assert result["total_studies"] == 4 and result["total_tasks"] == 6
    assert result["conditions"][1]["accuracy"] == {
        "median": None,
        "min": None,
        "max": None,
        "studies_with_rate": 0,
        "studies_without_rate": 4,
    }
    encoded = json.dumps(result, allow_nan=False)
    for study in collections:
        assert str(study.root) not in encoded
        for record in study.records:
            assert record.run_id not in encoded
            assert record.prompt_text not in encoded
            assert record.response_text not in encoded


def test_keeps_pending_manual_grades_out_of_both_rates(manual_study: Path) -> None:
    # Given
    first = Study.load(manual_study)
    second = Study(manual_study.parent / "empty", first.definition, first.plan, [], [])
    # When
    result = summarize_replications([first, second])
    # Then
    a = result["conditions"][0]
    assert a["studies"][0]["counts"]["pending_manual"] == 3
    assert a["accuracy"]["studies_without_rate"] == 2
    assert a["success_rate"]["studies_without_rate"] == 2
    assert a["accuracy"]["median"] is None
    assert a["success_rate"]["median"] is None


@pytest.mark.parametrize("count", [0, 1])
def test_rejects_fewer_than_two_collections(collections: list[Study], count: int) -> None:
    # Given / When / Then
    with pytest.raises(StudyError, match="at least two"):
        summarize_replications(collections[:count])


@pytest.mark.parametrize("alias", [False, True])
def test_rejects_duplicate_resolved_directories(collections: list[Study], alias: bool) -> None:
    # Given
    first, second = collections[:2]
    first.root.mkdir()
    if alias:
        second.root.symlink_to(first.root, target_is_directory=True)
    else:
        second.root = first.root / "."
    # When / Then
    with pytest.raises(StudyError, match="Studies 1/2") as caught:
        summarize_replications([first, second])
    assert str(first.root) not in str(caught.value)


@pytest.mark.parametrize("partial", [False, True])
def test_rejects_canonical_overlap_between_any_pair(
    collections: list[Study], partial: bool
) -> None:
    # Given: collection 1 is empty; 2 and 3 overlap despite key and record order.
    second, third = collections[1:3]
    second.records = [
        make_record(second.definition, second.require_plan(), "A:T1:r1"),
        make_record(second.definition, second.require_plan(), "A:T2:r1"),
    ]
    payloads = [record.model_dump(mode="json") for record in reversed(second.records)]
    for payload in payloads:
        payload["confounders"] = dict(reversed(payload["confounders"].items()))
    third.records = [
        type(second.records[0]).model_validate_json(json.dumps(dict(reversed(payload.items()))))
        for payload in payloads
    ]
    if partial:
        third.records.pop()
    # When / Then
    with pytest.raises(StudyError, match="Studies 2/3") as caught:
        summarize_replications(collections)
    assert str(second.root) not in str(caught.value)
    assert second.records[0].run_id not in str(caught.value)
    assert second.records[0].response_text not in str(caught.value)


@pytest.mark.parametrize(
    ("left_time", "right_time"),
    [
        ("0001-01-01T00:05:00.000001+01:00", "0001-01-01T01:05:00.000001+02:00"),
        ("9999-12-31T23:55:00.999999-01:00", "9999-12-31T22:55:00.999999-02:00"),
    ],
)
def test_equivalent_recording_times_beyond_utc_calendar_overlap(collections, left_time, right_time):
    first, second = collections[:2]
    for study, stamp in [(first, left_time), (second, right_time)]:
        study.records = [
            make_record(study.definition, study.require_plan(), "A:T1:r1", recorded_at=stamp)
        ]
    with pytest.raises(StudyError, match="Studies 1/2: identical included record payloads overlap"):
        summarize_replications(collections)


@pytest.mark.parametrize("field", ["latency_seconds", "thinking_seconds"])
def test_duration_overlap_ignores_only_the_sign_of_zero(
    collections: list[Study], field: str
) -> None:
    first, second = collections[:2]
    original = make_record(
        first.definition,
        first.require_plan(),
        "A:T1:r1",
        latency_seconds=0.0,
        thinking_indicator="shown",
        thinking_seconds=0.0,
    )
    first.records = [original]
    copy = original.model_copy(update={field: -0.0})
    second.records = [copy]
    before = copy.model_dump_json()
    assert compare_studies(first, second)["overlapping_included_records"] == 1
    with pytest.raises(StudyError, match="identical included record payloads overlap"):
        summarize_replications([first, second])
    assert copy.model_dump_json() == before

    for distinct in (1e-12, None):
        payload = original.model_dump() | {field: distinct}
        if field == "latency_seconds" and distinct is None:
            payload.update(latency_method="not_measured", latency_confidence=None)
        second.records = [type(original).model_validate(payload)]
        assert compare_studies(first, second)["overlapping_included_records"] == 0
        assert summarize_replications([first, second])["total_studies"] == 2


def test_repeated_local_hour_matches_only_the_same_instant(collections):
    first, second = collections[:2]
    wall_time = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/New_York"))
    first.records = [
        make_record(first.definition, first.require_plan(), "A:T1:r1", timestamp=wall_time)
    ]
    second.records = [first.records[0].model_copy(update={"timestamp": wall_time.replace(fold=1)})]
    assert (
        summarize_replications(collections)["conditions"][0]["accuracy"]["studies_with_rate"] == 2
    )

    second.records[0].timestamp = wall_time.astimezone(UTC)
    with pytest.raises(StudyError, match="Studies 1/2: identical included record payloads overlap"):
        summarize_replications(collections)


def test_rejects_case_alias_of_existing_directory(collections: list[Study]) -> None:
    # Given: resolve preserves the spelling on case-insensitive filesystems.
    first, second = collections[:2]
    first.root = first.root.parent / "CaseStudy"
    second.root = first.root.with_name("casestudy")
    first.root.mkdir()
    if not second.root.exists():
        pytest.skip("Requires a case-insensitive filesystem")
    assert first.root.samefile(second.root)
    # When / Then
    with pytest.raises(StudyError, match="Studies 1/2"):
        summarize_replications([first, second])


def test_allows_shared_ids_answers_and_excluded_payloads(collections: list[Study]) -> None:
    # Given: included records differ only in client version; excluded records match.
    for index, study in enumerate(collections):
        study.records = [
            make_record(
                study.definition, study.require_plan(), "A:T1:r1", client_version=str(index)
            ),
            make_record(
                study.definition, study.require_plan(), "A:T1:r2", protocol_deviation="excluded"
            ),
        ]
    # When
    result = summarize_replications(collections)
    # Then
    assert result["conditions"][0]["accuracy"]["studies_with_rate"] == 4
    assert [study["client_versions"] for study in result["studies"]] == [
        {str(index): 1} for index in range(4)
    ]


@pytest.mark.parametrize("problem", ["pilot", "api", "no_plan", "protocol", "mixed_origin"])
def test_rejects_ineligible_collections_with_safe_indexes(
    collections: list[Study],
    problem: Literal["pilot", "api", "no_plan", "protocol", "mixed_origin"],
) -> None:
    # Given
    study = collections[-1]
    match problem:
        case "pilot":
            study.definition.pilot = True
        case "api":
            study.definition.execution_method = "official_api"
        case "no_plan":
            study.plan = None
        case "protocol":
            study.definition.tasks[0].prompt = "private input"
            study.plan = generate_plan(study.definition, now=FIXED_NOW)
        case "mixed_origin":
            study.definition.demo = True
            study.plan = generate_plan(study.definition, now=FIXED_NOW)
        case unreachable:
            assert_never(unreachable)
    # When / Then
    with pytest.raises(StudyError, match=r"Study 4|Studies 1/4") as caught:
        summarize_replications(collections)
    assert "private input" not in str(caught.value)
    assert str(study.root) not in str(caught.value)


def test_accepts_compatible_order_metadata_and_sample_size_changes(
    collections: list[Study],
) -> None:
    # Given
    other = collections[-1]
    other.definition.repetitions = 1
    other.definition.platform = "Different platform"
    other.definition.conditions.reverse()
    other.definition.tasks.reverse()
    other.plan = generate_plan(other.definition, seed=77, now=FIXED_NOW)
    for study in collections:
        study.definition.demo = True
        study.plan = generate_plan(study.definition, now=FIXED_NOW)
    # When
    result = summarize_replications(collections)
    # Then
    assert result["synthetic_data"] is True
    assert result["studies"][-1]["platform"] == "Different platform"
    assert [study["planned_runs"] for study in result["studies"]] == [72, 72, 72, 24]
    assert [condition["condition_id"] for condition in result["conditions"]] == ["A", "B", "C", "D"]


@pytest.mark.parametrize("shared_tasks", [False, True])
def test_validates_and_analyzes_each_collection_once(
    collections: list[Study], monkeypatch: pytest.MonkeyPatch, shared_tasks: bool
) -> None:
    # Given: instrument the real operations without replacing their behavior.
    validations: list[Path] = []
    analyses: list[Path] = []

    def validate(study: Study, label: str) -> ValidationReport:
        validations.append(study.root)
        return validate_manual_study(study, label)

    def summarize(
        study: Study, report: ValidationReport, **kwargs
    ) -> tuple[StudySummary, dict[str, Counts]]:
        analyses.append(study.root)
        return summarize_study(study, report, **kwargs)

    monkeypatch.setattr(replications, "validate_manual_study", validate)
    monkeypatch.setattr(replications, "summarize_study", summarize)
    # When
    summarize_replications(collections, shared_tasks=shared_tasks)
    # Then
    assert validations == [study.root for study in collections]
    assert analyses == [study.root for study in collections]
