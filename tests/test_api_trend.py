from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, timedelta
from pathlib import Path

import pytest

from mblab.api_trend import summarize_api_trend
from mblab.plan import generate_plan
from mblab.schema import ApiReported, ManualScoring, RunRecord
from mblab.study import Study, StudyError, parse_definition, template_text
from mblab.validate import validate_study

from .conftest import FIXED_NOW, make_record


@pytest.fixture
def api_study(tmp_path: Path) -> Study:
    definition = parse_definition(template_text("openai-reasoning-effort"))
    return Study(tmp_path, definition, generate_plan(definition, now=FIXED_NOW), [], [])


def _record(study: Study, run_id: str, reported: ApiReported | None) -> RunRecord:
    return make_record(
        study.definition,
        study.require_plan(),
        run_id,
        latency_method="client_timer",
        confounders={},
        api_reported=reported,
    )


def test_returned_ids_remain_verbatim_and_only_known_windows_overlap(api_study: Study) -> None:
    # All three unknown-model observations lack a usable returned ID.
    labels = [" unknown ", "unknown", "unknown", "B", "B", " A", None, " \t", None]
    hours = [3, 1, 3, 3, 4, 6, 0, 5, 7]
    for index, (label, hour) in enumerate(zip(labels, hours, strict=True)):
        run_id = api_study.require_plan().runs[index].run_id
        reported = ApiReported(model=label) if index != len(labels) - 1 else None
        record = _record(api_study, run_id, reported)
        time = FIXED_NOW + timedelta(hours=hour)
        record.timestamp = time if index % 2 else time.astimezone(UTC)
        api_study.records.append(record)
    api_study.records.reverse()

    trend = summarize_api_trend(api_study)

    assert [(row["returned_model"], row["included_runs"]) for row in trend["models"]] == [
        ("unknown", 2),
        (" unknown ", 1),
        ("B", 2),
        (" A", 1),
        (None, 3),
    ]
    assert trend["overlapping_models"] == [
        ["unknown", " unknown "],
        ["unknown", "B"],
        [" unknown ", "B"],
    ]
    assert trend["models"][0]["first_recorded_at"] == "2026-11-19T02:00:00+00:00"
    assert trend["models"][0]["last_recorded_at"] == "2026-11-19T04:00:00+00:00"
    assert trend["models"][-1]["conditions"][0]["requested_effort"] == "low"
    json.dumps(trend, allow_nan=False)


def test_condition_outcomes_include_failures_and_hold_pending_manual_grades(
    api_study: Study,
) -> None:
    task = api_study.definition.task("T6")
    task.scoring = ManualScoring(method="manual", rubric="grade", max_points=2, pass_threshold=2)
    task.answer_examples = None
    api_study.plan = generate_plan(api_study.definition, now=FIXED_NOW)
    reported = ApiReported(model="returned")
    for run_id in ["L:T1:r1", "L:T1:r2", "L:T1:r3", "L:T2:r1", "L:T2:r2", "L:T6:r1", "M:T3:r1"]:
        api_study.records.append(_record(api_study, run_id, reported))
    api_study.records[1].response_text = "no parseable answer"
    api_study.records[2].response_status = "refused"
    api_study.records[3].response_status = "error"
    api_study.records[4].response_status = "incomplete"
    excluded = _record(api_study, "L:T2:r3", ApiReported(model="excluded-only"))
    excluded.protocol_deviation = "private deviation"
    api_study.records.append(excluded)

    trend = summarize_api_trend(api_study)

    assert (trend["planned_runs"], trend["recorded_runs"], trend["excluded_runs"]) == (54, 8, 1)
    (model,) = trend["models"]
    assert model["included_runs"] == 7
    low, medium, high = model["conditions"]
    assert low == {
        "condition_id": "L",
        "included_runs": 6,
        "pending_manual": 1,
        "scored_runs": 2,
        "correct_runs": 1,
        "accuracy": 0.5,
        "success_denominator": 5,
        "success_rate": 0.2,
        "scored_tasks": 1,
        "task_scored_runs": {"T1": 2, "T2": 0, "T3": 0, "T4": 0, "T5": 0, "T6": 0},
        "requested_effort": "low",
        "missing_echoed_effort": 6,
        "mismatched_echoed_effort": 0,
    }
    assert medium["accuracy"] == medium["success_rate"] == 1
    assert medium["task_scored_runs"]["T3"] == 1
    assert high["accuracy"] is high["success_rate"] is None


def test_reports_condition_effort_and_metadata_composition_for_included_runs(
    api_study: Study,
) -> None:
    cases = [
        ("L:T1:r1", "low", "default", "sdk-v1"),
        ("L:T1:r2", "HIGH", "priority", "sdk-v2"),
        ("M:T1:r1", " ", "unknown", " unknown "),
        ("M:T1:r2", None, "default", "openai-python unknown"),
        ("M:T1:r3", "medium ", None, "  "),
        ("H:T1:r1", "high", " ", "sdk-v2"),
    ]
    for run_id, echo, tier, sdk in cases:
        reported = ApiReported(model="m", reasoning_effort=echo, service_tier=tier)
        record = _record(api_study, run_id, reported)
        record.client_version = sdk
        api_study.records.append(record)
    excluded = _record(api_study, "H:T1:r2", ApiReported(model="m", service_tier="excluded-tier"))
    excluded.protocol_deviation = "private deviation"
    api_study.records.append(excluded)

    trend = summarize_api_trend(api_study)

    (model,) = trend["models"]
    assert [
        (row["requested_effort"], row["missing_echoed_effort"], row["mismatched_echoed_effort"])
        for row in model["conditions"]
    ] == [("low", 0, 1), ("medium", 2, 1), ("high", 0, 0)]
    assert model["sdk_versions"] == {"counts": {"sdk-v1": 1, "sdk-v2": 2}, "missing_runs": 3}
    assert model["service_tiers"] == {
        "counts": {"default": 2, "priority": 1, "unknown": 1},
        "missing_runs": 2,
    }


def test_discloses_only_registered_settings_counts_and_warning_codes(api_study: Study) -> None:
    definition = api_study.definition
    assert definition.api is not None
    definition.api.model = "requested-alias"
    definition.api.max_output_tokens = None
    definition.demo = True
    api_study.plan = generate_plan(definition, now=FIXED_NOW)
    reported = ApiReported(
        response_id="private-id", refusal="private-refusal", error="private-error"
    )
    record = _record(api_study, "L:T1:r1", reported)
    record.notes = "private-note"
    record.response_text = "private-text"
    record.recorded_by = "private-name"
    record.data_origin = "synthetic"
    api_study.records = [record]
    expected_warnings = Counter(issue.code for issue in validate_study(api_study).warnings)

    trend = summarize_api_trend(api_study)

    assert (trend["requested_model"], trend["max_output_tokens"]) == ("requested-alias", None)
    assert trend["synthetic_data"] is True
    assert trend["models"][0]["returned_model"] is None
    assert trend["warnings"] == expected_warnings
    assert trend["definition_sha256"] == definition.sha256()
    encoded = json.dumps(trend, allow_nan=False)
    for secret in ["private-", str(api_study.root), record.run_id, record.prompt_text]:
        assert secret not in encoded


def test_repeated_response_ids_across_included_cohorts_are_rejected_privately(
    api_study: Study,
) -> None:
    api_study.records = [
        _record(api_study, "L:T1:r1", ApiReported(model="a", response_id="private-id")),
        _record(api_study, "M:T1:r2", ApiReported(model="b", response_id=" private-id ")),
    ]

    with pytest.raises(StudyError, match="duplicate response ID") as caught:
        summarize_api_trend(api_study)

    assert "private-id" not in str(caught.value)


def test_an_excluded_copy_and_blank_ids_do_not_duplicate_observations(api_study: Study) -> None:
    ids = ["", None, " ", "same", "same"]
    for index, response_id in enumerate(ids):
        run_id = api_study.require_plan().runs[index].run_id
        api_study.records.append(_record(api_study, run_id, ApiReported(response_id=response_id)))
    api_study.records[-1].protocol_deviation = "excluded copy"

    trend = summarize_api_trend(api_study)

    assert trend["recorded_runs"] == 5
    assert trend["excluded_runs"] == 1
    assert trend["models"][0]["included_runs"] == 4


@pytest.mark.parametrize(
    "problem", ["manual", "pilot", "unregistered", "snapshot", "prompt", "mixed_origin"]
)
def test_registration_and_validation_gates_apply_to_api_trends(
    api_study: Study, problem: str
) -> None:
    if problem == "manual":
        api_study.definition = parse_definition(template_text())
        api_study.plan = generate_plan(api_study.definition, now=FIXED_NOW)
    elif problem == "pilot":
        api_study.definition.pilot = True
        api_study.plan = generate_plan(api_study.definition, now=FIXED_NOW)
    elif problem == "unregistered":
        api_study.plan = None
    elif problem == "snapshot":
        api_study.require_plan().definition_snapshot["title"] = "private-title"
    else:
        record = _record(api_study, "L:T1:r1", None)
        if problem == "prompt":
            record.prompt_text = "private-prompt"
        else:
            record.data_origin = "synthetic"
        api_study.records = [record]

    with pytest.raises(StudyError) as caught:
        summarize_api_trend(api_study)

    assert "private-" not in str(caught.value)
