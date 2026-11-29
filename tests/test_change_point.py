from collections import Counter
from datetime import UTC, timedelta
from pathlib import Path

import pytest

from mblab.analysis import analyze
from mblab.change_point import summarize_change_point
from mblab.plan import generate_plan
from mblab.schema import ApiReported, ManualGrade
from mblab.study import Study, StudyError, parse_definition, template_text
from mblab.validate import validate_study

from .conftest import FIXED_NOW, make_record


def test_condition_denominators_match_analysis_including_graded_and_ungraded(manual_study: Path):
    study = Study.load(manual_study)
    plan = study.require_plan()
    study.records = [
        make_record(
            study.definition, plan, run_id, timestamp=FIXED_NOW + timedelta(hours=i), **fields
        )
        for i, (run_id, fields) in enumerate(
            [
                ("A:T7:r1", {}),
                ("A:T7:r2", {}),  # pending
                ("A:T1:r1", {"response_text": "missing answer line"}),
                ("A:T1:r2", {"response_status": "refused"}),
                ("A:T2:r1", {"response_status": "incomplete"}),
                ("A:T2:r2", {"response_status": "error"}),
                ("A:T1:r3", {"protocol_deviation": "different settings"}),
                ("C:T1:r1", {"client_version": "unknown"}),
            ]
        )
    ]
    study.grades = [
        ManualGrade(
            run_id="A:T7:r1",
            points=2,
            max_points=2,
            grader_id="operator",
            blind=True,
            graded_at=FIXED_NOW + timedelta(days=1),
        )
    ]

    summary = summarize_change_point(study, "A", min_side=1)

    counts = analyze(study).conditions.set_index("condition_id").loc["A"]
    assert summary["recorded_runs"] == 7 and summary["planned_runs"] == 21
    assert summary["excluded_runs"] == 1 and summary["pending_manual"] == 1
    assert summary["not_scorable"] == 3
    assert summary["scored_runs"] == counts.n_scored == 2
    assert summary["correct_runs"] == counts.n_correct == 1
    assert summary["warnings"] == Counter(issue.code for issue in validate_study(study).warnings)
    test = summary["test"]
    assert test is not None
    assert test["by_task"] == {
        "T1": {"before_scored": 0, "before_correct": 0, "after_scored": 1, "after_correct": 0},
        "T7": {"before_scored": 1, "before_correct": 1, "after_scored": 0, "after_correct": 0},
    }
    assert test["p_value"] == 1


def test_overlapping_clock_offsets_keep_one_time_group(study_dir: Path):
    study = Study.load(study_dir)
    plan = study.require_plan()
    for i, run_id in enumerate(("A:T1:r1", "A:T1:r2", "A:T1:r3")):
        stamp = FIXED_NOW if i == 0 else (FIXED_NOW + timedelta(hours=2)).astimezone(UTC)
        study.records.append(
            make_record(
                study.definition,
                plan,
                run_id,
                timestamp=stamp if i != 2 else stamp.astimezone(FIXED_NOW.tzinfo),
                response_text=f"ANSWER: {i}",
            )
        )
    study.records[0].response_text = "ANSWER: 265"

    forward = summarize_change_point(study, "A", min_side=1)
    study.records.reverse()

    assert summarize_change_point(study, "A", min_side=1) == forward
    assert forward["candidate_splits"] == 1
    assert forward["test"]["after_scored"] == 2


def test_api_rejects_duplicate_provider_response_ids_without_disclosing_them(tmp_path: Path):
    definition = parse_definition(template_text("openai-reasoning-effort"))
    plan = generate_plan(definition, now=FIXED_NOW)
    study = Study(
        tmp_path,
        definition,
        plan,
        [
            make_record(
                definition,
                plan,
                run.run_id,
                latency_method="client_timer",
                confounders={},
                api_reported=ApiReported(response_id="private-collision"),
            )
            for run in plan.runs[:2]
        ],
        [],
    )

    with pytest.raises(StudyError, match="duplicate response ID") as error:
        summarize_change_point(study, "L")

    assert "private-collision" not in str(error.value)


def test_integrity_gate_rejects_study_definition_drift(study_dir: Path):
    study = Study.load(study_dir)
    study.definition.tasks[0].prompt += " private alteration"
    with pytest.raises(StudyError, match="differs from its registered plan"):
        summarize_change_point(study, "A")
