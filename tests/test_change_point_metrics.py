"""Metric-specific eligibility and task mix at the selected change point."""

import json
from datetime import timedelta

import pytest
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.change_point import summarize_change_point
from mblab.cli import app
from mblab.study import Study, StudyError

from .conftest import FIXED_NOW, make_record, write_records


def _sample(root, rows):
    study = Study.load(root)
    records = [
        make_record(
            study.definition,
            study.require_plan(),
            f"A:{run}",
            timestamp=FIXED_NOW + timedelta(minutes=minute),
            **fields,
        )
        for minute, run, fields in rows
    ]
    write_records(root, records)
    return Study.load(root)


def _invoke(root, *args, width=200):
    return CliRunner().invoke(
        app,
        ["change-point", "-s", str(root), "--condition", "A", *args],
        env={"COLUMNS": str(width), "NO_COLOR": "1"},
    )


def test_success_scan_can_detect_failure_only_change(manual_study):
    study = _sample(
        manual_study,
        [
            (1, "T1:r1", {}),
            (1, "T2:r1", {}),
            (1, "T3:r1", {}),
            (2, "T7:r1", {}),  # pending manual grade
            (3, "T4:r1", {"protocol_deviation": "private-note"}),
            (4, "T1:r2", {"response_status": "refused"}),
            (4, "T2:r2", {"response_status": "error"}),
            (4, "T3:r2", {"response_status": "incomplete"}),
        ],
    )
    default = summarize_change_point(study, "A", min_side=3)
    assert default["status"] == "insufficient_scored_runs"
    assert "decided_runs" not in default
    summary = summarize_change_point(
        study, "A", min_side=3, metric="success_rate", shared_tasks=True
    )
    assert summary["metric"] == "success_rate"
    assert summary["recorded_runs"] == 8
    assert summary["pending_manual"] == summary["excluded_runs"] == 1
    assert summary["correct_runs"] == summary["scored_runs"] == summary["not_scorable"] == 3
    assert summary["decided_runs"] == 6
    assert summary["candidate_splits"] == 1
    test = summary["test"]
    assert test["before_scored"] == test["before_decided"] == test["after_decided"] == 3
    assert test["after_scored"] == 0
    assert test["by_task"]["T2"] == {
        "before_correct": 1,
        "before_scored": 1,
        "before_decided": 1,
        "after_correct": 0,
        "after_scored": 0,
        "after_decided": 1,
    }
    # Three independent task pairs. Only the two perfectly aligned assignments tie.
    assert test["method"] == "exact" and test["permutations"] == 8
    assert test["statistic"] == 9 and test["p_value"] == 0.25
    shared = test["shared_tasks"]
    assert shared["task_ids"] == ["T1", "T2", "T3"]
    assert shared["before"]["rate"] == 1 and shared["after"]["rate"] == 0
    assert shared["after"]["eligible_runs"] == 3

    args = ["--min-side", "3", "--metric", "success_rate", "--shared-tasks"]
    result = _invoke(manual_study, *args)
    assert result.exit_code == 0, result.output
    assert "Before correct/decided: 3/3. After correct/decided: 0/3" in result.output
    assert "100% (3 runs)" in result.output and "After: 0% (3 runs)" in result.output
    for width in (48, 80):
        narrow = _invoke(manual_study, *args, width=width)
        assert narrow.exit_code == 0, narrow.output
        assert all(len(line) <= width for line in narrow.output.splitlines())
        assert narrow.output.split() == result.output.split()
    assert "private-note" not in result.output
    machine = _invoke(manual_study, *args, "--json")
    assert json.loads(machine.output) == summary
    assert "private-note" not in machine.output


@pytest.mark.parametrize("metric", ["accuracy", "success_rate"])
def test_shared_tasks_weight_rates_equally_and_leave_full_scan_unchanged(study_dir, metric):
    wrong = {"response_text": "missing answer line"}
    study = _sample(
        study_dir,
        [
            (0, "T1:r1", {}),
            (0, "T1:r2", {}),
            (0, "T2:r1", wrong),
            (0, "T3:r1", {}),
            (1, "T1:r3", wrong),
            (1, "T2:r2", {}),
            (1, "T2:r3", wrong),
            (1, "T4:r1", wrong),
        ],
    )
    plain = summarize_change_point(study, "A", 4, metric=metric)
    if metric == "accuracy":
        assert plain == summarize_change_point(study, "A", 4)
        assert "before_decided" not in plain["test"]
    result = summarize_change_point(study, "A", 4, metric=metric, shared_tasks=True)
    shared = result["test"].pop("shared_tasks")
    assert result == plain
    assert shared["task_ids"] == ["T1", "T2"]
    assert shared["before"] == {
        "rate": 0.5,
        "eligible_runs": 3,
        "eligible_by_task": {"T1": 2, "T2": 1},
        "correct_by_task": {"T1": 2, "T2": 0},
    }
    assert shared["after"]["eligible_by_task"] == {"T1": 1, "T2": 2}
    assert shared["after"]["rate"] == 0.25
    assert result["test"]["before_correct"] == 3
    assert result["test"]["after_correct"] == 1


def test_success_recomputes_the_boundary_and_shared_tasks_from_decided_runs(study_dir):
    study = _sample(
        study_dir,
        [
            (1, "T1:r1", {}),
            (2, "T2:r1", {}),
            (3, "T2:r2", {"response_text": "ANSWER: 2020-01-01"}),
            (4, "T3:r1", {}),
            (5, "T1:r2", {"response_status": "error"}),
            (6, "T2:r3", {"response_status": "refused"}),
            (7, "T3:r2", {"response_status": "incomplete"}),
        ],
    )
    accuracy = summarize_change_point(study, "A", 1, shared_tasks=True)
    success = summarize_change_point(study, "A", 1, metric="success_rate", shared_tasks=True)
    condition = analyze(study).conditions.set_index("condition_id").loc["A"]
    assert success["decided_runs"] == condition.success_denominator == 7
    assert accuracy["scored_runs"] == success["scored_runs"] == condition.n_scored == 4
    assert accuracy["candidate_splits"] == 3 and success["candidate_splits"] == 6
    assert accuracy["test"]["before_scored"] == 2
    assert accuracy["test"]["shared_tasks"]["task_ids"] == ["T2"]
    assert success["test"]["before_decided"] == 4
    assert success["test"]["after_scored"] == 0
    assert success["test"]["shared_tasks"]["task_ids"] == ["T1", "T2", "T3"]


def test_disjoint_tasks_have_no_rates_even_with_a_split(study_dir):
    _sample(study_dir, [(1, "T1:r1", {}), (2, "T2:r1", {"response_text": "wrong"})])
    args = ["--min-side", "1", "--shared-tasks"]
    human = _invoke(study_dir, *args)
    assert human.exit_code == 0 and "No shared tasks" in human.output
    result = json.loads(_invoke(study_dir, *args, "--json").output)
    assert result["test"]["p_value"] == 1
    shared = result["test"]["shared_tasks"]
    assert shared["task_ids"] == []
    for side in ("before", "after"):
        assert shared[side]["rate"] is None and shared[side]["eligible_runs"] == 0


def test_success_no_test_and_invalid_metric_do_not_invent_results(study_dir):
    args = ["--metric", "success_rate", "--shared-tasks"]
    empty = json.loads(_invoke(study_dir, *args, "--json").output)
    assert empty["status"] == "insufficient_decided_runs" and empty["decided_runs"] == 0
    assert empty["test"] is None
    study = _sample(
        study_dir,
        [(1, "T1:r1", {"response_status": "refused"}), (2, "T2:r1", {"response_status": "error"})],
    )
    result = _invoke(study_dir, *args, "--min-side", "1")
    assert result.exit_code == 0 and "No test" in result.output
    assert "All scored" not in result.output and "Scan p-value" not in result.output
    bad = _invoke(study_dir, "--metric", "private-invalid-choice")
    assert bad.exit_code == 2 and "accuracy" in bad.output and "success_rate" in bad.output
    assert "private-invalid-choice" not in bad.output
    with pytest.raises(StudyError, match="metric"):
        summarize_change_point(study, "A", metric="unknown")
