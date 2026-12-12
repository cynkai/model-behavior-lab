from __future__ import annotations

import pytest

from mblab.analysis import analyze
from mblab.report import render_report
from mblab.schema import ManualGrade
from mblab.study import Study

from .conftest import FIXED_NOW, make_record, write_records


def _task(result, condition="A", task="T1"):
    return next(
        row
        for row in result.to_dict()["tasks"]
        if (row["condition_id"], row["task_id"]) == (condition, task)
    )


@pytest.fixture
def mixed_repetitions(study_dir, definition, plan):
    records = [
        make_record(definition, plan, f"{condition}:T1:r{rep}", response_text=text)
        for condition, texts in {
            "A": ["ANSWER: 265", "ANSWER: 265 minutes"],
            "B": ["ANSWER: 265", "No number", "No answer line"],
            "C": ["ANSWER: 265", "ANSWER: 265"],
            "D": ["ANSWER: 265"],
        }.items()
        for rep, text in enumerate(texts, start=1)
    ]
    records += [
        make_record(definition, plan, "A:T1:r3", response_status="refused"),
        make_record(definition, plan, "D:T1:r2", protocol_deviation="wrong setting"),
    ]
    write_records(study_dir, records)
    return Study.load(study_dir)


def test_report_separates_included_scored_and_readable_attempts(mixed_repetitions):
    study = mixed_repetitions
    study.definition.repetitions = 4
    result = analyze(study)
    report = render_report(result, study, now=FIXED_NOW)
    table = report.split("### 6.8", 1)[1].split("### 6.9", 1)[0]
    assert "Same correctness among scored" in table
    assert "Most common / readable" in table
    assert "| A | T1 | 3/3 | 2 | 2/3 (67%) | yes | 1 | 2/2 (100%) |" in table
    assert "| B | T1 | 3/3 | 3 | 1/3 (33%) | no | 1 | 1/1 (100%) |" in table
    assert "| C | T1 | 2/3 | 2 | 2/2 (100%) | yes | 1 | 2/2 (100%) |" in table
    assert "| D | T1 | 1/3 | 1 | 1/1 (100%) | — | 1 | 1/1 (100%) |" in table


def test_task_json_reconciles_success_and_answer_counts(mixed_repetitions):
    result = analyze(mixed_repetitions)
    for condition in result.to_dict()["conditions"]:
        row = _task(result, condition["condition_id"])
        assert row["n_planned"] == 3
        for key in ("n_scored", "n_not_completed", "success_denominator", "success_rate"):
            assert row[key] == condition[key]
    assert _task(result)["n_answers"] == _task(result)["majority_answer_count"] == 2
    b = _task(result, "B")
    assert b["n_answers"] == b["majority_answer_count"] == 1
    assert b["n_format_failures"] == 2
    assert b["majority_answer_share"] == 1.0 and b["consistent_outcome"] is False
    assert _task(result, "D")["consistent_outcome"] is None
    empty = _task(result, task="T2")
    assert empty["success_rate"] is empty["majority_answer_share"] is None


@pytest.mark.parametrize(
    "texts,readable,top,share",
    [
        (["ANSWER: 100", "ANSWER: 200", "No answer"], 2, 1, 0.5),
        (["No answer"] * 3, 0, 0, None),
    ],
)
def test_consistent_incorrect_scores_can_have_tied_or_no_answers(
    study_dir, definition, plan, texts, readable, top, share
):
    records = [
        make_record(definition, plan, f"A:T1:r{i}", response_text=text)
        for i, text in enumerate(texts, start=1)
    ]
    row = _task(analyze(Study(study_dir, definition, plan, records, [])))
    assert row["consistent_outcome"] is True and row["n_correct"] == 0
    assert (row["n_answers"], row["majority_answer_count"]) == (readable, top)
    assert row["majority_answer_share"] == share


def test_manual_grades_count_for_correctness_but_supply_no_readable_answer(manual_study):
    study = Study.load(manual_study)
    study.grades = [
        ManualGrade(
            run_id=f"A:T7:r{i}",
            grader_id="g",
            points=2,
            max_points=2,
            graded_at=FIXED_NOW,
            blind=True,
        )
        for i in (1, 2)
    ]
    result = analyze(study)
    row = _task(result, task="T7")
    assert row["n_pending_manual"] == 1
    assert row["success_denominator"] == row["n_correct"] == 2
    assert row["consistent_outcome"] is True
    assert row["n_answers"] == row["majority_answer_count"] == 0
    assert row["majority_answer_share"] is None
    assert "| A | T7 | 3/3 | 2 | 2/2 (100%) | yes | 0 | — |" in render_report(
        result, study, now=FIXED_NOW
    )


def test_dashboard_uses_the_same_attempt_counts(monkeypatch, mixed_repetitions):
    from .test_dashboard import _app, _goto

    page = _goto(_app(monkeypatch, mixed_repetitions.root), "Task-level results")
    table = next(t.value for t in page.dataframe if "format failures" in t.value)
    tasks = table.set_index(["condition", "task"])
    assert tasks.loc[("A", "T1"), "task success"] == "2/3 (67%)"
    assert tasks.loc[("B", "T1"), "most common / readable"] == "1/1 (100%)"
    assert tasks.loc[("C", "T1"), "included / planned"] == "2/3"
    assert tasks.loc[("D", "T1"), "same correctness among scored"] == "—"


def test_pending_grades_and_refusals_remain_visible_before_any_score(monkeypatch, manual_study):
    from .test_dashboard import _app, _goto

    study = Study.load(manual_study)
    for record in study.records:
        if record.condition_id == "C":
            record.response_status = "refused"
    write_records(manual_study, study.records)
    result = analyze(study)
    assert not result.has_scored_data
    report = render_report(result, study, now=FIXED_NOW)
    assert "| T7 | A | 3/3 | 3 | — (0/0) |" in report
    assert "| T7 | C | 3/3 | 0 | 0/3 (0%) |" in report
    page = _goto(_app(monkeypatch, manual_study), "Task-level results")
    table = next(t.value for t in page.dataframe if "task success" in t.value)
    assert dict(zip(table["condition"], table["task success"], strict=True)) == {
        "A": "— (0/0)",
        "C": "0/3 (0%)",
    }
