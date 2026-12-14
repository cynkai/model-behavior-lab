"""Cross-study task weighting uses each study's own eligible outcomes."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from fractions import Fraction

import pytest

from mblab.comparison import compare_studies
from mblab.replications import summarize_replications
from mblab.schema import ManualGrade
from mblab.study import Study, StudyError

from .conftest import FIXED_NOW, make_record


def _study(study: Study, index: int, **tasks: list[str]) -> Study:
    rows = []
    grades = []
    for task, outcomes in tasks.items():
        for rep, outcome in enumerate(outcomes, start=1):
            run = f"A:{task}:r{rep}"
            fields = {"timestamp": FIXED_NOW + timedelta(days=index, minutes=len(rows))}
            if outcome == "excluded":
                fields["protocol_deviation"] = "changed prompt"
            elif outcome in {"refused", "error", "incomplete"}:
                fields["response_status"] = outcome
            elif task == "T7":
                fields["response_text"] = "Explanation"
                if outcome != "pending":
                    grades.append(
                        ManualGrade(
                            run_id=run,
                            points=2 if outcome == "pass" else 0,
                            max_points=2,
                            grader_id="grader",
                            blind=True,
                            graded_at=FIXED_NOW,
                        )
                    )
            elif outcome == "format":
                fields["response_text"] = "No answer line"
            else:
                assert outcome == "pass"
            rows.append(make_record(study.definition, study.plan, run, **fields))
    return replace(study, root=study.root.parent / str(index), records=rows, grades=grades)


def test_extra_repetitions_change_raw_accuracy_but_not_equal_task_rates(study_dir):
    study = Study.load(study_dir)
    left = _study(study, 1, T1=["pass"] * 3, T2=["format"])
    right = _study(study, 2, T1=["pass"], T2=["format"] * 3)
    raw = compare_studies(left, right)
    result = compare_studies(left, right, shared_tasks=True)
    shared = [row.pop("shared_tasks") for row in result["conditions"]]
    assert result == raw
    a = raw["conditions"][0]
    assert a["left"]["accuracy"] == 0.75 and a["right"]["accuracy"] == 0.25
    assert shared[0]["accuracy"]["task_ids"] == ["T1", "T2"]
    assert [s["rate"] for s in shared[0]["accuracy"]["studies"]] == [0.5, 0.5]
    assert shared[0]["accuracy"] == shared[0]["success_rate"]
    assert shared[1]["accuracy"]["task_ids"] == []
    assert all(
        s["rate"] is None and s["eligible_runs"] == 0 for s in shared[1]["accuracy"]["studies"]
    )


def test_shared_tasks_use_distinct_denominators_and_expose_counts(manual_study):
    study = Study.load(manual_study)
    first = _study(
        study,
        1,
        T1=["pass", "format", "pass"],
        T2=["error"],
        T3=["excluded"],
        T4=["refused", "incomplete"],
        T7=["pass", "pending"],
    )
    second = _study(study, 2, T1=["pass"], T2=["pass"], T3=["pass"], T4=["format"], T7=["fail"])
    third = _study(
        study, 3, T1=["pass"], T2=["refused"], T3=["pass"], T4=["incomplete"], T7=["pending"]
    )
    pair = compare_studies(first, second, shared_tasks=True)["conditions"][0]["shared_tasks"]
    assert pair["accuracy"]["task_ids"] == ["T1", "T7"]
    assert pair["accuracy"]["studies"][0] == {
        "study_index": 1,
        "eligible_runs": 4,
        "rate": float(Fraction(5, 6)),
        "correct_by_task": {"T1": 2, "T7": 1},
        "eligible_by_task": {"T1": 3, "T7": 1},
    }
    assert pair["success_rate"]["task_ids"] == ["T1", "T2", "T4", "T7"]
    assert pair["success_rate"]["studies"][0]["rate"] == float(Fraction(5, 12))
    trio = summarize_replications([first, second, third], shared_tasks=True)["conditions"][0][
        "shared_tasks"
    ]
    assert trio["accuracy"]["task_ids"] == ["T1"]
    assert trio["success_rate"]["task_ids"] == ["T1", "T2", "T4"]
    for group in trio.values():
        for i, row in enumerate(group["studies"], 1):
            assert row["study_index"] == i
            assert row["eligible_runs"] == sum(row["eligible_by_task"].values())
            expected = sum(
                Fraction(row["correct_by_task"][task], row["eligible_by_task"][task])
                for task in group["task_ids"]
            ) / len(group["task_ids"])
            assert row["rate"] == float(expected)


def test_opt_in_cannot_bypass_overlap_or_registration_checks(study_dir):
    study = Study.load(study_dir)
    source = _study(study, 1, T1=["pass"])
    duplicate = replace(source, root=study_dir.parent / "copy")
    assert (
        compare_studies(source, duplicate, shared_tasks=True)["overlapping_included_records"] == 1
    )
    with pytest.raises(StudyError, match="overlap"):
        summarize_replications([source, duplicate], shared_tasks=True)
    changed = duplicate.definition.model_copy(deep=True)
    changed.title += " updated"
    with pytest.raises(StudyError, match="registered plan"):
        compare_studies(source, replace(duplicate, definition=changed), shared_tasks=True)
