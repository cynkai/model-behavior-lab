from pathlib import Path

import pytest

from mblab.analysis import analyze
from mblab.schema import ExperimentDefinition, RunPlan
from mblab.study import Study

from .conftest import make_record, write_records


@pytest.mark.parametrize("overlap", [0, 1])
def test_comparison_gate_counts_only_shared_tasks(
    study_dir: Path, definition: ExperimentDefinition, plan: RunPlan, overlap: int
) -> None:
    tasks = {"A": {"T1", "T2"}, "B": {"T3", "T4"}}
    records = [
        make_record(definition, plan, run.run_id)
        for run in plan.runs
        if run.condition_id in tasks
        and (
            run.task_id in tasks[run.condition_id]
            or (run.task_id == "T5" and run.repetition <= overlap)
        )
    ]
    write_records(study_dir, records)

    comparisons = analyze(Study.load(study_dir)).comparisons
    pair = comparisons.query("condition_a == 'A' and condition_b == 'B'").set_index("metric")

    for metric in ("accuracy", "success_rate"):
        assert pair.loc[metric, ["n_a", "n_b"]].tolist() == [overlap, overlap]
        assert pair.loc[metric, "status"] == "insufficient_data"
        assert pair.loc[metric, ["difference", "low", "high"]].isna().all()
    assert pair.loc["latency_median", ["n_a", "n_b"]].tolist() == [6 + overlap, 6 + overlap]


def test_override_uses_the_same_tasks_for_both_references_and_position(
    study_dir: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    # Every pair shares tasks, but the three conditions have none in common.
    tasks = {
        "A": {"T1", "T2", "T3", "T4"},
        "B": {"T1", "T2", "T5", "T6"},
        "C": {"T3", "T4", "T5", "T6"},
    }
    write_records(
        study_dir,
        [
            make_record(definition, plan, run.run_id)
            for run in plan.runs
            if run.task_id in tasks.get(run.condition_id, set())
        ],
    )

    result = analyze(Study.load(study_dir))
    assessment = next(o for o in result.overrides if o.condition_id == "C")
    accuracy = next(m for m in assessment.metrics if m.metric == "accuracy")

    assert accuracy.verdict == "insufficient_data"
    assert (
        accuracy.condition_value
        is accuracy.default_ref_value
        is accuracy.override_ref_value
        is None
    )
    assert (
        accuracy.vs_default
        is accuracy.vs_override
        is accuracy.references_diff
        is accuracy.position
        is None
    )


def test_standardized_rates_match_the_shared_sample_at_the_minimum_size(
    study_dir: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    records = []
    for run in plan.runs:
        if run.task_id == "T3" and run.condition_id in {"A", "B"}:
            # Extra successes available to the A/B pair only.
            records.append(make_record(definition, plan, run.run_id))
            continue
        if run.condition_id not in {"A", "B", "C"} or run.task_id not in {"T1", "T2"}:
            continue
        if run.task_id == "T2" and run.repetition == 3:
            continue
        # On both tasks A scores 0 and B scores 1. C scores 1 on T1 and 0 on T2.
        correct = run.condition_id == "B" or (run.condition_id == "C" and run.task_id == "T1")
        kwargs = {} if correct else {"response_text": "ANSWER: wrong"}
        records.append(make_record(definition, plan, run.run_id, **kwargs))
    write_records(study_dir, records)

    result = analyze(Study.load(study_dir))
    assessment = next(o for o in result.overrides if o.condition_id == "C")
    accuracy = next(m for m in assessment.metrics if m.metric == "accuracy")
    pair = result.comparisons.query(
        "condition_a == 'A' and condition_b == 'C' and metric == 'accuracy'"
    ).iloc[0]

    assert (pair.n_a, pair.n_b, pair.difference) == (5, 5, -0.5)
    ab = result.comparisons.query(
        "condition_a == 'A' and condition_b == 'B' and metric == 'accuracy'"
    ).iloc[0]
    assert (ab.n_a, ab.n_b) == (8, 8)
    assert ab.difference == pytest.approx(-2 / 3)
    assert accuracy.references_diff.estimate == 1.0
    assert accuracy.condition_value == 0.5
    assert accuracy.vs_default.estimate == accuracy.condition_value - accuracy.default_ref_value
    assert accuracy.vs_override.estimate == accuracy.condition_value - accuracy.override_ref_value
    assert result.conditions.set_index("condition_id").loc["C", "accuracy"] == 3 / 5
