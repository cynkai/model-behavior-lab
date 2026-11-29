"""Exploratory scan of scored accuracy over time within one registered condition."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Literal, NamedTuple, TypedDict

from mblab.analysis import build_results
from mblab.change_scan import scan_accuracy
from mblab.comparison_protocol import validate_registered_study
from mblab.schema import ExecutionMethod
from mblab.study import Study, StudyError


class _Point(NamedTuple):
    sent: datetime
    task_id: str
    correct: bool


class SplitCounts(TypedDict):
    before_scored: int
    before_correct: int
    after_scored: int
    after_correct: int


class ChangeTest(SplitCounts):
    last_before_utc: str
    first_after_utc: str
    statistic: int
    p_value: float
    method: Literal["exact", "monte_carlo"]
    permutations: int
    by_task: dict[str, SplitCounts]


class ChangePointSummary(TypedDict):
    experiment_id: str
    experiment_version: str
    definition_sha256: str
    condition_id: str
    execution_method: ExecutionMethod
    synthetic_data: bool
    exploratory: Literal[True]
    metric: Literal["accuracy"]
    seed: int
    min_side: int
    planned_runs: int
    recorded_runs: int
    excluded_runs: int
    pending_manual: int
    not_scorable: int
    scored_runs: int
    correct_runs: int
    candidate_splits: int
    warnings: dict[str, int]
    status: Literal["insufficient_scored_runs", "no_time_boundary", "no_variation", "tested"]
    test: ChangeTest | None


def _test_split(points: list[_Point], cuts: list[int], seed: int) -> ChangeTest:
    outcomes = [point.correct for point in points]
    scan = scan_accuracy(outcomes, [point.task_id for point in points], cuts, seed)
    before, after = points[: scan.split], points[scan.split :]
    before_tasks = Counter(p.task_id for p in before)
    after_tasks = Counter(p.task_id for p in after)
    before_correct = Counter(p.task_id for p in before if p.correct)
    after_correct = Counter(p.task_id for p in after if p.correct)
    return {
        "last_before_utc": before[-1].sent.isoformat(),
        "first_after_utc": after[0].sent.isoformat(),
        "before_scored": len(before),
        "before_correct": before_correct.total(),
        "after_scored": len(after),
        "after_correct": after_correct.total(),
        "statistic": scan.statistic,
        "p_value": scan.p_value,
        "method": scan.method,
        "permutations": scan.permutations,
        "by_task": {
            task_id: {
                "before_scored": before_tasks[task_id],
                "before_correct": before_correct[task_id],
                "after_scored": after_tasks[task_id],
                "after_correct": after_correct[task_id],
            }
            for task_id in sorted(before_tasks.keys() | after_tasks.keys())
        },
    }


def summarize_change_point(
    study: Study, condition_id: str, min_side: int = 5
) -> ChangePointSummary:
    """Test one fixed condition and minimum segment size using registered accuracy rules."""
    if min_side < 1:
        raise StudyError("Minimum scored runs per side must be at least 1.")
    definition = study.definition
    validation = validate_registered_study(study, "Study", definition.execution_method)
    if not any(condition.id == condition_id for condition in definition.conditions):
        raise StudyError("Unknown condition. Choose a condition ID in the registered definition.")
    plan = study.require_plan()
    results = build_results(study)
    selected = results.loc[results["condition_id"] == condition_id]
    counts = Counter(selected["outcome"])
    try:
        points = sorted(
            _Point(
                datetime.fromisoformat(row.timestamp).astimezone(UTC),
                row.task_id,
                row.outcome == "correct",
            )
            for row in selected.itertuples(index=False)
            if row.outcome in {"correct", "incorrect", "format_failure"}
        )
    except OverflowError:
        raise StudyError("A scored timestamp falls outside the supported UTC date range.") from None

    n = len(points)
    cuts = [k for k in range(min_side, n - min_side + 1) if points[k - 1].sent < points[k].sent]
    result: ChangePointSummary = {
        "experiment_id": definition.experiment_id,
        "experiment_version": definition.experiment_version,
        "definition_sha256": plan.definition_sha256,
        "execution_method": definition.execution_method,
        "condition_id": condition_id,
        "synthetic_data": study.is_synthetic(),
        "metric": "accuracy",
        "exploratory": True,
        "seed": plan.seed,
        "min_side": min_side,
        "planned_runs": sum(r.condition_id == condition_id for r in plan.runs),
        "recorded_runs": len(selected),
        "excluded_runs": counts["excluded"],
        "pending_manual": counts["pending"],
        "not_scorable": counts["not_scorable"],
        "scored_runs": n,
        "correct_runs": counts["correct"],
        "candidate_splits": len(cuts),
        "warnings": dict(sorted(Counter(issue.code for issue in validation.warnings).items())),
        "status": "insufficient_scored_runs",
        "test": None,
    }
    if n >= 2 * min_side:
        if not cuts:
            result["status"] = "no_time_boundary"
        elif counts["correct"] in (0, n):
            result["status"] = "no_variation"
        else:
            result["status"] = "tested"
            result["test"] = _test_split(points, cuts, plan.seed)
    return result
