"""Exploratory scan of accuracy or task success over time within one registered condition."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Literal, NamedTuple, NotRequired, TypedDict

from mblab.analysis import build_results
from mblab.change_scan import scan_accuracy
from mblab.comparison_protocol import utc_send_time, validate_registered_study
from mblab.schema import ExecutionMethod
from mblab.study import Study, StudyError
from mblab.task_rates import ConditionOutcomes, WeightedRate, rates_on_common_tasks


class _Point(NamedTuple):
    sent: datetime
    task_id: str
    outcome: str


class SplitCounts(TypedDict):
    before_scored: int
    before_correct: int
    after_scored: int
    after_correct: int
    before_decided: NotRequired[int]
    after_decided: NotRequired[int]


class SharedSplit(TypedDict):
    task_ids: list[str]
    before: WeightedRate
    after: WeightedRate


class ChangeTest(SplitCounts):
    last_before_utc: str
    first_after_utc: str
    statistic: int
    p_value: float
    method: Literal["exact", "monte_carlo"]
    permutations: int
    by_task: dict[str, SplitCounts]
    shared_tasks: NotRequired[SharedSplit]


class ChangePointSummary(TypedDict):
    experiment_id: str
    experiment_version: str
    definition_sha256: str
    condition_id: str
    execution_method: ExecutionMethod
    synthetic_data: bool
    exploratory: Literal[True]
    metric: Literal["accuracy", "success_rate"]
    seed: int
    min_side: int
    planned_runs: int
    recorded_runs: int
    excluded_runs: int
    pending_manual: int
    not_scorable: int
    scored_runs: int
    decided_runs: NotRequired[int]
    correct_runs: int
    candidate_splits: int
    warnings: dict[str, int]
    status: Literal[
        "insufficient_scored_runs",
        "insufficient_decided_runs",
        "no_time_boundary",
        "no_variation",
        "tested",
    ]
    test: ChangeTest | None


def _split_counts(
    before: ConditionOutcomes,
    after: ConditionOutcomes,
    *,
    success: bool,
    task: str | None = None,
) -> SplitCounts:
    def count(values: Counter[str]) -> int:
        return values.total() if task is None else values[task]

    counts: SplitCounts = {
        "before_scored": count(before.scored),
        "before_correct": count(before.correct),
        "after_scored": count(after.scored),
        "after_correct": count(after.correct),
    }
    if success:
        counts.update(before_decided=count(before.decided), after_decided=count(after.decided))
    return counts


def _test_split(
    points: list[_Point], cuts: list[int], seed: int, *, success: bool, shared_tasks: bool
) -> ChangeTest:
    tasks = [point.task_id for point in points]
    scan = scan_accuracy([point.outcome == "correct" for point in points], tasks, cuts, seed)
    before, after = ConditionOutcomes(), ConditionOutcomes()
    for index, point in enumerate(points):
        side = before if index < scan.split else after
        side.add(point.task_id, point.outcome)
    result: ChangeTest = {
        "last_before_utc": points[scan.split - 1].sent.isoformat(),
        "first_after_utc": points[scan.split].sent.isoformat(),
        **_split_counts(before, after, success=success),
        "statistic": scan.statistic,
        "p_value": scan.p_value,
        "method": scan.method,
        "permutations": scan.permutations,
        "by_task": {
            task: _split_counts(before, after, success=success, task=task)
            for task in sorted(set(tasks))
        },
    }
    if shared_tasks:
        common, rates = rates_on_common_tasks([before, after], success=success)
        result["shared_tasks"] = {"task_ids": common, "before": rates[0], "after": rates[1]}
    return result


def summarize_change_point(
    study: Study,
    condition_id: str,
    min_side: int = 5,
    *,
    metric: str = "accuracy",
    shared_tasks: bool = False,
) -> ChangePointSummary:
    """Scan one condition, then optionally describe the task mix at the selected split."""
    if metric not in ("accuracy", "success_rate"):
        raise StudyError("Choose --metric accuracy or --metric success_rate.")
    success = metric == "success_rate"
    if min_side < 1:
        raise StudyError("Minimum eligible runs per side must be at least 1.")
    definition = study.definition
    validation = validate_registered_study(study, "Study", definition.execution_method)
    if not any(condition.id == condition_id for condition in definition.conditions):
        raise StudyError("Unknown condition. Choose a condition ID in the registered definition.")
    plan = study.require_plan()
    results = build_results(study)
    selected = results.loc[results["condition_id"] == condition_id]
    counts = Counter(selected["outcome"])
    eligible = {"correct", "incorrect", "format_failure"}
    if success:
        eligible.add("not_scorable")
    points = sorted(
        _Point(
            utc_send_time(datetime.fromisoformat(row.timestamp)),
            row.task_id,
            row.outcome,
        )
        for row in selected.itertuples(index=False)
        if row.outcome in eligible
    )

    n = len(points)
    cuts = [k for k in range(min_side, n - min_side + 1) if points[k - 1].sent < points[k].sent]
    result: ChangePointSummary = {
        "experiment_id": definition.experiment_id,
        "experiment_version": definition.experiment_version,
        "definition_sha256": plan.definition_sha256,
        "execution_method": definition.execution_method,
        "condition_id": condition_id,
        "synthetic_data": study.is_synthetic(),
        "metric": "success_rate" if success else "accuracy",
        "exploratory": True,
        "seed": plan.seed,
        "min_side": min_side,
        "planned_runs": sum(r.condition_id == condition_id for r in plan.runs),
        "recorded_runs": len(selected),
        "excluded_runs": counts["excluded"],
        "pending_manual": counts["pending"],
        "not_scorable": counts["not_scorable"],
        "scored_runs": counts["correct"] + counts["incorrect"] + counts["format_failure"],
        "correct_runs": counts["correct"],
        "candidate_splits": len(cuts),
        "warnings": dict(sorted(Counter(issue.code for issue in validation.warnings).items())),
        "status": "insufficient_scored_runs",
        "test": None,
    }
    if success:
        result["decided_runs"] = n
        result["status"] = "insufficient_decided_runs"
    if n >= 2 * min_side:
        if not cuts:
            result["status"] = "no_time_boundary"
        elif counts["correct"] in (0, n):
            result["status"] = "no_variation"
        else:
            result["status"] = "tested"
            result["test"] = _test_split(
                points, cuts, plan.seed, success=success, shared_tasks=shared_tasks
            )
    return result
