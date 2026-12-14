"""Separate descriptive summaries for two compatible study collections."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from fractions import Fraction
from typing import NamedTuple, NotRequired, TypedDict

from mblab.analysis import (
    AnalysisSettings,
    build_results,
    client_version_counts,
    summarize_conditions,
)
from mblab.comparison_protocol import check_comparable, included_record_overlaps, utc_send_time
from mblab.study import Study
from mblab.validate import ValidationReport


class Counts(TypedDict):
    planned_runs: int
    recorded_runs: int
    excluded_runs: int
    pending_manual: int
    scored_runs: int
    scored_tasks: int
    task_scored_runs: dict[str, int]
    correct_runs: int
    accuracy: float | None
    success_denominator: int
    success_rate: float | None


class StudySummary(TypedDict):
    experiment_id: str
    experiment_version: str
    definition_sha256: str
    service: str
    platform: str
    first_recorded_at: str | None
    last_recorded_at: str | None
    client_versions: dict[str, int]
    warnings: dict[str, int]
    planned_runs: int
    recorded_runs: int


class SharedStudyRate(TypedDict):
    study_index: int
    eligible_runs: int
    rate: float | None
    # Keep the integer counts that produced each equally weighted task rate.
    correct_by_task: dict[str, int]
    eligible_by_task: dict[str, int]


class SharedMetric(TypedDict):
    task_ids: list[str]
    studies: list[SharedStudyRate]


class SharedTasks(TypedDict):
    accuracy: SharedMetric
    success_rate: SharedMetric


class TaskOutcome(NamedTuple):
    correct: int
    scored: int
    decided: int


TaskOutcomes = dict[str, dict[str, TaskOutcome]]


def shared_task_rates(condition_id: str, outcomes: list[TaskOutcomes]) -> SharedTasks:
    """Standardize each study over the same tasks, separately for each denominator."""
    groups = [study[condition_id] for study in outcomes]

    def metric(*, success: bool) -> SharedMetric:
        eligible = [
            {task: row.decided if success else row.scored for task, row in group.items()}
            for group in groups
        ]
        common = sorted(task for task in groups[0] if all(counts[task] for counts in eligible))
        rates: list[SharedStudyRate] = []
        for index, (group, counts) in enumerate(zip(groups, eligible, strict=True), start=1):
            correct = {task: group[task].correct for task in common}
            denominators = {task: counts[task] for task in common}
            total = sum(Fraction(correct[task], denominators[task]) for task in common)
            rates.append(
                {
                    "study_index": index,
                    "eligible_runs": sum(denominators.values()),
                    "rate": float(total / len(common)) if common else None,
                    "correct_by_task": correct,
                    "eligible_by_task": denominators,
                }
            )
        return {"task_ids": common, "studies": rates}

    return {"accuracy": metric(success=False), "success_rate": metric(success=True)}


class ConditionComparison(TypedDict):
    condition_id: str
    model_selection: str
    message_override: str | None
    left: Counts
    right: Counts
    shared_tasks: NotRequired[SharedTasks]


class StudyComparison(TypedDict):
    synthetic_data: bool
    overlapping_included_records: int
    total_tasks: int
    left: StudySummary
    right: StudySummary
    conditions: list[ConditionComparison]


def summarize_study(
    study: Study, validation: ValidationReport, *, task_outcomes: TaskOutcomes | None = None
) -> tuple[StudySummary, dict[str, Counts]]:
    """Reuse analysis denominators without running comparisons or bootstraps."""
    definition = study.definition
    results = build_results(study)
    summaries = summarize_conditions(
        definition,
        study.plan,
        results,
        AnalysisSettings.preregistered(definition, study.plan),
        latency_method=None,
    )
    included = results[~results["excluded"]]
    scored = included[included["score_status"].isin(["scored", "format_failure"])]
    if task_outcomes is not None:
        # Count each eligible row once, without rescoring or building per-answer summaries.
        correct = scored[scored["correct"].eq(True)]
        decided = included[included["score_status"] != "pending_manual"]
        correct_by_task = Counter(zip(correct["condition_id"], correct["task_id"], strict=True))
        decided_by_task = Counter(zip(decided["condition_id"], decided["task_id"], strict=True))
    counts: dict[str, Counts] = {}
    for row in summaries.itertuples(index=False):
        condition_id = str(row.condition_id)
        task_counts = Counter(scored.loc[scored["condition_id"] == condition_id, "task_id"])
        if task_outcomes is not None:
            task_outcomes[condition_id] = {
                task.id: TaskOutcome(
                    correct_by_task[condition_id, task.id],
                    task_counts[task.id],
                    decided_by_task[condition_id, task.id],
                )
                for task in definition.tasks
            }
        n_scored = int(row.n_scored)
        n_correct = int(row.n_correct)
        n_pending = int(row.n_pending_manual)
        denominator = int(row.success_denominator)
        counts[condition_id] = {
            "planned_runs": int(row.n_planned),
            "recorded_runs": int(row.n_recorded),
            "excluded_runs": int(row.n_excluded),
            "pending_manual": n_pending,
            "scored_runs": n_scored,
            "scored_tasks": len(task_counts),
            "task_scored_runs": {task.id: task_counts[task.id] for task in definition.tasks},
            "correct_runs": n_correct,
            "accuracy": n_correct / n_scored if n_scored else None,
            "success_denominator": denominator,
            "success_rate": n_correct / denominator if denominator else None,
        }
    timestamps = [utc_send_time(datetime.fromisoformat(value)) for value in included["timestamp"]]
    summary: StudySummary = {
        "experiment_id": definition.experiment_id,
        "experiment_version": definition.experiment_version,
        "definition_sha256": definition.sha256(),
        "service": definition.service,
        "platform": definition.platform,
        "first_recorded_at": min(timestamps).isoformat() if timestamps else None,
        "last_recorded_at": max(timestamps).isoformat() if timestamps else None,
        "client_versions": client_version_counts(
            included["client_version"], definition.execution_method
        ),
        "warnings": dict(sorted(Counter(issue.code for issue in validation.warnings).items())),
        "planned_runs": sum(item["planned_runs"] for item in counts.values()),
        "recorded_runs": sum(item["recorded_runs"] for item in counts.values()),
    }
    return summary, counts


def compare_studies(left: Study, right: Study, *, shared_tasks: bool = False) -> StudyComparison:
    """Validate compatibility and summarize each collection independently.

    Accuracy includes format failures, while task success also includes recorded
    refusals, errors and incomplete responses. Missing runs never become failures;
    excluded records and pending manual grades are absent from both denominators.
    """
    left_validation, right_validation = check_comparable(left, right)
    outcomes: list[TaskOutcomes] = [{}, {}] if shared_tasks else []
    left_summary, left_counts = summarize_study(
        left, left_validation, task_outcomes=outcomes[0] if shared_tasks else None
    )
    right_summary, right_counts = summarize_study(
        right, right_validation, task_outcomes=outcomes[1] if shared_tasks else None
    )
    definition = left.definition
    conditions: list[ConditionComparison] = [
        {
            "condition_id": condition.id,
            "model_selection": definition.option_label(condition.model_selection),
            "message_override": (
                definition.option_label(condition.message_override)
                if condition.message_override is not None
                else None
            ),
            "left": left_counts[condition.id],
            "right": right_counts[condition.id],
        }
        for condition in definition.conditions
    ]
    if shared_tasks:
        for row in conditions:
            row["shared_tasks"] = shared_task_rates(row["condition_id"], outcomes)
    return {
        "synthetic_data": left.is_synthetic() or right.is_synthetic(),
        "overlapping_included_records": sum(1 for _ in included_record_overlaps((left, right))),
        "total_tasks": len(definition.tasks),
        "left": left_summary,
        "right": right_summary,
        "conditions": conditions,
    }
