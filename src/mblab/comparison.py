"""Separate descriptive summaries for two compatible study collections."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import NotRequired, TypedDict

from mblab.analysis import build_results, client_version_counts
from mblab.comparison_protocol import check_comparable, included_record_overlaps, utc_send_time
from mblab.study import Study
from mblab.task_rates import ConditionOutcomes, WeightedRate, rates_on_common_tasks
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


class SharedStudyRate(WeightedRate):
    study_index: int


class SharedMetric(TypedDict):
    task_ids: list[str]
    studies: list[SharedStudyRate]


class SharedTasks(TypedDict):
    accuracy: SharedMetric
    success_rate: SharedMetric


TaskOutcomes = dict[str, ConditionOutcomes]


def shared_task_rates(condition_id: str, outcomes: list[TaskOutcomes]) -> SharedTasks:
    """Standardize each study over the same tasks, separately for each denominator."""
    groups = [study[condition_id] for study in outcomes]

    def metric(*, success: bool) -> SharedMetric:
        common, rates = rates_on_common_tasks(groups, success=success)
        return {
            "task_ids": common,
            "studies": [
                {"study_index": index, **rate} for index, rate in enumerate(rates, start=1)
            ],
        }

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
    included = results[~results["excluded"]]
    planned = Counter(run.condition_id for run in study.plan.runs) if study.plan else Counter()
    recorded = Counter(results["condition_id"])
    groups = {condition.id: ConditionOutcomes() for condition in definition.conditions}
    for condition_id, task, outcome in included[["condition_id", "task_id", "outcome"]].itertuples(
        index=False, name=None
    ):
        groups[condition_id].add(task, outcome)
    if task_outcomes is not None:
        task_outcomes.update(groups)
    counts: dict[str, Counts] = {}
    for condition_id, group in groups.items():
        n_scored = group.scored.total()
        n_correct = group.correct.total()
        denominator = group.decided.total()
        counts[condition_id] = {
            "planned_runs": planned[condition_id],
            "recorded_runs": recorded[condition_id],
            "excluded_runs": recorded[condition_id] - group.included,
            "pending_manual": group.included - denominator,
            "scored_runs": n_scored,
            "scored_tasks": len(group.scored),
            "task_scored_runs": {task.id: group.scored[task.id] for task in definition.tasks},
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
