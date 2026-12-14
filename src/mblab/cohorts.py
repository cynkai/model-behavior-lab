"""Within-study observation windows and descriptive outcomes shared by trend reports."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import NotRequired, TypedDict

from mblab.analysis import build_results
from mblab.comparison_protocol import utc_send_time, validate_registered_study
from mblab.schema import ExecutionMethod, ExperimentDefinition, RunRecord
from mblab.study import Study
from mblab.task_rates import ConditionOutcomes, WeightedRate, rates_on_common_tasks


class CohortRate(WeightedRate):
    task_ids: list[str]


class SharedCohortRates(TypedDict):
    accuracy: CohortRate
    success_rate: CohortRate


class CohortCondition(TypedDict):
    condition_id: str
    included_runs: int
    pending_manual: int
    scored_runs: int
    correct_runs: int
    accuracy: float | None
    success_denominator: int
    success_rate: float | None
    scored_tasks: int
    task_scored_runs: dict[str, int]
    shared_tasks: NotRequired[SharedCohortRates | None]


class CohortWindow(TypedDict):
    first_recorded_at: str
    last_recorded_at: str
    included_runs: int


class StudyTotals(TypedDict):
    experiment_id: str
    experiment_version: str
    definition_sha256: str
    service: str
    platform: str
    synthetic_data: bool
    planned_runs: int
    recorded_runs: int
    excluded_runs: int
    warnings: dict[str, int]
    total_tasks: int


@dataclass(frozen=True, slots=True)
class Cohort:
    label: str | None
    records: list[RunRecord]
    window: CohortWindow
    conditions: list[CohortCondition]


def _outcomes(
    definition: ExperimentDefinition,
    records: list[RunRecord],
    outcomes: dict[str, str],
) -> tuple[list[CohortCondition], dict[str, ConditionOutcomes]]:
    groups = {c.id: ConditionOutcomes() for c in definition.conditions}
    for record in records:
        groups[record.condition_id].add(record.task_id, outcomes[record.run_id])

    conditions: list[CohortCondition] = []
    for condition_id, group in groups.items():
        scored = group.scored.total()
        correct = group.correct.total()
        decided = group.decided.total()
        conditions.append(
            {
                "condition_id": condition_id,
                "included_runs": group.included,
                "pending_manual": group.included - decided,
                "scored_runs": scored,
                "correct_runs": correct,
                "accuracy": correct / scored if scored else None,
                "success_denominator": decided,
                "success_rate": correct / decided if decided else None,
                "scored_tasks": len(group.scored),
                "task_scored_runs": {task.id: group.scored[task.id] for task in definition.tasks},
            }
        )
    return conditions, groups


def _add_shared_rates(cohorts: list[Cohort], groups: list[dict[str, ConditionOutcomes]]) -> None:
    """Compare only known labels. The missing-label group stays in the raw summary."""
    for cohort in cohorts:
        for row in cohort.conditions:
            row["shared_tasks"] = None
    if len(groups) < 2:
        return
    named = [cohort for cohort in cohorts if cohort.label is not None]
    for index, condition in enumerate(named[0].conditions):
        samples = [group[condition["condition_id"]] for group in groups]
        scored, accuracy = rates_on_common_tasks(samples, success=False)
        decided, success = rates_on_common_tasks(samples, success=True)
        for cohort, acc, rate in zip(named, accuracy, success, strict=True):
            cohort.conditions[index]["shared_tasks"] = {
                "accuracy": {"task_ids": scored, **acc},
                "success_rate": {"task_ids": decided, **rate},
            }


def collect_cohorts(
    study: Study,
    method: ExecutionMethod,
    label_for: Callable[[RunRecord], str | None],
    *,
    shared_tasks: bool = False,
) -> tuple[StudyTotals, list[Cohort], list[list[str]]]:
    """Place included records, order labels by first observation, and compare known windows."""
    validation = validate_registered_study(study, "Study", method)
    definition = study.definition
    plan = study.require_plan()
    results = build_results(study)
    outcomes = dict(zip(results["run_id"], results["outcome"], strict=True))
    groups: dict[str | None, list[RunRecord]] = defaultdict(list)
    for record in study.records:
        if outcomes.get(record.run_id) not in (None, "excluded"):
            groups[label_for(record)].append(record)

    windows = {}
    for label, records in groups.items():
        times = [utc_send_time(r.timestamp) for r in records]
        windows[label] = (min(times), max(times))
    known = sorted(
        (label for label in groups if label is not None),
        key=lambda label: (windows[label][0], label),
    )
    ordered: list[str | None] = list(known)
    if None in groups:
        ordered.append(None)
    cohorts = []
    named_outcomes = []
    for label in ordered:
        records = groups[label]
        first, last = windows[label]
        window: CohortWindow = {
            "first_recorded_at": first.isoformat(),
            "last_recorded_at": last.isoformat(),
            "included_runs": len(records),
        }
        conditions, counts = _outcomes(definition, records, outcomes)
        cohorts.append(Cohort(label, records, window, conditions))
        if shared_tasks and label is not None:
            named_outcomes.append(counts)
    if shared_tasks:
        _add_shared_rates(cohorts, named_outcomes)
    totals: StudyTotals = {
        "experiment_id": definition.experiment_id,
        "experiment_version": definition.experiment_version,
        "definition_sha256": definition.sha256(),
        "service": definition.service,
        "platform": definition.platform,
        "synthetic_data": study.is_synthetic(),
        "planned_runs": len(plan.runs),
        "recorded_runs": len(results),
        "excluded_runs": int(results["excluded"].sum()),
        "warnings": dict(sorted(Counter(issue.code for issue in validation.warnings).items())),
        "total_tasks": len(definition.tasks),
    }
    overlaps = []
    for index, left in enumerate(known):
        for j in range(index + 1, len(known)):
            right = known[j]
            if windows[right][0] > windows[left][1]:
                break  # All subsequent windows start even later.
            overlaps.append([left, right])
    return totals, cohorts, overlaps
