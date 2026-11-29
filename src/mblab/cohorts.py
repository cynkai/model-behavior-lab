"""Within-study observation windows and descriptive outcomes shared by trend reports."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC
from itertools import combinations
from typing import TypedDict

from pandas import DataFrame

from mblab.analysis import AnalysisSettings, build_results, summarize_conditions
from mblab.comparison_protocol import validate_registered_study
from mblab.schema import ExecutionMethod, ExperimentDefinition, RunRecord
from mblab.study import Study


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
    definition: ExperimentDefinition, cohort: DataFrame, settings: AnalysisSettings
) -> list[CohortCondition]:
    summaries = summarize_conditions(definition, None, cohort, settings, None)
    scored = cohort[cohort["score_status"].isin(["scored", "format_failure"])]
    conditions: list[CohortCondition] = []
    for row in summaries.itertuples(index=False):
        condition_id = str(row.condition_id)
        task_counts = Counter(scored.loc[scored["condition_id"] == condition_id, "task_id"])
        n_scored = int(row.n_scored)
        n_correct = int(row.n_correct)
        n_pending = int(row.n_pending_manual)
        denominator = int(row.n_included) - n_pending
        conditions.append(
            {
                "condition_id": condition_id,
                "included_runs": int(row.n_included),
                "pending_manual": n_pending,
                "scored_runs": n_scored,
                "correct_runs": n_correct,
                "accuracy": n_correct / n_scored if n_scored else None,
                "success_denominator": denominator,
                "success_rate": n_correct / denominator if denominator else None,
                "scored_tasks": len(task_counts),
                "task_scored_runs": {task.id: task_counts[task.id] for task in definition.tasks},
            }
        )
    return conditions


def collect_cohorts(
    study: Study, method: ExecutionMethod, label_for: Callable[[RunRecord], str | None]
) -> tuple[StudyTotals, list[Cohort], list[list[str]]]:
    """Place included records, order labels by first observation, and compare known windows."""
    validation = validate_registered_study(study, "Study", method)
    definition = study.definition
    plan = study.require_plan()
    results = build_results(study)
    indexed = results.set_index("run_id", drop=False)
    included_ids = set(results.loc[~results["excluded"], "run_id"])
    groups: dict[str | None, list[RunRecord]] = defaultdict(list)
    for record in study.records:
        if record.run_id in included_ids:
            groups[label_for(record)].append(record)

    windows = {}
    for label, records in groups.items():
        times = [r.timestamp.astimezone(UTC) for r in records]
        windows[label] = (min(times), max(times))
    known = sorted(
        (label for label in groups if label is not None),
        key=lambda label: (windows[label][0], label),
    )
    ordered: list[str | None] = list(known)
    if None in groups:
        ordered.append(None)
    settings = AnalysisSettings.preregistered(definition, plan)
    cohorts = []
    for label in ordered:
        records = groups[label]
        subset = indexed.loc[[r.run_id for r in records]]
        first, last = windows[label]
        window: CohortWindow = {
            "first_recorded_at": first.isoformat(),
            "last_recorded_at": last.isoformat(),
            "included_runs": len(records),
        }
        cohorts.append(Cohort(label, records, window, _outcomes(definition, subset, settings)))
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
    overlaps = [
        [left, right]
        for left, right in combinations(known, 2)
        if windows[left][0] <= windows[right][1] and windows[right][0] <= windows[left][1]
    ]
    return totals, cohorts, overlaps
