"""Descriptive client-version cohorts within one registered manual study."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from itertools import combinations
from typing import TypedDict

from mblab.analysis import AnalysisSettings, build_results, summarize_conditions
from mblab.comparison_protocol import validate_manual_study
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


class VersionCohort(TypedDict):
    client_version: str | None
    first_recorded_at: str
    last_recorded_at: str
    included_runs: int
    conditions: list[CohortCondition]


class Trend(TypedDict):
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
    versions: list[VersionCohort]
    overlapping_versions: list[list[str]]


def summarize_trend(study: Study) -> Trend:
    """Summarize included runs without attributing differences to app updates.

    Versions are recorded labels, not inferred releases. Unknown versions form
    a separate cohort. Windows use sent timestamps and overlap inclusively.
    """
    validation = validate_manual_study(study, "Study")
    definition = study.definition
    plan = study.require_plan()
    results = build_results(study)
    indexed = results.set_index("run_id", drop=False)
    included_ids = set(results.loc[~results["excluded"], "run_id"])
    groups: dict[str | None, list[str]] = {}
    timestamps: dict[str | None, list[datetime]] = {}
    for record in study.records:
        if record.run_id not in included_ids:
            continue
        label = record.client_version.strip()
        version = label if label and label.lower() != "unknown" else None
        groups.setdefault(version, []).append(record.run_id)
        timestamps.setdefault(version, []).append(record.timestamp.astimezone(UTC))
    windows = {version: (min(times), max(times)) for version, times in timestamps.items()}
    known = sorted(
        (version for version in groups if version is not None),
        key=lambda version: (windows[version][0], version),
    )
    ordered: list[str | None] = list(known)
    if None in groups:
        ordered.append(None)
    settings = AnalysisSettings.preregistered(definition, study.plan)
    versions: list[VersionCohort] = []
    for version in ordered:
        cohort = indexed.loc[groups[version]]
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
                    "task_scored_runs": {
                        task.id: task_counts[task.id] for task in definition.tasks
                    },
                }
            )
        first, last = windows[version]
        versions.append(
            {
                "client_version": version,
                "first_recorded_at": first.isoformat(),
                "last_recorded_at": last.isoformat(),
                "included_runs": len(cohort),
                "conditions": conditions,
            }
        )
    return {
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
        "versions": versions,
        "overlapping_versions": [
            [left, right]
            for left, right in combinations(known, 2)
            if windows[left][0] <= windows[right][1] and windows[right][0] <= windows[left][1]
        ],
    }
