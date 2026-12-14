"""Descriptive distributions of separate, protocol-compatible manual collections."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Literal, NotRequired, TypedDict

from mblab.comparison import (
    Counts,
    SharedTasks,
    StudySummary,
    TaskOutcomes,
    shared_task_rates,
    summarize_study,
)
from mblab.comparison_protocol import (
    check_matching_protocol,
    included_record_overlaps,
    study_directory_identity,
    validate_manual_study,
)
from mblab.study import Study, StudyError


class IndexedStudySummary(StudySummary):
    study_index: int


class IndexedCounts(TypedDict):
    study_index: int
    counts: Counts


class RateSummary(TypedDict):
    median: float | None
    min: float | None
    max: float | None
    studies_with_rate: int
    studies_without_rate: int


class ReplicationCondition(TypedDict):
    condition_id: str
    model_selection: str
    message_override: str | None
    studies: list[IndexedCounts]
    accuracy: RateSummary
    success_rate: RateSummary
    shared_tasks: NotRequired[SharedTasks]


class ReplicationSummary(TypedDict):
    synthetic_data: bool
    independence_verified: Literal[False]
    total_studies: int
    total_tasks: int
    studies: list[IndexedStudySummary]
    conditions: list[ReplicationCondition]


def _rate_summary(rates: Sequence[float | None]) -> RateSummary:
    available = [rate for rate in rates if rate is not None]
    return {
        "median": median(available) if available else None,
        "min": min(available) if available else None,
        "max": max(available) if available else None,
        "studies_with_rate": len(available),
        "studies_without_rate": len(rates) - len(available),
    }


def summarize_replications(
    studies: Sequence[Study], *, shared_tasks: bool = False
) -> ReplicationSummary:
    """Summarize unweighted study rates without pooling observations.

    Reject reused resolved roots and overlapping canonical full included record
    payloads. Payload digests live only in memory. Shared run IDs or answers alone
    are allowed; these narrow checks do not verify collection independence.
    """
    if len(studies) < 2:
        raise StudyError("Replications require at least two distinct study directories.")
    roots: dict[Path | tuple[int, int], int] = {}
    for index, study in enumerate(studies, start=1):
        identity = study_directory_identity(study.root)
        if identity in roots:
            raise StudyError(
                f"Studies {roots[identity]}/{index}: study directories must be distinct."
            )
        roots[identity] = index

    reports = [
        validate_manual_study(study, f"Study {index}")
        for index, study in enumerate(studies, start=1)
    ]
    for index, study in enumerate(studies[1:], start=2):
        check_matching_protocol(studies[0], study, f"Studies 1/{index}")

    overlap = next(included_record_overlaps(studies), None)
    if overlap is not None:
        first, second = overlap
        raise StudyError(f"Studies {first}/{second}: identical included record payloads overlap.")

    outcomes: list[TaskOutcomes] = [{} for _ in studies] if shared_tasks else []
    summaries = [
        summarize_study(study, report, task_outcomes=outcomes[i] if shared_tasks else None)
        for i, (study, report) in enumerate(zip(studies, reports, strict=True))
    ]
    indexed_studies: list[IndexedStudySummary] = [
        {**summary, "study_index": index} for index, (summary, _) in enumerate(summaries, start=1)
    ]
    definition = studies[0].definition
    conditions: list[ReplicationCondition] = []
    for condition in definition.conditions:
        counts: list[IndexedCounts] = [
            {"study_index": index, "counts": study_counts[condition.id]}
            for index, (_, study_counts) in enumerate(summaries, start=1)
        ]
        conditions.append(
            {
                "condition_id": condition.id,
                "model_selection": definition.option_label(condition.model_selection),
                "message_override": (
                    definition.option_label(condition.message_override)
                    if condition.message_override is not None
                    else None
                ),
                "studies": counts,
                "accuracy": _rate_summary([item["counts"]["accuracy"] for item in counts]),
                "success_rate": _rate_summary([item["counts"]["success_rate"] for item in counts]),
            }
        )
    if shared_tasks:
        for row in conditions:
            row["shared_tasks"] = shared_task_rates(row["condition_id"], outcomes)
    return {
        "synthetic_data": studies[0].is_synthetic(),
        "independence_verified": False,
        "total_studies": len(studies),
        "total_tasks": len(definition.tasks),
        "studies": indexed_studies,
        "conditions": conditions,
    }
