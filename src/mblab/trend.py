"""Descriptive client-version cohorts within one registered manual study."""

from __future__ import annotations

from mblab.cohorts import CohortCondition, CohortWindow, StudyTotals, collect_cohorts
from mblab.records import observed_client_version
from mblab.schema import RunRecord
from mblab.study import Study


class VersionCohort(CohortWindow):
    client_version: str | None
    conditions: list[CohortCondition]


class Trend(StudyTotals):
    versions: list[VersionCohort]
    overlapping_versions: list[list[str]]


def _client_version(record: RunRecord) -> str | None:
    return observed_client_version(record.client_version, "manual_ui")


def summarize_trend(study: Study, *, shared_tasks: bool = False) -> Trend:
    """Summarize included runs without attributing differences to app updates.

    Versions are recorded labels, not inferred releases. Unknown versions form
    a separate cohort. Windows use sent timestamps and overlap inclusively.
    """
    totals, cohorts, overlaps = collect_cohorts(
        study, "manual_ui", _client_version, shared_tasks=shared_tasks
    )
    return {
        **totals,
        "versions": [
            {"client_version": cohort.label, **cohort.window, "conditions": cohort.conditions}
            for cohort in cohorts
        ],
        "overlapping_versions": overlaps,
    }
