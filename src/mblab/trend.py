"""Descriptive client-version cohorts within one registered manual study."""

from __future__ import annotations

from mblab.cohorts import CohortCondition, CohortWindow, StudyTotals, collect_cohorts
from mblab.schema import RunRecord
from mblab.study import Study


class VersionCohort(CohortWindow):
    client_version: str | None
    conditions: list[CohortCondition]


class Trend(StudyTotals):
    versions: list[VersionCohort]
    overlapping_versions: list[list[str]]


def _client_version(record: RunRecord) -> str | None:
    label = record.client_version.strip()
    return label if label and label.lower() != "unknown" else None


def summarize_trend(study: Study) -> Trend:
    """Summarize included runs without attributing differences to app updates.

    Versions are recorded labels, not inferred releases. Unknown versions form
    a separate cohort. Windows use sent timestamps and overlap inclusively.
    """
    totals, cohorts, overlaps = collect_cohorts(study, "manual_ui", _client_version)
    return {
        **totals,
        "versions": [
            {"client_version": cohort.label, **cohort.window, "conditions": cohort.conditions}
            for cohort in cohorts
        ],
        "overlapping_versions": overlaps,
    }
