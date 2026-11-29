"""Descriptive cohorts by returned model ID within one registered official API study."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import TypedDict

from mblab.cohorts import Cohort, CohortCondition, CohortWindow, StudyTotals, collect_cohorts
from mblab.schema import RunRecord
from mblab.study import Study


class Composition(TypedDict):
    counts: dict[str, int]
    missing_runs: int


class ApiCohortCondition(CohortCondition):
    requested_effort: str
    missing_echoed_effort: int
    mismatched_echoed_effort: int


class ModelCohort(CohortWindow):
    returned_model: str | None
    sdk_versions: Composition
    service_tiers: Composition
    conditions: list[ApiCohortCondition]


class ApiTrend(StudyTotals):
    requested_model: str
    max_output_tokens: int | None
    models: list[ModelCohort]
    overlapping_models: list[list[str]]


def _nonblank(value: str | None) -> str | None:
    """Keep identifiers exactly as returned when there is an observable value."""
    return value if value and value.strip() else None


def _returned_model(record: RunRecord) -> str | None:
    reported = record.api_reported
    return _nonblank(reported.model) if reported is not None else None


def _sdk_version(record: RunRecord) -> str | None:
    label = record.client_version
    if label.strip().lower() in {"unknown", "openai-python unknown"}:
        return None
    return _nonblank(label)


def _composition(values: Iterable[str | None]) -> Composition:
    counts: Counter[str] = Counter()
    missing = 0
    for value in values:
        if value is None:
            missing += 1
        else:
            counts[value] += 1
    return {"counts": dict(sorted(counts.items())), "missing_runs": missing}


def _model_cohort(cohort: Cohort, efforts: dict[str, str]) -> ModelCohort:
    missing: Counter[str] = Counter()
    mismatched: Counter[str] = Counter()
    for record in cohort.records:
        reported = record.api_reported
        echo = _nonblank(reported.reasoning_effort) if reported is not None else None
        if echo is None:
            missing[record.condition_id] += 1
        elif echo != efforts[record.condition_id]:
            mismatched[record.condition_id] += 1

    return {
        "returned_model": cohort.label,
        **cohort.window,
        "sdk_versions": _composition(_sdk_version(record) for record in cohort.records),
        "service_tiers": _composition(
            _nonblank(record.api_reported.service_tier) if record.api_reported is not None else None
            for record in cohort.records
        ),
        "conditions": [
            {
                **condition,
                "requested_effort": efforts[condition["condition_id"]],
                "missing_echoed_effort": missing[condition["condition_id"]],
                "mismatched_echoed_effort": mismatched[condition["condition_id"]],
            }
            for condition in cohort.conditions
        ],
    }


def summarize_api_trend(study: Study) -> ApiTrend:
    """Report returned model IDs and local outcome counts for included records."""
    totals, cohorts, overlaps = collect_cohorts(study, "official_api", _returned_model)
    definition = study.definition
    assert definition.api is not None  # required by the official_api definition schema
    efforts: dict[str, str] = {}
    for condition in definition.conditions:
        effort = definition.option(condition.model_selection).reasoning_effort
        assert effort is not None  # every official_api selection has a registered effort
        efforts[condition.id] = effort
    return {
        **totals,
        "requested_model": definition.api.model,
        "max_output_tokens": definition.api.max_output_tokens,
        "models": [_model_cohort(cohort, efforts) for cohort in cohorts],
        "overlapping_models": overlaps,
    }
