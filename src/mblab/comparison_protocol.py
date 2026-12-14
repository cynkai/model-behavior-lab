"""Integrity gates for registered studies and compatibility of manual comparisons."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mblab.schema import ExecutionMethod, RunRecord
from mblab.study import Study, StudyError
from mblab.timestamps import instant_key
from mblab.validate import ValidationReport, validate_study

_MICROSECOND = timedelta(microseconds=1)


def _record_digest(record: RunRecord) -> bytes:
    payload = record.model_dump(mode="json", exclude={"timestamp", "recorded_at"})
    for name, stamp in (("timestamp", record.timestamp), ("recorded_at", record.recorded_at)):
        # An exact integer also covers instants beyond the representable UTC calendar.
        payload[name] = instant_key(stamp) // _MICROSECOND if stamp is not None else None
    # JSON spells signed zeros differently even though they measure the same duration.
    for name in ("latency_seconds", "thinking_seconds"):
        if payload[name] == 0:
            payload[name] = 0.0
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).digest()


def included_record_overlaps(studies: Iterable[Study]) -> Iterator[tuple[int, int]]:
    """Yield the first and current study numbers for each repeated full included record.

    Callers validate the studies first so every run has at most one record in its study.
    Only digests are retained while scanning. Neither record text nor digests are returned.
    """
    seen: dict[bytes, int] = {}
    for index, study in enumerate(studies, start=1):
        for record in study.records:
            if not record.excluded:
                first = seen.setdefault(_record_digest(record), index)
                if first != index:
                    yield first, index


def study_directory_identity(root: Path) -> Path | tuple[int, int]:
    """Identify physical directories while supporting uncreated in-memory roots."""
    resolved = root.resolve()
    try:
        status = resolved.stat()
    except FileNotFoundError:
        return resolved
    return status.st_dev, status.st_ino


def utc_send_time(timestamp: datetime) -> datetime:
    """Convert a recorded, offset-aware send time for summaries that report UTC."""
    try:
        return timestamp.astimezone(UTC)
    except OverflowError:
        raise StudyError(
            "A send time falls outside the supported UTC date range (years 1 to 9999). "
            "Check the recorded date and offset."
        ) from None


def validate_registered_study(
    study: Study, label: str, expected_method: ExecutionMethod
) -> ValidationReport:
    """Validate one study without exposing its contents in error messages."""
    definition = study.definition
    if definition.execution_method != expected_method:
        raise StudyError(f"{label}: this command requires {expected_method} execution.")
    if definition.pilot:
        raise StudyError(f"{label}: pilot studies are unsupported.")
    plan = study.plan
    if plan is None:
        raise StudyError(f"{label}: a registered plan is required.")
    if (
        plan.definition_sha256 != definition.sha256()
        or plan.definition_snapshot != definition.model_dump(mode="json")
    ):
        raise StudyError(f"{label}: the definition differs from its registered plan.")
    report = validate_study(study)
    for issue in report.errors:
        if issue.code == "plan_corrupt":
            raise StudyError(f"{label}: {issue.message}")
        if issue.code == "duplicate_api_response":
            raise StudyError(f"{label}: duplicate response ID among included API records.")
    if report.errors:
        codes = ", ".join(sorted({issue.code for issue in report.errors}))
        raise StudyError(f"{label}: validation errors ({codes}); run mblab validate locally.")
    for record in study.records:
        if record.excluded:
            continue
        if (
            record.definition_sha256 is not None
            and record.definition_sha256 != plan.definition_sha256
        ) or record.experiment_version != plan.experiment_version:
            raise StudyError(f"{label}: an included record differs from the registered definition.")
        if record.prompt_text != definition.task(record.task_id).prompt:
            raise StudyError(f"{label}: an included record differs from the registered prompt.")
    return report


def validate_manual_study(study: Study, label: str) -> ValidationReport:
    return validate_registered_study(study, label, "manual_ui")


def check_comparable(left: Study, right: Study) -> tuple[ValidationReport, ValidationReport]:
    """Reject incompatible protocols; return reports for safe warning/count summaries.

    Identity, order, repetitions, platforms, and descriptive metadata can differ
    between studies. Tasks and selected options must retain the same meaning.
    Raw validation messages can contain private data; callers should expose codes
    and counts rather than copying those messages into comparison artifacts.
    """
    if study_directory_identity(left.root) == study_directory_identity(right.root):
        raise StudyError("Provide two different study directories.")
    left_report = validate_manual_study(left, "Left study")
    right_report = validate_manual_study(right, "Right study")
    check_matching_protocol(left, right, "Left/Right studies")
    return left_report, right_report


def check_matching_protocol(left: Study, right: Study, label: str) -> None:
    """Compare protocols after each collection has passed its integrity gate."""
    if left.definition.service != right.definition.service:
        raise StudyError(f"{label}: service must match exactly.")
    if left.is_synthetic() != right.is_synthetic():
        raise StudyError(f"{label}: observed and synthetic data cannot be compared.")

    left_tasks = {task.id: task for task in left.definition.tasks}
    right_tasks = {task.id: task for task in right.definition.tasks}
    if left_tasks.keys() != right_tasks.keys():
        raise StudyError(f"{label}: task IDs must match.")
    for task_id, task in left_tasks.items():
        other = right_tasks[task_id]
        if (
            task.prompt != other.prompt
            or task.scoring != other.scoring
            or task.reference_answer != other.reference_answer
        ):
            raise StudyError(f"{label}: task prompts, scoring, and reference answers must match.")

    left_conditions = {condition.id: condition for condition in left.definition.conditions}
    right_conditions = {condition.id: condition for condition in right.definition.conditions}
    if left_conditions.keys() != right_conditions.keys():
        raise StudyError(f"{label}: condition IDs must match.")
    for condition_id, condition in left_conditions.items():
        other = right_conditions[condition_id]
        if (
            condition.model_selection != other.model_selection
            or condition.message_override != other.message_override
        ):
            raise StudyError(f"{label}: condition selections and per-message overrides must match.")
        for option_id in (condition.model_selection, condition.message_override):
            if option_id is not None and (
                left.definition.option(option_id).label != right.definition.option(option_id).label
            ):
                raise StudyError(f"{label}: selected option labels must match exactly.")
