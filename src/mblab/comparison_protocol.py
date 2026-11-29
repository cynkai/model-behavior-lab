"""Integrity gates for registered studies and compatibility of manual comparisons."""

from __future__ import annotations

from datetime import UTC, datetime

from mblab.plan import generate_plan
from mblab.schema import ExecutionMethod
from mblab.study import Study, StudyError
from mblab.validate import ValidationReport, validate_study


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
    if (
        plan.experiment_id != definition.experiment_id
        or plan.experiment_version != definition.experiment_version
        or plan.strategy != definition.randomization.strategy
    ):
        raise StudyError(f"{label}: plan identity or strategy differs from the definition.")

    expected = generate_plan(definition, seed=plan.seed, now=plan.generated_at)
    expected_slots = {(run.condition_id, run.task_id, run.repetition): run for run in expected.runs}
    slots = [(run.condition_id, run.task_id, run.repetition) for run in plan.runs]
    if len(slots) != len(expected_slots) or set(slots) != set(expected_slots):
        raise StudyError(f"{label}: plan does not contain the complete registered run matrix.")
    for slot, run in zip(slots, plan.runs, strict=True):
        # A hand-planned order and arbitrary unique run IDs do not change a cell's identity.
        ignored = {"run_id", "sequence"}
        if run.model_dump(exclude=ignored) != expected_slots[slot].model_dump(exclude=ignored):
            raise StudyError(f"{label}: a planned run differs from its registered condition.")

    report = validate_study(study)
    if report.errors:
        codes = ", ".join(sorted({issue.code for issue in report.errors}))
        raise StudyError(f"{label}: validation errors ({codes}); run mblab validate locally.")
    seen_response_ids: set[str] = set()
    for record in study.records:
        if record.excluded:
            continue
        if (
            record.definition_sha256 is not None
            and record.definition_sha256 != plan.definition_sha256
        ) or record.experiment_version != plan.experiment_version:
            raise StudyError(f"{label}: an included record differs from the registered definition.")
        if expected_method == "official_api" and record.api_reported is not None:
            response_id = (record.api_reported.response_id or "").strip()
            if response_id:
                if response_id in seen_response_ids:
                    raise StudyError(f"{label}: duplicate response ID among included API records.")
                seen_response_ids.add(response_id)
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
