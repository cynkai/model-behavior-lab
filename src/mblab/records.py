"""Helpers for building observation records from a plan entry."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
from decimal import Decimal, InvalidOperation, localcontext
from math import inf, isfinite
from sys import float_info
from typing import TYPE_CHECKING, Any, assert_never

from mblab.plan import incompatible_conditions
from mblab.schema import (
    Confounder,
    ExecutionMethod,
    ExperimentDefinition,
    PlannedRun,
    ResponseStatus,
    RunPlan,
    RunRecord,
    check_decimal_value,
)

if TYPE_CHECKING:
    from mblab.study import Study

_DURATION_PART = re.compile(
    r"(\d+(?:[.,]\d+)?|\.\d+) *"
    r"(hours?|hrs?|h|시간|minutes?|mins?|m|분|seconds?|secs?|s|초)"
    r"(?:,? (?:and )?(?=[\d.]))?"
)
_UNIT_SECONDS = {"h": 3600, "시": 3600, "m": 60, "분": 60, "s": 1, "초": 1}
#: "1,050" could be 1050 (thousands separator) or 1.050 (decimal comma).
_GROUPED_THOUSANDS = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:[eE][+-]?\d+)?")


def observed_api_text(value: str | None) -> str | None:
    """Retain exact nonblank API text for summaries without changing raw evidence."""
    return value if value and value.strip() else None


def observed_client_version(value: str, method: ExecutionMethod) -> str | None:
    """Normalize missing labels and manual whitespace, retaining exact known SDK labels."""
    label = value.strip()
    if not label or label.lower() == "unknown":
        return None
    match method:
        case "manual_ui":
            return label
        case "official_api":
            return None if label.lower() == "openai-python unknown" else value
        case unreachable:
            assert_never(unreachable)


def _decimal_text(text: str, what: str) -> str:
    """Normalize a number typed by hand, retaining the decimal-comma ambiguity check.

    A value such as "1,050" is refused: read as a decimal comma it is 1.05, read as a
    thousands separator 1050, and guessing would silently be off by a factor of 1000.
    """
    value = text.strip()
    if _GROUPED_THOUSANDS.fullmatch(value.replace("_", "")):
        raise ValueError(
            f"{what} {text!r} is ambiguous (1050 or 1.05?); write it without a thousands "
            "separator, e.g. 1050 or 1.05"
        )
    return value.replace(",", ".")


def parse_decimal(text: str, what: str, *, measurement: bool = False) -> float:
    """Accept a decimal point or comma. Measured seconds must be nonnegative and lossless."""
    value = _decimal_text(text, what)
    try:
        parsed = float(value)
    except ValueError:
        raise ValueError(f"{what} {text!r} is not a number") from None
    if measurement:
        if not isfinite(parsed) or parsed < 0:
            raise ValueError(f"Enter finite, nonnegative {what}.")
        try:
            check_decimal_value(value, parsed)
        except ValueError as exc:
            raise ValueError(f"{what}: {exc}") from None
    return parsed


def parse_exact_decimal(text: str, what: str) -> Decimal:
    """Read a finite decimal without rounding, using the existing float input syntax."""
    value = _decimal_text(text, what)
    try:
        float(value)  # Decimal alone accepts malformed underscores such as "1__0".
        exact = Decimal(value)
    except (ValueError, InvalidOperation):
        raise ValueError(f"{what} {text!r} is not a number") from None
    if not exact.is_finite():
        raise ValueError(f"{what} {text!r} must be finite")
    return exact


def parse_thinking_seconds(text: str | None) -> float | None:
    """Parse a client-displayed duration such as "Thought for 1m 12s" or "1분 12초".

    Infer seconds only when the entire display gives one duration in descending
    units. The record retains the original text even when it cannot be parsed.
    """
    if not text:
        return None
    label = " ".join(text.casefold().split()).removesuffix(".").rstrip()
    duration = label.removeprefix("thought for ").removesuffix("동안 생각함").rstrip()
    total = Decimal(0)
    position = 0
    previous_scale = inf
    with localcontext() as context:
        # Keep all displayed digits plus room for the factor 3600 and a carry.
        context.prec = len(duration) + 5
        while position < len(duration):
            part = _DURATION_PART.match(duration, position)
            if part is None:
                return None
            number, unit = part.groups()
            scale = _UNIT_SECONDS[unit[0]]
            if scale >= previous_scale or _GROUPED_THOUSANDS.fullmatch(number):
                return None
            amount = Decimal(number.replace(",", "."))
            # Even multiplying by the unit could overflow for a very long display.
            if amount.adjusted() > float_info.max_10_exp:
                return None
            total += amount * scale
            previous_scale = scale
            position = part.end()
    seconds = float(total)
    return seconds if duration and isfinite(seconds) and Decimal(str(seconds)) == total else None


#: Fields that say which planned run a record belongs to. A record must agree with its
#: plan entry on all of them, or it describes a different run (another study, a pilot).
PLAN_IDENTITY_FIELDS = (
    "experiment_id",
    "platform",
    "execution_method",
    "condition_id",
    "model_selection",
    "message_override",
    "task_id",
    "repetition",
)


def identity_conflicts(record: RunRecord, run: PlannedRun) -> list[str]:
    """The identity fields in which ``record`` differs from its plan entry."""
    return [name for name in PLAN_IDENTITY_FIELDS if getattr(record, name) != getattr(run, name)]


def api_definition_mismatch(record: RunRecord, plan: RunPlan | None) -> bool:
    """The API runner requires the exact registration. Older records can lack its hash."""
    return (
        record.execution_method == "official_api"
        and plan is not None
        and record.definition_sha256 is not None
        and record.definition_sha256 != plan.definition_sha256
    )


def invalid_confounders(
    record: RunRecord, rules: dict[str, Confounder]
) -> Iterator[tuple[str, Confounder | None]]:
    """Yield invalid entries with their rule, or None for an undeclared key."""
    for key, value in record.confounders.items():
        rule = rules.get(key)
        if rule is None or value not in rule.allowed_values:
            yield key, rule


def plan_fields(run: PlannedRun) -> dict[str, Any]:
    """Fields a record copies from its plan entry."""
    return {
        "run_id": run.run_id,
        "experiment_version": run.experiment_version,
        **{name: getattr(run, name) for name in PLAN_IDENTITY_FIELDS},
    }


def build_record(
    run: PlannedRun,
    definition: ExperimentDefinition,
    plan: RunPlan | None,
    **observed: Any,
) -> RunRecord:
    """Combine a plan entry with observed fields and validate the result.

    ``definition_sha256`` is the hash of ``definition``, the experiment.yaml in force
    when the run was recorded, so a change made after planning shows in each record
    collected under it (validation compares it with the hash in plan.json).
    """
    fields = plan_fields(run)
    fields["definition_sha256"] = definition.sha256()
    fields["prompt_text"] = definition.task(run.task_id).prompt
    fields["recorded_at"] = datetime.now().astimezone()
    fields.update(observed)
    if fields.get("thinking_text") and fields.get("thinking_seconds") is None:
        fields["thinking_seconds"] = parse_thinking_seconds(fields["thinking_text"])
    return RunRecord.model_validate(fields)


def next_pending(plan: RunPlan, recorded: set[str]) -> PlannedRun | None:
    for run in sorted(plan.runs, key=lambda r: r.sequence):
        if run.run_id not in recorded:
            return run
    return None


def condition_instructions(definition: ExperimentDefinition, run: PlannedRun) -> list[str]:
    """Plain-language steps for setting up the client for this run."""
    if definition.execution_method == "official_api" and definition.api is not None:
        effort = definition.option(run.model_selection).reasoning_effort
        return [
            f"Sent by `mblab run-api` as one independent request: model {definition.api.model}, "
            f"reasoning.effort={effort}, store=false.",
            "Preview it without sending anything: mblab run-api --dry-run",
        ]
    default_label = definition.option_label(run.model_selection)
    steps = [
        "Start a NEW conversation.",
        f"Set the default model selection to: {default_label}",
    ]
    if run.message_override:
        steps.append(
            f"Choose the per-message selection (long-press send): "
            f"{definition.option_label(run.message_override)}"
        )
    else:
        steps.append("Do NOT use a per-message selection (plain tap on send).")
    steps.append("Paste the prompt exactly as shown, start the stopwatch, and send.")
    return steps


def unplaced_records(study: Study) -> dict[str, list[str]]:
    """Records analysis cannot place, by reason, as run ids in file order.

    A record is left out of every number if its run is not planned (or its task is no
    longer defined), if it disagrees with its plan entry on the experiment, condition,
    selections, task, or repetition (a record from another study or a pilot, or an
    edited condition), if the working settings no longer describe the registered
    condition, or if the run has more than one record (no copy is preferred
    over another). `mblab validate` reports each of these as an error.
    """
    plan_runs = study.plan.by_run_id() if study.plan else {}
    incompatible = incompatible_conditions(study.plan, study.definition)
    task_ids = {t.id for t in study.definition.tasks}
    copies = Counter(r.run_id for r in study.records)
    out: dict[str, list[str]] = {}
    for rec in study.records:
        run = plan_runs.get(rec.run_id)
        if run is None or rec.task_id not in task_ids:
            reason = "run not planned or task not defined"
        elif copies[rec.run_id] > 1:
            reason = "several records for one run"
        elif identity_conflicts(rec, run):
            reason = "identity differs from the plan"
        elif rec.experiment_version != run.experiment_version and (
            not rec.excluded or rec.execution_method == "official_api"
        ):
            reason = "experiment version differs from the plan"
        elif api_definition_mismatch(rec, study.plan):
            reason = "API request definition differs from the plan"
        elif run.condition_id in incompatible:
            reason = "condition settings differ from the registered plan"
        else:
            continue
        out.setdefault(reason, []).append(rec.run_id)
    return out


def api_response_id(record: RunRecord) -> str:
    """Normalize the provider identifier; missing IDs do not establish duplication."""
    usage = record.api_reported
    return (usage.response_id or "").strip() if usage is not None else ""


def api_response_status(
    provider_status: str | None, *, refusal_only: bool
) -> ResponseStatus | None:
    """Map the synchronous runner's terminal statuses to recorded outcomes."""
    match provider_status:
        case "completed":
            return "refused" if refusal_only else "completed"
        case "incomplete":
            return "incomplete"
        case "failed":
            return "error"
        case _:
            return None


def api_status_mismatch(record: RunRecord) -> bool:
    """Check an explicit provider status. Older records may omit status or refusal content."""
    reported = record.api_reported
    if reported is None or reported.status is None:
        return False
    expected = api_response_status(
        reported.status, refusal_only=record.response_status == "refused"
    )
    return expected != record.response_status


def duplicate_api_response_runs(
    study: Study, *, include_excluded: bool = False, unplaced: set[str] | None = None
) -> set[str]:
    """Find repeated responses among placed, protocol-included API observations.

    Unplaced or protocol-excluded rows cannot invalidate an otherwise unique included
    observation. All included copies are withheld; choosing one would privilege its
    condition. Billing sets include_excluded to consider placed deviations too.
    """
    if study.definition.execution_method != "official_api":
        return set()
    if unplaced is None:
        unplaced = {run_id for ids in unplaced_records(study).values() for run_id in ids}
    candidates = [
        record
        for record in study.records
        if record.run_id not in unplaced
        and (include_excluded or not record.excluded)
        and record.execution_method == "official_api"
    ]
    counts = Counter(api_response_id(record) for record in candidates)
    return {
        record.run_id
        for record in candidates
        if (response_id := api_response_id(record)) and counts[response_id] > 1
    }


def analysis_exclusions(study: Study) -> dict[str, list[str]]:
    """Records withheld from scientific summaries, grouped by observable reason."""
    out = unplaced_records(study)
    if study.definition.execution_method != "official_api":
        return out
    unplaced = {run_id for ids in out.values() for run_id in ids}
    duplicates = duplicate_api_response_runs(study, unplaced=unplaced)
    if duplicates:
        out["duplicate API response ID among included records"] = [
            record.run_id for record in study.records if record.run_id in duplicates
        ]
    already_omitted = unplaced | duplicates
    mismatches = [
        record.run_id
        for record in study.records
        if record.run_id not in already_omitted and api_status_mismatch(record)
    ]
    if mismatches:
        out["record outcome conflicts with API status"] = mismatches
    return out


def included_completions(study: Study, left_out: set[str] | None = None) -> Iterator[RunRecord]:
    """Yield completed, protocol-adherent records eligible as distinct observations."""
    if left_out is None:
        left_out = {run_id for ids in analysis_exclusions(study).values() for run_id in ids}
    for record in study.records:
        if (
            record.run_id not in left_out
            and not record.excluded
            and record.response_status == "completed"
        ):
            yield record
