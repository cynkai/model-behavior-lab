"""CSV/JSON exchange: entry templates, importing observations, merging records.

The CSV template has one row per planned run, so results can be typed into a
spreadsheet and imported later. Rows that were not filled in are skipped.

Every imported record must belong to this study's plan: its run id must be planned
and its identity (experiment, condition, selections, task, repetition) must match the
plan entry. Records of an ``official_api`` study come only from ``mblab run-api``, so
those studies take no CSV entry and only JSON records that carry the API's values.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from functools import cached_property
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, ValidationError

from mblab.csvcells import read_csv_sheet, sheet_text, to_cell
from mblab.import_json import JsonFloat, parse_import_json
from mblab.plan import registered_definition
from mblab.records import (
    api_definition_mismatch,
    api_status_mismatch,
    build_record,
    duplicate_api_response_runs,
    identity_conflicts,
    invalid_confounders,
    parse_decimal,
)
from mblab.schema import Confounder, ExperimentDefinition, PlannedRun, RunPlan, RunRecord
from mblab.study import (
    DEFINITION_FILE,
    RECORDS_FILE,
    Study,
    StudyError,
    append_jsonl,
    atomic_output_path,
    check_ledger_destinations,
    format_validation_error,
    load_definition,
    load_model_lines,
    load_plan,
    read_jsonl,
    rewrite_jsonl_lines,
    write_lock,
)
from mblab.timestamps import parse_iso_time

PLAN_COLUMNS = [
    "run_id",
    "experiment_id",
    "sequence",
    "condition_id",
    "model_selection",
    "message_override",
    "task_id",
    "repetition",
]
EXTRA_PLAN_COLUMNS = ("platform", "execution_method", "experiment_version", "block")
ENTRY_COLUMNS = [
    "timestamp",
    "client_version",
    "response_status",
    "response_text",
    "observed_model_label",
    "observed_label_location",
    "thinking_indicator",
    "thinking_text",
    "thinking_seconds",
    "latency_seconds",
    "latency_method",
    "latency_confidence",
    "new_conversation",
]
TEMPLATE_PLAN_HASH = "template_plan_sha256"
TEMPLATE_DEFINITION_HASH = "template_definition_sha256"
LITERAL_ENTRY_FIELDS = "literal_entry_fields"
TRAILING_COLUMNS = ["protocol_deviation", "notes", "recorded_by", "data_origin"]
CONFOUNDER_PREFIX = "confounder."
_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


def template_columns(study: Study) -> list[str]:
    confounders = [f"{CONFOUNDER_PREFIX}{c.id}" for c in study.definition.confounders]
    return [
        *PLAN_COLUMNS,
        "prompt_text",
        *ENTRY_COLUMNS,
        *confounders,
        *TRAILING_COLUMNS,
        TEMPLATE_PLAN_HASH,
        TEMPLATE_DEFINITION_HASH,
        LITERAL_ENTRY_FIELDS,
    ]


def _template_hashes(study: Study, plan: RunPlan) -> dict[str, str]:
    return {TEMPLATE_PLAN_HASH: plan.sha256(), TEMPLATE_DEFINITION_HASH: study.definition.sha256()}


def _refuse_manual_entry(study: Study) -> None:
    if study.definition.execution_method == "official_api":
        raise StudyError(
            "this is an official_api study: its records are written by `mblab run-api` with "
            "the values the API returned, so there is nothing to enter by hand"
        )


def write_template_csv(study: Study, path: Path, *, force: bool = False) -> int:
    _refuse_manual_entry(study)
    plan = study.require_collection_plan()
    prompts = _ImportContext(study, None).prompts
    columns = template_columns(study)
    hashes = _template_hashes(study, plan)
    # UTF-8 with a byte-order mark: spreadsheet apps (Excel in particular) then read
    # non-ASCII text such as "—" correctly instead of garbling it. Cells go through
    # to_cell, so a prompt that starts with "=" is shown as text, not run as a formula.
    with (
        atomic_output_path(study.root, path, overwrite=force) as staged,
        staged.open("w", encoding="utf-8-sig", newline="") as handle,
    ):
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for run in sorted(plan.runs, key=lambda r: r.sequence):
            row = {col: "" for col in columns}
            row.update(hashes)
            row[LITERAL_ENTRY_FIELDS] = "true"
            row.update(
                run_id=run.run_id,
                experiment_id=run.experiment_id,
                sequence=run.sequence,
                condition_id=run.condition_id,
                model_selection=run.model_selection,
                message_override=run.message_override or "",
                task_id=run.task_id,
                repetition=run.repetition,
                prompt_text=prompts[run.task_id],
            )
            writer.writerow({col: to_cell(value) for col, value in row.items()})
    return len(plan.runs)


# -- parsing helpers --------------------------------------------------------------


def parse_timezone(value: str | None) -> tzinfo | None:
    """Accept '+09:00', '-0500', 'UTC', or an IANA name such as 'Asia/Seoul'."""
    if not value:
        return None
    text = value.strip()
    if text.upper() in {"UTC", "Z"}:
        return UTC
    if text.startswith(("+", "-")):
        offset = re.fullmatch(r"([+-])([0-9]{2}):?([0-9]{2})", text)
        if offset:
            hours, minutes = int(offset[2]), int(offset[3])
            if hours < 24 and minutes < 60:
                delta = timedelta(hours=hours, minutes=minutes)
                return timezone(delta if offset[1] == "+" else -delta)
        raise StudyError(f"invalid UTC offset {value!r} (use e.g. +09:00 or -0500)")
    try:
        return ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise StudyError(f"unknown time zone {value!r}") from exc


def parse_timestamp(value: str, default_tz: tzinfo | None) -> datetime:
    stamp = parse_iso_time(value)
    if stamp.tzinfo is not None:
        return stamp
    if default_tz is None:
        raise ValueError(
            f"timestamp {value!r} has no UTC offset; add one (e.g. +09:00) or pass --default-tz"
        )

    local = stamp.replace(tzinfo=default_tz)
    if isinstance(default_tz, ZoneInfo) and local.utcoffset() != local.replace(fold=1).utcoffset():
        # A repeated time survives a round trip via UTC. A skipped time moves to a valid time.
        round_trip = local.astimezone(UTC).astimezone(default_tz).replace(tzinfo=None)
        problem = "is ambiguous" if round_trip == stamp else "does not exist"
        raise ValueError(
            f"timestamp {value!r} {problem} in {default_tz.key}; "
            "check the recorded time and include an explicit UTC offset"
        )
    return local


def _parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError(f"expected true/false, got {value!r}")


def _squash(text: str) -> str:
    return " ".join(text.split())


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


@dataclass
class ImportResult:
    records: list[RunRecord] = field(default_factory=list)
    skipped_blank: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _ImportContext:
    study: Study
    default_tz: tzinfo | None
    literal_entry_text: bool = False

    @cached_property
    def planned(self) -> dict[str, PlannedRun]:
        return self.study.require_plan().by_run_id()

    @cached_property
    def sheet_columns(self) -> set[str]:
        return {*template_columns(self.study), *EXTRA_PLAN_COLUMNS}

    @cached_property
    def template_hashes(self) -> dict[str, str]:
        return _template_hashes(self.study, self.study.require_plan())

    @cached_property
    def confounder_rules(self) -> dict[str, Confounder]:
        return {c.id: c for c in self.study.definition.confounders}

    @cached_property
    def registered(self) -> ExperimentDefinition:
        return registered_definition(self.study.plan) or self.study.definition

    @cached_property
    def prompts(self) -> dict[str, str]:
        return {t.id: t.prompt for t in self.registered.tasks}

    @cached_property
    def graded_runs(self) -> set[str]:
        return {grade.run_id for grade in self.study.grades}

    def origin_problem(self, record: RunRecord) -> str | None:
        if self.study.definition.demo and not self.registered.demo:
            return (
                "This study was registered for observed data and is now marked as a demo. "
                "Restore the registered demo flag and keep synthetic data in a separate study"
            )
        if self.registered.demo != (record.data_origin == "synthetic"):
            return (
                "data_origin does not match this study. Keep synthetic and observed data separate"
            )
        return None

    def observation_problem(self, record: RunRecord) -> str | None:
        if problem := self.origin_problem(record):
            return problem
        for key, rule in invalid_confounders(record, self.confounder_rules):
            if rule is None:
                return "undeclared confounder. Check the confounder names in experiment.yaml"
            return f"invalid value for confounder '{key}'. Check allowed_values in experiment.yaml"
        return None


def row_to_record(
    row: dict[str, str],
    study: Study,
    default_tz: tzinfo | None,
    *,
    literal_entry_text: bool = False,
) -> RunRecord | None:
    """Convert one CSV row to a validated record. Returns None for an unfilled row."""
    return _row_to_record(row, _ImportContext(study, default_tz, literal_entry_text))


def _row_to_record(row: dict[str, str], context: _ImportContext) -> RunRecord | None:
    study, default_tz = context.study, context.default_tz
    plan = study.require_plan()
    if all(_blank(value) for value in row.values()):
        return None
    run_id = (row.get("run_id") or "").strip()
    if not run_id:
        raise ValueError("missing run_id")
    if any(
        key in row for key in (TEMPLATE_PLAN_HASH, TEMPLATE_DEFINITION_HASH, LITERAL_ENTRY_FIELDS)
    ):
        # A renamed column can hide even the only observation on an otherwise blank row.
        for column, value in row.items():
            if not _blank(value) and column not in context.sheet_columns:
                raise ValueError(
                    f"unrecognized entry sheet column {column!r}. Check the original template."
                )
    filled = any(
        not _blank(value)
        for col, value in row.items()
        if col in ENTRY_COLUMNS or col in TRAILING_COLUMNS or col.startswith(CONFOUNDER_PREFIX)
    )
    if not filled:
        return None
    if LITERAL_ENTRY_FIELDS in row and row[LITERAL_ENTRY_FIELDS].strip().lower() != "true":
        raise ValueError(
            f"{LITERAL_ENTRY_FIELDS} must be true; keep the original entry sheet marker"
        )
    run = context.planned.get(run_id)
    if run is None:
        raise ValueError(f"run_id {run_id!r} is not in the plan")
    if TEMPLATE_PLAN_HASH in row or TEMPLATE_DEFINITION_HASH in row:
        for column, expected_hash in context.template_hashes.items():
            if row.get(column, "").strip().lower() != expected_hash:
                raise ValueError(
                    f"{column} does not match this study. Check the original entry sheet "
                    "and use its matching plan and experiment definition."
                )

    for col in (*PLAN_COLUMNS[1:], *EXTRA_PLAN_COLUMNS):
        given = row.get(col)
        if _blank(given):
            continue
        expected = getattr(run, col)
        if str(expected if expected is not None else "") != given.strip():
            if col not in PLAN_COLUMNS:
                raise ValueError(f"{col} does not match this study's plan")
            raise ValueError(f"{col} is {given!r} but the plan says {expected!r}")

    data: dict[str, Any] = {}
    for col in ("client_version", "protocol_deviation", "notes", "recorded_by"):
        if not _blank(row.get(col)):
            data[col] = row[col].strip()
    for col in ("observed_model_label", "observed_label_location", "thinking_text"):
        if not _blank(row.get(col)):
            data[col] = row[col]
    task_prompt = context.prompts[run.task_id]
    data["prompt_text"] = task_prompt
    csv_prompt = row.get("prompt_text")
    marked_template = LITERAL_ENTRY_FIELDS in row or (
        context.literal_entry_text and TEMPLATE_PLAN_HASH in row
    )
    if csv_prompt is not None and marked_template:
        protected = to_cell(task_prompt)
        if protected != task_prompt and sheet_text(csv_prompt) == sheet_text(protected):
            # This is the prompt the template writer protected, possibly with new line endings.
            csv_prompt = csv_prompt[1:]
    if not _blank(csv_prompt):
        if not _blank(row.get("protocol_deviation")):
            data["prompt_text"] = csv_prompt
        elif _squash(csv_prompt) != _squash(task_prompt):
            raise ValueError(
                "prompt_text differs from the task prompt. If a spreadsheet changed the text "
                "(for example its encoding), clear the prompt_text cell; if a different prompt "
                "was really sent, describe that in protocol_deviation"
            )
    # Without a declared deviation, whitespace changes keep the planned prompt.
    text = row.get("response_text") or ""
    data["response_text"] = text
    data["response_status"] = (row.get("response_status") or "").strip() or (
        "completed" if text.strip() else ""
    )
    if _blank(row.get("timestamp")):
        raise ValueError("timestamp is required")
    data["timestamp"] = parse_timestamp(row["timestamp"], default_tz)

    for col in ("thinking_seconds", "latency_seconds"):
        if not _blank(row.get(col)):
            data[col] = parse_decimal(row[col], col, measurement=True)
    if not _blank(row.get("latency_method")):
        data["latency_method"] = row["latency_method"].strip()
    elif "latency_seconds" in data:
        data["latency_method"] = "manual_stopwatch"  # a CSV row is typed in by hand
    if not _blank(row.get("latency_confidence")):
        data["latency_confidence"] = row["latency_confidence"].strip()
    if not _blank(row.get("thinking_indicator")):
        data["thinking_indicator"] = row["thinking_indicator"].strip()
    elif "thinking_text" in data or "thinking_seconds" in data:
        data["thinking_indicator"] = "shown"
    if not _blank(row.get("new_conversation")):
        data["new_conversation"] = _parse_bool(row["new_conversation"])
    if not _blank(row.get("data_origin")):
        data["data_origin"] = row["data_origin"].strip()
    data["confounders"] = {
        key.removeprefix(CONFOUNDER_PREFIX): value.strip()
        for key, value in row.items()
        if key and key.startswith(CONFOUNDER_PREFIX) and not _blank(value)
    }
    record = build_record(run, study.definition, plan, **data)
    if problem := context.observation_problem(record):
        raise ValueError(problem)
    return record


def read_csv_rows(
    path: Path,
    *,
    required: tuple[str, ...] = (),
    literal_entry_text: bool = False,
    entry_sheet: bool = False,
) -> list[dict[str, str]]:
    def authored_columns(columns: list[str]) -> set[str]:
        if entry_sheet and {
            "synthetic_data",
            "score_status",
            "score_source",
            "outcome",
            "excluded",
        }.issubset(columns):
            raise StudyError(
                "This CSV contains scored results. Import the original records.jsonl or "
                "fill in an entry sheet from `mblab template`."
            )
        if literal_entry_text or LITERAL_ENTRY_FIELDS in columns:
            return {
                column
                for column in columns
                if column in ENTRY_COLUMNS
                or column in TRAILING_COLUMNS
                or column == "prompt_text"
                or column.startswith(CONFOUNDER_PREFIX)
            }
        return set()

    _, rows = read_csv_sheet(path, required, literal_columns=authored_columns)
    return rows


def import_file(
    study: Study, path: Path, default_tz: tzinfo | None = None, *, literal_entry_text: bool = False
) -> ImportResult:
    """Parse records; unmarked CSV uses legacy decoding unless literal text is requested."""
    result = ImportResult()
    suffix = path.suffix.lower()
    context = _ImportContext(study, default_tz, literal_entry_text)
    if suffix == ".csv":
        _refuse_manual_entry(study)
        for number, row in enumerate(
            read_csv_rows(
                path,
                required=("run_id", "timestamp"),
                literal_entry_text=literal_entry_text,
                entry_sheet=True,
            ),
            start=2,
        ):
            try:
                record = _row_to_record(row, context)
            except ValidationError as exc:
                result.errors.append(f"row {number}: {format_validation_error(exc)}")
                continue
            except (ValueError, StudyError) as exc:
                result.errors.append(f"row {number}: {exc}")
                continue
            if record is None:
                result.skipped_blank += 1
            else:
                result.records.append(record)
        return result

    if suffix in {".json", ".jsonl", ".ndjson"}:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise StudyError(f"{path} is not UTF-8 text (byte {exc.start})") from None
        items: list[tuple[int, Any]] = []
        if suffix == ".json":
            try:
                data = parse_import_json(text, parse_float=JsonFloat)
            except StudyError as exc:
                result.errors.append(f"not valid JSON: {exc}")
                return result
            if not isinstance(data, list):
                result.errors.append("expected a JSON array of records")
                return result
            items = list(enumerate(data, start=1))
        else:
            for number, line in enumerate(text.split("\n"), start=1):
                if line.strip(" \t\r"):
                    try:
                        items.append((number, parse_import_json(line, parse_float=JsonFloat)))
                    except StudyError as exc:
                        result.errors.append(f"line {number}: not valid JSON: {exc}")
        for number, item in items:
            try:
                record = RunRecord.model_validate(item, context="json_import")
            except ValidationError as exc:
                result.errors.append(f"item {number}: {format_validation_error(exc)}")
                continue
            problem = _plan_problem(record, context) or context.observation_problem(record)
            if problem:
                result.errors.append(f"item {number}: run {record.run_id}: {problem}")
            else:
                result.records.append(record)
        return result

    raise StudyError(f"unsupported file type {path.suffix!r} (use .csv, .json, or .jsonl)")


def _plan_problem(record: RunRecord, context: _ImportContext) -> str | None:
    """Why ``record`` cannot be imported into this study, or None."""
    run = context.planned.get(record.run_id)
    if run is None:
        return "not in this study's plan (a record from another study or a pilot?)"
    conflicts = identity_conflicts(record, run)
    if conflicts:
        name = conflicts[0]
        return f"{name} is {getattr(record, name)!r} but the plan says {getattr(run, name)!r}" + (
            " (a record from another study or a pilot?)" if name == "experiment_id" else ""
        )
    if record.experiment_version != run.experiment_version:
        return "experiment_version does not match this study's plan"
    if api_definition_mismatch(record, context.study.plan):
        return "definition_sha256 does not match the registered API request settings"
    if not record.excluded and _squash(record.prompt_text) != _squash(context.prompts[run.task_id]):
        if record.run_id in context.graded_runs:
            return (
                "prompt_text differs from the registered prompt. This run has stored grades. "
                "Check the original grading material before importing corrections"
            )
        return "prompt_text differs from the registered prompt. Record any deviation in protocol_deviation"
    if record.execution_method == "official_api" and (
        record.api_reported is None or not record.api_reported.has_values
    ):
        return (
            "no values reported by the API; records of an official_api study come from "
            "`mblab run-api`"
        )
    if api_status_mismatch(record):
        return "response_status is incompatible with api_reported.status for a synchronous API run"
    return None


@dataclass
class MergeResult:
    added: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    #: Line numbers of records.jsonl lines that could not be read; always kept as they are.
    unreadable_kept: list[int] = field(default_factory=list)


class _GradeReference(BaseModel):
    """A damaged or newer grade may still identify the run it belongs to."""

    run_id: str = Field(min_length=1)


def _check_graded_material(
    grades_path: Path, originals: dict[str, RunRecord | None], incoming: list[RunRecord]
) -> None:
    grades, errors = read_jsonl(grades_path, _GradeReference)
    graded_ids = {grade.run_id for grade in grades}
    for record in incoming:
        if record.run_id not in graded_ids and not errors:
            continue
        old = originals.get(record.run_id)
        if (
            old is not None
            and old.task_id == record.task_id
            and sheet_text(old.prompt_text) == sheet_text(record.prompt_text)
            and sheet_text(old.response_text) == sheet_text(record.response_text)
        ):
            continue
        if record.run_id not in graded_ids:
            raise StudyError(
                f"Cannot save run {record.run_id}: {grades_path.name} line {errors[0].line} "
                "has no readable run ID. Check that grade with `mblab validate` first."
            )
        raise StudyError(
            f"Run {record.run_id} has stored grades. Its task, prompt and response must "
            "match a single existing record. Review the grades before changing this material."
        )


def merge_records(
    study: Study, incoming: list[RunRecord], replace: bool, dry_run: bool
) -> MergeResult:
    """Add records to the study, refusing duplicates unless ``replace`` is set.

    Works on the file as it is on disk right now, under the study's write lock, so a
    record saved meanwhile by another command is neither lost nor overwritten. Lines
    that cannot be read are written back unchanged; a rewrite keeps the previous file
    as ``records.jsonl.bak``. Stored grades require a single original record with
    matching grading material. A conflict prevents the entire batch from being saved.
    The definition and registration must still match the caller's entry snapshot.
    """
    batch_counts = Counter(r.run_id for r in incoming)
    dup_in_batch = sorted(rid for rid, count in batch_counts.items() if count > 1)
    if dup_in_batch:
        raise StudyError(f"the file contains several records for: {', '.join(dup_in_batch)}")

    path = study.root / RECORDS_FILE
    guard = contextlib.nullcontext() if dry_run else write_lock(study.root, "save records")
    with guard:
        if (
            load_definition(study.root / DEFINITION_FILE) != study.definition
            or load_plan(study.plan_path) != study.plan
        ):
            raise StudyError(
                "The study definition or plan changed while these records were being prepared; "
                "nothing was saved. Review the current study and retry the entry or import."
            )
        study.require_collection_plan()
        lines = load_model_lines(path, RunRecord)
        result = MergeResult(unreadable_kept=[line.number for line in lines if line.error])
        originals: dict[str, RunRecord | None] = {}
        for line in lines:
            if line.item is not None:
                run_id = line.item.run_id
                originals[run_id] = None if run_id in originals else line.item
        replacements: dict[str, RunRecord] = {}
        added: list[RunRecord] = []
        for rec in incoming:
            if rec.run_id not in originals:
                result.added.append(rec.run_id)
                added.append(rec)
            elif replace:
                replacements[rec.run_id] = rec
                result.replaced.append(rec.run_id)
            else:
                result.conflicts.append(rec.run_id)
        if result.conflicts or not incoming:
            return result
        retained = [
            line.item
            for line in lines
            if line.item is not None and line.item.run_id not in replacements
        ]
        proposed = retained + incoming
        context = _ImportContext(study, None)
        for record in proposed:
            if problem := context.origin_problem(record):
                raise StudyError(f"{problem}. No records were saved.")
        if study.definition.execution_method == "official_api":
            # Check the complete proposed state under the lock. Replacing two runs
            # can release an ID for reuse elsewhere in the same batch.
            candidate = dataclasses.replace(study, records=proposed)
            collisions = duplicate_api_response_runs(candidate) & batch_counts.keys()
            if collisions:
                raise StudyError(
                    "Duplicate API response ID among included observations for incoming runs "
                    f"{', '.join(sorted(collisions))}. Check the source records. Nothing was imported."
                )
        check_ledger_destinations(path, backup=bool(replacements))
        _check_graded_material(study.grades_path, originals, incoming)
        if dry_run:
            return result

        if replacements:
            out: list[bytes] = []
            done: set[str] = set()
            for line in lines:
                run_id = line.item.run_id if line.item is not None else None
                if run_id in replacements:
                    if (
                        run_id not in done
                    ):  # one record per replaced run; the old file is kept as .bak
                        out.append(replacements[run_id].model_dump_json().encode("utf-8"))
                        done.add(run_id)
                    continue
                out.append(line.raw)  # unreadable lines are kept exactly as they were
            out += [rec.model_dump_json().encode("utf-8") for rec in added]
            rewrite_jsonl_lines(path, out, backup=True)
        else:
            append_jsonl(path, added)

    fresh = Study.load(study.root)
    study.records, study.load_errors = fresh.records, fresh.load_errors
    return result
