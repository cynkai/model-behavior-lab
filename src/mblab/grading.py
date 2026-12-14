"""Blind manual grading for tasks with ``method: manual``.

``export_blind_sheet`` writes a CSV for graders that contains only the task,
the rubric, and the response — no condition, run id, timestamp, displayed
label, or timing, all of which could reveal the condition. Rows are shuffled
and get neutral ids (G001, G002, ...). The mapping back to run ids is kept in a
separate key file that graders should not see.

Blinding hides metadata only: the style or length of a response may still hint
at the condition. Reports say so.
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from mblab.csvcells import from_cell, read_csv_sheet, sheet_text, to_cell
from mblab.import_json import parse_import_json
from mblab.plan import seeded_shuffle
from mblab.records import included_completions, parse_exact_decimal
from mblab.schema import ManualGrade, ManualScoring
from mblab.scoring import grading_material, grading_material_sha256
from mblab.study import (
    GRADING_DIR,
    Study,
    StudyError,
    atomic_write_bytes,
    check_output_path,
    write_lock,
)

# The opaque ID distinguishes a missing plan hash from a pre-binding export.
_PLAN_BOUND_PREFIX = "sheet-v2-"

SHEET_COLUMNS = [
    "grading_id",
    "sheet_id",
    "task_id",
    "task_title",
    "rubric",
    "max_points",
    "pass_threshold",
    "prompt_text",
    "response_text",
    "points",
    "grader_id",
    "notes",
]


def export_blind_sheet(
    study: Study, out_dir: Path | None = None, seed: int | None = None
) -> tuple[Path, Path, int]:
    plan = study.require_plan()
    manual = {t.id: t for t in study.definition.tasks if isinstance(t.scoring, ManualScoring)}
    if not manual:
        raise StudyError("no task uses `method: manual`; there is nothing to grade by hand")
    candidates = [r for r in included_completions(study) if r.task_id in manual]
    if not candidates:
        raise StudyError("no completed responses for manually graded tasks yet")
    rng = random.Random(plan.seed + 1 if seed is None else seed)
    seeded_shuffle(candidates, rng)

    out_dir = out_dir or study.root / GRADING_DIR
    sheet = out_dir / "blind-sheet.csv"
    key = out_dir / "blind-key.json"
    sheet_id = f"{_PLAN_BOUND_PREFIX}{uuid4().hex}"
    entries: dict[str, str] = {}
    # UTF-8 with a byte-order mark, so graders' spreadsheet apps read the text correctly.
    # Cells go through to_cell: a response such as "=HYPERLINK(...)" or "- item" is shown
    # as text in the grader's spreadsheet instead of being run as a formula.
    with io.StringIO(newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        for number, rec in enumerate(candidates, start=1):
            gid = f"G{number:03d}"
            entries[gid] = rec.run_id
            task = manual[rec.task_id]
            rule = task.scoring
            assert isinstance(rule, ManualScoring)
            row = {
                "grading_id": gid,
                "sheet_id": sheet_id,
                **grading_material(task, rule, rec),
                "points": "",
                "grader_id": "",
                "notes": "",
            }
            writer.writerow({col: to_cell(value) for col, value in row.items()})
        sheet_bytes = handle.getvalue().encode("utf-8-sig")
    key_bytes = (
        json.dumps(
            {
                "experiment_id": study.definition.experiment_id,
                "plan_sha256": plan.sha256(),
                "created_at": datetime.now().astimezone().isoformat(),
                "sheet": sheet.name,
                "sheet_id": sheet_id,
                "entries": entries,
                "literal_grader_fields": True,
            },
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    check_output_path(study.root, sheet)
    check_output_path(study.root, key)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with write_lock(out_dir, "grade export"):
            for path in (sheet, key):
                if path.exists() or path.is_symlink():
                    raise StudyError(
                        f"{path} already exists; use --out-dir for a new grading round"
                    )
            with TemporaryDirectory(prefix=".mblab-grading-", dir=out_dir) as tmp:
                staged_sheet, staged_key = Path(tmp) / sheet.name, Path(tmp) / key.name
                atomic_write_bytes(staged_sheet, sheet_bytes)
                atomic_write_bytes(staged_key, key_bytes)
                try:
                    os.link(staged_sheet, sheet)
                    os.link(staged_key, key)
                finally:
                    # A signal may arrive after either link has reached the filesystem.
                    key_published = key.exists() and key.samefile(staged_key)
                    if not key_published and sheet.exists() and sheet.samefile(staged_sheet):
                        sheet.unlink(missing_ok=True)
    except OSError as exc:
        raise StudyError(f"Could not export grading files to {out_dir}: {exc}") from None
    return sheet, key, len(candidates)


@dataclass
class GradeImport:
    grades: list[ManualGrade] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped_blank: int = 0
    skipped_existing: int = 0


def _load_blind_key(study: Study, key: Path) -> tuple[str | None, dict[str, str], bool]:
    try:
        data = parse_import_json(key.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise StudyError(f"key file {key} not found") from None
    except (OSError, ValueError):
        raise StudyError(f"could not read grading key {key} as JSON") from None
    except StudyError as exc:
        raise StudyError(f"could not read grading key {key} as JSON: {exc}") from None
    if not isinstance(data, dict):
        raise StudyError(f"invalid grading key {key}")
    entries = data.get("entries")
    sheet_id = data.get("sheet_id")
    literal_grader_fields = data.get("literal_grader_fields", False)
    if (
        not isinstance(entries, dict)
        or any(not isinstance(value, str) for value in entries.values())
        or ("sheet_id" in data and (not isinstance(sheet_id, str) or not sheet_id))
        or ("literal_grader_fields" in data and literal_grader_fields is not True)
        or (literal_grader_fields and sheet_id is None)
    ):
        raise StudyError(f"invalid grading key {key}")
    if data.get("experiment_id") != study.definition.experiment_id:
        raise StudyError("grading key belongs to a different experiment")
    if len(set(entries.values())) != len(entries):
        raise StudyError("invalid grading key: multiple grading IDs refer to the same run")
    if "plan_sha256" in data or (sheet_id and sheet_id.startswith(_PLAN_BOUND_PREFIX)):
        digest = data.get("plan_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise StudyError("invalid grading key: missing or invalid plan_sha256")
        if digest != study.require_plan().sha256():
            raise StudyError("grading key belongs to a different run plan")
    return sheet_id, entries, literal_grader_fields


def _material_difference(row: dict[str, str], expected: dict[str, str]) -> str | None:
    """Allow line-ending and numeric formatting changes made by spreadsheet software."""
    for column, value in expected.items():
        actual = row.get(column)
        if actual is None:
            return column
        if column in {"max_points", "pass_threshold"}:
            try:
                if parse_exact_decimal(actual, column) == Decimal(value):
                    continue
            except ValueError:
                pass
            return column
        seen = sheet_text(actual)
        if seen == sheet_text(value):
            continue
        # A spreadsheet can convert a protected leading CR to LF before CSV unescaping.
        if seen != from_cell(sheet_text(to_cell(value))):
            return column
    return None


def import_blind_sheet(
    study: Study,
    sheet: Path,
    key: Path,
    grader_id: str | None = None,
    now: datetime | None = None,
    *,
    resume: bool = False,
) -> GradeImport:
    result = GradeImport()
    if any(error.file == study.grades_path.name for error in study.load_errors):
        raise StudyError(
            "Cannot check for duplicate grades with unreadable grades.jsonl entries. "
            "Run mblab validate and repair the grade ledger before retrying."
        )
    sheet_id, entries, literal_grader_fields = _load_blind_key(study, key)
    eligible = {r.run_id: r for r in included_completions(study)}
    existing: dict[tuple[str, str], list[ManualGrade]] = {}
    for grade in study.grades:
        existing.setdefault((grade.run_id, grade.grader_id.strip()), []).append(grade)
    incoming: set[tuple[str, str]] = set()
    now = now or datetime.now().astimezone()
    columns, rows = read_csv_sheet(
        sheet,
        ("grading_id", "points"),
        literal_columns=lambda columns: (
            ("points", "grader_id", "notes") if literal_grader_fields else ()
        ),
    )
    if ("sheet_id" in columns) != (sheet_id is not None):
        raise StudyError("grading sheet and key are from different exports")
    extra_columns = (
        [name for name in columns if name not in SHEET_COLUMNS] if sheet_id is not None else []
    )
    for number, row in enumerate(rows, start=2):
        if all(not value.strip() for value in row.values()):
            result.skipped_blank += 1
            continue
        if sheet_id is not None and row.get("sheet_id") != sheet_id:
            raise StudyError(f"row {number}: grading sheet and key are from different exports")
        # Check before treating a score as blank or falling back to the default grader.
        unknown = next((name for name in extra_columns if row[name].strip()), None)
        if unknown is not None:
            result.errors.append(
                f"row {number}: unrecognized grading sheet column {unknown!r}. "
                "Check the original blind sheet."
            )
            continue
        gid = (row.get("grading_id") or "").strip()
        points_text = (row.get("points") or "").strip()
        if not points_text:
            result.skipped_blank += 1
            continue
        run_id = entries.get(gid)
        if run_id is None:
            result.errors.append(f"row {number}: unknown grading_id {gid!r}")
            continue
        record = eligible.get(run_id)
        if record is None:
            result.errors.append(f"row {number}: response is no longer eligible for grading")
            continue
        task = study.definition.task(record.task_id)
        if not isinstance(task.scoring, ManualScoring):
            result.errors.append(f"row {number}: task {task.id} is not manually graded")
            continue
        expected = grading_material(task, task.scoring, record)
        if sheet_id is None:
            # Legacy sheets can omit material columns. Check every column they do carry.
            expected = {name: value for name, value in expected.items() if name in row}
        changed_field = _material_difference(row, expected)
        if changed_field is not None:
            result.errors.append(
                f"row {number}: {changed_field} does not match the current study. "
                "Export a fresh sheet to grade a changed response or rubric"
            )
            continue
        grader = (row.get("grader_id") or "").strip() or (grader_id or "").strip()
        if not grader:
            result.errors.append(f"row {number}: grader_id missing (column or --grader)")
            continue
        try:
            exact_points = parse_exact_decimal(points_text, "points")
            if not 0 <= exact_points <= Decimal(str(task.scoring.max_points)):
                raise ValueError(f"points {points_text!r} outside 0..{task.scoring.max_points}")
            points = float(exact_points)
            if Decimal(str(points)) != exact_points:
                raise ValueError(
                    f"points {points_text!r} cannot be stored without rounding. "
                    "Enter a decimal value the grade ledger can represent."
                )
        except ValueError as exc:
            result.errors.append(f"row {number}: {exc}")
            continue
        identity = (run_id, grader)
        if identity in incoming:
            result.errors.append(
                f"row {number}: {grader} already graded this response in this sheet"
            )
            continue
        incoming.add(identity)
        notes = (row.get("notes") or "").strip() or None
        material_sha256 = (
            grading_material_sha256(task, task.scoring, record) if sheet_id is not None else None
        )
        saved = existing.get(identity, [])
        if saved:
            if not resume:
                result.errors.append(f"row {number}: {grader} already graded this response")
            elif len(saved) != 1:
                result.errors.append(
                    f"row {number}: multiple saved grades for {grader} on this response. "
                    "Run mblab validate and resolve duplicate grades before resuming."
                )
            elif material_sha256 is None or saved[0].material_sha256 is None:
                result.errors.append(
                    f"row {number}: cannot resume an existing grade with unverified legacy "
                    "material. Review the original ledger and sheet, or leave this row's "
                    "points blank to import only new grades."
                )
            elif (
                saved[0].points == points
                and saved[0].max_points == task.scoring.max_points
                and saved[0].blind
                and (saved[0].notes or "").strip() == (notes or "")
                and saved[0].material_sha256 == material_sha256
            ):
                result.skipped_existing += 1
            else:
                result.errors.append(
                    f"row {number}: saved grade for {grader} differs in points, maximum, "
                    "blind status, notes, or grading material. Review the original ledger "
                    "and sheet, or leave this row's points blank to import only new grades."
                )
            continue
        result.grades.append(
            ManualGrade(
                run_id=run_id,
                points=points,
                max_points=task.scoring.max_points,
                grader_id=grader,
                blind=True,
                graded_at=now,
                notes=notes,
                material_sha256=material_sha256,
            )
        )
    return result
