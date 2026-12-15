"""Study directory layout and file I/O. Everything lives in local files.

A study directory looks like this::

    my-study/
      experiment.yaml     # pre-registered definition (you edit this before collecting)
      plan.json           # randomized run order + hash and snapshot of the definition
      records.jsonl       # one observed run per line (append-only in normal use)
      grades.jsonl        # manual grades, if any task is graded by hand
      grading/            # blind grading sheet and its key
      reports/            # generated Markdown reports and analysis JSON
      exports/            # generated CSV / JSON exports

Every command that writes to ``records.jsonl``, ``grades.jsonl``, ``plan.json`` or
the API study's unrecorded-response log holds one study-wide lock (``.mblab.lock``)
and reads the files again inside it, so two writers never work from stale copies.
Lines that cannot be read are never deleted by a rewrite; they are kept exactly as
they were and reported by ``mblab validate``.
"""

from __future__ import annotations

import contextlib
import filecmp
import hashlib
import json
import os
import shutil
import socket
import stat
import sys
import tempfile
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, JsonValue, ValidationError

from mblab import __version__
from mblab.definition_yaml import parse_yaml_mapping, read_yaml_text
from mblab.errors import StudyError
from mblab.import_json import parse_import_json
from mblab.plan import (
    incompatible_conditions,
    plan_integrity_errors,
    registered_definition,
    undefined_plan_runs,
)
from mblab.schema import (
    REGISTRATION_NUMBERS,
    ExperimentDefinition,
    ManualGrade,
    RunPlan,
    RunRecord,
    check_decimal_value,
    scoring_number_fields,
)

DEFINITION_FILE = "experiment.yaml"
PLAN_FILE = "plan.json"
RECORDS_FILE = "records.jsonl"
GRADES_FILE = "grades.jsonl"
GRADING_DIR = "grading"
REPORTS_DIR = "reports"
EXPORTS_DIR = "exports"
#: Possibly billed official API attempts that need follow-up.
UNRECORDED_FILE = "api-unrecorded.jsonl"
STUDY_INPUT_FILES = (DEFINITION_FILE, PLAN_FILE, RECORDS_FILE, GRADES_FILE, UNRECORDED_FILE)
#: Held while any command writes to the study.
LOCK_FILE = ".mblab.lock"

DEFAULT_TEMPLATE = "chatgpt-model-selection-override"

M = TypeVar("M", bound=BaseModel)


@dataclass(frozen=True)
class LineError:
    file: str
    line: int
    message: str


#: Pydantic error types for a field or a value (a scoring method, say) this version does not know.
UNKNOWN_ERRORS = frozenset({"extra_forbidden", "union_tag_invalid"})


def format_validation_error(exc: ValidationError) -> str:
    parts = []
    unknown = False
    for err in exc.errors():
        if err["type"] == "newer_format":
            return err["msg"]  # the one thing to fix: every other error follows from it
        unknown = unknown or err["type"] in UNKNOWN_ERRORS
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}")
    text = "; ".join(parts)
    if unknown:
        text += (
            f" (not known to model-behavior-lab {__version__}: check the spelling, or update "
            "model-behavior-lab if a newer version wrote this file)"
        )
    return text


def atomic_write_bytes(path: Path, data: bytes, *, overwrite: bool = True) -> None:
    """Publish a flushed temporary file, optionally requiring a new destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(tmp, path)
        else:
            # A link publishes the complete file only if the destination is still free.
            os.link(tmp, path)
            os.unlink(tmp)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, *, overwrite: bool = True) -> None:
    atomic_write_bytes(path, text.replace("\r\n", "\n").encode("utf-8"), overwrite=overwrite)


def _same_file(left: Path, right: Path) -> bool:
    """Compare aliases, allowing optional study inputs to appear or disappear."""
    try:
        return left.samefile(right)
    except (FileNotFoundError, NotADirectoryError):
        return False


def check_output_path(
    root: Path,
    path: Path,
    *,
    reserved: tuple[str, ...] = (*STUDY_INPUT_FILES, f"{RECORDS_FILE}.bak"),
    kind: str = "study",
) -> Path:
    """Protect the lock and reserved files. The first reserved name is the definition."""
    target = path.resolve()
    candidates = {target, *target.parents}
    if ".." in path.parts:
        # mkdir(parents=True) can create a missing input as a directory even
        # when a subsequent ".." removes it from the resolved destination.
        candidates.update(parent.resolve() for parent in path.parents)
    definition = root / reserved[0]
    case_insensitive = _same_file(definition.with_name(definition.name.upper()), definition)
    for name in (*reserved, LOCK_FILE):
        source = root / name
        resolved_source = source.resolve()
        for candidate in candidates:
            if (
                candidate == resolved_source
                or _same_file(candidate, source)
                or (
                    case_insensitive
                    and candidate.name.casefold() == name.casefold()
                    and _same_file(candidate.parent, root)
                )
            ):
                raise StudyError(f"{path} is a {kind} input ({name}). Choose another output path.")
    return target


@contextlib.contextmanager
def atomic_output_path(root: Path, path: Path, *, overwrite: bool = True) -> Iterator[Path]:
    """Publish a staged artifact, optionally preserving any different existing bytes."""
    destination = check_output_path(root, path)
    try:
        mode = destination.stat().st_mode & 0o777
    except FileNotFoundError:
        mode = None
    else:
        if not destination.is_file():
            raise StudyError(f"{path} is not a regular file; choose another --out path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep the basename for compression inference and archive member names.
    with tempfile.TemporaryDirectory(prefix=".mblab-output-", dir=destination.parent) as tmp:
        staged = Path(tmp) / path.name
        yield staged
        with staged.open("r+b") as handle:
            if mode is not None:
                staged.chmod(mode)
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(staged, destination)
        else:
            try:
                os.link(staged, destination)
            except FileExistsError:
                if not destination.is_file():
                    raise StudyError(
                        f"{path} is not a regular file; choose another --out path"
                    ) from None
                if not filecmp.cmp(staged, destination, shallow=False):
                    raise StudyError(
                        f"{path} already exists with different contents; "
                        "choose another --out path or use --force to replace it"
                    ) from None


def write_output_bytes(root: Path, path: Path, data: bytes) -> None:
    """Atomically save generated bytes without replacing the current study's inputs."""
    with atomic_output_path(root, path) as staged:
        staged.write_bytes(data)


# -- the study-wide write lock ------------------------------------------------------

_held_locks: dict[tuple[str, int, int], int] = {}
_held_guard = threading.Lock()


def _pid_alive(pid: int) -> bool:
    if sys.platform.startswith("win"):
        return True  # os.kill(pid, 0) would terminate the process on Windows; never guess
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        return True  # exists but belongs to someone else, or cannot be checked
    return True


def _lock_holder(path: Path, *, recover: bool) -> dict[str, Any] | None:
    """Return the holder, {} for an unknown owner, or None to retry creation."""

    def open_lock(name: str, flags: int) -> int:
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))

    try:
        with open(path, encoding="utf-8", opener=open_lock) as reader:
            marker = os.fstat(reader.fileno())
            if not stat.S_ISREG(marker.st_mode):
                return {}
            holder = json.load(reader)
            if not isinstance(holder, dict):
                return {}
            pid = holder.get("pid")
            if (
                recover
                and type(pid) is int
                and pid > 0
                and holder.get("host") == socket.gethostname()
                and pid != os.getpid()
                and not _pid_alive(pid)
            ):
                # Only one reclaimer can check and remove this inode. A late
                # reclaimer may still have the old inode open after a takeover.
                import fcntl

                fcntl.flock(reader, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if os.path.samestat(marker, path.lstat()):
                    reader.seek(0)
                    if json.load(reader) != holder:
                        return {}
                    path.unlink()
                return None
            return holder
    except FileNotFoundError:
        return None
    except (OSError, ValueError, ImportError, RecursionError):
        return {}


@contextlib.contextmanager
def write_lock(root: Path, purpose: str) -> Iterator[None]:
    """Hold the study-wide lock while writing; fail at once if another process holds it.

    Re-entrant within one thread. A lock left by a process that no longer exists on
    this computer is removed automatically.
    """
    root = Path(root)
    key = (str(root.resolve()), os.getpid(), threading.get_ident())
    with _held_guard:
        if key in _held_locks:
            _held_locks[key] += 1
            nested = True
        else:
            nested = False
    if nested:
        try:
            yield
        finally:
            with _held_guard:
                _held_locks[key] -= 1
        return

    path = root / LOCK_FILE
    info = {
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "purpose": purpose,
        "since": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    for attempt in (1, 2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            break
        except FileExistsError:
            holder = _lock_holder(path, recover=attempt == 1)
            if attempt == 1 and holder is None:
                continue
            who = (
                f"`{holder.get('purpose', 'another command')}` (pid {holder.get('pid')}, since "
                f"{holder.get('since', '?')})"
                if holder
                else "another command"
            )
            raise StudyError(
                f"the study is being written by {who}. Wait for it to finish and try again; "
                f"if nothing is running, delete {path}."
            ) from None
    owned = os.fstat(fd)
    ready = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as writer:
            json.dump(info, writer)
        ready = True
        with _held_guard:
            _held_locks[key] = 1
        yield
    finally:
        with _held_guard:
            _held_locks.pop(key, None)
        with contextlib.suppress(FileNotFoundError):
            if os.path.samestat(owned, path.lstat()) and (
                not ready or _lock_holder(path, recover=False) == info
            ):
                path.unlink()


# -- templates ---------------------------------------------------------------


def available_templates() -> list[str]:
    folder = resources.files("mblab") / "templates"
    return sorted(
        p.name.removesuffix(".yaml") for p in folder.iterdir() if p.name.endswith(".yaml")
    )


def template_text(name: str = DEFAULT_TEMPLATE) -> str:
    if name not in available_templates():
        raise StudyError(
            f"unknown template '{name}' (available: {', '.join(available_templates())})"
        )
    return (resources.files("mblab") / "templates" / f"{name}.yaml").read_text(encoding="utf-8")


# -- definition ----------------------------------------------------------------


def _validate_definition(data: dict[str, Any], source: str) -> ExperimentDefinition:
    try:
        return ExperimentDefinition.model_validate(data)
    except ValidationError as exc:
        raise StudyError(f"{source}: {format_validation_error(exc)}") from exc


def parse_definition(text: str, source: str = DEFINITION_FILE) -> ExperimentDefinition:
    return _validate_definition(parse_yaml_mapping(text, source), source)


def load_definition_with_source(path: Path) -> tuple[ExperimentDefinition, dict[str, Any]]:
    """Keep the original mapping when deriving a pilot from the validated definition."""
    text = read_yaml_text(path, "— run `mblab init` first or pass --study")
    data = parse_yaml_mapping(text, str(path))
    return _validate_definition(data, str(path)), data


def load_definition(path: Path) -> ExperimentDefinition:
    return load_definition_with_source(path)[0]


# -- stored models -----------------------------------------------------------------


def _check_saved_number(token: object, saved: float | int, location: str, hint: str = "") -> None:
    try:
        check_decimal_value(token, saved)
    except ValueError as exc:
        raise StudyError(f"{location}: {exc}{hint}") from None


def _check_snapshot_numbers(snapshot: JsonValue, plan: RunPlan) -> None:
    """Check original decimal tokens before the rounded snapshot can match its hash."""
    if not isinstance(snapshot, dict):
        return
    for path in REGISTRATION_NUMBERS:
        raw, parsed = snapshot, plan.definition_snapshot
        for name in path:
            raw = raw.get(name) if isinstance(raw, dict) else None
            parsed = parsed.get(name) if isinstance(parsed, dict) else None
        if isinstance(parsed, float):
            _check_saved_number(raw, parsed, f"definition_snapshot.{'.'.join(path)}")

    tasks = snapshot.get("tasks")
    if not isinstance(tasks, list):
        return  # Structural errors are reported by plan_integrity_errors.
    for index, task in enumerate(tasks):
        rule = task.get("scoring") if isinstance(task, dict) else None
        if not isinstance(rule, dict):
            continue
        saved = plan.definition_snapshot["tasks"][index]["scoring"]
        for name in scoring_number_fields(rule.get("method")):
            original, parsed = rule.get(name), saved.get(name)
            pairs = (
                zip(original, parsed, strict=True)
                if isinstance(original, list)
                else [(original, parsed)]
            )
            for token, number in pairs:
                if isinstance(number, float):
                    _check_saved_number(
                        token, number, f"definition_snapshot.tasks[{index}].scoring.{name}"
                    )


def _parse_model_json(model: type[M], text: str) -> M:
    # Pydantic's JSON validation checks escapes such as unpaired UTF-16 surrogates,
    # but accepts duplicate members and rounds decimals before field validation.
    data = parse_import_json(text, parse_float=str)
    item = model.model_validate_json(text)
    if not isinstance(data, dict):
        return item
    if isinstance(item, RunPlan):
        _check_snapshot_numbers(data["definition_snapshot"], item)
        _check_saved_number(data["seed"], item.seed, "seed")
        for index, (raw, run) in enumerate(zip(data["runs"], item.runs, strict=True)):
            for name in ("sequence", "block", "repetition"):
                _check_saved_number(raw[name], getattr(run, name), f"runs[{index}].{name}")
        return item
    for name in (
        "repetition",
        "run_order",
        "latency_seconds",
        "thinking_seconds",
        "points",
        "max_points",
    ):
        if name not in model.model_fields or data.get(name) is None:
            continue
        hint = ""
        if isinstance(item, ManualGrade):
            hint = ". Check the original sheet."
        elif name.endswith("_seconds"):
            hint = ". Check the original measurement."
        _check_saved_number(data[name], getattr(item, name), name, hint)
    return item


def load_plan(path: Path) -> RunPlan | None:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        raise StudyError(f"{path}: plan must be UTF-8") from None
    except OSError as exc:
        raise StudyError(f"{path}: cannot read plan: {exc.strerror}") from None
    try:
        return _parse_model_json(RunPlan, text)
    except ValidationError as exc:
        raise StudyError(f"{path}: {format_validation_error(exc)}") from exc
    except StudyError as exc:
        raise StudyError(f"{path}: not valid JSON: {exc}") from None


def save_plan(plan: RunPlan, path: Path, *, overwrite: bool = True) -> None:
    atomic_write_text(path, plan.model_dump_json(indent=2) + "\n", overwrite=overwrite)


# -- JSON lines --------------------------------------------------------------------


@dataclass(frozen=True)
class JsonLine:
    """One non-empty line of a JSON-lines file, kept as raw bytes so it can be
    written back unchanged when it cannot be parsed."""

    number: int
    raw: bytes
    item: Any | None
    error: str | None


def load_jsonl_lines(path: Path, parse: Callable[[str], Any]) -> list[JsonLine]:
    """Parse every line on its own: a damaged line (bad JSON, bad UTF-8, wrong fields)
    becomes an error for that line only, never an exception for the whole file."""
    try:
        raw_lines = path.read_bytes().split(b"\n")
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise StudyError(f"{path}: cannot read JSON-lines file: {exc.strerror}") from None
    lines: list[JsonLine] = []
    for number, raw in enumerate(raw_lines, start=1):
        if not raw.strip():
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            lines.append(JsonLine(number, raw, None, f"not valid UTF-8 text (byte {exc.start})"))
            continue
        try:
            lines.append(JsonLine(number, raw, parse(text), None))
        except ValidationError as exc:
            lines.append(JsonLine(number, raw, None, format_validation_error(exc)))
        except (ValueError, StudyError) as exc:
            lines.append(JsonLine(number, raw, None, str(exc)))
    return lines


def load_model_lines(path: Path, model: type[M]) -> list[JsonLine]:
    """Keep raw lines alongside models validated using the plan's JSON rules."""
    return load_jsonl_lines(path, lambda text: _parse_model_json(model, text))


def read_jsonl(path: Path, model: type[M]) -> tuple[list[M], list[LineError]]:
    """Read a JSON-lines file. Bad lines are reported, not raised, so every
    problem can be listed at once by ``mblab validate``."""
    lines = load_model_lines(path, model)
    items = [line.item for line in lines if line.error is None]
    errors = [LineError(path.name, line.number, line.error) for line in lines if line.error]
    return items, errors


def write_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    text = "".join(item.model_dump_json() + "\n" for item in items)
    atomic_write_text(path, text)


def input_stamp(path: Path) -> tuple[int, int, int, int, int] | None:
    """Detect edits and replacements, including files copied with their original timestamps."""
    try:
        stat = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def check_ledger_destinations(path: Path, *, backup: bool = False) -> None:
    """Require an independent regular file or an unused name for each write."""
    targets = (path.with_name(path.name + ".bak"), path) if backup else (path,)
    for target in targets:
        try:
            with contextlib.suppress(FileNotFoundError):
                info = target.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise StudyError(f"{target} must be a regular file without links.")
            # Another input may itself be a link to a destination, even an absent backup.
            inputs = (*STUDY_INPUT_FILES, f"{RECORDS_FILE}.bak")
            reserved = tuple(name for name in inputs if name != target.name)
            check_output_path(path.parent, target, reserved=reserved)
        except (OSError, RuntimeError) as exc:
            raise StudyError(f"Could not check {target}: {exc}") from None


def rewrite_jsonl_lines(path: Path, lines: Sequence[bytes], backup: bool = True) -> None:
    """Publish a complete backup before replacing the ledger under its write lock."""
    data = b"".join(line + b"\n" for line in lines)
    try:
        if not backup or not path.exists():
            atomic_write_bytes(path, data)
            return

        target = path.with_name(path.name + ".bak")
        with tempfile.TemporaryDirectory(prefix=".mblab-rewrite-", dir=path.parent) as tmp:
            previous = Path(tmp) / "previous"
            if target.exists():
                shutil.copy2(target, previous, follow_symlinks=False)
            atomic_write_bytes(target, path.read_bytes())
            try:
                atomic_write_bytes(path, data)
            except OSError:
                # An interrupt can arrive after the rename. Keep the new backup then.
                if previous.exists():
                    os.replace(previous, target)
                else:
                    target.unlink()
                raise
    except OSError as exc:
        raise StudyError(f"Could not replace {path} and its backup: {exc}") from exc


def _append_lines(path: Path, payloads: Sequence[bytes]) -> None:
    """Append lines, first ending a last line that lacks its newline, then flush to disk."""
    # The destination can change while a provider is processing a request.
    check_ledger_destinations(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            needs_newline = handle.read(1) != b"\n"
    with path.open("ab") as handle:
        if needs_newline:
            handle.write(b"\n")
        for payload in payloads:
            handle.write(payload + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def append_jsonl(path: Path, items: Sequence[BaseModel]) -> None:
    _append_lines(path, [item.model_dump_json().encode("utf-8") for item in items])


def append_json_object(path: Path, data: dict[str, Any]) -> None:
    _append_lines(path, [json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")])


def _parse_unrecorded(text: str) -> dict[str, Any]:
    data = parse_import_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("run_id"), str):
        raise ValueError("expected an object with a run_id")
    return data


def held_token_count(value: object) -> int | None:
    """Keep a known token count when writing or summarizing a held attempt."""
    return value if type(value) is int and value >= 0 else None


def held_usage_totals(values: Iterable[object]) -> tuple[int | None, int]:
    """Return the sum and coverage of known counts, preserving a reported zero."""
    total = reported = 0
    for value in values:
        count = held_token_count(value)
        if count is not None:
            total += count
            reported += 1
    if not reported:
        return None, 0
    try:
        # Individually readable JSON integers can sum past Python's decimal digit limit.
        str(total)
    except ValueError:
        return None, reported
    return total, reported


def read_unrecorded_log(
    root: Path, *, fingerprints: dict[str, list[bytes]] | None = None
) -> tuple[list[dict[str, Any]], list[LineError]]:
    """Entries of the unrecorded-response log, and its unreadable lines."""
    lines = load_jsonl_lines(root / UNRECORDED_FILE, _parse_unrecorded)
    if fingerprints is not None:
        for line in lines:
            if line.item is not None:
                fingerprints.setdefault(line.item["run_id"], []).append(
                    hashlib.sha256(line.raw).digest()
                )
    entries = [line.item for line in lines if line.error is None]
    errors = [LineError(UNRECORDED_FILE, line.number, line.error) for line in lines if line.error]
    return entries, errors


# -- study -------------------------------------------------------------------------


@dataclass
class Study:
    root: Path
    definition: ExperimentDefinition
    plan: RunPlan | None
    records: list[RunRecord]
    grades: list[ManualGrade]
    load_errors: list[LineError] = field(default_factory=list)
    unrecorded_attempts: dict[str, int] = field(default_factory=dict)
    _unrecorded_entries: list[dict[str, Any]] | None = field(default=None, repr=False)
    _attempt_fingerprints: dict[str, list[bytes]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def same_held_attempts(self, other: Study, run_id: str) -> bool:
        """Authorize a resend only for the same nonempty sequence of reviewed log lines."""
        reviewed = self._attempt_fingerprints.get(run_id)
        return bool(reviewed) and reviewed == other._attempt_fingerprints.get(run_id)

    @property
    def unrecorded_log(self) -> tuple[list[dict[str, Any]], list[LineError]]:
        """Held attempts and their line errors from the same snapshot as the records."""
        if self._unrecorded_entries is None:  # directly constructed studies have no disk snapshot
            return read_unrecorded_log(self.root)
        return self._unrecorded_entries, [e for e in self.load_errors if e.file == UNRECORDED_FILE]

    @property
    def unrecorded_entries(self) -> list[dict[str, Any]]:
        """Readable held attempts from the same snapshot as the retry counts and line errors."""
        return self.unrecorded_log[0]

    @staticmethod
    def paths(root: Path) -> dict[str, Path]:
        return {
            "definition": root / DEFINITION_FILE,
            "plan": root / PLAN_FILE,
            "records": root / RECORDS_FILE,
            "grades": root / GRADES_FILE,
            "grading": root / GRADING_DIR,
            "reports": root / REPORTS_DIR,
            "exports": root / EXPORTS_DIR,
        }

    @classmethod
    def load(cls, root: Path | str) -> Study:
        root = Path(root)
        try:
            directory_exists = root.is_dir()
        except OSError as exc:
            raise StudyError(f"Cannot access study directory {root}: {exc.strerror}") from None
        if not directory_exists:
            raise StudyError(f"study directory {root} does not exist")
        paths = cls.paths(root)
        definition = load_definition(paths["definition"])
        plan = load_plan(paths["plan"])
        records, record_errors = read_jsonl(paths["records"], RunRecord)
        grades, grade_errors = read_jsonl(paths["grades"], ManualGrade)
        fingerprints: dict[str, list[bytes]] = {}
        attempts, unrecorded_errors = read_unrecorded_log(root, fingerprints=fingerprints)
        errors = record_errors + grade_errors + unrecorded_errors
        return cls(
            root,
            definition,
            plan,
            records,
            grades,
            load_errors=errors,
            unrecorded_attempts=Counter(a["run_id"] for a in attempts),
            _unrecorded_entries=attempts,
            _attempt_fingerprints=fingerprints,
        )

    @property
    def records_path(self) -> Path:
        return self.root / RECORDS_FILE

    @property
    def grades_path(self) -> Path:
        return self.root / GRADES_FILE

    @property
    def plan_path(self) -> Path:
        return self.root / PLAN_FILE

    def require_plan(self) -> RunPlan:
        if self.plan is None:
            raise StudyError(f"{self.plan_path} not found — run `mblab plan` first")
        return self.plan

    def require_collection_plan(self) -> RunPlan:
        """Return a usable registration before preparing or saving observations."""
        plan = self.require_plan()
        problems = plan_integrity_errors(plan)
        if problems:
            raise StudyError(
                "Invalid registration: " + " ".join(problems) + " See `mblab validate`."
            )
        if undefined_plan_runs(plan, self.definition):
            raise StudyError(
                "Registered conditions or tasks are missing from experiment.yaml. "
                "See `mblab validate` for the affected runs."
            )
        changed = incompatible_conditions(plan, self.definition)
        if changed:
            raise StudyError(
                "Study or condition settings changed after plan.json was generated "
                f"({', '.join(sorted(changed))}). Please restore the planned definition "
                "before collecting observations."
            )
        return plan

    def recorded_run_ids(self) -> set[str]:
        return {r.run_id for r in self.records}

    def is_pilot(self) -> bool:
        registered = registered_definition(self.plan)
        return self.definition.pilot or (registered is not None and registered.pilot)

    def is_synthetic(self) -> bool:
        """Keep warnings from the registration even if the working flags were cleared."""
        registered = registered_definition(self.plan)
        return (
            self.definition.demo
            or (registered is not None and registered.demo)
            or any(r.data_origin == "synthetic" for r in self.records)
        )

    def require_observed_collection(self) -> None:
        if self.is_synthetic():
            raise StudyError(
                "This study is marked as a demo or contains synthetic records. "
                "Use a separate study for observed runs."
            )


def _jsonable(value: object) -> object:
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def dump_json(data: object) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=_jsonable) + "\n"
