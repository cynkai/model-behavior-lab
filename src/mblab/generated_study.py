"""Publish a generated pilot or demo without replacing a collection study."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from mblab.schema import RunPlan, RunRecord
from mblab.study import (
    DEFINITION_FILE,
    GRADES_FILE,
    LOCK_FILE,
    PLAN_FILE,
    RECORDS_FILE,
    STUDY_INPUT_FILES,
    UNRECORDED_FILE,
    Study,
    StudyError,
    atomic_write_text,
    load_definition,
    load_plan,
    read_jsonl,
    save_plan,
    write_jsonl,
    write_lock,
)


def _require_regular_file(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise StudyError(f"{path} must be a regular file; choose a new directory")


def _check_destination(root: Path, plan: RunPlan, kind: str, force: bool) -> None:
    if not force and any(p.name != LOCK_FILE for p in root.iterdir()):
        raise StudyError(f"{root} is not empty; choose a new directory or pass --force")

    record_backup = f"{RECORDS_FILE}.bak"
    existing: set[str] = set()
    for name in (*STUDY_INPUT_FILES, record_backup):
        path = root / name
        _require_regular_file(path)
        if path.exists():
            existing.add(name)
    if not existing:
        return

    if DEFINITION_FILE not in existing or PLAN_FILE not in existing:
        raise StudyError(
            f"{root} contains study files without a complete plan; choose a new directory"
        )
    current = load_definition(root / DEFINITION_FILE)
    registered = load_plan(root / PLAN_FILE)
    if registered is None:
        raise StudyError(f"{root / PLAN_FILE} is missing; choose a new directory")
    same_kind = all(
        getattr(current, flag) == (flag == kind)
        and registered.definition_snapshot.get(flag, False) is (flag == kind)
        for flag in ("demo", "pilot")
    )
    if not same_kind or not (
        current.experiment_id == registered.experiment_id == plan.experiment_id
    ):
        raise StudyError(
            f"{root} already contains a different study; choose a new {kind} directory"
        )

    for name in (GRADES_FILE, UNRECORDED_FILE, RECORDS_FILE, record_backup):
        if name not in existing:
            continue
        path = root / name
        if kind == "demo" and name in {RECORDS_FILE, record_backup}:
            records, errors = read_jsonl(path, RunRecord)
            if errors:
                raise StudyError(f"{path}:{errors[0].line} is unreadable; choose a new directory")
            has_data = any(r.data_origin != "synthetic" for r in records)
        else:
            with path.open("rb") as handle:
                has_data = any(line.strip() for line in handle)
        if has_data:
            raise StudyError(f"{path} contains saved study data; choose a new directory")


def _publish_files(root: Path, staged: Path, names: list[str], *, force: bool) -> None:
    originals = staged / "originals"
    if force:
        originals.mkdir()
        for name in names:
            if (root / name).exists():
                shutil.copy2(root / name, originals / name)

    # Record identity before publishing, including a write interrupted just as it succeeds.
    identities = {name: (staged / name).stat() for name in names}
    try:
        for name in names:
            if force:
                os.replace(staged / name, root / name)
            else:
                os.link(staged / name, root / name)
    except BaseException:
        for name in reversed(names):
            path = root / name
            try:
                current = path.lstat()
            except FileNotFoundError:
                continue
            if not os.path.samestat(current, identities[name]):
                continue
            if (originals / name).exists():
                os.replace(originals / name, path)
            else:
                path.unlink()
        raise


def publish_generated_study(
    root: Path, text: str, plan: RunPlan, *, force: bool, records: list[RunRecord] | None = None
) -> Study:
    """Check the destination under its write lock and publish the complete set of inputs."""
    kind = "pilot" if records is None else "demo"
    try:
        root.mkdir(parents=True, exist_ok=True)
        _require_regular_file(root / LOCK_FILE)
        with write_lock(root, kind):
            _check_destination(root, plan, kind, force)
            with TemporaryDirectory(prefix=".mblab-generate-", dir=root) as temp:
                staged = Path(temp)
                names = [PLAN_FILE, DEFINITION_FILE]
                if records is not None:
                    names.insert(0, RECORDS_FILE)
                    write_jsonl(staged / RECORDS_FILE, records)
                save_plan(plan, staged / PLAN_FILE)
                atomic_write_text(staged / DEFINITION_FILE, text)

                _publish_files(root, staged, names, force=force)
            return Study.load(root)
    except OSError as exc:
        raise StudyError(f"Could not create {kind} study in {root}: {exc}") from exc
