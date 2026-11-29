"""Create and check portable, raw-byte fingerprints of the fixed study inputs."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

from pydantic import Field, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from mblab.import_json import parse_import_json
from mblab.schema import StrictModel
from mblab.study import DEFINITION_FILE, STUDY_INPUT_FILES, StudyError

Digest = Annotated[str, Field(strict=True, max_length=64, pattern=r"^[0-9a-f]{64}$")]
_Stamp = tuple[int, int, int, int, int]
Difference = Literal["added", "missing", "changed"]


class StudyManifest(StrictModel):
    schema_version: Annotated[int, Field(strict=True, ge=1, le=1)]
    files: dict[str, Digest | None]

    @field_validator("files")
    @classmethod
    def _require_all_inputs(cls, files: dict[str, str | None]) -> dict[str, str | None]:
        if set(files) != set(STUDY_INPUT_FILES) or files[DEFINITION_FILE] is None:
            raise PydanticCustomError(
                "manifest_files", "expected all study inputs and a definition"
            )
        return files


def _stamp(info: os.stat_result) -> _Stamp:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _snapshot(root: Path) -> dict[str, _Stamp | None]:
    stamps: dict[str, _Stamp | None] = {}
    for name in STUDY_INPUT_FILES:
        try:
            info = (root / name).lstat()
        except FileNotFoundError:
            stamps[name] = None
            continue
        except OSError as exc:
            raise StudyError(f"Cannot inspect {name}: {exc.strerror}") from None
        if not stat.S_ISREG(info.st_mode):
            raise StudyError(f"{name} must be a regular file in the study directory.")
        stamps[name] = _stamp(info)
    return stamps


@contextmanager
def _open_regular(path: Path, *, follow_links: bool) -> Iterator[BinaryIO]:
    # Nonblocking open lets us inspect even a FIFO substituted after the snapshot.
    flags = getattr(os, "O_NONBLOCK", 0)
    if not follow_links:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        with open(path, "rb", opener=lambda name, mode: os.open(name, mode | flags)) as reader:
            if not stat.S_ISREG(os.fstat(reader.fileno()).st_mode):
                raise StudyError(f"{path.name} must be a regular file.")
            yield reader
    except OSError as exc:
        raise StudyError(f"Cannot read {path.name}: {exc.strerror}") from None


def _hash_inputs(root: Path) -> dict[str, str | None]:
    try:
        directory = root.stat()
    except OSError as exc:
        raise StudyError(f"Cannot access the study directory: {exc.strerror}") from None
    if not stat.S_ISDIR(directory.st_mode):
        raise StudyError("The study path must be a directory.")
    before = _snapshot(root)
    files: dict[str, str | None] = {}
    for name, stamp in before.items():
        if stamp is None:
            files[name] = None
            continue
        with _open_regular(root / name, follow_links=False) as reader:
            if _stamp(os.fstat(reader.fileno())) != stamp:
                raise StudyError(
                    f"{name} changed before hashing. Retry when the inputs are stable."
                )
            files[name] = hashlib.file_digest(reader, "sha256").hexdigest()
            if _stamp(os.fstat(reader.fileno())) != stamp:
                raise StudyError(
                    f"{name} changed during hashing. Retry when the inputs are stable."
                )
    if before != _snapshot(root):
        raise StudyError("Study inputs changed during hashing. Retry when the inputs are stable.")
    return files


def create_manifest(root: Path) -> StudyManifest:
    """Hash the original file bytes without parsing the study or writing to it."""
    files = _hash_inputs(root)
    if files[DEFINITION_FILE] is None:
        raise StudyError(f"Cannot create a manifest without {DEFINITION_FILE}.")
    return StudyManifest(schema_version=1, files=files)


def _parse_manifest(raw: bytes) -> StudyManifest:
    try:
        return StudyManifest.model_validate(parse_import_json(raw.decode("utf-8")))
    except (UnicodeDecodeError, ValidationError, StudyError):
        # Parser and schema errors can quote the supplied document.
        raise StudyError(
            "Invalid study manifest. Expected a version 1 UTF-8 JSON manifest."
        ) from None


def check_manifest(root: Path, path: Path) -> dict[str, Difference]:
    """Describe changes relative to the saved manifest, in fixed input order."""
    with _open_regular(path, follow_links=True) as reader:
        before = _stamp(os.fstat(reader.fileno()))
        raw = reader.read()
        if _stamp(os.fstat(reader.fileno())) != before:
            raise StudyError("Reference manifest changed while reading it. Retry when stable.")
        manifest = _parse_manifest(raw)
        actual = _hash_inputs(root)
        if _stamp(path.stat()) != before:
            raise StudyError("Reference manifest changed during the check. Retry when stable.")
    differences: dict[str, Difference] = {}
    for name in STUDY_INPUT_FILES:
        expected, found = manifest.files[name], actual[name]
        if expected == found:
            continue
        if expected is None:
            differences[name] = "added"
        elif found is None:
            differences[name] = "missing"
        else:
            differences[name] = "changed"
    return differences
