"""Create and check portable, raw-byte fingerprints of fixed evidence inputs."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, BinaryIO, ClassVar, Literal, TypeVar

from pydantic import Field, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from mblab.benchmark import BENCHMARK_FILE, BENCHMARK_INPUT_FILES
from mblab.import_json import parse_import_json
from mblab.schema import StrictModel
from mblab.study import DEFINITION_FILE, STUDY_INPUT_FILES, StudyError

Digest = Annotated[str, Field(strict=True, max_length=64, pattern=r"^[0-9a-f]{64}$")]
_Stamp = tuple[int, int, int, int, int]
Difference = Literal["added", "missing", "changed"]


class _InputManifest(StrictModel):
    input_files: ClassVar[tuple[str, ...]]
    kind: ClassVar[str]
    schema_version: Annotated[int, Field(strict=True, ge=1, le=1)]
    files: dict[str, Digest | None]

    @field_validator("files")
    @classmethod
    def _require_all_inputs(cls, files: dict[str, str | None]) -> dict[str, str | None]:
        if set(files) != set(cls.input_files) or files[cls.input_files[0]] is None:
            raise PydanticCustomError(
                "manifest_files", f"expected all {cls.kind} inputs and a definition"
            )
        return files


class StudyManifest(_InputManifest):
    input_files = STUDY_INPUT_FILES
    kind = "study"


class BenchmarkManifest(_InputManifest):
    input_files = BENCHMARK_INPUT_FILES
    kind = "benchmark"


_Manifest = TypeVar("_Manifest", bound=_InputManifest)


def _stamp(info: os.stat_result) -> _Stamp:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _snapshot(
    root: Path, manifest_type: type[_InputManifest] = StudyManifest
) -> dict[str, _Stamp | None]:
    stamps: dict[str, _Stamp | None] = {}
    for name in manifest_type.input_files:
        try:
            info = (root / name).lstat()
        except FileNotFoundError:
            stamps[name] = None
            continue
        except OSError as exc:
            raise StudyError(f"Cannot inspect {name}: {exc.strerror}") from None
        if not stat.S_ISREG(info.st_mode):
            raise StudyError(
                f"{name} must be a regular file in the {manifest_type.kind} directory."
            )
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


def _hash_inputs(
    root: Path, manifest_type: type[_InputManifest] = StudyManifest
) -> dict[str, str | None]:
    try:
        directory = root.stat()
    except OSError as exc:
        raise StudyError(
            f"Cannot access the {manifest_type.kind} directory: {exc.strerror}"
        ) from None
    if not stat.S_ISDIR(directory.st_mode):
        raise StudyError(f"The {manifest_type.kind} path must be a directory.")
    before = _snapshot(root, manifest_type)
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
    if before != _snapshot(root, manifest_type):
        raise StudyError(
            f"{manifest_type.kind.capitalize()} inputs changed during hashing. "
            "Retry when the inputs are stable."
        )
    return files


def create_manifest(root: Path) -> StudyManifest:
    """Hash the original file bytes without parsing the study or writing to it."""
    files = _hash_inputs(root)
    if files[DEFINITION_FILE] is None:
        raise StudyError(f"Cannot create a manifest without {DEFINITION_FILE}.")
    return StudyManifest(schema_version=1, files=files)


def create_benchmark_manifest(root: Path) -> BenchmarkManifest:
    """Hash the benchmark definition and optional runs without parsing or writing them."""
    files = _hash_inputs(root, BenchmarkManifest)
    if files[BENCHMARK_FILE] is None:
        raise StudyError(f"Cannot create a manifest without {BENCHMARK_FILE}.")
    return BenchmarkManifest(schema_version=1, files=files)


def _parse_manifest(raw: bytes, manifest_type: type[_Manifest]) -> _Manifest:
    try:
        return manifest_type.model_validate(parse_import_json(raw.decode("utf-8")))
    except (UnicodeDecodeError, ValidationError, StudyError):
        # Parser and schema errors can quote the supplied document.
        raise StudyError(
            f"Invalid {manifest_type.kind} manifest. Expected a version 1 UTF-8 JSON manifest."
        ) from None


def check_manifest(root: Path, path: Path) -> dict[str, Difference]:
    """Describe changes relative to the saved manifest, in fixed input order."""
    return _check_manifest(root, path, StudyManifest)


def check_benchmark_manifest(root: Path, path: Path) -> dict[str, Difference]:
    """Describe benchmark byte changes relative to the saved manifest in input order."""
    return _check_manifest(root, path, BenchmarkManifest)


def _check_manifest(
    root: Path, path: Path, manifest_type: type[_InputManifest]
) -> dict[str, Difference]:
    with _open_regular(path, follow_links=True) as reader:
        before = _stamp(os.fstat(reader.fileno()))
        raw = reader.read()
        if _stamp(os.fstat(reader.fileno())) != before:
            raise StudyError("Reference manifest changed while reading it. Retry when stable.")
        manifest = _parse_manifest(raw, manifest_type)
        actual = _hash_inputs(root, manifest_type)
        if _stamp(path.stat()) != before:
            raise StudyError("Reference manifest changed during the check. Retry when stable.")
    differences: dict[str, Difference] = {}
    for name in manifest_type.input_files:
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
