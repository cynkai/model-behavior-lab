from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import BinaryIO

import pytest

from mblab import manifest
from mblab.manifest import check_manifest, create_manifest
from mblab.study import DEFINITION_FILE, GRADES_FILE, RECORDS_FILE, STUDY_INPUT_FILES, StudyError


@pytest.fixture
def study(tmp_path: Path) -> Path:
    root = tmp_path / "study"
    root.mkdir()
    (root / DEFINITION_FILE).write_bytes(b"# definition\r\n")
    return root


def test_hashes_exact_input_bytes_and_records_optional_absence(study: Path) -> None:
    raw = b"\x00\xff" * (1024 * 1024)
    (study / RECORDS_FILE).write_bytes(raw)
    (study / GRADES_FILE).touch()
    (study / "report.md").write_bytes(b"derived file")

    packed = create_manifest(study)

    assert list(packed.files) == list(STUDY_INPUT_FILES)
    assert packed.files == {
        "experiment.yaml": hashlib.sha256(b"# definition\r\n").hexdigest(),
        "plan.json": None,
        "records.jsonl": hashlib.sha256(raw).hexdigest(),
        "grades.jsonl": hashlib.sha256(b"").hexdigest(),
        "api-unrecorded.jsonl": None,
    }
    assert set(json.loads(packed.model_dump_json())) == {"schema_version", "files"}


def test_added_removed_and_byte_changed_inputs_are_ordered(study: Path, tmp_path: Path) -> None:
    (study / GRADES_FILE).touch()
    path = tmp_path / "manifest.json"
    path.write_text(create_manifest(study).model_dump_json())
    (study / DEFINITION_FILE).write_bytes(b"# definition\n")
    (study / RECORDS_FILE).touch()
    (study / GRADES_FILE).unlink()

    assert list(check_manifest(study, path).items()) == [
        (DEFINITION_FILE, "changed"),
        (RECORDS_FILE, "added"),
        (GRADES_FILE, "missing"),
    ]


def test_missing_definition_fails_creation_and_mismatches_on_check(
    study: Path, tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(create_manifest(study).model_dump_json())
    (study / DEFINITION_FILE).unlink()

    assert check_manifest(study, path) == {DEFINITION_FILE: "missing"}
    with pytest.raises(StudyError, match=DEFINITION_FILE):
        create_manifest(study)
    with pytest.raises(StudyError, match="directory"):
        check_manifest(study / "missing", path)


def test_inaccessible_study_directory_is_an_input_error(
    study: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_stat = Path.stat

    def restricted_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if path == study:
            raise PermissionError(13, "Permission denied")
        return original_stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", restricted_stat)
    with pytest.raises(StudyError, match="study directory"):
        create_manifest(study)


@pytest.mark.parametrize(
    "bad_value",
    [None, "", 5, "A" * 64, "g" * 64, "0" * 63, "0" * 65, "0" * 63 + "\n"],
)
def test_digest_is_strict_lowercase_hex(
    study: Path, tmp_path: Path, bad_value: str | int | None
) -> None:
    data = create_manifest(study).model_dump()
    data["files"][DEFINITION_FILE] = bad_value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))

    with pytest.raises(StudyError, match="Invalid study manifest"):
        check_manifest(study, path)


@pytest.mark.parametrize("version", [0, 2, True, 1.0, "1", None])
def test_requires_integer_version_one(
    study: Path, tmp_path: Path, version: int | float | str | None
) -> None:
    data = create_manifest(study).model_dump()
    data["schema_version"] = version
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))

    with pytest.raises(StudyError, match="Invalid study manifest"):
        check_manifest(study, path)


@pytest.mark.parametrize(
    "violation",
    [
        "missing",
        "missing-version",
        "extra-file",
        "extra-field",
        "duplicate",
        "duplicate-file",
        "utf8",
    ],
)
def test_rejects_invalid_manifests_before_hashing_without_echoing_keys(
    study: Path, tmp_path: Path, violation: str
) -> None:
    data = create_manifest(study).model_dump()
    if violation == "missing":
        del data["files"][GRADES_FILE]
    if violation == "missing-version":
        del data["schema_version"]
    if violation == "extra-file":
        data["files"]["../PRIVATE"] = None
    if violation == "extra-field":
        data["PRIVATE"] = "content"
    raw = json.dumps(data).encode()
    if violation == "duplicate":
        raw = b'{"schema_version": 1,' + raw[1:]
    if violation == "duplicate-file":
        raw = raw.replace(b'"grades.jsonl": null', b'"grades.jsonl": null, "grades.jsonl": null')
    if violation == "utf8":
        raw += b"\xff"
    path = tmp_path / "bad.json"
    path.write_bytes(raw)

    with pytest.raises(StudyError, match="Invalid study manifest") as caught:
        check_manifest(study / "missing", path)
    assert "PRIVATE" not in str(caught.value)


@pytest.mark.parametrize("kind", ["symlink", "dangling-symlink", "directory", "fifo"])
def test_refuses_nonregular_study_inputs(study: Path, kind: str) -> None:
    path = study / RECORDS_FILE
    if kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("named pipes are unavailable")
        os.mkfifo(path)
    else:
        path.symlink_to(study / (DEFINITION_FILE if kind == "symlink" else "absent"))

    with pytest.raises(StudyError, match=RECORDS_FILE):
        create_manifest(study)


@pytest.mark.parametrize("change", ["append", "replace", "add-optional"])
def test_detects_changes_during_hashing(
    study: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    original = hashlib.file_digest

    def edit_after_read(reader: BinaryIO, algorithm: str):
        digest = original(reader, algorithm)
        path = study / DEFINITION_FILE
        if change == "append":
            with path.open("ab") as writer:
                writer.write(b"# more")
        elif change == "replace":
            staged = study / "replacement"
            staged.write_bytes(path.read_bytes())
            staged.replace(path)
        else:
            (study / GRADES_FILE).touch()
        return digest

    monkeypatch.setattr(manifest.hashlib, "file_digest", edit_after_read)

    with pytest.raises(StudyError, match="changed"):
        create_manifest(study)


def test_checker_detects_reference_replacement(
    study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(create_manifest(study).model_dump_json())
    original = hashlib.file_digest

    def replace_reference(reader: BinaryIO, algorithm: str):
        replacement = tmp_path / "replacement"
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        return original(reader, algorithm)

    monkeypatch.setattr(manifest.hashlib, "file_digest", replace_reference)

    with pytest.raises(StudyError, match="Reference manifest changed"):
        check_manifest(study, path)
