from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import BinaryIO

import pytest

from mblab.benchmark import BENCHMARK_FILE, RUNS_FILE
from mblab.manifest import check_benchmark_manifest, create_benchmark_manifest
from mblab.study import StudyError


@pytest.fixture
def benchmark(tmp_path: Path) -> Path:
    (tmp_path / BENCHMARK_FILE).write_bytes(b"# definition\r\n")
    return tmp_path


def test_reports_multiple_changes_in_input_order(benchmark: Path) -> None:
    path = benchmark / "manifest.json"
    path.write_text(create_benchmark_manifest(benchmark).model_dump_json())
    (benchmark / BENCHMARK_FILE).write_bytes(b"# definition\n")
    (benchmark / RUNS_FILE).touch()

    differences = check_benchmark_manifest(benchmark, path)

    assert list(differences.items()) == [(BENCHMARK_FILE, "changed"), (RUNS_FILE, "added")]


@pytest.mark.parametrize(
    "files",
    [
        {BENCHMARK_FILE: "0" * 64},
        {BENCHMARK_FILE: "0" * 64, RUNS_FILE: "A" * 64},
        {BENCHMARK_FILE: "0" * 64, RUNS_FILE: None, "../PRIVATE": None},
    ],
)
def test_rejects_invalid_benchmark_file_sets_and_digests(
    benchmark: Path, files: dict[str, str | None]
) -> None:
    path = benchmark / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "files": files}))

    with pytest.raises(StudyError, match="Invalid benchmark manifest"):
        check_benchmark_manifest(benchmark / "missing", path)


def test_detects_runs_appearing_during_hashing(
    benchmark: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = hashlib.file_digest

    def add_runs(reader: BinaryIO, algorithm: str):
        digest = original(reader, algorithm)
        (benchmark / RUNS_FILE).touch()
        return digest

    monkeypatch.setattr(hashlib, "file_digest", add_runs)

    with pytest.raises(StudyError, match="Benchmark inputs changed"):
        create_benchmark_manifest(benchmark)
