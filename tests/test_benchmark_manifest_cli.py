from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app


@pytest.fixture
def benchmark(tmp_path: Path) -> Path:
    root = tmp_path / "benchmark"
    root.mkdir()
    (root / "benchmark.yaml").write_bytes(b"# definition\xff\r\n")
    (root / "report.md").write_bytes(b"derived report")
    return root


def snapshot(directory: Path) -> list[tuple[str, bytes, int]]:
    return sorted((p.name, p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir())


def test_stdout_hashes_raw_bytes_and_missing_runs(benchmark: Path) -> None:
    before = snapshot(benchmark)
    result = subprocess.run(
        [sys.executable, "-m", "mblab", "benchmark", "manifest", str(benchmark)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    assert json.loads(result.stdout) == {
        "schema_version": 1,
        "files": {
            "benchmark.yaml": hashlib.sha256(b"# definition\xff\r\n").hexdigest(),
            "runs.jsonl": None,
        },
    }
    assert snapshot(benchmark) == before


def test_manifest_does_not_create_runs_directory_before_dot_dot(benchmark: Path) -> None:
    before = snapshot(benchmark)
    target = benchmark / "runs.jsonl" / ".." / "out.json"
    result = CliRunner().invoke(
        app, ["benchmark", "manifest", str(benchmark), "--out", str(target)]
    )
    assert result.exit_code == 2 and "runs.jsonl" in result.output
    assert snapshot(benchmark) == before


def test_empty_runs_have_digest_instead_of_absence(benchmark: Path) -> None:
    (benchmark / "runs.jsonl").touch()
    before = snapshot(benchmark)
    result = CliRunner().invoke(app, ["benchmark", "manifest", str(benchmark)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["files"]["runs.jsonl"] == hashlib.sha256(b"").hexdigest()
    assert snapshot(benchmark) == before


@pytest.fixture
def saved_manifest(benchmark: Path, tmp_path: Path) -> Path:
    path = tmp_path / "manifest.json"
    result = CliRunner().invoke(app, ["benchmark", "manifest", str(benchmark), "--out", str(path)])
    assert result.exit_code == 0, result.output
    return path


@pytest.mark.parametrize(
    "scenario",
    [
        (False, []),
        (True, ["benchmark.yaml: changed", "runs.jsonl: added"]),
        (None, ["benchmark.yaml: missing", "runs.jsonl: added"]),
    ],
)
def test_saved_manifest_checks_copy_and_ordered_differences(
    benchmark: Path, saved_manifest: Path, scenario: tuple[bool | None, list[str]]
) -> None:
    edit, expected = scenario
    received = benchmark.parent / "received"
    shutil.copytree(benchmark, received)
    (received / "report.md").unlink()
    if edit is None:
        (received / "benchmark.yaml").unlink()
    elif edit:
        (received / "benchmark.yaml").write_bytes(b"# definition\xff\n")
    if edit is not False:
        (received / "runs.jsonl").touch()
    before = snapshot(received), snapshot(benchmark)
    reference = saved_manifest.read_bytes(), saved_manifest.stat().st_mtime_ns
    result = CliRunner().invoke(
        app, ["benchmark", "manifest", str(received), "--check", str(saved_manifest)]
    )
    assert result.exit_code == bool(expected), result.output
    if expected:
        assert result.output.splitlines() == expected
    assert (snapshot(received), snapshot(benchmark)) == before
    assert (saved_manifest.read_bytes(), saved_manifest.stat().st_mtime_ns) == reference


@pytest.mark.parametrize(
    "destination",
    ["existing.json", "benchmark.yaml", "runs.jsonl", "runs.jsonl/manifest.json", ".mblab.lock"],
)
def test_output_refuses_clobber_and_protected_inputs(benchmark: Path, destination: str) -> None:
    (benchmark / "existing.json").write_bytes(b"keep existing artifact")
    before = snapshot(benchmark)
    result = CliRunner().invoke(
        app, ["benchmark", "manifest", str(benchmark), "--out", str(benchmark / destination)]
    )
    assert result.exit_code == 2, result.output
    assert snapshot(benchmark) == before


@pytest.mark.parametrize("study_reference", [False, True])
def test_manifest_types_reject_each_others_reference(
    benchmark: Path, study_reference: bool
) -> None:
    study = benchmark.parent / "study"
    study.mkdir()
    (study / "experiment.yaml").write_bytes(b"# study")
    study_args = ["manifest", "-s", str(study)]
    benchmark_args = ["benchmark", "manifest", str(benchmark)]
    source, target = (
        (study_args, benchmark_args) if study_reference else (benchmark_args, study_args)
    )
    reference = benchmark.parent / "reference.json"
    runner = CliRunner()
    saved = runner.invoke(app, [*source, "--out", str(reference)])
    assert saved.exit_code == 0, saved.output
    before = snapshot(benchmark), snapshot(study), reference.read_bytes()
    result = runner.invoke(app, [*target, "--check", str(reference)])
    assert result.exit_code == 2, result.output
    assert (snapshot(benchmark), snapshot(study), reference.read_bytes()) == before


def test_output_and_check_are_mutually_exclusive(benchmark: Path, saved_manifest: Path) -> None:
    output = benchmark.parent / "output.json"
    before = snapshot(benchmark)
    command = ["benchmark", "manifest", str(benchmark), "--check", str(saved_manifest)]
    result = CliRunner().invoke(app, [*command, "--out", str(output)])
    assert result.exit_code == 2, result.output
    assert not output.exists()
    assert snapshot(benchmark) == before
