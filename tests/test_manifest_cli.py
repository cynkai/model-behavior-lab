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
from mblab.study import template_text


@pytest.fixture
def evidence(tmp_path: Path) -> Path:
    root = tmp_path / "PRIVATE-STUDY"
    root.mkdir()
    (root / "experiment.yaml").write_bytes((template_text() + "\n# 검사\r\n").encode())
    (root / "records.jsonl").write_bytes(b"PRIVATE-RESPONSE\xff\r\n")
    (root / "grades.jsonl").touch()
    (root / "records.jsonl.bak").write_bytes(b"PRIVATE-BACKUP")
    return root


def snapshot(directory: Path) -> dict[str, tuple[bytes, int]]:
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}


def test_stdout_hashes_exact_input_bytes_and_explicit_absence(evidence: Path) -> None:
    before = snapshot(evidence)

    result = subprocess.run(
        [sys.executable, "-m", "mblab", "manifest", "-s", str(evidence)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert not result.stderr
    assert json.loads(result.stdout) == {
        "schema_version": 1,
        "files": {
            "experiment.yaml": hashlib.sha256(before["experiment.yaml"][0]).hexdigest(),
            "plan.json": None,
            "records.jsonl": hashlib.sha256(before["records.jsonl"][0]).hexdigest(),
            "grades.jsonl": hashlib.sha256(b"").hexdigest(),
            "api-unrecorded.jsonl": None,
        },
    }
    assert snapshot(evidence) == before


def test_saved_manifest_checks_copy_and_identifies_changed_inputs(
    tmp_path: Path, evidence: Path
) -> None:
    runner = CliRunner()
    manifest = tmp_path / "manifest.json"
    result = runner.invoke(app, ["manifest", "-s", str(evidence), "--out", str(manifest)])
    assert result.exit_code == 0, result.output
    original_manifest = manifest.read_bytes(), manifest.stat().st_mtime_ns
    copy = tmp_path / "received"
    shutil.copytree(evidence, copy)
    (copy / "records.jsonl.bak").unlink()
    check = ["manifest", "-s", str(copy), "--check", str(manifest)]
    before = snapshot(copy)

    match = runner.invoke(app, check)
    assert match.exit_code == 0, match.output
    assert snapshot(copy) == before

    with (copy / "experiment.yaml").open("ab") as stream:
        stream.write(b"\n# format-only change\n")
    (copy / "api-unrecorded.jsonl").touch()
    (copy / "grades.jsonl").unlink()
    edited = snapshot(copy)
    mismatch = runner.invoke(app, check)

    assert mismatch.exit_code == 1, mismatch.output
    assert mismatch.output.splitlines() == [
        "experiment.yaml: changed",
        "grades.jsonl: missing",
        "api-unrecorded.jsonl: added",
    ]
    for name in ("records.jsonl", "plan.json", "format-only change", "PRIVATE-RESPONSE"):
        assert name not in mismatch.output
    assert snapshot(copy) == edited
    assert (manifest.read_bytes(), manifest.stat().st_mtime_ns) == original_manifest


@pytest.mark.parametrize("destination", ["existing", "absent-input", "dangling-link"])
def test_output_never_overwrites_or_creates_an_input(
    tmp_path: Path, evidence: Path, destination: str
) -> None:
    before = snapshot(evidence)
    target = tmp_path / "artifact.json"
    if destination == "existing":
        target.write_bytes(b"keep my artifact")
    elif destination == "absent-input":
        target = evidence / "plan.json"
    else:
        target.symlink_to(evidence / "plan.json")

    result = CliRunner().invoke(app, ["manifest", "-s", str(evidence), "--out", str(target)])

    assert result.exit_code == 2, result.output
    assert snapshot(evidence) == before
    if destination == "existing":
        assert target.read_bytes() == b"keep my artifact"
    if destination == "dangling-link":
        assert target.readlink() == evidence / "plan.json"


@pytest.mark.parametrize("problem", ["malformed", "unsupported", "missing", "conflicting-options"])
def test_unusable_check_exits_with_input_error(
    tmp_path: Path, evidence: Path, problem: str
) -> None:
    manifest = tmp_path / "input.json"
    command = ["manifest", "-s", str(evidence), "--check", str(manifest)]
    artifact = tmp_path / "output.json"
    if problem == "malformed":
        manifest.write_bytes(b'{"PRIVATE-INVALID": ]')
    elif problem == "unsupported":
        manifest.write_text('{"schema_version": 99, "files": {}}', encoding="utf-8")
    elif problem == "conflicting-options":
        result = CliRunner().invoke(app, ["manifest", "-s", str(evidence), "--out", str(manifest)])
        assert result.exit_code == 0, result.output
        command += ["--out", str(artifact)]
    before = snapshot(evidence)

    result = CliRunner().invoke(app, command)

    assert result.exit_code == 2, result.output
    assert "PRIVATE-INVALID" not in result.output
    assert not artifact.exists()
    assert snapshot(evidence) == before
