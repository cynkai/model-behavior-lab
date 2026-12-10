from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", path],
        cwd=ROOT,
        check=False,
    )
    return result.returncode == 0


@pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(),
    reason="needs a git checkout",
)
@pytest.mark.parametrize(
    "path",
    [
        "my-study/runs.jsonl",
        "my-study-pilot/runs.jsonl",
        "demo-study-pilot/runs.jsonl",
        "studies/a/runs.jsonl",
        "studies/a-pilot/runs.jsonl",
    ],
)
def test_default_study_and_pilot_directories_are_ignored(path: str) -> None:
    # Given the directories the docs create (`mblab init my-study`, `mblab pilot -s my-study`).
    # When git checks them, then their conversation text cannot be committed by accident.
    assert _ignored(path)


def test_published_benchmarks_are_not_ignored() -> None:
    # Benchmark data is shared on purpose and must stay committable.
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    assert not _ignored("benchmarks/benchmark-001-constraint-reasoning/runs.jsonl")
