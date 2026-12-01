from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner, Result

from mblab.cli import app

from .test_benchmark import BENCH, PRELIMINARY


def show(root: Path, *args: str) -> Result:
    return CliRunner().invoke(app, ["benchmark", "show", str(root), "--json", *args])


def snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}


def test_published_scores_are_machine_readable() -> None:
    result = show(BENCH, "--batch", PRELIMINARY)
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["schema_version"] == 1
    assert data["benchmark_id"] == BENCH.name
    assert data["benchmark_version"] == "1.0.0"
    assert data["batches"] == [PRELIMINARY]
    assert data["ground_truth"] == {"count": 23, "lexicographic_first": "ACBDEFGH"}
    assert data["summary"] == {"n_runs": 6, "full_successes": 4, "partials": 2}
    assert data["answers"] == {
        check: {"check": check, "correct": correct, "n_runs": 6}
        for check, correct in [("count", 4), ("lexicographic_first", 6), ("other_valid_order", 6)]
    }


@pytest.fixture
def new_benchmark(tmp_path: Path) -> Path:
    definition = yaml.safe_load((BENCH / "benchmark.yaml").read_text(encoding="utf-8"))
    definition.pop("reports")
    definition.pop("notes_batches")
    definition["task"]["answers"][0]["id"] = "ways"
    (tmp_path / "benchmark.yaml").write_text(yaml.safe_dump(definition), encoding="utf-8")
    return tmp_path


def test_filtered_scores_use_registered_ids_and_omit_response_text(new_benchmark: Path) -> None:
    lines = (BENCH / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    first, second = (json.loads(line) for line in lines[:2])
    for row in [first, second]:
        row["answers"]["ways"] = row["answers"].pop("count")
    first.update(
        batch="selected",
        raw_response="private transcript\n총 경우의 수: 22.9999999999999999999\n"
        "사전순 첫 번째 순서: ACBDEFGH",
        notes="private notes",
    )
    second["batch"] = "other"
    (new_benchmark / "runs.jsonl").write_text(
        "\n".join(json.dumps(row) for row in [first, second]) + "\n", encoding="utf-8"
    )
    before = snapshot(new_benchmark)
    result = show(new_benchmark, "--batch", "selected", "--batch", "selected")
    assert result.exit_code == 0, result.output
    assert "private" not in result.output
    assert "22.9999999999999999999" not in result.output
    data = json.loads(result.output)
    assert data["batches"] == ["selected"]
    assert data["summary"] == {"n_runs": 1, "full_successes": 0, "partials": 1}
    assert data["answers"]["ways"] == {"check": "count", "correct": 0, "n_runs": 1}
    assert data["conditions"] == {
        cid: {"n_runs": int(cid == "A"), "full_successes": 0, "partials": int(cid == "A")}
        for cid in "ABCDEF"
    }
    assert data["runs"] == [
        {
            "run_id": first["run_id"],
            "condition_id": "A",
            "batch": "selected",
            "repetition": 1,
            "full_success": False,
            "answers": {
                "ways": {"readable": True, "correct": False},
                "lexicographic_first": {"readable": True, "correct": True},
                "other_valid_order": {"readable": False, "correct": False},
            },
        }
    ]
    both = show(new_benchmark, "--batch", "other", "--batch", "selected")
    assert both.exit_code == 0, both.output
    combined = json.loads(both.output)
    assert combined["batches"] == ["other", "selected"]
    assert combined["summary"] == {"n_runs": 2, "full_successes": 1, "partials": 1}
    assert snapshot(new_benchmark) == before


def test_empty_benchmark_has_zero_denominators_and_rejects_unknown_batch(
    new_benchmark: Path,
) -> None:
    result = show(new_benchmark)
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["runs"] == []
    assert data["batches"] == []
    assert data["summary"] == {"n_runs": 0, "full_successes": 0, "partials": 0}
    assert data["answers"]["ways"] == {"check": "count", "correct": 0, "n_runs": 0}
    assert data["conditions"] == {cid: data["summary"] for cid in "ABCDEF"}
    invalid = show(new_benchmark, "--batch", "absent")
    assert invalid.exit_code == 2, invalid.output
    assert "no runs in batch absent" in invalid.output
    assert not (new_benchmark / "runs.jsonl").exists()
