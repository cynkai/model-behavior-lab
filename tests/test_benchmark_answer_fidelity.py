from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mblab.benchmark import Benchmark, BenchmarkDefinition, BenchmarkRun, dump_run
from mblab.cli import app

from .test_benchmark import BENCH
from .test_benchmark_results_cli import show


@pytest.fixture
def run(tmp_path: Path) -> BenchmarkRun:
    (tmp_path / "benchmark.yaml").write_bytes((BENCH / "benchmark.yaml").read_bytes())
    original = Benchmark.load(BENCH)
    return original.runs[0].model_copy(
        update={
            "run_id": "fixture",
            "source": "Synthetic test fixture",
            "solution_summary": [],
            "answers": {a.id: a.reference_answer for a in original.definition.task.answers},
            "reported_breakdown": {"prefix:ACBDEFGH": 1},
        }
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("count", "23\n24"),
        ("count", "24\r\n총 경우의 수: 23"),
        ("lexicographic_first", "ACBDEFGH\rACBDEGFH"),
        ("other_valid_order", "ACBDEGFH\nACBDEFGH"),
    ],
)
def test_structured_answers_cannot_hide_conflicting_lines(
    tmp_path: Path, run: BenchmarkRun, field: str, value: str
) -> None:
    run.answers[field] = value
    (tmp_path / "runs.jsonl").write_text(dump_run(run) + "\n", encoding="utf-8")
    result = show(tmp_path)
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["summary"] == {"n_runs": 1, "full_successes": 0, "partials": 1}
    assert data["runs"][0]["answers"][field] == {"readable": False, "correct": False}
    report = CliRunner().invoke(app, ["benchmark", "report", str(tmp_path)])
    assert report.exit_code == 0, report.output
    text = (tmp_path / "reports/preliminary.md").read_text(encoding="utf-8")
    assert "Unreadable" in text and " | Fail |" in text


def test_multiline_reference_cannot_pass_by_its_first_line() -> None:
    data = Benchmark.load(BENCH).definition.model_dump()
    data["task"]["answers"][0]["reference_answer"] = "23\n24"
    with pytest.raises(ValidationError, match="reference_answer"):
        BenchmarkDefinition.model_validate(data)


@pytest.mark.parametrize("full_text", [True, False])
def test_next_line_raw_answers_and_decorated_summary_values_still_score(
    tmp_path: Path, run: BenchmarkRun, full_text: bool
) -> None:
    fields = Benchmark.load(BENCH).definition.task.answers
    if full_text:
        run.raw_response = "\r\n".join(
            f"**{field.label}:**\r\n`{field.reference_answer}`" for field in fields
        )
        run.answers = {"count": "wrong"}
    else:
        run.answers = {field.id: f"\n**{field.reference_answer}**\r\n" for field in fields}
    (tmp_path / "runs.jsonl").write_text(dump_run(run) + "\n", encoding="utf-8")
    result = show(tmp_path)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["summary"]["full_successes"] == 1


@pytest.mark.parametrize("blank", ["", "\r\n\t "])
def test_blank_text_cannot_be_counted_as_a_kept_response(
    tmp_path: Path, run: BenchmarkRun, blank: str
) -> None:
    run.raw_response = blank
    (tmp_path / "runs.jsonl").write_text(dump_run(run) + "\n", encoding="utf-8")
    result = show(tmp_path)
    assert result.exit_code == 2, result.output
    assert "raw_response" in result.output and "null" in result.output


@pytest.mark.parametrize("token", ["0.99999999999999999", "true", '"1"', "1.0"])
def test_breakdown_coercion_cannot_reproduce_a_verified_report(
    tmp_path: Path, run: BenchmarkRun, token: str
) -> None:
    ledger = tmp_path / "runs.jsonl"
    line = dump_run(run) + "\n"
    ledger.write_text(line, encoding="utf-8")
    args = ["benchmark", "report", str(tmp_path)]
    created = CliRunner().invoke(app, args)
    assert created.exit_code == 0, created.output
    report = tmp_path / "reports/preliminary.md"
    saved = report.read_bytes()
    assert b"| 1 | 1 | yes |" in saved
    ledger.write_text(
        line.replace('"prefix:ACBDEFGH": 1', f'"prefix:ACBDEFGH": {token}'), encoding="utf-8"
    )
    checked = CliRunner().invoke(app, [*args, "--check"])
    assert checked.exit_code == 2, checked.output
    assert "reported_breakdown" in checked.output
    assert report.read_bytes() == saved
