from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.schema import ExperimentDefinition, RunPlan
from mblab.study import write_jsonl

from .conftest import make_record


def _snapshot(root: Path) -> dict[str, bytes | None]:
    return {
        str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


@pytest.mark.parametrize("run_id", ["[red]foreign[/red]", "foreign[/]"])
def test_text_validation_preserves_literal_brackets(
    study_dir: Path, definition: ExperimentDefinition, plan: RunPlan, run_id: str
) -> None:
    record = make_record(definition, plan, plan.runs[0].run_id)
    record.run_id = run_id
    write_jsonl(study_dir / "records.jsonl", [record])
    before = _snapshot(study_dir)

    result = CliRunner().invoke(app, ["validate", "-s", str(study_dir)])

    assert result.exit_code == 1, result.output
    assert "unknown_run" in result.output
    assert run_id in result.output
    assert "Traceback" not in result.output
    assert _snapshot(study_dir) == before


@pytest.mark.parametrize("filename", ["records.jsonl", "grades.jsonl", "api-unrecorded.jsonl"])
def test_text_validation_reports_unreadable_ledger_as_input_error(
    study_dir: Path, filename: str
) -> None:
    (study_dir / filename).mkdir()
    before = _snapshot(study_dir)

    result = CliRunner().invoke(app, ["validate", "-s", str(study_dir)])

    assert result.exit_code == 2, result.output
    assert filename in result.output
    assert "error:" in result.output
    assert "Traceback" not in result.output
    assert _snapshot(study_dir) == before


def test_text_validation_keeps_malformed_line_as_validation_error(study_dir: Path) -> None:
    (study_dir / "records.jsonl").write_bytes(b'{"run_id":\n\xff\n')
    before = _snapshot(study_dir)

    result = CliRunner().invoke(app, ["validate", "-s", str(study_dir)])

    assert result.exit_code == 1, result.output
    assert result.output.count("unreadable_line") == 2
    assert "records.jsonl line 1" in result.output
    assert "records.jsonl line 2" in result.output
    assert _snapshot(study_dir) == before


def test_text_validation_accepts_absent_optional_ledgers(study_dir: Path) -> None:
    before = _snapshot(study_dir)

    result = CliRunner().invoke(app, ["validate", "-s", str(study_dir)])

    assert result.exit_code == 0, result.output
    assert "recorded 0" in result.output
    assert _snapshot(study_dir) == before
