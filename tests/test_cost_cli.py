from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, assert_never

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.plan import generate_plan
from mblab.records import build_record
from mblab.schema import ApiReported
from mblab.study import parse_definition, save_plan, template_text, write_jsonl

from .conftest import FIXED_NOW


@pytest.fixture
def priced_study(tmp_path: Path) -> tuple[Path, Path]:
    study = tmp_path / "api-study"
    study.mkdir()
    template = template_text("openai-reasoning-effort")
    (study / "experiment.yaml").write_text(template, encoding="utf-8")
    definition = parse_definition(template)
    plan = generate_plan(definition, now=FIXED_NOW)
    save_plan(plan, study / "plan.json")
    usage = ApiReported(
        model="example-model",
        service_tier="default",
        input_tokens=1000,
        cached_input_tokens=200,
        output_tokens=100,
        reasoning_tokens=60,
    )
    records = [
        build_record(
            run,
            definition,
            plan,
            client_version="test",
            timestamp=FIXED_NOW,
            response_status="completed",
            response_text="private answer",
            data_origin="synthetic",
            api_reported=reported,
        )
        for run, reported in zip(
            plan.runs[:2], [usage, usage.model_copy(update={"service_tier": "other"})], strict=True
        )
    ]
    write_jsonl(study / "records.jsonl", records)
    rates = tmp_path / "rates.json"
    rates.write_text(
        json.dumps(
            {
                "currency": "USD",
                "rates": [
                    {
                        "model": "example-model",
                        "service_tier": "default",
                        "input_per_million": "2",
                        "cached_input_per_million": "0.5",
                        "output_per_million": "6",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return study, rates


def test_cost_json_is_read_only_and_records_coverage(priced_study: tuple[Path, Path]):
    study, rates = priced_study

    def inputs():
        return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in [*study.iterdir(), rates]}

    before = inputs()
    result = CliRunner().invoke(app, ["cost", "-s", str(study), "--rates", str(rates), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["currency"] == "USD" and report["synthetic_data"]
    assert report["rate_card_sha256"] == hashlib.sha256(rates.read_bytes()).hexdigest()
    assert report["total"] == {
        "recorded_runs": 2,
        "priced_runs": 1,
        "estimated_usd": "0.0023",
        "unpriced_reasons": {"unknown_rate": 1},
    }
    assert "private answer" not in result.output
    assert inputs() == before


def test_cost_table_discloses_partial_coverage(priced_study: tuple[Path, Path]):
    study, rates = priced_study
    result = CliRunner().invoke(app, ["cost", "--rates", str(rates), "-s", str(study)])
    assert result.exit_code == 0, result.output
    assert "0.0023" in result.output and "1/2" in result.output
    assert "SYNTHETIC DEMO DATA" in result.output
    assert "no matching model and service tier rate" in result.output


def test_cost_errors_are_actionable(priced_study: tuple[Path, Path], study_dir: Path):
    study, rates = priced_study
    runner = CliRunner()
    invalid_method = runner.invoke(app, ["cost", "--rates", str(rates), "-s", str(study_dir)])
    assert invalid_method.exit_code == 2 and "official_api" in invalid_method.output
    rates.write_text("{", encoding="utf-8")
    invalid_rates = runner.invoke(app, ["cost", "--rates", str(rates), "-s", str(study)])
    assert invalid_rates.exit_code == 2 and "error" in invalid_rates.output.lower()


@pytest.mark.parametrize("corruption", ["missing_run", "snapshot_hash", "duplicate_slot"])
def test_cost_rejects_corrupt_registration(
    priced_study: tuple[Path, Path],
    corruption: Literal["missing_run", "snapshot_hash", "duplicate_slot"],
) -> None:
    # Given: a parseable plan no longer describes its original registration.
    study, rates = priced_study
    path = study / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    match corruption:
        case "missing_run":
            plan["runs"].pop(0)
            for sequence, run in enumerate(plan["runs"], start=1):
                run["sequence"] = sequence
        case "snapshot_hash":
            plan["definition_snapshot"]["title"] = "Edited registration"
        case "duplicate_slot":
            first = plan["runs"][0]
            second = plan["runs"][1]
            plan["runs"][0] = {**second, "run_id": first["run_id"], "sequence": first["sequence"]}
        case unreachable:
            assert_never(unreachable)
    path.write_text(json.dumps(plan), encoding="utf-8")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in [*study.iterdir(), rates]}

    # When: cost attempts to place recorded usage using that plan.
    result = CliRunner().invoke(app, ["cost", "-s", str(study), "--rates", str(rates), "--json"])

    # Then: the CLI refuses an estimate and leaves the inputs untouched.
    assert result.exit_code == 2, result.output
    assert "restore the original plan" in result.output
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before} == before


@pytest.mark.parametrize("edit", ["prompt", "removed_task", "renamed_task"])
def test_cost_preserves_usage_after_working_definition_edits(
    priced_study: tuple[Path, Path],
    edit: Literal["prompt", "removed_task", "renamed_task"],
) -> None:
    # Given: the current task changes without altering registered historical usage.
    study, rates = priced_study
    record = json.loads((study / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    path = study / "experiment.yaml"
    definition = yaml.safe_load(path.read_text(encoding="utf-8"))
    definition["title"] = "Working revision"
    task = next(task for task in definition["tasks"] if task["id"] == record["task_id"])
    match edit:
        case "prompt":
            task["prompt"] = "Revised task wording"
        case "removed_task":
            definition["tasks"].remove(task)
        case "renamed_task":
            task["id"] = "renamed-task"
        case unreachable:
            assert_never(unreachable)
    path.write_text(yaml.safe_dump(definition), encoding="utf-8")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in [*study.iterdir(), rates]}

    # When: cost uses the intact registration with the revised working definition.
    result = CliRunner().invoke(app, ["cost", "-s", str(study), "--rates", str(rates), "--json"])

    # Then: the original recorded usage remains priced.
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["total"] == {
        "recorded_runs": 2,
        "priced_runs": 1,
        "estimated_usd": "0.0023",
        "unpriced_reasons": {"unknown_rate": 1},
    }
    assert json.loads(result.output)["unplaced_records"] == 0
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before} == before
