from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import JsonValue
from typer.testing import CliRunner

from mblab.api_runner import held_runs, next_to_send
from mblab.cli import app
from mblab.plan import generate_plan
from mblab.schema import ApiReported
from mblab.study import Study, parse_definition, save_plan, template_text

from .conftest import FIXED_NOW, make_record, write_records


@pytest.fixture
def held_study(tmp_path: Path) -> Path:
    root = tmp_path / "synthetic-api"
    root.mkdir()
    definition = parse_definition(template_text("openai-reasoning-effort"))
    (root / "experiment.yaml").write_text(template_text("openai-reasoning-effort"))
    save_plan(generate_plan(definition, now=FIXED_NOW), root / "plan.json")
    return root


@pytest.mark.parametrize("recorded", [False, True])
def test_unknown_held_usage_is_reported_without_zero_totals(
    held_study: Path, recorded: bool
) -> None:
    # Given an API attempt with missing usage, with or without another recorded response.
    study = Study.load(held_study)
    plan = study.require_plan()
    (held_study / "api-unrecorded.jsonl").write_text(
        json.dumps({"run_id": plan.runs[0].run_id, "response_id": "held-private-id"}) + "\n"
    )
    if recorded:
        write_records(
            held_study,
            [
                make_record(
                    study.definition,
                    plan,
                    plan.runs[1].run_id,
                    latency_method="client_timer",
                    data_origin="synthetic",
                    api_reported=ApiReported(status="completed"),
                )
            ],
        )
    output = held_study / "report.md"

    # When the normal report command renders the study.
    result = CliRunner().invoke(app, ["report", "-s", str(held_study), "--out", str(output)])

    # Then unknown usage is visible even if no records were saved.
    assert result.exit_code == 0, result.output
    text = output.read_text()
    assert "1 attempt(s) for follow-up" in text
    assert "input unknown (0/1 attempts with valid counts)" in text
    assert "output unknown (0/1 attempts with valid counts)" in text
    assert "held-private-id" not in text


@pytest.mark.parametrize("bad_count", ["120", True, -2, 1.5, [], {}])
def test_invalid_held_counts_do_not_crash_or_change_retry_prevention(
    held_study: Path, bad_count: JsonValue
) -> None:
    # Given two held attempts with partial usage, including a readable invalid count.
    study = Study.load(held_study)
    runs = study.require_plan().runs
    write_records(
        held_study,
        [
            make_record(
                study.definition,
                study.require_plan(),
                runs[2].run_id,
                latency_method="client_timer",
                api_reported=ApiReported(status="completed"),
            )
        ],
    )
    rows = [
        {"run_id": runs[0].run_id, "input_tokens": bad_count, "output_tokens": 0},
        {"run_id": runs[1].run_id, "input_tokens": 12, "output_tokens": None},
    ]
    (held_study / "api-unrecorded.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    output = held_study / "report.md"

    # When the report summarizes readable held attempts.
    result = CliRunner().invoke(app, ["report", "-s", str(held_study), "--out", str(output)])

    # Then only valid counts contribute and both attempts remain held.
    assert result.exit_code == 0, result.output
    text = output.read_text()
    assert "input 12 tokens (1/2 attempts with valid counts)" in text
    assert "output 0 tokens (1/2 attempts with valid counts)" in text
    loaded = Study.load(held_study)
    held = held_runs(loaded)
    assert held.run_ids == frozenset(run.run_id for run in runs[:2])
    assert next_to_send(loaded, held) == runs[3]


def test_registered_api_attempts_stay_visible_after_working_method_changes(held_study):
    study = Study.load(held_study)
    attempt = {"run_id": study.plan.runs[0].run_id, "input_tokens": 15, "response_id": "private-id"}
    (held_study / "api-unrecorded.jsonl").write_text(json.dumps(attempt) + "\n")
    (held_study / "experiment.yaml").write_text(template_text())
    output = held_study / "analysis.json"
    args = ["-s", str(held_study)]
    runner = CliRunner()
    result = runner.invoke(app, ["analyze", *args, "--json", str(output)])
    assert result.exit_code == 0, result.output
    environment = json.loads(output.read_bytes())["environment"]
    assert environment["execution_method"] == "official_api"
    assert environment["api_unrecorded"] == [{"input_tokens": 15, "output_tokens": None}]
    path = held_study / "report.md"
    result = runner.invoke(app, ["report", *args, "--out", str(path)])
    assert result.exit_code == 0, result.output
    report = path.read_text()
    assert "api-unrecorded.jsonl SHA-256" in report and "input 15 tokens" in report
    assert "private-id" not in report and "private-id" not in output.read_text()


def test_analysis_json_limits_held_entries_to_valid_token_counts(held_study: Path) -> None:
    rows = [
        {
            "run_id": "unplanned-one",
            "response_id": "private-response-id",
            "status": "private-status",
            "reason": "private error text",
            "detail": {"extra": "private extra field"},
            "input_tokens": 0,
            "output_tokens": 2**53 + 1,
        },
        {"run_id": "unplanned-two", "input_tokens": "private invalid count", "output_tokens": True},
    ]
    ledger = held_study / "api-unrecorded.jsonl"
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    original = ledger.read_bytes()
    output = held_study / "analysis.json"

    result = CliRunner().invoke(app, ["analyze", "-s", str(held_study), "--json", str(output)])

    assert result.exit_code == 0, result.output
    payload = json.loads(output.read_bytes())
    assert payload["environment"]["api_unrecorded"] == [
        {"input_tokens": 0, "output_tokens": 2**53 + 1},
        {"input_tokens": None, "output_tokens": None},
    ]
    assert "private" not in json.dumps(payload)
    assert ledger.read_bytes() == original
