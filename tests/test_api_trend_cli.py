from __future__ import annotations

import json
import sys
from pathlib import Path

from typer.testing import CliRunner

from mblab.cli import app
from mblab.records import build_record
from mblab.study import Study, write_jsonl

from .conftest import FIXED_NOW


def test_api_trend_cli_summarizes_stored_responses_offline(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    runner = CliRunner()
    init = runner.invoke(app, ["init", str(tmp_path), "--template", "openai-reasoning-effort"])
    assert init.exit_code == 0, init.output
    assert runner.invoke(app, ["plan", "-s", str(tmp_path)]).exit_code == 0
    command = ["api-trend", "-s", str(tmp_path)]
    empty = runner.invoke(app, command)
    assert empty.exit_code == 0 and "No included API observations" in empty.output
    study = Study.load(tmp_path)
    plan = study.require_plan()
    run = plan.runs[0]
    record = build_record(
        run,
        study.definition,
        plan,
        client_version="sdk-qa",
        timestamp=FIXED_NOW,
        response_status="refused",
        response_text="PRIVATE RESPONSE",
        api_reported={"model": "[green]id[/]", "response_id": "PRIVATE-ID"},
    )
    write_jsonl(study.records_path, [record])
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
    for suffix in ([], ["--json"]):
        result = runner.invoke(app, command + suffix, env={"COLUMNS": "180", "NO_COLOR": "1"})
        assert result.exit_code == 0, result.output
        assert "[green]id[/]" in result.output and "PRIVATE" not in result.output
        if suffix:
            cohort = json.loads(result.output)["models"][0]
            row = next(r for r in cohort["conditions"] if r["condition_id"] == run.condition_id)
            assert row["accuracy"] is None and row["success_rate"] == 0
            assert row["missing_echoed_effort"] == 1
        else:
            assert "0/1 (0%)" in result.output and "unreported (1)" in result.output
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}


def test_api_trend_cli_rejects_ui_study(study_dir: Path):
    result = CliRunner().invoke(app, ["api-trend", "-s", str(study_dir), "--json"])
    assert result.exit_code == 2 and "official_api" in result.output
