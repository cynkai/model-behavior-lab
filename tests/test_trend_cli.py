from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

from typer.testing import CliRunner

from mblab.cli import app
from mblab.study import Study

from .conftest import FIXED_NOW, make_record, write_records


def test_trend_cli_shows_windows_and_read_only_counts(study_dir: Path) -> None:
    study = Study.load(study_dir)
    plan = study.require_plan()
    write_records(
        study_dir,
        [
            make_record(
                study.definition, plan, "A:T1:r1", timestamp=FIXED_NOW, client_version="v1"
            ),
            make_record(
                study.definition,
                plan,
                "A:T1:r2",
                timestamp=FIXED_NOW,
                client_version="v2",
                response_status="refused",
                response_text="Private refusal",
            ),
            make_record(
                study.definition,
                plan,
                "A:T2:r1",
                timestamp=FIXED_NOW + timedelta(minutes=1),
                client_version=" unknown ",
                response_text="Private format failure",
            ),
        ],
    )
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in study_dir.iterdir()}
    runner = CliRunner()
    command = ["trend", "-s", str(study_dir)]
    raw = runner.invoke(app, [*command, "--json"])
    assert raw.exit_code == 0, raw.output
    data = json.loads(raw.output)
    assert data["overlapping_versions"] == [["v1", "v2"]]
    assert [v["client_version"] for v in data["versions"]] == ["v1", "v2", None]
    assert data["versions"][0]["conditions"][0]["accuracy"] == 1
    assert data["versions"][1]["conditions"][0]["accuracy"] is None
    assert data["versions"][1]["conditions"][0]["success_rate"] == 0
    assert "Private" not in raw.output

    table = runner.invoke(app, command)
    assert table.exit_code == 0, table.output
    assert 'Observation windows overlap for "v1" and "v2"' in table.output
    assert "Unknown" in table.output and "0/1 (0%)" in table.output
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in study_dir.iterdir()}
    assert after == before


def test_trend_uses_short_empty_state_and_preserves_plan(study_dir: Path) -> None:
    result = CliRunner().invoke(app, ["trend", "-s", str(study_dir)])
    assert result.exit_code == 0, result.output
    assert "0/72 runs recorded" in result.output
    assert "No included observations" in result.output
