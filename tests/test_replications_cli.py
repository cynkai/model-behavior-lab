from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

from typer.testing import CliRunner

from mblab.cli import app

from .conftest import FIXED_NOW, make_record, write_records
from .test_compare_cli import _study


def test_replications_cli_keeps_separate_studies_and_missing_rates(tmp_path: Path) -> None:
    studies = [_study(tmp_path / name, name) for name in ("ios", "web", "android")]
    left, right, _ = studies
    write_records(left.root, [make_record(left.definition, left.require_plan(), "A:T1:r1")])
    write_records(
        right.root,
        [
            make_record(
                right.definition,
                right.require_plan(),
                run_id,
                response_status=status,
                response_text="PRIVATE",
                timestamp=FIXED_NOW + timedelta(days=1),
            )
            for run_id, status in (
                ("A:T1:r1", "completed"),
                ("A:T2:r1", "completed"),
                ("B:T1:r1", "refused"),
            )
        ],
    )

    def snapshot():
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes()) for s in studies for p in s.root.iterdir()
        }

    original = snapshot()
    runner = CliRunner()
    command = ["replications", *(str(s.root) for s in studies)]
    raw = runner.invoke(app, [*command, "--json"])
    assert raw.exit_code == 0, raw.output
    data = json.loads(raw.output)
    assert data["independence_verified"] is False
    assert [s["platform"] for s in data["studies"]] == ["ios", "web", "android"]
    a, b, *_ = data["conditions"]
    assert a["accuracy"] == {
        "min": 0,
        "median": 0.5,
        "max": 1,
        "studies_with_rate": 2,
        "studies_without_rate": 1,
    }
    assert b["accuracy"]["studies_with_rate"] == 0 and b["accuracy"]["median"] is None
    assert b["success_rate"]["median"] == 0 and b["success_rate"]["studies_with_rate"] == 1
    assert str(tmp_path) not in raw.output and "PRIVATE" not in raw.output
    table = runner.invoke(app, command, env={"COLUMNS": "160", "NO_COLOR": "1"})
    assert table.exit_code == 0, table.output
    assert "1/1 (100%)" in table.output and "0/2 (0%)" in table.output
    assert "50%" in table.output and "Independence of collection is unverified" in table.output
    assert original == snapshot()


def test_replications_cli_identifies_unreadable_input_privately(
    study_dir: Path, tmp_path: Path
) -> None:
    missing = tmp_path / "private-directory"
    result = CliRunner().invoke(app, ["replications", str(study_dir), str(missing), "--json"])
    assert result.exit_code == 2
    assert "Study 2 could not be loaded" in result.output
    assert "private-directory" not in result.output
