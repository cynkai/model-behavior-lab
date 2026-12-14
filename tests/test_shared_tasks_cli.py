"""Optional coverage-matched displays keep the original study summaries."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from typer.testing import CliRunner

from mblab import cli
from mblab.plan import generate_plan
from mblab.study import save_plan

from .conftest import FIXED_NOW, make_record, write_records


@pytest.fixture
def studies(tmp_path, definition):
    definition.demo = True
    plan = generate_plan(definition, now=FIXED_NOW)
    roots = []
    for index, trials in enumerate(
        [
            [("T1:r1", "ok"), ("T1:r2", "ok"), ("T2:r1", "wrong"), ("T3:r1", "refused")],
            [("T1:r1", "ok"), ("T2:r1", "ok"), ("T3:r1", "ok")],
            [("T1:r1", "ok"), ("T3:r1", "refused")],
        ]
    ):
        root = tmp_path / f"private-{index}"
        root.mkdir()
        roots.append(str(root))
        (root / "experiment.yaml").write_text(definition.model_dump_json(), encoding="utf-8")
        save_plan(plan, root / "plan.json")
        records = []
        for trial, outcome in trials:
            fields = {} if outcome == "ok" else {"response_text": "Private example response"}
            if outcome == "refused":
                fields["response_status"] = "refused"
            records.append(
                make_record(
                    definition,
                    plan,
                    f"A:{trial}",
                    data_origin="synthetic",
                    timestamp=FIXED_NOW + timedelta(days=index, minutes=len(records)),
                    **fields,
                )
            )
        write_records(root, records)
    return roots


def _invoke(args, width=120):
    result = CliRunner().invoke(cli.app, args, env={"COLUMNS": str(width), "NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    assert "Private example response" not in result.output
    assert "private-" not in result.output
    return result.output


@pytest.mark.parametrize("command, n", [("compare", 2), ("replications", 3)])
def test_shared_tasks_is_additive_and_read_only(tmp_path, studies, command, n):
    def snapshot():
        return {
            p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()
        }

    before = snapshot()
    args = [command, *studies[:n]]
    default = json.loads(_invoke([*args, "--json"]))
    extended = json.loads(_invoke([*args, "--shared-tasks", "--json"]))
    summaries = [row.pop("shared_tasks") for row in extended["conditions"]]
    assert extended == default
    a, b = summaries[:2]
    expected = ["T1", "T2"] if n == 2 else ["T1"]
    assert a["accuracy"]["task_ids"] == expected
    assert a["success_rate"]["task_ids"] == [*expected, "T3"]
    assert a["accuracy"]["studies"][0] == {
        "study_index": 1,
        "eligible_runs": 3 if n == 2 else 2,
        "rate": 0.5 if n == 2 else 1,
        "correct_by_task": {"T1": 2, "T2": 0} if n == 2 else {"T1": 2},
        "eligible_by_task": {"T1": 2, "T2": 1} if n == 2 else {"T1": 2},
    }
    assert b["accuracy"]["task_ids"] == []
    assert all(
        row["eligible_runs"] == 0 and row["rate"] is None for row in b["accuracy"]["studies"]
    )

    raw = _invoke(args)
    assert "Rates on shared tasks" not in raw
    output = _invoke([*args, "--shared-tasks"])
    assert output.startswith(raw)
    assert "2/3 (67%)" in raw
    assert snapshot() == before


@pytest.mark.parametrize("command, n", [("compare", 2), ("replications", 3)])
@pytest.mark.parametrize("width, success", [(40, "Success"), (56, "Task success")])
def test_shared_tasks_table_fits_a_narrow_terminal(studies, command, n, width, success):
    output = _invoke([command, "--shared-tasks", *studies[:n]], width=width)
    table = output.split("Rates on shared tasks", 1)[1]
    notes = " ".join(table.split())
    assert "equal weight" in notes and "no shared tasks" in notes
    assert "…" not in table
    rows = [" ".join(line.replace("│", " ").split()) for line in table.splitlines()]
    if n == 2:
        assert "A Left Accuracy 2/6 3 50%" in rows
        assert f"A Left {success} 3/6 4 33%" in rows
        assert "B Right Accuracy 0/6 0 —" in rows
    else:
        assert "A 1 Accuracy 1/6 2 100%" in rows
        assert f"A 3 {success} 2/6 2 50%" in rows
        assert "B 2 Accuracy 0/6 0 —" in rows


@pytest.mark.parametrize("width", [40, 80])
def test_shared_tasks_table_preserves_long_ids_counts_and_rates(
    studies, width, monkeypatch, capsys
):
    result = json.loads(_invoke(["compare", *studies[:2], "--shared-tasks", "--json"]))
    result["total_tasks"] = 120
    condition = result["conditions"][0]
    condition["condition_id"] = "A" * 59 + "-last"
    accuracy = condition["shared_tasks"]["accuracy"]
    accuracy["task_ids"] = [f"T{i}" for i in range(120)]
    accuracy["studies"][0].update(eligible_runs=20001, rate=20000 / 20001)
    monkeypatch.setattr(cli, "console", cli.Console(width=width, highlight=False, soft_wrap=True))
    cli._print_shared_tasks(result)
    output = capsys.readouterr().out
    assert "…" not in output
    # Reassemble wrapped cells so the test is independent of the chosen column widths.
    rows = [line.split("│")[1:-1] for line in output.splitlines() if line.startswith("│")]
    columns = ["".join(cell.strip() for cell in cells) for cells in zip(*rows, strict=True)]
    assert columns[0].startswith(condition["condition_id"])
    assert columns[3].startswith("120/120")
    assert columns[4].startswith("20001")
    assert columns[5].startswith(">99.99%")
