"""Comparison tables keep complete labels, observation times and denominators."""

from __future__ import annotations

from datetime import UTC, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.plan import generate_plan
from mblab.study import parse_definition, save_plan, template_text

from .conftest import FIXED_NOW, make_record, write_records

CONDITION = "A" * 59 + "-last"
VERSIONS = ("1.2026.120103-1", "1.2026.120103-2")


def _collection(root: Path, *, api: bool = False, day: int = 0) -> str:
    root.mkdir()
    definition = parse_definition(
        template_text("openai-reasoning-effort") if api else template_text()
    )
    definition.demo = True
    definition.conditions[0].id = CONDITION
    plan = generate_plan(definition, now=FIXED_NOW)
    (root / "experiment.yaml").write_text(definition.model_dump_json(), encoding="utf-8")
    save_plan(plan, root / "plan.json")
    records = []
    for index, version in enumerate(VERSIONS, 1):
        extra = {}
        if api:
            extra.update(latency_method="client_timer", api_reported={"model": "m"}, confounders={})
        if index == 2:
            extra["response_text"] = "ANSWER: 777"
        records.append(
            make_record(
                definition,
                plan,
                f"{CONDITION}:T1:r{index}",
                timestamp=FIXED_NOW + timedelta(days=day, microseconds=index),
                client_version=version,
                data_origin="synthetic",
                **extra,
            )
        )
    write_records(root, records)
    return str(root)


def _tables(command: list[str], width: int) -> list[list[str]]:
    result = CliRunner().invoke(app, command, env={"COLUMNS": str(width), "NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    assert "…" not in result.output
    # Join wrapped cells vertically. Rich can split the same value at different widths.
    tables = []
    for table in result.output.split("┏")[1:]:
        rows = [line.split("│")[1:-1] for line in table.splitlines() if line.startswith("│")]
        tables.append(["".join("".join(cells).split()) for cells in zip(*rows, strict=True)])
    return tables


@pytest.mark.parametrize(
    "command", ["trend", "api-trend", "compare", "replications", "change-point"]
)
def test_unreadable_input_identifies_the_group_without_publishing_local_details(tmp_path, command):
    bad = tmp_path / "private-directory"
    bad.mkdir()
    (bad / "experiment.yaml").write_text("private-field: private-value\n", encoding="utf-8")
    if command in ("compare", "replications"):
        args = [_collection(tmp_path / "good"), str(bad)]
        label = "Right study" if command == "compare" else "Study 2"
    else:
        args = ["-s", str(bad)]
        if command == "change-point":
            args += ["--condition", "A"]
        label = "Study"
    result = CliRunner().invoke(app, [command, *args, "--json"])
    assert result.exit_code == 2
    assert "private-" not in result.output and str(tmp_path) not in result.output
    assert f"{label} could not be loaded" in result.output and "mblab validate" in result.output


@pytest.mark.parametrize("width", [40, 80])
def test_trend_identifies_distinct_version_windows_and_rates(tmp_path, width):
    windows, rates = _tables(["trend", "-s", _collection(tmp_path / "ui")], width)
    for i, label in enumerate(VERSIONS, 1):
        assert label in windows[0] and label in rates[0]
        sent = (FIXED_NOW + timedelta(microseconds=i)).astimezone(UTC).isoformat()
        assert sent in windows[1] and sent in windows[2]
    assert rates[1] == CONDITION * 2
    assert rates[3] == rates[4] == "1/1(100%)0/1(0%)"


@pytest.mark.parametrize("command", ["compare", "replications", "api-trend"])
@pytest.mark.parametrize("width", [40, 80])
def test_comparison_tables_keep_long_conditions_and_counts(tmp_path, command, width):
    if command == "api-trend":
        args = ["-s", _collection(tmp_path / "api", api=True)]
        accuracy_column = 2
    else:
        args = [_collection(tmp_path / "one"), _collection(tmp_path / "two", day=1)]
        accuracy_column = 3
    detail, *summaries = _tables([command, *args], width)
    assert detail[0].startswith(CONDITION)
    assert detail[accuracy_column].startswith("1/2(50%)")
    assert detail[accuracy_column + 1].startswith("1/2(50%)")
    if command == "replications":
        assert summaries[0][0].startswith(CONDITION)
        assert summaries[0][3].startswith("50%")
