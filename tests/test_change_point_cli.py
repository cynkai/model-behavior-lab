from __future__ import annotations

import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.plan import generate_plan
from mblab.schema import ExperimentDefinition
from mblab.study import Study, save_plan, template_text

from .conftest import FIXED_NOW, make_record, write_records


@pytest.fixture
def ordered_study(tmp_path: Path) -> Path:
    data = yaml.safe_load(template_text())
    data["repetitions"] = 20
    definition = ExperimentDefinition.model_validate(data)
    plan = generate_plan(definition, now=FIXED_NOW)
    root = tmp_path / "PRIVATE-STUDY-PATH"
    root.mkdir()
    (root / "experiment.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    save_plan(plan, root / "plan.json")
    records = [
        make_record(
            definition,
            plan,
            f"A:T1:r{index + 1}",
            timestamp=FIXED_NOW + timedelta(minutes=index),
            response_text="PRIVATE-RESPONSE\nANSWER: " + ("265" if index < 10 else "0"),
            client_version="PRIVATE-CLIENT-VERSION",
            notes="PRIVATE-NOTES",
        )
        for index in range(20)
    ]
    write_records(root, records)
    return root


def test_change_point_json_is_offline_private_and_read_only(ordered_study: Path) -> None:
    # Given a complete scored sample and immutable input files.
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in ordered_study.iterdir()}

    # When the actual command emits its machine-readable result.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mblab",
            "change-point",
            "-s",
            str(ordered_study),
            "--condition",
            "A",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    # Then the output is aggregate JSON, with deterministic scan metadata and no input writes.
    data = json.loads(result.stdout)
    assert data["condition_id"] == "A"
    assert data["min_side"] == 5
    assert data["recorded_runs"] == data["scored_runs"] == 20
    assert data["correct_runs"] == 10
    assert data["candidate_splits"] == 11
    assert data["status"] == "tested"
    assert data["test"]["method"] == "monte_carlo"
    assert data["test"]["permutations"] == 9999
    assert data["test"]["before_correct"] == data["test"]["before_scored"] == 10
    assert data["test"]["after_correct"] == 0
    assert data["test"]["after_scored"] == 10
    assert data["test"]["last_before_utc"] == "2026-11-19T01:09:00+00:00"
    assert data["test"]["first_after_utc"] == "2026-11-19T01:10:00+00:00"
    assert "PRIVATE" not in result.stdout
    assert result.stderr == ""
    assert before == {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in ordered_study.iterdir()
    }


def test_change_point_human_output_preserves_small_p_values(ordered_study: Path) -> None:
    # Given a strong scored change with a Monte Carlo scan.
    command = ["change-point", "-s", str(ordered_study), "--condition", "A"]

    # When the CLI formats the human-readable result.
    result = CliRunner().invoke(app, command, env={"COLUMNS": "200", "NO_COLOR": "1"})

    # Then small probabilities remain visible alongside the tested denominators.
    assert result.exit_code == 0, result.output
    assert "Scan p-value: 0.0001" in result.output
    assert "Before correct/scored: 10/10. After correct/scored: 0/10" in result.output
    assert "Monte Carlo" in result.output and "recalculations: 9999" in result.output
    assert "2026-11-19T01:09:00+00:00" in result.output
    assert "2026-11-19T01:10:00+00:00" in result.output
    assert "PRIVATE" not in result.output


def test_change_point_human_output_reports_exact_scan(ordered_study: Path) -> None:
    # Given two correct outcomes followed by two incorrect outcomes for one task.
    records = Study.load(ordered_study).records
    write_records(ordered_study, records[:2] + records[-2:])

    # When the minimum side permits all three time boundaries.
    result = CliRunner().invoke(
        app,
        ["change-point", "-s", str(ordered_study), "--condition", "A", "--min-side", "1"],
        env={"COLUMNS": "200", "NO_COLOR": "1"},
    )

    # Then the full-scan probability and exact enumeration count are visible.
    assert result.exit_code == 0, result.output
    assert "Scan p-value: 0.333333" in result.output
    assert "Method: exact. Full scan recalculations: 6" in result.output
    assert "Before correct/scored: 2/2. After correct/scored: 0/2" in result.output


@pytest.mark.parametrize("same_timestamp", [True, False])
def test_change_point_degenerate_sample_has_no_test(
    ordered_study: Path, same_timestamp: bool
) -> None:
    # Given either tied timestamps or outcomes without variation.
    records = Study.load(ordered_study).records[:10]
    if same_timestamp:
        records = [record.model_copy(update={"timestamp": FIXED_NOW}) for record in records]
    write_records(ordered_study, records)

    # When the command scans the degenerate sample.
    result = CliRunner().invoke(
        app, ["change-point", "-s", str(ordered_study), "--condition", "A", "--json"]
    )

    # Then no inferential result or candidate interval is invented.
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["status"] == ("no_time_boundary" if same_timestamp else "no_variation")
    assert data["test"] is None


@pytest.mark.parametrize("json_output", [False, True])
def test_change_point_empty_study_has_no_test(study_dir: Path, json_output: bool) -> None:
    # Given a planned study with no records.
    command = ["change-point", "-s", str(study_dir), "--condition", "A"]
    if json_output:
        command.append("--json")

    # When a scan is requested.
    result = CliRunner().invoke(app, command)

    # Then the result states insufficient observations without an invented boundary.
    assert result.exit_code == 0, result.output
    if json_output:
        data = json.loads(result.output)
        assert data["status"] == "insufficient_scored_runs"
        assert data["test"] is None
        assert data["recorded_runs"] == data["scored_runs"] == 0
        assert data["candidate_splits"] == 0
    else:
        assert "0/18 runs recorded" in result.output
        assert "No test: Not enough scored runs" in result.output


@pytest.mark.parametrize(
    "arguments",
    [[], ["--condition", "A", "--min-side", "0"], ["--condition", "A", "--min-side", "-1"]],
)
def test_change_point_rejects_missing_or_invalid_options(
    study_dir: Path, arguments: list[str]
) -> None:
    # Given absent condition or an invalid minimum sample size.
    command = ["change-point", "-s", str(study_dir), *arguments]

    # When CLI option validation runs.
    result = CliRunner().invoke(app, command)

    # Then failure is a clean usage error.
    assert result.exit_code == 2
    assert "Traceback" not in result.output


@pytest.mark.parametrize("broken_file", [None, "experiment.yaml", "records.jsonl"])
def test_change_point_load_errors_hide_paths_and_private_data(
    tmp_path: Path, broken_file: str | None
) -> None:
    # Given a missing or malformed private study.
    root = tmp_path / "PRIVATE-PATH"
    if broken_file is not None:
        root.mkdir()
        (root / "experiment.yaml").write_text(template_text(), encoding="utf-8")
        (root / broken_file).write_text("PRIVATE-CONTENT: [", encoding="utf-8")

    # When the study is loaded through the CLI.
    result = CliRunner().invoke(
        app, ["change-point", "-s", str(root), "--condition", "A", "--json"]
    )

    # Then the public error contains neither file paths nor malformed input values.
    assert result.exit_code == 2
    assert "PRIVATE" not in result.output
    assert str(tmp_path) not in result.output
    assert "Traceback" not in result.output


def test_change_point_unknown_condition_hides_supplied_value(study_dir: Path) -> None:
    # Given an invalid condition identifier containing private text.
    command = ["change-point", "-s", str(study_dir), "--condition", "PRIVATE-CONDITION", "--json"]

    # When the scan validates the condition.
    result = CliRunner().invoke(app, command)

    # Then it fails without echoing private inputs.
    assert result.exit_code == 2
    assert "PRIVATE" not in result.output
    assert "Traceback" not in result.output


def test_marks_imported_synthetic_observations_without_attributing_their_source(
    ordered_study: Path,
):
    study = Study.load(ordered_study)
    study.definition.demo = True
    plan = generate_plan(study.definition, now=FIXED_NOW)
    (ordered_study / "experiment.yaml").write_text(
        yaml.safe_dump(study.definition.model_dump(mode="json")), encoding="utf-8"
    )
    save_plan(plan, study.plan_path)
    for record in study.records:
        record.data_origin = "synthetic"
        record.definition_sha256 = plan.definition_sha256
    write_records(ordered_study, study.records)

    result = CliRunner().invoke(app, ["change-point", "-s", str(ordered_study), "--condition", "A"])

    assert result.exit_code == 0, result.output
    assert "SYNTHETIC DATA" in result.output and "generated by" not in result.output
