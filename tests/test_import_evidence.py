from __future__ import annotations

import csv
import json

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import import_file
from mblab.study import Study, write_jsonl

from .conftest import make_record, write_records


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("options", [[], ["--replace"], ["--dry-run", "--literal-entry-text"]])
def test_scored_export_cannot_replace_source_observations(
    study_dir, definition, plan, tmp_path, options
):
    record = make_record(definition, plan, "A:T1:r1", recorded_by="reviewer")
    write_records(study_dir, [record])
    before = (study_dir / "records.jsonl").read_bytes()
    path = tmp_path / "renamed.csv"
    runner = CliRunner()
    assert runner.invoke(app, ["export", "-s", str(study_dir), "--out", str(path)]).exit_code == 0

    result = runner.invoke(app, ["import", str(path), "-s", str(study_dir), *options])
    assert result.exit_code == 2, result.output
    assert "scored" in result.output and "records.jsonl" in result.output
    assert (study_dir / "records.jsonl").read_bytes() == before
    assert not (study_dir / "records.jsonl.bak").exists()


@pytest.mark.parametrize("field", ["platform", "execution_method", "experiment_version", "block"])
def test_csv_checks_supplied_identity_and_keeps_custom_columns(study_dir, plan, tmp_path, field):
    run = plan.runs[0]
    row = {
        "run_id": run.run_id,
        "timestamp": "2026-11-20T10:00:00+09:00",
        "client_version": "1.0",
        "response_text": "recorded response",
        "outcome": "observer's own column",
        field: str(getattr(run, field)),
    }
    study = Study.load(study_dir)
    path = tmp_path / "manual.csv"
    _write_csv(path, [row])
    assert len(import_file(study, path).records) == 1

    row[field] = "private conflicting value"
    _write_csv(path, [row])
    result = import_file(study, path)
    assert not result.records and field in result.errors[0]
    assert "private conflicting value" not in result.errors[0]


@pytest.mark.parametrize("suffix", [".csv", ".json", ".jsonl", ".ndjson"])
@pytest.mark.parametrize("key", ["undeclared", "memory"])
def test_invalid_confounder_stops_the_entire_import(
    study_dir, definition, plan, tmp_path, suffix, key
):
    first, second = [make_record(definition, plan, run.run_id) for run in plan.runs[:2]]
    write_records(study_dir, [first])
    before = (study_dir / "records.jsonl").read_bytes()
    first.response_text = "proposed replacement"
    second.confounders = {key: "private invalid value"}
    path = tmp_path / f"import{suffix}"
    if suffix == ".csv":
        _write_csv(
            path,
            [
                {
                    "run_id": record.run_id,
                    "timestamp": record.timestamp.isoformat(),
                    "client_version": record.client_version,
                    "response_text": record.response_text,
                    f"confounder.{key}": record.confounders.get(key, ""),
                }
                for record in (first, second)
            ],
        )
    elif suffix == ".json":
        path.write_text(json.dumps([r.model_dump(mode="json") for r in (first, second)]))
    else:
        write_jsonl(path, [first, second])

    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir), "--replace"])
    assert result.exit_code == 2, result.output
    assert ("row 3" if suffix == ".csv" else "item 2") in result.output
    assert "confounder" in result.output and "private invalid value" not in result.output
    assert (study_dir / "records.jsonl").read_bytes() == before
    assert not (study_dir / "records.jsonl.bak").exists()
