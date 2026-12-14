"""Stored timestamps and JSON imports must describe the original instant exactly."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mblab.benchmark import RUNS_FILE, BenchmarkRun
from mblab.cli import app
from mblab.schema import ManualGrade, RunPlan, RunRecord
from mblab.study import StudyError, load_plan, read_jsonl

from .conftest import FIXED_NOW, make_record
from .test_benchmark import BENCH


@pytest.fixture
def inputs(definition, plan):
    record = make_record(definition, plan, plan.runs[0].run_id).model_dump(mode="json")
    grade = ManualGrade(
        run_id=record["run_id"],
        points=1,
        max_points=2,
        grader_id="g",
        blind=True,
        graded_at=FIXED_NOW,
    )
    return {
        RunRecord: record,
        RunPlan: plan.model_dump(mode="json"),
        ManualGrade: grade.model_dump(mode="json"),
        BenchmarkRun: json.loads((BENCH / RUNS_FILE).read_bytes().splitlines()[0]),
    }


FIELDS = [
    (RunRecord, "timestamp"),
    (RunRecord, "recorded_at"),
    (RunPlan, "generated_at"),
    (ManualGrade, "graded_at"),
    (BenchmarkRun, "timestamp"),
]


@pytest.mark.parametrize("model,field", FIELDS)
def test_stored_timestamps_do_not_infer_epochs_or_round_text(tmp_path, inputs, model, field):
    data = inputs[model]
    values = [
        1735689600,
        0.0000001,
        "1735689600.0000001",
        "20250301",
        "2026-01-01T00:00:00.1234567Z",
        "2026-01-01T00:00:00+09:60",
        "2026-01-01T12:30.5Z",
    ]
    lines = [json.dumps({**data, field: value}) for value in values]
    if model is RunPlan:
        path = tmp_path / "plan.json"
        for line in lines:
            path.write_text(line, encoding="utf-8")
            with pytest.raises(StudyError, match=field):
                load_plan(path)
    else:
        path = tmp_path / "rows.jsonl"
        path.write_text("\n".join([*lines, json.dumps(data)]), encoding="utf-8")
        rows, errors = read_jsonl(path, model)
        assert len(rows) == 1
        assert [error.line for error in errors] == list(range(1, len(values) + 1))
        assert all(field in error.message for error in errors)


@pytest.mark.parametrize("model,field", FIELDS)
def test_stored_times_preserve_offset_seconds_and_exact_fractions(inputs, model, field):
    data = inputs[model]
    stamp = datetime(2026, 1, 1, 0, 0, 0, 123456, timezone(timedelta(seconds=30.5)))
    external = {**data, field: "2026-01-01T00:00:00.123456000+00:00:30.5"}
    parsed = model.model_validate_json(json.dumps(external))
    assert getattr(parsed, field) == stamp.astimezone(UTC)
    assert json.loads(parsed.model_dump_json())[field] == "2025-12-31T23:59:29.623456Z"
    native = model.model_validate({**data, field: stamp})
    assert native.model_dump_json() == parsed.model_dump_json()


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("field", ["timestamp", "recorded_at"])
@pytest.mark.parametrize("value", [1735689600, "20250301", "1735689600.0000001"])
def test_external_epochs_stop_the_whole_import(study_dir, definition, plan, suffix, field, value):
    rows = [
        make_record(definition, plan, run.run_id).model_dump(mode="json") for run in plan.runs[:2]
    ]
    rows[1][field] = value
    path = study_dir / f"input.{suffix}"
    text = json.dumps(rows) if suffix == "json" else "\n".join(map(json.dumps, rows))
    path.write_text(text, encoding="utf-8")
    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir)])
    assert result.exit_code == 2 and field in result.output
    assert not (study_dir / "records.jsonl").exists()


@pytest.mark.parametrize("value", [1735689600, "1735689600", "2026-01-01T00:00:00.0000001Z"])
def test_benchmark_recording_date_cannot_be_derived_from_an_instant(inputs, value):
    data = {**inputs[BenchmarkRun], "recorded_on": value}
    with pytest.raises(ValidationError, match="recorded_on"):
        BenchmarkRun.model_validate_json(json.dumps(data))
