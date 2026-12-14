"""Check timing tokens before an import or stored observation can round them."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from pydantic import ValidationError

from mblab.benchmark import RUNS_FILE, BenchmarkRun
from mblab.exchange import import_file
from mblab.schema import RunRecord
from mblab.study import Study, read_jsonl

from .conftest import make_record
from .test_benchmark import BENCH


def _record(study, field, token):
    record = make_record(
        study.definition,
        study.plan,
        study.plan.runs[0].run_id,
        thinking_indicator="shown",
        thinking_text="Thought for 5s",
        thinking_seconds=5.0,
    )
    values = record.model_dump(mode="json")
    values[field] = "REPLACE_TOKEN"
    return json.dumps(values).replace('"REPLACE_TOKEN"', token)


@pytest.mark.parametrize("field", ["latency_seconds", "thinking_seconds"])
@pytest.mark.parametrize(
    "token",
    ["true", "false", "1e-400", "-1e-400", "0.99999999999999999", '"1e-400"', "9007199254740993"],
)
def test_lossy_seconds_rejected_on_import_and_isolated_on_disk(study_dir, field, token):
    study = Study.load(study_dir)
    bad = _record(study, field, token)
    good = _record(study, field, "0.1000")
    for filename, content in (("array.json", f"[{bad}]"), ("line.jsonl", bad)):
        path = study_dir / filename
        path.write_text(content, encoding="utf-8")
        result = import_file(study, path)
        assert not result.records
        assert len(result.errors) == 1 and field in result.errors[0]

    path = study_dir / "records.jsonl"
    path.write_text(f"{bad}\n{good}\n", encoding="utf-8")
    records, errors = read_jsonl(path, RunRecord)
    assert len(errors) == 1 and errors[0].line == 1 and field in errors[0].message
    assert len(records) == 1 and getattr(records[0], field) == 0.1


@pytest.mark.parametrize("token", ['"0.125"', "0.1000", "5e-324", "9007199254740992", "-0.0"])
def test_exact_measurements_survive_import_and_reload(study_dir, token):
    study = Study.load(study_dir)
    path = study_dir / "entries.jsonl"
    path.write_text(_record(study, "latency_seconds", token), encoding="utf-8")
    result = import_file(study, path)
    assert not result.errors
    records, errors = read_jsonl(path, RunRecord)
    assert not errors and records == result.records
    assert records[0].latency_seconds == float(json.loads(token))


def test_decimal_is_never_imported_as_text(study_dir):
    study = Study.load(study_dir)
    path = study_dir / "records.json"
    path.write_text("[" + _record(study, "notes", "1.23") + "]", encoding="utf-8")
    result = import_file(study, path)
    assert not result.records and "notes" in result.errors[0]


def test_python_decimal_measurements_must_also_round_trip(definition, plan):
    run_id = plan.runs[0].run_id
    record = make_record(definition, plan, run_id, latency_seconds=Decimal("0.100"))
    assert record.latency_seconds == 0.1
    with pytest.raises(ValidationError, match="without rounding"):
        make_record(definition, plan, run_id, latency_seconds=Decimal("0.099999999999999999"))


def test_benchmark_timing_uses_the_same_precision_check(tmp_path):
    values = json.loads((BENCH / RUNS_FILE).read_text(encoding="utf-8").splitlines()[0])
    values.update(latency_seconds="REPLACE_TOKEN", latency_method="manual_stopwatch")
    path = tmp_path / RUNS_FILE
    path.write_text(
        "".join(
            json.dumps(values).replace('"REPLACE_TOKEN"', t) + "\n"
            for t in ("true", "1e-400", "0.100")
        ),
        encoding="utf-8",
    )
    runs, errors = read_jsonl(path, BenchmarkRun)
    assert [e.line for e in errors] == [1, 2]
    assert len(runs) == 1 and runs[0].latency_seconds == 0.1
