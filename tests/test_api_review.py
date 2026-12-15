"""Review registered attempts without exposing untrusted log entries or pricing them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from mblab.analysis import analyze
from mblab.api_review import summarize_api_attempts
from mblab.plan import generate_plan
from mblab.study import (
    UNRECORDED_FILE,
    Study,
    StudyError,
    dump_json,
    parse_definition,
    template_text,
)

from .conftest import FIXED_NOW
from .test_api_evidence_privacy import write_study
from .test_api_response_evidence import study_with_ids


def _api_study(root: Path, *, pilot: bool = False) -> Study:
    definition = parse_definition(template_text("openai-reasoning-effort"))
    definition.pilot = pilot
    plan = generate_plan(definition, now=FIXED_NOW)
    return Study(root, definition, plan, [], [])


def _log(root: Path, *rows: dict) -> Path:
    log = root / UNRECORDED_FILE
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return log


def test_review_orders_registered_runs_and_counts_only_reported_usage(tmp_path):
    raw = study_with_ids(tmp_path, ["private-response", "private-other"])
    plan = raw.require_plan()
    first, _, third = plan.runs[:3]
    plan.runs.reverse()
    write_study(tmp_path, raw, registered=True)
    log = _log(
        tmp_path,
        {"run_id": third.run_id, "response_id": "private-id", "input_tokens": 0},
        {
            "run_id": first.run_id,
            "reason": "private-reason",
            "input_tokens": 12,
            "output_tokens": 1,
        },
        {"run_id": first.run_id, "input_tokens": 3, "output_tokens": -1},
        {"run_id": first.run_id, "input_tokens": True, "output_tokens": "7"},
        {"run_id": third.run_id, "input_tokens": 1.0, "output_tokens": {}},
    )
    study = Study.load(tmp_path)
    log.unlink()
    result = summarize_api_attempts(study)
    assert result["experiment_id"] == plan.experiment_id
    assert result["experiment_version"] == plan.experiment_version
    assert result["synthetic_data"] and not result["pilot"] and result["send_blocked"]
    assert result["unrecorded_attempts"] == 5
    assert result["unknown_run_attempts"] == result["unreadable_records"] == 0
    assert result["held_runs"] == result["recorded_runs"] == 1
    assert result["runs"] == [
        {
            "run_id": first.run_id,
            "sequence": 1,
            "attempts": 3,
            "state": "recorded",
            "input_tokens": 15,
            "input_tokens_reported": 2,
            "output_tokens": 1,
            "output_tokens_reported": 1,
        },
        {
            "run_id": third.run_id,
            "sequence": 3,
            "attempts": 2,
            "state": "held",
            "input_tokens": 0,
            "input_tokens_reported": 1,
            "output_tokens": None,
            "output_tokens_reported": 0,
        },
    ]
    assert "private-" not in dump_json(result)
    assert not log.exists()


@pytest.mark.parametrize("problem", ["unknown", "damaged", "none"])
def test_review_remains_available_when_sending_is_blocked(tmp_path, problem):
    study = _api_study(tmp_path)
    write_study(tmp_path, study, registered=True)
    run = study.require_plan().runs[0]
    log = _log(tmp_path, {"run_id": run.run_id, "reason": "private-details"})
    if problem == "unknown":
        with log.open("ab") as handle:
            handle.write(b'{"run_id":"private-run","input_tokens":100}\n' * 2)
    if problem == "damaged":
        with log.open("ab") as handle:
            handle.write(b'\xff\n{"run_id":null}\n')
        study.records_path.write_bytes(b"private-invalid-record\n")
        study.grades_path.write_bytes(b"private-invalid-grade\n")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
    result = summarize_api_attempts(Study.load(tmp_path))
    assert result["send_blocked"] is (problem != "none")
    assert result["held_runs"] == 1 and result["recorded_runs"] == 0
    assert result["unknown_run_attempts"] == (2 if problem == "unknown" else 0)
    assert result["unrecorded_attempts"] == 1 + result["unknown_run_attempts"]
    assert result["unreadable_unrecorded_attempts"] == (2 if problem == "damaged" else 0)
    assert result["unreadable_records"] == (1 if problem == "damaged" else 0)
    (held,) = result["runs"]
    assert held["run_id"] == run.run_id and held["input_tokens"] is None
    assert "private-" not in dump_json(result) and str(tmp_path) not in dump_json(result)
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}


def test_review_does_not_assume_held_runs_or_charges_on_an_empty_pilot(tmp_path):
    study = _api_study(tmp_path, pilot=True)
    result = summarize_api_attempts(study)
    assert result["pilot"] and not result["synthetic_data"]
    assert result["unrecorded_attempts"] == result["held_runs"] == result["recorded_runs"] == 0
    assert result["runs"] == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["absent", "invalid", "original_manual", "working_manual"])
def test_review_rejects_ambiguous_or_non_api_plans(tmp_path, problem):
    study = _api_study(tmp_path)
    if problem == "absent":
        study.plan = None
    elif problem == "invalid":
        plan = study.require_plan()
        plan.runs[0].run_id = plan.runs[1].run_id
    elif problem == "original_manual":
        study.plan = generate_plan(parse_definition(template_text()), now=FIXED_NOW)
    else:
        study.definition = parse_definition(template_text())
    with pytest.raises(StudyError) as exc:
        summarize_api_attempts(study)
    assert str(tmp_path) not in str(exc.value)


def test_oversized_sum_keeps_coverage_and_other_known_counts(tmp_path):
    limit = sys.get_int_max_str_digits()
    if not limit:
        pytest.skip("Interpreter has no integer conversion limit")
    study = _api_study(tmp_path)
    write_study(tmp_path, study, registered=True)
    run_id = study.require_plan().runs[0].run_id
    _log(
        tmp_path,
        {"run_id": run_id, "input_tokens": int("9" * limit), "output_tokens": 0},
        {"run_id": run_id, "input_tokens": 1},
    )
    loaded = Study.load(tmp_path)
    (row,) = json.loads(dump_json(summarize_api_attempts(loaded)))["runs"]
    assert row["input_tokens"] is None and row["input_tokens_reported"] == 2
    assert row["output_tokens"] == 0 and row["output_tokens_reported"] == 1
    notes = " ".join(item.text for item in analyze(loaded).limitations)
    assert "input too large (2/2 attempts with valid counts)" in notes
    assert "output 0 tokens (1/2 attempts with valid counts)" in notes
