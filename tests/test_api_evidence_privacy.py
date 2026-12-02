from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.schema import ApiReported
from mblab.study import UNRECORDED_FILE, Study, save_plan, write_jsonl
from mblab.validate import validate_study

from .test_api_response_evidence import study_with_ids


def write_study(root: Path, study: Study, *, registered: bool) -> None:
    (root / "experiment.yaml").write_text(study.definition.model_dump_json(), encoding="utf-8")
    if registered:
        save_plan(study.require_plan(), study.plan_path)
    write_jsonl(study.records_path, study.records)


@pytest.mark.parametrize("registered", [True, False])
def test_scans_provider_strings_even_without_a_plan(tmp_path: Path, registered: bool) -> None:
    study = study_with_ids(tmp_path, [None])
    contact = "provider@example.test"
    fields = (
        "response_id",
        "refusal",
        "model",
        "status",
        "reasoning_effort",
        "service_tier",
        "incomplete_reason",
        "error",
    )
    study.records[0].api_reported = ApiReported.model_validate(dict.fromkeys(fields, contact))
    write_study(tmp_path, study, registered=registered)

    report = validate_study(Study.load(tmp_path))

    warnings = [issue for issue in report.warnings if issue.code == "possible_personal_data"]
    assert len(warnings) == len(fields)
    for field in fields:
        assert any(f"api_reported.{field}." in issue.message for issue in warnings)
    assert all(contact not in issue.message for issue in report.issues)


def test_strict_validation_flags_held_strings_and_preserves_original_file(tmp_path: Path) -> None:
    study = study_with_ids(tmp_path, [])
    write_study(tmp_path, study, registered=True)
    path = tmp_path / UNRECORDED_FILE
    contact = "held@example.test"
    extra_key = "private@example.test"
    entries = [
        {
            "run_id": contact,
            "response_id": contact,
            "reason": contact,
            "status": contact,
            "input_tokens": contact,
            "received_at": contact,
            extra_key: contact,
        },
        {"run_id": study.require_plan().runs[0].run_id, "reason": None, "status": ["queued"]},
    ]
    raw = "".join(json.dumps(row) + "\n" for row in entries).encode()
    path.write_bytes(raw)
    mtime = path.stat().st_mtime_ns

    result = CliRunner().invoke(app, ["validate", "-s", str(tmp_path), "--strict", "--json"])

    assert result.exit_code == 1
    assert json.loads(result.output)["issues"]["warning"] == {"possible_personal_data": 7}
    assert contact not in result.output
    assert path.read_bytes() == raw and path.stat().st_mtime_ns == mtime
    loaded = Study.load(tmp_path)
    assert loaded.unrecorded_attempts == {row["run_id"]: 1 for row in entries}
    warnings = validate_study(loaded).warnings
    assert all(
        contact not in issue.message and extra_key not in issue.message and contact != issue.run_id
        for issue in warnings
    )


def test_held_scan_uses_loaded_snapshot_across_damaged_lines(tmp_path: Path) -> None:
    study = study_with_ids(tmp_path, [])
    write_study(tmp_path, study, registered=False)
    path = tmp_path / UNRECORDED_FILE
    path.write_text('bad json\n{"run_id":"run", "reason":"contact@example.test"}\n')
    loaded = Study.load(tmp_path)
    path.write_text('{"run_id":"new"}\n')

    report = validate_study(loaded)

    assert {"no_plan", "unreadable_line"} <= {issue.code for issue in report.errors}
    assert [issue.code for issue in report.warnings] == ["possible_personal_data"]
    assert loaded.unrecorded_attempts == {"run": 1}
