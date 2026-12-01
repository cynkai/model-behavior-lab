from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.study import Study

from .conftest import make_record, write_records


def _snapshot(root: Path) -> list[tuple[str, bytes, int]]:
    return [
        (str(path.relative_to(root)), path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def test_text_validation_keeps_diagnostic_context_and_masks_detected_values(
    json_study: Study,
) -> None:
    address = "reviewer@example.invalid"
    card = "4111 1111 1111 1111"
    token = "sk-" + "v" * 28
    record = make_record(
        json_study.definition,
        json_study.require_plan(),
        json_study.require_plan().runs[0].run_id,
        protocol_deviation=f"contact {address} twice {address}, test card {card}, key {token}",
    )
    write_records(json_study.root, [record])
    before = _snapshot(json_study.root)

    result = CliRunner().invoke(app, ["validate", "-s", str(json_study.root), "--strict"])

    assert result.exit_code == 1
    for value in (address, card, token):
        assert value not in result.output
    assert record.run_id in result.output and "excluded_record" in result.output
    assert "contact [redacted] twice [redacted]" in result.output
    assert "possible_personal_data" in result.output
    assert _snapshot(json_study.root) == before


def test_text_validation_masks_detected_values_in_load_errors(tmp_path: Path) -> None:
    directory = tmp_path / "reviewer@example.invalid"
    result = CliRunner().invoke(app, ["validate", "-s", str(directory)])
    assert result.exit_code == 2
    assert directory.name not in result.output and "[redacted]" in result.output
    assert "does not exist" in result.output


@pytest.fixture
def json_study(study_dir: Path) -> Study:
    return Study.load(study_dir)


@pytest.mark.parametrize("explicit_directory", [False, True])
def test_validate_json_clean_partial_study_is_read_only(
    json_study: Study, monkeypatch: pytest.MonkeyPatch, explicit_directory: bool
) -> None:
    # Given one clean record and an unrelated nested file in the selected study.
    plan = json_study.require_plan()
    write_records(json_study.root, [make_record(json_study.definition, plan, plan.runs[0].run_id)])
    nested = json_study.root / "private"
    nested.mkdir()
    (nested / "notes.txt").write_text("PRIVATE_UNRELATED_NOTE", encoding="utf-8")
    before = _snapshot(json_study.root)
    monkeypatch.chdir(json_study.root)
    arguments = ["-s", str(json_study.root)] if explicit_directory else []

    result = CliRunner().invoke(app, ["validate", "--json", *arguments])

    assert result.exit_code == 0, result.output
    assert result.stderr_bytes in (None, b"")
    assert json.loads(result.output) == {
        "schema_version": 1,
        "status": "passed",
        "strict": False,
        "coverage": {
            "planned_runs": 72,
            "readable_records": 1,
            "missing_runs": 71,
            "excluded_records": 0,
            "unreadable_records": 0,
        },
        "issues": {
            "error": {},
            "warning": {},
            "info": {"missing_runs": 1, "no_documented_facts": 1},
        },
    }
    assert _snapshot(json_study.root) == before


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("quiet", [False, True])
def test_validate_json_aggregates_warnings_and_keeps_info_when_quiet(
    json_study: Study, strict: bool, quiet: bool
) -> None:
    # Given two different runs that both violate the new-conversation protocol.
    plan = json_study.require_plan()
    write_records(
        json_study.root,
        [
            make_record(json_study.definition, plan, run.run_id, new_conversation=False)
            for run in plan.runs[:2]
        ],
    )
    arguments = (["--strict"] if strict else []) + (["--quiet"] if quiet else [])

    result = CliRunner().invoke(app, ["validate", "-s", str(json_study.root), "--json", *arguments])

    assert result.exit_code == (1 if strict else 0), result.output
    assert result.stderr_bytes in (None, b"")
    payload = json.loads(result.output)
    assert payload["schema_version"] == 1
    assert payload["status"] == ("failed" if strict else "passed")
    assert payload["strict"] is strict
    assert payload["issues"] == {
        "error": {},
        "warning": {"not_new_conversation": 2},
        "info": {"missing_runs": 1, "no_documented_facts": 1},
    }


def test_validate_json_counts_distinct_coverage_and_omits_private_values(json_study: Study) -> None:
    # Given duplicates, an unknown run, an exclusion, and corrupt lines in two ledgers.
    plan = json_study.require_plan()
    first = make_record(json_study.definition, plan, plan.runs[0].run_id)
    excluded = make_record(
        json_study.definition,
        plan,
        plan.runs[1].run_id,
        protocol_deviation="PRIVATE_DEVIATION_MARKER",
        response_text="PRIVATE_RESPONSE_MARKER person@example.com",
        notes="PRIVATE_NOTE_MARKER",
    )
    unknown = first.model_copy(update={"run_id": "PRIVATE_UNKNOWN_RUN_MARKER"})
    write_records(json_study.root, [first, first, excluded, unknown])
    with (json_study.root / "records.jsonl").open("ab") as ledger:
        ledger.write(b'\n{"PRIVATE_BROKEN_RECORD_MARKER":\n\xff\n')
    (json_study.root / "grades.jsonl").write_text(
        '{"PRIVATE_BROKEN_GRADE_MARKER":\n', encoding="utf-8"
    )

    result = CliRunner().invoke(app, ["validate", "--json", "-s", str(json_study.root)])

    assert result.exit_code == 1, result.output
    assert result.stderr_bytes in (None, b"")
    payload = json.loads(result.output)
    assert set(payload) == {"schema_version", "status", "strict", "coverage", "issues"}
    assert payload["schema_version"] == 1
    assert payload["status"] == "failed"
    assert payload["strict"] is False
    assert payload["coverage"] == {
        "planned_runs": 72,
        "readable_records": 4,
        "missing_runs": 70,
        "excluded_records": 1,
        "unreadable_records": 2,
    }
    assert payload["issues"] == {
        "error": {"duplicate_record": 1, "unknown_run": 1, "unreadable_line": 3},
        "warning": {"possible_personal_data": 1},
        "info": {"excluded_record": 1, "missing_runs": 1, "no_documented_facts": 1},
    }
    for private_value in (
        "PRIVATE_",
        "person@example.com",
        first.run_id,
        first.prompt_text,
        str(json_study.root),
    ):
        assert private_value not in result.output


@pytest.mark.parametrize(
    "broken_file",
    ["experiment.yaml", "plan.json", "records.jsonl", "grades.jsonl", "api-unrecorded.jsonl"],
)
def test_validate_json_load_errors_have_null_report_and_no_diagnostics(
    study_dir: Path, broken_file: str
) -> None:
    # Given an invalid definition/plan or a ledger path that cannot be read as a file.
    path = study_dir / broken_file
    if path.exists():
        path.write_text("[PRIVATE_STARTUP_MARKER", encoding="utf-8")
    else:
        path.mkdir()

    result = CliRunner().invoke(
        app, ["validate", "--json", "--strict", "--quiet", "-s", str(study_dir)]
    )

    assert result.exit_code == 2, result.output
    assert result.stderr_bytes in (None, b"")
    assert json.loads(result.output) == {
        "schema_version": 1,
        "status": "load_error",
        "strict": True,
        "coverage": None,
        "issues": None,
    }


def test_validate_json_missing_definition_is_load_error(tmp_path: Path) -> None:
    # Given a directory without its required experiment definition.
    study = tmp_path / "PRIVATE_MISSING_DEFINITION_MARKER"
    study.mkdir()

    result = CliRunner().invoke(app, ["validate", "--json", "-s", str(study)])

    assert result.exit_code == 2, result.output
    assert result.stderr_bytes in (None, b"")
    assert json.loads(result.output) == {
        "schema_version": 1,
        "status": "load_error",
        "strict": False,
        "coverage": None,
        "issues": None,
    }


def test_validate_json_unreachable_directory_is_load_error(
    study_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    is_dir = Path.is_dir

    def deny_study_path(path: Path) -> bool:
        if path == study_dir:
            raise PermissionError(13, "Permission denied", str(path))
        return is_dir(path)

    monkeypatch.setattr(Path, "is_dir", deny_study_path)
    result = CliRunner().invoke(app, ["validate", "--json", "-s", str(study_dir)])
    assert result.exit_code == 2, result.output
    assert result.stderr_bytes in (None, b"")
    assert json.loads(result.output)["status"] == "load_error"
    assert str(study_dir) not in result.output
