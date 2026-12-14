"""Do not silently discard a populated, renamed column from a generated entry sheet."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import LITERAL_ENTRY_FIELDS, import_file, row_to_record
from mblab.records import parse_decimal, parse_exact_decimal
from mblab.study import Study

from .test_exchange import _template_rows, _write_rows


@pytest.mark.parametrize(
    "field,renamed",
    [
        ("protocol_deviation", "protocol_deviations"),
        ("response_text", "responses"),
        ("latency_seconds", "latency_seconds_elapsed"),
        ("new_conversation", "new_converstation"),
        ("confounder.memory", "confounders.memory"),
    ],
)
def test_misspelled_entry_column_stops_whole_batch(study_dir, field, renamed):
    study, path, rows = _template_rows(study_dir)
    for row in rows[:2]:
        row.update(
            timestamp="2026-11-20T10:00:00+09:00", client_version="test", response_status="error"
        )
    rows[1][field] = "private observer input"
    for row in rows:
        row[renamed] = row.pop(field)
    _write_rows(path, rows)
    for flags in (["--dry-run"], []):
        result = CliRunner().invoke(
            app, ["import", str(path), "-s", str(study_dir), *flags], env={"COLUMNS": "200"}
        )
        assert result.exit_code == 2
        assert "row 3:" in result.output and renamed in result.output
        assert "private observer input" not in result.output
        assert not study.records_path.exists()


def test_populated_unknown_column_is_checked_before_skipping_a_blank_row(study_dir):
    study, _, rows = _template_rows(study_dir)
    row = rows[0]
    row.pop(LITERAL_ENTRY_FIELDS)  # Earlier templates have only the two hashes.
    row["noets"] = "record this attempt"
    with pytest.raises(ValueError, match="noets"):
        row_to_record(row, study, None)


def test_empty_extra_cells_and_supplied_plan_fields_are_safe(study_dir):
    study, path, rows = _template_rows(study_dir)
    run = study.require_plan().runs[0]
    row = rows[0]
    row.update(
        timestamp="2026-11-20T10:00:00+09:00",
        client_version="test",
        response_text="answer",
        platform=run.platform,
        block=str(run.block),
        execution_method=run.execution_method,
        experiment_version=run.experiment_version,
        spare="  ",
        new_conversation="no",
    )
    _write_rows(path, [row])
    result = import_file(Study.load(study_dir), path)
    assert not result.errors and result.records[0].new_conversation is False


@pytest.mark.parametrize("token", ["+1,050", "-1,050", "1,050e0", "1,050E+2", "+1,0_50e-2"])
def test_signed_and_scientific_forms_keep_decimal_comma_ambiguity_checks(token):
    for parse in (parse_decimal, parse_exact_decimal):
        with pytest.raises(ValueError, match="ambiguous"):
            parse(token, "measurement")
        assert parse("+12,5e-1", "measurement") == 1.25
