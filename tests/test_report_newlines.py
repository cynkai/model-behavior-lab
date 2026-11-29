from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.report import compare_reports, md_table
from mblab.schema import ExperimentDefinition, RunPlan

from .conftest import make_record, write_records


@pytest.mark.parametrize("line_break", ["\r", "\r\n", "\n"])
def test_markdown_table_keeps_multiline_headers_and_values_in_one_cell(line_break: str) -> None:
    table = md_table([f"Client{line_break}version"], [[f"build 1{line_break}build 2"]])
    assert table == "| Client version |\n|---|\n| build 1 build 2 |"


def test_study_report_compares_plain_text_with_universal_newlines() -> None:
    existing = "# Study\n\n- observed\n  version 1\n"
    new = "# Study\r\n\r\n- observed\r  version 1\r\n"
    assert compare_reports(existing, new).same
    assert not compare_reports(existing, new.replace("version 1", "version 2")).same


def test_report_with_multiline_version_checks_and_detects_edits(
    study_dir: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    record = make_record(
        definition, plan, plan.runs[0].run_id, client_version="build 1\rbuild 2\r\nbuild 3"
    )
    write_records(study_dir, [record])
    target = study_dir / "report.md"
    runner = CliRunner()
    report_args = ["report", "-s", str(study_dir)]
    generate = runner.invoke(app, [*report_args, "--out", str(target)])
    assert generate.exit_code == 0, generate.output
    check_args = [*report_args, "--check", str(target)]
    original = target.read_bytes()
    match = runner.invoke(app, check_args)
    assert match.exit_code == 0, match.output
    assert b"| Client version(s) | build 1 build 2 build 3 (1 runs) |" in original
    target.write_bytes(original.replace(b"build 2", b"build 4"))
    changed = runner.invoke(app, check_args)
    assert changed.exit_code == 1, changed.output
    assert "differs from the report made now" in changed.output
