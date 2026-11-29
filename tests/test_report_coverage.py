from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.study import Study

from .conftest import make_record, write_records


@pytest.mark.parametrize(
    ("case", "readable", "included", "deviations", "invalid", "unreadable", "missing"),
    [
        ("mixed", 5, 1, 1, 3, 0, 69),
        ("all deviations", 1, 0, 1, 0, 0, 71),
        ("only duplicate", 2, 0, 0, 2, 0, 71),
        ("unreadable", 0, 0, 0, 0, 1, 72),
    ],
)
def test_record_coverage_matches_across_outputs(
    study_dir, definition, plan, case, readable, included, deviations, invalid, unreadable, missing
):
    first, second, third = [make_record(definition, plan, run.run_id) for run in plan.runs[:3]]
    deviation = second.model_copy(update={"protocol_deviation": "used a different chat"})
    foreign = first.model_copy(update={"run_id": "foreign"})
    write_records(
        study_dir,
        {
            "mixed": [first, deviation, third, third, foreign],
            "all deviations": [deviation],
            "only duplicate": [third, third],
            "unreadable": [],
        }[case],
    )
    if unreadable:
        (study_dir / "records.jsonl").write_bytes(b"incomplete record\n")
    grid = analyze(Study.load(study_dir)).grid.set_index("run_id")["outcome"]
    assert (grid == "missing").sum() == missing
    if case in {"mixed", "only duplicate"}:
        assert grid[third.run_id] == "invalid_record"
    runner = CliRunner()
    analysis_path = study_dir / "analysis.json"
    args = ["-s", str(study_dir)]
    analysis = runner.invoke(app, ["analyze", *args, "--json", str(analysis_path)])
    assert analysis.exit_code == 0, analysis.output
    expected = dict(
        planned=72,
        readable_rows=readable,
        included=included,
        protocol_excluded=deviations,
        invalid_rows=invalid,
        unreadable_rows=unreadable,
        missing_runs=missing,
    )
    assert json.loads(analysis_path.read_bytes())["coverage"] == expected
    assert f"{readable} readable" in analysis.output and f"{missing} missing" in analysis.output
    report_path = study_dir / "coverage.md"
    generated = runner.invoke(app, ["report", *args, "--out", str(report_path)])
    assert generated.exit_code == 0, generated.output
    report = report_path.read_text(encoding="utf-8")
    assert (
        f"| 72 | {readable} | {included} | {deviations} | {invalid} | {unreadable} | {missing} |"
        in report
    )
    assert f"{missing} of 72 planned runs have no record" in report
    assert ("### 6.2 Condition comparison" in report) == bool(included)
    if not included:
        for output in [report, analysis.output, generated.output]:
            assert "No included observations" in output
            assert "No observations" not in output
    checked = runner.invoke(app, ["report", *args, "--check", str(report_path)])
    assert checked.exit_code == 0, checked.output


@pytest.mark.parametrize("registration", ["matches", "edited", "missing", "corrupt"])
def test_report_states_which_definition_is_registered(study_dir, registration):
    config = study_dir / "experiment.yaml"
    plan_file = study_dir / "plan.json"
    if registration == "edited":
        config.write_text(config.read_text().replace("ChatGPT Model", "Updated Model", 1))
    elif registration == "missing":
        plan_file.unlink()
    elif registration == "corrupt":
        plan = json.loads(plan_file.read_bytes())
        plan["runs"].pop()
        plan_file.write_text(json.dumps(plan))

    path = study_dir / "registration.md"
    result = CliRunner().invoke(app, ["report", "-s", str(study_dir), "--out", str(path)])
    assert result.exit_code == 0, result.output
    expected = {
        "matches": "matches the definition saved at registration",
        "edited": "differs from the definition saved at registration",
        "missing": "No registered plan is on file",
        "corrupt": "stored registration failed validation",
    }
    assert expected[registration] in path.read_text()
