from __future__ import annotations

import json

import pytest

from mblab.analysis import analyze
from mblab.plan import generate_plan
from mblab.report import VERDICT_SHORT, confounder_lines
from mblab.study import Study, parse_definition, template_text

from .conftest import FIXED_NOW, make_record


@pytest.mark.parametrize("changes_accuracy", [False, True])
def test_sensitivity_json_matches_report(tmp_path, definition, plan, changes_accuracy):
    records = []
    for run in plan.runs:
        flagged = run.condition_id == "C" and run.repetition == 1
        correct = run.condition_id in {"B", "C"} and not (flagged and changes_accuracy)
        record = make_record(
            definition,
            plan,
            run.run_id,
            response_text=f"ANSWER: {definition.task(run.task_id).reference_answer if correct else '0'}",
        )
        record.confounders["memory"] = "enabled"
        if flagged:
            record.confounders["switch_notice"] = "limit_notice"
        records.append(record)
    analysis = analyze(Study(tmp_path, definition, plan, records, []))
    payload = json.loads(json.dumps(analysis.to_dict(), allow_nan=False))
    check = payload["sensitivity"]
    assert check["left_out"] == 6
    assert check["reasons"] == {"switch_notice=limit_notice": 6}
    assert check["n_assessments"] == 8
    report = "\n".join(confounder_lines(analysis))
    assert "Leaving out the 6 run(s)" in report
    assert "switch_notice=limit_notice (6)" in report
    if changes_accuracy:
        assert check["changes"]
        accuracy = next(c for c in check["changes"] if c["metric"] == "accuracy")
        assert accuracy["condition_id"] == "C"
        assert accuracy["after"] == "consistent_with_per_message"
        assert accuracy["before"] != accuracy["after"]
        assert f"changes {len(check['changes'])} of 8 assessments" in report
        for change in check["changes"]:
            assert (
                f"{change['condition_id']}, {change['metric']}: "
                f"{VERDICT_SHORT[change['before']]} → {VERDICT_SHORT[change['after']]}"
            ) in report
    else:
        assert check["changes"] == []
        assert "changes none of the 8 assessments" in report
    flags = payload["confounder_flags"]
    for row in flags:
        assert set(row) == {"confounder_id", "condition_id", "n_runs", "n_flagged"}
        assert type(row["n_runs"]) is int and type(row["n_flagged"]) is int
        assert row["n_runs"] == 18
        expected = 18 if row["confounder_id"] == "memory" else 0
        if row["confounder_id"] == "switch_notice" and row["condition_id"] == "C":
            expected = 6
        assert row["n_flagged"] == expected
    assert "| memory | 18/18 | 18/18 | 18/18 | 18/18 |" in report
    assert "| switch_notice | 0/18 | 0/18 | 6/18 | 0/18 |" in report
    assert "response_text" not in json.dumps(
        {key: payload[key] for key in ("sensitivity", "confounder_flags")}
    )


def test_no_flags_has_zero_counts_and_no_sensitivity(tmp_path, definition, plan):
    record = make_record(definition, plan, plan.runs[0].run_id)
    analysis = analyze(Study(tmp_path, definition, plan, [record], []))
    payload = json.loads(json.dumps(analysis.to_dict(), allow_nan=False))
    assert payload["sensitivity"] is None
    assert payload["confounder_flags"]
    assert all(row["n_flagged"] == 0 for row in payload["confounder_flags"])
    assert confounder_lines(analysis) == []


def test_empty_manual_study_has_no_computed_flags(study_dir):
    payload = analyze(Study.load(study_dir)).to_dict()
    assert payload["confounder_flags"] == []
    assert payload["sensitivity"] is None


@pytest.mark.parametrize("with_data", [False, True])
def test_api_study_has_no_manual_sensitivity(tmp_path, with_data):
    definition = parse_definition(template_text("openai-reasoning-effort"))
    plan = generate_plan(definition, now=FIXED_NOW)
    records = (
        [
            make_record(
                definition,
                plan,
                plan.runs[0].run_id,
                latency_method="client_timer",
                confounders={},
            )
        ]
        if with_data
        else []
    )
    analysis = analyze(Study(tmp_path, definition, plan, records, []))
    assert analysis.has_data is with_data
    payload = json.loads(json.dumps(analysis.to_dict(), allow_nan=False))
    assert payload["confounder_flags"] == []
    assert payload["sensitivity"] is None


def test_unknown_missing_and_excluded_values_do_not_create_flags(tmp_path, definition, plan):
    records = [make_record(definition, plan, run.run_id) for run in plan.runs[:3]]
    records[0].confounders["switch_notice"] = "unknown"
    records[1].confounders.pop("switch_notice")
    records[2].confounders["switch_notice"] = "limit_notice"
    records[2].protocol_deviation = "private excluded observation"
    analysis = analyze(Study(tmp_path, definition, plan, records, []))
    assert len(analysis.included) == 2
    payload = analysis.to_dict()
    assert payload["sensitivity"] is None
    flags = payload["confounder_flags"]
    assert all(row["n_flagged"] == 0 for row in flags)
    assert "private excluded observation" not in json.dumps(flags)
