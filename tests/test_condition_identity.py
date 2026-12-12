from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.plan import generate_plan
from mblab.report import render_report
from mblab.schema import ApiReported
from mblab.study import Study, StudyError, parse_definition, template_text

from .conftest import FIXED_NOW, correct_response, make_record, write_records


def test_new_collection_waits_for_the_registered_picker_labels(study_dir, definition):
    definition.option("instant").label = "New setting"
    path = study_dir / "experiment.yaml"
    path.write_text(definition.model_dump_json())
    runner = CliRunner()
    args = ["next", "-s", str(study_dir)]
    result = runner.invoke(app, args, env={"COLUMNS": "200"})
    assert result.exit_code == 2, result.output
    assert "restore the planned definition" in result.output
    assert not (study_dir / "records.jsonl").exists()
    path.write_text(template_text())
    assert runner.invoke(app, args).exit_code == 0


def test_swapped_controls_cannot_reverse_an_observed_pattern(study_dir, definition, plan):
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            response_text=(
                correct_response(definition, run.task_id)
                if run.condition_id in {"B", "C"}
                else "ANSWER: 0"
            ),
        )
        for run in plan.runs
    ]
    write_records(study_dir, records)
    original = (study_dir / "records.jsonl").read_bytes()
    path = study_dir / "experiment.yaml"
    working = yaml.safe_load(path.read_text())
    a, b = working["conditions"][:2]
    a["model_selection"], b["model_selection"] = b["model_selection"], a["model_selection"]
    path.write_text(yaml.safe_dump(working))

    study = Study.load(study_dir)
    result = analyze(study)
    assert any(i.code == "condition_definition_mismatch" for i in result.validation.errors)
    assert result.coverage.included == result.coverage.invalid_rows == 36
    assert result.coverage.missing_runs == 0
    assert set(result.included["condition_id"]) == {"C", "D"}
    assert result.overrides
    assert all(m.verdict == "insufficient_data" for o in result.overrides for m in o.metrics)
    output = study_dir / "analysis-export.json"
    exported = CliRunner().invoke(
        app, ["export", "-s", str(study_dir), "--format", "json", "--out", str(output)]
    )
    assert exported.exit_code == 0, exported.output
    assert {r["condition_id"] for r in json.loads(output.read_bytes())} == {"C", "D"}

    path.write_text(template_text())
    restored = analyze(Study.load(study_dir))
    assert restored.coverage.included == 72
    assert all(o.metrics[0].verdict == "consistent_with_per_message" for o in restored.overrides)
    assert (study_dir / "records.jsonl").read_bytes() == original


@pytest.mark.parametrize(
    "change,retained",
    [("label", "B"), ("override", "ABD"), ("remove", "ABC"), ("platform", ""), ("id", "")],
)
def test_only_conditions_still_matching_the_registration_contribute(
    study_dir, definition, plan, change, retained
):
    records = [make_record(definition, plan, f"{c}:T1:r1") for c in "ABCD"]
    if change == "label":
        definition.option("instant").label = "Another selection"
    elif change == "override":
        definition.conditions[2].message_override = "instant"
    elif change == "remove":
        definition.conditions.pop()
    elif change == "platform":
        definition.platform = "web"
    else:
        definition.experiment_id = "another-experiment"
    study = Study(study_dir, definition, plan, records, [])
    with pytest.raises(StudyError):
        study.require_collection_plan()
    result = analyze(study)
    assert set(result.results["condition_id"]) == set(retained)
    assert result.coverage.invalid_rows == 4 - len(retained)
    report = render_report(result, study, now=FIXED_NOW)
    assert "4 conditions × 6 tasks × 3 repetitions = 72 runs" in report
    assert "Another selection" not in report


def test_descriptions_aliases_and_working_scoring_remain_editable(study_dir, definition, plan):
    record = make_record(definition, plan, "A:T1:r1")
    definition.conditions[0].label = "New heading"
    definition.option("instant").observed_label_aliases.append("Other observed label")
    definition.tasks[0].scoring.expected = 0
    definition.tasks[0].reference_answer = "0"
    definition.tasks[0].answer_examples = None
    study = Study(study_dir, definition, plan, [record], [])
    assert study.require_collection_plan() is plan
    result = analyze(study)
    assert result.validation.ok
    assert result.coverage.included == 1
    assert not result.included.iloc[0]["correct"]


@pytest.mark.parametrize("change", ["effort", "model", "token_limit"])
def test_api_history_uses_registered_request_settings(tmp_path, change):
    definition = parse_definition(template_text("openai-reasoning-effort"))
    plan = generate_plan(definition, now=FIXED_NOW)
    records = [
        make_record(
            definition,
            plan,
            f"{c}:T1:r1",
            confounders={},
            latency_method="client_timer",
            api_reported=ApiReported(
                status="completed", reasoning_effort=effort, input_tokens=10, output_tokens=20
            ),
        )
        for c, effort in zip("LMH", ("low", "medium", "high"), strict=True)
    ]
    model = definition.api.model
    if change == "model":
        definition.api.model = "another-model"
    elif change == "token_limit":
        definition.api.max_output_tokens = 128
    else:
        definition.option("low").reasoning_effort = "high"
        definition.option("high").reasoning_effort = "low"
    study = Study(tmp_path, definition, plan, records, [])
    result = analyze(study)
    assert not result.validation.ok
    assert not any(i.code == "api_effort_mismatch" for i in result.validation.issues)
    assert list(result.api["requested_effort"]) == ["low", "medium", "high"]
    assert (
        result.api["usage_n"].sum() == result.coverage.included == (1 if change == "effort" else 0)
    )
    assert f"| Model id requested | `{model}` |" in render_report(result, study, now=FIXED_NOW)


def test_new_api_condition_does_not_change_the_registered_matrix(tmp_path):
    text = template_text("openai-reasoning-effort")
    definition = parse_definition(text)
    plan = generate_plan(definition, now=FIXED_NOW)
    record = make_record(
        definition,
        plan,
        "L:T1:r1",
        confounders={},
        latency_method="client_timer",
        api_reported=ApiReported(status="completed", reasoning_effort="low"),
    )
    data = yaml.safe_load(text)
    data["selection_options"].append({"id": "x", "label": "Extra", "reasoning_effort": "xhigh"})
    data["conditions"].append({"id": "X", "model_selection": "x"})
    study = Study(tmp_path, parse_definition(yaml.safe_dump(data)), plan, [record], [])
    result = analyze(study)
    assert result.coverage.included == 1
    added = result.api.set_index("condition_id").loc["X"]
    assert added.n_included == 0 and added.requested_effort is None
    report = render_report(result, study, now=FIXED_NOW)
    assert "3 conditions × 6 tasks × 3 repetitions = 54 runs" in report
