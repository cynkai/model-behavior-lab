"""Shared task rates compare labelled groups within a single study."""

from __future__ import annotations

import json
from datetime import timedelta
from fractions import Fraction

import pytest
from typer.testing import CliRunner

from mblab.api_trend import summarize_api_trend
from mblab.cli import app
from mblab.plan import generate_plan
from mblab.schema import ManualScoring
from mblab.study import Study, StudyError, parse_definition, save_plan, template_text
from mblab.trend import summarize_trend

from .conftest import FIXED_NOW, make_record, write_records


@pytest.fixture(params=["trend", "api-trend"])
def sample(request, tmp_path):
    api = request.param == "api-trend"
    definition = parse_definition(
        template_text("openai-reasoning-effort") if api else template_text()
    )
    definition.demo = True
    definition.repetitions = 6
    manual = definition.task("T6")
    manual.scoring = ManualScoring(
        method="manual", rubric="explain", max_points=2, pass_threshold=2
    )
    manual.answer_examples = None
    plan = generate_plan(definition, now=FIXED_NOW)
    study = Study(tmp_path, definition, plan, [], [])
    condition = definition.conditions[0].id
    attempts = [
        # The first two tasks give raw accuracies of 75% and 25%, with 50% for both
        # when each task has equal weight. Only success includes T3 for both labels.
        ("v1", "T1", "pass"),
        ("v1", "T1", "pass"),
        ("v1", "T1", "pass"),
        ("v1", "T2", "format"),
        ("v2", "T1", "pass"),
        ("v2", "T2", "format"),
        ("v2", "T2", "format"),
        ("v2", "T2", "format"),
        ("v1", "T3", "refused"),
        ("v2", "T3", "error"),
        ("v1", "T4", "excluded"),
        ("v2", "T4", "incomplete"),
        ("v1", "T6", "pending"),
        ("v2", "T6", "pending"),
        (None, "T5", "pass"),
        ("excluded-only", "T1", "excluded"),
    ]
    repetitions = {}
    for i, (group, task, outcome) in enumerate(attempts):
        repetitions[task] = repetitions.get(task, 0) + 1
        fields = {"client_version": group or "unknown"}
        if api:
            fields = dict(
                client_version="sdk",
                latency_method="client_timer",
                confounders={},
                api_reported={"model": group, "response_id": f"private-{i}"},
            )
        if outcome in {"refused", "incomplete", "error"}:
            fields["response_status"] = outcome
        elif outcome == "excluded":
            fields["protocol_deviation"] = "private reason"
        elif outcome in {"format", "pending"}:
            fields["response_text"] = "private answer"
        study.records.append(
            make_record(
                definition,
                plan,
                f"{condition}:{task}:r{repetitions[task]}",
                data_origin="synthetic",
                timestamp=FIXED_NOW + timedelta(minutes=i),
                **fields,
            )
        )
    return (
        study,
        request.param,
        summarize_api_trend if api else summarize_trend,
        "models" if api else "versions",
    )


def test_shared_trends_match_each_denominator_and_preserve_originals(sample):
    study, _, summarize, key = sample
    raw = summarize(study)
    study.records.reverse()
    result = summarize(study, shared_tasks=True)
    first, second, unknown = result[key]
    assert [group["conditions"][0]["accuracy"] for group in (first, second)] == [0.75, 0.25]
    for group, repetitions in [(first, [3, 1]), (second, [1, 3])]:
        shared = group["conditions"][0]["shared_tasks"]
        assert shared["accuracy"] == {
            "task_ids": ["T1", "T2"],
            "rate": 0.5,
            "eligible_runs": 4,
            "correct_by_task": {"T1": repetitions[0], "T2": 0},
            "eligible_by_task": {"T1": repetitions[0], "T2": repetitions[1]},
        }
        success = shared["success_rate"]
        assert success["task_ids"] == ["T1", "T2", "T3"]
        assert success["eligible_runs"] == 5
        assert success["rate"] == float(Fraction(1, 3))
        assert group["conditions"][1]["shared_tasks"]["accuracy"]["rate"] is None
    assert unknown["conditions"][0]["shared_tasks"] is None
    for group in result[key]:
        for row in group["conditions"]:
            del row["shared_tasks"]
    assert result == raw


def test_shared_failures_distinguish_a_zero_rate_from_no_common_scores(sample):
    study, _, summarize, key = sample
    study.records = [r for r in study.records if r.task_id == "T3"]
    first, second = summarize(study, shared_tasks=True)[key]
    for cohort in (first, second):
        shared = cohort["conditions"][0]["shared_tasks"]
        assert shared["accuracy"]["task_ids"] == []
        assert shared["accuracy"]["rate"] is None
        assert shared["success_rate"] == {
            "task_ids": ["T3"],
            "rate": 0,
            "eligible_runs": 1,
            "correct_by_task": {"T3": 0},
            "eligible_by_task": {"T3": 1},
        }


def test_all_named_groups_must_cover_the_task(sample):
    study, command, summarize, key = sample
    third = study.records[-2]
    if command == "trend":
        third.client_version = "v3"
    else:
        third.api_reported.model = "unknown"  # A reported literal model ID is still a label.
    groups = summarize(study, shared_tasks=True)[key]
    assert len(groups) == 3
    for group in groups:
        for metric in group["conditions"][0]["shared_tasks"].values():
            assert metric["task_ids"] == []
            assert metric["eligible_runs"] == 0 and metric["rate"] is None
    study.records = study.records[:1]
    (only,) = summarize(study, shared_tasks=True)[key]
    assert only["conditions"][0]["shared_tasks"] is None
    study.records.clear()
    assert summarize(study, shared_tasks=True)[key] == []
    study.definition.title += " edited"
    with pytest.raises(StudyError, match="registered plan"):
        summarize(study, shared_tasks=True)


def test_shared_trends_cli_is_read_only_and_opt_in(sample):
    study, command, summarize, _ = sample
    (study.root / "experiment.yaml").write_text(
        study.definition.model_dump_json(), encoding="utf-8"
    )
    save_plan(study.plan, study.root / "plan.json")
    write_records(study.root, study.records)

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in study.root.iterdir()}

    before = snapshot()

    def invoke(*args):
        result = CliRunner().invoke(
            app, [command, "-s", str(study.root), *args], env={"COLUMNS": "80", "NO_COLOR": "1"}
        )
        assert result.exit_code == 0, result.output
        assert "private" not in result.output
        return result.output

    original = invoke()
    assert "Rates on shared tasks" not in original
    assert json.loads(invoke("--json")) == summarize(study)
    assert json.loads(invoke("--shared-tasks", "--json")) == summarize(study, shared_tasks=True)
    output = invoke("--shared-tasks")
    assert output.startswith(original)
    table = output.split("Rates on shared tasks", 1)[1]
    assert "50%" in table and "33%" in table and "2/6" in table and "3/6" in table
    assert "v1" in table and "v2" in table and "…" not in table
    assert before == snapshot()

    write_records(study.root, study.records[:1])
    assert "at least two groups" in invoke("--shared-tasks")
