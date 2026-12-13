from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.plan import generate_plan, plan_integrity_errors
from mblab.schema import ApiReported, ManualGrade, RunPlan
from mblab.study import Study, parse_definition, save_plan, template_text
from mblab.validate import order_adherence, validate_study

from .conftest import FIXED_NOW, make_record


@pytest.mark.parametrize("damage", ["truncate", "duplicate_slot", "condition"])
def test_cli_rejects_corrupt_registration_and_report_flags_it(study_dir, plan, damage):
    # Given a readable plan whose IDs and sequence numbers still look valid.
    if damage == "truncate":
        plan.runs.pop()
    elif damage == "duplicate_slot":
        plan.runs[-1] = plan.runs[0].model_copy(
            update={"run_id": plan.runs[-1].run_id, "sequence": plan.runs[-1].sequence}
        )
    else:
        plan.runs[0].model_selection = "unregistered-option"
    save_plan(plan, study_dir / "plan.json")

    # When validating and generating a report from the real stored study.
    runner = CliRunner()
    result = runner.invoke(app, ["validate", "-s", str(study_dir)])
    report = runner.invoke(app, ["report", "-s", str(study_dir)])

    # Then validation fails and the report prominently identifies invalid evidence.
    assert result.exit_code == 1, result.output
    assert "plan_corrupt" in result.output
    assert report.exit_code == 0, report.output
    text = (study_dir / "reports" / "report.md").read_text()
    assert "VALIDATION ERRORS" in text
    assert "plan_corrupt" in text
    assert f"The saved plan contains {len(plan.runs)} runs and failed validation" in text
    assert "in a randomized order" not in text


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("experiment_id", "different"),
        ("experiment_version", "different"),
        ("platform", "different"),
        ("execution_method", "official_api"),
        ("model_selection", "different"),
        ("message_override", "different"),
        ("block", 999),
    ],
)
def test_run_identity_must_match_original_registration(plan, field, value):
    # Given a run with a field changed after registration.
    plan.runs[0] = plan.runs[0].model_copy(update={field: value})

    # When checking its original snapshot, then the altered condition is rejected.
    assert "a planned run differs from its registered condition." in plan_integrity_errors(plan)


@pytest.mark.parametrize(
    ("field", "value"),
    [("condition_id", "unknown"), ("task_id", "unknown"), ("repetition", 999)],
)
def test_every_slot_must_belong_to_registered_matrix(plan, field, value):
    plan.runs[0] = plan.runs[0].model_copy(update={field: value})
    assert "plan does not contain the complete registered run matrix." in plan_integrity_errors(
        plan
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("experiment_id", "different"), ("experiment_version", "different"), ("strategy", "complete")],
)
def test_plan_header_must_match_original_registration(plan, field, value):
    plan = plan.model_copy(update={field: value})
    assert "plan identity or strategy differs from the definition." in plan_integrity_errors(plan)


def test_snapshot_hash_must_match_registration(definition, plan, tmp_path):
    plan.definition_snapshot["title"] = "Altered registration"
    report = validate_study(Study(tmp_path, definition, plan, [], []))
    assert any("registered hash" in issue.message for issue in report.errors)


@pytest.mark.parametrize("repetitions", [100, 10**12])
def test_truncated_plan_does_not_expand_snapshot_run_matrix(
    definition, plan, monkeypatch, repetitions
):
    definition.repetitions = repetitions
    plan.definition_snapshot = definition.model_dump(mode="json")
    plan.definition_sha256 = definition.sha256()
    plan.runs = plan.runs[:1]

    def reject_generation(*args, **kwargs):
        pytest.fail("validation must not regenerate the planned run matrix")

    monkeypatch.setattr("mblab.plan.generate_plan", reject_generation)
    assert plan_integrity_errors(plan)


@pytest.mark.parametrize("snapshot", [{}, {"tasks": None}, {"tasks": [{"id": []}]}])
def test_malformed_snapshot_is_a_validation_error_with_records(
    definition, plan, tmp_path, snapshot
):
    record = make_record(definition, plan, plan.runs[0].run_id)
    plan.definition_snapshot = snapshot
    plan.definition_sha256 = "different"
    report = validate_study(Study(tmp_path, definition, plan, [record], []))
    assert any("not a valid experiment definition" in issue.message for issue in report.errors)


def test_current_definition_drift_does_not_invalidate_original_plan(definition, plan, tmp_path):
    definition.title = "Updated title"
    definition.conditions[0].model_selection = definition.conditions[1].model_selection
    report = validate_study(Study(tmp_path, definition, plan, [], []))
    assert report.ok, report.errors
    assert any(issue.code == "definition_changed" for issue in report.warnings)


@pytest.mark.parametrize("strategy", ["blocked_by_repetition", "complete"])
def test_old_format_custom_ids_hand_order_and_seed_override_remain_valid(strategy):
    definition = parse_definition(
        (Path(__file__).parent / "data" / "chatgpt-model-selection-override-0.1.0.yaml").read_text()
    )
    definition.randomization.strategy = strategy
    plan = generate_plan(definition, seed=123456, now=FIXED_NOW)
    plan = RunPlan.model_validate_json(plan.model_dump_json())
    for index, run in enumerate(reversed(plan.runs), start=1):
        run.run_id = f"hand-planned-{index}"
        run.sequence = index
    assert plan_integrity_errors(plan) == []


@pytest.mark.parametrize("stored", ["grades", "attempts"])
def test_missing_plan_is_an_error_when_collection_artifacts_exist(definition, tmp_path, stored):
    study = Study(tmp_path, definition, None, [], [])
    if stored == "grades":
        study.grades.append(
            ManualGrade(
                run_id="A:T1:r1",
                points=1,
                max_points=1,
                grader_id="g",
                blind=True,
                graded_at=FIXED_NOW,
            )
        )
    else:
        study.unrecorded_attempts["A:T1:r1"] = 1
    report = validate_study(study)
    assert any(issue.code == "no_plan" for issue in report.errors)


@pytest.mark.parametrize("invalid", ["duplicate", "foreign"])
def test_order_ignores_ambiguous_attempts_without_preferring_a_copy(
    definition, plan, tmp_path, invalid
):
    records = [
        make_record(definition, plan, run.run_id, timestamp=FIXED_NOW + timedelta(minutes=index))
        for index, run in enumerate(plan.runs[:3])
    ]
    # The remaining valid protocol deviation still counts as an actual attempt.
    records[1].protocol_deviation = "Changed setting during this attempt"
    conflicting = records[0].model_copy(update={"timestamp": FIXED_NOW + timedelta(minutes=10)})
    if invalid == "duplicate":
        records = [conflicting, *records]
    else:
        conflicting.experiment_id = "foreign-study"
        records[0] = conflicting
    study = Study(tmp_path, definition, plan, records, [])

    for order in (records, list(reversed(records))):
        study.records = order
        adherence = order_adherence(study)
        assert adherence is not None
        assert (adherence.share, adherence.discordant, adherence.pairs) == (1, 0, 1)


@pytest.mark.parametrize("excluded_copy", [False, True])
def test_order_omits_repeated_api_response_timestamps(tmp_path, excluded_copy):
    definition = parse_definition(template_text("openai-reasoning-effort"))
    plan = generate_plan(definition, now=FIXED_NOW)
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            timestamp=FIXED_NOW + timedelta(minutes=index),
            latency_method="client_timer",
            api_reported=ApiReported(response_id=f"response-{index}"),
        )
        for index, run in enumerate(plan.runs[:4])
    ]
    records[0].api_reported = ApiReported(response_id=" response-1 ")
    records[0].timestamp = FIXED_NOW + timedelta(minutes=10)
    if excluded_copy:
        records[0].protocol_deviation = "Recorded twice"

    adherence = order_adherence(Study(tmp_path, definition, plan, records, []))
    assert adherence is not None
    assert (adherence.share, adherence.discordant, adherence.pairs) == (1, 0, 1)
