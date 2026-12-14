from __future__ import annotations

from decimal import Decimal

import pytest
import yaml

from mblab.agreement import summarize_agreement
from mblab.analysis import analyze, build_results
from mblab.api_trend import summarize_api_trend
from mblab.costs import estimate_costs
from mblab.exchange import import_file
from mblab.grading import export_blind_sheet
from mblab.plan import generate_plan
from mblab.rates import RateCard, TokenRates
from mblab.records import included_completions
from mblab.schema import ApiReported
from mblab.study import Study, StudyError, parse_definition, template_text
from mblab.validate import validate_study

from .conftest import FIXED_NOW, make_record


def study_with_ids(tmp_path, response_ids, *, manual=False):
    data = yaml.safe_load(template_text("openai-reasoning-effort"))
    data["demo"] = True
    data["tasks"] = [data["tasks"][0]]
    if manual:
        data["tasks"][0].pop("answer_examples", None)
        data["tasks"][0]["scoring"] = {
            "method": "manual",
            "rubric": "1 = correct; 0 = incorrect",
            "max_points": 1,
            "pass_threshold": 1,
        }
    definition = parse_definition(yaml.safe_dump(data))
    plan = generate_plan(definition, now=FIXED_NOW)
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            data_origin="synthetic",
            latency_method="client_timer",
            confounders={},
            api_reported=ApiReported(
                response_id=response_id,
                model="returned-model",
                service_tier="default",
                input_tokens=100,
                cached_input_tokens=0,
                output_tokens=20,
            ),
        )
        for run, response_id in zip(plan.runs, response_ids, strict=False)
    ]
    return Study(tmp_path, definition, plan, records, [])


def duplicate_errors(study):
    return [
        issue for issue in validate_study(study).errors if issue.code == "duplicate_api_response"
    ]


def test_duplicate_ids_withhold_all_copies_from_scoring_and_usage(tmp_path):
    study = study_with_ids(tmp_path, ["resp_same", " resp_same ", "resp_distinct"])
    analysis = analyze(study)
    assert list(analysis.included.run_id) == [study.records[2].run_id]
    assert list(build_results(study).run_id) == [study.records[2].run_id]
    assert analysis.conditions.n_scored.sum() == 1
    assert analysis.api.input_tokens_sum.sum() == 100
    assert analysis.api.output_tokens_sum.sum() == 20
    assert list(analysis.left_out.values()) == [[r.run_id for r in study.records[:2]]]
    assert len(duplicate_errors(study)) == 1
    assert "resp_same" not in duplicate_errors(study)[0].message


@pytest.mark.parametrize("ids", [[None, None], ["", "  "], ["resp_a", "resp_b"]])
def test_identical_answers_without_duplicate_ids_remain_distinct(tmp_path, ids):
    study = study_with_ids(tmp_path, ids)
    assert study.records[0].response_text == study.records[1].response_text
    assert len(analyze(study).included) == 2
    assert len(list(included_completions(study))) == 2
    assert not duplicate_errors(study)


def test_protocol_excluded_copy_does_not_invalidate_included_observation_or_hide_cost(tmp_path):
    study = study_with_ids(tmp_path, ["resp_same", " resp_same "])
    study.records[1] = study.records[1].model_copy(update={"protocol_deviation": "wrong settings"})
    assert list(analyze(study).included.run_id) == [study.records[0].run_id]
    assert [r.run_id for r in included_completions(study)] == [study.records[0].run_id]
    assert not duplicate_errors(study)
    card = RateCard(
        sha256="a" * 64,
        rates={("returned-model", "default"): TokenRates(Decimal(1), Decimal(1), Decimal(1))},
    )
    costs = estimate_costs(study, card)
    assert costs["unplaced_records"] == 0
    assert costs["total"]["recorded_runs"] == 2
    assert costs["total"]["priced_runs"] == 0
    assert costs["total"]["unpriced_reasons"] == {"duplicate_response": 2}


@pytest.mark.parametrize("invalid", ["unknown_run", "identity_conflict", "duplicate_run"])
def test_unplaced_copy_does_not_contaminate_valid_observation(tmp_path, invalid):
    study = study_with_ids(tmp_path, ["resp_same", " resp_same "])
    if invalid == "unknown_run":
        study.records[1] = study.records[1].model_copy(update={"run_id": "unplanned"})
    elif invalid == "identity_conflict":
        study.records[1] = study.records[1].model_copy(update={"repetition": 99})
    else:
        study.records.append(study.records[1])
    assert list(analyze(study).included.run_id) == [study.records[0].run_id]
    assert not duplicate_errors(study)


def test_incomplete_duplicate_is_not_a_separate_observation(tmp_path):
    study = study_with_ids(tmp_path, ["resp_same", "resp_same"])
    study.records[1] = study.records[1].model_copy(update={"response_status": "incomplete"})
    assert analyze(study).included.empty
    assert not list(included_completions(study))
    assert duplicate_errors(study)


def test_duplicate_responses_are_ineligible_for_manual_grading_and_agreement(tmp_path):
    study = study_with_ids(tmp_path, ["resp_same", "resp_same"], manual=True)
    assert not list(included_completions(study))
    assert summarize_agreement(study)[0].eligible_runs == 0
    with pytest.raises(StudyError, match="no completed responses"):
        export_blind_sheet(study)
    study.records.append(
        study_with_ids(tmp_path, [None, None, "resp_unique"], manual=True).records[2]
    )
    sheet, key, count = export_blind_sheet(study)
    assert count == 1
    assert sheet.is_file() and key.is_file()
    assert summarize_agreement(study)[0].eligible_runs == 1


@pytest.mark.parametrize("excluded_indices", [[], [1], [0, 1]])
def test_billing_usage_omits_all_placed_duplicates_but_keeps_unique_deviations(
    tmp_path, excluded_indices
):
    study = study_with_ids(tmp_path, ["resp_same", " resp_same ", "resp_unique"])
    for index in [*excluded_indices, 2]:
        study.records[index] = study.records[index].model_copy(
            update={"protocol_deviation": "wrong settings"}
        )
    analysis = analyze(study)
    assert analysis.api.usage_n.sum() == 1
    assert analysis.api.input_tokens_sum.sum() == 100
    assert analysis.api.output_tokens_sum.sum() == 20
    assert len(analysis.included) == (1 if excluded_indices == [1] else 0)
    warnings = [w for w in validate_study(study).warnings if w.code == "duplicate_api_usage"]
    assert bool(warnings) == bool(excluded_indices)
    assert all("resp_same" not in warning.message for warning in warnings)


def test_partial_api_values_have_consistent_coverage_without_status(tmp_path):
    reported = [
        ApiReported(model="example-model", reasoning_tokens=0),
        ApiReported(response_id="private-response-id"),
        ApiReported(refusal="private-refusal"),
        ApiReported(input_tokens=0, output_tokens=0),
        ApiReported(status="completed"),
        ApiReported(model=None),
        None,
        ApiReported(error="excluded error"),
    ]
    study = study_with_ids(tmp_path, [None] * len(reported))
    for record, values in zip(study.records, reported, strict=True):
        record.api_reported = values
    study.records[-1].protocol_deviation = "wrong settings"

    analysis = analyze(study)
    assert sum(analysis.api.n_included) == 7
    assert sum(analysis.api.n_api_values) == 5
    assert sum(analysis.api.reasoning_tokens_n) == 1
    limitations = [item.text for item in analysis.limitations]
    assert "2 included run(s) carry no API-reported values." in limitations
    assert any("no reasoning-token count for 4 run(s)" in line for line in limitations)
    warnings = [w.message for w in analysis.validation.warnings if w.code == "missing_api_values"]
    assert len(warnings) == 1
    assert all(study.records[i].run_id in warnings[0] for i in (5, 6))
    assert not any(study.records[i].run_id in warnings[0] for i in range(5))
    assert "private-response-id" not in str(analysis.to_dict())
    assert "private-refusal" not in str(analysis.to_dict())


@pytest.mark.parametrize(
    ("provider", "accepted"),
    [
        ("completed", {"completed", "refused"}),
        ("incomplete", {"incomplete"}),
        ("failed", {"error"}),
        ("in_progress", set()),
        ("", set()),
        (None, {"completed", "refused", "incomplete", "error"}),
    ],
)
def test_api_import_accepts_only_compatible_record_outcomes(tmp_path, provider, accepted):
    outcomes = ["completed", "refused", "incomplete", "error"]
    study = study_with_ids(tmp_path, [None] * len(outcomes))
    for record, outcome in zip(study.records, outcomes, strict=True):
        record.api_reported.status = provider
        record.response_status = outcome
    path = tmp_path / "responses.jsonl"
    path.write_text("\n".join(r.model_dump_json() for r in study.records), encoding="utf-8")

    result = import_file(study, path)

    assert {record.response_status for record in result.records} == accepted
    assert len(result.errors) == len(outcomes) - len(accepted)


def test_api_import_requires_at_least_one_reported_field(tmp_path):
    study = study_with_ids(tmp_path, [None, None])
    empty, measured = study.records
    empty.api_reported = ApiReported()
    measured.api_reported = ApiReported(output_tokens=0)
    path = tmp_path / "responses.jsonl"
    path.write_text("\n".join(r.model_dump_json() for r in study.records), encoding="utf-8")

    result = import_file(study, path)

    assert result.records == [measured]
    assert len(result.errors) == 1 and empty.run_id in result.errors[0]


def test_whitespace_only_provider_fields_do_not_count_as_measurements(tmp_path):
    study = study_with_ids(tmp_path, ["a", "b"])
    blank, measured = study.records
    blank.api_reported = ApiReported(model=" ", response_id="\t", reasoning_effort="\u3000")
    measured.api_reported = ApiReported(model=" ", input_tokens=0, output_tokens=0)
    path = tmp_path / "responses.json"
    path.write_text("[" + blank.model_dump_json() + "," + measured.model_dump_json() + "]")
    result = import_file(study, path)
    assert result.records == [measured]
    assert len(result.errors) == 1 and blank.run_id in result.errors[0]
    analysis = analyze(study)
    assert analysis.api.n_api_values.sum() == analysis.api.usage_n.sum() == 1
    assert any(i.code == "missing_api_values" for i in analysis.validation.warnings)
    assert blank.api_reported.model_dump()["response_id"] == "\t"


def test_stored_status_conflict_is_invalid_for_performance_and_grading(tmp_path):
    study = study_with_ids(tmp_path, ["resp_unique", "resp_valid"], manual=True)
    invalid, valid = study.records
    invalid.api_reported.status = "failed"
    invalid.api_reported.error = "private provider error"

    analysis = analyze(study)

    assert analysis.coverage.invalid_rows == 1
    assert analysis.coverage.readable_rows == 2
    assert list(analysis.results.run_id) == [valid.run_id]
    assert [r.run_id for r in included_completions(study)] == [valid.run_id]
    assert analysis.grading_agreement[0].eligible_runs == 1
    errors = [e for e in analysis.validation.errors if e.code == "api_status_mismatch"]
    assert len(errors) == 1 and invalid.run_id in errors[0].message
    assert invalid.api_reported.error not in errors[0].message
    with pytest.raises(StudyError, match="api_status_mismatch"):
        summarize_api_trend(study)


def test_status_conflict_on_duplicate_row_counts_only_once_as_invalid(tmp_path):
    study = study_with_ids(tmp_path, ["resp_same", "resp_same"])
    study.records[0].api_reported.status = "failed"

    analysis = analyze(study)

    assert analysis.coverage.invalid_rows == sum(map(len, analysis.left_out.values())) == 2
    assert analysis.included.empty
    assert analysis.api.usage_n.sum() == 0
