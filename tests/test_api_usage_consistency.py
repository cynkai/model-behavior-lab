from decimal import Decimal

import pytest

from mblab.analysis import analyze
from mblab.costs import estimate_costs
from mblab.rates import RateCard, TokenRates
from mblab.schema import ApiReported

from .test_api_response_evidence import study_with_ids


@pytest.mark.parametrize(
    ("counts", "problem"),
    [
        ({"input_tokens": 5, "cached_input_tokens": 6}, "invalid_cached_tokens"),
        ({"output_tokens": 5, "reasoning_tokens": 6}, "inconsistent_usage"),
        ({"input_tokens": 3, "output_tokens": 2, "total_tokens": 6}, "inconsistent_usage"),
        ({"input_tokens": 3, "output_tokens": 2, "total_tokens": 4}, "inconsistent_usage"),
        (
            {"cached_input_tokens": 3, "reasoning_tokens": 2, "total_tokens": 4},
            "inconsistent_usage",
        ),
        ({"input_tokens": 6, "total_tokens": 5}, "inconsistent_usage"),
        ({"output_tokens": 6, "total_tokens": 5}, "inconsistent_usage"),
        ({"cached_input_tokens": 3, "reasoning_tokens": 2, "total_tokens": 5}, None),
        ({"input_tokens": 3, "reasoning_tokens": 2, "total_tokens": 8}, None),
        ({"input_tokens": 3, "cached_input_tokens": 3, "total_tokens": 3}, None),
        ({"output_tokens": 3, "reasoning_tokens": 3, "total_tokens": 3}, None),
        ({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}, None),
        ({"total_tokens": 0}, None),
        ({}, None),
    ],
)
def test_only_provably_inconsistent_token_counts_are_flagged(counts, problem):
    reported = ApiReported(**counts)

    assert reported.usage_problem == problem
    assert reported.model_dump() == counts


def test_contradictory_api_counts_keep_scores_and_raw_evidence(tmp_path):
    study = study_with_ids(tmp_path, ["resp_private", "resp_valid"])
    invalid, valid = study.records
    invalid.api_reported.reasoning_tokens = 900  # exceeds its 20 reported output tokens
    valid.api_reported.reasoning_tokens = 0
    rate = Decimal("1")
    card = RateCard(
        sha256="a" * 64, rates={("returned-model", "default"): TokenRates(rate, rate, rate)}
    )

    analysis = analyze(study)

    assert analysis.conditions.n_correct.sum() == 2
    assert analysis.api.n_api_values.sum() == 2
    assert analysis.api.usage_n.sum() == analysis.api.reasoning_tokens_n.sum() == 1
    assert analysis.api.input_tokens_sum.sum() == 100 and analysis.api.output_tokens_sum.sum() == 20
    rows = analysis.api.set_index("condition_id")
    assert rows.loc[invalid.condition_id].output_tokens_median is None
    assert rows.loc[valid.condition_id].reasoning_tokens_median == 0
    raw = analysis.results.set_index("run_id").loc[invalid.run_id]
    assert (raw.api_reasoning_tokens, raw.api_output_tokens) == (900, 20)
    assert raw.token_usage_problem == "inconsistent_usage"
    pair = analysis.comparisons.query(
        "metric == 'reasoning_tokens_median' and condition_a == @invalid.condition_id "
        "and condition_b == @valid.condition_id"
    ).iloc[0]
    assert (pair.n_a, pair.n_b) == (0, 1)
    warnings = [w for w in analysis.validation.warnings if w.code == "inconsistent_api_usage"]
    assert [w.run_id for w in warnings] == [invalid.run_id]
    assert invalid.api_reported.response_id not in warnings[0].message
    assert estimate_costs(study, card)["total"]["unpriced_reasons"] == {"inconsistent_usage": 1}


def test_partial_usage_can_supply_a_consistent_reasoning_count(tmp_path):
    study = study_with_ids(tmp_path, ["partial"])
    record = study.records[0]
    record.api_reported = ApiReported(cached_input_tokens=3, reasoning_tokens=2, total_tokens=5)

    analysis = analyze(study)

    row = analysis.api.set_index("condition_id").loc[record.condition_id]
    assert (row.reasoning_tokens_median, row.reasoning_tokens_n, row.usage_n) == (2, 1, 0)
    assert row.input_tokens_sum is row.output_tokens_sum is None
    assert not [w for w in analysis.validation.warnings if w.code == "inconsistent_api_usage"]
