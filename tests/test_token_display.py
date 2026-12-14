"""Integer counts can have fractional quartiles, medians and differences."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.formatting import interval_text, tokens
from mblab.stats import Interval
from mblab.study import save_plan, write_jsonl

from .test_api_response_evidence import study_with_ids


@pytest.fixture
def fractional_usage(tmp_path):
    study = study_with_ids(tmp_path, [f"response-{i}" for i in range(6)])
    condition = study.records[0].condition_id
    records = [r for r in study.records if r.condition_id == condition]
    for n, record in enumerate(records):
        record.api_reported.reasoning_tokens = n
        record.api_reported.output_tokens = 20 + n
    (tmp_path / "experiment.yaml").write_text(study.definition.model_dump_json(), encoding="utf-8")
    save_plan(study.require_plan(), study.plan_path)
    write_jsonl(study.records_path, records)
    return tmp_path, condition


def test_fractional_token_summary_matches_claims_cli_and_report(fractional_usage):
    root, condition = fractional_usage
    result = CliRunner().invoke(
        app,
        ["analyze", "-s", str(root), "--json", str(root / "analysis.json")],
        env={"COLUMNS": "300"},
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((root / "analysis.json").read_bytes())
    summary = next(row for row in payload["api_reported"] if row["condition_id"] == condition)
    assert summary["reasoning_tokens_median"] == 0.5
    assert summary["reasoning_tokens_q1"] == 0.25
    assert summary["reasoning_tokens_q3"] == 0.75
    assert summary["output_tokens_median"] == 20.5
    assert any("median reported reasoning tokens 0.5 (n=2)" in c["text"] for c in payload["claims"])
    assert "0.5 [0.25–0.75]" in result.output

    result = CliRunner().invoke(app, ["report", "-s", str(root)])
    assert result.exit_code == 0, result.output
    text = (root / "reports" / "report.md").read_text(encoding="utf-8")
    assert "0.5 [0.25–0.75] (n=2) | 20.5 | 200 / 41 (n=2)" in text
    assert "median reported reasoning tokens 0.5 (n=2)" in text


def test_dashboard_preserves_fractional_token_summaries(monkeypatch, fractional_usage):
    from .test_dashboard import _app, _goto

    root, condition = fractional_usage
    at = _goto(_app(monkeypatch, root), "Condition comparison")
    table = next(d.value for d in at.dataframe if "reasoning tokens median" in d.value.columns)
    row = table.set_index("condition").loc[condition]
    assert row["reasoning tokens median"] == "0.5"
    assert row["Q1–Q3"] == "0.25–0.75"


def test_token_differences_keep_halves_and_small_bound_signs():
    assert interval_text(Interval(-1.5, -1000.25, -0.002), "tokens") == (
        "−1.5 tokens [−1,000.25, −0.002]"
    )
    assert interval_text(Interval(2.5, -0.0, 10), "tokens") == "+2.5 tokens [0, +10]"


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "0"),
        (1000.0, "1,000"),
        (1234.75, "1,234.75"),
        (2**53 + 1, "9,007,199,254,740,993"),
        (None, "—"),
    ],
)
def test_token_display_distinguishes_counts_and_missing_values(value, expected):
    assert tokens(value) == expected
