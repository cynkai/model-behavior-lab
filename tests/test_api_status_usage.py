import csv
import json

import pytest
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.study import save_plan, write_jsonl

from .test_api_response_evidence import study_with_ids


def test_unusable_outcomes_preserve_measured_zero_usage(tmp_path):
    study = study_with_ids(tmp_path, ["unique", "partial", "shared", "shared"])
    for record in study.records:
        record.api_reported.status = "failed"
    study.records[0].api_reported.input_tokens = 0
    study.records[0].api_reported.output_tokens = 0
    study.records[1].api_reported.output_tokens = None

    analysis = analyze(study)

    assert not analysis.has_data
    assert analysis.has_api_usage
    assert analysis.api.usage_n.sum() == 1
    rows = analysis.api.set_index("condition_id")
    unique = rows.loc[study.records[0].condition_id]
    assert unique.input_tokens_sum == 0
    assert unique.output_tokens_sum == 0
    assert rows.loc[rows.usage_n == 0, ["input_tokens_sum", "output_tokens_sum"]].isna().all().all()


def test_missing_condition_usage_preserves_integer_totals_in_analysis_json(tmp_path):
    study = study_with_ids(tmp_path, ["unique"])
    record = study.records[0]
    record.api_reported.input_tokens = 2**53 + 1

    rows = analyze(study).to_dict()["api_reported"]

    assert {row["condition_id"]: row["input_tokens_sum"] for row in rows} == {
        condition.id: (2**53 + 1 if condition.id == record.condition_id else None)
        for condition in study.definition.conditions
    }


@pytest.mark.parametrize("fmt", ["json", "csv"])
def test_export_preserves_integer_and_missing_token_counts(tmp_path, fmt):
    study = study_with_ids(tmp_path, ["counted", "missing"])
    counted, missing = study.records
    counted.api_reported.input_tokens = 2**53 + 1
    missing.api_reported.input_tokens = None
    (tmp_path / "experiment.yaml").write_text(study.definition.model_dump_json(), encoding="utf-8")
    save_plan(study.require_plan(), study.plan_path)
    write_jsonl(study.records_path, study.records)

    result = CliRunner().invoke(app, ["export", "-s", str(tmp_path), "--format", fmt])

    assert result.exit_code == 0, result.output
    path = tmp_path / "exports" / f"results.{fmt}"
    if fmt == "csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            values = {row["run_id"]: row["api_input_tokens"] for row in csv.DictReader(handle)}
        assert values == {counted.run_id: str(2**53 + 1), missing.run_id: ""}
    else:
        values = {row["run_id"]: row["api_input_tokens"] for row in json.loads(path.read_text())}
        assert values == {counted.run_id: 2**53 + 1, missing.run_id: None}
