from __future__ import annotations

import pytest

from mblab.analysis import analyze
from mblab.report import render_report
from mblab.study import Study

from .conftest import FIXED_NOW
from .test_api_response_evidence import study_with_ids


@pytest.mark.parametrize("api", [False, True], ids=["manual-ui", "official-api"])
@pytest.mark.parametrize("status", ["completed", "incomplete", "refused", "error"])
def test_unscored_report_keeps_available_observations(tmp_path, manual_study, api, status):
    study = (
        study_with_ids(tmp_path, ["resp_unscored"], manual=True)
        if api
        else Study.load(manual_study)
    )
    record = study.records[0].model_copy(update={"response_status": status})
    study.records = [record]
    analysis = analyze(study)
    assert not analysis.validation.errors
    assert analysis.has_data and not analysis.has_scored_data

    report = render_report(analysis, study, now=FIXED_NOW)
    results = report.split("## 6. Results", 1)[1].split("## 7. Interpretation", 1)[0]
    assert "Accuracy is unavailable until an included response has a score" in results
    assert "No observations have been recorded" not in report
    assert "No included observations" not in report
    assert (
        f"Included observations with incomplete, refused or error responses: "
        f"{int(status != 'completed')}." in results
    )
    assert "### 6.2 Condition comparison" in results
    assert "| 0/0 | — | — |" in results
    success = "— (0/0)" if status == "completed" else "0/1 (0%)"
    assert f"| 0/0 | — | — | {success} |" in results
    assert f"Responses awaiting manual grading: {int(status == 'completed')}." in results
    method = "client timer" if api else "manual stopwatch"
    assert f"| {record.condition_id} | {method} | 1 | 10.0 s |" in results
    if api:
        assert "### 6.4 Values reported by the API" in results
        assert "returned-model (1)" in results
        assert "100 / 20 (n=1)" in results
    else:
        assert "### 6.4 Client-displayed model labels" in results
        row = analysis.labels.set_index("condition_id").loc[record.condition_id]
        assert row.sum() == 1
    repetition = results.split("### 6.8 Repetition consistency", 1)[1].split("### 6.9", 1)[0]
    assert "No scored responses are available to assess repetition consistency" in repetition
    assert "| Cond. |" not in repetition


def test_empty_report_does_not_claim_recorded_unscored_observations(study_dir):
    study = Study.load(study_dir)
    report = render_report(analyze(study), study, now=FIXED_NOW)
    assert "No observations have been recorded yet" in report
    assert "Accuracy is unavailable until an included response has a score" not in report
    assert "### 6.8" not in report
