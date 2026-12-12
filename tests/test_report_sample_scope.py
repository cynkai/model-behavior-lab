from pathlib import Path

import pytest

from mblab.analysis import analyze
from mblab.report import render_report
from mblab.schema import ManualGrade

from .conftest import FIXED_NOW
from .test_api_response_evidence import study_with_ids


def test_api_report_scopes_partial_custom_task_collection(tmp_path: Path) -> None:
    # Given a one-task API study with only one of its planned runs recorded.
    study = study_with_ids(tmp_path, ["resp_one"])
    assert len(study.definition.tasks) == 1
    assert len(study.records) < len(study.plan.runs)

    # When its report is rendered.
    text = render_report(analyze(study), study, now=FIXED_NOW)

    # Then the interpretation describes observed tasks without inventing six tasks.
    interpretation = text.split("## 7. Interpretation", 1)[1].split("## 8.", 1)[0]
    assert "observed tasks" in interpretation
    assert "six tasks" not in interpretation


@pytest.mark.parametrize("status", ["error", "refused", "incomplete"])
def test_report_explains_pending_manual_success_denominator(tmp_path: Path, status: str) -> None:
    # Given one passing grade, one pending grade, and one noncompleted run per condition.
    study = study_with_ids(tmp_path, [f"resp_{i}" for i in range(9)], manual=True)
    condition = study.records[0].condition_id
    study.records = [record for record in study.records if record.condition_id == condition]
    passed, pending, failed = study.records
    study.records = [passed, pending, failed.model_copy(update={"response_status": status})]
    study.grades = [
        ManualGrade(
            run_id=passed.run_id,
            points=1,
            max_points=1,
            grader_id="grader",
            blind=True,
            graded_at=FIXED_NOW,
        )
    ]

    # When the analysis and report are produced from those recorded outcomes.
    analysis = analyze(study)
    text = render_report(analysis, study, now=FIXED_NOW)

    # Then the 1/2 success rate excludes the pending grade, but includes the failed run.
    row = analysis.conditions.set_index("condition_id").loc[condition]
    assert (row.n_included, row.n_pending_manual, row.n_not_completed) == (3, 1, 1)
    assert row.success_rate == 0.5
    results = text.split("## 6. Results", 1)[1].split("## 7.", 1)[0]
    assert "| 1/2 (50%) |" in results
    assert "Responses awaiting manual grading: 1." in results
    method = text.split("## 5. Evaluation method", 1)[1].split("## 6.", 1)[0]
    assert "awaiting manual grading are excluded from this denominator" in method
    assert "Errors, refusals, and incomplete responses count as failures" in method


def test_report_does_not_claim_unblinded_grade_used_a_blind_sheet(tmp_path: Path) -> None:
    # Given a valid manually graded response whose grader saw condition information.
    study = study_with_ids(tmp_path, ["resp_one"], manual=True)
    study.grades = [
        ManualGrade(
            run_id=study.records[0].run_id,
            points=1,
            max_points=1,
            grader_id="grader",
            blind=False,
            graded_at=FIXED_NOW,
        )
    ]

    # When its report is rendered.
    analysis = analyze(study)
    text = render_report(analysis, study, now=FIXED_NOW)

    # Then it includes the grade without claiming that manual grading was blinded.
    assert analysis.conditions.n_scored.sum() == 1
    method = text.split("## 5. Evaluation method", 1)[1].split("## 6.", 1)[0]
    assert "are graded by hand from a blind sheet" not in method
    assert "The analysis also accepts unblinded grades" in method
