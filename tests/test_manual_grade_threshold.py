from __future__ import annotations

import pytest

from mblab.schema import ExperimentDefinition, ManualGrade, ManualScoring, RunPlan, RunRecord, Task
from mblab.scoring import ScoreResult, score_record

from .conftest import FIXED_NOW, make_record


@pytest.fixture
def record(definition: ExperimentDefinition, plan: RunPlan) -> RunRecord:
    return make_record(definition, plan, "A:T1:r1")


def _score(record: RunRecord, points: list[float], rule: ManualScoring) -> ScoreResult:
    task = Task(id="T1", title="Explain", prompt="Explain X.", scoring=rule)
    grades = [
        ManualGrade(
            run_id=record.run_id,
            points=value,
            max_points=rule.max_points,
            grader_id=f"grader-{index}",
            blind=True,
            graded_at=FIXED_NOW,
        )
        for index, value in enumerate(points)
    ]
    return score_record(task, record, grades)


@pytest.mark.parametrize(
    ("points", "threshold", "correct"),
    [
        ([1.2, 2.4], 1.8, True),
        ([1.2, 2.4], 1.8000000000000003, False),
        ([1.0, 0.9999999999999999], 1.0, False),
        ([0.0, 0.0, 1.0], 0.3333333333333333, True),
    ],
)
def test_decimal_mean_respects_inclusive_threshold(
    record: RunRecord, points: list[float], threshold: float, correct: bool
) -> None:
    rule = ManualScoring(method="manual", rubric="Explain", max_points=3, pass_threshold=threshold)
    result = _score(record, points, rule)
    assert result.correct is correct


@pytest.mark.parametrize(
    ("points", "threshold", "relation"),
    [
        ([1.0, 0.9999999999999999], 1.0, "below"),
        ([0.0, 0.0, 1.0], 0.3333333333333333, "above"),
        ([0.0, 5e-324], 5e-324, "below"),
    ],
)
def test_detail_distinguishes_mean_that_rounds_to_threshold(
    record: RunRecord, points: list[float], threshold: float, relation: str
) -> None:
    rule = ManualScoring(method="manual", rubric="Explain", max_points=3, pass_threshold=threshold)
    result = _score(record, points, rule)
    assert f"exact mean {relation} the pass threshold" in result.detail


@pytest.mark.parametrize("maximum", [1e308, 5e-324])
def test_normalized_score_preserves_extreme_scale(record: RunRecord, maximum: float) -> None:
    rule = ManualScoring(
        method="manual", rubric="All points", max_points=maximum, pass_threshold=maximum
    )

    result = _score(record, [0.0, maximum], rule)
    assert result.score == 0.5
    assert result.correct is False
