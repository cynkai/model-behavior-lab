from decimal import Decimal
from pathlib import Path

import pytest

from mblab.analysis import analyze
from mblab.schema import ExperimentDefinition, RunPlan, Task
from mblab.scoring import parse_numbers, parse_single_decimal, parse_single_number, score_automatic
from mblab.study import Study

from .conftest import make_record, write_records


def numeric_task(expected: float | list[float], tolerance: float = 0) -> Task:
    return Task(
        id="N",
        title="Numeric",
        prompt="Calculate",
        scoring={"method": "numeric", "expected": expected, "abs_tolerance": tolerance},
    )


@pytest.mark.parametrize(
    ("answer", "expected", "correct"),
    [
        (".5", 5, False),
        ("-.5", 5, False),
        ("−.5", -0.5, True),
        ("+5.", 5, True),
        ("23e23", 23, False),
        ("2.3E+1", 23, True),
        ("5e-1", 0.5, True),
        ("-1,234.5", -1234.5, True),
        ("+1,234.5e-2", 12.345, True),
        ("−1,234e+2", -123400, True),
        ("1e400", 1, False),
        ("1e-400", 0, False),
        ("9" * 5000, 9, False),
        ("5.00000000000000000001", 5, False),
        ("9007199254740993", 9007199254740992, False),
        ("0.1", 0.1, True),
        ("1,234 (1234.0)", 1234, True),
        ("1e1000000000", 1, False),
        ("1e-1000000000", 0, False),
    ],
)
def test_study_scores_complete_exact_numbers(answer: str, expected: float, correct: bool) -> None:
    task = numeric_task(expected)
    result = score_automatic(task, f"ANSWER: {answer}")
    assert result.status == "scored" and result.correct is correct


@pytest.mark.parametrize(
    ("answer", "correct"),
    [
        (".2", True),
        (".4", True),
        (".40000000000000000000001", False),
        (".19999999999999999999999", False),
        ("1e1000000000", False),
    ],
)
def test_decimal_tolerance_boundaries(answer: str, correct: bool) -> None:
    task = numeric_task(0.3, 0.1)
    result = score_automatic(task, f"ANSWER: {answer}")
    assert result.correct is correct


@pytest.mark.parametrize(
    ("answer", "expected", "correct"),
    [
        (".5, -.5", [0.5, -0.5], True),
        (".5, -.5", [5, 5], False),
        ("2.3e1, +5.", [23, 5], True),
        ("0.5,123", [0.5, 123], True),
        ("1e2,000", [100, 0], True),
        ("2.3e1,000", [23, 0], True),
        ("-1,234.5e-2,+1,000.25", [-12.345, 1000.25], True),
        ("5, 23", [23, 5], False),
        ("1e-400, 5.000000000000000001", [0, 5], False),
    ],
)
def test_ordered_lists_use_exact_tokens(
    answer: str,
    expected: list[float],
    correct: bool,
) -> None:
    task = numeric_task(expected)
    result = score_automatic(task, f"ANSWER: {answer}")
    assert result.status == "scored" and result.correct is correct


@pytest.mark.parametrize(
    "answer",
    [
        "5 or 5.000000000000000001",
        "1e99999999999999999999",
        "0.5,123",
        "1e2,000",
        "2.3e1,000",
    ],
)
def test_unusable_numbers_are_format_failures(answer: str) -> None:
    task = numeric_task(5)
    result = score_automatic(task, f"ANSWER: {answer}")
    assert result.status == "format_failure" and result.correct is False


@pytest.mark.parametrize(
    ("answer", "canonical"),
    [
        ("265.0", "265"),
        ("1e6", "1e+06"),
        ("1000001", "1000001"),
        ("1.000001e6", "1000001"),
        ("5.000000000000000001", "5.000000000000000001"),
        ("1e-400", "1e-400"),
    ],
)
def test_canonical_answers_preserve_numeric_identity(answer: str, canonical: str) -> None:
    result = score_automatic(numeric_task(5), f"ANSWER: {answer}")
    assert result.canonical == canonical


def test_public_float_parsers_share_complete_tokens() -> None:
    values = parse_numbers("-.5, 2.3e1, +5.")
    assert values == [-0.5, 23.0, 5.0]


def test_single_float_parser_checks_ambiguity_before_rounding() -> None:
    value, _ = parse_single_number("5 or 5.000000000000000001")
    assert value is None


def test_decimal_parser_preserves_repeated_equal_measurements() -> None:
    value, _ = parse_single_decimal("2.3e1 orders (23.)")
    assert value == Decimal(23)


@pytest.mark.parametrize(
    ("expected", "answer", "detail"),
    [
        (1000001, "0", "parsed 0; expected 1000001 ± 0.000001000001"),
        ([1000001, 1000002], "0, 0", "read 0, 0; expected 1000001, 1000002 ± 0.000001000001"),
    ],
)
def test_score_details_preserve_registered_numbers(
    expected: float | list[float],
    answer: str,
    detail: str,
) -> None:
    task = numeric_task(expected, 0.000001000001)
    result = score_automatic(task, f"ANSWER: {answer}")
    assert result.detail == detail


def test_analysis_counts_precise_answers_separately(
    study_dir: Path,
    definition: ExperimentDefinition,
    plan: RunPlan,
) -> None:
    runs = [run for run in plan.runs if run.task_id == "T1" and run.condition_id == "A"]
    answers = ["1000000", "1000001", "1.000001e6"]
    write_records(
        study_dir,
        [
            make_record(definition, plan, run.run_id, response_text=f"ANSWER: {answer}")
            for run, answer in zip(runs, answers, strict=True)
        ],
    )
    result = analyze(Study.load(study_dir))
    row = result.tasks.set_index(["condition_id", "task_id"]).loc[("A", "T1")]
    assert row.distinct_answers == 2 and row.majority_answer_share == pytest.approx(2 / 3)
