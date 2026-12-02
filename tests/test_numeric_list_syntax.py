from __future__ import annotations

import pytest

from mblab.schema import ExperimentDefinition, Task
from mblab.scoring import score_automatic


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("(37,130)", [37, 130]),
        ("[37,130]", [37, 130]),
        ("It prints (37,130).", [37, 130]),
        ("The result (in minutes) is [37,130].", [37, 130]),
        ("(37, 130)", [37, 130]),
        ("(37,130, 7)", [37, 130, 7]),
        ("[37,130, 7]", [37, 130, 7]),
        ("(37 ,130, 7)", [37, 130, 7]),
        ("[37,130 , 7]", [37, 130, 7]),
        ("(37,130, 7)", [37130, 7]),
        ("(1, 2,3)", [1, 2, 3]),
        ("(1,000, 2,000)", [1000, 2000]),
        ("[1,000, 2,000]", [1000, 2000]),
        ("(1,000,2,000)", [1, 0, 2, 0]),
        ("(1,000,2,000)", [1000, 2000]),
        ("(−.5,1.30e2)", [-0.5, 130]),
        ("37 and 130", [37, 130]),
        ("1,000 and 2,000", [1000, 2000]),
        ("(1,234) and 5", [1234, 5]),
        ("(1,234), (5,678)", [1234, 5678]),
    ],
)
def test_list_syntax_preserves_each_numeric_value(answer: str, expected: list[float]) -> None:
    task = Task(
        id="N",
        title="Tuple",
        prompt="Return the numbers.",
        scoring={"method": "numeric", "expected": expected},
    )
    result = score_automatic(task, f"ANSWER: {answer}")
    assert result.status == "scored"
    assert result.correct is True


@pytest.mark.parametrize(
    "answer",
    ["(130,37)", "(37,131)", "(37,130,7)", "(37,130) plus 7", "7 before [37,130]"],
)
def test_other_values_orders_and_extra_numbers_do_not_pass(answer: str) -> None:
    task = Task(
        id="N",
        title="Tuple",
        prompt="Return the numbers.",
        scoring={"method": "numeric", "expected": [37, 130]},
    )
    assert score_automatic(task, f"ANSWER: {answer}").correct is False


@pytest.mark.parametrize("answer", ["1,234", "(1,234)", "[1,234]"])
def test_scalar_rules_keep_thousands_separators(answer: str) -> None:
    task = Task(
        id="N",
        title="Scalar",
        prompt="Return the number.",
        scoring={"method": "numeric", "expected": 1234},
    )
    assert score_automatic(task, f"ANSWER: {answer}").correct is True


def test_compact_reference_answer_loads_with_the_definition(
    definition: ExperimentDefinition,
) -> None:
    data = definition.model_dump()
    data["tasks"] = [
        {
            "id": "N",
            "title": "Tuple",
            "prompt": "Return the numbers.",
            "reference_answer": "(37,130)",
            "scoring": {"method": "numeric", "expected": [37, 130]},
        }
    ]
    loaded = ExperimentDefinition.model_validate(data)
    assert loaded.task("N").reference_answer == "(37,130)"
