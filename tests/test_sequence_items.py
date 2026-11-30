from __future__ import annotations

import pytest

from mblab.schema import ExperimentDefinition, Task
from mblab.scoring import find_sequence, score_automatic


@pytest.mark.parametrize(
    ("items", "answer", "status", "correct"),
    [
        (["New York", "York"], "New York", "format_failure", False),
        (["New York", "York"], "New York, York", "scored", True),
        (["New York", "York"], "York, New York", "scored", False),
        (["New York", "York"], "New York, York, York", "format_failure", False),
        (["New", "New York"], "New York", "format_failure", False),
        (["New", "New York"], "New, New York", "scored", True),
        (["New York", "York City"], "New York City", "format_failure", False),
        (["New York", "York City"], "New York, York City", "scored", True),
        (
            ["New York City", "New York", "York"],
            "New York City; New York; York",
            "scored",
            True,
        ),
        (["New York", "York"], "new\t YORK, york", "scored", True),
        (["서울 시", "시"], "서울\t시, 시", "scored", True),
        (["서울 시", "시"], "서울 시", "format_failure", False),
        (["New York", "York"], "New York, Yorkshire", "format_failure", False),
        (["New York", "York"], "New York2, York", "format_failure", False),
        (["New York", "York"], "1. New York and 2. York.", "scored", True),
    ],
)
def test_sequence_mentions_do_not_overlap(
    items: list[str], answer: str, status: str, correct: bool
) -> None:
    task = Task(
        id="S",
        title="Order cities",
        prompt="Return the cities in order.",
        scoring={"method": "sequence", "expected": items},
    )

    result = score_automatic(task, f"ANSWER: {answer}")

    assert result.status == status
    assert result.correct is correct


def test_sequence_matching_preserves_registered_names_and_multiline_spacing() -> None:
    order, detail = find_sequence("NEW\nYORK, then york", ["New York", "York"])

    assert order == ["New York", "York"]
    assert detail == "each item named once"


def test_sequence_definition_accepts_distinct_mentions_of_overlapping_names(
    definition: ExperimentDefinition,
) -> None:
    data = definition.model_dump()
    data["tasks"] = [
        {
            "id": "S",
            "title": "Order cities",
            "prompt": "Put New York before York.",
            "reference_answer": "New York, York",
            "scoring": {"method": "sequence", "expected": ["New York", "York"]},
            "answer_examples": {
                "correct": ["new york and YORK"],
                "incorrect": ["York, New York"],
                "unreadable": ["New York", "New York, York, York"],
            },
        }
    ]

    registered = ExperimentDefinition.model_validate(data)

    assert registered.task("S").reference_answer == "New York, York"
