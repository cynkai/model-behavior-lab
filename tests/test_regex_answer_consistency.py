from pathlib import Path

import pytest

from mblab.analysis import analyze
from mblab.plan import generate_plan
from mblab.schema import ExperimentDefinition, Task
from mblab.study import Study

from .conftest import FIXED_NOW, make_record


@pytest.mark.parametrize(
    ("pattern", "ignore_case", "answers"),
    [
        ("^A$", False, ("A", "a")),
        ("^(?-i:A)$", True, ("A", "a")),
        ("^A  B$", True, ("A  B", "A B")),
    ],
)
def test_task_consistency_preserves_regex_inputs(
    tmp_path: Path,
    definition: ExperimentDefinition,
    pattern: str,
    ignore_case: bool,
    answers: tuple[str, str],
) -> None:
    task = Task.model_validate(
        {
            "id": "R",
            "title": "Return a label",
            "prompt": "Return the requested label.",
            "reference_answer": answers[0],
            "scoring": {"method": "regex", "pattern": pattern, "ignore_case": ignore_case},
        }
    )
    protocol = definition.model_copy(update={"tasks": [task]})
    plan = generate_plan(protocol, now=FIXED_NOW)
    # Repeat the accepted spelling as a control for the answer-frequency denominator.
    records = [
        make_record(protocol, plan, f"A:R:r{rep}", response_text=f"ANSWER: {answer}")
        for rep, answer in enumerate((*answers, answers[0]), start=1)
    ]
    analysis = analyze(Study(tmp_path, protocol, plan, records, []))
    row = analysis.tasks.set_index(["condition_id", "task_id"]).loc[("A", "R")]
    assert (row.n_correct, row.n_scored) == (2, 3)
    assert row.distinct_answers == 2
    assert row.majority_answer_share == pytest.approx(2 / 3)
