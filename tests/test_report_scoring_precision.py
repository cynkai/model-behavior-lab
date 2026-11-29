from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.plan import generate_plan
from mblab.report import scoring_text
from mblab.schema import ExperimentDefinition, ManualGrade, Task
from mblab.scoring import score_record
from mblab.study import save_plan, template_text

from .conftest import FIXED_NOW, make_record

NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


@pytest.mark.parametrize(
    ("expected", "tolerance"),
    [
        (1000001, 0),
        (1.23456789, 0.123456789),
        ([1000000, 1000001], 0.00000123456789),
        ([0.000000123456789, 1.23456789e20], 1.23456789e-20),
        ([37, 13], 0.5),
    ],
)
def test_cli_report_preserves_registered_numbers(
    tmp_path: Path, expected: float | list[float], tolerance: float
) -> None:
    # Given a registered numeric rule whose digits affect scoring.
    data = yaml.safe_load(template_text())
    data["tasks"] = [
        {
            "id": "N1",
            "title": "Numeric precision",
            "prompt": "Return the registered numbers.",
            "reference_answer": str(expected),
            "scoring": {"method": "numeric", "expected": expected, "abs_tolerance": tolerance},
        }
    ]
    definition = ExperimentDefinition.model_validate(data)
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    save_plan(generate_plan(definition, now=FIXED_NOW), tmp_path / "plan.json")

    # When the actual report command writes the study report.
    result = CliRunner().invoke(app, ["report", "-s", str(tmp_path)])

    # Then every displayed target and nonzero tolerance retains its evaluated value.
    assert result.exit_code == 0, result.output
    report = (tmp_path / "reports" / "report.md").read_text(encoding="utf-8")
    row = next(line for line in report.splitlines() if line.startswith("| N1 |"))
    displayed = [Decimal(number) for number in NUMBER.findall(row.split("|")[4])]
    targets = expected if isinstance(expected, list) else [expected]
    registered = [*targets, tolerance] if tolerance else targets
    assert displayed == [Decimal(str(value)) for value in registered]


@pytest.mark.parametrize(
    ("maximum", "threshold"), [(1000001, 1000000.5), (1.23456789, 1.23456788), (2, 1.5)]
)
def test_manual_report_preserves_scale_and_threshold(maximum: float, threshold: float) -> None:
    # Given a manual scale and threshold with significant fractional or integer digits.
    task = Task.model_validate(
        {
            "id": "M1",
            "title": "Manual",
            "prompt": "Explain.",
            "scoring": {
                "method": "manual",
                "rubric": "Complete explanation",
                "max_points": maximum,
                "pass_threshold": threshold,
            },
        }
    )

    # When the report renders the registered scoring rule.
    text = scoring_text(task)

    # Then both boundaries keep their full values.
    assert [Decimal(number) for number in NUMBER.findall(text)] == [
        Decimal(str(maximum)),
        Decimal(str(threshold)),
    ]


@pytest.mark.parametrize(
    ("points", "maximum"), [(1000000.25, 1000001), (1.23456788, 1.23456789), (1.5, 2)]
)
def test_manual_score_detail_preserves_mean_and_scale(
    definition: ExperimentDefinition, points: float, maximum: float
) -> None:
    # Given one grade whose displayed mean must remain distinguishable from its scale.
    plan = generate_plan(definition, now=FIXED_NOW)
    record = make_record(definition, plan, "A:T1:r1")
    task = Task.model_validate(
        {
            "id": "T1",
            "title": "Manual",
            "prompt": "Explain.",
            "scoring": {
                "method": "manual",
                "rubric": "Complete explanation",
                "max_points": maximum,
                "pass_threshold": maximum,
            },
        }
    )
    grade = ManualGrade(
        run_id=record.run_id,
        points=points,
        max_points=maximum,
        grader_id="grader",
        blind=True,
        graded_at=FIXED_NOW,
    )

    # When the grade is scored.
    result = score_record(task, record, [grade])

    # Then the human-readable detail agrees with the mean used for the failed threshold.
    assert result.correct is False
    assert [Decimal(number) for number in NUMBER.findall(result.detail)] == [
        Decimal(str(points)),
        Decimal(str(maximum)),
        Decimal(1),
    ]
