from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.plan import generate_plan, plan_integrity_errors
from mblab.study import StudyError, load_plan, parse_definition

from .conftest import FIXED_NOW
from .test_numeric_rubric_precision import _definition


@pytest.mark.parametrize(
    ("rule", "answer", "field", "lossy"),
    [
        ("{method: numeric, expected: 1}", "1", "expected", "1.0000000000000001"),
        ("{method: numeric, expected: [1, 2]}", "1, 2", "expected", "[1, 1.99999999999999999]"),
        (
            "{method: numeric, expected: 1, abs_tolerance: 0.1}",
            "1",
            "abs_tolerance",
            "0.099999999999999999",
        ),
        (
            "{method: manual, rubric: Check, max_points: 2, pass_threshold: 1}",
            "1",
            "pass_threshold",
            "1.0000000000000001",
        ),
    ],
)
def test_plan_rejects_changed_decimal_even_when_rounding_would_restore_its_hash(
    tmp_path: Path, rule: str, answer: str, field: str, lossy: str
) -> None:
    text = _definition(rule, answer)
    (tmp_path / "experiment.yaml").write_text(text)
    plan = generate_plan(parse_definition(text), now=FIXED_NOW)
    path = tmp_path / "plan.json"
    data = plan.model_dump(mode="json")
    scoring = data["definition_snapshot"]["tasks"][0]["scoring"]
    expected = scoring[field]
    scoring[field] = "TOKEN"
    template = json.dumps(data)
    path.write_text(template.replace('"TOKEN"', lossy))
    with pytest.raises(StudyError, match=field):
        load_plan(path)
    result = CliRunner().invoke(app, ["template", "-s", str(tmp_path)])
    assert result.exit_code == 2 and field in result.output
    assert not (tmp_path / "exports").exists()

    literal = json.dumps(expected).replace("1.0", "1.000").replace("0.1", "0.100")
    path.write_text(template.replace('"TOKEN"', literal))
    restored = load_plan(path)
    assert restored == plan and not plan_integrity_errors(restored)
