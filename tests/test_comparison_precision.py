from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.formatting import interval_text
from mblab.plan import generate_plan
from mblab.stats import Interval
from mblab.study import parse_definition, save_plan, template_text

from .conftest import FIXED_NOW, make_record, write_records


@pytest.mark.parametrize(
    ("interval", "unit", "expected"),
    [
        (Interval(0.016, 0.01, 0.02), "seconds", "+0.016 s [+0.01, +0.02]"),
        (Interval(-0.003, -0.004, -0.001), "proportion", "−0.3 pp [−0.4, −0.1]"),
        (Interval(0.5, 0, 1), "tokens", "+0.5 tokens [0, +1]"),
        (Interval(-0.0, -0.001, 0.012), "seconds", "0.0 s [−0.001, +0.012]"),
    ],
)
def test_difference_display_keeps_small_nonzero_values(
    interval: Interval, unit: str, expected: str
) -> None:
    assert interval_text(interval, unit) == expected


def test_report_uses_actual_equivalence_margin_and_interval_direction(tmp_path: Path) -> None:
    raw = yaml.safe_load(template_text())
    raw["demo"] = True
    raw["analysis"]["equivalence_fraction"] = 0.0049
    text = yaml.safe_dump(raw)
    definition = parse_definition(text)
    plan = generate_plan(definition, now=FIXED_NOW)
    (tmp_path / "experiment.yaml").write_text(text, encoding="utf-8")
    save_plan(plan, tmp_path / "plan.json")
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            latency_seconds=1.016 if run.condition_id in {"A", "D"} else 1.0,
            data_origin="synthetic",
        )
        for run in plan.runs
    ]
    write_records(tmp_path, records)

    result = CliRunner().invoke(app, ["report", "-s", str(tmp_path)])
    assert result.exit_code == 0, result.output
    report = (tmp_path / "reports/report.md").read_text(encoding="utf-8")
    # The methodology and the condition-specific verdict must use the same registered margin.
    assert report.count("within ±0.49% of the gap") >= 2
    row = next(line for line in report.splitlines() if "| median response time | A | B |" in line)
    assert "+0.016 s [+0.016, +0.016]" in row and "CI excludes 0" in row
