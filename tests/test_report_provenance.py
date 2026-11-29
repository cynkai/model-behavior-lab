from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.plan import generate_plan
from mblab.report import compare_reports
from mblab.study import load_definition, save_plan

from .conftest import FIXED_NOW


def test_report_check_detects_changed_counts_for_condition_named_generated(study_dir: Path) -> None:
    definition_path = study_dir / "experiment.yaml"
    definition = yaml.safe_load(definition_path.read_text(encoding="utf-8"))
    definition["conditions"][0]["id"] = "Generated"
    definition_path.write_text(yaml.safe_dump(definition), encoding="utf-8")
    save_plan(
        generate_plan(load_definition(definition_path), now=FIXED_NOW), study_dir / "plan.json"
    )
    target = study_dir / "report.md"
    args = ["report", "-s", str(study_dir)]
    runner = CliRunner()
    generated = runner.invoke(app, [*args, "--out", str(target)])
    assert generated.exit_code == 0, generated.output
    report = target.read_text(encoding="utf-8")
    condition_row = "| Generated | Instant | — | control | — | 18 | 0 | 0 |"
    assert condition_row in report
    target.write_text(
        report.replace(condition_row, condition_row.replace("18", "19")), encoding="utf-8"
    )
    check = runner.invoke(app, [*args, "--check", str(target)])
    assert check.exit_code == 1, check.output
    assert condition_row in check.output


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("| Generated | previous label |", "| Generated | revised label |"),
        ("| Report made with | tool A |", "| Report made with | tool B |"),
        ("| Tool version | 1.1 |", "| Tool version | 1.2 |"),
        ("**Code.** prediction A", "**Code.** prediction B"),
        (
            'pip install "git+https://github.com/cynkai/model-behavior-lab@v0.1.0"',
            'pip install "git+https://github.com/cynkai/model-behavior-lab@v0.2.0"',
        ),
    ],
)
def test_provenance_like_text_in_study_sections_stays_visible(before: str, after: str) -> None:
    prefix = "## 2. Hypotheses\n\n"
    assert compare_reports(prefix + before, prefix + after).changed_lines == 2


def test_historical_report_keeps_code_version_and_install_ref_volatile() -> None:
    repository = "https://github.com/cynkai/model-behavior-lab"
    original = (
        "# Study\n\n| Definition SHA-256 | `abc` |\n"
        "| Generated | 2026-11-19T10:00:00+00:00 by model-behavior-lab 0.1.0 |\n"
        "| Data | 0 recorded |\n\n"
        "## 10. Reproduction\n\n| Item | Value |\n|---|---|\n"
        "| Plan seed / strategy | 42 / shuffled |\n| Tool version | model-behavior-lab 0.1.0 |\n\n"
        f'```bash\npip install "git+{repository}"\nmblab validate -s <study-dir>\n```\n'
    )
    later = (
        original.replace("10:00:00", "11:00:00")
        .replace("0.1.0", "0.2.0")
        .replace(repository, repository + "@v0.2.0")
    )
    result = compare_reports(original, later)
    assert result.same and result.made_with == "0.1.0"
    assert not compare_reports(original, later.replace(repository, repository + "-other")).same


def test_copied_reproduction_rows_in_study_content_are_compared() -> None:
    table = (
        "\n## 10. Reproduction\n\n| Item | Value |\n|---|---|\n"
        "| Tool version | model-behavior-lab 0.1.0 |\n"
    )
    report = "# Study\n\n## 2. Hypotheses\n\nEarlier published report:\n" + table + table
    assert not compare_reports(report, report.replace("0.1.0", "0.2.0", 1)).same
