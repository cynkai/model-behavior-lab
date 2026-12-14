"""Keep documentation evidence visible and separate from benchmark observations."""

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab.benchmark import BENCHMARK_FILE, Benchmark, make_reports
from mblab.cli import app

from .test_benchmark import _copy


@pytest.fixture
def documented(tmp_path: Path) -> Path:
    root = _copy(tmp_path)
    path = root / BENCHMARK_FILE
    definition = yaml.safe_load(path.read_text(encoding="utf-8"))
    definition["documented_facts"] = [
        {
            "statement": "Example A | B\non the next line",
            "source_url": "https://example.org/help",
            "accessed_on": "2026-03-01",
        },
        {
            "statement": "Another ![example](image.png)",
            "source_url": "https://example.org/second",
            "accessed_on": "2026-03-02",
        },
    ]
    path.write_text(yaml.safe_dump(definition, allow_unicode=True), encoding="utf-8")
    return root


def test_documentation_is_included_in_the_checked_report(documented):
    (report,) = make_reports(Benchmark.load(documented))
    spec, text = report
    assert "No documented facts" not in text
    facts = text.split("## Documented facts\n", 1)[1].split("\n## ", 1)[0]
    assert r"| Example A \| B on the next line | https://example.org/help | 2026-03-01 |" in facts
    assert r"| Another !\[example\](image.png) | https://example.org/second | 2026-03-02 |" in facts
    path = documented / spec.path
    path.write_text(text, encoding="utf-8")
    command = ["benchmark", "report", str(documented), "--check"]
    assert CliRunner().invoke(app, command).exit_code == 0
    definition = documented / BENCHMARK_FILE
    new = definition.read_text(encoding="utf-8").replace("2026-03-02", "2026-03-03")
    definition.write_text(new, encoding="utf-8")
    assert CliRunner().invoke(app, command).exit_code == 1
    assert path.read_text(encoding="utf-8") == text


def test_dashboard_shows_sources_as_data(monkeypatch, documented):
    pytest.importorskip("streamlit")
    from .test_dashboard import _app

    page = _app(monkeypatch, documented)
    assert "Documented facts" in [s.value for s in page.subheader]
    (table,) = [t.value for t in page.dataframe if "source_url" in t.value.columns]
    assert table.to_dict("records") == [
        fact.model_dump(mode="json")
        for fact in Benchmark.load(documented).definition.documented_facts
    ]
    assert not any("No documented facts" in item.value for item in page.caption)
