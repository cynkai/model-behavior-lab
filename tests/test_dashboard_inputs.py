"""Registration and file replacement checks for the cached dashboard views."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from mblab.analysis import analyze
from mblab.benchmark import BENCHMARK_FILE
from mblab.plan import generate_plan
from mblab.report import render_report
from mblab.study import Study, parse_definition, save_plan, template_text

from .conftest import FIXED_NOW, make_record, write_records
from .test_benchmark import BENCH
from .test_dashboard import _app, _goto


def _replace_preserving_time(path: Path, before: str, after: str) -> None:
    previous = path.stat()
    replacement = path.with_suffix(".tmp")
    replacement.write_bytes(path.read_bytes().replace(before.encode(), after.encode()))
    os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_size == previous.st_size
    assert path.stat().st_mtime_ns == previous.st_mtime_ns


def test_replaced_definition_refreshes_settings_and_warning(monkeypatch, study_dir):
    at = _goto(_app(monkeypatch, study_dir), "Methodology & limitations")
    assert any("95% Wilson" in m.value for m in at.markdown)
    _replace_preserving_time(study_dir / "experiment.yaml", "confidence: 0.95", "confidence: 0.85")
    at.run()
    assert not at.exception
    assert any("85% Wilson" in m.value for m in at.markdown)
    assert any("Exploratory analysis" in w.value for w in at.warning)


def test_replaced_benchmark_refreshes_the_displayed_definition(monkeypatch, tmp_path):
    definition = yaml.safe_load((BENCH / BENCHMARK_FILE).read_text(encoding="utf-8"))
    definition.update(title="Original", reports=[])
    definition.pop("notes_batches", None)
    path = tmp_path / BENCHMARK_FILE
    path.write_text(yaml.safe_dump(definition), encoding="utf-8")
    at = _app(monkeypatch, tmp_path)
    assert at.title[0].value == "Original"
    _replace_preserving_time(path, "Original", "Modified")
    at.run()
    assert not at.exception
    assert at.title[0].value == "Modified"


@pytest.mark.parametrize("api", [False, True])
def test_methodology_and_claims_use_the_registered_collection_protocol(monkeypatch, tmp_path, api):
    manual = parse_definition(template_text())
    official = parse_definition(template_text("openai-reasoning-effort"))
    original, current = (official, manual) if api else (manual, official)
    original.demo = True
    original.latency_protocol = "Original timing protocol"
    original.not_observable = ["Original observation limit"]
    plan = generate_plan(original, now=FIXED_NOW)
    save_plan(plan, tmp_path / "plan.json")
    if not api:
        record = make_record(original, plan, plan.runs[0].run_id, data_origin="synthetic")
        write_records(tmp_path, [record])
    current.latency_protocol = "Edited timing protocol"
    current.not_observable = ["Edited observation limit"]
    current.tasks[0].title = "Working task title"
    (tmp_path / "experiment.yaml").write_text(current.model_dump_json(), encoding="utf-8")

    study = Study.load(tmp_path)
    analysis = analyze(study)
    assert "Original timing protocol" in render_report(analysis, study)
    claims = [c["text"] for c in analysis.to_dict()["claims"] if c["category"] == "not_verified"]
    assert "Original observation limit" in claims and "Edited observation limit" not in claims
    assert any("How the provider applied" in line for line in claims) is api

    at = _goto(_app(monkeypatch, tmp_path), "Methodology & limitations")
    lines = [m.value for m in at.markdown]
    assert "Original timing protocol" in lines and "Edited timing protocol" not in lines
    assert "- Original observation limit" in lines and "- Edited observation limit" not in lines
    assert any("The request sent" in line for line in lines) is api
    assert at.dataframe[1].value.iloc[0]["title"] == "Working task title"
