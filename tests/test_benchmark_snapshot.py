"""Concurrent input edits cannot certify or publish an obsolete benchmark report."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import mblab.benchmark as benchmark_module
import mblab.cli as cli_module
from mblab.benchmark import BENCHMARK_FILE, RUNS_FILE, Benchmark, Evaluation, ReportSpec
from mblab.cli import app

from .test_benchmark import _copy


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("phase", ["load", "render", "compare"])
@pytest.mark.parametrize("filename", [BENCHMARK_FILE, RUNS_FILE])
def test_report_rejects_concurrent_input_edits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    check: bool,
    phase: str,
    filename: str,
) -> None:
    # Given a saved report and an edit scheduled after loading or rendering.
    root = _copy(tmp_path)
    benchmark = Benchmark.load(root)
    archives = [root / spec.path for spec in benchmark.definition.reports]
    if not check:
        for path in archives:
            path.write_text("preserve existing archive\n", encoding="utf-8")
    before = {path: path.read_bytes() for path in archives}
    source = root / filename

    def edit_source() -> None:
        if filename == BENCHMARK_FILE:
            source.write_text(
                benchmark.definition.model_copy(
                    update={"title": "Changed title"}
                ).model_dump_json(),
                encoding="utf-8",
            )
        else:
            rows = [json.loads(line) for line in source.read_text().splitlines()]
            rows[0]["notes"] = "Recorded after the report snapshot"
            source.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    original_load = Benchmark.load
    original_render = benchmark_module.render_report
    original_saved_report_text = benchmark_module.saved_report_text

    def load_with_edit(directory: Path | str) -> Benchmark:
        loaded = original_load(directory)
        edit_source()
        return loaded

    def render_with_edit(evaluation: Evaluation, spec: ReportSpec) -> str:
        text = original_render(evaluation, spec)
        edit_source()
        return text

    def read_archive_with_edit(path: Path) -> str | None:
        text = original_saved_report_text(path)
        edit_source()
        return text

    if phase == "load":
        monkeypatch.setattr(Benchmark, "load", load_with_edit)
    elif phase == "render":
        monkeypatch.setattr(benchmark_module, "render_report", render_with_edit)
    else:
        module = cli_module if check else benchmark_module
        monkeypatch.setattr(module, "saved_report_text", read_archive_with_edit)

    # When the ordinary CLI prepares the report as an input changes.
    result = CliRunner().invoke(
        app, ["benchmark", "report", str(root), "--check" if check else "--force"]
    )

    # Then it rejects the snapshot before certifying or replacing any archive.
    assert result.exit_code == 2, result.output
    assert filename in result.output
    assert "matches the report made now" not in result.output
    assert "Report ready" not in result.output
    assert {path: path.read_bytes() for path in archives} == before
    assert not (root / ".mblab.lock").exists()


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("directory_exists", [False, True])
def test_report_rejects_invalid_directory_without_traceback(
    tmp_path: Path, check: bool, directory_exists: bool
) -> None:
    # Given a path that is either missing or a file instead of a directory.
    root = tmp_path / "benchmark"
    if directory_exists:
        root.write_text("not a directory", encoding="utf-8")

    # When the ordinary report command tries to load it.
    args = ["benchmark", "report", str(root)]
    result = CliRunner().invoke(app, [*args, "--check"] if check else args)

    # Then the invalid input uses the established CLI error exit.
    assert result.exit_code == 2, result.exception
    assert "error:" in result.output
