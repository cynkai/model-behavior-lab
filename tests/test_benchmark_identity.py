"""Distinct benchmark positions and selections must survive validation and display."""

from dataclasses import replace

import pytest
from typer.testing import CliRunner

from mblab.benchmark import (
    Benchmark,
    BenchmarkDefinition,
    evaluate,
    render_report,
    runs_frame,
    selection_grid,
)
from mblab.cli import app
from mblab.study import StudyError

from .test_benchmark import BENCH, _append, _copy, _repeat


def test_benchmark_cli_preserves_run_ids_and_selections_at_normal_width():
    result = CliRunner().invoke(app, ["benchmark", "show", str(BENCH)], env={"COLUMNS": "80"})
    assert result.exit_code == 0, result.output
    assert "…" not in result.output
    rows = [line.split("│")[1:-1] for line in result.output.splitlines() if line.startswith("│")]
    ids, defaults, overrides, *_ = ["".join("".join(c).split()) for c in zip(*rows, strict=True)]
    frame = runs_frame(evaluate(Benchmark.load(BENCH)))
    assert ids == "".join(frame["run_id"])
    assert defaults == "".join(frame["default_selection"]).replace(" ", "")
    assert overrides == "".join(frame["per_message_selection"]).replace(" ", "")


def test_duplicate_positions_in_one_batch_identify_both_runs(tmp_path):
    root = _copy(tmp_path)
    source = Benchmark.load(root)
    first = _repeat(source, "A", 2, run_order=3)
    second = _repeat(source, "B", 2, run_order=3)
    _append(root, first, second)
    with pytest.raises(StudyError) as error:
        Benchmark.load(root)
    for detail in (first.run_id, second.run_id, "run_order 3", "batch 'next'"):
        assert detail in str(error.value)


def test_positions_can_be_missing_sparse_or_reused_in_another_batch(tmp_path):
    root = _copy(tmp_path)
    source = Benchmark.load(root)
    _append(
        root,
        _repeat(source, "A", 2, run_order=3),
        _repeat(source, "B", 2, run_order=5),
        _repeat(source, "C", 2, run_order=None),
        _repeat(source, "D", 2, run_order=None),
        _repeat(source, "A", 3, run_order=3, batch="later"),
    )
    loaded = Benchmark.load(root)
    assert [run.run_order for run in loaded.runs[-5:]] == [3, 5, None, None, 3]


@pytest.mark.parametrize(
    "labels",
    [
        ("none", "default selection", "none (normal send)"),
        (" None ", "Default Selection", "no per-message selection"),
    ],
)
def test_grid_preserves_selections_that_look_like_headings(labels):
    source = Benchmark.load(BENCH)
    data = source.definition.model_dump()
    for option, label in zip(data["selection_options"], labels, strict=True):
        option["label"] = label
    definition = BenchmarkDefinition.model_validate(data)
    evaluation = evaluate(replace(source, definition=definition))
    grid = selection_grid(evaluation)
    headers = [" ".join(name.split()).casefold() for name in grid.columns]
    assert len(set(headers)) == len(headers) == 5
    assert list(grid.iloc[:, 0]) == list(labels)
    assert grid.iloc[1, 1].startswith("B: 1/1")
    assert grid.loc[1, labels[0]].startswith("D: 0/1")
    assert grid.loc[0, labels[1]].startswith("C: 1/1")
    assert grid.loc[2, labels[2]].startswith("F: 1/1")
    frame = runs_frame(evaluation).set_index("condition_id")
    assert frame.loc["B", "per_message_selection"] == grid.columns[1]
    assert frame.loc["D", "per_message_selection"] == labels[0]
    setup = render_report(evaluation, definition.reports[0]).split("Conditions:\n", 1)[1]
    selection = next(
        line.split("|")[3].strip() for line in setup.splitlines() if line.startswith("| B |")
    )
    assert selection.casefold() not in {label.strip().casefold() for label in labels}
