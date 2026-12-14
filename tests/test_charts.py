"""Every chart spec must compile with Vega-Lite (the same engine the browser uses)."""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("vl_convert")

import vl_convert as vlc

from mblab.analysis import analyze
from mblab.dashboard import charts
from mblab.demo import create_demo_study
from mblab.study import Study


@pytest.fixture(scope="module")
def demo_analysis(tmp_path_factory):
    root = tmp_path_factory.mktemp("charts") / "demo"
    create_demo_study(root)
    return analyze(Study.load(root))


def _builders(a):
    return {
        "accuracy": lambda m: charts.accuracy_chart(a.conditions, m, a.settings.confidence),
        "latency": lambda m: charts.latency_chart(
            a.results, a.conditions, a.primary_latency_method, m
        ),
        "labels": lambda m: charts.label_chart(a.labels, m),
        "heatmap": lambda m: charts.task_heatmap(a.tasks, m),
        "repetitions": lambda m: charts.repetition_chart(a.grid, m),
    }


@pytest.mark.parametrize("mode", ["light", "dark"])
@pytest.mark.parametrize("name", ["accuracy", "latency", "labels", "heatmap", "repetitions"])
def test_chart_compiles(demo_analysis, name, mode):
    spec = _builders(demo_analysis)[name](mode).to_dict()
    svg = vlc.vegalite_to_svg(spec, vl_version=vlc.get_vegalite_versions()[-1])
    assert svg.startswith("<svg")
    assert f'fill="{charts.theme(mode)["surface"]}"' in svg.split("<g ", 1)[0]


def test_charts_are_not_built_without_data(study_dir):
    a = analyze(Study.load(study_dir))
    assert all(build("light") is None for build in _builders(a).values())


def test_accuracy_axis_and_tooltip_retain_fractional_confidence(demo_analysis):
    chart = charts.accuracy_chart(demo_analysis.conditions, "light", 0.995)
    encoding = chart.to_dict()["layer"][0]["encoding"]
    assert "99.5%" in encoding["x"]["title"]
    ci_titles = [
        t["title"]
        for t in encoding["tooltip"]
        if t["field"] in {"accuracy_low_label", "accuracy_high_label"}
    ]
    assert len(ci_titles) == 2 and all("99.5%" in t for t in ci_titles)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_accuracy_tooltips_keep_partial_rates_and_numeric_coordinates(demo_analysis, mode):
    data = demo_analysis.conditions.head(1).copy()
    data.loc[:, "n_scored"] = 201
    data.loc[:, "n_correct"] = 200
    data.loc[:, "accuracy"] = 200 / 201
    data.loc[:, "accuracy_low"] = 0.97
    data.loc[:, "accuracy_high"] = 0.99999
    spec = charts.accuracy_chart(data, mode, 0.95).to_dict()
    encoding = spec["layer"][0]["encoding"]
    assert encoding["x"]["field"] == "accuracy_low"
    assert spec["layer"][1]["encoding"]["x"]["field"] == "accuracy"
    row = spec["datasets"][spec["data"]["name"]][0]
    tips = {t["title"]: row[t["field"]] for t in encoding["tooltip"]}
    assert tips["Accuracy"] == "99.5%" and tips["95% CI high"] == ">99.99%"
    assert row["accuracy"] == 200 / 201
    assert "accuracy_label" not in data


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_benchmark_count_chart_compiles(mode):
    from mblab.benchmark import Benchmark, evaluate, runs_frame

    from .test_benchmark import BENCH

    ev = evaluate(Benchmark.load(BENCH))
    chart = charts.benchmark_count_chart(runs_frame(ev), ev.truth.count, mode)
    assert chart is not None
    svg = vlc.vegalite_to_svg(chart.to_dict(), vl_version=vlc.get_vegalite_versions()[-1])
    assert svg.startswith("<svg")


def test_benchmark_count_chart_needs_a_count():
    import pandas as pd

    columns = ["run_id", "condition_id", "default_selection", "per_message_selection"]
    empty = pd.DataFrame(columns=[*columns, "count_given", "exact_count"])
    assert charts.benchmark_count_chart(empty, 23, "light") is None


def test_latency_chart_keeps_zero_second_responses(tmp_path):
    # The report's median includes 0 s responses, so the chart must plot them too.
    study = create_demo_study(tmp_path / "demo")
    a = analyze(study)
    results = a.results.copy()
    method = a.primary_latency_method
    rows = results.index[(~results["excluded"]) & (results["latency_method"] == method)][:3]
    results.loc[rows, "latency_seconds"] = 0.0
    chart = charts.latency_chart(results, a.conditions, method, None)
    spec = chart.to_dict()
    values = spec["datasets"][spec["layer"][0]["data"]["name"]]
    assert sum(1 for v in values if v["latency_seconds"] == 0) == 3
    assert spec["layer"][0]["encoding"]["x"]["scale"]["type"] == "symlog"


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_latency_chart_keeps_small_measurements_and_median_visible(demo_analysis, mode):
    a = demo_analysis
    rows = a.results.loc[~a.results["excluded"]].iloc[:3].copy()
    rows["condition_id"] = "A"
    rows["latency_method"] = "manual_stopwatch"
    rows["latency_seconds"] = [-0.0, 0.001, 0.002]
    spec = charts.latency_chart(rows, a.conditions, "manual_stopwatch", mode).to_dict()
    axis = spec["layer"][0]["encoding"]["x"]["axis"]
    assert axis["values"] == [0.0, 0.002]
    svg = vlc.vegalite_to_svg(spec, vl_version=vlc.get_vegalite_versions()[-1])
    assert "Seconds: 0.002" in svg
    assert "Median seconds: 0.001" in svg
    dots = spec["datasets"][spec["layer"][0]["data"]["name"]]
    assert [dot["seconds_text"] for dot in dots] == ["0.0", "0.001", "0.002"]


def test_latency_tick_uses_the_comparison_median_for_a_subnormal_pair(demo_analysis):
    a = demo_analysis
    rows = a.results.loc[~a.results["excluded"]].iloc[:2].copy()
    rows["condition_id"] = "A"
    rows["latency_method"] = "manual_stopwatch"
    rows["latency_seconds"] = [5e-324, 1e-323]
    spec = charts.latency_chart(rows, a.conditions, "manual_stopwatch", "light").to_dict()
    (tick,) = spec["datasets"][spec["layer"][1]["data"]["name"]]
    assert tick["n"] == 2
    assert tick["median"] == float(tick["seconds_text"]) == 1e-323
