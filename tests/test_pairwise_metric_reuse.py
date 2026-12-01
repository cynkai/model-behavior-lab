from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from mblab import analysis
from mblab.schema import ExperimentDefinition, RunPlan
from mblab.study import Study

from .conftest import make_record


def test_pairwise_metrics_are_reused_with_separate_task_coverage(
    tmp_path: Path,
    definition: ExperimentDefinition,
    plan: RunPlan,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = {
        "A": {"T1", "T2", "T3", "T4", "T5"},
        "B": {"T1", "T2", "T5"},
        "C": {"T3", "T4"},
        "D": set(),
    }
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            response_text=(
                f"ANSWER: {definition.task(run.task_id).reference_answer}"
                if run.condition_id != "A" or run.task_id == "T1"
                else "ANSWER: wrong"
            ),
        )
        for run in plan.runs
        if run.task_id in tasks[run.condition_id]
    ]
    results = analysis.build_results(Study(tmp_path, definition, plan, records, []))
    original = analysis._metric_data
    calls: Counter[tuple[str, str]] = Counter()

    def tracked(
        rows: pd.DataFrame, condition: str, metric: str, latency: str | None
    ) -> analysis._MetricData:
        calls[condition, metric] += 1
        return original(rows, condition, metric, latency)

    monkeypatch.setattr(analysis, "_metric_data", tracked)
    compared = analysis.pairwise_comparisons(definition, results, analysis.AnalysisSettings(), None)
    assert len(compared) == 18
    for metric in ("accuracy", "success_rate"):
        pairs = compared[compared.metric == metric].set_index(["condition_a", "condition_b"])
        assert pairs.loc[("A", "B"), ["n_a", "n_b"]].tolist() == [9, 9]
        assert pairs.loc[("A", "B"), "difference"] == pytest.approx(-2 / 3)
        assert pairs.loc[("A", "C"), ["n_a", "n_b"]].tolist() == [6, 6]
        assert pairs.loc[("A", "C"), "difference"] == -1
        assert pairs.loc[("B", "C"), ["n_a", "n_b"]].tolist() == [0, 0]
        assert pairs.loc[("B", "C"), "status"] == "insufficient_data"
    assert calls == Counter(
        (condition, metric)
        for condition in tasks
        for metric in ("accuracy", "success_rate", "latency_median")
    )

    # A subsequent analysis must read changed responses rather than reuse an earlier call.
    results.loc[results.condition_id == "A", "correct"] = True
    refreshed = analysis.pairwise_comparisons(
        definition, results, analysis.AnalysisSettings(), None
    )
    pair = refreshed.query("condition_a == 'A' and condition_b == 'B' and metric == 'accuracy'")
    assert pair.iloc[0].difference == 0
    assert set(calls.values()) == {2}
