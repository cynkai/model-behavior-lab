"""Machine-readable scores for the selected runs of a manually recorded benchmark."""

from collections.abc import Sequence

from .benchmark import Evaluation, RunResult


def _run_counts(runs: Sequence[RunResult]) -> dict[str, int]:
    return {
        "n_runs": len(runs),
        "full_successes": sum(run.full_success for run in runs),
        "partials": sum(run.partial for run in runs),
    }


def benchmark_results(ev: Evaluation) -> dict[str, object]:
    """Return the versioned result document, including unobserved registered conditions."""
    definition = ev.definition
    answers = {}
    for field in definition.task.answers:
        correct, n_runs = ev.correct(field.check)
        answers[field.id] = {"check": field.check, "correct": correct, "n_runs": n_runs}

    return {
        "schema_version": 1,
        "benchmark_id": definition.benchmark_id,
        "benchmark_version": definition.benchmark_version,
        "batches": list(ev.batches),
        "ground_truth": {
            "count": ev.truth.count,
            "lexicographic_first": ev.truth.lexicographic_first,
        },
        "summary": _run_counts(ev.runs),
        "answers": answers,
        "conditions": {
            condition.id: _run_counts(ev.of_condition(condition.id))
            for condition in definition.conditions
        },
        "runs": [
            {
                "run_id": run.run.run_id,
                "batch": run.run.batch,
                "condition_id": run.condition.id,
                "repetition": run.run.repetition,
                "full_success": run.full_success,
                "answers": {
                    answer.field.id: {"readable": answer.readable, "correct": answer.correct}
                    for answer in run.answers
                },
            }
            for run in ev.runs
        ],
    }
