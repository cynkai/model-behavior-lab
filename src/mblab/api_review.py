"""Offline review of logged API attempts, independent of response pricing."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Literal, TypedDict

from mblab.api_runner import check_api_study
from mblab.plan import plan_integrity_errors
from mblab.study import RECORDS_FILE, Study, StudyError, held_usage_totals


class AttemptRun(TypedDict):
    run_id: str
    sequence: int
    attempts: int
    state: Literal["held", "recorded"]
    input_tokens: int | None
    input_tokens_reported: int
    output_tokens: int | None
    output_tokens_reported: int


class ApiAttemptReview(TypedDict):
    experiment_id: str
    experiment_version: str
    synthetic_data: bool
    pilot: bool
    send_blocked: bool
    unrecorded_attempts: int
    unknown_run_attempts: int
    unreadable_unrecorded_attempts: int
    unreadable_records: int
    held_runs: int
    recorded_runs: int
    runs: list[AttemptRun]


def summarize_api_attempts(study: Study) -> ApiAttemptReview:
    """Group readable attempts by registered run, retaining the runner's skip semantics."""
    try:
        plan = study.require_plan()
    except StudyError:
        raise StudyError("API review requires a registered plan.") from None
    if plan_integrity_errors(plan):
        raise StudyError("Invalid registered plan. Run mblab validate on this study.")
    if (
        study.definition.execution_method != "official_api"
        or plan.definition_snapshot.get("execution_method") != "official_api"
    ):
        raise StudyError("API review requires a registered official_api study.")

    entries, errors = study.unrecorded_log
    registered = plan.by_run_id()
    recorded = study.recorded_run_ids()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unknown = 0
    for entry in entries:
        run_id = entry["run_id"]
        if run_id in registered:
            grouped[run_id].append(entry)
        else:
            unknown += 1

    rows: list[AttemptRun] = []
    for run in sorted(plan.runs, key=lambda item: item.sequence):
        attempts = grouped.get(run.run_id)
        if not attempts:
            continue
        inputs, input_count = held_usage_totals(a.get("input_tokens") for a in attempts)
        outputs, output_count = held_usage_totals(a.get("output_tokens") for a in attempts)
        rows.append(
            {
                "run_id": run.run_id,
                "sequence": run.sequence,
                "attempts": len(attempts),
                "state": "recorded" if run.run_id in recorded else "held",
                "input_tokens": inputs,
                "input_tokens_reported": input_count,
                "output_tokens": outputs,
                "output_tokens_reported": output_count,
            }
        )

    try:
        check_api_study(study)
    except StudyError:
        blocked = True
    else:
        # Directly constructed studies can have an on-disk log but no cached line errors.
        blocked = bool(unknown or errors)
    held = sum(row["state"] == "held" for row in rows)
    return {
        "experiment_id": plan.experiment_id,
        "experiment_version": plan.experiment_version,
        "synthetic_data": study.is_synthetic(),
        "pilot": study.is_pilot(),
        "send_blocked": blocked,
        "unrecorded_attempts": len(entries),
        "unknown_run_attempts": unknown,
        "unreadable_unrecorded_attempts": len(errors),
        "unreadable_records": sum(error.file == RECORDS_FILE for error in study.load_errors),
        "held_runs": held,
        "recorded_runs": len(rows) - held,
        "runs": rows,
    }
