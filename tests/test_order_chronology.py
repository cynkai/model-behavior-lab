from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mblab.analysis import analyze
from mblab.schema import ExperimentDefinition, RunPlan, RunRecord
from mblab.study import Study
from mblab.validate import OrderAdherence, _inversions, order_adherence, validate_study

from .conftest import make_record

NEW_YORK = ZoneInfo("America/New_York")


def folded(minute: int, fold: int) -> datetime:
    return datetime(2026, 11, 1, 1, minute, tzinfo=NEW_YORK, fold=fold)


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        ((folded(50, 0), folded(10, 1)), OrderAdherence(1.0, 0, 1)),
        ((folded(30, 0), folded(30, 1)), OrderAdherence(1.0, 0, 1)),
        ((folded(30, 1), folded(30, 0)), OrderAdherence(0.0, 1, 1)),
        ((folded(30, 0), datetime(2026, 11, 1, 5, 30, tzinfo=UTC)), None),
        (
            (
                datetime(1910, 1, 2, 0, 9, 21, tzinfo=ZoneInfo("Europe/Paris")),
                datetime(1910, 1, 2, 0, 0, 0, 1, tzinfo=UTC),
            ),
            OrderAdherence(1.0, 0, 1),
        ),
        (
            (
                datetime.min.replace(tzinfo=timezone(timedelta(hours=1))),
                datetime.min.replace(tzinfo=UTC),
                datetime.max.replace(tzinfo=timezone(-timedelta(hours=1))),
            ),
            OrderAdherence(1.0, 0, 3),
        ),
    ],
)
def test_order_uses_instants_before_and_after_record_serialization(
    tmp_path: Path,
    definition: ExperimentDefinition,
    plan: RunPlan,
    times: tuple[datetime, ...],
    expected: OrderAdherence | None,
) -> None:
    records = [
        make_record(definition, plan, run.run_id, timestamp=stamp)
        for run, stamp in zip(plan.runs, times, strict=False)
    ]
    study = Study(tmp_path, definition, plan, records, [])
    assert order_adherence(study) == expected
    restored = [RunRecord.model_validate_json(rec.model_dump_json()) for rec in records]
    assert order_adherence(Study(tmp_path, definition, plan, restored, [])) == expected


def test_validation_and_analysis_agree_on_folded_collection_order(
    tmp_path: Path, definition: ExperimentDefinition, plan: RunPlan
) -> None:
    records = [
        make_record(
            definition,
            plan,
            plan.runs[index].run_id,
            timestamp=stamp,
            client_version=version,
        )
        for index, (stamp, version) in enumerate(
            [(folded(50, 0), "earlier"), (folded(10, 1), "later")]
        )
    ]
    study = Study(tmp_path, definition, plan, records, [])
    report = validate_study(study)
    assert not any(issue.code == "order_deviation" for issue in report.issues)
    version_issue = next(issue for issue in report.issues if issue.code == "client_version_changed")
    assert version_issue.message.index("earlier (from") < version_issue.message.index("later (from")
    assert analyze(study).order == OrderAdherence(1.0, 0, 1)


@pytest.mark.parametrize(
    ("minutes", "expected"),
    [
        ([30, 10, 10, 20], {"share": 0.4, "discordant": 3, "pairs": 5}),
        ([30, 20, 10], {"share": 0.0, "discordant": 3, "pairs": 3}),
        ([10, 10], None),
    ],
)
def test_order_json_counts_attempts_with_distinct_times(
    tmp_path, definition, plan, minutes, expected
):
    runs = sorted(plan.runs, key=lambda run: run.sequence)
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            timestamp=folded(minute, 0),
            protocol_deviation="interrupted" if i == 0 else None,
        )
        for i, (run, minute) in enumerate(zip(runs, minutes, strict=False))
    ]
    payload = analyze(Study(tmp_path, definition, plan, records, [])).to_dict()
    assert payload["coverage"]["protocol_excluded"] == 1
    assert payload["order_adherence"] == expected


@pytest.mark.parametrize(
    ("now", "sent", "future"),
    [
        (datetime(2026, 10, 31, 1, 30, tzinfo=NEW_YORK), folded(15, 1), True),
        (datetime.max.replace(tzinfo=UTC), datetime.max.replace(tzinfo=UTC), False),
    ],
)
def test_future_timestamp_measures_elapsed_day_without_overflow(
    tmp_path: Path,
    definition: ExperimentDefinition,
    plan: RunPlan,
    now: datetime,
    sent: datetime,
    future: bool,
) -> None:
    record = make_record(definition, plan, plan.runs[0].run_id, timestamp=sent)
    report = validate_study(Study(tmp_path, definition, plan, [record], []), now=now)
    assert any(issue.code == "future_timestamp" for issue in report.issues) is future


def test_inversions_match_pairwise_oracle_and_preserve_input() -> None:
    rng = random.Random(73)
    sequences = [[], [1], list(range(200)), list(range(199, -1, -1)), [4] * 200]
    sequences.extend([rng.randrange(7) for _ in range(rng.randrange(60))] for _ in range(200))
    for sequence in sequences:
        values = [timedelta(microseconds=value) for value in sequence]
        before = list(values)
        expected = sum(left > right for i, left in enumerate(values) for right in values[i + 1 :])
        assert _inversions(values) == expected
        assert values == before
