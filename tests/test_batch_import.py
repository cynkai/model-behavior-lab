from __future__ import annotations

import cProfile
import csv
from pathlib import Path
from typing import ClassVar

import pytest

from mblab.exchange import import_file, merge_records, row_to_record
from mblab.schema import RunPlan
from mblab.study import Study, StudyError

from .conftest import FIXED_NOW, make_record, write_records


def _rows(study: Study) -> list[dict[str, str]]:
    return [
        {
            "run_id": run.run_id,
            "timestamp": FIXED_NOW.isoformat(),
            "response_text": "answer",
            "client_version": "1.0",
        }
        for run in study.require_plan().runs
    ]


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["run_id", "timestamp", "response_text", "client_version"]
        )
        writer.writeheader()
        writer.writerows(rows)


def test_batch_import_indexes_plan_once(study_dir: Path) -> None:
    study = Study.load(study_dir)
    path = study_dir / "bulk.csv"
    rows = _rows(study)
    _write_csv(path, rows)

    with cProfile.Profile() as profile:
        result = import_file(study, path)

    assert result.errors == []
    assert [record.run_id for record in result.records] == [row["run_id"] for row in rows]
    index_calls = sum(
        entry.callcount for entry in profile.getstats() if entry.code == RunPlan.by_run_id.__code__
    )
    assert index_calls <= 2


def test_batch_matches_standalone_row_conversion(study_dir: Path) -> None:
    study = Study.load(study_dir)
    rows = _rows(study)[:2]
    path = study_dir / "rows.csv"
    _write_csv(path, rows)
    expected = [row_to_record(row, study, None) for row in rows]

    result = import_file(study, path)

    assert result.errors == []
    assert [record.model_dump(exclude={"recorded_at"}) for record in result.records] == [
        record.model_dump(exclude={"recorded_at"}) for record in expected if record is not None
    ]


def test_empty_csv_returns_empty_import(study_dir: Path) -> None:
    study = Study.load(study_dir)
    path = study_dir / "empty.csv"
    _write_csv(path, [])

    result = import_file(study, path)

    assert (result.records, result.errors, result.skipped_blank) == ([], [], 0)


class _CountedId(str):
    operations: ClassVar[int] = 0

    def __hash__(self) -> int:
        type(self).operations += 1
        return super().__hash__()

    def __eq__(self, other: str) -> bool:
        type(self).operations += 1
        return super().__eq__(other)


def test_merging_batch_uses_linear_id_work(study_dir: Path) -> None:
    study = Study.load(study_dir)
    plan = study.require_plan()
    incoming = [
        make_record(study.definition, plan, run.run_id).model_copy(
            update={"run_id": _CountedId(run.run_id)}
        )
        for run in plan.runs
    ]
    _CountedId.operations = 0

    result = merge_records(study, incoming, replace=False, dry_run=False)

    assert _CountedId.operations < len(incoming) * 20
    assert result.added == [run.run_id for run in plan.runs]
    assert len(Study.load(study_dir).records) == len(incoming)


@pytest.mark.parametrize("replace", [False, True])
def test_duplicate_batch_leaves_records_unchanged(study_dir: Path, replace: bool) -> None:
    study = Study.load(study_dir)
    plan = study.require_plan()
    original = make_record(study.definition, plan, plan.runs[0].run_id)
    other = make_record(study.definition, plan, plan.runs[1].run_id)
    write_records(study_dir, [original])
    path = study_dir / "records.jsonl"
    before = path.read_bytes()

    with pytest.raises(StudyError, match="several records"):
        merge_records(study, [other, original, other], replace=replace, dry_run=False)

    assert path.read_bytes() == before
    assert not path.with_suffix(".jsonl.bak").exists()
