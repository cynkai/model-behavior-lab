from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab import cli, exchange
from mblab.cli import app
from mblab.study import Study, StudyError, append_jsonl, save_plan, write_jsonl, write_lock

from .conftest import make_record


def _replan(root: Path, *, edit: bool = False) -> None:
    if edit:
        path = root / "experiment.yaml"
        data = yaml.safe_load(path.read_text())
        data["tasks"][0]["prompt"] += " Explain your calculation."
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = CliRunner().invoke(app, ["plan", "-s", str(root), "--force", "--seed", "42"])
    assert result.exit_code == 0, result.output


def _files(root: Path) -> dict[Path, tuple[bytes, int]]:
    return {
        path.relative_to(root): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("change", ["replan", "edit_replan", "definition"])
def test_merge_rejects_stale_batch_without_touching_files(study_dir, dry_run, change):
    # Given: a batch prepared against a study that subsequently changes.
    study = Study.load(study_dir)
    incoming = [
        make_record(study.definition, study.require_plan(), run_id)
        for run_id in ("A:T1:r1", "B:T2:r1")
    ]
    if change == "definition":
        path = study_dir / "experiment.yaml"
        data = yaml.safe_load(path.read_text())
        data["title"] += " revised"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
    else:
        _replan(study_dir, edit=change == "edit_replan")
    study.records_path.write_bytes(b"damaged existing line\n")
    study.grades_path.write_bytes(b"")
    study.records_path.with_suffix(".jsonl.bak").write_bytes(b"earlier backup\n")
    before = _files(study_dir)

    # When: the stale caller attempts either a real merge or a dry run.
    with pytest.raises(StudyError, match="changed"):
        exchange.merge_records(study, incoming, replace=True, dry_run=dry_run)

    # Then: the whole batch is refused and every existing byte/mtime survives.
    assert _files(study_dir) == before


def test_merge_checks_snapshot_after_acquiring_lock(study_dir, monkeypatch):
    study = Study.load(study_dir)
    incoming = make_record(study.definition, study.require_plan(), "A:T1:r1")

    @contextmanager
    def replan_before_lock(root: Path, purpose: str) -> Iterator[None]:
        _replan(root)
        with write_lock(root, purpose):
            yield

    monkeypatch.setattr(exchange, "write_lock", replan_before_lock)

    with pytest.raises(StudyError, match="changed"):
        exchange.merge_records(study, [incoming], replace=False, dry_run=False)

    assert not study.records_path.exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_import_refuses_replan_after_parsing(study_dir, tmp_path, monkeypatch, dry_run):
    study = Study.load(study_dir)
    source = tmp_path / "incoming.jsonl"
    write_jsonl(source, [make_record(study.definition, study.require_plan(), "A:T1:r1")])
    original_import = cli.import_file
    snapshots = []

    def parse_then_replan(*args, **kwargs):
        result = original_import(*args, **kwargs)
        _replan(study_dir, edit=True)
        snapshots.append(_files(study_dir))
        return result

    monkeypatch.setattr(cli, "import_file", parse_then_replan)
    args = ["import", str(source), "-s", str(study_dir)]

    result = CliRunner().invoke(app, [*args, "--dry-run"] if dry_run else args)

    assert result.exit_code == 2, result.output
    assert _files(study_dir) == snapshots[0]


@pytest.mark.parametrize("run_id", ["B:T1:r1", "../../outside"])
def test_record_recovers_entry_when_plan_changes_during_confirmation(
    study_dir, monkeypatch, run_id
):
    study = Study.load(study_dir)
    plan = study.require_plan()
    plan.runs[0] = plan.runs[0].model_copy(update={"run_id": run_id})
    save_plan(plan, study.plan_path)
    exports = study_dir / "exports"
    exports.mkdir()
    prior_draft = exports / "unsaved-existing.jsonl"
    prior_draft.write_bytes(b"earlier unsaved entry\n")
    original_confirm = cli.typer.confirm

    def confirm(text, *args, **kwargs):
        if text.startswith("Save this record"):
            _replan(study_dir, edit=True)
        return original_confirm(text, *args, **kwargs)

    monkeypatch.setattr(cli.typer, "confirm", confirm)
    answers = [
        "completed",
        "ANSWER: 265",
        ".",
        "",
        "unknown",
        "",
        "2026-11-20T10:00:00+09:00",
        "1.0",
        *["unknown"] * 5,
        "y",
        "",
        "",
        "",
        "y",
    ]

    result = CliRunner().invoke(
        app,
        ["record", "-s", str(study_dir), "--no-copy-prompt"],
        input="\n".join(answers) + "\n",
        env={"NO_COLOR": "1", "COLUMNS": "200"},
    )

    assert result.exit_code == 2, result.output
    assert not (study_dir / "records.jsonl").exists()
    (recovered,) = [path for path in exports.glob("unsaved-*.jsonl") if path != prior_draft]
    entry = json.loads(recovered.read_text())
    assert entry["response_text"] == "ANSWER: 265" and entry["run_id"] == run_id
    if os.name == "posix":
        assert recovered.stat().st_mode & 0o777 == 0o600
    assert prior_draft.read_bytes() == b"earlier unsaved entry\n"
    assert recovered.name in result.output
    assert "ANSWER: 265" not in result.output


def test_unchanged_snapshot_accepts_concurrent_unrelated_record(study_dir):
    study = Study.load(study_dir)
    first, second = [
        make_record(study.definition, study.require_plan(), run_id)
        for run_id in ("A:T1:r1", "B:T2:r1")
    ]
    append_jsonl(study.records_path, [first])

    exchange.merge_records(study, [second], replace=False, dry_run=False)

    assert Study.load(study_dir).records == [first, second]


def test_preexisting_definition_drift_and_legacy_import_remain_writable(study_dir, tmp_path):
    definition_path = study_dir / "experiment.yaml"
    data = yaml.safe_load(definition_path.read_text())
    data["title"] += " revised before entry"
    definition_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    study = Study.load(study_dir)
    record = make_record(study.definition, study.require_plan(), "A:T1:r1")
    source = tmp_path / "legacy.jsonl"
    payload = record.model_dump(mode="json")
    del payload["definition_sha256"]
    source.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    result = CliRunner().invoke(app, ["import", str(source), "-s", str(study_dir)])

    assert result.exit_code == 0, result.output
    assert Study.load(study_dir).records[0].definition_sha256 is None
