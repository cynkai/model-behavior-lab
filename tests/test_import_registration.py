from __future__ import annotations

import csv
import json

import pytest
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.exchange import import_file, merge_records, row_to_record, write_template_csv
from mblab.study import Study, StudyError, append_jsonl, save_plan, write_jsonl

from .conftest import make_record, write_records
from .test_api_response_evidence import study_with_ids


def _api_study(root, *ids):
    study = study_with_ids(root, ids)
    (root / "experiment.yaml").write_text(study.definition.model_dump_json())
    save_plan(study.plan, study.plan_path)
    return study


def _reject_batch(study, path):
    backup = study.root / "records.jsonl.bak"
    backup.write_bytes(b"previous backup")
    before = {p.name: p.read_bytes() for p in study.root.iterdir() if p.is_file()}
    for options in (["--dry-run"], []):
        result = CliRunner().invoke(
            app, ["import", str(path), "-s", str(study.root), "--replace", *options]
        )
        assert result.exit_code == 2, result.output
        assert "private" not in result.output
        assert before == {p.name: p.read_bytes() for p in study.root.iterdir() if p.is_file()}
    return result.output


@pytest.mark.parametrize(
    "key,value",
    [
        ("experiment_version", "private version"),
        ("prompt_text", "private text"),
        ("data_origin", "synthetic"),
    ],
)
def test_json_checks_version_prompt_and_origin_before_replacement(
    study_dir, definition, plan, key, value
):
    first, second = [make_record(definition, plan, r.run_id) for r in plan.runs[:2]]
    write_records(study_dir, [first])
    first.notes = "proposed correction"
    setattr(second, key, value)
    path = study_dir / "source.json"
    path.write_text(json.dumps([r.model_dump(mode="json") for r in (first, second)]))
    assert key in _reject_batch(Study.load(study_dir), path)


def test_original_manual_prompts_legacy_hashes_and_documented_deviations_still_import(study_dir):
    study = Study.load(study_dir)
    record = make_record(study.definition, study.plan, "A:T1:r1", definition_sha256=None)
    study.definition.task("T1").prompt = "Edited after collection"
    path = study_dir / "source.ndjson"
    record.prompt_text = record.prompt_text.replace("\n", "\r\n")
    write_jsonl(path, [record])
    assert import_file(study, path).records == [record]
    record.prompt_text = "A different question"
    record.protocol_deviation = "wrong prompt"
    write_jsonl(path, [record])
    assert import_file(study, path).records == [record]


def test_template_and_csv_use_the_registered_prompt_after_edits(study_dir):
    study = Study.load(study_dir)
    task = study.definition.task(study.plan.runs[0].task_id)
    original = task.prompt
    task.prompt = "Changed question"
    path = study_dir / "entry.csv"
    write_template_csv(study, path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["prompt_text"] == original
    row.update(response_text="answer", timestamp="2026-01-01T00:00:00Z", client_version="v1")
    for prompt in (original, ""):
        row["prompt_text"] = prompt
        assert row_to_record(row, study, None).prompt_text == original
    row["prompt_text"] = task.prompt
    with pytest.raises(ValueError, match="protocol_deviation"):
        row_to_record(row, study, None)
    row["protocol_deviation"] = "sent the edited prompt"
    assert row_to_record(row, study, None).prompt_text == task.prompt


def test_csv_cannot_turn_an_observation_into_a_synthetic_record(study_dir, definition, plan):
    record = make_record(definition, plan, "A:T1:r1")
    write_records(study_dir, [record])
    path = study_dir / "source.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run_id", "timestamp", "client_version", "response_text", "data_origin"])
        writer.writerow([record.run_id, record.timestamp.isoformat(), "1", "example", "synthetic"])
    assert "data_origin" in _reject_batch(Study.load(study_dir), path)


@pytest.mark.parametrize("hash_value", ["private hash", " "])
def test_api_registration_checked_before_import(tmp_path, hash_value):
    study = _api_study(tmp_path, "private-id")
    record = study.records[0]
    write_records(tmp_path, [record])
    record.definition_sha256 = hash_value
    path = tmp_path / "input.jsonl"
    write_jsonl(path, [record])
    assert "definition_sha256" in _reject_batch(study, path)


@pytest.mark.parametrize("field", ["definition_sha256", "experiment_version"])
def test_foreign_api_record_does_not_change_scores_or_usage(tmp_path, field):
    study = study_with_ids(tmp_path, ["private-shared", "private-shared", "unrelated"])
    wrong, valid, legacy = study.records
    setattr(wrong, field, "different")
    legacy.definition_sha256 = None
    result = analyze(study)
    assert not result.validation.ok
    assert result.coverage.invalid_rows == 1
    assert set(result.results.run_id) == {valid.run_id, legacy.run_id}
    assert result.api.input_tokens_sum.sum() == 200
    assert result.api.usage_n.sum() == 2
    assert "private-shared" not in str(result.to_dict())


@pytest.mark.parametrize(
    "field",
    ["input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"],
)
@pytest.mark.parametrize("value", [True, False, "1", 1.0, -1])
def test_api_counts_require_nonnegative_json_integers(tmp_path, field, value):
    study = _api_study(tmp_path, "private-valid", "private-invalid")
    valid, invalid = [r.model_dump(mode="json") for r in study.records]
    invalid["api_reported"][field] = value
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(valid) + "\n" + json.dumps(invalid) + "\n")
    assert field in _reject_batch(study, source)

    study.records_path.write_bytes(source.read_bytes())
    loaded = Study.load(tmp_path)
    assert [(e.file, e.line) for e in loaded.load_errors] == [("records.jsonl", 2)]
    analysis = analyze(loaded)
    assert analysis.coverage.unreadable_rows == 1
    assert analysis.api.usage_n.sum() == 1
    assert analysis.api.input_tokens_sum.sum() == 100


def test_stored_api_hash_distinguishes_blank_from_legacy_missing_or_null(tmp_path):
    study = _api_study(tmp_path, "a", "b", "c")
    blank, legacy, missing = [r.model_dump(mode="json") for r in study.records]
    blank["definition_sha256"] = " \t"
    legacy["definition_sha256"] = None
    del missing["definition_sha256"]
    study.records_path.write_text("".join(json.dumps(r) + "\n" for r in [blank, legacy, missing]))
    loaded = Study.load(tmp_path)
    assert [e.line for e in loaded.load_errors] == [1]
    assert "definition_sha256" in loaded.load_errors[0].message
    assert analyze(loaded).coverage.included == 2


@pytest.mark.parametrize("source", ["stored", "same batch"])
def test_api_import_checks_new_collisions_in_the_proposed_ledger(tmp_path, source):
    study = _api_study(tmp_path, "private-id", "second", "third")
    first, second, third = study.records
    write_records(tmp_path, [first, second])
    second.api_reported.response_id = " private-id "
    path = tmp_path / "input.jsonl"
    write_jsonl(path, [second, third] if source == "stored" else [first, second, third])
    assert "Duplicate API response ID" in _reject_batch(study, path)


def test_api_merge_checks_records_added_since_preview_and_allows_atomic_swaps(tmp_path):
    study = _api_study(tmp_path, "one", "two")
    first, second = study.records
    write_records(tmp_path, [first])
    stale = Study.load(tmp_path)
    first.api_reported.response_id = "two"
    merge_records(stale, [first], replace=True, dry_run=True)
    append_jsonl(stale.records_path, [second])
    before = stale.records_path.read_bytes()
    with pytest.raises(StudyError, match="Duplicate API response ID"):
        merge_records(stale, [first], replace=True, dry_run=False)
    assert stale.records_path.read_bytes() == before
    second.api_reported.response_id = "one"
    merge_records(stale, [first, second], replace=True, dry_run=False)
    assert [r.api_reported.response_id for r in stale.records] == ["two", "one"]


def test_api_preflight_disregards_excluded_copies_and_unrelated_existing_conflicts(tmp_path):
    study = _api_study(tmp_path, "old", "old", "distinct", "distinct")
    write_records(tmp_path, study.records[:2])
    study.records[3].protocol_deviation = "copied response"
    result = merge_records(study, study.records[2:], replace=False, dry_run=False)
    assert len(result.added) == 2
    assert analyze(study).coverage.included == 1
