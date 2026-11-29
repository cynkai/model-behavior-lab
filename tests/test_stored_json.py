from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.benchmark import Benchmark
from mblab.cli import app
from mblab.exchange import merge_records
from mblab.schema import ManualGrade
from mblab.study import Study, StudyError

from .conftest import FIXED_NOW, make_record


@pytest.mark.parametrize("target", [b'"seed":', b'"sequence":'])
def test_ambiguous_plan_is_refused_before_registration_changes(study_dir: Path, target: bytes):
    path = study_dir / "plan.json"
    raw = path.read_bytes()
    assert target in raw
    ambiguous = raw.replace(target, target + b"0," + target, 1)
    path.write_bytes(ambiguous)

    result = CliRunner().invoke(app, ["plan", "-s", str(study_dir), "--force"])

    assert result.exit_code == 2
    assert "plan.json" in result.output and "duplicate JSON key" in result.output
    assert path.read_bytes() == ambiguous


def test_plan_with_non_utf8_bytes_reports_a_file_error(study_dir: Path):
    (study_dir / "plan.json").write_bytes(b"\xff")
    result = CliRunner().invoke(app, ["validate", "-s", str(study_dir)])
    assert result.exit_code == 2 and "UTF-8" in result.output and "plan.json" in result.output


def test_stored_responses_retain_json_string_validation(study_dir: Path):
    study = Study.load(study_dir)
    plan = study.require_plan()
    record = make_record(study.definition, plan, plan.runs[0].run_id, response_text="PLACEHOLDER")
    data = record.model_dump_json()
    lines = [data.replace("PLACEHOLDER", escaped) for escaped in (r"\ud83d\ude42", r"\ud83d")]
    study.records_path.write_text("\n".join(lines), encoding="utf-8")

    loaded = Study.load(study_dir)

    assert [row.response_text for row in loaded.records] == ["🙂"]
    assert [(error.file, error.line) for error in loaded.load_errors] == [("records.jsonl", 2)]


def test_replacement_preserves_a_conflicting_record_and_its_line_ending(study_dir: Path):
    study = Study.load(study_dir)
    plan = study.require_plan()
    first, second = (make_record(study.definition, plan, r.run_id) for r in plan.runs[:2])
    bad = (
        first.model_dump_json()
        .replace('"confounders":{', '"confounders":{"pri\\u0076ate":"secret","private":"other",', 1)
        .encode()
    )
    old = bad + b"\r\n" + second.model_dump_json().encode() + b"\n"
    study.records_path.write_bytes(old)

    loaded = Study.load(study_dir)
    assert loaded.records == [second]
    (error,) = loaded.load_errors
    assert error.line == 1 and error.file == "records.jsonl"
    assert "duplicate JSON key" in error.message
    assert all(value not in error.message for value in ("private", "secret", "other"))
    updated = second.model_copy(update={"notes": "checked"})
    result = merge_records(loaded, [updated], replace=True, dry_run=False)

    assert result.unreadable_kept == [1] and result.replaced == [second.run_id]
    assert (
        study.records_path.read_bytes()
        == bad + b"\r\n" + updated.model_dump_json().encode() + b"\n"
    )
    assert (study_dir / "records.jsonl.bak").read_bytes() == old


def test_ambiguous_grade_does_not_contribute_a_score(study_dir: Path):
    grade = ManualGrade(
        run_id="A:T1:r1", points=1, max_points=2, grader_id="g", blind=True, graded_at=FIXED_NOW
    )
    good = grade.model_dump_json()
    bad = '{"points":2,' + good[1:]
    (study_dir / "grades.jsonl").write_text(good + "\n\n" + bad)

    loaded = Study.load(study_dir)

    assert loaded.grades == [grade]
    (error,) = loaded.load_errors
    assert error.file == "grades.jsonl" and error.line == 3
    assert "duplicate JSON key" in error.message


@pytest.mark.parametrize(
    "raw",
    [
        '{"run_id":"old","run_id":"new"}',
        '{"run_id":"old","usage":{"total":0,"total":1}}',
        '{"run_id":"old","tokens":NaN}',
    ],
)
def test_ambiguous_or_nonfinite_held_log_stops_an_api_preview(tmp_path: Path, raw: str):
    cli = CliRunner()
    root = tmp_path / "api"
    assert (
        cli.invoke(app, ["init", str(root), "--template", "openai-reasoning-effort"]).exit_code == 0
    )
    assert cli.invoke(app, ["plan", "-s", str(root)]).exit_code == 0
    path = root / "api-unrecorded.jsonl"
    path.write_text('{"run_id":"kept"}\n' + raw + "\n")

    loaded = Study.load(root)
    result = cli.invoke(app, ["run-api", "-s", str(root), "--dry-run"])

    assert loaded.unrecorded_attempts == {"kept": 1}
    assert result.exit_code == 2 and "api-unrecorded.jsonl line 2" in result.output


def test_benchmark_run_with_duplicate_answer_keys_is_refused(tmp_path: Path):
    source = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark-001-constraint-reasoning"
    )
    root = tmp_path / "bench"
    shutil.copytree(source, root)
    path = root / "runs.jsonl"
    raw = path.read_bytes()
    target = b'"answers": {'
    assert target in raw
    path.write_bytes(raw.replace(target, target + b'"count":"21","count":"22",', 1))

    with pytest.raises(StudyError, match=r"runs.jsonl line 1: duplicate JSON key"):
        Benchmark.load(root)
