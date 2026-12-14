from __future__ import annotations

import csv
import json
import shlex

import pytest
from typer.testing import CliRunner

from mblab import cli
from mblab.cli import app
from mblab.csvcells import FORMULA_STARTS
from mblab.plan import generate_plan
from mblab.study import Study, save_plan

from .conftest import make_record, write_records

runner = CliRunner()
ENV = {"COLUMNS": "200", "NO_COLOR": "1"}


def run(*args, input=None):
    return runner.invoke(app, [str(a) for a in args], input=input, env=ENV)


@pytest.fixture
def planned(tmp_path):
    root = tmp_path / "study"
    assert run("init", root).exit_code == 0
    assert run("plan", "-s", root, "--show", "3").exit_code == 0
    return root


def test_version_and_help():
    assert "mblab" in run("--version").output
    result = run("--help")
    assert result.exit_code == 0
    for command in ("init", "plan", "status", "next", "record", "template", "import", "validate"):
        assert command in result.output


def test_init_refuses_to_overwrite(planned):
    again = run("init", planned)
    assert again.exit_code == 2 and "already exists" in again.output
    assert run("init", planned, "--force").exit_code == 0


def test_init_unknown_template(tmp_path):
    result = run("init", tmp_path / "x", "--template", "nope")
    assert result.exit_code == 2 and "unknown template" in result.output


def test_plan_refuses_to_overwrite(planned):
    again = run("plan", "-s", planned)
    assert again.exit_code == 2 and "already exists" in again.output
    assert run("plan", "-s", planned, "--force", "--show", "0").exit_code == 0


def test_commands_need_a_study(tmp_path):
    result = run("status", "-s", tmp_path)
    assert result.exit_code == 2 and "mblab init" in result.output


def test_next_and_status(planned):
    result = run("next", "-s", planned)
    assert result.exit_code == 0
    assert "Run B:T1:r1" in result.output
    assert "Set the default model selection to: Pro" in result.output
    assert "A train departs at 09:47" in result.output
    status = run("status", "-s", planned)
    assert status.exit_code == 0 and "Recorded 0 of 72" in status.output


def test_status_counts_distinct_planned_runs(study_dir, definition, plan):
    duplicate = make_record(definition, plan, "B:T1:r1")
    conflict = duplicate.model_copy(update={"protocol_deviation": "different settings"})
    excluded = make_record(definition, plan, "A:T1:r1", protocol_deviation="wrong client")
    wrong_condition = make_record(definition, plan, "C:T1:r1").model_copy(
        update={"condition_id": "D", "protocol_deviation": "wrong condition"}
    )
    foreign = excluded.model_copy(update={"run_id": "unplanned"})
    write_records(study_dir, [duplicate, conflict, excluded, wrong_condition, foreign])

    result = run("status", "-s", study_dir)

    assert result.exit_code == 0, result.output
    assert "Recorded 3 of 72 planned runs." in result.output
    assert "Readable record rows: 5" in result.output
    assert "Next run: #2 B:T5:r1" in result.output
    rows = [
        [cell.strip() for cell in line.strip("│").split("│")]
        for line in result.output.splitlines()
        if line.startswith("│")
    ]
    assert {row[0]: row[-2:] for row in rows} == {
        "A": ["1/18", "1"],
        "B": ["1/18", "0"],
        "C": ["1/18", "0"],
        "D": ["0/18", "0"],
    }


def test_collection_instructions_preserve_literal_values_and_arguments(tmp_path, definition):
    root = tmp_path / "study's [pilot]"
    root.mkdir()
    definition.title = "Selection [pilot]"
    definition.task("T1").title = "Train [morning]"
    definition.condition("B").label = "Control [default]"
    definition.option("pro").label = "Pro [preview]"
    (root / "experiment.yaml").write_text(definition.model_dump_json(), encoding="utf-8")
    plan = generate_plan(definition)
    first = plan.runs[0]
    first.run_id = "trial [first]"
    save_plan(plan, root / "plan.json")

    status = run("status", "-s", root)
    nxt = run("next", "-s", root)

    assert status.exit_code == nxt.exit_code == 0
    assert definition.title in status.output and "Pro [preview]" in status.output
    status_line = next(line for line in status.output.splitlines() if line.startswith("Next run:"))
    header, _, command = status_line.partition(" — ")
    assert first.run_id in header
    assert shlex.split(command) == ["mblab", "next", "-s", str(root), "--copy"]
    for value in (first.run_id, "Train [morning]", "Control [default]", "Pro [preview]"):
        assert value in nxt.output
    command = nxt.output.split("After the response: ")[1].strip()
    assert shlex.split(command) == ["mblab", "record", "-s", str(root), "--run-id", first.run_id]


def _record_input(response: str, latency: str = "42", label: str = "Pro") -> str:
    answers = [
        "completed",  # status
        *response.splitlines(),
        ".",
        label,
        "below the response",  # where
        "shown",  # thinking indicator
        "Thought for 1m 5s",
        latency,
        "2026-11-20T10:00:00+09:00",  # time sent
        "1.2026.300",  # client version
        "disabled",
        "inactive",
        "none",
        "none",
        "wifi",
        "y",  # new conversation
        "",  # deviation
        "a note",
        "tester",
        "y",  # save
    ]
    return "\n".join(answers) + "\n"


def test_next_and_record_use_registered_prompt_after_edits(study_dir, definition, plan):
    task = definition.task(plan.runs[0].task_id)
    original = task.prompt
    task.prompt = "Edited question"
    (study_dir / "experiment.yaml").write_text(definition.model_dump_json())
    for result in (
        run("next", "-s", study_dir),
        run("record", "-s", study_dir, "--no-copy-prompt", input=_record_input("answer")),
    ):
        assert result.exit_code == 0, result.output
        assert original[:30] in result.output and task.prompt not in result.output
        assert "Showing the registered prompt" in result.output
    assert Study.load(study_dir).records[0].prompt_text == original


def test_record_interactive(planned):
    label = "Pro [preview]"
    result = run(
        "record",
        "-s",
        planned,
        "--no-copy-prompt",
        input=_record_input("Some work\nANSWER: 265", label=label),
    )
    assert result.exit_code == 0, result.output
    assert "Saved to" in result.output
    (rec,) = Study.load(planned).records
    assert rec.run_id == "B:T1:r1"
    assert rec.response_text == "Some work\nANSWER: 265"
    assert rec.observed_model_label == label and f"label={label}, thinking=" in result.output
    assert rec.thinking_seconds == 65
    assert rec.latency_seconds == 42 and rec.latency_method == "manual_stopwatch"
    assert rec.confounders["network"] == "wifi"
    assert rec.notes == "a note" and rec.recorded_by == "tester"

    again = run("record", "-s", planned, "--run-id", "B:T1:r1", input="\n")
    assert again.exit_code == 2 and "already has a record" in again.output


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("NaN", "finite, nonnegative"),
        ("inf", "finite, nonnegative"),
        ("-0.5", "finite, nonnegative"),
        ("1e20", "too large"),
        ("1e11", "too large"),
        ("1,050", "ambiguous"),
        ("1e-400", "without rounding"),
        ("0.99999999999999999", "without rounding"),
    ],
)
def test_record_reprompts_for_invalid_stopwatch_without_losing_response(planned, invalid, message):
    response = "Calculation\nANSWER: 265"
    result = run(
        "record",
        "-s",
        planned,
        "--no-copy-prompt",
        input=_record_input(response, f"{invalid}\n0,5"),
    )

    assert result.exit_code == 0, result.output
    assert message in result.output
    assert result.output.count("Stopwatch seconds (blank if not measured)") == 2
    (record,) = Study.load(planned).records
    assert record.response_text == response
    assert record.latency_seconds == 0.5 and record.latency_method == "manual_stopwatch"


@pytest.mark.parametrize(
    "invalid",
    [
        "2026-11-20T10:00:00.1234569+09:00",
        "2026-11-20T10:00:00+09:60",
        "2026-11-20T10:00:00",
        "0001-01-01T00:00:00+00:00:30",
        "not a timestamp",
    ],
)
def test_record_reprompts_for_invalid_send_time_without_losing_response(planned, invalid):
    # Given a completed response and an invalid time followed by an exact correction.
    response = "Calculation\nANSWER: 265"
    corrected = "2026-11-20T10:00:00.654321000+09:00"
    answers = _record_input(response).replace(
        "2026-11-20T10:00:00+09:00", f"{invalid}\n{corrected}"
    )
    # When recording through the interactive CLI.
    result = run("record", "-s", planned, "--no-copy-prompt", input=answers)
    # Then only the corrected timestamp is stored and the response remains intact.
    assert result.exit_code == 0, result.output
    (record,) = Study.load(planned).records
    assert record.response_text == response
    assert record.timestamp.isoformat() == "2026-11-20T10:00:00.654321+09:00"


def test_record_from_file_with_no_latency(planned, tmp_path):
    response = tmp_path / "resp.txt"
    response.write_text("ANSWER: 633", encoding="utf-8")
    answers = "\n".join(
        ["completed", "", "not_shown", "", "2026-11-20T10:00:00+09:00", "1.0"]
        + ["unknown"] * 5
        + ["y", "", "", "", "y"]
    )
    result = run(
        "record",
        "-s",
        planned,
        "--run-id",
        "B:T5:r1",
        "--response-file",
        response,
        input=answers + "\n",
    )
    assert result.exit_code == 0, result.output
    (rec,) = Study.load(planned).records
    assert rec.latency_method == "not_measured" and rec.observed_model_label is None


def test_template_import_validate_cycle(planned):
    assert run("template", "-s", planned).exit_code == 0
    path = planned / "exports" / "entry-template.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(
        timestamp="2026-11-20T10:00:00", client_version="1.0", response_text="ANSWER: 265"
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    failed = run("import", path, "-s", planned)
    assert failed.exit_code == 2 and "nothing was imported" in failed.output

    dry = run("import", path, "-s", planned, "--default-tz", "Asia/Seoul", "--dry-run")
    assert dry.exit_code == 0 and "Would import 1 new" in dry.output
    assert Study.load(planned).records == []

    ok = run("import", path, "-s", planned, "--default-tz", "Asia/Seoul")
    assert ok.exit_code == 0 and "Imported 1 new" in ok.output

    dup = run("import", path, "-s", planned, "--default-tz", "Asia/Seoul")
    assert dup.exit_code == 2 and "already exist" in dup.output

    result = run("validate", "-s", planned)
    assert result.exit_code == 0
    assert "missing_confounder" in result.output  # confounders were left blank
    strict = run("validate", "-s", planned, "--strict")
    assert strict.exit_code == 1


def test_validate_fails_on_errors(planned):
    (planned / "records.jsonl").write_text(json.dumps({"run_id": "x"}) + "\n", encoding="utf-8")
    result = run("validate", "-s", planned)
    assert result.exit_code == 1 and "unreadable_line" in result.output


def test_demo_analyze_and_export(tmp_path):
    root = tmp_path / "demo"
    created = run("demo", root)
    assert created.exit_code == 0 and "SYNTHETIC DEMO DATA" in created.output
    result = run("analyze", "-s", root, "--json", root / "reports" / "analysis.json")
    assert result.exit_code == 0, result.output
    assert "SYNTHETIC DEMO DATA" in result.output
    for heading in ("Conditions", "Displayed model labels", "Pairwise differences"):
        assert heading in result.output
    payload = json.loads((root / "reports" / "analysis.json").read_text())
    assert payload["synthetic_data"] is True

    assert run("export", "-s", root).exit_code == 0
    with (root / "exports" / "results.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 68 and rows[0]["synthetic_data"] == "True"
    assert run("export", "-s", root, "--format", "json").exit_code == 0
    assert len(json.loads((root / "exports" / "results.json").read_text())) == 68
    assert run("export", "-s", root, "--format", "xml").exit_code == 2

    again = run("demo", root)
    assert again.exit_code == 2 and "not empty" in again.output


def _runs_as_formula(value: str) -> bool:
    """True if a spreadsheet would run this CSV cell as a formula (numbers never are)."""
    if not value or value[0] not in FORMULA_STARTS:
        return False
    try:
        float(value.replace(",", "."))
    except ValueError:
        return True
    return False


def test_export_csv_shows_formula_text_as_text(study_dir, definition, plan):
    first, second = sorted(plan.runs, key=lambda r: r.sequence)[:2]
    formula = '=HYPERLINK("https://example.invalid","Open")'
    write_records(
        study_dir,
        [
            make_record(definition, plan, first.run_id, response_text=formula),
            make_record(definition, plan, second.run_id, response_text="- one\n- two"),
        ],
    )
    assert run("export", "-s", study_dir).exit_code == 0
    with (study_dir / "exports" / "results.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = {r["run_id"]: r for r in csv.DictReader(handle)}
    assert rows[first.run_id]["response_text"] == "'" + formula
    assert rows[second.run_id]["response_text"] == "'- one\n- two"
    assert rows[first.run_id]["latency_seconds"] == "10.0"  # numbers are not touched
    for row in rows.values():
        assert not [v for v in row.values() if _runs_as_formula(v)], row


def test_analyze_without_records_shows_no_numbers(planned):
    result = run("analyze", "-s", planned)
    assert result.exit_code == 0
    assert "No observations recorded yet" in result.output
    assert "Conditions" not in result.output


def test_analyze_distinguishes_pending_grades_from_failed_attempts(manual_study, tmp_path):
    study = Study.load(manual_study)
    records = [row for row in study.records if row.condition_id == "A"]
    pending, failed, excluded = records
    write_records(
        manual_study,
        [
            pending,
            failed.model_copy(update={"response_status": "refused"}),
            excluded.model_copy(update={"protocol_deviation": "used another client"}),
        ],
    )
    dest = tmp_path / "summary.json"

    result = run("analyze", "-s", manual_study, "--json", dest)

    assert result.exit_code == 0, result.output
    assert "0/1 (0%)" in result.output
    assert "Awaiting manual grading: 1" in result.output
    rows = {row["condition_id"]: row for row in json.loads(dest.read_text())["conditions"]}
    assert rows["A"]["accuracy"] is None
    assert (rows["A"]["success_denominator"], rows["A"]["success_rate"]) == (1, 0)
    assert (rows["C"]["success_denominator"], rows["C"]["success_rate"]) == (0, None)


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_export_keeps_label_evidence_and_explains_omissions(study_dir, definition, plan, fmt):
    first, second, third = plan.runs[:3]
    label = " Pro [trial]\rsecond line "
    location = "@header [badge]\t"
    kept = make_record(
        definition, plan, first.run_id, observed_model_label=label, observed_label_location=location
    )
    excluded = make_record(definition, plan, second.run_id, protocol_deviation="wrong client")
    duplicate = make_record(definition, plan, third.run_id)
    write_records(study_dir, [kept, excluded, duplicate, duplicate])
    with (study_dir / "records.jsonl").open("ab") as handle:
        handle.write(b"{\n")
    out = study_dir / f"results.{fmt}"

    result = run("export", "-s", study_dir, "--format", fmt, "--out", out)

    assert result.exit_code == 0, result.output
    if fmt == "csv":
        with out.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [row["observed_label_location"] for row in rows] == ["'" + location, ""]
    else:
        rows = json.loads(out.read_bytes())
        assert [row["observed_label_location"] for row in rows] == [location, None]
    assert rows[0]["observed_model_label"] == label
    assert [row["run_id"] for row in rows] == [first.run_id, second.run_id]
    assert "1 included" in result.output and "1 excluded by protocol" in result.output
    assert "2 invalid" in result.output and "1 unreadable" in result.output


def test_grade_export_without_manual_tasks(planned):
    result = run("grade", "export", "-s", planned)
    assert result.exit_code == 2 and "method: manual" in result.output


def test_plan_force_is_refused_once_records_exist(planned):
    assert run("plan", "-s", planned, "--force", "--seed", "7").exit_code == 0  # no records yet
    before = (planned / "plan.json").read_bytes()
    study = Study.load(planned)
    plan = study.require_plan()
    first = min(plan.runs, key=lambda r: r.sequence)
    write_records(planned, [make_record(study.definition, plan, first.run_id)])
    result = run("plan", "-s", planned, "--force", "--seed", "8")
    assert result.exit_code == 2 and "already recorded" in result.output
    assert (planned / "plan.json").read_bytes() == before


@pytest.mark.parametrize("keep_plan", [True, False])
@pytest.mark.parametrize(
    ("name", "evidence"),
    [
        ("api-unrecorded.jsonl", b'{"run_id":"B:T1:r1"}\n'),
        ("api-unrecorded.jsonl", b"interrupted"),
        ("records.jsonl", b"\xff"),
        ("grades.jsonl", b"damaged"),
    ],
)
def test_plan_preserves_collection_evidence(planned, keep_plan, name, evidence):
    plan_path = planned / "plan.json"
    if not keep_plan:
        plan_path.unlink()
    (planned / name).write_bytes(evidence)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in planned.iterdir()}
    result = run("plan", "-s", planned, "--force", "--seed", "7")
    assert result.exit_code == 2 and "original plan.json" in result.output
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in planned.iterdir()} == before


def test_plan_allows_empty_ledgers(planned):
    for name in ("api-unrecorded.jsonl", "records.jsonl", "grades.jsonl"):
        (planned / name).write_bytes(b" \r\n")
    assert run("plan", "-s", planned, "--force", "--seed", "7").exit_code == 0
    assert Study.load(planned).require_plan().seed == 7


def test_record_never_prefills_per_run_confounders(planned, monkeypatch):
    assert (
        run(
            "record", "-s", planned, "--no-copy-prompt", input=_record_input("ANSWER: 265")
        ).exit_code
        == 0
    )
    asked: dict[str, str | None] = {}
    real = cli._choose

    def spy(question, choices, default):
        asked[question] = default
        return real(question, choices, default)

    monkeypatch.setattr(cli, "_choose", spy)
    second = run("record", "-s", planned, "--no-copy-prompt", input=_record_input("ANSWER: 1"))
    assert second.exit_code == 0, second.output
    definition = Study.load(planned).definition
    for conf in definition.confounders:
        if conf.per_run:
            assert asked[conf.question] is None, conf.id  # tools, notices: always asked
        else:
            assert asked[conf.question] is not None, conf.id  # carried over from the last run
