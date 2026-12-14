"""Smoke tests for the Streamlit dashboard via streamlit.testing (no browser)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from mblab.dashboard import PAGES
from mblab.demo import create_demo_study
from mblab.formatting import md_text
from mblab.plan import generate_plan
from mblab.schema import ExperimentDefinition, ManualGrade
from mblab.study import Study, append_jsonl, parse_definition, save_plan, template_text

from .conftest import FIXED_NOW, make_record, write_records

APP = str(Path(__file__).resolve().parents[1] / "src" / "mblab" / "dashboard" / "app.py")


def _app(monkeypatch, root) -> AppTest:
    monkeypatch.setenv("MBLAB_STUDY", str(root))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _charts(at: AppTest) -> int:
    return len(at.get("vega_lite_chart"))


def _goto(at: AppTest, page: str) -> AppTest:
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, at.exception
    return at


def _answer_per_run_confounders(at: AppTest, value: str = "none") -> None:
    """Per-run confounders (tools, notices) start empty and must be answered."""
    for box in at.selectbox:
        if box.value is None:
            box.set_value(value)


def test_overview_counts_duplicate_rows_separately_from_missing_runs(
    monkeypatch, study_dir, definition, plan
):
    duplicate = make_record(definition, plan, plan.runs[0].run_id)
    excluded_copy = duplicate.model_copy(update={"protocol_deviation": "interrupted"})
    write_records(study_dir, [duplicate, excluded_copy])
    at = _app(monkeypatch, study_dir)
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Readable rows"] == "2"
    assert metrics["Included"] == "0"
    assert metrics["Missing runs"] == str(len(plan.runs) - 1)
    assert any("Invalid rows: 2" in caption.value for caption in at.caption)
    _goto(at, "Run plan & recording")
    statuses = at.dataframe[-1].value.set_index("run")["status"]
    assert statuses.loc[duplicate.run_id] == "invalid record"
    assert at.selectbox(key="run-select").value == plan.runs[1].run_id
    _goto(at, "Task-level results")
    assert any("No included observations" in message.value for message in at.info)


def test_task_page_shows_manual_coverage_and_agreement(monkeypatch, manual_study):
    study = Study.load(manual_study)
    page = _goto(_app(monkeypatch, manual_study), "Task-level results")
    empty = page.dataframe[0].value.iloc[0]
    assert empty["eligible runs"] == 6 and empty["grader pairs"] == 0
    assert empty["exact point agreement"] == "—"
    append_jsonl(
        study.grades_path,
        [
            ManualGrade(
                run_id=study.records[0].run_id,
                grader_id=grader,
                points=points,
                max_points=2,
                graded_at=FIXED_NOW,
                blind=True,
            )
            for grader, points in (("a", 0), ("b", 1))
        ],
    )
    page.run()
    assert not page.exception
    row = page.dataframe[0].value.iloc[0]
    assert row["task"] == "T7" and row["runs with 2+ graders"] == 1
    assert row["exact point agreement"] == "0/1 (0%)"
    assert row["pass/fail agreement"] == "1/1 (100%)"


def test_every_page_renders_demo_data_with_synthetic_banner(monkeypatch, tmp_path):
    create_demo_study(tmp_path / "demo")
    at = _app(monkeypatch, tmp_path / "demo")
    for page in PAGES:
        _goto(at, page)
        assert any("SYNTHETIC DEMO DATA" in e.value for e in at.error), page
    _goto(at, "Condition comparison")
    assert _charts(at) == 3
    _goto(at, "Task-level results")
    assert _charts(at) == 2


def test_demo_pilot_keeps_both_warnings_and_disables_entry_after_edits(
    monkeypatch, study_dir, definition
):
    definition.pilot = definition.demo = True
    save_plan(generate_plan(definition, now=FIXED_NOW), study_dir / "plan.json")
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    assert any("SYNTHETIC DEMO DATA" in e.value for e in at.error)
    assert any("PILOT DATA" in w.value for w in at.warning)
    assert not at.text_area


def test_no_charts_without_observations(monkeypatch, study_dir):
    at = _app(monkeypatch, study_dir)
    assert not [e for e in at.error if "SYNTHETIC" in e.value]
    for page in PAGES:
        _goto(at, page)
        assert _charts(at) == 0, page
    _goto(at, "Condition comparison")
    assert any("No observations recorded yet" in i.value for i in at.info)


@pytest.mark.parametrize("unscored_failure", [False, True])
def test_conditions_show_pending_manual_measurements(monkeypatch, manual_study, unscored_failure):
    from mblab.analysis import analyze

    study = Study.load(manual_study)
    records = []
    for record in study.records:
        updates = {}
        if record.condition_id == "A":
            if record.repetition == 1:
                updates = {"latency_seconds": 0.0}
            elif record.repetition == 2:
                updates = {
                    "latency_seconds": None,
                    "latency_method": "not_measured",
                    "latency_confidence": None,
                }
            else:
                updates = {"latency_seconds": 999.0, "protocol_deviation": "interrupted"}
        elif unscored_failure and record.repetition == 3:
            updates = {"response_status": "error", "response_text": ""}
        records.append(record.model_copy(update=updates))
    write_records(study.root, records)
    analysis = analyze(Study.load(study.root))
    assert not analysis.has_scored_data

    page = _goto(_app(monkeypatch, manual_study), "Condition comparison")

    assert _charts(page) == 2  # response times and labels, without accuracy
    assert any("No scored responses yet" in item.value for item in page.info)
    tables = [item.value for item in page.dataframe]
    summary = next(table for table in tables if "pending manual grades" in table).set_index(
        "condition"
    )
    assert summary.loc["A", "pending manual grades"] == 2
    assert summary.loc["A", "success rate"] == "— (0/0)"
    assert summary.loc["C", "pending manual grades"] == (2 if unscored_failure else 3)
    assert summary.loc["C", "success rate"] == ("0/1 (0%)" if unscored_failure else "— (0/0)")
    timing = next(table for table in tables if "method" in table).set_index("condition")
    assert timing.loc["A", "n"] == 1
    assert timing.loc["A", "median"] == "0.0 s"
    assert timing.loc["C", "n"] == 3
    assert timing.loc["C", "median"] == "10.0 s"
    assert any(item.value == "Displayed model labels" for item in page.subheader)
    comparisons = next(table for table in tables if "first" in table)
    latency = comparisons[comparisons["metric"] == "median response time"]
    pair = latency[(latency["first"] == "A") & (latency["second"] == "C")].iloc[0]
    assert pair["n"] == "1/3"
    assert pair["status"] == "insufficient data"


@pytest.mark.parametrize("edited", [False, True])
def test_recording_form_saves_a_record(monkeypatch, study_dir, definition, edited):
    original = definition.task("T1").prompt
    if edited:
        definition.task("T1").prompt = "Edited question"
        (study_dir / "experiment.yaml").write_text(definition.model_dump_json())
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    assert at.code[0].value.startswith("A train departs at 09:47")  # B:T1:r1 is first
    assert any("Showing the registered prompt" in w.value for w in at.warning) == edited
    by_label = {w.label: w for w in at.text_input}
    by_label["Client (app) version"].input("1.2026.300")
    by_label["Stopwatch seconds (blank = not measured)"].input("12.5")
    by_label["Time sent (ISO 8601; blank = now minus stopwatch seconds)"].input(
        "2026-11-20T10:00:00+09:00"
    )
    at.text_area[0].input("Work.\nANSWER: 265")
    _answer_per_run_confounders(at)
    at.button[0].click().run()
    assert not at.exception, at.exception
    (record,) = Study.load(study_dir).records
    assert record.run_id == "B:T1:r1"
    assert record.prompt_text == original
    assert record.latency_seconds == 12.5 and record.latency_method == "manual_stopwatch"
    assert record.response_text == "Work.\nANSWER: 265"
    assert any(md_text("Saved B:T1:r1.") == s.value for s in at.success)


@pytest.mark.parametrize(
    "invalid",
    [
        "2026-11-20T10:00:00.1234569+09:00",
        "2026-11-20T10:00:00+09:60",
        "2026-11-20T10:00:00",
    ],
)
def test_recording_form_recovers_from_invalid_send_time(monkeypatch, study_dir, invalid):
    # Given a response and an invalid explicit timestamp in the recording form.
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    label = "Time sent (ISO 8601; blank = now minus stopwatch seconds)"
    {w.label: w for w in at.text_input}[label].input(invalid)
    response = "Calculation\nANSWER: 265"
    at.text_area[0].input(response)
    _answer_per_run_confounders(at)
    # When submitting, then the form is recoverable and no observation was saved.
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert at.error
    assert not (study_dir / "records.jsonl").exists()
    assert at.text_area[0].value == response
    # When correcting only the timestamp, then the original response is saved exactly.
    {w.label: w for w in at.text_input}[label].input("2026-11-20T10:00:00.123456000+09:00")
    at.button[0].click().run()
    assert not at.exception, at.exception
    (record,) = Study.load(study_dir).records
    assert record.response_text == response
    assert record.timestamp.isoformat() == "2026-11-20T10:00:00.123456+09:00"


@pytest.mark.parametrize(
    "invalid", ["1e20", "1e11", "inf", "NaN", "-0.5", "1e-400", "0.99999999999999999"]
)
def test_recording_form_recovers_from_unusable_stopwatch(monkeypatch, study_dir, invalid):
    # Given an inferred send time and a duration that cannot safely estimate it.
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    label = "Stopwatch seconds (blank = not measured)"
    {w.label: w for w in at.text_input}[label].input(invalid)
    response = "Calculation\nANSWER: 265"
    at.text_area[0].input(response)
    _answer_per_run_confounders(at)
    # When submitting, then there is a form error instead of a crash or saved record.
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert at.error
    assert not (study_dir / "records.jsonl").exists()
    assert at.text_area[0].value == response
    # When correcting the measurement, then estimation and saving work normally.
    {w.label: w for w in at.text_input}[label].input("0,5")
    at.button[0].click().run()
    assert not at.exception, at.exception
    (record,) = Study.load(study_dir).records
    assert record.response_text == response
    assert record.latency_seconds == 0.5
    assert record.timestamp.utcoffset() is not None


def test_recording_is_disabled_for_demo_studies(monkeypatch, tmp_path):
    create_demo_study(tmp_path / "demo")
    at = _goto(_app(monkeypatch, tmp_path / "demo"), "Run plan & recording")
    assert any("recording is disabled" in i.value for i in at.info)
    assert len(at.text_area) == 0


@pytest.fixture
def api_study(tmp_path: Path) -> Study:
    root = tmp_path / "api"
    root.mkdir()
    text = template_text("openai-reasoning-effort")
    (root / "experiment.yaml").write_text(text, encoding="utf-8")
    save_plan(generate_plan(parse_definition(text), now=FIXED_NOW), root / "plan.json")
    return Study.load(root)


def test_conditions_show_token_usage_when_only_record_has_conflicting_status(
    monkeypatch, api_study
):
    plan = api_study.require_plan()
    run = plan.runs[0]
    record = make_record(
        api_study.definition,
        plan,
        run.run_id,
        latency_method="client_timer",
        api_reported={"status": "failed", "input_tokens": 120, "output_tokens": 17},
    )
    write_records(api_study.root, [record])

    page = _goto(_app(monkeypatch, api_study.root), "Condition comparison")

    assert _charts(page) == 0
    (values,) = [table.value for table in page.dataframe]
    row = values.set_index("condition").loc[run.condition_id]
    assert row["runs with API values"] == "0/0"
    assert row["input / output tokens (usage n)"] == "120 / 17 (n=1)"


@pytest.mark.parametrize("status, api_status", [("error", "failed"), ("incomplete", "incomplete")])
def test_conditions_show_unscored_api_measurements(monkeypatch, api_study, status, api_status):
    plan = api_study.require_plan()
    run = plan.runs[0]
    record = make_record(
        api_study.definition,
        plan,
        run.run_id,
        response_status=status,
        response_text="",
        latency_seconds=0.0,
        latency_method="client_timer",
        api_reported={"status": api_status, "input_tokens": 120, "output_tokens": 0},
    )
    write_records(api_study.root, [record])

    page = _goto(_app(monkeypatch, api_study.root), "Condition comparison")

    assert _charts(page) == 1  # measured response time, without accuracy or UI labels
    tables = [item.value for item in page.dataframe]
    summary = next(table for table in tables if "success rate" in table).set_index("condition")
    assert summary.loc[run.condition_id, "correct / scored"] == "0/0"
    assert summary.loc[run.condition_id, "success rate"] == "0/1 (0%)"
    assert summary.loc[run.condition_id, "not completed"] == 1
    timing = next(table for table in tables if "method" in table).iloc[0]
    assert timing["n"] == 1 and timing["median"] == "0.0 s"
    values = next(table for table in tables if "runs with API values" in table)
    row = values.set_index("condition").loc[run.condition_id]
    assert row["runs with API values"] == "1/1"
    assert row["input / output tokens (usage n)"] == "120 / 0 (n=1)"
    assert any("no comparison had enough data" in item.value for item in page.caption)


def test_every_page_renders_an_api_study(monkeypatch, api_study):
    from mblab import api_runner

    from .test_api_runner import FakeClient, _fake_module

    client = FakeClient(delay=0.002)  # so each response time is above 0 s
    api_runner.send_runs(
        api_study,
        api_runner.pending_runs(api_study.require_plan(), set(), 30),
        client=client,
        sdk=_fake_module(client),
        sleep=lambda s: None,
    )
    at = _app(monkeypatch, api_study.root)
    for page in PAGES:
        _goto(at, page)
    _goto(at, "Run plan & recording")
    assert any("manual entry is disabled" in i.value for i in at.info)
    assert len(at.text_area) == 0
    _goto(at, "Condition comparison")
    assert _charts(at) == 2  # accuracy and latency; no displayed-label chart
    assert any("Values reported by the API" in h.value for h in at.subheader)


def test_pilot_study_shows_the_pilot_banner(monkeypatch, study_dir):
    from mblab.pilot import create_pilot_study

    _, root = create_pilot_study(study_dir)
    at = _app(monkeypatch, root)
    for page in PAGES:
        _goto(at, page)
        assert any("PILOT DATA" in w.value for w in at.warning), page


def test_a_run_saved_meanwhile_is_not_overwritten(monkeypatch, study_dir, definition, plan):
    from mblab.study import append_jsonl

    from .conftest import make_record

    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    by_label = {w.label: w for w in at.text_input}
    by_label["Client (app) version"].input("1.0")
    at.text_area[0].input("ANSWER: 265")
    # Another command records the same run while the form is open.
    append_jsonl(
        study_dir / "records.jsonl",
        [make_record(definition, plan, "B:T1:r1", notes="other writer")],
    )
    _answer_per_run_confounders(at)
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("already has a record" in e.value for e in at.error)
    (kept,) = Study.load(study_dir).records
    assert kept.notes == "other writer"


def test_saving_moves_on_and_replacing_needs_the_tick(monkeypatch, study_dir, definition, plan):
    from mblab.study import write_jsonl

    from .conftest import make_record

    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    {w.label: w for w in at.text_input}["Client (app) version"].input("1.0")
    at.text_area[0].input("ANSWER: 265")
    _answer_per_run_confounders(at)
    at.button[0].click().run()
    assert at.selectbox(key="run-select").value == "B:T5:r1"  # the next pending run

    write_jsonl(
        study_dir / "records.jsonl", [make_record(definition, plan, "B:T1:r1", notes="first")]
    )
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    at.selectbox(key="run-select").set_value("B:T1:r1").run()
    assert any("already has a record" in w.value for w in at.warning)
    {w.label: w for w in at.text_input}["Notes"].input("second")
    at.text_area[0].input("ANSWER: 265")
    at.checkbox[-1].check()  # "Replace the existing record for this run"
    _answer_per_run_confounders(at)
    at.button[0].click().run()
    assert not at.exception, at.exception
    (record,) = [r for r in Study.load(study_dir).records if r.run_id == "B:T1:r1"]
    assert record.notes == "second"
    assert (study_dir / "records.jsonl.bak").exists()


PAYLOAD = "![pixel](https://example.invalid/p.png) [open](https://example.invalid/x)"


def _markdown_strings(at: AppTest) -> list[str]:
    """Everything Streamlit renders as Markdown: text, captions, alerts, widget labels."""
    texts = []
    for elements in (
        at.title,
        at.subheader,
        at.markdown,
        at.caption,
        at.error,
        at.warning,
        at.info,
        at.success,
    ):
        texts += [e.value for e in elements]
    for widgets in (at.selectbox, at.multiselect, at.text_input, at.expander):
        texts += [w.label for w in widgets]
    return texts


def test_text_from_a_study_is_never_rendered_as_markdown(monkeypatch, tmp_path):
    # A study shared by someone else: Markdown in its definition or records must not
    # turn into links or images that load from a remote server.
    data = yaml.safe_load(template_text())
    data["title"] = f"Shared study {PAYLOAD}"
    data["service"] = PAYLOAD
    data["research_questions"] = [PAYLOAD]
    data["hypotheses"][0]["statement"] = PAYLOAD
    data["hypotheses"][0]["predictions"] = [PAYLOAD]
    data["not_observable"] = [PAYLOAD]
    data["latency_protocol"] = PAYLOAD
    data["confounders"][0]["question"] = PAYLOAD
    definition = ExperimentDefinition.model_validate(data)
    plan = generate_plan(definition, now=FIXED_NOW)
    root = tmp_path / "shared"
    root.mkdir()
    (root / "experiment.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    save_plan(plan, root / "plan.json")
    first, second = sorted(plan.runs, key=lambda r: r.sequence)[:2]
    write_records(
        root,
        [
            make_record(definition, plan, first.run_id, protocol_deviation=PAYLOAD),
            make_record(definition, plan, second.run_id, client_version=PAYLOAD),
        ],
    )
    at = _app(monkeypatch, root)
    shown = []
    for page in PAGES:
        _goto(at, page)
        texts = _markdown_strings(at)
        assert not [t for t in texts if "](https://example.invalid" in t], page
        shown += texts
    # The payload reached the pages, escaped: from the title, the confounder question
    # (a widget label), a validation note (record text), and the methodology page.
    assert any(md_text(f"Shared study {PAYLOAD}") == t for t in shown)
    assert md_text(PAYLOAD) in shown
    assert any(md_text(PAYLOAD) in t for t in shown if t.startswith("- `excluded_record`"))


def test_per_run_confounders_are_never_carried_over(monkeypatch, study_dir):
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    {w.label: w for w in at.text_input}["Client (app) version"].input("1.0")
    at.text_area[0].input("ANSWER: 265")
    at.button[0].click().run()  # tools_used and switch_notice left unanswered
    assert any("Not saved: answer" in e.value for e in at.error)
    assert Study.load(study_dir).records == []
    _answer_per_run_confounders(at, "none")
    at.button[0].click().run()
    assert len(Study.load(study_dir).records) == 1
    # The next run's form starts empty again for per-run confounders, not with "none".
    assert sum(1 for box in at.selectbox if box.value is None) == 2


def test_held_api_runs_are_shown_where_run_api_skips_them(monkeypatch, api_study):
    from mblab import api_runner

    from .test_api_runner import FakeClient, _fake_module, make_response

    root = api_study.root
    client = FakeClient(script=[make_response(status="in_progress")])
    for limit in (1, 2):  # the first response cannot be recorded; the second run is
        study = Study.load(root)
        api_runner.send_runs(
            study,
            api_runner.pending_runs(
                study.require_plan(),
                study.recorded_run_ids(),
                limit,
                api_runner.held_runs(study).run_ids,
            )[-1:],
            client=client,
            sdk=_fake_module(client),
            sleep=lambda s: None,
        )
    held_runs = api_runner.held_runs(Study.load(root))
    (held,) = held_runs.runs
    at = _goto(_app(monkeypatch, root), "Run plan & recording")
    assert md_text(held_runs.describe()) in [w.value for w in at.warning]
    assert "1 run(s) held back" in held_runs.describe() and held.run_id in held_runs.describe()
    plan_table = at.dataframe[-1].value
    assert plan_table.set_index("run").loc[held.run_id, "status"] == "held back"
    assert at.selectbox(key="run-select").value != held.run_id  # the next run to send

    # An unreadable later attempt blocks the runner, even with other pending runs.
    log = root / api_runner.UNRECORDED_FILE
    original = log.read_bytes()
    log.write_bytes(original + b"{incomplete\n")
    at.run()
    assert not at.exception
    assert any(md_text("api-unrecorded.jsonl line 2") in e.value for e in at.error)
    assert "Next run" not in [h.value for h in at.subheader]
    assert not at.code
    assert not any(box.key == "run-select" for box in at.selectbox)
    plan_table = at.dataframe[-1].value
    assert plan_table.set_index("run").loc[held.run_id, "status"] == "held back"
    assert "unrecorded" in set(plan_table["status"])

    log.write_bytes(original)
    at.run()
    assert not at.exception
    assert "Next run" in [h.value for h in at.subheader]
    assert at.selectbox(key="run-select").value != held.run_id


def test_a_benchmark_directory_gets_the_benchmark_page(monkeypatch):
    from .test_benchmark import BENCH

    at = _app(monkeypatch, BENCH)
    assert [t.value for t in at.title] == [
        md_text("ChatGPT Model Selection Override — Constraint Reasoning")
    ]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {
        "Full task success": "4 of 6",
        "Partially correct": "2 of 6",
        "Exact count": "4 of 6",
        "Valid orders given": "12 of 12",
    }
    assert _charts(at) == 1  # counts given; no response-time chart (none were recorded)
    headers = [h.value for h in at.subheader]
    assert "Comparisons" in headers and "Error analysis" in headers
    markdown = " ".join(m.value for m in at.markdown)
    for title in ("B vs C", "A vs D", "E vs F"):
        assert md_text(title) in markdown
    assert not at.sidebar.radio  # one page: the study pages do not apply
    assert any("Exploratory" in i.value for i in at.info)


def test_benchmark_coverage_follows_batch_selection(monkeypatch, tmp_path):
    from mblab.benchmark import Benchmark

    from .test_benchmark import PRELIMINARY, _append, _copy, _repeat

    root = _copy(tmp_path)
    bench = Benchmark.load(root)
    repeat = _repeat(
        bench,
        "A",
        2,
        latency_seconds=0.0,
        latency_method="manual_stopwatch",
        run_order=1,
        raw_response="총 경우의 수: 23\n사전순 첫 번째 순서: ACBDEGFH\n다른 유효한 순서: ACFBDEGH",
    )
    timed_summary = _repeat(bench, "B", 2, latency_seconds=12, latency_method="manual_stopwatch")
    _append(root, repeat, timed_summary)
    at = _app(monkeypatch, root)
    for batches, retained, timed, total in [
        ([PRELIMINARY, "next"], 1, 2, 8),
        (["next"], 1, 2, 2),
        ([PRELIMINARY], 0, 0, 6),
    ]:
        at.multiselect(key="batches").set_value(batches).run()
        assert not at.exception, at.exception
        captions = [c.value for c in at.caption]
        assert any(f"Full response texts kept for {retained} of {total}" in c for c in captions)
        assert any(f"response times measured for {timed} of {total}" in c for c in captions)
        assert any(f"Send times recorded for 0 of {total}" in c for c in captions)
        orders = int("next" in batches)
        assert any(f"run order recorded for {orders} of {total}" in c for c in captions)
        assert any("Recording omissions listed" in c for c in captions) == (PRELIMINARY in batches)
        if batches == ["next"]:
            assert {m.label: m.value for m in at.metric}["Valid orders given"] == "4 of 4"
            assert at.dataframe[0].value["Lexicographic first"].tolist() == ["Fail", "Pass"]

    at.multiselect(key="batches").set_value([]).run()
    assert not at.exception, at.exception
    assert not at.metric and not at.dataframe
    assert any("Select a batch" in i.value for i in at.info)


def test_benchmark_without_runs_shows_an_empty_state(monkeypatch, tmp_path):
    from .test_benchmark import BENCH

    definition = yaml.safe_load((BENCH / "benchmark.yaml").read_text(encoding="utf-8"))
    definition["reports"] = []
    definition.pop("notes_batches", None)
    (tmp_path / "benchmark.yaml").write_text(yaml.safe_dump(definition), encoding="utf-8")
    at = _app(monkeypatch, tmp_path)
    assert not at.metric and not at.dataframe
    assert any("No runs recorded yet" in i.value for i in at.info)
