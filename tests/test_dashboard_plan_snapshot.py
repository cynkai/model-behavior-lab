from __future__ import annotations

import json
import shutil

import pytest

from mblab import records
from mblab.study import Study

from .test_dashboard import _answer_per_run_confounders, _app, _goto
from .test_record_plan_snapshot import _replan


def test_dashboard_preserves_entry_when_replanned_before_merge(monkeypatch, study_dir):
    # Given: the form has a response prepared using its loaded study.
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    at.text_area[0].input("Work.\nANSWER: 265")
    _answer_per_run_confounders(at)
    original_build = records.build_record

    def build_then_replan(*args, **kwargs):
        record = original_build(*args, **kwargs)
        _replan(study_dir, edit=True)
        return record

    monkeypatch.setattr(records, "build_record", build_then_replan)

    # When: the registration changes after construction, before the merge.
    at.button[0].click().run()

    # Then: the UI reports a refusal, exposes the entered JSON, and writes no record.
    assert not at.exception, at.exception
    assert at.error
    assert Study.load(study_dir).records == []
    recovered = json.loads(at.code[-1].value)
    assert recovered["response_text"] == "Work.\nANSWER: 265"


def test_dashboard_refuses_submission_from_form_displayed_before_replan(monkeypatch, study_dir):
    # Given: the user filled the displayed form before another command replanned.
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    at.text_area[0].input("Response to the original prompt")
    _answer_per_run_confounders(at)
    _replan(study_dir, edit=True)

    # When: submitting reruns Streamlit and loads the new registration.
    at.button[0].click().run()

    # Then: the old submission cannot save, and the response remains recoverable.
    assert not at.exception, at.exception
    assert Study.load(study_dir).records == []
    assert at.warning
    assert any(code.value == "Response to the original prompt" for code in at.code)
    assert at.text_area[0].value == ""


def test_dashboard_switching_studies_does_not_reuse_or_display_old_entry(monkeypatch, study_dir):
    other = study_dir.parent / "other-study"
    shutil.copytree(study_dir, other)
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")
    at.text_area[0].input("Private draft from the first study")
    _answer_per_run_confounders(at)

    at.session_state["study_dir"] = str(other)
    at.button[0].click().run()

    assert not at.exception, at.exception
    assert Study.load(other).records == []
    assert at.text_area[0].value == ""
    assert all("Private draft" not in code.value for code in at.code)


@pytest.mark.parametrize("damage", ["truncated", "empty", "snapshot"])
def test_dashboard_blocks_invalid_registration_and_recovers_after_repair(
    monkeypatch, study_dir, damage
):
    # Given: an otherwise readable plan no longer matches its registration.
    path = study_dir / "plan.json"
    original = path.read_bytes()
    plan = json.loads(original)
    if damage == "snapshot":
        plan["definition_snapshot"]["title"] += " changed"
    else:
        plan["runs"] = plan["runs"][:-1] if damage == "truncated" else []
    path.write_text(json.dumps(plan), encoding="utf-8")
    damaged = path.read_bytes()

    # When: the user opens the recording page.
    at = _goto(_app(monkeypatch, study_dir), "Run plan & recording")

    # Then: no prompt/form is offered, while read-only pages remain available.
    assert at.error
    assert any("mblab validate" in message.value for message in at.info)
    assert not at.text_area
    assert not at.code
    assert not any(button.label == "Save record" for button in at.button)
    for page in ("Overview", "Individual responses"):
        _goto(at, page)
    assert path.read_bytes() == damaged
    assert not (study_dir / "records.jsonl").exists()

    # When: the valid registration is restored and the page is opened again.
    path.write_bytes(original)
    _goto(at, "Run plan & recording")
    at.text_area[0].input("Work.\nANSWER: 265")
    _answer_per_run_confounders(at)
    at.button[0].click().run()

    # Then: the refreshed form can save a record against the repaired plan.
    assert not at.exception, at.exception
    assert not at.error
    (record,) = Study.load(study_dir).records
    assert record.response_text == "Work.\nANSWER: 265"


def test_dashboard_flags_changed_settings_on_results_and_methodology(monkeypatch, study_dir):
    path = study_dir / "experiment.yaml"
    path.write_text(path.read_text().replace("confidence: 0.95", "confidence: 0.9"))
    at = _app(monkeypatch, study_dir)
    for page in ("Overview", "Condition comparison", "Methodology & limitations"):
        at = _goto(at, page)
        assert any(
            "Exploratory analysis" in warning.value and "confidence" in warning.value
            for warning in at.warning
        )
    assert not any("pre-registered equivalence margin" in m.value for m in at.markdown)


def test_dashboard_withholds_comparison_to_unverified_snapshot(monkeypatch, study_dir):
    plan = study_dir / "plan.json"
    data = json.loads(plan.read_bytes())
    data["definition_snapshot"]["analysis"]["confidence"] = 0.88
    plan.write_text(json.dumps(data))
    at = _app(monkeypatch, study_dir)
    assert any("Registered settings cannot be verified" in w.value for w in at.warning)
    assert not any("Exploratory analysis" in w.value for w in at.warning)
