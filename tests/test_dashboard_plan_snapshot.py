from __future__ import annotations

import json
import shutil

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
