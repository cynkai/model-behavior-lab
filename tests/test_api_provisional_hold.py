"""A persisted dispatch guard must never discard previous attempt evidence."""

import json

import pytest

from mblab import api_attempt
from mblab.study import UNRECORDED_FILE, Study, StudyError

from .test_api_runner import (
    FAKE_KEY,
    BadRequestError,
    RateLimitError,
    _send,
    api_definition,
    api_study,
    fake,
    make_response,
)

# Reuse the real on-disk API plan and fake SDK fixtures.
__all__ = ["api_definition", "api_study", "fake"]


@pytest.mark.parametrize("original", [None, b"", b"\n ", b'\n{"run_id":"M:T3:r1"}'])
@pytest.mark.parametrize("outcome", ["success", "rejected", "retried"])
def test_only_the_active_attempt_is_provisional(api_study, fake, original, outcome):
    path = api_study / UNRECORDED_FILE
    study = Study.load(api_study)
    first = study.require_plan().runs[0]
    if original is not None:
        path.write_bytes(original)
    if outcome == "rejected":
        fake.client.script = [BadRequestError("rejected")]
    if outcome == "retried":
        fake.client.script = [RateLimitError("retry")]
    dispatch = fake.client.responses.create

    def inspect(**kwargs):
        data = path.read_bytes()
        assert data.startswith(original or b"")
        marker = json.loads(data.splitlines()[-1])
        assert marker["run_id"] == first.run_id and "started_at" in marker
        assert set(marker) == {"run_id", "started_at", "reason"}
        assert kwargs["input"].encode() not in data and FAKE_KEY.encode() not in data
        return dispatch(**kwargs)

    fake.client.responses.create = inspect
    result = _send(api_study, fake, limit=1, resend_unrecorded=True, min_interval=0)
    assert len(fake.client.calls) == (2 if outcome == "retried" else 1)
    assert bool(result.recorded) == (outcome != "rejected")
    assert (path.read_bytes() if path.exists() else None) == original


def test_provisional_write_failure_stops_before_dispatch(api_study, fake, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("private diagnostic")

    monkeypatch.setattr(api_attempt, "atomic_write_bytes", fail)
    with pytest.raises(StudyError, match="No request was sent") as failure:
        _send(api_study, fake, limit=1)
    assert "private diagnostic" not in str(failure.value)
    assert not fake.client.calls
    assert not (api_study / UNRECORDED_FILE).exists()


@pytest.mark.parametrize(
    "problem", [RuntimeError("private diagnostic"), make_response(status="queued")]
)
def test_unknown_outcome_keeps_one_new_entry_and_all_old_bytes(api_study, fake, problem):
    path = api_study / UNRECORDED_FILE
    first = Study.load(api_study).require_plan().runs[0]
    raw = json.dumps({"run_id": first.run_id, "reason": "reviewed"}).encode()
    path.write_bytes(raw)
    fake.client.script = [problem]
    result = _send(api_study, fake, limit=2, resend_unrecorded=True)
    assert result.stopped_at == first and len(fake.client.calls) == 1
    assert path.read_bytes().startswith(raw + b"\n")
    assert b"private diagnostic" not in path.read_bytes()
    assert Study.load(api_study).unrecorded_attempts == {first.run_id: 2}


@pytest.mark.parametrize("when", ["in_flight", "between"])
def test_concurrent_edit_to_attempt_log_stops_batch_without_erasing_evidence(api_study, fake, when):
    path = api_study / UNRECORDED_FILE
    runs = Study.load(api_study).require_plan().runs
    peer = json.dumps({"run_id": runs[1].run_id, "reason": "peer"}).encode() + b"\n"
    dispatch = fake.client.responses.create

    def edit():
        with path.open("ab") as stream:
            stream.write(peer)

    def respond(**kwargs):
        if when == "in_flight":
            edit()
        return dispatch(**kwargs)

    fake.client.responses.create = respond
    with pytest.raises(StudyError, match=UNRECORDED_FILE):
        _send(api_study, fake, limit=2, on_record=lambda _: edit() if when == "between" else None)
    assert len(fake.client.calls) == 1
    assert path.read_bytes().endswith(peer)
    assert Study.load(api_study).recorded_run_ids() == {runs[0].run_id}
