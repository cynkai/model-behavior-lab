"""A batch must stop if its record ledger changes during callbacks or SDK calls."""

import pytest

from mblab import api_runner
from mblab.schema import ApiReported
from mblab.study import Study, StudyError, append_jsonl

from .conftest import make_record
from .test_api_runner import RateLimitError, _send, api_definition, api_study, fake

__all__ = ["api_definition", "api_study", "fake"]


@pytest.mark.parametrize("phase", ["on-record", "pacing", "retry-backoff"])
def test_reentrant_writer_does_not_cause_duplicate_dispatch(api_study, fake, phase):
    study = Study.load(api_study)
    first, second = study.require_plan().runs[:2]
    nested = first if phase == "retry-backoff" else second
    if phase == "retry-backoff":
        fake.client.script = [RateLimitError("retry")]
    saved = None

    def collect_during_callback(_):
        nonlocal saved
        if saved is not None:
            return
        # The study lock is reentrant in a single thread.
        result = api_runner.send_runs(
            Study.load(api_study), [nested], client=fake.client, sdk=fake.module, min_interval=0
        )
        assert [row.run for row in result.recorded] == [nested]
        saved = study.records_path.read_bytes()

    with pytest.raises(StudyError, match=r"records\.jsonl changed"):
        _send(
            api_study,
            fake,
            limit=2,
            min_interval=1,
            clock=lambda: 0.0,
            sleep=collect_during_callback if phase != "on-record" else lambda _: None,
            on_record=collect_during_callback if phase == "on-record" else None,
        )

    assert len(fake.client.calls) == 2
    assert saved is not None and study.records_path.read_bytes() == saved
    loaded = Study.load(api_study)
    expected = [first] if phase == "retry-backoff" else [first, second]
    assert [r.run_id for r in loaded.records] == [run.run_id for run in expected]
    assert not loaded.unrecorded_attempts


def test_record_recovered_during_request_prevents_duplicate_append(api_study, fake):
    study = Study.load(api_study)
    plan = study.require_plan()
    first = plan.runs[0]
    recovered = make_record(
        study.definition,
        plan,
        first.run_id,
        latency_method="client_timer",
        confounders={},
        api_reported=ApiReported(response_id="recovered"),
    )
    create = fake.client.responses.create

    def restore_during_request(**kwargs):
        response = create(**kwargs)
        append_jsonl(study.records_path, [recovered])
        return response

    fake.client.responses.create = restore_during_request
    result = _send(api_study, fake, limit=2, min_interval=0)

    assert result.stopped_at == first and "records.jsonl changed" in result.stop_reason
    loaded = Study.load(api_study)
    assert len(fake.client.calls) == 1
    assert loaded.records == [recovered]
    assert loaded.unrecorded_attempts == {first.run_id: 1}
    assert not api_runner.held_runs(loaded).runs
