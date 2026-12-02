from pathlib import Path
from types import SimpleNamespace

import pytest

from mblab import api_runner
from mblab.plan import generate_plan
from mblab.study import Study, StudyError, parse_definition, save_plan, template_text

from .conftest import FIXED_NOW
from .test_api_runner import FakeClient, _fake_module, make_response


@pytest.fixture
def study(tmp_path: Path) -> Study:
    text = template_text("openai-reasoning-effort")
    (tmp_path / "experiment.yaml").write_text(text, encoding="utf-8")
    save_plan(generate_plan(parse_definition(text), now=FIXED_NOW), tmp_path / "plan.json")
    return Study.load(tmp_path)


def send_first(study: Study, client: FakeClient):
    return api_runner.send_runs(
        study,
        study.require_plan().runs[:1],
        client=client,
        sdk=_fake_module(client),
        min_interval=0,
    )


@pytest.mark.parametrize("field", ["nontext", "refusal", "null_refusal", "missing_text"])
def test_unreadable_content_from_sdk_is_held(study: Study, field: str) -> None:
    response_type = pytest.importorskip("openai.types.responses").Response
    from .test_openai_contract import PAYLOAD

    response = response_type.model_validate(PAYLOAD)
    block = {
        "nontext": SimpleNamespace(type="output_text", text=17),
        "refusal": SimpleNamespace(type="refusal", refusal={"message": "private diagnostic"}),
        "null_refusal": SimpleNamespace(type="refusal", refusal=None),
        "missing_text": SimpleNamespace(type="output_text"),
    }[field]
    response = response.model_copy(
        update={"output": [SimpleNamespace(type="message", content=[block])]}
    )
    client = FakeClient([response])

    result = send_first(study, client)

    loaded = Study.load(study.root)
    assert result.stopped_at == study.require_plan().runs[0]
    assert not loaded.records and not loaded.load_errors
    assert loaded.unrecorded_attempts == {result.stopped_at.run_id: 1}
    send_first(loaded, client)
    assert len(client.calls) == 1
    assert "private diagnostic" not in result.stop_reason


@pytest.mark.parametrize("bad_count", [True, "123", float("nan"), ["private diagnostic"], -1])
def test_malformed_counts_preserve_known_usage_and_a_readable_hold(study: Study, bad_count) -> None:
    response = make_response()
    response.usage.input_tokens = bad_count
    response.usage.output_tokens = 0
    client = FakeClient([response])

    result = send_first(study, client)

    (entry,) = api_runner.read_unrecorded(study.root)
    assert result.stopped_at == study.require_plan().runs[0]
    assert entry["response_id"] == response.id and entry["status"] == response.status
    assert entry["input_tokens"] is None and entry["output_tokens"] == 0
    assert "private diagnostic" not in str(entry) + result.stop_reason
    assert not Study.load(study.root).records


@pytest.mark.parametrize("bad_id", [{"detail": "private diagnostic"}, "odd\udcff"])
def test_unusable_response_id_is_omitted_from_hold(study: Study, bad_id) -> None:
    response = make_response(status="in_progress")
    response.id = bad_id

    result = send_first(study, FakeClient([response]))

    (entry,) = api_runner.read_unrecorded(study.root)
    assert result.stopped_at == study.require_plan().runs[0]
    assert entry["response_id"] is None and entry["status"] == "in_progress"
    assert (entry["input_tokens"], entry["output_tokens"]) == (100, 300)
    assert "private diagnostic" not in str(entry) + result.stop_reason


def test_response_with_unencodable_text_leaves_a_readable_hold(study: Study) -> None:
    client = FakeClient([make_response("unencodable \udcff")])

    result = send_first(study, client)

    loaded = Study.load(study.root)
    assert result.stopped_at == study.require_plan().runs[0]
    assert not loaded.records and not loaded.load_errors
    (entry,) = loaded.unrecorded_entries
    assert entry["response_id"] == "resp_test" and entry["output_tokens"] == 300
    send_first(loaded, client)
    assert len(client.calls) == 1


def test_zero_usage_and_completed_empty_response_are_recorded(study: Study) -> None:
    response = make_response("", reasoning_tokens=0)
    response.usage.input_tokens = 0
    response.usage.output_tokens = 0
    response.usage.total_tokens = 0

    result = send_first(study, FakeClient([response]))

    assert result.stopped_at is None
    (record,) = Study.load(study.root).records
    assert record.response_text == ""
    assert record.api_reported.input_tokens == 0 and record.api_reported.output_tokens == 0
    assert not api_runner.read_unrecorded(study.root)


@pytest.mark.parametrize("write_error", [OSError, UnicodeError])
def test_failed_hold_write_gives_manual_reconciliation_guidance(
    study: Study, monkeypatch, write_error
) -> None:
    def failed_write(*args):
        raise write_error("private diagnostic")

    monkeypatch.setattr(api_runner, "append_json_object", failed_write)
    with pytest.raises(StudyError) as raised:
        send_first(study, FakeClient([make_response(status="in_progress")]))

    message = str(raised.value)
    assert "could not confirm" in message.lower()
    assert "records.jsonl" in message and "api-unrecorded.jsonl" in message
    assert "provider activity" in message and "another charge" in message
    assert "private diagnostic" not in message
    assert not Study.load(study.root).unrecorded_attempts
