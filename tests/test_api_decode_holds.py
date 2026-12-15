"""A response that fails SDK decoding or metadata access still needs a durable hold."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mblab import api_runner
from mblab.cli import app
from mblab.plan import generate_plan
from mblab.study import Study, StudyError, parse_definition, save_plan, template_text

from .conftest import FIXED_NOW
from .test_api_runner import FakeClient, OpenAIError, _fake_module, make_response


@pytest.fixture
def study(tmp_path: Path) -> Study:
    template = template_text("openai-reasoning-effort")
    (tmp_path / "experiment.yaml").write_text(template, encoding="utf-8")
    save_plan(generate_plan(parse_definition(template), now=FIXED_NOW), tmp_path / "plan.json")
    return Study.load(tmp_path)


class APIResponseValidationError(OpenAIError):
    pass


def send(study: Study, client: FakeClient, *, resend: bool = False):
    sdk = _fake_module(client)
    sdk.APIResponseValidationError = APIResponseValidationError
    return api_runner.send_runs(
        study,
        study.require_plan().runs[:2],
        client=client,
        sdk=sdk,
        min_interval=0,
        resend_unrecorded=resend,
    )


@pytest.mark.parametrize(
    "error",
    [
        json.JSONDecodeError("private diagnostic", '{"answer":', 10),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "private diagnostic"),
        APIResponseValidationError("private diagnostic"),
        OpenAIError("private diagnostic"),
        ValueError("private diagnostic: integer exceeds decoder limit"),
        RecursionError("private diagnostic: nested JSON"),
    ],
)
def test_undecodable_responses_stop_the_batch_and_skip_on_resume(study, error):
    first, second = study.require_plan().runs[:2]
    client = FakeClient([error])

    result = send(study, client)

    assert result.stopped_at == first
    assert len(client.calls) == 1
    loaded = Study.load(study.root)
    assert not loaded.records and not loaded.load_errors
    assert loaded.unrecorded_attempts == {first.run_id: 1}
    (entry,) = loaded.unrecorded_entries
    assert entry["input_tokens"] is None and entry["output_tokens"] is None
    assert "private diagnostic" not in result.stop_reason + str(entry)
    assert "held back" in result.stop_reason
    assert api_runner.next_to_send(loaded, api_runner.held_runs(loaded)) == second
    assert send(loaded, client).skipped == [first]
    assert len(client.calls) == 2
    assert client.calls[-1] == api_runner.build_request(study.definition, second)


def test_local_argument_error_is_not_reported_as_a_billed_response(study, monkeypatch):
    def invalid_request(*args):
        raise ValueError("invalid local configuration")

    monkeypatch.setattr(api_runner, "build_request", invalid_request)
    client = FakeClient()
    with pytest.raises(ValueError, match="local configuration"):
        send(study, client)
    assert not client.calls and not Study.load(study.root).unrecorded_attempts


@pytest.mark.parametrize("text", [None, 42, {}])
def test_invalid_block_cannot_be_silently_dropped_from_partial_output(study, text):
    response = make_response()
    response.output[0].content.append(SimpleNamespace(type="output_text", text=text))
    # The SDK's output_text convenience property can skip malformed text blocks.
    client = FakeClient([response])
    result = send(study, client)
    loaded = Study.load(study.root)
    assert not loaded.records and len(client.calls) == 1
    assert loaded.unrecorded_attempts == {result.stopped_at.run_id: 1}


@pytest.mark.parametrize(
    "bad_field,error_type",
    [
        ("id", ValueError),
        ("status", TypeError),
        ("usage", ValueError),
        ("output_text", RuntimeError),
    ],
)
def test_broken_sdk_attribute_cannot_prevent_hold(study, bad_field, error_type):
    response = make_response()

    class Response:
        def __getattr__(self, name):
            if name == bad_field:
                raise error_type("private diagnostic")
            return getattr(response, name)

    client = FakeClient([Response()])
    result = send(study, client)

    first = study.require_plan().runs[0]
    assert result.stopped_at == first
    assert len(client.calls) == 1
    loaded = Study.load(study.root)
    assert not loaded.records and not loaded.load_errors
    (entry,) = loaded.unrecorded_entries
    assert entry["run_id"] == first.run_id
    assert entry["response_id"] == (None if bad_field == "id" else response.id)
    assert entry["status"] == (None if bad_field == "status" else response.status)
    assert entry["input_tokens"] == (None if bad_field == "usage" else 100)
    assert entry["output_tokens"] == (None if bad_field == "usage" else 300)
    assert "private diagnostic" not in result.stop_reason + str(entry)
    assert send(loaded, client).skipped == [first]


@pytest.mark.parametrize("bad_id", ["", "   ", "private-diagnostic", "padded"])
def test_unmatched_hold_stops_preview_and_locked_send_even_after_a_clean_preview(study, bad_id):
    first = study.require_plan().runs[0]
    if bad_id == "padded":
        bad_id = f" {first.run_id} "
    path = study.root / api_runner.UNRECORDED_FILE
    raw = json.dumps({"run_id": bad_id, "reason": "contact@example.test"}) + "\n"
    path.write_text(raw, encoding="utf-8")
    client = FakeClient()
    result = CliRunner().invoke(app, ["run-api", "-s", str(study.root), "--dry-run"])
    assert result.exit_code == 2
    assert "api-unrecorded.jsonl" in result.output and "private-diagnostic" not in result.output
    check = CliRunner().invoke(app, ["validate", "-s", str(study.root)])
    assert check.exit_code == 1 and "unplanned_api_attempt" in check.output
    assert "possible_personal_data" in check.output
    assert "private-diagnostic" not in check.output and "contact@example.test" not in check.output
    for resend in (False, True):
        with pytest.raises(StudyError, match=r"api-unrecorded\.jsonl"):
            send(study, client, resend=resend)
    assert not client.calls
    assert not study.records_path.exists()
    assert path.read_text(encoding="utf-8") == raw
