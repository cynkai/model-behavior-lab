"""An abrupt exit cannot run the SDK exception handler or release the study lock."""

from __future__ import annotations

import multiprocessing
import os
import signal
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

from mblab import api_runner
from mblab.plan import generate_plan
from mblab.study import Study, parse_definition, save_plan, template_text

from .conftest import FIXED_NOW
from .test_api_runner import API_TEMPLATE, FakeClient, RateLimitError, _fake_module, make_response

pytestmark = pytest.mark.skipif(os.name != "posix", reason="SIGKILL and stale PID recovery")


def _send_until(root: Path, phase: str, ready: Connection) -> None:
    study = Study.load(root)
    client = FakeClient([RateLimitError("later")] if phase == "retry-backoff" else [])
    create = client.responses.create
    append = api_runner.append_jsonl

    def pause_at(step: str) -> None:
        if phase == step:
            ready.send(len(client.calls))
            signal.pause()

    def dispatch(**kwargs):
        response = create(**kwargs)
        pause_at("dispatch")
        return response

    def persist(path, records):
        pause_at("before-record")
        append(path, records)
        pause_at("after-record")

    client.responses.create = dispatch
    api_runner.append_jsonl = persist
    api_runner.send_runs(
        study,
        study.require_plan().runs[:2],
        client=client,
        sdk=_fake_module(client),
        min_interval=1,
        retry_wait=2,
        clock=lambda: 0.0,
        sleep=lambda delay: pause_at("pacing" if delay == 1 else "retry-backoff"),
    )


@pytest.mark.parametrize(
    "phase", ["dispatch", "before-record", "after-record", "pacing", "retry-backoff"]
)
def test_killed_sender_resumes_without_repeating_uncertain_requests(tmp_path, monkeypatch, phase):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    template = template_text(API_TEMPLATE)
    (tmp_path / "experiment.yaml").write_text(template, encoding="utf-8")
    plan = generate_plan(parse_definition(template), now=FIXED_NOW)
    save_plan(plan, tmp_path / "plan.json")
    first, following = plan.runs[:2]

    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    with receiver, sender:
        process = context.Process(target=_send_until, args=(tmp_path, phase, sender))
        process.start()
        try:
            sender.close()
            assert receiver.poll(30), f"sender never reached {phase}"
            assert receiver.recv() == 1
        finally:
            process.kill()
            process.join(timeout=10)
        assert process.exitcode == -signal.SIGKILL

    # Inspect the files immediately, before a command can reclaim the abandoned lock.
    lock = tmp_path / api_runner.LOCK_FILE
    assert lock.exists()
    loaded = Study.load(tmp_path)
    assert not loaded.load_errors
    held = phase in {"dispatch", "before-record"}
    recorded = phase in {"after-record", "pacing"}
    assert loaded.recorded_run_ids() == ({first.run_id} if recorded else set())
    assert api_runner.held_runs(loaded).run_ids == ({first.run_id} if held else set())
    if held:
        assert loaded.unrecorded_attempts == {first.run_id: 1}
    if phase in {"pacing", "retry-backoff"}:
        assert not loaded.unrecorded_attempts

    client = FakeClient([make_response(response_id="resp_after_restart")])
    result = api_runner.send_runs(
        loaded, [first, following], client=client, sdk=_fake_module(client), min_interval=0
    )
    expected = [following] if held or recorded else [first, following]
    assert client.calls == [api_runner.build_request(loaded.definition, run) for run in expected]
    assert [outcome.run for outcome in result.recorded] == expected
    assert not lock.exists()
    resumed = Study.load(tmp_path)
    assert api_runner.held_runs(resumed).run_ids == ({first.run_id} if held else set())
    assert resumed.recorded_run_ids() == (
        {following.run_id} if held else {first.run_id, following.run_id}
    )
