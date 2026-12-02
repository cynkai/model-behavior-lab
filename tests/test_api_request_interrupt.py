from __future__ import annotations

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab import api_runner
from mblab.cli import app
from mblab.study import Study

from .test_api_runner import ENV, FakeClient, RateLimitError, _fake_module


@pytest.fixture
def collection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, FakeClient]:
    root = tmp_path / "api"
    runner = CliRunner()
    for command in (
        ["init", str(root), "--template", "openai-reasoning-effort"],
        ["plan", "-s", str(root)],
    ):
        result = runner.invoke(app, command, env=ENV)
        assert result.exit_code == 0, result.output
    client = FakeClient()
    monkeypatch.setitem(sys.modules, "openai", _fake_module(client))
    monkeypatch.setenv("OPENAI_API_KEY", "fake-offline")
    return root, client


def test_interrupted_dispatch_holds_only_the_in_flight_run_and_preserves_exit_code(collection):
    root, client = collection
    first, interrupted, following = Study.load(root).require_plan().runs[:3]
    client.script = [None, KeyboardInterrupt()]
    runner = CliRunner()
    args = ["run-api", "-s", str(root), "-y", "--min-interval", "0"]

    stopped = runner.invoke(app, [*args, "--limit", "3"], env=ENV)

    assert stopped.exit_code == 130, stopped.output
    assert interrupted.run_id in stopped.output and "may have been billed" in stopped.output
    assert len(client.calls) == 2
    loaded = Study.load(root)
    assert loaded.recorded_run_ids() == {first.run_id}
    assert api_runner.held_runs(loaded).run_ids == {interrupted.run_id}
    (entry,) = loaded.unrecorded_entries
    assert all(
        entry[key] is None for key in ("response_id", "status", "input_tokens", "output_tokens")
    )

    resumed = runner.invoke(app, [*args, "--limit", "1"], env=ENV)
    assert resumed.exit_code == 0 and len(client.calls) == 3
    assert Study.load(root).recorded_run_ids() == {first.run_id, following.run_id}
    retried = runner.invoke(app, [*args, "--limit", "1", "--resend-unrecorded"], env=ENV)
    assert retried.exit_code == 0 and len(client.calls) == 4
    assert Study.load(root).recorded_run_ids() == {
        first.run_id,
        interrupted.run_id,
        following.run_id,
    }


@pytest.mark.parametrize("rate_wait", [True, False], ids=["rate-spacing", "retry-backoff"])
def test_interrupt_during_wait_does_not_hold_the_next_request(collection, rate_wait: bool):
    root, client = collection
    study = Study.load(root)
    runs = study.require_plan().runs[:2]
    if not rate_wait:
        client.script = [RateLimitError("try later")]

    def interrupt_sleep(_: float) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        api_runner.send_runs(
            study,
            runs,
            client=client,
            sdk=_fake_module(client),
            sleep=interrupt_sleep,
            clock=lambda: 0.0,
        )

    assert len(client.calls) == 1
    loaded = Study.load(root)
    assert loaded.recorded_run_ids() == ({runs[0].run_id} if rate_wait else set())
    assert not loaded.unrecorded_attempts


def test_interrupted_request_reports_a_failed_hold_write(collection, monkeypatch):
    root, client = collection
    first = Study.load(root).require_plan().runs[0]
    client.script = [KeyboardInterrupt()]

    def fail_save(*_args):
        raise OSError("simulated held-ledger write failure")

    monkeypatch.setattr(api_runner, "append_json_object", fail_save)

    result = CliRunner().invoke(app, ["run-api", "-s", str(root), "-y", "--limit", "1"], env=ENV)

    assert result.exit_code == 130
    assert first.run_id in result.output and api_runner.UNRECORDED_FILE in result.output
    assert "check" in result.output.lower() and "provider" in result.output.lower()
    assert not Study.load(root).unrecorded_attempts
