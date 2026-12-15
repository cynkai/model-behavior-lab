"""Review attempts offline and explicitly resend only the reviewed held run."""

import json
import sys

import pytest
from typer.testing import CliRunner

from mblab import api_runner
from mblab.cli import app
from mblab.study import UNRECORDED_FILE, Study

from .test_api_runner import ENV, _send, api_definition, api_study, fake

__all__ = ["api_definition", "api_study", "fake"]


def _call(root, command, *args, width="200", answer=None):
    return CliRunner().invoke(
        app,
        [command, "-s", str(root), *args],
        env={**ENV, "COLUMNS": width},
        input=answer,
    )


def _snapshot(root):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}


@pytest.fixture
def attempts(api_study):
    runs = Study.load(api_study).require_plan().runs
    log = api_study / UNRECORDED_FILE
    rows = [
        {"run_id": runs[3].run_id, "reason": "private-reason", "output_tokens": 0},
        {"run_id": runs[1].run_id, "response_id": "private-id", "input_tokens": 9},
        {"run_id": runs[1].run_id, "input_tokens": 4, "output_tokens": 3},
    ]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return runs


def test_review_and_targeted_preview_are_offline_and_read_only(api_study, attempts, monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    before = _snapshot(api_study)
    result = _call(api_study, "api-review", "--json")
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["held_runs"] == 2 and summary["recorded_runs"] == 0
    first, last = summary["runs"]
    assert first["input_tokens"] == 13 and first["output_tokens_reported"] == 1
    assert last["input_tokens"] is None and last["output_tokens"] == 0
    assert "private-" not in result.output and str(api_study) not in result.output
    for width in ("48", "80", "200"):
        human = _call(api_study, "api-review", width=width)
        assert human.exit_code == 0 and "private-" not in human.output
        assert "--resend-run" in human.output and "…" not in human.output
    chosen = attempts[3]
    preview = _call(api_study, "run-api", "--resend-run", chosen.run_id, "--dry-run")
    assert preview.exit_code == 0, preview.output
    assert "1 request(s)" in preview.output and chosen.run_id in preview.output
    assert attempts[1].run_id not in preview.output and attempts[0].run_id not in preview.output
    assert before == _snapshot(api_study)


def test_resend_held_run_leaves_earlier_pending_and_other_holds_alone(api_study, attempts, fake):
    chosen = attempts[3]
    log = api_study / UNRECORDED_FILE
    old = log.read_bytes()
    args = ["run-api", "--resend-run", chosen.run_id]
    assert _call(api_study, *args, answer="n\n").exit_code == 1
    assert not fake.client.calls and log.read_bytes() == old
    sent = _call(api_study, *args, "-y")
    assert sent.exit_code == 0, sent.output
    study = Study.load(api_study)
    assert fake.client.calls == [api_runner.build_request(study.definition, chosen)]
    assert study.recorded_run_ids() == {chosen.run_id} and log.read_bytes() == old
    review = json.loads(_call(api_study, "api-review", "--json").output)
    assert review["held_runs"] == review["recorded_runs"] == 1
    assert [row["state"] for row in review["runs"]] == ["held", "recorded"]
    assert _call(api_study, *args, "-y").exit_code == 2 and len(fake.client.calls) == 1
    _send(api_study, fake, limit=1)
    assert fake.client.calls[-1] == api_runner.build_request(study.definition, attempts[0])


@pytest.mark.parametrize("choice", ["unknown", "pending", "conflict", "repeated", "empty"])
def test_invalid_target_never_falls_back_to_pending_requests(api_study, attempts, fake, choice):
    target = {
        "unknown": "private-invalid",
        "pending": attempts[0].run_id,
        "conflict": attempts[1].run_id,
        "repeated": attempts[1].run_id,
        "empty": "",
    }[choice]
    extra = {
        "conflict": ["--resend-unrecorded"],
        "repeated": ["--resend-run", attempts[3].run_id],
    }.get(choice, [])
    before = _snapshot(api_study)
    result = _call(api_study, "run-api", "--resend-run", target, "-y", *extra)
    assert result.exit_code == 2 and "private-invalid" not in result.output
    assert not fake.client.calls and not fake.module.created_with and _snapshot(api_study) == before


@pytest.mark.parametrize("change", ["removed", "replaced", "another_run", "added"])
def test_resend_rechecks_full_attempt_history_under_lock(api_study, attempts, fake, change):
    preview = Study.load(api_study)
    chosen = attempts[3]
    path = api_study / UNRECORDED_FILE
    rows = preview.unrecorded_entries.copy()
    if change == "removed":
        rows.pop(0)
    elif change == "added":
        rows.append(rows[0])
    else:
        index = 1 if change == "another_run" else 0
        rows[index] = {**rows[index], "reason": "changed after preview"}
    updated = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(updated)
    result = api_runner.send_runs(
        preview,
        [chosen],
        client=fake.client,
        sdk=fake.module,
        resend_unrecorded=True,
    )
    assert result.skipped == ([] if change == "another_run" else [chosen])
    assert len(fake.client.calls) == int(change == "another_run")
    assert path.read_bytes() == updated


def test_record_removed_after_preview_does_not_authorize_a_new_charge(api_study, fake):
    _send(api_study, fake, limit=1)
    preview = Study.load(api_study)
    first = preview.require_plan().runs[0]
    preview.records_path.unlink()
    result = api_runner.send_runs(
        preview, [first], client=fake.client, sdk=fake.module, resend_unrecorded=True
    )
    assert result.skipped == [first] and len(fake.client.calls) == 1
    assert not preview.records_path.exists()


def test_targeted_resend_skips_changed_log_during_confirmation(
    api_study, attempts, fake, monkeypatch
):
    path = api_study / UNRECORDED_FILE
    updated = path.read_bytes().replace(b"private-reason", b"another-reason")

    def confirm(*args, **kwargs):
        path.write_bytes(updated)
        return True

    monkeypatch.setattr("mblab.cli.typer.confirm", confirm)
    result = _call(api_study, "run-api", "--resend-run", attempts[3].run_id)
    assert result.exit_code == 0 and "Skipped 1" in result.output
    assert path.read_bytes() == updated and not fake.client.calls
    assert not Study.load(api_study).records


def test_review_remains_available_for_damaged_evidence(api_study, attempts, fake):
    with (api_study / UNRECORDED_FILE).open("ab") as stream:
        stream.write(b'{"run_id": "private-unregistered"}\n\xff\n')
    saved = _snapshot(api_study)
    review = _call(api_study, "api-review")
    assert review.exit_code == 0 and "blocked" in review.output.lower()
    assert "private-" not in review.output and "validate" in review.output
    payload = json.loads(_call(api_study, "api-review", "--json").output)
    assert payload["send_blocked"] and payload["unknown_run_attempts"] == 1
    assert payload["unreadable_unrecorded_attempts"] == 1
    assert _call(api_study, "run-api", "--resend-run", attempts[1].run_id, "-y").exit_code == 2
    assert not fake.client.calls and saved == _snapshot(api_study)
