"""Invalid request spacing must stop a batch before the first possible charge."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab import api_runner
from mblab.cli import app
from mblab.plan import generate_plan
from mblab.study import Study, StudyError, parse_definition, save_plan, template_text

from .conftest import FIXED_NOW
from .test_api_runner import ENV, FakeClient, _fake_module


@pytest.fixture
def study(tmp_path: Path) -> Study:
    text = template_text("openai-reasoning-effort")
    (tmp_path / "experiment.yaml").write_text(text, encoding="utf-8")
    save_plan(generate_plan(parse_definition(text), now=FIXED_NOW), tmp_path / "plan.json")
    return Study.load(tmp_path)


@pytest.mark.parametrize("interval", ["inf", "-inf", "nan", "1e309", "1e200", "-0.5"])
def test_cli_rejects_invalid_spacing_before_preview_or_sdk_setup(study, monkeypatch, interval):
    client = FakeClient()
    sdk = _fake_module(client)
    monkeypatch.setattr(api_runner, "load_sdk", lambda: sdk)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-offline")
    args = ["run-api", "-s", str(study.root), "--min-interval", interval, "--limit", "1"]
    for option in ("--dry-run", "--yes"):
        result = CliRunner().invoke(app, [*args, option], env=ENV)
        assert result.exit_code == 2, result.output
        assert "--min-interval" in result.output
    assert not sdk.created_with and not client.calls
    assert not study.records_path.exists()


@pytest.mark.parametrize("interval", [float("inf"), float("-inf"), float("nan"), 1e200, -0.5])
def test_direct_runner_refuses_invalid_spacing_before_first_call(study, interval):
    client = FakeClient()
    with pytest.raises(StudyError, match="--min-interval"):
        api_runner.send_runs(
            study,
            study.require_plan().runs[:2],
            client=client,
            sdk=_fake_module(client),
            min_interval=interval,
            sleep=lambda _: pytest.fail("invalid interval reached sleep"),
        )
    assert not client.calls
    assert not study.records_path.exists()
    assert not (study.root / api_runner.UNRECORDED_FILE).exists()


@pytest.mark.parametrize("interval", [0, 0.125, 3600])
def test_valid_spacing_preserves_request_timing(study, interval):
    client = FakeClient()
    waits = []
    api_runner.send_runs(
        study,
        study.require_plan().runs[:2],
        client=client,
        sdk=_fake_module(client),
        min_interval=interval,
        sleep=waits.append,
        clock=lambda: 0.0,
    )
    assert len(client.calls) == 2
    assert waits == ([interval] if interval else [])
