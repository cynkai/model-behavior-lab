"""The `dashboard` command must start Streamlit without waiting on terminal input."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("streamlit")

import mblab.cli as cli
from mblab.demo import create_demo_study


def _launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> list[str]:
    study = tmp_path / "demo"
    create_demo_study(study)
    calls: list[list[str]] = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd, env=None: calls.append(cmd) or 0)
    result = CliRunner().invoke(cli.app, ["dashboard", "-s", str(study), *extra])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    return calls[0]


def _option(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_first_run_does_not_stop_at_streamlit_email_prompt(tmp_path, monkeypatch):
    # Without this, a first run in a terminal waits for an email address before serving.
    cmd = _launch(tmp_path, monkeypatch)
    assert _option(cmd, "--server.showEmailPrompt") == "false"


def test_dashboard_stays_on_this_computer_by_default(tmp_path, monkeypatch):
    cmd = _launch(tmp_path, monkeypatch)
    assert _option(cmd, "--server.address") == "localhost"
    assert _option(cmd, "--browser.gatherUsageStats") == "false"
