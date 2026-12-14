"""Do not emit a result based on a study or archive changed during comparison."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab import cli


def _report(study: Path, *args):
    return CliRunner().invoke(cli.app, ["report", "-s", str(study), *map(str, args)])


@pytest.mark.parametrize("phase", ["saved_report_text", "compare_reports"])
@pytest.mark.parametrize("different", [False, True])
@pytest.mark.parametrize("change", ["study", "archive"])
def test_study_check_waits_for_a_stable_comparison(
    study_dir, tmp_path, monkeypatch, phase, different, change
):
    archive = tmp_path / "submitted.md"
    assert _report(study_dir, "--out", archive).exit_code == 0
    if different:
        with archive.open("a", encoding="utf-8") as stream:
            stream.write("local private note\n")
    source = study_dir / "experiment.yaml" if change == "study" else archive
    original = getattr(cli, phase)

    def edit_during_check(*args, **kwargs):
        result = original(*args, **kwargs)
        updated = source.with_suffix(".new")
        updated.write_bytes(source.read_bytes() + b"\n")
        updated.replace(source)
        return result

    monkeypatch.setattr(cli, phase, edit_during_check)
    checked = _report(study_dir, "--check", archive)
    assert checked.exit_code == 2, checked.output
    assert source.name in checked.output and "Retry" in checked.output
    assert "matches the report" not in checked.output
    assert "differs from the report" not in checked.output
    assert "local private note" not in checked.output


def test_invalid_utf8_is_not_reported_if_the_archive_changed(study_dir, tmp_path, monkeypatch):
    archive = tmp_path / "submitted.md"
    archive.write_bytes(b"\xff")
    read = cli.saved_report_text

    def replace_while_reading(path):
        result = read(path)
        path.write_text("another report", encoding="utf-8")
        return result

    monkeypatch.setattr(cli, "saved_report_text", replace_while_reading)
    checked = _report(study_dir, "--check", archive)
    assert checked.exit_code == 2 and "Retry" in checked.output
    assert "not valid UTF-8" not in checked.output


def test_archive_read_errors_use_the_cli_error_exit(study_dir, tmp_path, monkeypatch):
    archive = tmp_path / "submitted.md"
    archive.write_bytes(b"stored report")

    def deny_read(path):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(cli, "saved_report_text", deny_read)
    checked = _report(study_dir, "--check", archive)
    assert checked.exit_code == 2
    assert "Could not access report" in checked.output and "denied" in checked.output
