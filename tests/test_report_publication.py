from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab import cli

from .conftest import make_record, write_records


def _report(study: Path, *args):
    return CliRunner().invoke(
        cli.app, ["report", "-s", str(study), *map(str, args)], env={"COLUMNS": "200"}
    )


@pytest.mark.parametrize("corrupt_generation_row", [False, True])
def test_invalid_utf8_cannot_match_a_study_report(
    study_dir, definition, plan, corrupt_generation_row
):
    record = make_record(definition, plan, plan.runs[0].run_id, client_version="build �")
    write_records(study_dir, [record])
    target = study_dir / "saved.md"
    assert _report(study_dir, "--out", target).exit_code == 0
    original = target.read_bytes()
    assert "build �".encode() in original
    assert _report(study_dir, "--check", target).exit_code == 0
    if corrupt_generation_row:
        corrupt = original.replace(b"| Generated | ", b"| Generated | \xff", 1)
    else:
        corrupt = original.replace("build �".encode(), b"build \xff", 1)
    assert corrupt != original
    target.write_bytes(corrupt)

    checked = _report(study_dir, "--check", target)
    assert checked.exit_code == 1 and "not valid UTF-8" in checked.output
    refused = _report(study_dir, "--out", target)
    assert refused.exit_code == 2 and "--force" in refused.output
    assert "not valid UTF-8" in refused.output and target.read_bytes() == corrupt
    assert _report(study_dir, "--out", target, "--force").exit_code == 0
    assert "build �" in target.read_text(encoding="utf-8")
    assert _report(study_dir, "--check", target).exit_code == 0


@pytest.mark.parametrize("equivalent", [False, True])
def test_report_preserves_a_concurrent_publication(study_dir, monkeypatch, equivalent):
    target = study_dir / "shared.md"
    peer = study_dir / "peer.md"
    options = [] if equivalent else ["--min-n", "7"]
    assert _report(study_dir, "--out", peer, *options).exit_code == 0
    # An equivalent report may carry another writer's generation time.
    winner = peer.read_bytes().replace(b"| Generated | ", b"| Generated | earlier ", 1)
    write_text = cli.atomic_write_text

    def publish_after_peer(path, text, **kwargs):
        path.write_bytes(winner)
        write_text(path, text, **kwargs)

    monkeypatch.setattr(cli, "atomic_write_text", publish_after_peer)
    result = _report(study_dir, "--out", target)
    assert target.read_bytes() == winner
    if equivalent:
        assert result.exit_code == 0 and "Left unchanged" in result.output
    else:
        assert result.exit_code == 2 and "--force" in result.output
    assert not list(study_dir.glob(".shared.md.*"))


def test_reusing_an_existing_report_needs_no_write_access(study_dir, monkeypatch):
    target = study_dir / "saved.md"
    assert _report(study_dir, "--out", target).exit_code == 0

    def deny_write(*args, **kwargs):
        pytest.fail("Reusing an existing report attempted a write")

    monkeypatch.setattr(cli, "atomic_write_text", deny_write)
    result = _report(study_dir, "--out", target)
    assert result.exit_code == 0 and "Left unchanged" in result.output
