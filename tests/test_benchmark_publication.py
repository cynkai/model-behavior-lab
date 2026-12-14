"""Benchmark archives retain edits made between preflight and publication."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab import benchmark
from mblab.benchmark import BENCHMARK_FILE, Benchmark
from mblab.cli import app

from .test_benchmark import _copy


def _report(root: Path, *options: str):
    return CliRunner().invoke(app, ["benchmark", "report", str(root), *options])


@pytest.mark.parametrize("peer", ["same", "edited", "invalid", "link"])
def test_benchmark_preserves_a_concurrent_publication(tmp_path, monkeypatch, peer):
    root = _copy(tmp_path)
    archive = root / "reports/preliminary.md"
    contents = {"same": archive.read_bytes(), "edited": b"peer edits", "invalid": b"\xff"}
    archive.unlink()
    write = benchmark.atomic_write_text
    published = None

    def publish_after_peer(path, text, **kwargs):
        nonlocal published
        if peer == "link":
            path.symlink_to("missing.md")
        else:
            path.write_bytes(contents[peer])
        published = path.lstat()
        write(path, text, **kwargs)

    monkeypatch.setattr(benchmark, "atomic_write_text", publish_after_peer)
    result = _report(root)
    if peer == "same":
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code == 2 and "--force" in result.output
        assert "Report ready" not in result.output
    assert published is not None
    assert archive.lstat().st_ino == published.st_ino
    assert archive.lstat().st_mtime_ns == published.st_mtime_ns
    if peer == "link":
        assert archive.readlink() == Path("missing.md")
    else:
        assert archive.read_bytes() == contents[peer]
    assert not list(archive.parent.glob(".preliminary.md.*"))
    assert not (root / ".mblab.lock").exists()


@pytest.mark.parametrize("parent", [False, True])
def test_dangling_link_is_detected_before_writing_any_report(tmp_path, parent):
    root = _copy(tmp_path)
    d = Benchmark.load(root).definition
    link = root / "lost.md"
    link.symlink_to("missing", target_is_directory=parent)
    target = "lost.md/sub/new.md" if parent else "lost.md"
    d.reports = [
        d.reports[0].model_copy(update={"id": "first", "path": "first.md"}),
        d.reports[0].model_copy(update={"id": "second", "path": target}),
    ]
    (root / BENCHMARK_FILE).write_text(d.model_dump_json(), encoding="utf-8")

    result = _report(root)
    assert result.exit_code == 2 and "lost.md" in result.output
    assert not (root / "first.md").exists()
    assert link.readlink() == Path("missing")
    if parent:
        result = _report(root, "--force")
        assert result.exit_code == 2 and "lost.md" in result.output
        assert not (root / "first.md").exists()
    else:
        result = _report(root, "--report", "second", "--force")
        assert result.exit_code == 0 and link.is_file() and not link.is_symlink()
        assert not (root / "missing").exists()


@pytest.mark.parametrize("line_break", ["\r", "\r\n"])
def test_report_reuses_and_verifies_multiline_text(tmp_path, line_break):
    root = _copy(tmp_path)
    d = Benchmark.load(root).definition
    d.research_questions = ["First line" + line_break + "Second line"]
    (root / BENCHMARK_FILE).write_text(d.model_dump_json(), encoding="utf-8")
    archive = root / d.reports[0].path
    archive.unlink()
    assert _report(root).exit_code == 0
    before = archive.read_bytes(), archive.stat().st_mtime_ns
    assert _report(root, "--check").exit_code == 0
    assert _report(root).exit_code == 0
    assert b"First line\nSecond line" in before[0]
    assert (archive.read_bytes(), archive.stat().st_mtime_ns) == before
