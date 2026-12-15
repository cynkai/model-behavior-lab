"""Interrupt stale lock recovery at the last possible point before removal."""

import json
import os
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pytest

from mblab import study
from mblab.study import LOCK_FILE, StudyError, write_lock


def _marker(purpose: str) -> str:
    return json.dumps({"pid": os.getppid(), "host": socket.gethostname(), "purpose": purpose})


@pytest.mark.skipif(sys.platform.startswith("win"), reason="no stale lock recovery on Windows")
def test_competing_recovery_cannot_remove_the_new_owner(tmp_path, monkeypatch):
    path = tmp_path / LOCK_FILE
    path.write_text(_marker("dead"), encoding="utf-8")
    monkeypatch.setattr(study, "_pid_alive", lambda pid: False)
    paused = threading.Event()
    resume = threading.Event()
    unlink = Path.unlink

    def pause_first_removal(self, *args, **kwargs):
        if self == path and not paused.is_set():
            paused.set()
            assert resume.wait(10)
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", pause_first_removal)

    def slow_writer():
        try:
            with write_lock(tmp_path, "slow"):
                return True
        except StudyError:
            return False

    with ThreadPoolExecutor(max_workers=1) as pool, ExitStack() as other:
        slow = pool.submit(slow_writer)
        assert paused.wait(10)
        try:
            other.enter_context(write_lock(tmp_path, "fast"))
            fast = True
        except StudyError:
            fast = False
        finally:
            resume.set()
        assert fast != slow.result(timeout=10)
        if fast:
            assert json.loads(path.read_bytes())["purpose"] == "fast"
    assert not path.exists()


@pytest.mark.parametrize("exception", [False, True])
def test_release_preserves_replacement_lock(tmp_path, exception):
    path = tmp_path / LOCK_FILE
    replacement = tmp_path / "peer"
    other = _marker("peer")
    replacement.write_text(other, encoding="utf-8")
    with ExitStack() as stack:
        if exception:
            stack.enter_context(pytest.raises(KeyboardInterrupt))
        with write_lock(tmp_path, "original"), write_lock(tmp_path, "nested"):
            replacement.replace(path)
            if exception:
                raise KeyboardInterrupt
    assert path.read_text(encoding="utf-8") == other


def test_replaced_during_liveness_check_cannot_be_reclaimed(tmp_path, monkeypatch):
    path = tmp_path / LOCK_FILE
    path.write_text(_marker("dead"), encoding="utf-8")
    live = _marker("peer")

    def took_over(pid):
        path.write_text(live, encoding="utf-8")
        return False

    monkeypatch.setattr(study, "_pid_alive", took_over)
    with pytest.raises(StudyError), write_lock(tmp_path, "other"):
        pytest.fail("removed a replacement lock")
    assert path.read_text(encoding="utf-8") == live


def test_early_interrupt_releases_incomplete_marker(tmp_path, monkeypatch):
    def interrupt(info, writer):
        writer.write("{")
        raise KeyboardInterrupt

    monkeypatch.setattr(json, "dump", interrupt)
    with pytest.raises(KeyboardInterrupt), write_lock(tmp_path, "initializing"):
        pytest.fail("entered while lock creation failed")
    assert not (tmp_path / LOCK_FILE).exists()


@pytest.mark.parametrize(
    "contents",
    ["[" * 2000 + "]" * 2000, json.dumps({"pid": 10**50, "host": socket.gethostname()})],
    ids=["deep-json", "unrepresentable-pid"],
)
def test_unreadable_owner_blocks_recovery(tmp_path, contents):
    path = tmp_path / LOCK_FILE
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(StudyError, match="being written"), write_lock(tmp_path, "contender"):
        pytest.fail("recovered an unknown holder")
    assert path.read_text(encoding="utf-8") == contents


def test_reentrancy_does_not_carry_across_processes(tmp_path, monkeypatch):
    pid = os.getpid()
    with write_lock(tmp_path, "parent"), monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: pid + 1)
        with pytest.raises(StudyError, match="parent"), write_lock(tmp_path, "child"):
            pytest.fail("child reused its parent's entry")
