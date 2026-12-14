"""A second publisher must not lose a study file between preflight and the write."""

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab import study
from mblab.cli import app
from mblab.demo import create_demo_study


@pytest.mark.parametrize("command", ["init", "plan"])
@pytest.mark.parametrize("collision", ["link", "late"])
def test_registration_preserves_an_occupied_name(tmp_path, monkeypatch, command, collision):
    root = tmp_path / "registration"
    root.mkdir()
    args = ["init", str(root)]
    target = root / study.DEFINITION_FILE
    if command == "plan":
        target.write_text(study.template_text(), encoding="utf-8")
        target = root / study.PLAN_FILE
        args = ["plan", "-s", str(root), "--show", "0"]

    if collision == "link":
        target.symlink_to("missing")
    else:
        write = study.atomic_write_bytes

        def publish_after_peer(path, data, **kwargs):
            if path == target:
                target.write_bytes(b"peer data")
            write(path, data, **kwargs)

        monkeypatch.setattr(study, "atomic_write_bytes", publish_after_peer)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and "already exists" in result.output, result.output
    assert "--force" in result.output
    if collision == "link":
        assert target.readlink() == Path("missing")
        assert not (root / "missing").exists()
    else:
        assert target.read_bytes() == b"peer data"
    assert not list(root.glob(".*"))


@pytest.mark.parametrize("kind", ["demo", "pilot"])
@pytest.mark.parametrize("replaced", [False, True])
def test_generation_rolls_back_only_its_own_files(study_dir, tmp_path, monkeypatch, kind, replaced):
    root = tmp_path / "generated"
    target = root / study.DEFINITION_FILE
    plan = root / study.PLAN_FILE
    replace = os.replace

    def collide(publish):
        def wrapper(src, dst):
            if Path(dst) == target:
                assert plan.is_file()
                if replaced:
                    peer = tmp_path / "peer"
                    peer.write_bytes(b"changed plan")
                    replace(peer, plan)
                target.write_bytes(b"peer definition")
            publish(src, dst)

        return wrapper

    monkeypatch.setattr(os, "replace", collide(replace))
    monkeypatch.setattr(os, "link", collide(os.link))
    args = (
        ["demo", str(root)]
        if kind == "demo"
        else ["pilot", "-s", str(study_dir), "--out", str(root)]
    )
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and "Could not create" in result.output, result.output
    assert target.read_bytes() == b"peer definition"
    if replaced:
        assert plan.read_bytes() == b"changed plan"
    assert set(root.iterdir()) == ({target, plan} if replaced else {target})


@pytest.mark.parametrize("refresh", [False, True])
def test_generation_interrupted_just_after_publication(tmp_path, monkeypatch, refresh):
    root = tmp_path / "demo"
    root.mkdir()
    if refresh:
        create_demo_study(root, seed=42)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    method = "replace" if refresh else "link"
    publish = getattr(os, method)

    def interrupt(src, dst):
        publish(src, dst)
        if Path(dst) == root / study.PLAN_FILE and Path(src).parent.name != "originals":
            raise KeyboardInterrupt

    monkeypatch.setattr(os, method, interrupt)
    with pytest.raises(KeyboardInterrupt):
        create_demo_study(root, seed=43, force=refresh)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
