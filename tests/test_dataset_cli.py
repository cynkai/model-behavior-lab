from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from mblab.schema import ExperimentDefinition
from mblab.study import Study
from mblab.task_pack import TaskPack, load_task_pack


def install_plugin(site: Path, distribution: str, name: str, body: str) -> Path:
    """Create installed metadata and a module with an observable import."""
    module = distribution.replace("-", "_")
    metadata = site / f"{module}-1.2.3.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: 1.2.3\n",
        encoding="utf-8",
    )
    (metadata / "entry_points.txt").write_text(
        f"[mblab.datasets.v1]\n{name} = {module}:build\n", encoding="utf-8"
    )
    marker = site / f"{module}.imported"
    (site / f"{module}.py").write_text(
        "from pathlib import Path\n"
        "Path(__file__).with_suffix('.imported').touch()\n" + dedent(body),
        encoding="utf-8",
    )
    return marker


def run_cli(*args: str | Path, site: Path | None = None) -> subprocess.CompletedProcess[str]:
    paths = [str(Path(__file__).resolve().parents[1] / "src")]
    if site is not None:
        paths.append(str(site))
    return subprocess.run(
        [sys.executable, "-m", "mblab", *args],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths), "NO_COLOR": "1", "COLUMNS": "160"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_installed_dataset_builds_a_portable_pack(
    tmp_path: Path, definition: ExperimentDefinition
) -> None:
    site = tmp_path / "site"
    selected = install_plugin(
        site,
        "example-orchard",
        "orchard",
        """
        def build():
            return Path(__file__).with_name('input.json').read_bytes()
        """,
    )
    other = install_plugin(site, "example-unused", "unused", "def build(): return ''")
    pack = TaskPack(tasks=[definition.tasks[1], definition.tasks[0]])
    (site / "input.json").write_text(pack.model_dump_json(), encoding="utf-8")

    listed = run_cli("tasks", "plugins", site=site)
    assert listed.returncode == 0, listed.stderr
    assert all(item in listed.stdout for item in ("orchard", "unused", "example-orchard", "1.2.3"))
    assert not selected.exists() and not other.exists()

    output = tmp_path / "orchard.json"
    built = run_cli("tasks", "build", "orchard", "--out", output, site=site)
    assert built.returncode == 0, built.stderr
    assert load_task_pack(output) == pack
    assert selected.exists() and not other.exists()

    # Future study commands run in processes with no copy of either provider on their path.
    for template in ("chatgpt-model-selection-override", "openai-reasoning-effort"):
        study_dir = tmp_path / template
        created = run_cli("init", study_dir, "--template", template, "--task-pack", output)
        assert created.returncode == 0, created.stderr
        planned = run_cli("plan", "-s", study_dir)
        assert planned.returncode == 0, planned.stderr
        study = Study.load(study_dir)
        assert study.definition.tasks == pack.tasks
        assert {run.task_id for run in study.require_plan().runs} == {
            task.id for task in pack.tasks
        }


@pytest.mark.parametrize("dangling_link", [False, True], ids=["existing-file", "dangling-symlink"])
def test_build_preserves_existing_output(
    tmp_path: Path, definition: ExperimentDefinition, dangling_link: bool
) -> None:
    site = tmp_path / "site"
    pack = TaskPack(tasks=definition.tasks)
    install_plugin(
        site, "example-pack", "example", f"def build(): return {pack.model_dump_json()!r}"
    )
    output = tmp_path / "pack.json"
    missing = tmp_path / "missing"
    if dangling_link:
        output.symlink_to(missing)
    else:
        output.write_bytes(b"previous contents")

    result = run_cli("tasks", "build", "example", "--out", output, site=site)

    assert result.returncode != 0
    if dangling_link:
        assert output.readlink() == missing
        assert not missing.exists()
    else:
        assert output.read_bytes() == b"previous contents"


@pytest.mark.parametrize(
    "body",
    [
        "def build(): raise RuntimeError('PRIVATE_DETAILS')",
        """def build(): return '{"schema_version": 1, "tasks": ["PRIVATE_DETAILS"]}'""",
    ],
    ids=["callback-failure", "invalid-tasks"],
)
def test_failed_plugin_leaves_no_pack_or_private_diagnostics(tmp_path: Path, body: str) -> None:
    site = tmp_path / "site"
    marker = install_plugin(site, "example-broken", "broken", body)
    output = tmp_path / "pack.json"

    result = run_cli("tasks", "build", "broken", "--out", output, site=site)

    assert marker.exists()
    assert result.returncode != 0
    assert "PRIVATE_DETAILS" not in result.stdout + result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    assert not output.exists()


def test_duplicate_dataset_name_never_imports_either_provider(tmp_path: Path) -> None:
    site = tmp_path / "site"
    first = install_plugin(site, "example-first", "collision", "def build(): return ''")
    second = install_plugin(site, "example-second", "collision", "def build(): return ''")
    output = tmp_path / "pack.json"

    result = run_cli("tasks", "build", "collision", "--out", output, site=site)

    assert result.returncode != 0
    assert "collision" in result.stderr
    assert not first.exists() and not second.exists()
    assert not output.exists()


def test_build_preserves_a_file_created_while_the_provider_runs(
    tmp_path: Path, definition: ExperimentDefinition
) -> None:
    site = tmp_path / "site"
    output = tmp_path / "pack.json"
    pack = TaskPack(tasks=definition.tasks)
    install_plugin(
        site,
        "example-late",
        "late",
        f"""
        def build():
            Path({str(output)!r}).write_bytes(b'concurrent output')
            return {pack.model_dump_json()!r}
        """,
    )

    result = run_cli("tasks", "build", "late", "--out", output, site=site)

    assert result.returncode != 0
    assert output.read_bytes() == b"concurrent output"
    assert set(tmp_path.iterdir()) == {site, output}
