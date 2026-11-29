from __future__ import annotations

import json
import sys
from collections.abc import Callable
from importlib.metadata import EntryPoint, EntryPoints
from typing import TypeAlias

import pytest

from mblab import dataset_plugins
from mblab.dataset_plugins import (
    DATASET_GROUP,
    DatasetPlugin,
    build_dataset_pack,
    list_dataset_plugins,
)
from mblab.schema import ExperimentDefinition
from mblab.study import StudyError
from mblab.task_pack import TaskPack

NAME = "fixture-dataset"
Payload: TypeAlias = bytes | str | dict[str, int]
Register: TypeAlias = Callable[[Callable[[], Payload]], None]


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch) -> Register:
    def install(factory: Callable[[], Payload]) -> None:
        monkeypatch.setattr(sys.modules[__name__], "provide", factory, raising=False)
        points = EntryPoints([EntryPoint(NAME, f"{__name__}:provide", DATASET_GROUP)])
        monkeypatch.setattr(dataset_plugins, "entry_points", points.select)

    return install


@pytest.mark.parametrize("name", ["", "uninstalled"])
def test_build_requires_installed_name(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(dataset_plugins, "entry_points", EntryPoints(()).select)

    with pytest.raises(StudyError, match="No installed dataset plugin"):
        build_dataset_pack(name)


def test_lists_entry_with_missing_distribution_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    points = EntryPoints([EntryPoint("unowned", "missing_module:factory", DATASET_GROUP)])
    monkeypatch.setattr(dataset_plugins, "entry_points", points.select)

    assert list_dataset_plugins() == [DatasetPlugin("unowned", "unknown", "unknown")]


@pytest.mark.parametrize("as_bytes", [False, True])
def test_build_preserves_all_registered_task_data(
    register: Register, definition: ExperimentDefinition, as_bytes: bool
) -> None:
    pack = TaskPack(tasks=definition.tasks)
    document = pack.model_dump_json()
    register(lambda: document.encode("utf-8") if as_bytes else document)

    assert build_dataset_pack(NAME) == pack


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        (b"\xff", "UTF-8"),
        ('{"tasks": [], "tasks": []}', "duplicate JSON"),
        ('{"schema_version": 1, "tasks": [NaN]}', "invalid JSON constant"),
        ({"schema_version": 1}, "str or bytes"),
        (
            json.dumps(
                {
                    "schema_version": 1,
                    "tasks": [
                        {
                            "id": "deep",
                            "prompt": "p",
                            "title": "t",
                            "scoring": {"method": "regex", "pattern": "(" * 2000 + ")" * 2000},
                        }
                    ],
                }
            ),
            "too deeply nested",
        ),
    ],
)
def test_rejects_invalid_provider_result(register: Register, raw: Payload, error: str) -> None:
    register(lambda: raw)

    with pytest.raises(StudyError, match=error):
        build_dataset_pack(NAME)


@pytest.mark.parametrize(
    "document",
    [
        '{"schema_version":1,"tasks":[],"private-data-key":42}',
        '{"schema_version":1,"tasks":[{"scoring":{"method":"private-data-key"}}]}',
    ],
)
def test_invalid_schema_does_not_reveal_provider_fields(register: Register, document: str) -> None:
    register(lambda: document)

    with pytest.raises(StudyError, match="invalid version 1 task pack") as caught:
        build_dataset_pack(NAME)
    assert "private-data-key" not in str(caught.value)


def test_rejects_implicit_schema_version(
    register: Register, definition: ExperimentDefinition
) -> None:
    tasks = [task.model_dump(mode="json") for task in definition.tasks]
    register(lambda: json.dumps({"tasks": tasks}))

    with pytest.raises(StudyError, match="must declare schema_version"):
        build_dataset_pack(NAME)


@pytest.mark.parametrize("bad_field", ["reference_answer", "answer_examples"])
def test_rejects_unscorable_examples_or_references(
    register: Register, definition: ExperimentDefinition, bad_field: str
) -> None:
    task = definition.tasks[0].model_dump(mode="json")
    task[bad_field] = (
        "private-answer" if bad_field == "reference_answer" else {"correct": ["private-answer"]}
    )
    register(lambda: json.dumps({"schema_version": 1, "tasks": [task]}))

    with pytest.raises(StudyError, match="scoring") as caught:
        build_dataset_pack(NAME)
    assert "private-answer" not in str(caught.value)


@pytest.mark.parametrize("error", [RuntimeError("private-provider-data"), SystemExit(0)])
def test_translates_provider_failure(register: Register, error: Exception | SystemExit) -> None:
    def fail() -> str:
        raise error

    register(fail)
    with pytest.raises(StudyError, match="load or run") as caught:
        build_dataset_pack(NAME)
    assert "private-provider-data" not in str(caught.value)


def test_preserves_keyboard_interrupt(register: Register) -> None:
    def interrupt() -> str:
        raise KeyboardInterrupt

    register(interrupt)
    with pytest.raises(KeyboardInterrupt):
        build_dataset_pack(NAME)
