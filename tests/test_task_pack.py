from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import JsonValue, ValidationError

from mblab.schema import ExperimentDefinition, Task
from mblab.study import StudyError
from mblab.task_pack import TaskPack, definition_with_pack, load_task_pack


@pytest.fixture
def task() -> Task:
    return Task.model_validate(
        {
            "id": "custom-1",
            "title": "다국어 task",
            "prompt": "  첫째 줄\r\n\t둘째 줄: 日本語 😀\n\n",
            "reference_answer": "정답",
            "scoring": {"method": "exact_match", "accepted": ["정답", "正解"]},
            "answer_examples": {
                "correct": ["정답", "正解"],
                "incorrect": ["오답", "不正解"],
                "unreadable": [""],
            },
            "source": "local://자료",
        }
    )


def test_preserves_all_task_fields_when_json_is_exported_and_loaded(
    tmp_path: Path, task: Task
) -> None:
    # Given
    pack = TaskPack(tasks=[task, task.model_copy(update={"id": "second"})])
    path = tmp_path / "pack.json"
    path.write_text(pack.model_dump_json(indent=2), encoding="utf-8")
    # When
    loaded = load_task_pack(path)
    # Then
    assert loaded.model_dump() == pack.model_dump()
    assert [item.id for item in loaded.tasks] == ["custom-1", "second"]


def test_replaces_tasks_without_changing_definition_when_pack_is_valid(
    definition: ExperimentDefinition, task: Task
) -> None:
    # Given
    before = definition.model_dump()
    pack = TaskPack(tasks=[task, task.model_copy(update={"id": "second"})])
    # When
    replaced = definition_with_pack(definition, pack)
    # Then
    assert replaced.model_dump() == {**before, "tasks": [t.model_dump() for t in pack.tasks]}
    assert definition.model_dump() == before


def test_preserves_template_scoring_types_when_roundtripping(
    tmp_path: Path, definition: ExperimentDefinition
) -> None:
    # Given
    path = tmp_path / "pack.json"
    path.write_text(TaskPack(tasks=definition.tasks).model_dump_json(indent=2), encoding="utf-8")
    # When
    replaced = definition_with_pack(definition, load_task_pack(path))
    # Then
    assert replaced.model_dump() == definition.model_dump()


@pytest.mark.parametrize(
    "document",
    [
        [],
        None,
        {"schema_version": 1},
        {"schema_version": 1, "tasks": []},
        {"schema_version": 1, "tasks": "tasks"},
        {"schema_version": 1, "tasks": [{"id": "missing-fields"}]},
    ],
)
def test_rejects_invalid_pack_shape_when_loading(tmp_path: Path, document: JsonValue) -> None:
    # Given
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    # When / Then
    with pytest.raises(StudyError) as error:
        load_task_pack(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("version", [0, 2, True, 1.0, "1", None])
def test_rejects_unsupported_version_when_loading(
    tmp_path: Path, task: Task, version: JsonValue
) -> None:
    # Given
    path = tmp_path / "pack.json"
    path.write_text(
        json.dumps({"schema_version": version, "tasks": [task.model_dump()]}), encoding="utf-8"
    )
    # When / Then
    with pytest.raises(StudyError):
        load_task_pack(path)


@pytest.mark.parametrize("level", ["pack", "task", "scoring", "answer_examples"])
def test_rejects_unknown_fields_when_loading(tmp_path: Path, task: Task, level: str) -> None:
    # Given
    document = TaskPack(tasks=[task]).model_dump()
    target = document if level == "pack" else document["tasks"][0]
    if level in {"scoring", "answer_examples"}:
        target = target[level]
    target["dataset_plugin"] = "private-content"
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    # When / Then
    with pytest.raises(StudyError) as error:
        load_task_pack(path)
    assert "private-content" not in str(error.value)


def test_rejects_duplicate_ids_when_constructing(task: Task) -> None:
    # Given / When / Then
    with pytest.raises(ValidationError):
        TaskPack(tasks=[task, task])


def test_requires_explicit_version_when_loading_file(tmp_path: Path, task: Task) -> None:
    # Given
    path = tmp_path / "pack.json"
    path.write_text(json.dumps({"tasks": [task.model_dump()]}), encoding="utf-8")
    # When / Then
    with pytest.raises(StudyError, match="schema_version"):
        load_task_pack(path)


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff",
        b'{"tasks":',
        b'{"tasks": [], "tasks": []}',
        b'{"tasks": [{"id": "a", "id": "b"}]}',
        b'{"tasks": NaN}',
        b'{"tasks": Infinity}',
        b"[" * 2000 + b"]" * 2000,
    ],
)
def test_rejects_invalid_json_when_loading(tmp_path: Path, raw: bytes) -> None:
    # Given
    path = tmp_path / "pack.json"
    path.write_bytes(raw)
    # When / Then
    with pytest.raises(StudyError):
        load_task_pack(path)


@pytest.mark.parametrize("name", ["missing.json", "."])
def test_reports_read_error_when_path_is_not_file(tmp_path: Path, name: str) -> None:
    # Given / When / Then
    with pytest.raises(StudyError, match="cannot read task pack"):
        load_task_pack(tmp_path / name)


@pytest.mark.parametrize(
    "change",
    [
        {"reference_answer": None},
        {"reference_answer": "private-incorrect-answer"},
        {"answer_examples": {"correct": ["private-incorrect-answer"]}},
        {"answer_examples": {"incorrect": ["정답"]}},
        {"answer_examples": {"unreadable": ["정답"]}},
        {
            "scoring": {
                "method": "manual",
                "rubric": "private-rubric",
                "max_points": 1,
                "pass_threshold": 1,
            }
        },
    ],
)
def test_rechecks_scoring_rules_without_exposing_answers_when_applying_pack(
    definition: ExperimentDefinition, task: Task, change: dict[str, JsonValue]
) -> None:
    # Given
    changed = Task.model_validate({**task.model_dump(), **change})
    pack = TaskPack(tasks=[changed])
    # When / Then
    with pytest.raises(StudyError) as error:
        definition_with_pack(definition, pack)
    assert "private-" not in str(error.value)


def test_rejects_duplicate_ids_when_mutated_pack_is_applied(
    definition: ExperimentDefinition, task: Task
) -> None:
    # Given
    pack = TaskPack(tasks=[task])
    pack.tasks.append(task)
    # When / Then
    with pytest.raises(StudyError):
        definition_with_pack(definition, pack)
