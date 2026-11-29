"""Portable, local JSON task packs validated against existing study rules."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal, NoReturn

from pydantic import Field, JsonValue, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from mblab.schema import ExperimentDefinition, Task, VersionedModel
from mblab.study import StudyError, format_validation_error


class TaskPack(VersionedModel):
    """An ordered task collection, independent of a study's conditions."""

    file_kind: ClassVar[str] = "this task pack"
    schema_version: Literal[1] = 1
    tasks: list[Task] = Field(min_length=1)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _integer_version(cls, value: JsonValue) -> JsonValue:
        if type(value) is not int:
            raise PydanticCustomError("integer_version", "schema_version must be an integer")
        return value

    @field_validator("tasks")
    @classmethod
    def _unique_tasks(cls, tasks: list[Task]) -> list[Task]:
        if len({task.id for task in tasks}) != len(tasks):
            raise PydanticCustomError("duplicate_task_id", "task ids must be unique")
        return tasks


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> Mapping[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise StudyError("task pack contains duplicate JSON object members; keep each key once")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise StudyError(f"task pack contains invalid JSON constant {value}; use finite numbers")


def load_task_pack(path: Path) -> TaskPack:
    """Read UTF-8 JSON without executing code or resolving external datasets."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise StudyError(f"{path}: cannot read task pack: {exc.strerror}") from None
    try:
        data = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
        pack = TaskPack.model_validate(data)
        if "schema_version" not in pack.model_fields_set:
            raise StudyError("task pack must declare schema_version: 1")
        return pack
    except StudyError as exc:
        raise StudyError(f"{path}: {exc}") from None
    except UnicodeDecodeError:
        raise StudyError(f"{path}: task pack must be UTF-8") from None
    except ValidationError as exc:
        raise StudyError(f"{path}: invalid task pack: {format_validation_error(exc)}") from None
    except json.JSONDecodeError as exc:
        raise StudyError(
            f"{path}: invalid task pack JSON at line {exc.lineno}, column {exc.colno}"
        ) from None
    except (ValueError, RecursionError):
        raise StudyError(
            f"{path}: task pack JSON is too deeply nested or has an invalid value"
        ) from None


def definition_with_pack(definition: ExperimentDefinition, pack: TaskPack) -> ExperimentDefinition:
    """Replace tasks in order and run the full experiment definition validation."""
    data = definition.model_dump()
    data["tasks"] = [task.model_dump() for task in pack.tasks]
    try:
        return ExperimentDefinition.model_validate(data)
    except ValidationError:
        # Definition-level scoring errors include answer text; keep local task contents private.
        raise StudyError(
            "task pack is incompatible with the study definition: check unique task ids, "
            "required reference_answer values and answer_examples against each task's scoring "
            "rule; answer_examples require automatic scoring"
        ) from None
