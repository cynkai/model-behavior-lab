"""Convert explicitly selected, installed dataset providers into portable task packs."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Final

from pydantic import ValidationError

from mblab.study import StudyError, parse_definition, template_text
from mblab.task_pack import TaskPack, definition_with_pack, parse_task_pack

DATASET_GROUP: Final = "mblab.datasets.v1"


@dataclass(frozen=True, slots=True, order=True)
class DatasetPlugin:
    name: str
    distribution: str
    version: str


def list_dataset_plugins() -> list[DatasetPlugin]:
    """Read installed registration metadata without importing provider modules."""
    plugins: list[DatasetPlugin] = []
    for point in entry_points(group=DATASET_GROUP):
        metadata = point.dist.metadata if point.dist is not None else {}
        plugins.append(
            DatasetPlugin(
                point.name, metadata.get("Name") or "unknown", metadata.get("Version") or "unknown"
            )
        )
    return sorted(plugins)


def build_dataset_pack(name: str) -> TaskPack:
    """Execute one installed provider and validate the tasks before publishing a pack."""
    matches = tuple(entry_points(group=DATASET_GROUP, name=name))
    if not matches:
        raise StudyError(f"No installed dataset plugin named {name!r}. See 'mblab tasks plugins'.")
    if len(matches) != 1:
        raise StudyError(
            f"Multiple installed dataset plugins named {name!r}. Choose a unique name."
        )
    try:
        raw = matches[0].load()()
    except (Exception, SystemExit):
        # Third-party exceptions may include data from the provider's environment.
        raise StudyError(f"Could not load or run dataset plugin {name!r}.") from None
    if not isinstance(raw, (bytes, str)):
        raise StudyError(f"Dataset plugin {name!r} must return task-pack JSON as str or bytes.")

    try:
        pack = parse_task_pack(raw)
    except ValidationError:
        # Pydantic diagnostics can include private field names and input values.
        raise StudyError(
            f"Dataset plugin {name!r} returned an invalid version 1 task pack."
        ) from None
    except StudyError as exc:
        raise StudyError(f"Dataset plugin {name!r}: {exc}") from None
    definition_with_pack(parse_definition(template_text()), pack)
    return pack
