"""Read study and benchmark YAML with unambiguous mapping keys."""

from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path
from typing import Any

import yaml

from mblab.errors import StudyError


class _DefinitionLoader(yaml.SafeLoader):
    """Detect repeated explicit keys before SafeLoader flattens YAML merge overrides."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self._keys: dict[yaml.MappingNode, set[Hashable]] = {}

    def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
        try:
            return super().construct_object(node, deep=deep)
        except (AttributeError, LookupError, OverflowError, ValueError):
            # PyYAML's scalar constructors can raise native exceptions containing the input.
            if not isinstance(node, yaml.ScalarNode):
                raise
            mark = node.start_mark
            raise StudyError(
                f"invalid YAML scalar at line {mark.line + 1}, column {mark.column + 1}"
            ) from None

    def compose_node(self, parent: yaml.Node | None, index: yaml.Node | int | None) -> yaml.Node:
        if not isinstance(parent, yaml.MappingNode) or index is not None:
            return super().compose_node(parent, index)
        # Mark the occurrence, even when this key is an alias for an earlier scalar.
        mark = self.peek_event().start_mark
        key = super().compose_node(parent, index)
        if isinstance(key, yaml.ScalarNode):
            if key.tag == "tag:yaml.org,2002:merge":
                value = ("<<",)  # Distinct from a quoted, literal "<<".
            elif key.tag == "tag:yaml.org,2002:value":
                value = key.value  # SafeLoader treats an unquoted "=" as a string key.
            else:
                value = self.construct_object(key)
            if isinstance(value, Hashable):
                seen = self._keys.setdefault(parent, set())
                if value in seen:
                    raise StudyError(
                        f"duplicate YAML mapping key at line {mark.line + 1}, column {mark.column + 1}"
                    )
                seen.add(value)
        return key


def parse_yaml_mapping(text: str, source: str) -> dict[str, Any]:
    """Load one definition mapping and report parse locations without quoting its contents."""
    try:
        data = yaml.load(text, Loader=_DefinitionLoader)
    except StudyError as exc:
        raise StudyError(f"{source}: {exc}") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise StudyError(f"{source}: not valid YAML{where}") from None
    if not isinstance(data, dict):
        raise StudyError(f"{source}: expected a mapping at the top level")
    return data


def read_yaml_text(path: Path, missing_hint: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise StudyError(f"{path} not found {missing_hint}") from None
    except UnicodeDecodeError:
        raise StudyError(f"{path}: definition must be UTF-8") from None
    except OSError as exc:
        raise StudyError(f"{path}: cannot read definition: {exc.strerror}") from None
