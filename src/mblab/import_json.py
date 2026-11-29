"""Unambiguous JSON decoding for stored study inputs and imported documents."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import NoReturn

from pydantic import JsonValue

from mblab.errors import StudyError


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> Mapping[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise StudyError("duplicate JSON key; each key must occur only once per object")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise StudyError(f"invalid JSON constant {value!r}")


def parse_import_json(text: str) -> JsonValue:
    """Reject duplicate members at every depth and non-JSON numeric constants."""
    try:
        return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise StudyError(str(exc)) from None
