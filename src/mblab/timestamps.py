"""Check timestamp text before datetime parsers can silently normalize it."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, timezone
from math import isfinite
from typing import Final

_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)
_CLOCK: Final = r"[0-9]{2}(?:(?::[0-9]{2}){1,2}|[0-9]{2}(?:[0-9]{2})?)?(?:[.,][0-9]+)?"
_ISO_TIME: Final = re.compile(
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8}|"
    r"[0-9]{4}-W[0-9]{2}(?:-[0-9])?|[0-9]{4}W[0-9]{2}[0-9]?)"
    rf".(?P<clock>{_CLOCK})(?P<offset>Z|z|[+\u2212-]{_CLOCK})?",
    re.DOTALL,
)
_RECORD_SECOND_OFFSET: Final = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt ][0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.,][0-9]+)?"
    r"[+-][0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.,][0-9]+)?"
)


def instant_key(timestamp: datetime) -> timedelta:
    """An exact instant key, including offsets beyond datetime's representable UTC range."""
    return timestamp - _EPOCH


class TimestampInputError(ValueError):
    """A timestamp cannot be parsed without losing or changing its input."""

    def __init__(self, value: str, problem: str) -> None:
        super().__init__(f"timestamp {value!r} {problem}")


def _checked_iso_parts(value: str) -> re.Match[str] | None:
    """Check matching ISO text before the caller's datetime parser interprets it."""
    matched = _ISO_TIME.fullmatch(value.strip())
    if matched is None:
        return None
    for component in (matched["clock"], matched["offset"] or ""):
        whole, separator, fraction = component.replace(",", ".").partition(".")
        # ISO 8601 lets a fraction follow the hour or minute (T12.5 is 12:30). CPython 3.13
        # and earlier read it as a fraction of a second instead, and 3.14 rejects it, so
        # refuse it everywhere rather than store a different time.
        if separator and len(whole.lstrip("+-\u2212").replace(":", "")) < 6:
            raise TimestampInputError(value, "has a fraction of an hour or minute; give seconds")
        if fraction[6:].strip("0"):
            raise TimestampInputError(value, "has precision finer than one microsecond")
        if whole.startswith(("+", "-", "\u2212")):
            digits = whole[1:].replace(":", "")
            parts = [int(digits[index : index + 2]) for index in range(0, len(digits), 2)]
            if parts[0] >= 24 or any(part >= 60 for part in parts[1:]):
                raise TimestampInputError(value, "has an invalid UTC offset component")
    return matched


def record_time_input(value: str, *, require_iso: bool = False) -> str | datetime:
    """Check text before the native parser can infer an epoch or drop precision."""
    if _RECORD_SECOND_OFFSET.fullmatch(value):
        return parse_iso_time(value)
    parts = _checked_iso_parts(value)
    if require_iso and (parts is None or not parts["offset"]):
        raise ValueError("expected an ISO 8601 timestamp with a UTC offset")
    return value


def parse_iso_time(value: str) -> datetime:
    """Parse an ISO timestamp while rejecting silent precision loss and offset repair."""
    matched = _checked_iso_parts(value)
    try:
        stamp = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise TimestampInputError(
            value, "is not ISO 8601 (e.g. 2026-11-20T14:03:00+09:00)"
        ) from exc
    # CPython treats offsets smaller than a second as UTC. Restore the signed fraction.
    if matched is not None and stamp.utcoffset() == timedelta(0):
        offset = matched["offset"] or ""
        if offset.startswith(("+", "-")):
            _, _, fraction = offset.replace(",", ".").partition(".")
            microseconds = int(fraction[:6].ljust(6, "0"))
            if microseconds:
                delta = timedelta(microseconds=microseconds)
                stamp = stamp.replace(tzinfo=timezone(-delta if offset[0] == "-" else delta))
    return stamp


def storable_time(stamp: datetime) -> datetime:
    """Keep the instant when JSON serialization can only express whole-minute offsets."""
    offset = stamp.utcoffset()
    if offset is None or offset % timedelta(minutes=1) == timedelta(0):
        return stamp
    try:
        return stamp.astimezone(UTC)
    except OverflowError as exc:
        raise TimestampInputError(
            stamp.isoformat(), "has a UTC instant outside the supported range (years 1 to 9999)"
        ) from exc


def parse_aware_iso_time(value: str) -> datetime:
    """Parse a manually entered send time whose UTC offset must be explicit."""
    stamp = parse_iso_time(value)
    if stamp.tzinfo is None:
        raise TimestampInputError(value, "has no UTC offset; add one (e.g. +09:00)")
    return storable_time(stamp)


def estimate_sent_time(seconds: float | None, now: datetime) -> datetime:
    """Estimate the send time using a finite, nonnegative stopwatch measurement."""
    duration = seconds if seconds is not None else 0
    if not isfinite(duration) or duration < 0:
        raise ValueError("Enter finite, nonnegative stopwatch seconds.")
    try:
        return now.replace(microsecond=0) - timedelta(seconds=round(duration))
    except OverflowError as exc:
        raise ValueError("Stopwatch seconds are too large to estimate the send time.") from exc
