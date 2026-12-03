from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from mblab.schema import RunRecord
from mblab.study import read_jsonl, write_jsonl

from .conftest import make_record


@pytest.mark.parametrize("field", ["timestamp", "recorded_at"])
@pytest.mark.parametrize(
    "stamp",
    [
        datetime(2026, 1, 2, 3, 4, 5, 123456, timezone(timedelta(seconds=30))),
        datetime(2026, 1, 2, 3, 4, 5, 123456, timezone(timedelta(seconds=-30))),
        datetime(2026, 1, 2, 3, 4, 5, 123456, timezone(timedelta(seconds=90.5))),
        datetime(2026, 1, 2, 3, 4, 5, 123456, timezone(timedelta(seconds=0.5))),
        datetime(1910, 1, 2, 3, 4, 5, 123456, ZoneInfo("Europe/Paris")),
    ],
)
def test_jsonl_roundtrip_preserves_subminute_offset_instants(
    tmp_path, definition, plan, field, stamp
):
    # Given an observation whose UTC offset cannot be represented by Pydantic JSON.
    record = make_record(definition, plan, "A:T1:r1", **{field: stamp})
    path = tmp_path / "records.jsonl"

    # When it is persisted through the normal record storage boundary.
    write_jsonl(path, [record])
    records, errors = read_jsonl(path, RunRecord)

    # Then the stored instant retains seconds and microseconds exactly.
    assert errors == []
    assert getattr(records[0], field) == stamp.astimezone(UTC)
    assert json.loads(path.read_text())[field] == stamp.astimezone(UTC).isoformat().replace(
        "+00:00", "Z"
    )


@pytest.mark.parametrize("field", ["timestamp", "recorded_at"])
@pytest.mark.parametrize(
    "offset", [timedelta(), timedelta(hours=9), timedelta(hours=-3, minutes=-30)]
)
def test_whole_minute_offset_json_spelling_stays_stable(definition, plan, field, offset):
    # Given an existing supported offset.
    stamp = datetime(2026, 1, 2, 3, 4, 5, 123456, timezone(offset))
    record = make_record(definition, plan, "A:T1:r1", **{field: stamp})

    # When the record is serialized.
    stored = json.loads(record.model_dump_json())[field]

    # Then its spelling is unchanged, including the UTC Z suffix.
    assert stored == stamp.isoformat().replace("+00:00", "Z")


@pytest.mark.parametrize("field", ["timestamp", "recorded_at"])
@pytest.mark.parametrize(
    "text, expected",
    [
        ("2026-01-02T03:04:05.123456+00:00:30", "2026-01-02T03:03:35.123456Z"),
        ("2026-01-02T03:04:05.123456-00:01:30.5", "2026-01-02T03:05:35.623456Z"),
        ("2026-01-02T03:04:05.123456+00:00:00.5", "2026-01-02T03:04:04.623456Z"),
        ("2026-01-02T03:04:05.123456-00:00:00.5", "2026-01-02T03:04:05.623456Z"),
    ],
)
def test_external_json_accepts_lossless_second_offsets(definition, plan, field, text, expected):
    # Given an external record with an explicit second-level ISO offset.
    data = make_record(definition, plan, "A:T1:r1").model_dump(mode="json")
    data[field] = text

    # When it crosses the native JSON boundary.
    record = RunRecord.model_validate_json(json.dumps(data))

    # Then the persisted UTC instant includes the full offset.
    assert json.loads(record.model_dump_json())[field] == expected


@pytest.mark.parametrize("field", ["timestamp", "recorded_at"])
@pytest.mark.parametrize(
    "stamp",
    [
        datetime(1, 1, 1, tzinfo=timezone(timedelta(seconds=30))),
        datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone(timedelta(seconds=-30))),
    ],
)
def test_subminute_offset_conversion_overflow_is_a_validation_error(definition, plan, field, stamp):
    # Given an offset whose equivalent UTC instant lies outside datetime's range.
    data = make_record(definition, plan, "A:T1:r1").model_dump()
    data[field] = stamp

    # When validating it, then reject the record instead of storing a shifted instant.
    with pytest.raises(ValidationError, match=r"UTC.*range"):
        RunRecord.model_validate(data)


@pytest.mark.parametrize("field", ["timestamp", "recorded_at"])
@pytest.mark.parametrize("offset", ["Z", "−00:30", "−0030"])
def test_native_json_rejects_fractional_seconds_beyond_microsecond_precision(
    definition, plan, field, offset
):
    # Given an external timestamp that Python datetime would silently truncate.
    data = make_record(definition, plan, "A:T1:r1").model_dump(mode="json")
    data[field] = f"2026-01-02T03:04:05.1234567{offset}"

    # When validating it, then retain the existing ledger by refusing this value.
    with pytest.raises(ValidationError, match="microsecond"):
        RunRecord.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("field", ["timestamp", "recorded_at"])
@pytest.mark.parametrize("value", ["2026-01-02t03:04:05z", b"2026-01-02T03:04:05Z", 1767323045])
def test_unrelated_native_timestamp_forms_remain_supported(definition, plan, field, value):
    # Given an input form already handled by Pydantic.
    data = make_record(definition, plan, "A:T1:r1").model_dump()
    data[field] = value

    # When validating it through the added timestamp guards.
    record = RunRecord.model_validate(data)

    # Then its existing interpretation remains unchanged.
    assert getattr(record, field) == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
