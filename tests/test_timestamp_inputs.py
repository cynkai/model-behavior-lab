from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import parse_timestamp, parse_timezone
from mblab.study import Study
from mblab.timestamps import TimestampInputError, parse_iso_time, record_time_input


@pytest.mark.parametrize(
    "value",
    [
        "2026-07-01T12:00:00.1234561Z",
        "20260701T120000,1234569+0900",
        "2026-W27-3T12:00:00.0000001-01:02:03",
        "2026W273T120000.1234560001Z",
        "2026-07-01T12:00:00+01:02:03.1234569",
        "2026-07-01T12:00:00-010203,0000001",
    ],
)
def test_parser_rejects_lossy_fraction_when_input_exceeds_microseconds(value: str) -> None:
    # Given a timestamp whose fractional precision cannot be represented.
    # When parsing the original text, then no truncated timestamp is returned.
    with pytest.raises(TimestampInputError, match="precision"):
        parse_iso_time(value)


@pytest.mark.parametrize(
    "offset", ["+09:60", "-0960", "+01:02:60", "-010260", "+24:00", "+00:99:01"]
)
def test_parser_rejects_invalid_offset_when_components_would_be_normalized(offset: str) -> None:
    # Given components that datetime would normalize or reject.
    value = f"2026-07-01T12:00:00{offset}"
    # When parsing, then the invalid component is rejected before normalization.
    with pytest.raises(TimestampInputError, match="offset component"):
        parse_iso_time(value)


@pytest.mark.parametrize(
    "value",
    [
        "2026-07-01T12:00:00.123456Z",
        " 2026-07-01T12:00:00.123456000Z ",
        "20260701T120000,123456000+0900",
        "2026-W27-3T12:00:00.123456000-01:02:03",
        "2026W273T120000.123456000+01:02:03.400000000",
        "2026-07-01 12:00:00",
        "2026-07-01",
    ],
)
def test_parser_preserves_exact_supported_values_when_extra_fraction_digits_are_zero(
    value: str,
) -> None:
    # Given supported text with no meaningful precision beyond six digits.
    expected = datetime.fromisoformat(value.strip())
    # When parsing, then the date, time and offset remain intact.
    assert parse_iso_time(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "2026-07-01T12.5",
        "2026-07-01T12.123456000+09",
        "2026-07-01T12:30,5Z",
        "2026-07-01T12:00,123456000-01:02:03",
        "20260701T1230.5+0900",
        "2026-07-01T12:00:00+09.5",
        "2026-07-01T12:00:00-09:30,5",
    ],
)
def test_parser_rejects_fraction_of_an_hour_or_minute(value: str) -> None:
    # Given a fraction on the hour or minute, which Python 3.13 and earlier read as
    # a fraction of a second (T12.5 became 12:00:00.5 instead of 12:30).
    # When parsing, then it is refused on every Python version.
    with pytest.raises(TimestampInputError, match="fraction of an hour or minute"):
        parse_iso_time(value)
    with pytest.raises(TimestampInputError, match="fraction of an hour or minute"):
        record_time_input(value)


@pytest.mark.parametrize("sign", ["+", "-"])
def test_parser_preserves_subsecond_offset_when_python_discards_it(sign: str) -> None:
    # Given a genuine half-second UTC offset.
    value = f"2026-07-01T12:00:00{sign}00:00:00.5000000"
    # When parsing, then the exact original offset is retained.
    parsed = parse_iso_time(value)
    assert parsed.utcoffset() == timedelta(microseconds=500000 if sign == "+" else -500000)


@pytest.mark.parametrize("value", ["2026-07-01t12:00:00Z", " 2026-07-01 ", "1782907200"])
def test_text_guard_leaves_native_parser_input_unchanged(value: str) -> None:
    # Given text whose accepted grammar remains the native parser's decision.
    # When checking precision, then the original text is passed through unchanged.
    assert record_time_input(value) == value


@pytest.mark.parametrize("value", ["2026-03-08T02:30:00", "2026-11-01T01:30:00"])
def test_csv_parser_still_rejects_ambiguous_or_missing_local_times(value: str) -> None:
    # Given a local time inside a New York DST gap or overlap.
    zone = parse_timezone("America/New_York")
    # When applying the default zone, then the user must supply an explicit offset.
    with pytest.raises(ValueError, match="explicit UTC offset"):
        parse_timestamp(value, zone)


@pytest.mark.parametrize("invalid", ["2026-07-01T12:00:00.1234569Z", "2026-07-01T12:00:00+09:60"])
def test_csv_import_is_atomic_when_one_row_has_lossy_timestamp(
    study_dir: Path, tmp_path: Path, invalid: str
) -> None:
    # Given a valid CSV row followed by a timestamp that would silently change.
    runs = Study.load(study_dir).require_plan().runs
    path = tmp_path / "timestamps.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run_id", "timestamp", "response_text", "client_version"])
        for run, stamp in zip(runs[:2], ["2026-07-01T12:00:00.123456Z", invalid], strict=True):
            writer.writerow([run.run_id, stamp, "ANSWER: 265", "synthetic"])
    # When importing the batch through the CLI.
    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir)])
    # Then the whole batch is rejected and no observation file is created.
    assert result.exit_code == 2, result.output
    assert not (study_dir / "records.jsonl").exists()
