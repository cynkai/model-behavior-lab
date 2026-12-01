"""Spreadsheet-safe CSV cells.

Spreadsheet apps treat a cell that starts with ``=``, ``+``, ``-``, ``@``, a tab, or a
carriage return as a formula. A response such as ``=HYPERLINK("https://…", "Open")`` in
an exported CSV would then run when the file is opened, and an ordinary answer that
starts with "- " shows up as ``#NAME?``. Every text cell mblab writes to a CSV goes
through :func:`to_cell`, which puts an apostrophe in front of such text so the app shows
it as text. Numbers such as ``-3.5`` are left alone.

Importing generated cells reverses it: :func:`from_cell` removes that one apostrophe
(``from_cell(to_cell(text)) == text`` for every string). User-authored cells in an
identified input sheet are read literally, since their apostrophes were not added
by :func:`to_cell`. Unmarked legacy CSV files retain the original decoding.
"""

from __future__ import annotations

import csv
import os
import re
import threading
from collections import Counter
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

from mblab.study import StudyError

#: First characters that make a spreadsheet app evaluate a cell (OWASP "CSV Injection").
FORMULA_STARTS = frozenset("=+-@\t\r")
QUOTE = "'"
_NUMBER = re.compile(r"[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?")


def _marked(text: str) -> bool:
    """True if ``text`` starts with the apostrophe that :func:`to_cell` adds."""
    return len(text) >= 2 and text[0] == QUOTE and (text[1] == QUOTE or text[1] in FORMULA_STARTS)


def to_cell(value: Any) -> Any:
    """``value`` for a CSV cell that spreadsheet apps show as text instead of running.

    Text starting with a formula character gets a leading apostrophe. So does text that
    already starts with one that :func:`from_cell` would remove, which keeps the round
    trip exact. Other values, numbers and ``None`` included, are returned unchanged.
    """
    if not isinstance(value, str) or not value:
        return value
    if value[0] in FORMULA_STARTS:
        return value if _NUMBER.fullmatch(value) else QUOTE + value
    return QUOTE + value if _marked(value) else value


def from_cell(value: Any) -> Any:
    """Undo :func:`to_cell` for a value read from a CSV file."""
    if isinstance(value, str) and _marked(value):
        return value[1:]
    return value


def from_row(row: dict[Any, Any]) -> dict[Any, Any]:
    """A ``csv.DictReader`` row with :func:`from_cell` applied to every cell."""
    return {key: from_cell(value) for key, value in row.items()}


def sheet_text(value: str) -> str:
    """Compare grading material across spreadsheet line-ending conversions."""
    return value.replace("\r\n", "\n").replace("\r", "\n")


# The stdlib field limit is shared by all CSV readers in this interpreter.
_reader_lock = threading.Lock()


@contextmanager
def _open_sheet(path: Path) -> Iterator[TextIO]:
    with path.open(encoding="utf-8-sig", newline="") as handle, _reader_lock:
        previous = csv.field_size_limit()
        # No decoded field can be larger than its UTF-8 file in bytes. Older
        # Python versions accept a C long for this setting (32 bits on Windows).
        limit = min(os.fstat(handle.fileno()).st_size, 2**31 - 1)
        if limit <= previous:
            yield handle
            return
        csv.field_size_limit(limit)
        try:
            yield handle
        finally:
            csv.field_size_limit(previous)


def read_csv_sheet(
    path: Path,
    required: tuple[str, ...],
    *,
    literal_columns: Callable[[list[str]], Collection[str]] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    """Read CSV, letting the caller identify authored columns from the sheet header.

    By default every cell uses legacy spreadsheet decoding. The optional selector
    keeps authored cells literal without changing decoding of generated material.
    """
    try:
        with _open_sheet(path) as handle:
            reader = csv.reader(handle, strict=True)
            columns = [name.strip() for name in next(reader, [])]
            if not columns or "" in columns:
                raise StudyError(f"{path}: missing header or empty column name")
            for name, count in Counter(columns).items():
                if count > 1:
                    raise StudyError(f"{path}: duplicate column {name!r}")
            for name in required:
                if name not in columns:
                    raise StudyError(f"{path}: missing required column {name!r}")

            literal = frozenset(literal_columns(columns)) if literal_columns else frozenset()
            rows = []
            for cells in reader:
                if not cells:  # An empty line between spreadsheet rows.
                    continue
                if len(cells) != len(columns):
                    raise StudyError(
                        f"{path}: CSV record ending on line {reader.line_num}: expected "
                        f"{len(columns)} cells, received {len(cells)}. "
                        "Quote cells containing commas or newlines."
                    )
                rows.append(
                    {
                        column: value if column in literal else from_cell(value)
                        for column, value in zip(columns, cells, strict=True)
                    }
                )
    except UnicodeDecodeError:
        raise StudyError(
            f'{path} is not UTF-8 text. Save it from your spreadsheet as "CSV UTF-8" '
            "and import it again"
        ) from None
    except csv.Error as exc:
        raise StudyError(f"{path}: invalid CSV near line {reader.line_num}: {exc}") from None
    except OSError as exc:
        raise StudyError(f"could not read CSV {path}: {exc.strerror}") from None
    return columns, rows
