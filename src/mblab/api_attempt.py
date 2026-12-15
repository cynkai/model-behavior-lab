"""Keep at most one provisional hold per active API dispatch under the study lock."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from mblab.study import UNRECORDED_FILE, StudyError, atomic_write_bytes, check_ledger_destinations


def read_attempt_bytes(root: Path) -> bytes | None:
    path = root / UNRECORDED_FILE
    check_ledger_destinations(path)
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        raise StudyError(f"Could not read {UNRECORDED_FILE}. Check the attempt log.") from None


def _with_entry(original: bytes | None, entry: dict[str, Any]) -> bytes:
    prefix = original or b""
    if prefix and not prefix.endswith(b"\n"):
        prefix += b"\n"
    return prefix + json.dumps(entry, ensure_ascii=False).encode("utf-8") + b"\n"


@dataclass(frozen=True, slots=True)
class PendingAttempt:
    """A flushed hold that survives process death, using the normal recovery ledger."""

    root: Path
    run_id: str
    original: bytes | None
    pending: bytes

    @classmethod
    def begin(cls, root: Path, run_id: str, original: bytes | None) -> PendingAttempt:
        if read_attempt_bytes(root) != original:
            raise StudyError(
                f"{UNRECORDED_FILE} changed during the batch. Review the log and preview again."
            )
        pending = _with_entry(
            original,
            {
                "run_id": run_id,
                "started_at": datetime.now().astimezone().isoformat(),
                "reason": "possibly billed: dispatch started without a confirmed outcome",
            },
        )
        try:
            atomic_write_bytes(root / UNRECORDED_FILE, pending, overwrite=original is not None)
        except OSError:
            raise StudyError(
                f"Could not save a provisional hold in {UNRECORDED_FILE}. "
                f"No request was sent for {run_id}. Check the log before retrying."
            ) from None
        return cls(root, run_id, original, pending)

    def finish(self, entry: dict[str, Any] | None = None) -> None:
        """Replace the provisional entry with final evidence, or restore the exact prior log."""
        path = self.root / UNRECORDED_FILE
        try:
            if read_attempt_bytes(self.root) != self.pending:
                raise StudyError("attempt log changed")
            if entry is not None:
                atomic_write_bytes(path, _with_entry(self.original, entry))
            elif self.original is None:
                path.unlink()
            else:
                atomic_write_bytes(path, self.original)
        except (OSError, UnicodeError, StudyError):
            raise StudyError(
                f"Could not confirm the hold update for {self.run_id} in {UNRECORDED_FILE}. "
                "Check provider activity, records.jsonl and the attempt log before sending again. "
                "A retry may incur another charge."
            ) from None
