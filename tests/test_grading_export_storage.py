from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.grading import SHEET_COLUMNS, export_blind_sheet
from mblab.study import Study, StudyError


def test_export_preserves_filled_sheet_and_its_import_key(manual_study: Path) -> None:
    cli = CliRunner()
    args = ["grade", "export", "-s", str(manual_study)]
    assert cli.invoke(app, args).exit_code == 0
    sheet = manual_study / "grading" / "blind-sheet.csv"
    key = sheet.with_name("blind-key.json")
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(points="2", grader_id="reviewer")
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    before = sheet.read_bytes(), key.read_bytes()

    result = cli.invoke(app, args)

    assert result.exit_code == 2, result.output
    assert "--out-dir" in result.output
    assert (sheet.read_bytes(), key.read_bytes()) == before
    imported = cli.invoke(app, ["grade", "import", str(sheet), "-s", str(manual_study)])
    assert imported.exit_code == 0, imported.output
    assert len(Study.load(manual_study).grades) == 1


@pytest.mark.parametrize("name", ["blind-sheet.csv", "blind-key.json"])
@pytest.mark.parametrize("symlink", [False, True])
def test_export_preserves_an_existing_half_of_the_pair(
    manual_study: Path, tmp_path: Path, name: str, symlink: bool
) -> None:
    target = tmp_path / "export"
    target.mkdir()
    existing = target / name
    external = tmp_path / "absent"
    if symlink:
        existing.symlink_to(external)
    else:
        existing.write_bytes(b"saved grading work")

    result = CliRunner().invoke(
        app, ["grade", "export", "-s", str(manual_study), "--out-dir", str(target)]
    )

    assert result.exit_code == 2, result.output
    assert list(target.iterdir()) == [existing]
    if symlink:
        assert existing.is_symlink() and not external.exists()
    else:
        assert existing.read_bytes() == b"saved grading work"


def test_export_cannot_create_a_directory_inside_a_reserved_study_input(manual_study: Path) -> None:
    target = manual_study / "grades.jsonl" / "round-two"

    result = CliRunner().invoke(
        app, ["grade", "export", "-s", str(manual_study), "--out-dir", str(target)]
    )

    assert result.exit_code == 2 and "study input" in result.output
    assert not (manual_study / "grades.jsonl").exists()


def test_export_cleans_up_if_second_file_publication_fails(
    manual_study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "export"
    target.mkdir()
    note = target / "notes.txt"
    note.write_bytes(b"keep this")
    link = os.link

    def publish(source, destination, *args, **kwargs):
        if Path(destination) == target / "blind-key.json":
            raise OSError("injected key write failure")
        return link(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "link", publish)

    result = CliRunner().invoke(
        app, ["grade", "export", "-s", str(manual_study), "--out-dir", str(target)]
    )

    assert result.exit_code == 2, result.output
    assert "injected key write failure" in result.output
    assert list(target.iterdir()) == [note]
    assert note.read_bytes() == b"keep this"


def test_simultaneous_exports_preserve_one_matching_pair(
    manual_study: Path, tmp_path: Path
) -> None:
    study = Study.load(manual_study)
    target = tmp_path / "export"
    start = Barrier(2)

    def export(seed: int):
        start.wait(timeout=5)
        try:
            return export_blind_sheet(study, target, seed)
        except StudyError:
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(export, [1, 2]))

    (pair,) = [result for result in results if result is not None]
    sheet, key, count = pair
    data = json.loads(key.read_bytes())
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == count == 6
    assert {row["sheet_id"] for row in rows} == {data["sheet_id"]}
    assert {row["grading_id"] for row in rows} == set(data["entries"])
    assert sorted(path.name for path in target.iterdir()) == ["blind-key.json", "blind-sheet.csv"]


def test_failed_export_preserves_a_sheet_replaced_by_another_editor(
    manual_study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "export"
    replacement = tmp_path / "edited-sheet.csv"
    replacement.write_bytes(b"another editor's work")
    link = os.link

    def replace_sheet_before_key(source, destination, *args, **kwargs):
        if Path(destination) == target / "blind-key.json":
            os.replace(replacement, target / "blind-sheet.csv")
            raise OSError("injected key write failure")
        return link(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "link", replace_sheet_before_key)

    with pytest.raises(StudyError, match="injected key write failure"):
        export_blind_sheet(Study.load(manual_study), target)

    sheet = target / "blind-sheet.csv"
    assert list(target.iterdir()) == [sheet]
    assert sheet.read_bytes() == b"another editor's work"


@pytest.mark.parametrize("interrupt_after", ["sheet", "key"])
def test_interrupted_export_leaves_a_complete_pair_or_neither_file(
    manual_study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_after: str
) -> None:
    target = tmp_path / "export"
    link = os.link

    def interrupt_key(source, destination, *args, **kwargs):
        link(source, destination, *args, **kwargs)
        filename = "blind-sheet.csv" if interrupt_after == "sheet" else "blind-key.json"
        if Path(destination) == target / filename:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "link", interrupt_key)

    with pytest.raises(KeyboardInterrupt):
        export_blind_sheet(Study.load(manual_study), target)

    if interrupt_after == "sheet":
        assert list(target.iterdir()) == []
    else:
        key = json.loads((target / "blind-key.json").read_bytes())
        with (target / "blind-sheet.csv").open(encoding="utf-8-sig", newline="") as handle:
            assert {row["sheet_id"] for row in csv.DictReader(handle)} == {key["sheet_id"]}
