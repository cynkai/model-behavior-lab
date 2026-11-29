from __future__ import annotations

import csv
from datetime import timedelta

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.exchange import import_file, write_template_csv
from mblab.study import Study, save_plan


def sheet_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fill(row):
    return {
        **row,
        "client_version": "local",
        "timestamp": "2026-11-20T10:00:00+09:00",
        "response_text": "ANSWER: 264.5",
    }


@pytest.mark.parametrize("change", ["plan", "definition"])
def test_mixed_template_revisions_fail_the_whole_batch(study_dir, change):
    study = Study.load(study_dir)
    saved = study_dir / "previous.csv"
    write_template_csv(study, saved)
    old = sheet_rows(saved)
    if change == "plan":
        plan = study.require_plan()
        plan.generated_at += timedelta(days=1)
        save_plan(plan, study.plan_path)
    else:
        path = study_dir / "experiment.yaml"
        config = yaml.safe_load(path.read_text())
        config["tasks"][0]["scoring"]["abs_tolerance"] = 0.5
        path.write_text(yaml.safe_dump(config))
    current = Study.load(study_dir)
    new = study_dir / "current.csv"
    write_template_csv(current, new)
    fresh = sheet_rows(new)
    field = f"template_{change}_sha256"
    assert old[1][field] != fresh[1][field]

    save_rows(new, [fill(fresh[0]), fill(old[1])])
    for flags in (["--dry-run"], []):
        result = CliRunner().invoke(app, ["import", str(new), "-s", str(study_dir), *flags])
        assert result.exit_code == 2, result.output
        assert field in result.output and "row 3" in result.output
        assert not study.records_path.exists()

    save_rows(new, [fill(fresh[0]), old[1]])
    parsed = import_file(current, new)
    assert parsed.errors == [] and parsed.skipped_blank == 1
    assert parsed.records[0].definition_sha256 == current.definition.sha256()


@pytest.mark.parametrize("change", ["blank", "one column removed", "legacy"])
def test_partial_fingerprints_are_reported_but_old_sheets_still_work(study_dir, change):
    study = Study.load(study_dir)
    sheet = study_dir / "sheet.csv"
    write_template_csv(study, sheet)
    row = fill(sheet_rows(sheet)[0])
    if change == "blank":
        row["template_plan_sha256"] = ""
    else:
        del row["template_plan_sha256"]
        if change == "legacy":
            del row["template_definition_sha256"]
    save_rows(sheet, [row])
    result = import_file(study, sheet)
    if change == "legacy":
        assert result.errors == [] and len(result.records) == 1
    else:
        assert result.records == [] and "template_plan_sha256" in result.errors[0]
