from __future__ import annotations

import json
import shlex

import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.study import Study, template_text

from .conftest import make_record, write_records


def test_labels_text_and_json_preserve_observations_and_report_coverage(study_dir):
    study = Study.load(study_dir)
    plan = study.require_plan()
    label = "[bold]Pro[/bold]"
    rec = make_record(
        study.definition,
        plan,
        plan.runs[0].run_id,
        observed_model_label=label,
        observed_label_location="[green]footer[/green]",
        notes="PRIVATE NOTES",
        data_origin="synthetic",
    )
    excluded = make_record(
        study.definition,
        plan,
        plan.runs[1].run_id,
        observed_model_label=label,
        protocol_deviation="PRIVATE DEVIATION",
        data_origin="synthetic",
    )
    duplicate = make_record(
        study.definition, plan, plan.runs[2].run_id, observed_model_label="AMBIGUOUS"
    )
    write_records(study_dir, [rec, excluded, duplicate, duplicate])
    with study.records_path.open("ab") as file:
        file.write(b"broken\n")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in study_dir.iterdir() if p.is_file()}
    args = ["labels", "-s", str(study_dir)]
    runner = CliRunner()

    human = runner.invoke(app, args, env={"COLUMNS": "180", "NO_COLOR": "1"})
    machine = runner.invoke(app, [*args, "--json"])

    assert human.exit_code == 0, human.output
    assert machine.exit_code == 0, machine.output
    assert label in human.output and "[green]footer[/green]" in human.output
    assert "AMBIGUOUS" not in human.output and "mblab validate" in human.output
    assert "SYNTHETIC" in human.output and "post-hoc" in human.output
    assert machine.stderr_bytes in (None, b"")
    inventory = json.loads(machine.output)
    assert inventory["schema_version"] == 1 and inventory["synthetic_data"] is True
    assert (
        inventory["pilot"] is False and inventory["experiment_id"] == study.definition.experiment_id
    )
    assert inventory["readable_rows"] == 4 and inventory["unplaced_rows"] == 2
    assert inventory["unreadable_rows"] == 1 and inventory["runs_without_label"] == 0
    (item,) = inventory["labels"]
    assert item["text"] == label and item["runs"] == 2
    assert item["locations"] == {"[green]footer[/green]": 1}
    assert item["missing_location_runs"] == 1
    assert "PRIVATE" not in machine.output and rec.run_id not in machine.output
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before} == before


def test_labels_json_rejects_api_studies(tmp_path):
    (tmp_path / "experiment.yaml").write_text(template_text("openai-reasoning-effort"))
    result = CliRunner().invoke(app, ["labels", "-s", str(tmp_path), "--json"])
    assert result.exit_code == 2 and "manual_ui" in result.output


def test_labels_discloses_changes_to_aliases_after_planning(study_dir):
    study = Study.load(study_dir)
    plan = study.require_plan()
    label = "Pro [preview]"
    record = make_record(study.definition, plan, plan.runs[0].run_id, observed_model_label=label)
    write_records(study_dir, [record])
    path = study_dir / "experiment.yaml"
    config = yaml.safe_load(path.read_text())
    option = next(option for option in config["selection_options"] if option["id"] == "pro")
    option.setdefault("observed_label_aliases", []).append(label)
    path.write_text(yaml.safe_dump(config))

    runner = CliRunner()
    args = ["labels", "-s", str(study_dir)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0 and "current labels and aliases" in result.output
    machine = runner.invoke(app, [*args, "--json"])
    assert machine.exit_code == 0
    data = json.loads(machine.output)
    assert data["definition_changed_since_plan"] and data["labels"][0]["matches"] == ["pro"]


def test_api_pilot_suggests_a_working_offline_preview(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    (main / "experiment.yaml").write_text(template_text("openai-reasoning-effort"))
    target = tmp_path / "API [pilot]"
    runner = CliRunner()

    created = runner.invoke(app, ["pilot", "-s", str(main), "--out", str(target)])

    assert created.exit_code == 0, created.output
    assert "mblab labels" not in created.output and "mblab record" not in created.output
    command = next(line.strip() for line in created.output.splitlines() if "mblab run-api" in line)
    executable, *args = shlex.split(command)
    assert executable == "mblab" and "--dry-run" in args and str(target) in args
    preview = runner.invoke(app, args)
    assert preview.exit_code == 0, preview.output
    assert not Study.load(target).records
