from __future__ import annotations

import csv

import pytest
import yaml
from typer.testing import CliRunner

from mblab.analysis import analyze
from mblab.cli import app
from mblab.exchange import import_file, write_template_csv
from mblab.pilot import PILOT_BANNER, create_pilot_study, displayed_labels, summarize_labels
from mblab.plan import PILOT_RUN_PREFIX, generate_plan
from mblab.report import render_report
from mblab.study import Study, StudyError, parse_definition, template_text
from mblab.validate import validate_study

from .conftest import FIXED_NOW, make_record, write_records
from .test_analysis import BANNED

runner = CliRunner()
ENV = {"COLUMNS": "200", "NO_COLOR": "1"}


def _pilot(study_dir):
    return create_pilot_study(study_dir)


def test_pilot_copies_the_definition_as_a_separate_study(study_dir, definition):
    pilot, root = _pilot(study_dir)
    assert root == study_dir.with_name("study-pilot")
    d = pilot.definition
    assert d.pilot and d.experiment_id == "chatgpt-model-selection-override-pilot"
    assert d.title.startswith("[PILOT]") and d.repetitions == 1
    assert d.tasks == definition.tasks and d.conditions == definition.conditions
    assert len(pilot.require_plan().runs) == 24
    assert "PILOT STUDY" in (root / "experiment.yaml").read_text()
    # The main study is untouched, and its hash ignores the (unset) pilot flag.
    assert not Study.load(study_dir).definition.pilot
    assert "pilot" not in definition.model_dump(mode="json")
    for study, expected in [(pilot, True), (Study.load(study_dir), False)]:
        payload = analyze(study).to_dict()
        assert payload["pilot"] is expected
        assert payload["synthetic_data"] is False
        assert payload["hypothesis_tallies"] == []
        assert payload["order_adherence"] is None


def test_pilot_refuses_bad_sources_and_targets(study_dir):
    _, root = _pilot(study_dir)
    with pytest.raises(StudyError, match="pilot or demo"):
        create_pilot_study(root, study_dir.parent / "x")
    with pytest.raises(StudyError, match="not empty"):
        create_pilot_study(study_dir)


def _record_pilot(root, labels):
    pilot = Study.load(root)
    plan = pilot.require_plan()
    records = [
        make_record(
            pilot.definition,
            plan,
            run.run_id,
            observed_model_label=label,
            observed_label_location="below the response" if label else None,
        )
        for run, label in zip(sorted(plan.runs, key=lambda r: r.sequence), labels, strict=False)
    ]
    write_records(root, records)
    return Study.load(root)


def test_displayed_labels_lists_texts_verbatim(study_dir):
    _, root = _pilot(study_dir)
    pilot = _record_pilot(root, ["Pro", "GPT-Pro thinking", "GPT-Pro thinking", None, "instant"])
    items, none = displayed_labels(pilot)
    assert none == 1
    by_text = {i.text: i for i in items}
    assert by_text["GPT-Pro thinking"].runs == 2 and by_text["GPT-Pro thinking"].matches == []
    assert by_text["Pro"].matches == ["pro"]
    assert by_text["instant"].matches == ["instant"]  # case-insensitive, as in analysis
    assert by_text["Pro"].locations == {"below the response": 1}


def test_displayed_labels_use_placeable_runs_and_keep_unknown_locations_separate(study_dir):
    _, root = _pilot(study_dir)
    pilot = _record_pilot(root, [" Pro ", " Pro ", None, "duplicate", "mismatch"])
    missing, literal, unlabeled, duplicate, mismatch = pilot.records
    missing = missing.model_copy(update={"observed_label_location": None})
    literal = literal.model_copy(
        update={"observed_label_location": "not recorded", "protocol_deviation": "late start"}
    )
    foreign = missing.model_copy(
        update={"run_id": "other-study", "observed_model_label": "foreign"}
    )
    mismatch = mismatch.model_copy(update={"condition_id": "other-condition"})
    write_records(root, [missing, literal, unlabeled, duplicate, duplicate, foreign, mismatch])
    with pilot.records_path.open("ab") as records:
        records.write(b"invalid json\n")
    pilot.grades_path.write_bytes(b"invalid grade\n")

    summary = summarize_labels(Study.load(root))

    assert [item.text for item in summary.labels] == [" Pro "]
    assert summary.pilot and summary.experiment_id == pilot.definition.experiment_id
    assert summary.definition_changed_since_plan is False
    assert (summary.readable_rows, summary.unplaced_rows, summary.unreadable_rows) == (7, 4, 1)
    assert summary.runs_without_label == 1
    (item,) = summary.labels
    assert item.runs == 2 and item.matches == ["pro"]
    assert item.locations == {"not recorded": 1} and item.missing_location_runs == 1


def test_label_inventory_counts_orphaned_rows_without_a_plan(study_dir, definition, plan):
    record = make_record(definition, plan, "A:T1:r1", observed_model_label="Pro")
    write_records(study_dir, [record])
    (study_dir / "plan.json").unlink()

    summary = summarize_labels(Study.load(study_dir))

    assert summary.readable_rows == summary.unplaced_rows == 1
    assert summary.labels == [] and summary.runs_without_label == 0
    assert summary.definition_changed_since_plan is None


def test_label_inventory_requires_a_usable_registration(study_dir):
    study = Study.load(study_dir)
    study.require_plan().runs.pop()
    with pytest.raises(StudyError, match="Invalid registration"):
        summarize_labels(study)


@pytest.mark.parametrize(
    "update", [{"experiment_id": "another-study"}, {"experiment_version": "2.0.0"}]
)
def test_label_inventory_refuses_changed_study_identity(study_dir, update):
    study = Study.load(study_dir)
    study.definition = study.definition.model_copy(update=update)
    with pytest.raises(StudyError, match="restore the planned definition"):
        summarize_labels(study)


def test_label_inventory_refuses_api_registration_relabelled_as_manual(study_dir):
    study = Study.load(study_dir)
    config = yaml.safe_load(template_text("openai-reasoning-effort"))
    study.plan = generate_plan(parse_definition(yaml.safe_dump(config)), now=FIXED_NOW)
    config["execution_method"] = "manual_ui"
    del config["api"]
    for option in config["selection_options"]:
        del option["reasoning_effort"]
    study.definition = parse_definition(yaml.safe_dump(config))

    with pytest.raises(StudyError, match="restore the planned definition"):
        summarize_labels(study)


def test_label_inventory_preserves_registered_flags_and_uses_current_aliases(study_dir):
    study = Study.load(study_dir)
    original = study.definition.model_copy(update={"demo": True, "pilot": True})
    plan = generate_plan(original, now=FIXED_NOW)
    study.plan = plan
    study.records = [
        make_record(original, plan, plan.runs[0].run_id, observed_model_label="UI Pro")
    ]
    study.definition.option("pro").observed_label_aliases.append("UI Pro")

    summary = summarize_labels(study)

    assert summary.pilot and summary.synthetic_data
    assert summary.definition_changed_since_plan is True
    assert summary.labels[0].matches == ["pro"]


def test_pilot_records_are_labelled_and_never_fit_the_main_study(study_dir):
    _, root = _pilot(study_dir)
    pilot = _record_pilot(root, ["Pro"] * 6)
    assert validate_study(pilot, now=FIXED_NOW).ok
    a = analyze(pilot)
    assert any("PILOT study" in lim.text for lim in a.limitations)
    text = render_report(a, pilot, now=FIXED_NOW)
    assert PILOT_BANNER in text and not BANNED.search(text)
    # Pilot records copied into the main study are not planned there (their run ids start
    # with "pilot:"): validation reports them and analysis leaves them out.
    write_records(study_dir, pilot.records)
    main = Study.load(study_dir)
    codes = {i.code for i in validate_study(main, now=FIXED_NOW).errors}
    assert codes == {"unknown_run"}
    a = analyze(main)
    assert a.results.empty
    assert a.left_out == {"run not planned or task not defined": [r.run_id for r in pilot.records]}
    assert any("left out of performance results" in lim.text for lim in a.limitations)


def test_cli_pilot_and_labels(study_dir):
    created = runner.invoke(app, ["pilot", "-s", str(study_dir)], env=ENV)
    assert created.exit_code == 0, created.output
    assert "PILOT DATA" in created.output and "24 runs" in created.output
    root = study_dir.with_name("study-pilot")
    empty = runner.invoke(app, ["labels", "-s", str(root)], env=ENV)
    assert empty.exit_code == 0 and "No displayed labels recorded" in empty.output
    _record_pilot(root, ["Pro", "Mystery label"])
    listed = runner.invoke(app, ["labels", "-s", str(root)], env=ENV)
    assert listed.exit_code == 0, listed.output
    assert "Mystery label" in listed.output and "observed_label_aliases" in listed.output
    assert "post-hoc" not in listed.output
    status = runner.invoke(app, ["status", "-s", str(root)], env=ENV)
    assert "PILOT DATA" in status.output


def test_cli_labels_warns_outside_a_pilot(study_dir, definition, plan):
    write_records(study_dir, [make_record(definition, plan, "A:T1:r1", observed_model_label="Pro")])
    result = runner.invoke(app, ["labels", "-s", str(study_dir)], env=ENV)
    assert result.exit_code == 0 and "post-hoc change" in result.output


def test_pilot_has_its_own_seed_order_and_run_ids(study_dir, definition, plan):
    pilot, _ = _pilot(study_dir)
    pilot_plan = pilot.require_plan()
    assert pilot_plan.seed == definition.randomization.seed + 1
    assert all(r.run_id.startswith(PILOT_RUN_PREFIX) for r in pilot_plan.runs)
    by_sequence = sorted(plan.runs, key=lambda r: r.sequence)
    main_first_block = [r.run_id for r in by_sequence if r.block == 1]
    pilot_order = [
        r.run_id.removeprefix(PILOT_RUN_PREFIX)
        for r in sorted(pilot_plan.runs, key=lambda r: r.sequence)
    ]
    assert sorted(pilot_order) == sorted(main_first_block)
    assert pilot_order != main_first_block  # rehearsing the pilot is not rehearsing the order


def test_pilot_id_keeps_its_suffix_for_long_ids(study_dir):
    data = yaml.safe_load((study_dir / "experiment.yaml").read_text(encoding="utf-8"))
    data["experiment_id"] = "x" * 64
    (study_dir / "experiment.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    pilot, _ = _pilot(study_dir)
    assert pilot.definition.experiment_id == "x" * 58 + "-pilot"


def test_filled_pilot_csv_is_refused_by_the_main_study(study_dir):
    pilot, root = _pilot(study_dir)
    path = root / "exports" / "entry-template.csv"
    write_template_csv(pilot, path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows[:3]:
        row.update(timestamp="2026-11-20T10:00:00+09:00", client_version="1.0", response_text="A")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert len(import_file(pilot, path).records) == 3  # fine in the pilot itself
    result = import_file(Study.load(study_dir), path)
    assert result.records == [] and len(result.errors) == 3
    assert all("is not in the plan" in e for e in result.errors)


def test_cli_prints_pilot_run_ids_and_file_values_literally(study_dir):
    pilot, root = _pilot(study_dir)
    path = root / "exports" / "entry-template.csv"
    write_template_csv(pilot, path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    b_row = next(r for r in rows if r["condition_id"] == "B")  # "pilot:B:..." holds ":B:"
    b_row.update(timestamp="[/x] not a time", client_version="1.0", response_text="A")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerow(b_row)
    # In the pilot: Rich markup in a file value is printed as text, not parsed.
    result = runner.invoke(app, ["import", str(path), "-s", str(root)], env=ENV)
    assert result.exit_code == 2 and "[/x] not a time" in result.output, result.output
    # In the main study: the run id is printed as written (Rich emoji codes are off).
    refused = runner.invoke(app, ["import", str(path), "-s", str(study_dir)], env=ENV)
    assert refused.exit_code == 2
    assert f"run_id '{b_row['run_id']}' is not in the plan" in refused.output, refused.output
