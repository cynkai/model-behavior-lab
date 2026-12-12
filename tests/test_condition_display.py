from __future__ import annotations

import pytest
from typer.testing import CliRunner

from mblab.cli import app
from mblab.plan import generate_plan
from mblab.study import parse_definition, save_plan, template_text

from .conftest import FIXED_NOW, make_record, write_records


def _table_rows(output):
    return [
        [cell.strip() for cell in line.strip("│").split("│")]
        for line in output.splitlines()
        if line.startswith("│")
    ]


def _status(root):
    result = CliRunner().invoke(
        app, ["status", "-s", str(root)], env={"COLUMNS": "200", "NO_COLOR": "1"}
    )
    assert result.exit_code == 0, result.output
    assert "Collection blocked:" in result.output
    assert "Next run:" not in result.output
    return result.output


def test_status_keeps_registered_settings_and_progress_after_condition_edits(
    study_dir, definition, plan
):
    write_records(study_dir, [make_record(definition, plan, "C:T1:r1")])
    definition.conditions.remove(definition.condition("D"))
    definition.condition("C").model_selection = "pro"
    definition.condition("C").message_override = "instant"
    definition.option("pro").label = "Revised"
    (study_dir / "experiment.yaml").write_text(definition.model_dump_json(), encoding="utf-8")

    rows = _table_rows(_status(study_dir))

    assert ["C", "Instant", "Pro", "1/18", "0"] in rows
    assert ["D", "Pro", "Instant", "0/18", "0"] in rows


def test_status_keeps_registered_study_identity(study_dir, definition):
    definition.experiment_version = "2.0.0"
    definition.platform = "web"
    (study_dir / "experiment.yaml").write_text(definition.model_dump_json(), encoding="utf-8")

    assert "v1.0.0 (manual_ui, ios)" in _status(study_dir)


def test_status_does_not_use_corrupt_snapshot_labels(study_dir, plan):
    plan.definition_snapshot["selection_options"][0]["label"] = "Unverified"
    save_plan(plan, study_dir / "plan.json")

    assert ["A", "Instant", "—", "0/18", "0"] in _table_rows(_status(study_dir))


@pytest.fixture
def changed_api_study(tmp_path):
    definition = parse_definition(template_text("openai-reasoning-effort"))
    plan = generate_plan(definition, now=FIXED_NOW)
    save_plan(plan, tmp_path / "plan.json")
    records = [
        make_record(
            definition,
            plan,
            run_id,
            latency_method="client_timer",
            confounders={},
            api_reported={"reasoning_effort": effort},
        )
        for run_id, effort in [("L:T1:r1", "low"), ("M:T1:r1", "medium")]
    ]
    write_records(tmp_path, records)
    definition.option("low").reasoning_effort = "minimal"
    definition.option("low").label = "reasoning.effort = minimal"
    definition.condition("H").id = "X"
    (tmp_path / "experiment.yaml").write_text(definition.model_dump_json(), encoding="utf-8")
    return tmp_path


def test_analyze_displays_no_requested_effort_for_unplanned_condition(changed_api_study):
    result = CliRunner().invoke(
        app, ["analyze", "-s", str(changed_api_study)], env={"COLUMNS": "240", "NO_COLOR": "1"}
    )
    assert result.exit_code == 0, result.output
    assert ["X", "—", "0/0"] in [row[:3] for row in _table_rows(result.output)]


def test_blocked_api_dashboard_preserves_registered_effort_label(monkeypatch, changed_api_study):
    from .test_dashboard import _app, _goto

    page = _app(monkeypatch, changed_api_study)
    progress = next(t.value for t in page.dataframe if "planned" in t.value).set_index("condition")
    assert list(progress.index) == ["L", "M", "H"]
    assert progress.loc["L", "default"] == "reasoning.effort = low"
    assert progress.loc["H", "planned"] == 18
    assert list(progress["included + protocol exclusions"]) == [0, 1, 0]

    _goto(page, "Run plan & recording")

    assert any("API collection is blocked" in message.value for message in page.error)
    runs = page.dataframe[-1].value.set_index("run")
    assert runs.loc["L:T1:r1", "default"] == "reasoning.effort = low"
    assert runs.loc["L:T1:r1", "status"] == "invalid record"
    assert runs.loc["L:T2:r1", "status"] == "unrecorded"

    _goto(page, "Condition comparison")
    api = next(t.value for t in page.dataframe if "effort sent" in t.value).set_index("condition")
    assert api.loc["X", "effort sent"] == "—"
