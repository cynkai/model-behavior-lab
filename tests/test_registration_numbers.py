"""Definition, saved plan and CLI must agree on exact registration settings."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from mblab.benchmark import RUNS_FILE, BenchmarkRun
from mblab.cli import app
from mblab.plan import generate_plan
from mblab.schema import RunRecord
from mblab.study import StudyError, load_plan, parse_definition, read_jsonl, template_text

from .conftest import make_record
from .test_benchmark import BENCH


@pytest.mark.parametrize(
    "field,value",
    [
        ("confidence", "0.99500000000000001"),
        ("confidence", '"0.95000000000000001"'),
        ("equivalence_fraction", "0.50000000000000001"),
        ("min_n", "5.00000000000000001"),
        ("repetitions", "3.0000000000000001"),
        ("seed", "20261119.0000000001"),
        ("max_output_tokens", "32000.0000000000001"),
        ("repetitions", "true"),
        ("max_output_tokens", "true"),
        ("seed", "false"),
    ],
)
def test_definition_rejects_lossy_registration_fields(tmp_path, field, value):
    text = template_text("openai-reasoning-effort")
    original = next(line for line in text.splitlines() if line.strip().startswith(field + ":"))
    text = text.replace(original, original.split(":")[0] + ": " + value)
    (tmp_path / "experiment.yaml").write_text(text, encoding="utf-8")
    result = CliRunner().invoke(app, ["plan", "-s", str(tmp_path)])
    assert result.exit_code == 2 and field in result.output
    assert not (tmp_path / "plan.json").exists()


def test_only_the_effective_analysis_settings_are_checked():
    original = template_text()
    merged = original.replace("analysis:\n", "analysis:\n  <<: {confidence: 0.95000000000000001}\n")
    assert parse_definition(merged).sha256() == parse_definition(original).sha256()
    with pytest.raises(StudyError, match="confidence"):
        parse_definition(merged.replace("  confidence: 0.95", "  # confidence: 0.95"))


@pytest.mark.parametrize(
    "path",
    [
        ("analysis", "confidence"),
        ("analysis", "equivalence_fraction"),
        ("analysis", "min_n"),
        ("repetitions",),
        ("randomization", "seed"),
        ("api", "max_output_tokens"),
    ],
)
def test_rounded_plan_values_cannot_match_original_hash(tmp_path, path):
    definition = parse_definition(template_text("openai-reasoning-effort"))
    plan = generate_plan(definition)
    data = plan.model_dump(mode="json")
    section = data["definition_snapshot"]
    for name in path[:-1]:
        section = section[name]
    original = str(section[path[-1]])
    section[path[-1]] = "TOKEN"
    target = tmp_path / "plan.json"
    text = json.dumps(data)
    equivalent = original + ("0" if "." in original else ".0")
    target.write_text(text.replace('"TOKEN"', equivalent + "0" * 20 + "1"))
    with pytest.raises(StudyError, match=path[-1]):
        load_plan(target)
    target.write_text(text.replace('"TOKEN"', equivalent))
    assert load_plan(target) == plan


@pytest.mark.parametrize("command,option", [("analyze", "--json"), ("report", "--out")])
@pytest.mark.parametrize("value", ["0.99500000000000001", "0.95000000000000001", "nan", "0.79"])
def test_bad_confidence_never_publishes_an_artifact(study_dir, command, option, value):
    output = study_dir / "artifact"
    result = CliRunner().invoke(
        app, [command, "-s", str(study_dir), "--confidence", value, option, str(output)]
    )
    assert result.exit_code == 2 and "confidence" in result.output
    assert not output.exists()


@pytest.mark.parametrize("value", ["0.9500", "95e-2", "0.8", "0.995"])
def test_equivalent_confidence_and_boundaries_are_accepted(study_dir, value):
    output = study_dir / "analysis.json"
    result = CliRunner().invoke(
        app, ["analyze", "-s", str(study_dir), "--confidence", value, "--json", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_bytes())["settings"]["confidence"] == float(value)


@pytest.mark.parametrize("field", ["seed", "sequence", "block", "repetition"])
def test_plan_identifiers_preserve_whole_numbers(tmp_path, plan, field):
    path = tmp_path / "plan.json"
    data = plan.model_dump(mode="json")
    section = data if field == "seed" else data["runs"][0]
    number = str(section[field])
    section[field] = "TOKEN"
    text = json.dumps(data)
    for invalid in ("true", number + ".00000000000000001"):
        path.write_text(text.replace('"TOKEN"', invalid))
        with pytest.raises(StudyError, match=field):
            load_plan(path)
    for valid in (number + ".0", json.dumps(number)):
        path.write_text(text.replace('"TOKEN"', valid))
        assert load_plan(path) == plan


@pytest.mark.parametrize(
    "model,field",
    [(RunRecord, "repetition"), (BenchmarkRun, "repetition"), (BenchmarkRun, "run_order")],
)
def test_stored_ordinals_reject_rounding_and_keep_readable_rows(
    tmp_path, definition, plan, model, field
):
    if model is RunRecord:
        data = make_record(definition, plan, plan.runs[0].run_id).model_dump(mode="json")
    else:
        data = json.loads((BENCH / RUNS_FILE).read_bytes().splitlines()[0])
    data[field] = "TOKEN"
    text = json.dumps(data)
    path = tmp_path / "rows.jsonl"
    tokens = ("true", "1.00000000000000001", "1", "1.0", '"1"')
    path.write_text("".join(text.replace('"TOKEN"', token) + "\n" for token in tokens))
    rows, errors = read_jsonl(path, model)
    assert [err.line for err in errors] == [1, 2]
    assert all(field in err.message for err in errors)
    assert [getattr(row, field) for row in rows] == [1, 1, 1]


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("token", ["true", "1.00000000000000001"])
def test_import_rejects_changed_repetition(study_dir, definition, plan, suffix, token):
    record = make_record(definition, plan, plan.runs[0].run_id).model_dump(mode="json")
    record["repetition"] = "TOKEN"
    path = study_dir / f"input.{suffix}"
    path.write_text(json.dumps([record] if suffix == "json" else record).replace('"TOKEN"', token))
    result = CliRunner().invoke(app, ["import", str(path), "-s", str(study_dir), "--dry-run"])
    assert result.exit_code != 0 and "repetition" in result.output
    assert not (study_dir / "records.jsonl").exists()


@pytest.mark.parametrize("version", ["true", "1.0", "1.0000000000000001"])
def test_file_versions_require_actual_integers(tmp_path, plan, version):
    with pytest.raises(StudyError, match="schema_version"):
        parse_definition(template_text().replace("schema_version: 1", "schema_version: " + version))
    path = tmp_path / "plan.json"
    path.write_text(
        plan.model_dump_json().replace('"schema_version":1', '"schema_version":' + version, 1)
    )
    with pytest.raises(StudyError, match="schema_version"):
        load_plan(path)
