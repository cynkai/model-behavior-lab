from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mblab.cli import app
from mblab.definition_yaml import parse_yaml_mapping
from mblab.pilot import create_pilot_study
from mblab.study import DEFINITION_FILE, PLAN_FILE, StudyError, parse_definition, template_text


@pytest.mark.parametrize("command", ["plan", "pilot"])
def test_registration_rejects_duplicate_fields_before_writing(tmp_path: Path, command: str) -> None:
    root = tmp_path / "study"
    root.mkdir()
    original = template_text()
    text = original.replace("repetitions: 3\n", "repetitions: 1\nrepetitions: 3\n")
    (root / DEFINITION_FILE).write_text(text, encoding="utf-8")
    line = text.splitlines().index("repetitions: 3") + 1

    result = CliRunner().invoke(app, [command, "-s", str(root)])

    assert result.exit_code == 2
    assert f"duplicate YAML mapping key at line {line}, column 1" in result.output
    assert not (root / PLAN_FILE).exists()
    assert not (tmp_path / "study-pilot").exists()


def test_benchmark_rejects_conflicting_nested_labels(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[1] / "benchmarks/benchmark-001-constraint-reasoning"
    text = (path / "benchmark.yaml").read_text(encoding="utf-8")
    text = text.replace(
        "    label: Instant\n", "    label: PRIVATE-FIRST\n    label: PRIVATE-LAST\n"
    )
    (tmp_path / "benchmark.yaml").write_text(text, encoding="utf-8")

    result = CliRunner().invoke(app, ["benchmark", "show", str(tmp_path)])

    assert result.exit_code == 2
    assert "duplicate YAML mapping key" in result.output
    assert "PRIVATE-" not in result.output


@pytest.mark.parametrize(
    ("text", "location"),
    [
        ("items: [{id: A, 'id': B}]", "line 1, column 17"),
        ("key: &name field\nmapping:\n  field: 1\n  *name: 2\n", "line 4, column 3"),
        ("mapping: {<<: {id: A, id: B}}", "line 1, column 23"),
        ("mapping:\n  <<: {id: A}\n  <<: {id: B}\n", "line 3, column 3"),
    ],
)
def test_duplicate_yaml_keys_are_reported_at_their_occurrence(text: str, location: str) -> None:
    with pytest.raises(StudyError, match=f"duplicate YAML mapping key at {location}"):
        parse_yaml_mapping(text, "fixture.yaml")


@pytest.mark.parametrize("tag", ["!!int", "!!bool", "!!timestamp"])
def test_invalid_typed_yaml_scalar_reports_location_without_contents(tag: str) -> None:
    with pytest.raises(StudyError, match="line 1, column 8") as caught:
        parse_definition(f"title: {tag} PRIVATE-CONTENT")

    assert "private-content" not in str(caught.value).lower()


@pytest.mark.parametrize("benchmark", [False, True])
def test_cli_rejects_invalid_utf8_definition(tmp_path: Path, benchmark: bool) -> None:
    path = tmp_path / ("benchmark.yaml" if benchmark else DEFINITION_FILE)
    path.write_bytes(b"title: PRIVATE\xff")
    args = ["benchmark", "show"] if benchmark else ["plan", "-s"]
    result = CliRunner().invoke(app, [*args, str(tmp_path)])

    assert result.exit_code == 2
    assert "UTF-8" in result.output and "PRIVATE" not in result.output


def test_valid_anchor_merge_and_local_override_keep_definition_hash() -> None:
    original = template_text()
    text = original.replace(
        "randomization:\n",
        "randomization:\n  <<: [ &base {seed: 1}, {seed: 2, strategy: complete} ]\n",
    )

    assert parse_definition(text).sha256() == parse_definition(original).sha256()
    assert parse_yaml_mapping("a: &base {x: 1}\nb: {<<: *base, x: 2}\nc: *base", "input") == {
        "a": {"x": 1},
        "b": {"x": 2},
        "c": {"x": 1},
    }


def test_pilot_derives_fields_from_the_single_validated_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = tmp_path / "study"
    main.mkdir()
    first = template_text("openai-reasoning-effort")
    source = main / DEFINITION_FILE
    source.write_text(first, encoding="utf-8")
    read_text = Path.read_text
    changed = yaml.safe_load(first)
    changed["conditions"][0]["label"] = "Updated after the first read"

    def read_and_edit(path, *args, **kwargs):
        text = read_text(path, *args, **kwargs)
        if path == source:
            path.write_text(yaml.safe_dump(changed), encoding="utf-8")
        return text

    monkeypatch.setattr(Path, "read_text", read_and_edit)
    pilot, root = create_pilot_study(main)

    pilot_source = yaml.safe_load((root / DEFINITION_FILE).read_text(encoding="utf-8"))
    assert pilot.definition.tasks == parse_definition(first).tasks
    assert pilot_source["conditions"] == yaml.safe_load(first)["conditions"]
