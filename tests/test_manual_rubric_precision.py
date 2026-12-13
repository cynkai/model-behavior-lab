from __future__ import annotations

import json

import pytest
import yaml

from mblab.study import StudyError, parse_definition, template_text
from mblab.task_pack import load_task_pack, parse_task_pack


def _definition(rule: str) -> str:
    data = yaml.safe_load(template_text())
    data["tasks"] = [{"id": "T1", "title": "Task", "prompt": "Explain", "scoring": "RULE"}]
    return yaml.safe_dump(data).replace("scoring: RULE", "scoring: " + rule)


@pytest.mark.parametrize("field", ["pass_threshold", "max_points"])
@pytest.mark.parametrize("value", ["1.0000000000000001", '"1.0000000000000001"', "true"])
def test_rubric_requires_exact_manual_scores(tmp_path, field, value):
    rule = {"method": "manual", "rubric": "Check", "max_points": 2, "pass_threshold": 1}
    rule[field] = "VALUE"
    raw = json.dumps(rule).replace('"VALUE"', value)
    with pytest.raises(StudyError, match=field):
        parse_definition(_definition(raw))
    pack = tmp_path / "pack.json"
    pack.write_text(
        '{"schema_version":1,"tasks":[{"id":"T1","title":"Task","prompt":"Explain","scoring":'
        + raw
        + "}]}"
    )
    with pytest.raises(StudyError, match=field):
        load_task_pack(pack)


@pytest.mark.parametrize(
    "text",
    [
        "{method: manual, rubric: Check, max_points: 2, pass_threshold: yes}",
        "{method: manual, rubric: Check, max_points: 9007199254740993, pass_threshold: 1}",
        "{method: manual, rubric: Check, max_points: &x 1.0000000000000001, pass_threshold: *x}",
        "{<<: &defaults {pass_threshold: 1.0000000000000001}, method: manual, rubric: Check, max_points: 2}",
    ],
)
def test_manual_yaml_checks_resolved_aliases_and_merges(text):
    with pytest.raises(StudyError, match=r"pass_threshold|max_points"):
        parse_definition(_definition(text))


def test_explicit_override_keeps_exact_rubric_and_hash():
    merged = (
        "{<<: {pass_threshold: 1.0000000000000001}, method: manual, rubric: Check, "
        "max_points: &x 2.000, pass_threshold: *x}"
    )
    plain = '{method: manual, rubric: Check, max_points: 2, pass_threshold: "20e-1"}'
    assert (
        parse_definition(_definition(merged)).sha256()
        == parse_definition(_definition(plain)).sha256()
    )


def test_yaml_base_60_grade_keeps_the_fraction():
    rule = "{method: manual, rubric: Check, max_points: 63, pass_threshold: 1:02.5}"
    assert parse_definition(_definition(rule)).task("T1").scoring.pass_threshold == 62.5
    with pytest.raises(StudyError, match="pass_threshold"):
        parse_definition(_definition(rule.replace("1:02.5", "1:02.50000000000000001")))


def test_pack_keeps_equivalent_spellings_and_non_grade_number_handling():
    pack = parse_task_pack(
        '{"schema_version":1,"tasks":['
        '{"id":"M","title":"Task","prompt":"Explain",'
        '"scoring":{"pass_threshold":1.80,"max_points":2e0,"method":"manual","rubric":"Check"}},'
        '{"id":"N","title":"Task","prompt":"Count",'
        '"scoring":{"method":"numeric","expected":[1.0000000000000001,1e-400]}}]}'
    )
    assert pack.tasks[0].scoring.pass_threshold == 1.8
    assert pack.tasks[1].scoring.expected == [1.0, 0.0]
