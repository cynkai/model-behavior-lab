from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mblab.scoring import score_automatic
from mblab.study import StudyError, parse_definition, template_text
from mblab.task_pack import load_task_pack, parse_task_pack


def _definition(rule: str, answer: str = "1") -> str:
    data = yaml.safe_load(template_text())
    data["tasks"] = [
        {
            "id": "N",
            "title": "Task",
            "prompt": "Count",
            "reference_answer": answer,
            "scoring": "RULE",
        }
    ]
    return yaml.safe_dump(data).replace("scoring: RULE", "scoring: " + rule)


def _pack(rule: str) -> str:
    return (
        '{"schema_version":1,"tasks":[{"id":"N","title":"Task","prompt":"Count","scoring":'
        + rule
        + "}]}"
    )


@pytest.mark.parametrize(
    "field,value,answer",
    [
        ("expected", "1.0000000000000001", "1"),
        ("expected", '"1.0000000000000001"', "1"),
        ("expected", "9007199254740993", "9007199254740992"),
        ("expected", "true", "1"),
        ("expected", "[1.0000000000000001,1e-400]", "1, 0"),
        ("expected", "[1,1e-400]", "1, 0"),
        ("expected", "[1,false]", "1, 0"),
        ("expected", '[1,"2.0000000000000001"]', "1, 2"),
        ("abs_tolerance", "0.099999999999999999", "1"),
        ("abs_tolerance", '"0.099999999999999999"', "1"),
        ("abs_tolerance", "true", "1"),
        ("abs_tolerance", "1e-400", "1"),
    ],
)
def test_numeric_rules_reject_lossy_sources(
    tmp_path: Path, field: str, value: str, answer: str
) -> None:
    expected = '"expected":1,' if field == "abs_tolerance" else ""
    rule = "{" + expected + f'"{field}":{value},"method":"numeric"' + "}"
    with pytest.raises(StudyError, match=field):
        parse_definition(_definition(rule, answer))
    path = tmp_path / "tasks.json"
    path.write_text(_pack(rule))
    with pytest.raises(StudyError, match=field):
        load_task_pack(path)


@pytest.mark.parametrize(
    "rule",
    [
        "{method: numeric, expected: [&x 1.0000000000000001, *x]}",
        "{method: numeric, <<: {expected: [1, 1.0000000000000001]}}",
        "{method: numeric, expected: [1, 1], <<: {abs_tolerance: 0.099999999999999999}}",
    ],
)
def test_yaml_checks_effective_list_elements_and_tolerance(rule: str) -> None:
    with pytest.raises(StudyError, match=r"expected|abs_tolerance"):
        parse_definition(_definition(rule, "1, 1"))


def test_equivalent_numeric_rules_keep_hash_and_score_exact_boundaries() -> None:
    merged = (
        "{method: numeric, <<: {expected: [1.0000000000000001, 1], abs_tolerance: 1.0000000000000001}, "
        "expected: [-1:02.5, 2.000], abs_tolerance: 0.1000}"
    )
    plain = '{"expected":[-62.5,2e0],"abs_tolerance":1e-1,"method":"numeric"}'
    definition = parse_definition(_definition(merged, "-62.5, 2"))
    assert definition.sha256() == parse_definition(_definition(plain, "-62.5, 2")).sha256()
    task = definition.task("N")
    assert task.scoring == parse_task_pack(_pack(plain)).tasks[0].scoring
    assert score_automatic(task, "ANSWER: -62.4, 2.1").correct
    assert not score_automatic(task, "ANSWER: -62.4, 2.10000000000000001").correct
