"""Calendar fields use a date even when a timestamp could resolve to midnight."""

import json
from datetime import date

import pytest
from pydantic import ValidationError

from mblab.benchmark import BENCHMARK_FILE, parse_benchmark
from mblab.study import StudyError, parse_definition, template_text
from mblab.task_pack import parse_task_pack

from .test_benchmark import BENCH


def _with_fact(source: str, token: str) -> str:
    return source.replace(
        "documented_facts: []",
        "documented_facts:\n"
        "  - statement: Example statement\n"
        "    source_url: https://example.test/doc\n"
        f"    accessed_on: {token}",
    )


@pytest.mark.parametrize("token", ["0", '"1735689600"', "2025-01-01T00:00:00Z"])
def test_access_date_rejects_instants_in_studies_and_benchmarks(token):
    with pytest.raises(StudyError, match="accessed_on"):
        parse_definition(_with_fact(template_text(), token))
    source = (BENCH / BENCHMARK_FILE).read_text(encoding="utf-8")
    with pytest.raises(StudyError, match="accessed_on"):
        parse_benchmark(_with_fact(source, token))


@pytest.mark.parametrize("token", ["2024-02-29", '"2024-02-29"'])
def test_access_date_accepts_quoted_and_unquoted_yaml_dates(token):
    definition = parse_definition(_with_fact(template_text(), token))
    fact = definition.documented_facts[0]
    assert fact.accessed_on == date(2024, 2, 29)
    assert fact.model_dump(mode="json")["accessed_on"] == "2024-02-29"


@pytest.mark.parametrize("value", [1803686400, "1803686400", "2027-02-27T00:00:00Z"])
def test_date_scoring_rejects_midnight_instants_in_definitions_and_packs(definition, value):
    # Each value points to the actual T2 target, so reference validation alone cannot catch it.
    source = template_text().replace("expected: 2027-02-27", f"expected: {json.dumps(value)}")
    with pytest.raises(StudyError, match="expected"):
        parse_definition(source)
    task = definition.task("T2").model_dump(mode="json")
    task["scoring"]["expected"] = value
    with pytest.raises(ValidationError, match="expected"):
        parse_task_pack(json.dumps({"schema_version": 1, "tasks": [task]}))
