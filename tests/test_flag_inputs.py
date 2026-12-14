"""Decimal numbers must not turn into true or false during input decoding."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from mblab.benchmark import RUNS_FILE, BenchmarkRun
from mblab.exchange import import_file
from mblab.schema import ManualGrade, RegexScoring, RunRecord
from mblab.study import Study, StudyError, parse_definition, read_jsonl, template_text

from .conftest import FIXED_NOW, make_record
from .test_benchmark import BENCH


@pytest.mark.parametrize("token", ["1.0000000000000001", "1.0e-400"])
@pytest.mark.parametrize("flag", ["demo", "pilot", "per_run"])
def test_decimal_flags_in_definition_are_not_silently_coerced(flag, token):
    text = template_text()
    if flag == "per_run":
        text = text.replace("    per_run: true", "    per_run: " + token, 1)
    else:
        text += f"\n{flag}: {token}\n"
    with pytest.raises(StudyError, match=flag):
        parse_definition(text)


def test_regex_case_flag_does_not_accept_a_rounded_number():
    with pytest.raises(ValidationError, match="ignore_case"):
        RegexScoring.model_validate_json(
            '{"method":"regex","pattern":"example","ignore_case":1e-400}'
        )


@pytest.mark.parametrize("kind", ["record", "grade", "benchmark"])
def test_saved_flags_and_imports_reject_decimal_evidence(study_dir, definition, plan, kind):
    if kind == "record":
        model, field = RunRecord, "new_conversation"
        data = make_record(definition, plan, plan.runs[0].run_id).model_dump(mode="json")
    elif kind == "grade":
        model, field = ManualGrade, "blind"
        data = ManualGrade(
            run_id="example", points=1, max_points=2, grader_id="g", blind=True, graded_at=FIXED_NOW
        ).model_dump(mode="json")
    else:
        model, field = BenchmarkRun, "new_conversation"
        data = json.loads((BENCH / RUNS_FILE).read_bytes().splitlines()[0])
    data[field] = "TOKEN"
    tokens = ("1e-400", "1.0000000000000001", "true", "false", "1", "0", '"yes"', '"no"')
    lines = [json.dumps(data).replace('"TOKEN"', token) for token in tokens]
    path = study_dir / "input.jsonl"
    path.write_text("\n".join(lines))
    rows, errors = read_jsonl(path, model)
    assert [error.line for error in errors] == [1, 2]
    assert all(field in error.message for error in errors)
    assert [getattr(row, field) for row in rows] == [True, False] * 3
    if kind == "record":
        for suffix in ("jsonl", "json"):
            source = path.with_suffix("." + suffix)
            if suffix == "json":
                source.write_text("[" + ",".join(lines) + "]")
            result = import_file(Study.load(study_dir), source)
            assert len(result.errors) == 2 and all(field in err for err in result.errors)
            assert len(result.records) == 6
