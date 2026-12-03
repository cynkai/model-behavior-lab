from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from mblab.analysis import analyze
from mblab.plan import generate_plan
from mblab.schema import ExecutionMethod
from mblab.study import Study, parse_definition, template_text
from mblab.validate import validate_study

from .conftest import FIXED_NOW, make_record


@pytest.mark.parametrize(
    "method,versions,unknown_count,changed",
    [
        ("manual_ui", ["1.0", "unknown", " "], 2, False),
        ("manual_ui", ["unknown", " UnKnOwN ", "\t"], 3, False),
        ("manual_ui", ["1.0", " 1.0 ", "1.0"], 0, False),
        ("manual_ui", ["1.0", "1.1", "unknown"], 1, True),
        ("manual_ui", ["v1", "V1", "unknown"], 1, True),
        ("official_api", ["openai-python 2.0", "openai-python unknown", " "], 2, False),
        ("official_api", ["unknown", " OPENAI-PYTHON UNKNOWN ", "\t"], 3, False),
        ("official_api", ["openai-python 2.0", "openai-python 2.1", "unknown"], 1, True),
        ("official_api", ["openai-python 2.0", " openai-python 2.0 ", "unknown"], 1, True),
    ],
)
def test_version_warnings_and_limitations_use_observed_labels(
    tmp_path: Path,
    method: ExecutionMethod,
    versions: list[str],
    unknown_count: int,
    changed: bool,
) -> None:
    # Given recorded labels with unknown values or equivalent manual labels.
    template = (
        "openai-reasoning-effort"
        if method == "official_api"
        else "chatgpt-model-selection-override"
    )
    definition = parse_definition(template_text(template))
    plan = generate_plan(definition, now=FIXED_NOW)
    records = [
        make_record(
            definition,
            plan,
            run.run_id,
            client_version=version,
            latency_method="not_measured",
            latency_seconds=None,
            confounders={},
        )
        for run, version in zip(plan.runs, versions, strict=False)
    ]
    study = Study(tmp_path, definition, plan, records, [])

    # When validating and analyzing the same stored observations.
    validation = validate_study(study)
    analysis = analyze(study)

    # Then only distinct observed versions imply a change; missing labels remain visible.
    warnings = Counter(issue.code for issue in validation.warnings)
    assert warnings["unknown_client_version"] == unknown_count
    assert bool(warnings["client_version_changed"]) is changed
    version_limitations = [
        limitation
        for limitation in analysis.limitations
        if "client version changed" in limitation.text
    ]
    assert bool(version_limitations) is changed
    assert [record.client_version for record in study.records] == versions
    assert set(analysis.results["client_version"]) == set(versions)
    if changed:
        messages = [
            issue.message for issue in validation.warnings if issue.code == "client_version_changed"
        ]
        assert "unknown" not in " ".join(messages).lower()
        assert "unknown" not in version_limitations[0].text.lower()
