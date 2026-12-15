"""Cost estimates use the attempt ledger loaded alongside the records."""

import json

import pytest

from mblab.costs import estimate_costs
from mblab.rates import RateCard
from mblab.study import UNRECORDED_FILE, Study

from .test_api_evidence_privacy import write_study
from .test_api_response_evidence import study_with_ids


@pytest.mark.parametrize("initially_present", [True, False])
def test_estimate_uses_loaded_attempts_and_only_their_line_errors(tmp_path, initially_present):
    study = study_with_ids(tmp_path, ["recorded"])
    write_study(tmp_path, study, registered=True)
    run_id = study.require_plan().runs[1].run_id
    path = tmp_path / UNRECORDED_FILE
    row = json.dumps({"run_id": run_id}).encode() + b"\n"
    if initially_present:
        path.write_bytes(row + b"bad json\n" + row + b"\xff\n" + row)
    study.grades_path.write_bytes(b"invalid grade\n")
    loaded = Study.load(tmp_path)

    if initially_present:
        path.unlink()
    else:
        path.write_bytes(row + b"bad json\n")
    card = RateCard("a" * 64, {})
    old = estimate_costs(loaded, card)
    fresh = estimate_costs(Study.load(tmp_path), card)

    assert old["total"] == fresh["total"]
    assert old["unrecorded_attempts"] == (3 if initially_present else 0)
    assert old["unreadable_unrecorded_attempts"] == (2 if initially_present else 0)
    assert fresh["unrecorded_attempts"] == (0 if initially_present else 1)
    assert fresh["unreadable_unrecorded_attempts"] == (0 if initially_present else 1)
