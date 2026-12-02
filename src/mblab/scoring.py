"""Evaluation engine: deterministic scoring with pre-registered rules.

Automatic methods (``exact_match``, ``regex``, ``numeric``) read an answer out of
the response and compare it with the rule in the experiment definition. The
``manual`` method uses points from human graders (see :mod:`mblab.grading`).

Outcomes are kept apart on purpose:

* ``scored`` — an answer was found and judged (correct or incorrect).
* ``format_failure`` — no usable answer could be extracted or read (no answer
  line, no number, two different dates, a name missing from a sequence). Counted
  as incorrect in accuracy, but reported separately, because a formatting habit is
  not the same thing as a wrong answer.
* ``pending_manual`` — a manually graded task without a grade yet. Excluded.
* ``not_scorable`` — the client returned an error, a refusal, or an incomplete
  response. Excluded from accuracy, counted as a failure in task success rate.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from typing import Literal

from mblab.csvcells import sheet_text
from mblab.formatting import rubric_points
from mblab.schema import (
    DateScoring,
    ExactMatchScoring,
    ManualGrade,
    ManualScoring,
    NumericScoring,
    RegexScoring,
    RunRecord,
    SequenceScoring,
    Task,
)

ScoreStatus = Literal["scored", "format_failure", "pending_manual", "not_scorable"]
ScoreSource = Literal["automatic", "manual", "none"]

_EDGE_MARKDOWN = "*_~`"
_EDGE_PUNCTUATION = " \t\"'“”‘’.,;:!?"
_NUMBER = r"[+−-]?(?:{integer}(?:\.\d*)?|\.\d+)(?:[eE][+−-]?\d+)?"
_NUMBER_RE = re.compile(_NUMBER.format(integer=r"\d+"))
_GROUPED_NUMBER_RE = re.compile(_NUMBER.format(integer=r"(?:\d{1,3}(?:,\d{3}(?!\d))+|\d+)"))
_ISO_DATE_RE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
AUTOMATIC_RULES = (ExactMatchScoring, RegexScoring, NumericScoring, DateScoring, SequenceScoring)


@dataclass(frozen=True)
class ScoreResult:
    status: ScoreStatus
    correct: bool | None
    score: float | None
    extracted_answer: str | None
    detail: str
    source: ScoreSource
    n_graders: int = 0
    grader_disagreement: bool = False
    #: The answer as the rule read it ("265", "2027-02-27", "Ben, Cho, Eun, Dev, Ana"), so
    #: answers that differ only in wording count as one when distinct answers are counted.
    canonical: str | None = None


def _answer_line_re(label: str) -> re.Pattern[str]:
    return re.compile(
        rf"^[ \t>*_#`~-]*{re.escape(label)}[ \t*_`~]*[:：](?P<value>.*)$",
        re.IGNORECASE | re.MULTILINE,
    )


def strip_markdown_edges(text: str) -> str:
    return text.strip(" \t\r\n" + _EDGE_MARKDOWN)


def extract_answer(response_text: str, mode: str, label: str = "ANSWER") -> tuple[str | None, str]:
    """Return ``(answer, detail)``. ``answer`` is ``None`` when nothing usable was found."""
    if mode == "full_response":
        text = response_text.strip()
        return (text or None), "full response"
    if mode == "last_line":
        lines = [ln for ln in response_text.splitlines() if ln.strip()]
        if not lines:
            return None, "empty response"
        value = strip_markdown_edges(lines[-1])
        if not value:
            return None, "last line contains only Markdown decoration"
        return value, "last non-empty line"

    response_text = response_text.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_answer_line_re(label).finditer(response_text))
    if not matches:
        return None, f"no '{label}:' line found"
    last = matches[-1]
    value = strip_markdown_edges(last.group("value"))
    if not value:
        # "ANSWER:" alone on a line, value on the next non-empty line.
        rest = response_text[last.end() :].splitlines()
        following = [ln for ln in rest if ln.strip()]
        if following:
            value = strip_markdown_edges(following[0])
    if not value:
        return None, f"'{label}:' line is empty"
    detail = f"last of {len(matches)} '{label}:' lines" if len(matches) > 1 else f"'{label}:' line"
    return value, detail


def normalize_text(text: str, steps: Sequence[str]) -> str:
    for step in steps:
        if step == "strip_markdown":
            text = strip_markdown_edges(text)
        elif step == "lowercase":
            text = text.casefold()
        elif step == "collapse_whitespace":
            text = " ".join(text.split())
        elif step == "remove_whitespace":
            text = "".join(text.split())
        elif step == "strip_edge_punctuation":
            text = text.strip(_EDGE_PUNCTUATION)
        else:  # pragma: no cover - guarded by the schema Literal
            raise ValueError(f"unknown normalization step: {step}")
    return text


def parse_single_number(text: str) -> tuple[float | None, str]:
    """Parse exactly one distinct number from ``text`` (thousands separators allowed)."""
    value, detail = parse_single_decimal(text)
    return (float(value) if value is not None else None), detail


def _parse_decimals(text: str) -> list[Decimal] | None:
    """Keep complete numeric tokens exact; an unsupported exponent invalidates the answer."""
    try:
        return [
            Decimal(number.replace(",", "").replace("−", "-"))
            for number in _GROUPED_NUMBER_RE.findall(text)
        ]
    except InvalidOperation:
        return None


def _parse_list_decimals(text: str, count: int) -> list[Decimal] | None:
    """Keep a matching grouped list, or read an explicitly delimited tuple."""
    values = _parse_decimals(text)
    if values is None or len(values) == count:
        return values
    number = _NUMBER_RE.pattern
    items = rf"\s*({number}(?:\s*,\s*{number})+)\s*"
    enclosure = re.search(rf"\({items}\)|\[{items}\]", text)
    if enclosure is None:
        return values
    if _NUMBER_RE.search(text, 0, enclosure.start()) or _NUMBER_RE.search(text, enclosure.end()):
        return values
    contents = enclosure.group(1) or enclosure.group(2)
    return _parse_decimals(contents.replace(",", " "))


def parse_single_decimal(text: str) -> tuple[Decimal | None, str]:
    """Read the numeric rule's human formats without rounding exact benchmark counts."""
    parsed = _parse_decimals(text)
    if parsed is None:
        return None, "number outside the supported decimal range"
    values = set(parsed)
    if not values:
        return None, "no number in the answer"
    if len(values) > 1:
        shown = ", ".join(str(value) for value in sorted(values))
        return None, f"more than one number in the answer ({shown})"
    return values.pop(), "one number"


def parse_numbers(text: str) -> list[float]:
    """Every number in ``text``, in order (thousands separators allowed)."""
    return [float(value) for value in (_parse_decimals(text) or [])]


def _numeric_matches(value: Decimal, expected: float, tolerance: float) -> bool:
    """Compare to exact decimal bounds without rounding or expanding the answer."""
    target, margin = Decimal(str(expected)), Decimal(str(tolerance))
    with localcontext() as context:
        context.prec = (
            max(target.adjusted(), margin.adjusted())
            - min(target.as_tuple().exponent, margin.as_tuple().exponent)
            + 2
        )
        return target - margin <= value <= target + margin


def _canonical_number(value: Decimal) -> str:
    """Retain ordinary report spelling only when it preserves the exact value."""
    if not value:
        return "0"
    ordinary = f"{float(value):g}"
    if Decimal(ordinary) == value:
        return ordinary
    sign, digits, exponent = value.as_tuple()
    end = len(digits)
    while digits[end - 1] == 0:
        end -= 1
    return str(Decimal((sign, digits[:end], exponent + len(digits) - end))).lower()


def format_score_number(value: float) -> str:
    """Display a registered or evaluated score value without rounding its digits."""
    return _canonical_number(Decimal(str(value)))


def find_sequence(text: str, items: Sequence[str]) -> tuple[list[str] | None, str]:
    """The items in the order ``text`` names them, or ``None`` if one is missing or repeated."""
    # At each position, consume the longest whole item so "New York" cannot
    # also supply a separate mention of "York".
    longest_first = sorted(items, key=len, reverse=True)
    alternatives = [
        r"(" + r"\s+".join(map(re.escape, item.split())) + r")" for item in longest_first
    ]
    pattern = r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)"
    found: list[str] = []
    for match in re.finditer(pattern, text, re.IGNORECASE):
        assert match.lastindex is not None
        found.append(longest_first[match.lastindex - 1])
    counts = Counter(found)
    problems = [f"{item} named {counts[item]} times" for item in items if counts[item] != 1]
    if problems:
        return None, "; ".join(problems)
    return found, "each item named once"


def _scored(ok: bool, answer: str, why: str, canonical: str) -> ScoreResult:
    return ScoreResult("scored", ok, float(ok), answer, why, "automatic", canonical=canonical)


def _unreadable(answer: str | None, why: str) -> ScoreResult:
    return ScoreResult("format_failure", False, 0.0, answer, why, "automatic")


def score_automatic(task: Task, response_text: str) -> ScoreResult:
    rule = task.scoring
    if not isinstance(rule, AUTOMATIC_RULES):
        raise TypeError(f"task '{task.id}' is not automatically scored")

    answer, detail = extract_answer(response_text, rule.extract, rule.answer_label)
    if answer is None:
        return _unreadable(None, detail)

    if isinstance(rule, ExactMatchScoring):
        got = normalize_text(answer, rule.normalize)
        accepted = {normalize_text(a, rule.normalize) for a in rule.accepted}
        ok = got in accepted
        why = "matches an accepted answer" if ok else "does not match any accepted answer"
        return _scored(ok, answer, why, got)

    if isinstance(rule, RegexScoring):
        flags = re.IGNORECASE if rule.ignore_case else 0
        ok = re.search(rule.pattern, answer, flags) is not None
        why = "matches the pattern" if ok else "does not match the pattern"
        # Arbitrary patterns can distinguish case and whitespace, even with inline flags.
        return _scored(ok, answer, why, answer)

    if isinstance(rule, DateScoring):
        dates = sorted(set(_ISO_DATE_RE.findall(answer)))
        if not dates:
            return _unreadable(answer, "no YYYY-MM-DD date in the answer")
        if len(dates) > 1:
            return _unreadable(answer, f"more than one date in the answer ({', '.join(dates)})")
        expected = rule.expected.isoformat()
        why = f"read {dates[0]}; expected {expected}"
        return _scored(dates[0] == expected, answer, why, dates[0])

    if isinstance(rule, SequenceScoring):
        order, why = find_sequence(answer, rule.expected)
        if order is None:
            return _unreadable(answer, why)
        got = ", ".join(order)
        ok = [i.casefold() for i in order] == [i.casefold() for i in rule.expected]
        return _scored(ok, answer, f"read {got}; expected {', '.join(rule.expected)}", got)

    tolerance = format_score_number(rule.abs_tolerance)
    if isinstance(rule.expected, list):
        values = _parse_list_decimals(answer, len(rule.expected))
        if values is None:
            return _unreadable(answer, "number outside the supported decimal range")
        if len(values) != len(rule.expected):
            return _unreadable(
                answer, f"expected {len(rule.expected)} numbers, found {len(values)}"
            )
        ok = all(
            _numeric_matches(v, e, rule.abs_tolerance)
            for v, e in zip(values, rule.expected, strict=True)
        )
        got = ", ".join(_canonical_number(v) for v in values)
        expected = ", ".join(format_score_number(e) for e in rule.expected)
        return _scored(ok, answer, f"read {got}; expected {expected} ± {tolerance}", got)

    value, parse_detail = parse_single_decimal(answer)
    if value is None:
        return _unreadable(answer, parse_detail)
    ok = _numeric_matches(value, rule.expected, rule.abs_tolerance)
    got = _canonical_number(value)
    expected = format_score_number(rule.expected)
    why = f"parsed {got}; expected {expected} ± {tolerance}"
    return _scored(ok, answer, why, got)


def grading_material(task: Task, rule: ManualScoring, record: RunRecord) -> dict[str, str]:
    """The complete material shown on a blind sheet and checked on import."""
    return {
        "task_id": task.id,
        "task_title": task.title,
        "rubric": rule.rubric,
        "max_points": rubric_points(rule.max_points),
        "pass_threshold": rubric_points(rule.pass_threshold),
        "prompt_text": record.prompt_text,
        "response_text": record.response_text or "",
    }


def grading_material_sha256(task: Task, rule: ManualScoring, record: RunRecord) -> str:
    """Bind points to the verified sheet contents, allowing spreadsheet line endings."""
    material = {
        key: sheet_text(value) for key, value in grading_material(task, rule, record).items()
    }
    payload = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def usable_manual_grades(
    run_id: str,
    rule: ManualScoring,
    grades: Sequence[ManualGrade],
    *,
    material_sha256: str | None = None,
) -> list[ManualGrade]:
    """Keep unique, matching-scale grades whose verified material still matches."""
    copies = Counter((grade.run_id, grade.grader_id) for grade in grades)
    return [
        grade
        for grade in grades
        if grade.run_id == run_id
        and copies[(grade.run_id, grade.grader_id)] == 1
        and grade.max_points == rule.max_points
        and (grade.material_sha256 is None or grade.material_sha256 == material_sha256)
    ]


def current_manual_grades(
    task: Task, rule: ManualScoring, record: RunRecord, grades: Sequence[ManualGrade]
) -> list[ManualGrade]:
    """Verify material only when a saved grade for this response carries a digest."""
    has_stamp = any(
        grade.run_id == record.run_id and grade.material_sha256 is not None for grade in grades
    )
    digest = grading_material_sha256(task, rule, record) if has_stamp else None
    return usable_manual_grades(record.run_id, rule, grades, material_sha256=digest)


def score_record(task: Task, record: RunRecord, grades: Sequence[ManualGrade] = ()) -> ScoreResult:
    if record.response_status != "completed":
        return ScoreResult(
            "not_scorable", None, None, None, f"response_status={record.response_status}", "none"
        )
    if task.scoring.method != "manual":
        return score_automatic(task, record.response_text)

    rule = task.scoring
    usable = current_manual_grades(task, rule, record, grades)
    if not usable:
        return ScoreResult("pending_manual", None, None, None, "awaiting manual grade", "none")
    mean_points = sum(Fraction(str(g.points)) for g in usable) / len(usable)
    threshold = Fraction(str(rule.pass_threshold))
    rounded_mean = float(mean_points)
    exact_detail = ""
    if rounded_mean == rule.pass_threshold and mean_points != threshold:
        relation = "below" if mean_points < threshold else "above"
        exact_detail = f" (exact mean {relation} the pass threshold)"
    disagreement = len({g.points for g in usable}) > 1
    return ScoreResult(
        status="scored",
        correct=mean_points >= threshold,
        score=float(mean_points / Fraction(str(rule.max_points))),
        extracted_answer=None,
        detail=(
            f"mean {format_score_number(rounded_mean)}/{format_score_number(rule.max_points)} "
            f"from {len(usable)} grade(s){exact_detail}"
        ),
        source="manual",
        n_graders=len(usable),
        grader_disagreement=disagreement,
    )


def _as_response(task: Task, answer: str) -> str:
    rule = task.scoring
    return f"{rule.answer_label}: {answer}" if rule.extract == "answer_line" else answer


def check_reference_answer(task: Task) -> str | None:
    """An error message if the reference answer or an answer example breaks the rule.

    The reference answer and every ``answer_examples.correct`` entry must score correct,
    every ``incorrect`` entry must be read and scored wrong, and every ``unreadable``
    entry must be a format failure.
    """
    rule = task.scoring
    if rule.method == "manual" or task.reference_answer is None:
        return None
    examples = task.answer_examples
    expectations = [(task.reference_answer, "correct", "reference_answer")]
    if examples is not None:
        expectations += [(a, "correct", "correct example") for a in examples.correct]
        expectations += [(a, "incorrect", "incorrect example") for a in examples.incorrect]
        expectations += [(a, "unreadable", "unreadable example") for a in examples.unreadable]
    for answer, wanted, what in expectations:
        result = score_automatic(task, _as_response(task, answer))
        got = (
            "unreadable"
            if result.status == "format_failure"
            else ("correct" if result.correct else "incorrect")
        )
        if got != wanted:
            return (
                f"{what} {answer!r} is not scored {wanted} by its own rule "
                f"(it is {got}: {result.detail})"
            )
    return None
