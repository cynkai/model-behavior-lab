"""Shared number formatting and wording for the CLI, reports, and dashboard."""

from __future__ import annotations

import math
import string
from decimal import Decimal
from typing import TYPE_CHECKING

from mblab.stats import Interval

if TYPE_CHECKING:
    from mblab.agreement import TaskAgreement

_MARKDOWN_ESCAPES = str.maketrans({c: "\\" + c for c in string.punctuation})


def md_text(value: object) -> str:
    """``value`` as literal text for a Markdown string (Streamlit text, labels, captions).

    Study files and records can come from someone else. Rendered as Markdown, their text
    could add links, images that load from a remote server, headings, or formatting.
    Every ASCII punctuation character is backslash-escaped, which CommonMark always
    reads as the literal character, and line breaks become spaces, so the text shows
    exactly as written and cannot start a new block.
    """
    return " ".join(str(value).split()).translate(_MARKDOWN_ESCAPES)


VERDICT_SHORT = {
    "insufficient_data": "insufficient data",
    "references_not_distinguishable": "references not distinguishable",
    "consistent_with_per_message": "consistent with the per-message selection",
    "consistent_with_default": "consistent with the default selection",
    "between_references": "between the two references",
    "differs_from_both": "differs from both references",
    "inconclusive": "inconclusive",
    "no_difference_detected": "no difference detected",
    "difference_detected": "difference detected",
}
COMPARISON_STATUS = {
    "insufficient_data": "insufficient data",
    "no_clear_difference": "CI includes 0",
    "difference_observed": "CI excludes 0",
}
METRIC_NAMES = {
    "accuracy": "accuracy",
    "success_rate": "task success rate",
    "latency_median": "median response time",
    "reasoning_tokens_median": "median reported reasoning tokens",
}
METRIC_UNITS = {
    "accuracy": "proportion",
    "success_rate": "proportion",
    "latency_median": "seconds",
    "reasoning_tokens_median": "tokens",
}


def _missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def pct(value: float | None, *, decimals: int = 0) -> str:
    """Show extra digits when ordinary rounding would imply none or all."""
    if _missing(value):
        return "—"
    if value == 0:
        return "0%"
    if 0 < value <= 0.005 or 0.995 <= value < 1:
        if value < 0.0001:
            return "<0.01%"
        if value > 0.9999:
            return ">99.99%"
        return f"{100 * value:.2f}".rstrip("0") + "%"
    return f"{100 * value:.{decimals}f}%".replace(".0%", "%")


def counted_rate(correct: int, denominator: int, rate: float | None) -> str:
    return f"{correct}/{denominator} ({pct(rate)})" if denominator else "— (0/0)"


def comparison_interval_note(n_intervals: int) -> str:
    head = "These are descriptions of this sample, not significance tests"
    if n_intervals == 0:
        return head + "; no comparison had enough data for an interval."
    if n_intervals == 1:
        return head + "; even the one interval can exclude 0 by chance."
    return head + f"; with {n_intervals} intervals some can exclude 0 by chance."


def exact_percentage(value: float) -> str:
    """Display a registered fraction as a percentage without rounding its decimal digits."""
    return f"{Decimal(str(value)):%}"


def confidence_label(confidence: float) -> str:
    """Display the confidence setting as a percentage, retaining its decimal precision."""
    return exact_percentage(confidence)


def rubric_points(value: float) -> str:
    """Preserve the threshold or scale shown to a grader, including fractional points."""
    return str(value).removesuffix(".0")


def observed_share(count: int, total: int) -> str:
    return counted_rate(count, total, count / total) if total else "—"


def same_correctness(value: bool | None) -> str:
    if _missing(value):
        return "—"
    return "yes" if value else "no"


REPETITION_NOTE = (
    "Correctness is compared only when at least two responses were scored. "
    "Format failures count as incorrect. The answer share uses only answers read by "
    "an automatic scoring rule. A single readable answer gives 1/1 even if other attempts failed."
)


def agreement_cells(task: TaskAgreement) -> tuple[str, int, int, int, int, str, str]:
    return (
        task.task_id,
        task.eligible_runs,
        task.graded_runs,
        task.multi_rated_runs,
        task.pairs,
        observed_share(task.exact_matches, task.pairs),
        observed_share(task.decision_matches, task.pairs),
    )


def pct_ci(low: float | None, high: float | None) -> str:
    if _missing(low) or _missing(high):
        return "—"
    return f"{pct(low).removesuffix('%')}–{pct(high)}"


def seconds_number(value: float) -> str:
    """Display seconds without rounding a positive measurement to zero."""
    if value == 0:
        return "0.0"
    return f"{value:.4g}" if value < 0.05 else f"{value:.1f}"


def seconds(value: float | None) -> str:
    if _missing(value):
        return "—"
    if value >= 120:
        return f"{value / 60:.1f} min"
    return f"{seconds_number(value)} s"


def _num(value: float, unit: str) -> str:
    """Signed number with a typographic minus: +12, −3.5, 0."""
    if unit == "proportion":
        value *= 100
        text = f"{value:+.0f}"
    elif unit == "tokens":
        text = ("+" if value >= 0 else "-") + tokens(abs(value))
    else:
        text = f"{value:+.1f}"
    if value == 0:
        return text.lstrip("+-")
    if not text.strip("+-0."):
        text = f"{value:+.2g}"
    return text.replace("-", "−")


def signed(value: float, unit: str) -> str:
    suffix = {"proportion": "pp", "tokens": "tokens"}.get(unit, "s")
    return f"{_num(value, unit)} {suffix}"


def interval_text(iv: Interval | None, unit: str) -> str:
    """Difference with its interval, e.g. "−37 pp [−63, −4]"."""
    if iv is None:
        return "—"
    return f"{signed(iv.estimate, unit)} [{_num(iv.low, unit)}, {_num(iv.high, unit)}]"


def position_number(value: float) -> str:
    """Reserve zero for an exact match with the default reference."""
    if value == 0:
        return "0.00"
    return f"{value:.4g}" if abs(value) < 0.005 else f"{value:.2f}"


def position_text(iv: Interval | None) -> str:
    """Position between the references (0 = default-only, 1 = per-message) with its interval."""
    if iv is None:
        return "—"
    estimate = position_number(iv.estimate)
    if _missing(iv.low) or _missing(iv.high):
        return f"{estimate} (no interval)"
    return f"{estimate} [{position_number(iv.low)}, {position_number(iv.high)}]"


def tokens(value: int | float | None) -> str:
    """Keep integer counts exact and the quarter-token steps of interpolated quartiles."""
    if isinstance(value, int):
        return f"{value:,d}"
    return "—" if _missing(value) else f"{value:,.2f}".rstrip("0").rstrip(".")


def metric_value(value: float | None, unit: str) -> str:
    if unit == "tokens":
        return tokens(value)
    return pct(value) if unit == "proportion" else seconds(value)


def method_text(method: str | None) -> str:
    return {
        "manual_stopwatch": "manual stopwatch",
        "screen_recording": "screen recording",
        "client_timer": "client timer",
        None: "not measured",
    }.get(method, str(method))
