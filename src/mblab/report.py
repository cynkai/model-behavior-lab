"""Markdown report: research question → hypotheses → method → results → limits.

The report never contains a number that is not computed from recorded data,
and when there is no data it says so instead of rendering empty tables.
Interpretive sentences come from the templates in :mod:`mblab.analysis`.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from mblab.analysis import LABEL_CLASS_TEXT, LABEL_CLASSES, Analysis, hypothesis_tallies
from mblab.demo import DEMO_BANNER
from mblab.formatting import (
    COMPARISON_STATUS,
    METRIC_NAMES,
    METRIC_UNITS,
    REPETITION_NOTE,
    VERDICT_SHORT,
    agreement_cells,
    comparison_interval_note,
    confidence_label,
    counted_rate,
    exact_percentage,
    interval_text,
    method_text,
    metric_value,
    observed_share,
    pct,
    pct_ci,
    position_text,
    rubric_points,
    same_correctness,
    seconds,
    tokens,
)
from mblab.pilot import PILOT_BANNER
from mblab.plan import registered_definition
from mblab.provenance import CodeVersion, code_version
from mblab.schema import (
    AnalysisPlan,
    DateScoring,
    DocumentedFact,
    ExactMatchScoring,
    ManualScoring,
    NumericScoring,
    RegexScoring,
    SequenceScoring,
)
from mblab.scoring import format_score_number
from mblab.stats import Interval
from mblab.study import (
    GRADES_FILE,
    RECORDS_FILE,
    STUDY_INPUT_FILES,
    UNRECORDED_FILE,
    Study,
    StudyError,
)

SCOPE_NOTE = (
    "**Scope of claims.** This report describes what the client displayed and how the "
    "responses behaved in this sample. It does not show which model, routing path, or "
    "reasoning effort produced a response — those are not observable in this experiment."
)
API_SCOPE_NOTE = (
    "**Scope of claims.** This report describes the requests sent through the provider's "
    "official API, the values the API returned (model id, status, token counts), and how the "
    "responses behaved in this sample. API-reported values are recorded as returned and not "
    "independently verified; how the provider applies a reasoning-effort setting internally is "
    "not observable in this experiment."
)
NO_DATA = (
    "_No observations have been recorded yet, so this report intentionally contains no "
    "result tables or figures._"
)
_LINE_BREAK = re.compile(r"\r\n?|\n")


def _cell(value: object) -> str:
    text = "—" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    return _LINE_BREAK.sub(" ", text.replace("|", "\\|"))


def md_table(headers: list[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(_cell(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def saved_report_text(path: Path) -> str | None:
    """Read a saved UTF-8 report. A decoding failure is a content mismatch."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_stamp(path: Path) -> tuple[int, int, int, int, int] | None:
    """Detect edits and replacements, including files copied with their original timestamps."""
    try:
        stat = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def stable_report_inputs(
    root: Path, input_files: Sequence[str] = STUDY_INPUT_FILES, source: str = "Study"
) -> Iterator[None]:
    """Reject concurrent source edits across load, analysis, and report hashing without writes."""
    paths = [root / name for name in input_files]
    before = [input_stamp(path) for path in paths]
    try:
        yield
    finally:
        changed = [
            path.name
            for path, stamp in zip(paths, before, strict=True)
            if input_stamp(path) != stamp
        ]
        if changed:
            raise StudyError(
                f"{source} inputs changed while preparing the report: {', '.join(changed)}. "
                "Retry after collection or editing has stopped; no report was written or checked."
            )


def scoring_text(task) -> str:
    rule = task.scoring
    if isinstance(rule, NumericScoring):
        tol = f" ± {format_score_number(rule.abs_tolerance)}" if rule.abs_tolerance else ""
        if isinstance(rule.expected, list):
            numbers = ", ".join(format_score_number(v) for v in rule.expected)
            return f"numeric: exactly the numbers {numbers}{tol}, in this order"
        return f"numeric: one number equal to {format_score_number(rule.expected)}{tol}"
    if isinstance(rule, DateScoring):
        return f"date: exactly one YYYY-MM-DD date, equal to {rule.expected.isoformat()}"
    if isinstance(rule, SequenceScoring):
        return "sequence: " + ", ".join(rule.expected) + ", each named once, in this order"
    if isinstance(rule, RegexScoring):
        return f"regex on the answer line: `{rule.pattern}`"
    if isinstance(rule, ExactMatchScoring):
        return "exact match after normalization (" + ", ".join(rule.normalize) + ")"
    if isinstance(rule, ManualScoring):
        return f"manual, {rubric_points(rule.max_points)} points, pass ≥ {rubric_points(rule.pass_threshold)}: {rule.rubric}"
    return rule.method


def _is_api(a: Analysis) -> bool:
    return a.environment["execution_method"] == "official_api"


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} ({v})" for k, v in sorted(counts.items())) or "—"


def _interval(row: object) -> Interval | None:
    diff = getattr(row, "difference", None)
    if diff is None or pd.isna(diff):
        return None
    return Interval(diff, row.low, row.high)  # type: ignore[union-attr]


# -- sections --------------------------------------------------------------------------------


def _header(a: Analysis, now: datetime, code: CodeVersion) -> list[str]:
    d = a.definition
    coverage = a.coverage
    origin = "synthetic demo data" if a.synthetic else "observed by the experimenter"
    if a.pilot:
        origin += ", pilot study"
    out = [f"# {d.title}", ""]
    if a.synthetic:
        out += [f"> **{DEMO_BANNER}**", ""]
    if a.pilot:
        out += [f"> **{PILOT_BANNER}**", ""]
    departures = a.settings.departures(d, a.plan)
    if a.plan is not None and departures:
        out += [
            "> **NOT THE PRE-REGISTERED ANALYSIS:** "
            + "; ".join(departures)
            + ". The results below are exploratory.",
            "",
        ]
    if a.validation.errors:
        out += [
            f"> **VALIDATION ERRORS ({len(a.validation.errors)}).** Review the errors listed in "
            "Appendix B (`mblab validate`) before relying on or sharing this report.",
            "",
        ]
    out += [
        md_table(
            ["Item", "Value"],
            [
                ["Experiment", f"`{d.experiment_id}` v{d.experiment_version}"],
                ["Definition SHA-256", f"`{d.sha256()}`"],
                [
                    "Generated",
                    f"{now.isoformat(timespec='seconds')} by model-behavior-lab {code.label()}",
                ],
                [
                    "Data",
                    f"{coverage.readable_rows} recorded rows, {coverage.included} included, "
                    f"{coverage.planned} planned runs ({origin})",
                ],
            ],
        ),
        "",
        API_SCOPE_NOTE if _is_api(a) else SCOPE_NOTE,
        "",
    ]
    return out


def documented_facts_table(facts: Sequence[DocumentedFact]) -> str:
    """Keep documentation sources and access dates together, apart from observed outcomes."""

    def literal(value: str) -> str:
        # md_table handles pipes and line breaks. Keep links and images as entered text.
        return re.sub(r"([\\\[\]<>])", r"\\\1", value)

    return md_table(
        ["Statement", "Source", "Accessed"],
        [[literal(f.statement), literal(f.source_url), f.accessed_on.isoformat()] for f in facts],
    )


def _research_and_hypotheses(a: Analysis) -> list[str]:
    d = a.definition
    out = ["## 1. Research question", ""]
    out += [f"- {q.strip()}" for q in d.research_questions]
    out += ["", "## 2. Hypotheses", ""]
    out += [
        a.registration_note,
        "",
    ]
    if not d.hypotheses:
        out.append("_No hypotheses were declared._")
    for h in d.hypotheses:
        out.append(f"- **{h.id}** — {h.statement.strip()}")
        for p in h.predictions:
            out.append(f"  - Prediction: {p}")
    out += ["", "**Documented facts** (verified in official documentation):", ""]
    if d.documented_facts:
        out.append(documented_facts_table(d.documented_facts))
    else:
        out.append(
            "_None recorded. Nothing in this report should be read as a documented fact about "
            "the service._"
        )
    out.append("")
    return out


def _environment(a: Analysis) -> list[str]:
    d, env = registered_definition(a.plan) or a.definition, a.environment
    versions = ", ".join(f"{v} ({n} runs)" for v, n in env["client_versions"].items()) or "—"
    dates = f"{env['first_run']} → {env['last_run']}" if env["first_run"] else "—"
    method = {
        "manual_ui": "manual_ui — the experimenter operated the official client by hand and "
        "typed in what it displayed; nothing was automated or intercepted",
        "official_api": "official_api — requests sent by `mblab run-api` through the "
        "provider's official SDK; responses and usage recorded as the API returned them",
    }[d.execution_method]
    if a.synthetic:
        method = f"{d.execution_method} — study setting only. Synthetic records do not verify collection."
    rows = [
        ["Service", d.service],
        ["Platform", d.platform],
        ["Execution method", method],
        ["SDK version(s)" if d.api else "Client version(s)", versions],
        ["Runs sent", dates],
    ]
    if d.api:
        reported: dict[str, int] = {}
        for models in a.api["models"]:
            for model, n in models.items():
                reported[model] = reported.get(model, 0) + n
        rows += [
            ["Model id requested", f"`{d.api.model}`"],
            ["Model id(s) reported by the API", _counts(reported)],
            ["max_output_tokens", d.api.max_output_tokens or "not set"],
            ["Stored by the provider", "no (store=false)"],
        ]
    else:
        rows.append(["Recorders", ", ".join(env["recorders"]) or "—"])
    out = ["## 3. Experimental environment", "", md_table(["Item", "Value"], rows), ""]
    if a.definition.confounders:
        headers = ["Id", "Question", "Values (runs)"]
        missing = env["confounder_missing"]
        show_missing = any(missing.values())
        if show_missing:
            headers.append("Missing (runs)")
        rows = []
        for conf in a.definition.confounders:
            dist = env["confounders"].get(conf.id, {})
            rows.append(
                [
                    conf.id,
                    conf.question,
                    ", ".join(f"{k}: {v}" for k, v in sorted(dist.items())) or "—",
                    *([missing[conf.id]] if show_missing else []),
                ]
            )
        out += [
            "Recorded confounders:",
            "",
            md_table(headers, rows),
            "",
        ]
    if d.latency_protocol:
        out += [f"Response-time protocol: {d.latency_protocol.strip()}", ""]
    return out


def _conditions(a: Analysis) -> list[str]:
    registered = registered_definition(a.plan)
    d = registered or a.definition
    summaries = {row.condition_id: row for row in a.conditions.itertuples()}
    planned = Counter(run.condition_id for run in a.plan.runs) if a.plan else Counter()
    rows = []
    for cond in d.conditions:
        summary = summaries.get(cond.id)
        rows.append(
            [
                cond.id,
                d.option_label(cond.model_selection),
                (
                    f"`{d.option(cond.model_selection).reasoning_effort}`"
                    if d.api
                    else d.option_label(cond.message_override)
                ),
                cond.role,
                ", ".join(cond.hypothesis_ids) or "—",
                planned[cond.id],
                summary.n_recorded if summary is not None else 0,
                summary.n_excluded if summary is not None else 0,
            ]
        )
    if a.plan is None:
        design = f"The definition specifies {d.planned_run_count} runs. No plan is on file."
    elif a.plan_corrupt:
        design = (
            f"The saved plan contains {len(a.plan.runs)} runs and failed validation. "
            "Check the registration before interpreting the counts or order."
        )
    else:
        unit = "one independent API request" if d.api else "one new conversation"
        design = (
            f"{len(d.conditions)} conditions × {len(d.tasks)} tasks × {d.repetitions} repetitions = "
            f"{len(a.plan.runs)} runs, {unit} per run, in a randomized order "
            f"(seed {a.plan.seed}, strategy `{a.plan.strategy}`)."
        )
        if a.order is not None:
            design += (
                f" Among {a.order.pairs} comparable pairs of recorded attempts, "
                f"{pct(a.order.share)} followed the planned order."
            )
    return [
        "## 4. Experimental conditions",
        "",
        *(
            ["Settings and planned counts below come from the registered plan.", ""]
            if registered is not None and registered != a.definition
            else []
        ),
        md_table(
            [
                "Condition",
                "Setting" if d.api else "Default selection",
                "reasoning.effort sent" if d.api else "Per-message selection",
                "Role",
                "Hypotheses",
                "Planned",
                "Included + protocol exclusions",
                "Protocol exclusions",
            ],
            rows,
        ),
        "",
        design,
        "",
    ]


def _method(a: Analysis) -> list[str]:
    d, s = a.definition, a.settings
    rows = [
        [t.id, t.title, t.difficulty or "—", scoring_text(t), t.reference_answer or "—"]
        for t in d.tasks
    ]
    n_manual = sum(1 for t in d.tasks if isinstance(t.scoring, ManualScoring))
    blinding = (
        "All tasks are scored automatically using the rules above, without condition information."
        if n_manual == 0
        else f"{n_manual} task(s) use manual grading with the rubric listed above. Blind sheets "
        "hide condition metadata (response style can still hint at the condition). The analysis "
        "also accepts unblinded grades."
    )
    conf = confidence_label(s.confidence)
    return [
        "## 5. Evaluation method",
        "",
        md_table(["Task", "Title", "Difficulty", "Scoring rule", "Reference answer"], rows),
        "",
        "Difficulty is the task author's prior judgement, not a calibrated rating.",
        "",
        "- **Accuracy** — correct answers among scored responses. A response without a usable "
        "answer line is a *format failure* and counts as incorrect; format failures are also "
        "reported separately.",
        "- **Task success rate** — correct answers among included runs. Responses awaiting "
        "manual grading are excluded from this denominator. Errors, refusals, and "
        "incomplete responses count as failures.",
        "- **Response time** — summarised per measurement method and never pooled across methods.",
        *(
            [
                "- **Reported reasoning tokens** — `usage.output_tokens_details.reasoning_tokens` "
                "as the API returned it; runs without a reported count are left out, not "
                "counted as zero.",
                "- **Reported model id and effort** — the `model` and `reasoning.effort` values "
                "in each API response, copied as returned.",
            ]
            if _is_api(a)
            else [
                "- **Thinking indicator** — whether the client showed a thinking/reasoning "
                "indicator, and the duration it displayed (copied verbatim).",
                "- **Displayed label** — the model name the client showed, classified against "
                "the configured labels and aliases as matching the per-message selection, the "
                "default, both, another option, or none.",
            ]
        ),
        f"- {blinding}",
        f"- Intervals: {conf} Wilson (proportions); differences of proportions are "
        "standardized over the tasks observed in every condition being compared, each task "
        "counting equally, with a stratified Newcombe hybrid score interval. The counts and "
        "minimum group size for proportions use these shared tasks. An override assessment "
        "includes both reference conditions. Differences of medians use a percentile bootstrap with "
        f"{s.bootstrap_resamples} resamples and seed "
        f"{s.seed}. Groups with fewer than {s.min_n} observations are "
        "not compared.",
        f"- Per-message vs. default: a condition counts as consistent with a reference only if "
        f"the interval for their difference lies within ±{exact_percentage(s.equivalence_fraction)} of the gap "
        "between the two reference conditions (the equivalence margin). An interval "
        "that merely includes 0 is inconclusive. The position column places the condition on a "
        "scale where the default-only reference is 0 and the per-message reference is 1.",
        "- Runs with a recorded protocol deviation are excluded from the primary analysis and "
        "listed in Appendix A.",
        "",
    ]


def _results(a: Analysis) -> list[str]:
    out = ["## 6. Results", ""]
    coverage = a.coverage
    if coverage.has_record_lines:
        out += [
            "### 6.1 Data completeness",
            "",
            md_table(
                [
                    "Planned runs",
                    "Readable rows",
                    "Included",
                    "Protocol exclusions",
                    "Invalid rows",
                    "Unreadable rows",
                    "Missing runs",
                ],
                [
                    [
                        coverage.planned,
                        coverage.readable_rows,
                        coverage.included,
                        coverage.protocol_excluded,
                        coverage.invalid_rows,
                        coverage.unreadable_rows,
                        coverage.missing_runs,
                    ]
                ],
            ),
            "",
            "A planned run is missing when no readable row has its run ID. "
            "Invalid rows and protocol exclusions are omitted from performance results.",
            "",
        ]
    if not a.has_data:
        if coverage.has_record_lines:
            note = f"_{coverage.empty_message}_"
        elif a.grading_agreement:
            note = (
                "_No observations have been recorded yet. Manual grading coverage is shown below._"
            )
        else:
            note = NO_DATA
        out += [note, ""]
        if a.has_api_usage:
            out += _api_results(a)
        return out + _grading_agreement(a)
    if not a.has_scored_data:
        out += [
            "_Accuracy is unavailable until an included response has a score._",
            "",
        ]
    conf = confidence_label(a.settings.confidence)
    inc = a.included
    out += [
        f"Included observations with incomplete, refused or error responses: "
        f"{int((inc['response_status'] != 'completed').sum())}. "
        f"Format failures: {int((inc['score_status'] == 'format_failure').sum())}. "
        f"Responses awaiting manual grading: {int(a.conditions['n_pending_manual'].sum())}.",
        "",
        "### 6.2 Condition comparison",
        "",
    ]
    api = _is_api(a)
    api_by = a.api.set_index("condition_id") if api else None
    rows = []
    for r in a.conditions.itertuples():
        if api_by is not None:
            reasoning = api_by.loc[r.condition_id]
            last = f"{tokens(reasoning.reasoning_tokens_median)} (n={reasoning.reasoning_tokens_n})"
        else:
            last = f"{pct(r.thinking_shown_rate)} (n={r.thinking_known_n})"
        rows.append(
            [
                r.condition_id,
                r.model_selection,
                *([] if api else [r.message_override]),
                f"{r.n_correct}/{r.n_scored}",
                pct(r.accuracy),
                pct_ci(r.accuracy_low, r.accuracy_high),
                counted_rate(r.n_correct, r.success_denominator, r.success_rate),
                r.n_format_failures,
                "—"
                if r.repetition_accuracy_sd is None or pd.isna(r.repetition_accuracy_sd)
                else f"{100 * r.repetition_accuracy_sd:.0f} pp",
                f"{seconds(r.latency_median)} (n={r.latency_n})",
                last,
            ]
        )
    out += [
        md_table(
            [
                "Cond.",
                *(["Setting"] if api else ["Default", "Per-message"]),
                "Correct",
                "Accuracy",
                f"{conf} CI",
                "Success",
                "Format fail.",
                "SD across reps",
                f"Median time ({method_text(a.primary_latency_method)})",
                "Median reasoning tokens" if api else "Thinking shown",
            ],
            rows,
        ),
        "",
        "### 6.3 Response time by measurement method",
        "",
    ]
    if a.latency.empty:
        out += ["_No response times were measured._", ""]
    else:
        out += [
            md_table(
                ["Cond.", "Method", "n", "Median", "Q1", "Q3", "Min", "Max"],
                [
                    [
                        r.condition_id,
                        method_text(r.latency_method),
                        r.n,
                        seconds(r.median),
                        seconds(r.q1),
                        seconds(r.q3),
                        seconds(r.min),
                        seconds(r.max),
                    ]
                    for r in a.latency.itertuples()
                ],
            ),
            "",
        ]
    out += _api_results(a) if api else _label_results(a)
    out += ["### 6.6 Pairwise differences (descriptive)", ""]
    return out + _rest_of_results(a, conf) + _grading_agreement(a)


def _grading_agreement(a: Analysis) -> list[str]:
    if not a.grading_agreement:
        return []
    rows = [agreement_cells(task) for task in a.grading_agreement]
    return [
        "### 6.10 Manual inter-rater agreement",
        "",
        md_table(
            [
                "Task",
                "Eligible runs",
                "At least one grader",
                "At least two graders",
                "Grader pairs",
                "Exact point agreement",
                "Pass/fail agreement",
            ],
            rows,
        ),
        "",
        "Coverage counts included, completed responses to manually scored tasks. Each unordered "
        "grader pair on the same response contributes once, so responses with more than two "
        "ratings carry more weight. Cells show matching pairs / all pairs and the percentage. "
        "Exact agreement compares points. Pass/fail agreement uses the task's pass threshold. "
        "These descriptive metrics measure agreement only. They cannot establish grading "
        "correctness or reliability. An em dash means no eligible response has two valid "
        "ratings, leaving no pairs to compare.",
        "",
    ]


def _api_results(a: Analysis) -> list[str]:
    rows = [
        [
            r.condition_id,
            f"`{r.requested_effort}`" if r.requested_effort else "—",
            f"{r.n_api_values}/{r.n_included}",
            _counts(r.models),
            f"{r.n_effort_missing} / {r.n_effort_mismatch}",
            _counts(r.incomplete_reasons),
            f"{tokens(r.reasoning_tokens_median)} [{tokens(r.reasoning_tokens_q1)}–"
            f"{tokens(r.reasoning_tokens_q3)}] (n={r.reasoning_tokens_n})",
            tokens(r.output_tokens_median),
            f"{tokens(r.input_tokens_sum)} / {tokens(r.output_tokens_sum)} (n={r.usage_n})",
        ]
        for r in a.api.itertuples()
    ]
    return [
        "### 6.4 Values reported by the API",
        "",
        md_table(
            [
                "Cond.",
                "Effort sent",
                "Runs with API values",
                "Model id(s) reported",
                "Effort echo missing / mismatch",
                "Incomplete (reason)",
                "Reasoning tokens: median [Q1–Q3]",
                "Median output tokens",
                "Input / output tokens (usage n)",
            ],
            rows,
        ),
        "",
        "Values are copied from the API responses and not independently verified. Reasoning "
        "tokens are part of output tokens. Totals use placed responses with consistent counts "
        "for both input and output, including protocol deviations and conflicting response statuses. "
        "Every placed row sharing a nonempty response ID with another placed row is omitted "
        "from these totals. Run `mblab cost -s STUDY --rates rates.json` to "
        "estimate the cost of recorded token usage with a supplied rate card.",
        "",
        "### 6.5 Per-message selection vs. default",
        "",
        "_Not applicable: every API request carries exactly one setting, so there is no "
        "per-message selection._",
        "",
    ]


def _label_results(a: Analysis) -> list[str]:
    conf = confidence_label(a.settings.confidence)
    out = [
        "### 6.4 Client-displayed model labels",
        "",
        md_table(
            ["Cond.", *[LABEL_CLASS_TEXT[c] for c in LABEL_CLASSES]],
            [
                [r.condition_id, *[getattr(r, c) for c in LABEL_CLASSES]]
                for r in a.labels.itertuples(index=False)
            ],
        ),
        "",
        "Labels are what the client displayed. They are not checked against a server-side record.",
        "",
        "### 6.5 Per-message selection vs. default",
        "",
    ]
    if not a.overrides:
        out += ["_No condition uses a per-message selection._", ""]
    for o in a.overrides:
        kind = (
            "the same setting chosen twice"
            if o.stacked
            else "per-message selection differs from the default"
        )
        out += [f"**Condition {o.condition_id}** ({kind})", "", f"- Labels: {o.label_summary}"]
        if o.note:
            out += [f"- {o.note}", ""]
            continue
        out += [
            "",
            md_table(
                [
                    "Metric",
                    o.condition_id,
                    f"Default-only ref. ({o.default_ref})",
                    f"Per-message ref. ({o.override_ref})",
                    f"vs. default ref. [{conf} CI]",
                    f"vs. per-message ref. [{conf} CI]",
                    f"Position, 0 = default, 1 = per-message [{conf} CI]",
                    "Assessment",
                ],
                [
                    [
                        m.metric,
                        metric_value(m.condition_value, m.unit),
                        metric_value(m.default_ref_value, m.unit),
                        metric_value(m.override_ref_value, m.unit),
                        interval_text(m.vs_default, m.unit),
                        "—" if o.stacked else interval_text(m.vs_override, m.unit),
                        "—" if o.stacked else position_text(m.position),
                        VERDICT_SHORT[m.verdict],
                    ]
                    for m in o.metrics
                ],
            ),
            "",
        ]
        out += [f"- *{m.metric}*: {m.explanation}" for m in o.metrics]
        out.append("")
    return out + confounder_lines(a)


def confounder_lines(a: Analysis) -> list[str]:
    """Flagged confounder values per condition, and the sensitivity check (Markdown)."""
    out: list[str] = []
    flags = a.confounder_flags
    if not flags.empty and int(flags["n_flagged"].sum()):
        conds = [c.id for c in a.definition.conditions]
        rows = []
        for conf_id, group in flags.groupby("confounder_id", sort=False):
            by_cond = {r.condition_id: f"{r.n_flagged}/{r.n_runs}" for r in group.itertuples()}
            rows.append([conf_id, *(by_cond.get(c, "—") for c in conds)])
        out += [
            "**Confounders by condition** — runs with a value other than the recommended one:",
            "",
            md_table(["Confounder", *conds], rows),
            "",
        ]
    check = a.sensitivity
    if check is not None:
        reasons = ", ".join(f"{k} ({n})" for k, n in check.reasons.items())
        head = (
            f"**Sensitivity check.** Leaving out the {check.left_out} run(s) with a flagged "
            f"per-run value ({reasons}) "
        )
        if check.changes:
            out += [
                head + f"changes {len(check.changes)} of {check.n_assessments} assessments:",
                "",
                *(
                    f"- {cond}, {metric}: {VERDICT_SHORT[before]} → {VERDICT_SHORT[after]}"
                    for cond, metric, before, after in check.changes
                ),
                "",
            ]
        else:
            out += [head + f"changes none of the {check.n_assessments} assessments.", ""]
    return out


def _rest_of_results(a: Analysis, conf: str) -> list[str]:
    out: list[str] = []
    if a.comparisons.empty:
        out += ["_Not enough data._", ""]
    else:
        out += [
            md_table(
                ["Metric", "First", "Second", "n", f"First − second [{conf} CI]", "Status"],
                [
                    [
                        METRIC_NAMES[r.metric],
                        r.condition_a,
                        r.condition_b,
                        f"{r.n_a}/{r.n_b}",
                        interval_text(_interval(r), METRIC_UNITS[r.metric]),
                        COMPARISON_STATUS[r.status],
                    ]
                    for r in a.comparisons.itertuples()
                ],
            ),
            "",
            comparison_interval_note(int((a.comparisons["status"] != "insufficient_data").sum())),
            "",
        ]
    out += ["### 6.7 Task-level results", ""]
    if a.has_scored_data:
        out += _scored_tasks(a)
    else:
        out += [
            md_table(
                ["Task", "Condition", "Included / planned", "Pending grades", "Task success"],
                [
                    [
                        r.task_id,
                        r.condition_id,
                        f"{r.n_included}/{r.n_planned}",
                        r.n_pending_manual,
                        counted_rate(r.n_correct, r.success_denominator, r.success_rate),
                    ]
                    for r in a.tasks.itertuples()
                    if r.n_included
                ],
            ),
            "",
            "### 6.8 Repetition consistency",
            "",
            "_No scored responses are available to assess repetition consistency._",
        ]
    out += [
        "",
        "### 6.9 By difficulty",
        "",
    ]
    diff_rows = [
        [r.condition_id, r.difficulty, f"{r.n_correct}/{r.n_scored}", pct(r.accuracy)]
        for r in a.difficulty.itertuples()
    ]
    out += [md_table(["Cond.", "Difficulty", "Correct", "Accuracy"], diff_rows), ""]
    return out


def _scored_tasks(a: Analysis) -> list[str]:
    cells = {(r.task_id, r.condition_id): r for r in a.tasks.itertuples()}
    task_rows = []
    for task in a.definition.tasks:
        row = [task.id, task.title, task.difficulty or "—"]
        for cond in a.definition.conditions:
            cell = cells[task.id, cond.id]
            row.append(f"{cell.n_correct}/{cell.n_scored}" if cell.n_scored else "—")
        task_rows.append(row)
    out = [
        md_table(
            ["Task", "Title", "Difficulty", *[c.id for c in a.definition.conditions]], task_rows
        ),
        "",
        "Cells show correct/scored responses.",
        "",
        "### 6.8 Repetition consistency",
        "",
    ]
    cons_rows = []
    for r in cells.values():
        if r.n_included == 0:
            continue
        cons_rows.append(
            [
                r.condition_id,
                r.task_id,
                f"{r.n_included}/{r.n_planned}",
                r.n_scored,
                counted_rate(r.n_correct, r.success_denominator, r.success_rate),
                same_correctness(r.consistent_outcome),
                r.distinct_answers,
                observed_share(r.majority_answer_count, r.n_answers),
            ]
        )
    out += [
        md_table(
            [
                "Cond.",
                "Task",
                "Included / planned",
                "Scored",
                "Task success",
                "Same correctness among scored",
                "Distinct answers",
                "Most common / readable",
            ],
            cons_rows,
        ),
        "",
        REPETITION_NOTE,
    ]
    return out


def _interpretation(a: Analysis) -> list[str]:
    out = ["## 7. Interpretation", ""]
    if not a.has_data:
        if a.coverage.has_record_lines:
            return [*out, "_No included observations are available to interpret._", ""]
        return [*out, "_Nothing to interpret until observations are recorded._", ""]
    if a.synthetic:
        out += [
            "_These results only demonstrate the report format. The study is marked as a demo "
            "or contains synthetic records._",
            "",
        ]
    for o in a.overrides:
        out.append(f"- **Condition {o.condition_id}.** {o.label_summary}")
        for m in o.metrics:
            if m.verdict != "insufficient_data":
                out.append(f"  - {m.metric}: {m.explanation}")
        if o.metrics and all(m.verdict == "insufficient_data" for m in o.metrics):
            out.append("  - Every behavioural metric has too little data to compare yet.")
    for tally in hypothesis_tallies(a):
        out.append(
            f"- **{tally.hypothesis_id}** {tally.sentence().removeprefix(tally.hypothesis_id + ' ')}"
        )
    if _is_api(a):
        out += [
            "- Differences between effort levels describe this sample: the observed tasks, this "
            "model id, this account, and these dates. Reported token counts are the provider's "
            "figures, recorded as returned.",
            "- Confidence would improve with more repetitions and tasks, other model ids, and "
            "replication on other dates.",
            "",
        ]
        return out
    out += [
        "- A pattern described as *consistent with* a selection is compatible with that "
        "selection being applied in this sample. It does not establish which model, routing "
        "path, or reasoning effort the service used.",
        "- Confidence would improve with more repetitions and tasks, a second experimenter, "
        "other platforms or client versions, and replication on other dates.",
        "",
    ]
    return out


def _limitations(a: Analysis) -> list[str]:
    out = ["## 8. Limitations", ""]
    out += [f"- {lim.text}" for lim in a.limitations if lim.kind == "data"]
    out += [f"- {lim.text}" for lim in a.limitations if lim.kind == "standard"]
    return [*out, ""]


def _claims(a: Analysis) -> list[str]:
    names = {
        "documented_fact": "Documented fact",
        "hypothesis": "Hypothesis (not tested as true)",
        "observation": "Observation (this sample)",
        "not_verified": "Not verified / not observable",
    }
    return [
        "## 9. Claims ledger",
        "",
        "What each statement in this report is based on.",
        "",
        md_table(
            ["Category", "Statement", "Basis"],
            [[names[c.category], c.text, c.source] for c in a.claims],
        ),
        "",
    ]


#: Table row naming the code that made the report (ignored by ``mblab report --check``).
CODE_ROW = "Report made with"


def _code_cell(code: CodeVersion) -> str:
    text = f"model-behavior-lab {code.version}"
    if code.commit is None:
        return text + ", commit not recorded"
    text += f", commit `{code.commit}`"
    return text + " with uncommitted changes in `src/mblab`" if code.modified else text


def _code_note(code: CodeVersion) -> str:
    if code.commit is None:
        return (
            "**Code.** The commit of the code that made this report is not recorded (it ran "
            "neither from a git checkout nor from a git install), so the command installs "
            f"`v{code.version}`, the release with the same version number. A copy built from "
            "another commit can differ."
        )
    if code.modified:
        return (
            "**Code.** This report was made from a working copy with uncommitted changes in "
            "`src/mblab`, so its exact code cannot be installed. The command installs commit "
            f"`{code.commit[:12]}`, the commit those changes were made on."
        )
    return f"**Code.** The command installs commit `{code.commit[:12]}`, the code that made this report."


def _options(a: Analysis) -> tuple[str, list[str]]:
    """Options that repeat this report's analysis settings, and settings no option sets."""
    working = a.definition.analysis or AnalysisPlan()
    s = a.settings
    flags = []
    if s.confidence != working.confidence:
        flags.append(f" --confidence {s.confidence!r}")
    if s.min_n != working.min_n:
        flags.append(f" --min-n {s.min_n}")
    unset = []
    if s.equivalence_fraction != working.equivalence_fraction:
        unset.append(
            f"The equivalence fraction {s.equivalence_fraction!r} was set outside the command "
            f"line. The commands below use {working.equivalence_fraction!r} from experiment.yaml."
        )
    return "".join(flags), unset


def _reproduction(a: Analysis, study: Study, code: CodeVersion) -> list[str]:
    plan = a.plan
    api = _is_api(a)
    rows = [
        ["experiment.yaml (parsed) SHA-256", f"`{a.definition.sha256()}`"],
        ["plan.json definition hash", f"`{plan.definition_sha256}`" if plan else "—"],
        ["plan.json (parsed) SHA-256", f"`{plan.sha256()}`" if plan else "—"],
        ["records.jsonl SHA-256", f"`{_sha256_file(study.root / RECORDS_FILE) or '—'}`"],
        ["grades.jsonl SHA-256", f"`{_sha256_file(study.root / GRADES_FILE) or '—'}`"],
    ]
    files = "`experiment.yaml`, `plan.json`, `records.jsonl`, `grades.jsonl` if present"
    if api:
        # Billed responses that could not be recorded are counted among the limitations.
        rows.append(
            [
                f"{UNRECORDED_FILE} SHA-256",
                f"`{_sha256_file(study.root / UNRECORDED_FILE) or '—'}`",
            ]
        )
        files += f", and `{UNRECORDED_FILE}` if present"
    else:
        files = files.replace(", `grades.jsonl`", ", and `grades.jsonl`")
    rows += [
        ["Plan seed / strategy", f"{plan.seed} / `{plan.strategy}`" if plan else "—"],
        ["Plan made with", f"model-behavior-lab {plan.tool_version}" if plan else "—"],
        [CODE_ROW, _code_cell(code)],
    ]
    flags, unset = _options(a)
    template_flag = " --template openai-reasoning-effort" if api else ""
    seed = plan.seed if plan else a.definition.randomization.seed
    return [
        "## 10. Reproduction",
        "",
        md_table(["Item", "Value"], rows),
        "",
        f"To check this report, take the study directory ({files}), install the code that made "
        "it, and run the commands below. `--check` makes the report again and compares it with "
        "this file without writing anything. It ignores only the generation time and the lines "
        "naming the code, so every number and hash above has to match.",
        "",
        "```bash",
        code.install_command(),
        "mblab validate -s <study-dir>",
        f"mblab analyze -s <study-dir>{flags}",
        f"mblab report -s <study-dir>{flags} --check <this-report.md>",
        "```",
        "",
        _code_note(code),
        "",
        *[line for text in unset for line in (text, "")],
        f"To collect new observations, run `mblab init <new-study-dir>{template_flag}`, "
        "copy the original `experiment.yaml` into that directory, and generate the seeded "
        f"run order with `mblab plan -s <new-study-dir> --seed {seed}`. "
        + (
            "Preview the requests with `mblab run-api -s <new-study-dir> --dry-run`."
            if api
            else "Follow docs/experiment-protocol.md to record the new observations."
        ),
        "",
    ]


def _appendix(a: Analysis) -> list[str]:
    out = ["## Appendix A. Excluded runs", ""]
    excluded = a.results[a.results["excluded"]] if not a.results.empty else a.results
    if excluded.empty:
        out += ["_None._", ""]
    else:
        out += [
            md_table(
                ["Run", "Deviation"],
                [[r.run_id, r.protocol_deviation] for r in excluded.itertuples()],
            ),
            "",
        ]
    out += ["## Appendix B. Validation", ""]
    issues = [i for i in a.validation.issues if i.severity in {"error", "warning"}]
    if not issues:
        out += ["No errors or warnings from `mblab validate`.", ""]
    else:
        out += [
            md_table(
                ["Severity", "Code", "Message"], [[i.severity, i.code, i.message] for i in issues]
            ),
            "",
        ]
    return out


def render_report(
    a: Analysis, study: Study, now: datetime | None = None, code: CodeVersion | None = None
) -> str:
    now = now or datetime.now().astimezone()
    code = code or code_version()
    parts = (
        _header(a, now, code)
        + _research_and_hypotheses(a)
        + _environment(a)
        + _conditions(a)
        + _method(a)
        + _results(a)
        + _interpretation(a)
        + _limitations(a)
        + _claims(a)
        + _reproduction(a, study, code)
        + _appendix(a)
    )
    if a.synthetic:
        parts += ["---", "", f"**{DEMO_BANNER}**", ""]
    return "\n".join(parts).rstrip() + "\n"


# -- checking a report against the data ------------------------------------------------------

# Match the generation row in its metadata table. "Generated" is also a valid condition ID.
_MADE_WITH = re.compile(
    r"^(\| Definition SHA-256 \| [^|\n]+ \|\n)"
    r"\| Generated \| [^|\n]+ by model-behavior-lab (?P<code>[^|\n]+) \|(?=\n\| Data \| )",
    re.MULTILINE,
)
_REPRODUCTION_TABLE = "\n## 10. Reproduction\n\n| Item | Value |\n|---|---|\n"
_REPRODUCTION_VOLATILE = (
    (
        re.compile(rf"^\| ({CODE_ROW}|Tool version) \| model-behavior-lab [^|\n]+ \|$", re.M),
        r"| \1 | … |",
    ),
    (
        re.compile(
            r'^(```bash\n)pip install "git\+https://github\.com/cynkai/model-behavior-lab'
            r'(?:@[^"\s/]+)?"(?=\nmblab validate -s <study-dir>\n)',
            re.M,
        ),
        r"\1pip install …",
    ),
    (re.compile(r"^(```\n\n)\*\*Code\.\*\* .+$", re.M), r"\1**Code.** …"),
)
_NOT_PREREGISTERED = "> **NOT THE PRE-REGISTERED ANALYSIS:**"


def _normalized(text: str) -> list[str]:
    text = _MADE_WITH.sub(r"\1| Generated | … |", _LINE_BREAK.sub("\n", text), count=1)
    body, heading, tail = text.rpartition(_REPRODUCTION_TABLE)
    if not heading:
        return text.split("\n")
    reproduction, end, appendix = tail.partition("\n## Appendix A. Excluded runs\n")
    for pattern, placeholder in _REPRODUCTION_VOLATILE:
        reproduction = pattern.sub(placeholder, reproduction, count=1)
    return (body + heading + reproduction + end + appendix).split("\n")


@dataclass(frozen=True)
class ReportComparison:
    """An existing report compared with one made now from the same study."""

    #: Unified diff of the two reports, without the lines that are expected to differ.
    diff: list[str]
    #: Lines removed or added (0 when the reports agree).
    changed_lines: int
    #: The code version named in the existing report ("0.2.0 (commit …)"), if it names one.
    made_with: str | None
    #: Exactly one of the two reports uses settings other than the pre-registered ones.
    settings_differ: bool

    @property
    def same(self) -> bool:
        return self.changed_lines == 0


def compare_reports(existing: str, new: str, *, ignore_volatile: bool = True) -> ReportComparison:
    """Study reports have volatile provenance lines. Benchmark reports are deterministic."""
    old_lines, new_lines = (
        (_normalized(existing), _normalized(new))
        if ignore_volatile
        else (existing.split("\n"), new.split("\n"))
    )
    diff = list(
        difflib.unified_diff(old_lines, new_lines, "existing report", "made now", lineterm="")
    )
    changed = sum(line.startswith(("+", "-")) for line in diff[2:])
    match = _MADE_WITH.search(_LINE_BREAK.sub("\n", existing))
    return ReportComparison(
        diff=diff,
        changed_lines=changed,
        made_with=match["code"] if match else None,
        settings_differ=(_NOT_PREREGISTERED in existing) != (_NOT_PREREGISTERED in new),
    )
