"""Checks for a study: definition vs. plan, records vs. plan, and data hygiene.

Severity levels:

* ``error``   — the data is wrong or inconsistent; analysis results would be
  misleading until it is fixed (exit code 1 in ``mblab validate``).
* ``warning`` — a protocol problem or a threat to validity worth reviewing.
* ``info``    — bookkeeping (missing runs while collecting, exclusions, ...).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Final, Literal, TypedDict

from mblab.formatting import pct, rubric_points
from mblab.plan import (
    diff_snapshots,
    incompatible_conditions,
    plan_integrity_errors,
    planned_prompt,
    registered_definition,
    undefined_plan_runs,
)
from mblab.privacy import redact_text, scan_text
from mblab.records import (
    api_definition_mismatch,
    api_status_mismatch,
    duplicate_api_response_runs,
    identity_conflicts,
    included_completions,
    invalid_confounders,
    observed_api_text,
    observed_client_version,
    unplaced_records,
)
from mblab.schema import ManualGrade, RunPlan, RunRecord
from mblab.scoring import grading_material_sha256, usable_manual_grades
from mblab.study import RECORDS_FILE, UNRECORDED_FILE, Study
from mblab.timestamps import instant_key

Severity = Literal["error", "warning", "info"]
_MAX_LISTED = 8
_HELD_FIELDS: Final = frozenset(
    {"run_id", "response_id", "status", "reason", "received_at", "input_tokens", "output_tokens"}
)


@dataclass(frozen=True)
class Issue:
    severity: Severity
    code: str
    message: str
    run_id: str | None = None


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    n_planned: int = 0
    n_records: int = 0
    n_missing: int = 0
    n_excluded: int = 0
    n_unreadable_records: int = 0
    order: OrderAdherence | None = None

    def add(self, severity: Severity, code: str, message: str, run_id: str | None = None) -> None:
        self.issues.append(Issue(severity, code, redact_text(message), run_id))

    def by_severity(self, severity: Severity) -> list[Issue]:
        return [i for i in self.issues if i.severity == severity]

    @property
    def errors(self) -> list[Issue]:
        return self.by_severity("error")

    @property
    def warnings(self) -> list[Issue]:
        return self.by_severity("warning")

    @property
    def ok(self) -> bool:
        return not self.errors


class ValidationSummary(TypedDict):
    schema_version: Literal[1]
    status: Literal["passed", "failed", "load_error"]
    strict: bool
    coverage: dict[str, int] | None
    issues: dict[str, dict[str, int]] | None


def validation_summary(report: ValidationReport | None, *, strict: bool) -> ValidationSummary:
    """Summarize the validation decision without copying diagnostic text or identifiers."""
    if report is None:
        return {
            "schema_version": 1,
            "status": "load_error",
            "strict": strict,
            "coverage": None,
            "issues": None,
        }
    counts: dict[Severity, Counter[str]] = {
        "error": Counter(),
        "warning": Counter(),
        "info": Counter(),
    }
    for issue in report.issues:
        counts[issue.severity][issue.code] += 1
    return {
        "schema_version": 1,
        "status": "failed" if counts["error"] or (strict and counts["warning"]) else "passed",
        "strict": strict,
        "coverage": {
            "planned_runs": report.n_planned,
            "readable_records": report.n_records,
            "missing_runs": report.n_missing,
            "excluded_records": report.n_excluded,
            "unreadable_records": report.n_unreadable_records,
        },
        "issues": {level: dict(sorted(by_code.items())) for level, by_code in counts.items()},
    }


def _listed(items: list[str]) -> str:
    shown = ", ".join(items[:_MAX_LISTED])
    return shown + (f", … (+{len(items) - _MAX_LISTED} more)" if len(items) > _MAX_LISTED else "")


#: Below this share of run pairs done in the planned order, the deviation is a warning.
ORDER_WARNING_BELOW = 0.9


@dataclass(frozen=True)
class OrderAdherence:
    share: float  # run pairs done in the planned order, among pairs with distinct times
    discordant: int
    pairs: int


def _inversions(values: list[timedelta]) -> int:
    """Count strictly reversed pairs in O(n log n) time without modifying the input."""

    def sort_count(items: list[timedelta]) -> tuple[list[timedelta], int]:
        if len(items) <= 1:
            return items, 0
        middle = len(items) // 2
        left, left_count = sort_count(items[:middle])
        right, right_count = sort_count(items[middle:])
        merged: list[timedelta] = []
        count = left_count + right_count
        i = j = 0
        while i < len(left) and j < len(right):
            if right[j] < left[i]:
                merged.append(right[j])
                count += len(left) - i
                j += 1
            else:
                merged.append(left[i])
                i += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, count

    return sort_count(values)[1]


def order_adherence(study: Study) -> OrderAdherence | None:
    """How closely the runs were done in the planned random order.

    Over pairs of unique, placed attempts with different timestamps: the share done
    in planned order. Protocol deviations remain attempts; ambiguous identities and
    repeated API responses cannot establish separate timestamps. None without a
    valid registration or when fewer than two attempts can be compared.
    """
    plan = study.plan
    if plan is None or plan_integrity_errors(plan):
        return None
    return _order_from_valid_plan(study, plan)


def _order_from_valid_plan(study: Study, plan: RunPlan) -> OrderAdherence | None:
    planned = plan.by_run_id()
    unplaced = {run_id for ids in unplaced_records(study).values() for run_id in ids}
    unavailable = unplaced | duplicate_api_response_runs(
        study, include_excluded=True, unplaced=unplaced
    )
    stamps = [
        instant_key(rec.timestamp)
        for rec in sorted(
            (r for r in study.records if r.run_id not in unavailable),
            key=lambda r: planned[r.run_id].sequence,
        )
    ]
    ties = sum(n * (n - 1) // 2 for n in Counter(stamps).values())
    pairs = len(stamps) * (len(stamps) - 1) // 2 - ties
    if pairs <= 0:
        return None
    discordant = _inversions(stamps)
    return OrderAdherence((pairs - discordant) / pairs, discordant, pairs)


def changed_since_planning(study: Study, records: list[RunRecord]) -> str:
    """What differed in experiment.yaml for ``records``, as far as it can be known.

    plan.json keeps a snapshot of the definition it was made from, so the change up to
    the current experiment.yaml can be listed. An intermediate edit is not stored.
    """
    plan = study.plan
    if plan is None:
        return ""
    current = study.definition.sha256()
    parts = []
    if any(r.definition_sha256 == current for r in records):
        changes = diff_snapshots(plan.definition_snapshot, study.definition.model_dump(mode="json"))
        parts.append(
            "Changed between plan.json and the current experiment.yaml: "
            f"{_listed(changes) if changes else 'content'}."
        )
    earlier = [r for r in records if r.definition_sha256 != current]
    if earlier:
        parts.append(
            f"{len(earlier)} of them were recorded under an earlier edit that is no longer "
            "stored, so what differed for those is unknown."
        )
    return " ".join(parts)


def _squash(text: str) -> str:
    return " ".join(text.split())


def _check_private_fields(
    report: ValidationReport, run_id: str, fields: Iterable[tuple[str, str | None]]
) -> None:
    for field_name, value in fields:
        for finding in scan_text(value, field_name):
            report.add(
                "warning",
                "possible_personal_data",
                f"Run {run_id}: possible {finding.kind} in {finding.field}. "
                "Remove personal data before sharing this study.",
                redact_text(run_id),
            )


def validate_study(study: Study, now: datetime | None = None) -> ValidationReport:
    report = ValidationReport(
        n_records=len(study.records), n_excluded=sum(rec.excluded for rec in study.records)
    )
    definition = study.definition
    plan = study.plan

    for err in study.load_errors:
        if err.file == RECORDS_FILE:
            report.n_unreadable_records += 1
        report.add("error", "unreadable_line", f"{err.file} line {err.line}: {err.message}")

    for rec in study.records:
        if rec.api_reported is not None and rec.api_reported.usage_problem is not None:
            report.add(
                "warning",
                "inconsistent_api_usage",
                f"Run {rec.run_id}: reported token counts disagree. Its counts are omitted from "
                "token summaries, comparisons and cost estimates. Check the original response.",
                rec.run_id,
            )
        if api_status_mismatch(rec):
            report.add(
                "error",
                "api_status_mismatch",
                f"Run {rec.run_id}: response_status is incompatible with api_reported.status "
                "for a synchronous API run. Check the original response before scoring or grading.",
                rec.run_id,
            )
        _check_private_fields(
            report,
            rec.run_id,
            (
                ("prompt_text", rec.prompt_text),
                ("response_text", rec.response_text),
                ("observed_model_label", rec.observed_model_label),
                ("observed_label_location", rec.observed_label_location),
                ("thinking_text", rec.thinking_text),
                ("recorded_by", rec.recorded_by),
                ("notes", rec.notes),
                ("protocol_deviation", rec.protocol_deviation),
            ),
        )
        if rec.api_reported is not None:
            _check_private_fields(
                report,
                rec.run_id,
                (
                    (f"api_reported.{key}", value)
                    for key, value in rec.api_reported
                    if isinstance(value, str)
                ),
            )
    for grade in study.grades:
        _check_private_fields(
            report,
            grade.run_id,
            (("grade.grader_id", grade.grader_id), ("grade.notes", grade.notes)),
        )

    planned = plan.by_run_id() if plan is not None else {}
    for entry in study.unrecorded_entries:
        _check_private_fields(
            report,
            entry["run_id"] if entry["run_id"] in planned else "(unregistered)",
            (
                (
                    f"{UNRECORDED_FILE}.{key}"
                    if key in _HELD_FIELDS
                    else f"{UNRECORDED_FILE} (additional field)",
                    value,
                )
                for key, value in entry.items()
                if isinstance(value, str)
            ),
        )

    if not definition.documented_facts:
        report.add(
            "info",
            "no_documented_facts",
            "No documented facts recorded; reports will list only hypotheses and observations.",
        )

    # -- plan ---------------------------------------------------------------------
    if plan is None:
        if study.records:
            report.add("error", "no_plan", "Records exist but plan.json is missing.")
        elif study.grades or study.unrecorded_attempts:
            report.add("error", "no_plan", "Grades or API attempts exist but plan.json is missing.")
        else:
            report.add("info", "no_plan", "No plan yet — run `mblab plan`.")
        return report

    report.n_planned = len(plan.runs)
    plan_errors = plan_integrity_errors(plan)
    for message in plan_errors:
        report.add("error", "plan_corrupt", message)
    if not plan_errors and study.records:
        report.order = _order_from_valid_plan(study, plan)

    task_ids = {t.id for t in definition.tasks}
    orphans = undefined_plan_runs(plan, definition)
    if orphans:
        report.add(
            "error",
            "plan_definition_mismatch",
            f"Plan runs refer to conditions/tasks missing from the definition: {_listed(orphans)}",
        )

    current_hash = definition.sha256()
    if plan.definition_sha256 != current_hash:
        changes = diff_snapshots(plan.definition_snapshot, definition.model_dump(mode="json"))
        what = _listed(changes) if changes else "content"
        if study.records:
            report.add(
                "warning",
                "definition_changed",
                "experiment.yaml changed after the plan was generated and data collection "
                f"began. Changed: {what}. Reports will flag this as a possible post-hoc change.",
            )
        else:
            report.add(
                "warning",
                "definition_changed",
                f"experiment.yaml changed after the plan was generated (changed: {what}). "
                "No records yet — regenerate with `mblab plan --force`.",
            )

    # -- records ------------------------------------------------------------------
    unknown_attempts = study.unrecorded_attempts.keys() - planned.keys()
    if unknown_attempts:
        report.add(
            "error",
            "unplanned_api_attempt",
            f"{UNRECORDED_FILE} contains {len(unknown_attempts)} distinct run ID(s) outside "
            "the registered plan. Check the log and provider activity before sending again.",
        )
    seen = Counter(r.run_id for r in study.records)
    changed = incompatible_conditions(plan, definition)
    affected = {run.condition_id for run in plan.runs if run.run_id in seen} & changed
    if affected:
        report.add(
            "error",
            "condition_definition_mismatch",
            "Study or selection settings differ from registration for conditions "
            f"{_listed(sorted(affected))}. Analysis leaves out their records. "
            "Restore the planned definition in experiment.yaml to include them.",
        )
    for run_id, count in seen.items():
        if count > 1:
            report.add(
                "error",
                "duplicate_record",
                f"{count} records for run {run_id}; keep exactly one (use `mblab import --replace`). "
                "Analysis leaves out every copy until then.",
                run_id,
            )

    confounder_rules = {c.id: c for c in definition.confounders}
    hash_mismatch: list[str] = []
    prompt_mismatch: list[str] = []
    whitespace_only: list[str] = []
    future_limit = instant_key(now or datetime.now(UTC)) + timedelta(days=1)
    for rec in study.records:
        run = planned.get(rec.run_id)
        if run is None:
            report.add(
                "error",
                "unknown_run",
                f"Run {rec.run_id} is not in the plan (a record from another study or a pilot?). "
                "Analysis leaves it out.",
                rec.run_id,
            )
            continue
        for name in identity_conflicts(rec, run):
            report.add(
                "error",
                "condition_mismatch",
                f"Run {rec.run_id}: {name} is {getattr(rec, name)!r} but the plan says "
                f"{getattr(run, name)!r}. If the run deviated, set protocol_deviation "
                "instead of editing the condition. Analysis leaves this record out.",
                rec.run_id,
            )
        if rec.experiment_version != run.experiment_version:
            omitted = not rec.excluded or rec.execution_method == "official_api"
            report.add(
                "error" if omitted else "warning",
                "version_mismatch",
                f"Run {rec.run_id} has a different experiment_version from its planned run."
                + (" Analysis leaves it out." if omitted else ""),
                rec.run_id,
            )
        if api_definition_mismatch(rec, plan):
            report.add(
                "error",
                "api_definition_mismatch",
                f"Run {rec.run_id} was collected under a different API definition. "
                "Analysis and token totals omit it. Restore the matching record or plan.",
                rec.run_id,
            )
        elif rec.definition_sha256 and rec.definition_sha256 != plan.definition_sha256:
            hash_mismatch.append(rec)

        # The pre-registered prompt is the one in plan.json's snapshot; an edit of
        # experiment.yaml after planning must not move the baseline.
        expected_prompt = planned_prompt(plan, rec.task_id) or (
            definition.task(rec.task_id).prompt if rec.task_id in task_ids else None
        )
        if expected_prompt is not None and rec.prompt_text != expected_prompt:
            if _squash(rec.prompt_text) == _squash(expected_prompt):
                whitespace_only.append(rec.run_id)
            else:
                prompt_mismatch.append(rec.run_id)

        if not rec.new_conversation:
            report.add(
                "warning",
                "not_new_conversation",
                f"Run {rec.run_id} was not sent in a new conversation (protocol requires one).",
                rec.run_id,
            )

        for key, rule in invalid_confounders(rec, confounder_rules):
            if rule is None:
                report.add(
                    "error",
                    "unknown_confounder",
                    f"Run {rec.run_id}: confounder '{key}' is not declared in experiment.yaml.",
                    rec.run_id,
                )
            else:
                report.add(
                    "error",
                    "invalid_confounder_value",
                    f"Run {rec.run_id}: confounder '{key}' = {rec.confounders[key]!r}; allowed: "
                    f"{', '.join(rule.allowed_values)}.",
                    rec.run_id,
                )
        missing_conf = [c for c in confounder_rules if c not in rec.confounders]
        if missing_conf:
            report.add(
                "warning",
                "missing_confounder",
                f"Run {rec.run_id}: confounders not recorded: {', '.join(missing_conf)}.",
                rec.run_id,
            )

        if observed_client_version(rec.client_version, study.definition.execution_method) is None:
            report.add(
                "warning", "unknown_client_version", f"Run {rec.run_id}: client version unknown."
            )
        if instant_key(rec.timestamp) > future_limit:
            report.add(
                "warning",
                "future_timestamp",
                f"Run {rec.run_id}: timestamp {rec.timestamp.isoformat()} is in the future.",
                rec.run_id,
            )
        if rec.excluded:
            report.add(
                "info",
                "excluded_record",
                f"Run {rec.run_id} is excluded from the primary analysis (protocol deviation: "
                f"{rec.protocol_deviation}).",
                rec.run_id,
            )
    if hash_mismatch:
        report.add(
            "warning",
            "hash_mismatch",
            f"{len(hash_mismatch)} record(s) were collected under an experiment.yaml that "
            f"differs from the one in plan.json: {_listed([r.run_id for r in hash_mismatch])}. "
            + changed_since_planning(study, hash_mismatch),
        )
    if prompt_mismatch:
        report.add(
            "warning",
            "prompt_mismatch",
            "Prompt text differs from the task prompt (wording must be identical across runs): "
            f"{_listed(prompt_mismatch)}.",
        )
    if whitespace_only:
        report.add(
            "info",
            "prompt_whitespace",
            f"Prompt text differs from the task prompt only in whitespace: {_listed(whitespace_only)}.",
        )

    _check_dataset_level(study, report)
    _check_api_records(study, report)
    _check_grades(study, report)

    missing = [
        r.run_id for r in sorted(plan.runs, key=lambda r: r.sequence) if r.run_id not in seen
    ]
    report.n_missing = len(missing)
    if missing:
        report.add(
            "info",
            "missing_runs",
            f"{len(missing)} of {len(plan.runs)} planned runs have no record yet: {_listed(missing)}.",
        )
    return report


def _check_dataset_level(study: Study, report: ValidationReport) -> None:
    records = study.records
    if not records:
        return
    origins = {r.data_origin for r in records}
    registered = registered_definition(study.plan) or study.definition
    if len(origins) > 1:
        report.add(
            "error",
            "mixed_data_origin",
            "Synthetic and observed records are mixed in one study. Keep demo data separate.",
        )
    elif (registered.demo or study.definition.demo) and "observed" in origins:
        report.add("error", "mixed_data_origin", "A demo study must not contain observed records.")
    elif not registered.demo and "synthetic" in origins:
        report.add(
            "error",
            "mixed_data_origin",
            "Synthetic records found in a study registered without demo: true.",
        )

    method = study.definition.execution_method
    versions = Counter(observed_client_version(record.client_version, method) for record in records)
    versions.pop(None, None)
    if len(versions) > 1:
        ordered = sorted(records, key=lambda r: instant_key(r.timestamp))
        first_seen: dict[str, datetime] = {}
        for rec in ordered:
            version = observed_client_version(rec.client_version, method)
            if version is not None:
                first_seen.setdefault(version, rec.timestamp)
        listing = ", ".join(
            f"{v} (from {first_seen[v].date().isoformat()}, {versions[v]} runs)" for v in first_seen
        )
        report.add(
            "warning",
            "client_version_changed",
            f"Client version changed during the experiment: {listing}.",
        )

    methods = {r.latency_method for r in records if r.latency_method != "not_measured"}
    if len(methods) > 1:
        report.add(
            "warning",
            "mixed_latency_methods",
            f"Latency was measured with different methods ({', '.join(sorted(methods))}); "
            "they are summarised separately and never pooled.",
        )

    adherence = report.order
    if adherence is not None and adherence.share < 1:
        report.add(
            "warning" if adherence.share < ORDER_WARNING_BELOW else "info",
            "order_deviation",
            f"The planned random order was followed for {pct(adherence.share)} of run pairs "
            f"({adherence.discordant} of {adherence.pairs} pairs were done in the reverse "
            "order), considering only comparable recorded attempts with distinct timestamps. "
            "Time trends (app updates, practice, server load) can then differ "
            "between conditions.",
        )

    texts: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        if len(rec.response_text.strip()) >= 80:
            texts[_squash(rec.response_text)].append(rec.run_id)
    for run_ids in texts.values():
        if len(run_ids) > 1:
            report.add(
                "warning",
                "duplicate_response_text",
                f"Identical response text in runs {_listed(run_ids)} — check for a copy-paste mistake.",
            )


def _check_api_records(study: Study, report: ValidationReport) -> None:
    """official_api studies: API-reported values are present and consistent with the request."""
    definition = registered_definition(study.plan) or study.definition
    if definition.execution_method != "official_api":
        return
    duplicates = duplicate_api_response_runs(study)
    if duplicates:
        run_ids = [record.run_id for record in study.records if record.run_id in duplicates]
        report.add(
            "error",
            "duplicate_api_response",
            "Several included runs carry the same API response ID; all copies are left out "
            f"of analysis and manual grading: {_listed(run_ids)}.",
        )
    billing_duplicates = duplicate_api_response_runs(study, include_excluded=True)
    if billing_duplicates - duplicates:
        report.add(
            "warning",
            "duplicate_api_usage",
            "Several placed runs carry the same API response ID, including protocol deviations; "
            "all copies are omitted from token totals and remain unpriced in cost estimates. "
            "A unique protocol-included observation remains eligible for analysis: "
            f"{_listed([r.run_id for r in study.records if r.run_id in billing_duplicates])}.",
        )
    option_ids = {o.id for o in definition.selection_options}
    no_values: list[str] = []
    mismatch: list[str] = []
    models: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    for rec in study.records:
        reported = rec.api_reported
        if reported is None or not reported.has_values:
            no_values.append(rec.run_id)
            continue
        model = observed_api_text(reported.model)
        tier = observed_api_text(reported.service_tier)
        effort = observed_api_text(reported.reasoning_effort)
        if model is not None:
            models[model] += 1
        if tier is not None:
            tiers[tier] += 1
        if rec.model_selection in option_ids and effort is not None:
            requested = definition.option(rec.model_selection).reasoning_effort
            if effort != requested:
                mismatch.append(f"{rec.run_id} ({requested} → {effort})")
    if no_values:
        report.add(
            "warning",
            "missing_api_values",
            "Records without API-reported values in an official_api study (expected from "
            f"`mblab run-api`): {_listed(no_values)}.",
        )
    if mismatch:
        report.add(
            "warning",
            "api_effort_mismatch",
            "The reasoning effort echoed by the API differs from the one requested: "
            f"{_listed(mismatch)}.",
        )
    for code, what, counts in (
        ("api_model_changed", "model id", models),
        ("api_service_tier_changed", "service tier", tiers),
    ):
        if len(counts) > 1:
            listing = ", ".join(f"{k} ({n} runs)" for k, n in counts.most_common())
            report.add(
                "warning", code, f"The API reported more than one {what} in this study: {listing}."
            )


def _check_grades(study: Study, report: ValidationReport) -> None:
    records_by_id: dict[str, RunRecord] = {r.run_id: r for r in study.records}
    tasks = {t.id: t for t in study.definition.tasks}
    seen_pairs: Counter[tuple[str, str]] = Counter()
    material_hashes: dict[str, str] = {}
    grades_by_run: dict[str, list[ManualGrade]] = defaultdict(list)
    for grade in study.grades:
        grades_by_run[grade.run_id].append(grade)
        seen_pairs[(grade.run_id, grade.grader_id)] += 1
        rec = records_by_id.get(grade.run_id)
        if rec is None or rec.task_id not in tasks:
            report.add(
                "error", "grade_unknown_run", f"Grade for unknown run {grade.run_id}.", grade.run_id
            )
            continue
        task = tasks[rec.task_id]
        if task.scoring.method != "manual":
            report.add(
                "warning",
                "grade_for_automatic_task",
                f"Run {grade.run_id}: task {task.id} is scored automatically; the grade is ignored.",
                grade.run_id,
            )
        elif grade.max_points != task.scoring.max_points:
            report.add(
                "error",
                "grade_scale_mismatch",
                f"Run {grade.run_id}: grade uses max_points={rubric_points(grade.max_points)}, "
                f"task {task.id} uses {rubric_points(task.scoring.max_points)}. The grade is ignored.",
                grade.run_id,
            )
        elif grade.material_sha256 is not None:
            if grade.run_id not in material_hashes:
                material_hashes[grade.run_id] = grading_material_sha256(task, task.scoring, rec)
            if grade.material_sha256 != material_hashes[grade.run_id]:
                report.add(
                    "error",
                    "grade_material_mismatch",
                    f"Run {grade.run_id}: the task or response differs from the material used by "
                    f"grader {grade.grader_id}. The grade is ignored. Restore the original material, "
                    "or archive this study and regrade the corrected material in a working copy.",
                    grade.run_id,
                )
    for (run_id, grader), count in seen_pairs.items():
        if count > 1:
            report.add(
                "error",
                "duplicate_grade",
                f"Grader {grader} graded run {run_id} {count} times. "
                "Every copy from this grader is ignored until the duplicate is resolved.",
                run_id,
            )

    pending = [
        r.run_id
        for r in included_completions(study)
        if tasks[r.task_id].scoring.method == "manual"
        and not usable_manual_grades(
            r.run_id,
            tasks[r.task_id].scoring,
            grades_by_run[r.run_id],
            material_sha256=material_hashes.get(r.run_id),
        )
    ]
    if pending:
        report.add(
            "info",
            "pending_manual_grades",
            f"{len(pending)} response(s) await manual grading — run `mblab grade export`.",
        )
