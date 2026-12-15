"""Command-line interface: ``mblab``."""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, TypeVar
from urllib.parse import urlsplit

import pandas as pd
import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from mblab import api_runner, install_hint
from mblab.agreement import summarize_agreement
from mblab.analysis import LABEL_CLASSES, Analysis, AnalysisSettings, analyze
from mblab.api_trend import ApiTrend, summarize_api_trend
from mblab.benchmark import (
    BENCHMARK_INPUT_FILES,
    Benchmark,
    evaluate,
    is_benchmark_dir,
    prepare_reports,
    report_path,
    runs_frame,
    write_reports,
)
from mblab.benchmark_results import benchmark_results
from mblab.clipboard import copy_text, paste_text
from mblab.comparison import StudyComparison, compare_studies
from mblab.costs import estimate_costs
from mblab.csvcells import to_cell
from mblab.dataset_plugins import build_dataset_pack, list_dataset_plugins
from mblab.demo import DEMO_BANNER, create_demo_study
from mblab.exchange import import_file, merge_records, parse_timezone, write_template_csv
from mblab.formatting import (
    COMPARISON_STATUS,
    METRIC_NAMES,
    METRIC_UNITS,
    VERDICT_SHORT,
    agreement_cells,
    confidence_label,
    counted_rate,
    interval_text,
    method_text,
    metric_value,
    pct,
    pct_ci,
    position_text,
    seconds,
    tokens,
)
from mblab.grading import export_blind_sheet, import_blind_sheet
from mblab.manifest import (
    check_benchmark_manifest,
    check_manifest,
    create_benchmark_manifest,
    create_manifest,
)
from mblab.pilot import PILOT_BANNER, create_pilot_study, summarize_labels
from mblab.plan import generate_plan, registered_definition
from mblab.privacy import redact_text
from mblab.provenance import code_version
from mblab.rates import load_rate_card
from mblab.records import (
    build_record,
    condition_instructions,
    next_pending,
    parse_decimal,
    unplaced_records,
)
from mblab.replications import ReplicationSummary, summarize_replications
from mblab.report import (
    ReportComparison,
    compare_reports,
    render_report,
    saved_report_text,
    stable_report_inputs,
)
from mblab.schema import AnalysisPlan, PlannedRun, RunPlan, RunRecord
from mblab.stats import Interval
from mblab.study import (
    DEFAULT_TEMPLATE,
    DEFINITION_FILE,
    GRADES_FILE,
    PLAN_FILE,
    RECORDS_FILE,
    UNRECORDED_FILE,
    Study,
    StudyError,
    append_jsonl,
    atomic_output_path,
    atomic_write_bytes,
    atomic_write_text,
    available_templates,
    check_ledger_destinations,
    check_output_path,
    dump_json,
    format_validation_error,
    load_definition,
    parse_definition,
    save_plan,
    template_text,
    write_lock,
    write_output_bytes,
)
from mblab.task_pack import TaskPack, definition_with_pack, load_task_pack
from mblab.timestamps import estimate_sent_time, parse_aware_iso_time
from mblab.trend import Trend, summarize_trend
from mblab.validate import ValidationReport, validate_study, validation_summary

app = typer.Typer(
    help=(
        "Model Behavior Lab — does your AI actually behave as configured?\n\n"
        "Plan, record, validate, and analyse manual experiments on model-selection and "
        "reasoning-effort settings. Every command works on a study directory "
        "(--study / -s, default: current directory)."
    ),
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
    # Typer before 0.23 prints the local variables of every frame in a traceback, and a
    # local can hold the API key. Keep them out on every supported Typer version.
    pretty_exceptions_show_locals=False,
)
# emoji=False: run ids such as "pilot:B:T6:r1" contain ":B:", which Rich would print as 🅱.
console = Console(highlight=False, soft_wrap=True, emoji=False)
err_console = Console(stderr=True, highlight=False, soft_wrap=True, emoji=False)

F = TypeVar("F", bound=Callable[..., Any])

StudyOpt = Annotated[
    Path,
    typer.Option("--study", "-s", help="Study directory.", envvar="MBLAB_STUDY", show_default=True),
]
ConfidenceOpt = Annotated[
    str | None,
    typer.Option(
        metavar="FLOAT", help="Confidence level from 0.8 to 0.995 (default: experiment.yaml)."
    ),
]
SharedTasksOpt = Annotated[
    bool,
    typer.Option(
        "--shared-tasks",
        help="Also show equally weighted rates for tasks with eligible runs in every study.",
    ),
]
TrendTasksOpt = Annotated[
    bool,
    typer.Option(
        "--shared-tasks",
        help="Also show equal-weight task rates across all groups with a recorded label.",
    ),
]
TemplateOpt = Annotated[
    str, typer.Option(help=f"Experiment template ({', '.join(available_templates())}).")
]


def _errors(func: F) -> F:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except StudyError as exc:
            err_console.print(f"[bold red]error:[/] {escape(str(exc))}")
            raise typer.Exit(2) from None

    return wrapper  # type: ignore[return-value]


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"mblab {code_version().label()}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Model Behavior Lab."""


# -- helpers ---------------------------------------------------------------------


def _settings(s: Study, **overrides: Any) -> AnalysisSettings:
    """Use the working analysis settings and flag departures from the registration."""
    settings = AnalysisSettings.preregistered(s.definition, s.plan)
    given = {k: v for k, v in overrides.items() if v is not None}
    try:
        applied = AnalysisPlan.model_validate(given)
    except ValidationError as exc:
        raise StudyError(format_validation_error(exc)) from None
    settings = dataclasses.replace(settings, **applied.model_dump(exclude_unset=True))
    departures = settings.departures(s.definition, s.plan)
    if s.plan is not None and departures:
        err_console.print(
            "[yellow]warning:[/] not the pre-registered analysis ("
            + "; ".join(departures)
            + "). Results are labelled exploratory."
        )
    return settings


def _print_validation_summary(report: ValidationReport) -> None:
    counts = Counter(i.severity for i in report.issues)
    colour = "red" if counts["error"] else ("yellow" if counts["warning"] else "green")
    console.print(
        f"[{colour}]validation: {counts['error']} error(s), {counts['warning']} warning(s), "
        f"{counts['info']} note(s)[/] — details: mblab validate"
    )


def _show_run(study: Study, run: PlannedRun, total: int) -> str:
    definition = study.definition
    cond = definition.condition(run.condition_id)
    task = (registered_definition(study.plan) or definition).task(run.task_id)
    console.print(
        Text.assemble(
            (f"Run {run.run_id}", "bold"),
            f"  (#{run.sequence} of {total}, block {run.block})  task {task.id}: {task.title}",
        )
    )
    console.print(f"Condition {cond.id}: {cond.label or cond.display()}", markup=False)
    for number, step in enumerate(condition_instructions(definition, run), start=1):
        console.print(f"  {number}. {step}", markup=False)
    if task.prompt != definition.task(run.task_id).prompt:
        console.print(
            "The prompt in experiment.yaml has changed. Showing the registered prompt.",
            style="bold yellow",
        )
    console.print("----- prompt (send exactly this) -----", style="dim")
    console.print(task.prompt, markup=False)
    console.print("----- end of prompt -----", style="dim")
    return task.prompt


def _warn_unreadable(s: Study) -> None:
    bad = [e for e in s.load_errors if e.file == RECORDS_FILE]
    if bad:
        err_console.print(
            f"[yellow]warning:[/] records.jsonl has {len(bad)} unreadable line(s) (line "
            f"{', '.join(str(e.line) for e in bad)}). Saving keeps them as they are; fix or "
            "remove them (`mblab validate` shows why)."
        )


def _latest(records: list[RunRecord]) -> RunRecord | None:
    if not records:
        return None
    return max(records, key=lambda r: (r.recorded_at or r.timestamp, r.timestamp))


def _read_multiline() -> str:
    console.print("Paste the response text, then enter a line containing only '.'")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == ".":
            break
        lines.append(line)
    return "\n".join(lines)


def _choose(question: str, choices: list[str], default: str | None) -> str:
    """Ask until the answer is one of ``choices``; with no default, an answer is required."""
    while True:
        value = typer.prompt(f"{question} ({'/'.join(choices)})", default=default).strip()
        if value in choices:
            return value
        err_console.print(f"[red]Choose one of: {', '.join(choices)}[/]")


def _prompt_stopwatch() -> tuple[float | None, datetime]:
    """Read the optional measurement and derive a default send time."""
    while True:
        text = typer.prompt(
            "Stopwatch seconds (blank if not measured)", default="", show_default=False
        ).strip()
        now = datetime.now().astimezone().replace(microsecond=0)
        if not text:
            return None, now
        try:
            seconds = parse_decimal(text, "stopwatch seconds", measurement=True)
            return seconds, estimate_sent_time(seconds, now)
        except ValueError as exc:
            err_console.print(str(exc), style="red", markup=False)


# -- commands: setup ---------------------------------------------------------------------


@app.command()
@_errors
def init(
    directory: Annotated[Path, typer.Argument(help="Directory to create the study in.")],
    template: TemplateOpt = DEFAULT_TEMPLATE,
    force: Annotated[bool, typer.Option(help="Overwrite an existing experiment.yaml.")] = False,
    task_pack: Annotated[
        Path | None,
        typer.Option("--task-pack", help="Replace the template tasks with a local JSON task pack."),
    ] = None,
) -> None:
    """Create a study directory with an experiment definition to edit."""
    text = template_text(template)
    parsed = parse_definition(text, template)
    if task_pack is not None:
        parsed = definition_with_pack(parsed, load_task_pack(task_pack))
        text = yaml.safe_dump(parsed.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / DEFINITION_FILE
        with write_lock(directory, "init"):
            if task_pack is not None:
                if task_pack.resolve() == target.resolve():
                    raise StudyError(
                        "The task pack and output experiment.yaml must be separate files."
                    )
                study_data = (PLAN_FILE, RECORDS_FILE, GRADES_FILE, UNRECORDED_FILE)
                if any(
                    (directory / name).exists() or (directory / name).is_symlink()
                    for name in study_data
                ):
                    raise StudyError(
                        "Task packs require a fresh or unplanned study without records or grades."
                    )
            try:
                atomic_write_text(target, text, overwrite=force)
            except FileExistsError:
                raise StudyError(f"{target} already exists (use --force to overwrite)") from None
    except OSError as exc:
        raise StudyError(f"Could not initialize {directory}: {exc}") from None
    console.print(f"Created {target}")
    console.print("Next steps:")
    if parsed.execution_method == "official_api":
        console.print(
            f"  1. Edit {target}: set `api.model` and the reasoning_effort values it accepts. "
            "Settle the definition before sending any request."
        )
        console.print(f"  2. mblab plan -s {directory}")
        console.print(f"  3. mblab run-api -s {directory} --dry-run   (free preview)")
        return
    console.print(
        f"  1. Edit {target}: set `platform`, and copy the option labels exactly as your "
        "client shows them. Settle the definition before collecting data."
    )
    console.print(f"  2. mblab plan -s {directory}")


@app.command()
@_errors
def pilot(
    study: StudyOpt = Path("."),
    out: Annotated[
        Path | None, typer.Option(help="Pilot study directory (default: <study>-pilot).")
    ] = None,
    repetitions: Annotated[
        int, typer.Option(min=1, max=100, help="Repetitions in the pilot (one block = 1).")
    ] = 1,
    force: Annotated[
        bool,
        typer.Option(
            help="Use a directory with unrelated files or refresh a matching unrecorded pilot."
        ),
    ] = False,
) -> None:
    """Create a separate pilot study from a study's definition, to try the protocol first."""
    s, target = create_pilot_study(study, out, repetitions, force)
    api = s.definition.execution_method == "official_api"
    banner = (
        "PILOT DATA — a separate study for rehearsing the API protocol." if api else PILOT_BANNER
    )
    console.print(banner, style="bold yellow")
    console.print(
        f"Created {target}: {len(s.require_plan().runs)} runs "
        f"({len(s.definition.conditions)} conditions x {len(s.definition.tasks)} tasks x "
        f"{repetitions}).",
        markup=False,
    )
    directory = shlex.quote(str(target))
    if api:
        console.print("Preview the first planned request offline.")
        console.print(f"  mblab run-api -s {directory} --limit 1 --dry-run", markup=False)
        return
    console.print("For each pilot run, copy the prompt and record the response.")
    console.print(f"  mblab next -s {directory} --copy", markup=False)
    console.print(f"  mblab record -s {directory}", markup=False)
    console.print("After the pilot, review the displayed labels.")
    console.print(f"  mblab labels -s {directory}", markup=False)
    console.print(
        f"Update option labels and observed_label_aliases in {study / DEFINITION_FILE} "
        "before planning the main study. Keep the pilot directory as a record of how they "
        "were chosen.",
        markup=False,
    )


@app.command()
@_errors
def labels(
    study: StudyOpt = Path("."),
    json_output: Annotated[
        bool, typer.Option("--json", help="Print label counts, locations and coverage as JSON.")
    ] = False,
) -> None:
    """List verbatim displayed labels from records that match the manual UI plan."""
    inventory = summarize_labels(Study.load(study))
    if json_output:
        typer.echo(dump_json(dataclasses.asdict(inventory)), nl=False)
        return
    if inventory.synthetic_data:
        console.print(
            "SYNTHETIC DATA — the study was marked as a demo or contains synthetic records.",
            style="bold red",
        )
    if inventory.pilot:
        console.print(PILOT_BANNER, style="bold yellow")
    elif inventory.readable_rows:
        err_console.print(
            "[yellow]warning:[/] this is not a pilot study. Changing labels or aliases after "
            "seeing this study's data is a post-hoc change; `mblab validate` will flag it. "
            "Use `mblab pilot` to choose them before collecting."
        )
    if inventory.definition_changed_since_plan:
        console.print(
            "The definition changed after planning. Option matches use the current labels and aliases."
        )
    if inventory.unplaced_rows or inventory.unreadable_rows:
        console.print(
            f"Skipped {inventory.unplaced_rows} unplaced and {inventory.unreadable_rows} unreadable "
            "record row(s). See mblab validate for details."
        )
    if not inventory.labels:
        console.print(
            f"No displayed labels recorded ({inventory.runs_without_label} run(s) without one)."
        )
        return
    missing_locations = any(item.missing_location_runs for item in inventory.labels)
    table = Table("label (verbatim)", "runs", "conditions", "where shown")
    if missing_locations:
        table.add_column("location missing")
    table.add_column("matches option")
    for item in inventory.labels:
        table.add_row(
            Text(item.text),
            str(item.runs),
            Text(", ".join(f"{k} ({v})" for k, v in item.conditions.items())),
            Text(", ".join(f"{k} ({v})" for k, v in item.locations.items()) or "—"),
            *([str(item.missing_location_runs)] if missing_locations else []),
            Text(", ".join(item.matches) or "none (not a label or alias yet)"),
        )
    console.print(table)
    console.print(f"{inventory.runs_without_label} run(s) had no displayed label.")
    if any(not item.matches for item in inventory.labels):
        console.print(
            "Texts that match no option are reported as 'unrecognized'. If one is the name the "
            "client shows for an option, add it to that option's observed_label_aliases in the "
            "main study's experiment.yaml before planning it."
        )


@app.command()
@_errors
def plan(
    study: StudyOpt = Path("."),
    seed: Annotated[int | None, typer.Option(help="Override the seed in experiment.yaml.")] = None,
    force: Annotated[bool, typer.Option(help="Replace an existing plan.json.")] = False,
    show: Annotated[int, typer.Option(help="How many runs of the order to print.")] = 12,
) -> None:
    """Generate the randomized run order (plan.json) from experiment.yaml."""
    definition_path = study / DEFINITION_FILE
    if not study.is_dir():
        raise StudyError(f"{definition_path} not found — run `mblab init` first or pass --study")
    plan_path = study / PLAN_FILE
    with write_lock(study, "plan"):
        current = Study.load(study)
        definition = current.definition
        conflict = (
            f"{plan_path} already exists. Regenerating can change the run order; "
            "use --force only if that is intended."
        )
        if current.plan is not None and not force:
            raise StudyError(conflict)
        if current.records or current.grades or current.unrecorded_attempts or current.load_errors:
            raise StudyError(
                "Data is already recorded in the study's records, grades or API attempt log. "
                "Keep the original plan.json, or restore it from backup if it is missing. "
                "Start a new study directory to register a different plan."
            )
        new_plan = generate_plan(definition, seed=seed)
        try:
            save_plan(new_plan, plan_path, overwrite=force)
        except FileExistsError:
            raise StudyError(conflict) from None
        except OSError as exc:
            raise StudyError(f"Could not write {plan_path}: {exc}") from None
    console.print(
        f"Wrote {plan_path}: {len(new_plan.runs)} runs = {len(definition.conditions)} conditions "
        f"x {len(definition.tasks)} tasks x {definition.repetitions} repetitions "
        f"(seed {new_plan.seed}, {new_plan.strategy})."
    )
    console.print(f"Definition hash: {new_plan.definition_sha256[:16]}…")
    table = Table("#", "run id", "default", "per-message", "task")
    for run in new_plan.runs[: max(show, 0)]:
        table.add_row(
            str(run.sequence),
            run.run_id,
            definition.option_label(run.model_selection),
            definition.option_label(run.message_override),
            run.task_id,
        )
    if show > 0:
        console.print(table)
    console.print(f"Next: mblab next -s {study} --copy")


# -- commands: collection ---------------------------------------------------------------


@app.command()
@_errors
def status(study: StudyOpt = Path(".")) -> None:
    """Show collection progress and the next run."""
    s = Study.load(study)
    plan_ = s.require_plan()
    definition = s.definition
    registered = registered_definition(plan_) or definition
    console.print(
        Text.assemble(
            (definition.title, "bold"),
            f" — {registered.experiment_id} v{registered.experiment_version}"
            f" ({registered.execution_method}, {registered.platform})",
        )
    )
    if s.is_synthetic():
        console.print(f"[bold red]{DEMO_BANNER}[/]")
    if s.is_pilot():
        console.print(f"[bold yellow]{PILOT_BANNER}[/]")
    api = definition.execution_method == "official_api"
    held = api_runner.held_runs(s)
    plan_runs = plan_.by_run_id()
    recorded_ids = s.recorded_run_ids() & plan_runs.keys()
    recorded = Counter(plan_runs[run_id].condition_id for run_id in recorded_ids)
    unplaced_ids = {run_id for ids in unplaced_records(s).values() for run_id in ids}
    excluded = Counter(
        r.condition_id for r in s.records if r.excluded and r.run_id not in unplaced_ids
    )
    held_by_condition = Counter(r.condition_id for r in held.runs)
    planned = Counter(r.condition_id for r in plan_.runs)
    table = Table(
        "condition", "default", "per-message", "recorded", "excluded", *(["held"] if api else [])
    )
    for cond in registered.conditions:
        table.add_row(
            Text(cond.id),
            Text(registered.option_label(cond.model_selection)),
            Text(registered.option_label(cond.message_override)),
            f"{recorded[cond.id]}/{planned[cond.id]}",
            str(excluded[cond.id]),
            *([str(held_by_condition[cond.id])] if api else []),
        )
    console.print(table)
    console.print(f"Recorded {len(recorded_ids)} of {len(plan_.runs)} planned runs.")
    if len(s.records) != len(recorded_ids):
        console.print(
            f"Readable record rows: {len(s.records)} (includes duplicate or unplanned IDs)."
        )
    _print_held(held)
    try:
        nxt = _next_run(s, held)
    except StudyError as exc:
        err_console.print(f"[yellow]Collection blocked:[/] {escape(str(exc))}")
    else:
        if nxt is None:
            console.print(_nothing_next(s, plan_))
        elif api:
            command = shlex.join(["mblab", "run-api", "-s", str(study)])
            console.print(
                f"Next run: #{nxt.sequence} {nxt.run_id} — send it with {command} "
                "(preview: --dry-run)",
                markup=False,
            )
        else:
            command = shlex.join(["mblab", "next", "-s", str(study), "--copy"])
            console.print(f"Next run: #{nxt.sequence} {nxt.run_id} — {command}", markup=False)
    _print_validation_summary(validate_study(s))


def _print_held(held: api_runner.HeldRuns) -> None:
    """Runs `run-api` holds back, so `status` and `next` point where `run-api` goes."""
    if held.runs:
        console.print(f"[yellow]Held back:[/] {escape(held.describe())}")


def _next_run(s: Study, held: api_runner.HeldRuns) -> PlannedRun | None:
    if s.definition.execution_method == "official_api":
        return api_runner.next_to_send(s, held)
    s.require_observed_collection()
    return next_pending(s.require_collection_plan(), s.recorded_run_ids())


def _nothing_next(s: Study, plan_: RunPlan) -> str:
    if len(s.recorded_run_ids() & {r.run_id for r in plan_.runs}) == len(plan_.runs):
        return "All planned runs are recorded."
    return "No run is left to send: every planned run without a record is held back (see above)."


@app.command("next")
@_errors
def next_run(
    study: StudyOpt = Path("."),
    copy: Annotated[bool, typer.Option("--copy", help="Copy the prompt to the clipboard.")] = False,
) -> None:
    """Show the next pending run: what to set in the client and the exact prompt."""
    s = Study.load(study)
    plan_ = s.require_plan()
    held = api_runner.held_runs(s)
    _print_held(held)
    run = _next_run(s, held)
    if run is None:
        console.print(_nothing_next(s, plan_))
        return
    prompt = _show_run(s, run, len(plan_.runs))
    if copy:
        if copy_text(prompt):
            console.print("[green]Prompt copied to the clipboard.[/]")
        else:
            console.print("[yellow]No clipboard tool found; copy the prompt above by hand.[/]")
    if s.definition.execution_method == "official_api":
        command = shlex.join(["mblab", "run-api", "-s", str(study)])
        console.print(f"Send it: {command}   (preview: --dry-run)", markup=False)
    else:
        command = shlex.join(["mblab", "record", "-s", str(study), "--run-id", run.run_id])
        console.print(f"After the response: {command}", markup=False)


@app.command()
@_errors
def record(
    study: StudyOpt = Path("."),
    run_id: Annotated[
        str | None, typer.Option(help="Run to record (default: next pending run).")
    ] = None,
    response_file: Annotated[
        Path | None, typer.Option(help="Read the response text from a file.")
    ] = None,
    paste: Annotated[
        bool, typer.Option("--paste", help="Read the response text from the clipboard.")
    ] = False,
    copy_prompt: Annotated[
        bool, typer.Option(help="Copy the prompt to the clipboard first.")
    ] = True,
    replace: Annotated[bool, typer.Option(help="Replace an existing record for this run.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Save without asking.")] = False,
) -> None:
    """Interactively record one observed run (you type what the client showed)."""
    s = Study.load(study)
    if s.definition.execution_method == "official_api":
        raise StudyError(
            "this is an official_api study; its records are written by `mblab run-api`, "
            "not typed in"
        )
    plan_ = s.require_collection_plan()
    s.require_observed_collection()
    _warn_unreadable(s)
    if run_id:
        run = plan_.by_run_id().get(run_id)
        if run is None:
            raise StudyError(f"run {run_id!r} is not in the plan")
    else:
        run = next_pending(plan_, s.recorded_run_ids())
        if run is None:
            console.print("All planned runs are recorded.")
            return
    if run.run_id in s.recorded_run_ids() and not replace:
        raise StudyError(f"run {run.run_id} already has a record (use --replace to overwrite)")

    prompt_text = _show_run(s, run, len(plan_.runs))
    if copy_prompt and not (response_file or paste) and copy_text(prompt_text):
        console.print("[green]Prompt copied to the clipboard.[/]")

    prev = _latest(s.records)
    status_ = _choose(
        "Response status", ["completed", "error", "refused", "incomplete"], "completed"
    )
    if response_file:
        response_text = response_file.read_text(encoding="utf-8")
    elif paste:
        pasted = paste_text()
        if pasted is None:
            raise StudyError("could not read the clipboard; use --response-file instead")
        response_text = pasted
        console.print(f"Read {len(response_text)} characters from the clipboard.")
    else:
        response_text = _read_multiline()

    label = typer.prompt(
        "Model label displayed by the client (blank if none)", default="", show_default=False
    )
    location = ""
    if label.strip():
        location = typer.prompt(
            "Where was the label displayed?",
            default=(prev.observed_label_location if prev else None) or "",
            show_default=bool(prev and prev.observed_label_location),
        )
    thinking = _choose("Thinking indicator", ["shown", "not_shown", "unknown"], "unknown")
    thinking_text = ""
    if thinking == "shown":
        thinking_text = typer.prompt(
            "Thinking text exactly as shown (e.g. 'Thought for 1m 12s'; blank if none)",
            default="",
            show_default=False,
        )
    latency, sent_default = _prompt_stopwatch()
    while True:
        sent_text = typer.prompt("Time sent (ISO 8601)", default=sent_default.isoformat())
        try:
            sent_at = parse_aware_iso_time(sent_text)
            break
        except ValueError as exc:
            err_console.print(str(exc), style="red", markup=False)
    client_version = typer.prompt(
        "Client (app) version", default=(prev.client_version if prev else "unknown")
    )
    confounders: dict[str, str] = {}
    for conf in s.definition.confounders:
        # A per-run observation (a tool used, a notice shown) is never carried over from
        # the previous run: pressing Enter must not record what happened last time.
        default = (
            None
            if conf.per_run
            else (prev.confounders.get(conf.id) if prev else None)
            or ("unknown" if "unknown" in conf.allowed_values else conf.allowed_values[0])
        )
        confounders[conf.id] = _choose(conf.question, conf.allowed_values, default)
    new_conversation = typer.confirm("Was this a new conversation?", default=True)
    deviation = typer.prompt("Protocol deviation (blank if none)", default="", show_default=False)
    notes = typer.prompt("Notes (blank if none)", default="", show_default=False)
    recorded_by = typer.prompt(
        "Recorder id (pseudonym, blank to skip)",
        default=(prev.recorded_by if prev else None) or "",
        show_default=bool(prev and prev.recorded_by),
    )

    try:
        rec = build_record(
            run,
            s.definition,
            plan_,
            prompt_text=prompt_text,
            client_version=client_version,
            timestamp=sent_at,
            response_status=status_,
            response_text=response_text,
            observed_model_label=label,
            observed_label_location=location,
            thinking_indicator=thinking,
            thinking_text=thinking_text,
            latency_seconds=latency,
            latency_method="manual_stopwatch" if latency is not None else "not_measured",
            new_conversation=new_conversation,
            confounders=confounders,
            protocol_deviation=deviation,
            notes=notes,
            recorded_by=recorded_by,
        )
    except ValidationError as exc:
        raise StudyError(f"record not saved: {format_validation_error(exc)}") from None

    console.print(
        f"Run {rec.run_id}: status={rec.response_status}, {len(rec.response_text)} chars, "
        f"label={rec.observed_model_label or '—'}, thinking={rec.thinking_indicator}"
        f"{f' ({rec.thinking_seconds:g}s)' if rec.thinking_seconds is not None else ''}, "
        f"latency={'—' if rec.latency_seconds is None else f'{rec.latency_seconds:g}s'}",
        markup=False,
    )
    if not yes and not typer.confirm("Save this record?", default=True):
        console.print("Not saved.")
        raise typer.Exit(1)
    try:
        merged = merge_records(s, [rec], replace=replace, dry_run=False)
        if merged.conflicts:
            raise StudyError(
                f"run {rec.run_id} was recorded by another command while you were typing, so "
                "nothing was saved."
            )
    except StudyError as exc:
        exports = s.root / "exports"
        exports.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=exports,
            prefix="unsaved-",
            suffix=".jsonl",
            delete=False,
        ) as handle:
            handle.write(rec.model_dump_json() + "\n")
            unsaved = Path(handle.name)
        raise StudyError(
            f"{exc} Your entry is in {unsaved}. Review it against the current study before "
            f"retrying `mblab import {unsaved} -s {study}` (with --replace if needed)."
        ) from exc
    console.print(f"Saved to {s.records_path}.", style="green", markup=False)
    _warn_unreadable(s)
    nxt = next_pending(plan_, s.recorded_run_ids() | {rec.run_id})
    if nxt:
        command = shlex.join(["mblab", "next", "-s", str(study), "--copy"])
        console.print(f"Next: {command}   (#{nxt.sequence} {nxt.run_id})", markup=False)


def _api_outcome_line(outcome: api_runner.RunOutcome, total: int) -> str:
    rec, rep = outcome.record, outcome.record.api_reported
    tokens = "—" if rep is None or rep.reasoning_tokens is None else f"{rep.reasoning_tokens:,}"
    retried = f", after {outcome.failed_attempts} retry(ies)" if outcome.failed_attempts else ""
    return (
        f"#{outcome.run.sequence}/{total} {rec.run_id}: {rec.response_status}, "
        f"{seconds(rec.latency_seconds)}, reasoning tokens {tokens}{retried}"
    )


@app.command("run-api")
@_errors
def run_api(
    study: StudyOpt = Path("."),
    limit: Annotated[
        int | None, typer.Option(min=1, help="Send at most N pending runs, in plan order.")
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print what would be sent. Sends nothing, writes nothing."),
    ] = False,
    min_interval: Annotated[
        float, typer.Option(min=0, help="Minimum seconds between request starts (rate limit).")
    ] = 1.0,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Send without asking first.")] = False,
    resend_run: Annotated[
        list[str] | None,
        typer.Option(
            "--resend-run",
            metavar="RUN_ID",
            help="Send only this held run. A new request may incur another charge.",
        ),
    ] = None,
    resend_unrecorded: Annotated[
        bool,
        typer.Option(
            help="Also send runs held in api-unrecorded.jsonl after an earlier attempt that "
            "may have been billed. Sending a new request may incur another charge."
        ),
    ] = False,
) -> None:
    """Send pending runs of an official_api study through the OpenAI Responses API.

    Reads the key from OPENAI_API_KEY only and never stores it. Each request is billed by
    the provider. Runs that already have a record are skipped, so re-running resumes.
    """
    if resend_run and (len(resend_run) != 1 or resend_unrecorded):
        raise StudyError("Use --resend-run once and separately from --resend-unrecorded.")
    api_runner.check_min_interval(min_interval)
    s = Study.load(study)
    plan_ = api_runner.check_api_study(s)
    d = s.definition
    assert d.api is not None
    held = s.unrecorded_attempts.keys() - s.recorded_run_ids()
    if resend_run:
        target = resend_run[0]
        if target not in held:
            raise StudyError(
                "--resend-run requires a held run without a saved record. Check mblab api-review."
            )
        runs = [plan_.by_run_id()[target]]
        scope = "One held run selected"
        err_console.print(
            f"[yellow]warning:[/] Resending {escape(target)} may incur another charge."
        )
    else:
        all_pending = api_runner.pending_runs(
            plan_, s.recorded_run_ids(), held=frozenset() if resend_unrecorded else held
        )
        runs = all_pending[:limit] if limit else all_pending
        scope = f"{len(all_pending)} of {len(plan_.runs)} planned runs pending"
        if held:
            included = sum(run.run_id in held for run in runs)
            advice = (
                f"{included} held run(s) in this batch may incur another charge."
                if included
                else "They are held back. Review them with mblab api-review before resending."
            )
            err_console.print(
                f"[yellow]warning:[/] {len(held)} run(s) have a possibly billed attempt without "
                f"a saved record (see {api_runner.UNRECORDED_FILE}): {escape(', '.join(sorted(held)))}. "
                + advice
            )
    if not runs:
        console.print("No runs to send: every planned run is recorded or held back.")
        return
    efforts = Counter(d.option(r.model_selection).reasoning_effort for r in runs)
    console.print(
        f"{scope}. This would send {len(runs)} request(s) to "
        f"model {d.api.model} (reasoning.effort: "
        + ", ".join(f"{e} ×{n}" for e, n in efforts.items())
        + f"), store=false, max_output_tokens={d.api.max_output_tokens or 'not set'}."
    )
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    if base_url:
        host = urlsplit(base_url).hostname or "?"
        err_console.print(
            f"[yellow]warning:[/] OPENAI_BASE_URL is set; the SDK will send requests to {host}. "
            "Make sure that is the provider's official endpoint."
        )
    if dry_run:
        table = _comparison_table("#", "run id", "reasoning.effort", "task", "prompt chars")
        for run in runs:
            table.add_row(
                str(run.sequence),
                Text(run.run_id),
                str(d.option(run.model_selection).reasoning_effort),
                Text(run.task_id),
                str(len(d.task(run.task_id).prompt)),
            )
        console.print(table)
        console.print("Request body of the first run (the others differ only in input and effort):")
        console.print(dump_json(api_runner.build_request(d, runs[0])), markup=False)
        key = "is set" if api_runner.api_key_is_set() else "is NOT set (a real run needs it)"
        console.print(
            f"Dry run: nothing was sent and nothing was written. {api_runner.API_KEY_ENV} {key}."
        )
        console.print(
            "Each real request is billed by the provider for input and output tokens, reasoning "
            "tokens included. After collection, use mblab cost with your token rates."
        )
        return

    sdk = api_runner.load_sdk()
    client = api_runner.make_client(sdk)
    if not yes and not typer.confirm(
        f"Send {len(runs)} request(s), billed to the account of the API key?", default=False
    ):
        console.print("Nothing was sent.")
        raise typer.Exit(1)

    def on_retry(run: PlannedRun, message: str, delay: float) -> None:
        err_console.print(f"[yellow]{run.run_id}: {message} — retrying in {delay:g} s[/]")

    try:
        result = api_runner.send_runs(
            s,
            runs,
            client=client,
            sdk=sdk,
            min_interval=min_interval,
            on_record=lambda o: console.print(_api_outcome_line(o, len(plan_.runs)), markup=False),
            on_retry=on_retry,
            resend_unrecorded=resend_unrecorded or bool(resend_run),
        )
    except KeyboardInterrupt as exc:
        err_console.print(
            str(exc)
            if isinstance(exc, api_runner.InterruptedRequest)
            else "Interrupted. Use `mblab status` to review collection progress before resuming.",
            markup=False,
        )
        raise typer.Exit(130) from None
    console.print(f"Recorded {len(result.recorded)} run(s) to {s.records_path}.")
    if result.skipped:
        console.print(
            f"Skipped {len(result.skipped)} run(s) with a saved record or changed attempt history: "
            + ", ".join(r.run_id for r in result.skipped)
        )
    if result.stopped_at is not None:
        raise StudyError(
            f"stopped at run {result.stopped_at.run_id}: {result.stop_reason}. "
            "Run the command again to resume."
        )
    _print_validation_summary(validate_study(Study.load(study)))


@app.command()
@_errors
def template(
    study: StudyOpt = Path("."),
    out: Annotated[
        Path | None,
        typer.Option(help="Output CSV path (default: <study>/exports/entry-template.csv)."),
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Replace an existing CSV whose contents differ from the template.")
    ] = False,
) -> None:
    """Write a CSV with one row per planned run, for entering results in a spreadsheet."""
    s = Study.load(study)
    target = out or study / "exports" / "entry-template.csv"
    count = write_template_csv(s, target, force=force)
    registered = registered_definition(s.plan)
    if registered:
        current = {t.id: t.prompt for t in s.definition.tasks}
        if any(t.prompt != current.get(t.id) for t in registered.tasks):
            console.print(
                "Prompts in experiment.yaml have changed. The sheet uses the registered prompts.",
                style="bold yellow",
            )
    command = shlex.join(["mblab", "import", str(target), "-s", str(study)])
    console.print(f"Wrote {target} ({count} rows). Fill in rows, then run:", markup=False)
    console.print(command, markup=False)
    console.print(
        "Timestamps need a UTC offset (2026-11-20T14:03:00+09:00) or pass --default-tz to import."
    )


@app.command("import")
@_errors
def import_(
    file: Annotated[Path, typer.Argument(help="CSV (template format), JSON array, or JSON lines.")],
    study: StudyOpt = Path("."),
    replace: Annotated[bool, typer.Option(help="Replace records that already exist.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Check the file without saving anything.")] = False,
    literal_entry_text: Annotated[
        bool,
        typer.Option(
            "--literal-entry-text",
            help="Keep leading apostrophes in observer-entered cells of a CSV without template hashes.",
        ),
    ] = False,
    default_tz: Annotated[
        str | None,
        typer.Option(
            help="Time zone for CSV timestamps without an offset, e.g. +09:00 or Asia/Seoul. "
            "Repeated or skipped local times need to be checked and given an explicit offset."
        ),
    ] = None,
) -> None:
    """Import observations. All rows must be valid, or nothing is imported."""
    s = Study.load(study)
    s.require_collection_plan()
    if not file.exists():
        raise StudyError(f"{file} not found")
    if literal_entry_text and file.suffix.lower() != ".csv":
        raise StudyError("--literal-entry-text requires a CSV entry sheet")
    result = import_file(s, file, parse_timezone(default_tz), literal_entry_text=literal_entry_text)
    if result.errors:
        for err in result.errors:
            err_console.print(f"[red]{escape(err)}[/]")  # errors quote file values
        raise StudyError(f"{len(result.errors)} invalid row(s); nothing was imported")
    merged = merge_records(s, result.records, replace=replace, dry_run=dry_run)
    if merged.conflicts:
        raise StudyError(
            "records already exist for: "
            + ", ".join(merged.conflicts)
            + " (use --replace to overwrite them); nothing was imported"
        )
    verb = "Would import" if dry_run else "Imported"
    console.print(
        f"{verb} {len(merged.added)} new and {len(merged.replaced)} replaced record(s); "
        f"skipped {result.skipped_blank} unfilled row(s)."
    )
    if merged.unreadable_kept:
        err_console.print(
            f"[yellow]warning:[/] records.jsonl has {len(merged.unreadable_kept)} unreadable "
            f"line(s) (line {', '.join(map(str, merged.unreadable_kept))}). They were kept as "
            "they are; fix or remove them (`mblab validate` shows why)."
        )
    if merged.replaced and not dry_run:
        console.print(f"The previous file was kept as {s.records_path}.bak.")
    if not dry_run:
        _print_validation_summary(validate_study(Study.load(study)))


@app.command()
@_errors
def validate(
    study: StudyOpt = Path("."),
    strict: Annotated[bool, typer.Option(help="Exit with an error on warnings too.")] = False,
    quiet: Annotated[bool, typer.Option(help="Hide informational notes in text output.")] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print validation status, coverage and issue counts as JSON."),
    ] = False,
) -> None:
    """Check the definition, plan, records, and grades for errors and protocol problems."""
    try:
        s = Study.load(study)
    except StudyError as exc:
        if not json_output:
            raise StudyError(redact_text(str(exc))) from None
        report = None
    else:
        report = validate_study(s)
    summary = validation_summary(report, strict=strict)
    if json_output:
        typer.echo(dump_json(summary), nl=False)
    if report is None:
        raise typer.Exit(2)
    if not json_output:
        _print_validation_details(report, quiet=quiet)
    if summary["status"] == "failed":
        raise typer.Exit(1)


def _print_validation_details(report: ValidationReport, *, quiet: bool) -> None:
    style = {"error": "bold red", "warning": "yellow", "info": "dim"}
    for issue in report.issues:
        if quiet and issue.severity == "info":
            continue
        console.print(
            f"[{style[issue.severity]}]{issue.severity:7}[/] {issue.code}: {escape(issue.message)}",
        )
    console.print(
        f"planned {report.n_planned}, recorded {report.n_records}, missing {report.n_missing}, "
        f"excluded {report.n_excluded}"
    )
    _print_validation_summary(report)


# -- commands: analysis -----------------------------------------------------------------


def _print_condition_table(a: Analysis) -> None:
    conf = confidence_label(a.settings.confidence)
    api = a.definition.execution_method == "official_api"
    table = Table(
        "cond",
        *(["setting"] if api else ["default", "per-message"]),
        "scored",
        "accuracy",
        f"{conf} CI",
        "success",
        "format fail",
        f"median time ({method_text(a.primary_latency_method)})",
        "median reasoning tokens" if api else "thinking shown",
        title="Conditions",
    )
    api_by = a.api.set_index("condition_id") if api else None
    for row in a.conditions.itertuples():
        if api_by is not None:
            rep = api_by.loc[row.condition_id]
            last = f"{tokens(rep.reasoning_tokens_median)} (n={rep.reasoning_tokens_n})"
        else:
            last = f"{pct(row.thinking_shown_rate)} (n={row.thinking_known_n})"
        table.add_row(
            row.condition_id,
            *([row.model_selection] if api else [row.model_selection, row.message_override]),
            f"{row.n_scored}",
            pct(row.accuracy),
            pct_ci(row.accuracy_low, row.accuracy_high),
            counted_rate(row.n_correct, row.success_denominator, row.success_rate),
            str(row.n_format_failures),
            f"{seconds(row.latency_median)} (n={row.latency_n})",
            last,
        )
    console.print(table)


def _print_api_table(a: Analysis) -> None:
    table = Table(
        "cond",
        "effort sent",
        "API values",
        "model id(s) reported",
        "echo missing / mismatch",
        "incomplete",
        "reasoning tokens median [Q1–Q3]",
        "input / output tokens (usage n)",
        title="Values reported by the API (as returned, not verified)",
    )
    for r in a.api.itertuples():
        table.add_row(
            r.condition_id,
            r.requested_effort or "—",
            f"{r.n_api_values}/{r.n_included}",
            ", ".join(f"{k} ({v})" for k, v in sorted(r.models.items())) or "—",
            f"{r.n_effort_missing} / {r.n_effort_mismatch}",
            ", ".join(f"{k} ({v})" for k, v in sorted(r.incomplete_reasons.items())) or "—",
            f"{tokens(r.reasoning_tokens_median)} [{tokens(r.reasoning_tokens_q1)}–"
            f"{tokens(r.reasoning_tokens_q3)}]",
            f"{tokens(r.input_tokens_sum)} / {tokens(r.output_tokens_sum)} (n={r.usage_n})",
        )
    console.print(table)


def _print_label_table(a: Analysis) -> None:
    headers = {
        "matches_override": "per-message",
        "matches_default": "default",
        "matches_both": "both",
        "other_option": "other option",
        "unrecognized": "unrecognized",
        "not_displayed": "none shown",
    }
    table = Table("cond", *[headers[c] for c in LABEL_CLASSES], title="Displayed model labels")
    for row in a.labels.itertuples(index=False):
        table.add_row(row.condition_id, *[str(getattr(row, c)) for c in LABEL_CLASSES])
    console.print(table)


def _print_overrides(a: Analysis) -> None:
    for item in a.overrides:
        kind = "same setting twice" if item.stacked else "per-message differs from default"
        console.print(f"[bold]Condition {item.condition_id}[/] ({kind})")
        console.print(f"  Labels: {item.label_summary}")
        if item.note:
            console.print(f"  {item.note}")
            continue
        table = Table(
            "metric",
            item.condition_id,
            f"default ref {item.default_ref}",
            f"per-message ref {item.override_ref}",
            "position (0 = default, 1 = per-message)",
            "assessment",
        )
        for m in item.metrics:
            table.add_row(
                m.metric,
                metric_value(m.condition_value, m.unit),
                metric_value(m.default_ref_value, m.unit),
                metric_value(m.override_ref_value, m.unit),
                "—" if item.stacked else position_text(m.position),
                VERDICT_SHORT[m.verdict],
            )
        console.print(table)
    if a.sensitivity is not None:
        check = a.sensitivity
        reasons = ", ".join(f"{k} ({n})" for k, n in check.reasons.items())
        console.print(
            f"Sensitivity check: without the {check.left_out} run(s) with a flagged per-run "
            f"value ({reasons}), "
            + (
                f"{len(check.changes)} of {check.n_assessments} assessments change: "
                + "; ".join(
                    f"{c} {m}: {VERDICT_SHORT[b]} -> {VERDICT_SHORT[x]}"
                    for c, m, b, x in check.changes
                )
                if check.changes
                else f"none of the {check.n_assessments} assessments change."
            ),
            markup=False,
        )


def _print_comparisons(a: Analysis) -> None:
    conf = confidence_label(a.settings.confidence)
    table = Table(
        "metric",
        "first",
        "second",
        "n",
        f"first − second [{conf} CI]",
        "status",
        title="Pairwise differences",
    )
    for row in a.comparisons.itertuples():
        unit = METRIC_UNITS[row.metric]
        iv = None if pd.isna(row.difference) else Interval(row.difference, row.low, row.high)
        table.add_row(
            METRIC_NAMES[row.metric],
            row.condition_a,
            row.condition_b,
            f"{row.n_a}/{row.n_b}",
            interval_text(iv, unit),
            COMPARISON_STATUS[row.status],
        )
    console.print(table)


@app.command("api-review")
@_errors
def api_review_cmd(
    study: StudyOpt = Path("."),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print per-run attempt counts and token coverage as JSON."),
    ] = False,
) -> None:
    """Review possibly billed API attempts offline without sending requests."""
    from mblab.api_review import summarize_api_attempts

    result = summarize_api_attempts(_load_labeled_study(study, "Study"))
    if json_output:
        typer.echo(dump_json(result), nl=False)
        return

    line = functools.partial(console.print, markup=False, soft_wrap=False)
    line("API attempt review", style="bold")
    if result["synthetic_data"]:
        line(DEMO_BANNER, style="bold red")
    if result["pilot"]:
        line(PILOT_BANNER, style="bold yellow")
    line(
        f"{result['unrecorded_attempts']} readable attempt(s). "
        f"{result['held_runs']} held run(s), {result['recorded_runs']} with a saved record."
    )
    if result["runs"]:
        table = _comparison_table("#", "Run ID", "State", "Attempts", "Input", "Output")
        for row in result["runs"]:
            attempts = row["attempts"]
            table.add_row(
                str(row["sequence"]),
                Text(row["run_id"]),
                row["state"],
                str(attempts),
                _review_tokens(row["input_tokens"], row["input_tokens_reported"], attempts),
                _review_tokens(row["output_tokens"], row["output_tokens_reported"], attempts),
            )
        console.print(table)
        line(
            "Token sums cover the attempt log only (reported/attempts). "
            "A dash means no count was reported. A log entry does not confirm a charge."
        )
    if result["send_blocked"]:
        line(
            f"Sending is blocked. Unknown run attempts {result['unknown_run_attempts']}, "
            f"unreadable attempts {result['unreadable_unrecorded_attempts']}, "
            f"unreadable records {result['unreadable_records']}. Run mblab validate.",
            style="yellow",
        )
    elif result["held_runs"]:
        line("Check provider activity before resending. A new request may incur another charge.")
        line("mblab run-api --resend-run RUN_ID --dry-run")


def _review_tokens(total: int | None, reported: int, attempts: int) -> str:
    if not reported:
        return "—"
    value = str(total) if total is not None else "too large"
    return f"{value} ({reported}/{attempts})"


@app.command("cost")
@_errors
def cost_cmd(
    rates: Annotated[
        Path,
        typer.Option("--rates", help="USD token rates by reported model and service tier (JSON)."),
    ],
    study: StudyOpt = Path("."),
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the estimate and coverage as JSON.")
    ] = False,
) -> None:
    """Estimate token costs by requested reasoning effort from recorded API usage."""
    result = estimate_costs(Study.load(study), load_rate_card(rates))
    if json_output:
        typer.echo(dump_json(result), nl=False)
        return

    console.print("Estimated API token cost (USD)", style="bold")
    if result["synthetic_data"]:
        console.print(DEMO_BANNER, style="bold red")
    if result["pilot"]:
        console.print(PILOT_BANNER, style="bold yellow")
    table = Table("Condition", "Requested effort", "Priced / recorded", "Estimated USD")
    for row in result["conditions"]:
        table.add_row(
            row["condition_id"],
            row["requested_effort"],
            f"{row['priced_runs']}/{row['recorded_runs']}",
            row["estimated_usd"] if row["estimated_usd"] is not None else "—",
        )
    total = result["total"]
    table.add_section()
    table.add_row(
        "Total",
        "",
        f"{total['priced_runs']}/{total['recorded_runs']}",
        total["estimated_usd"] if total["estimated_usd"] is not None else "—",
    )
    console.print(table)
    console.print("Amounts cover priced records only. A dash means no record could be priced.")
    if total["unpriced_reasons"]:
        reason_text = {
            "duplicate_response": "repeated response ID",
            "missing_usage": "missing input or output tokens",
            "inconsistent_usage": "reported token counts disagree",
            "unknown_rate": "no matching model and service tier rate",
            "invalid_cached_tokens": "cached input exceeds total input",
            "unknown_cached_tokens": "missing cached input count at different input rates",
        }
        for reason, count in sorted(total["unpriced_reasons"].items()):
            console.print(f"Unpriced ({reason_text[reason]}): {count}")
    for unmatched in result["unmatched_rates"]:
        model = json.dumps(unmatched["model"])
        tier = json.dumps(unmatched["service_tier"])
        console.print(
            f"  Reported model {model}, service tier {tier}: {unmatched['runs']} run(s)",
            markup=False,
        )
    console.print(
        f"Outside these totals: {result['unplaced_records']} unplaced record(s), "
        f"{result['unreadable_records']} unreadable record line(s), "
        f"{result['unrecorded_attempts']} attempt(s) logged for follow-up, "
        f"{result['unreadable_unrecorded_attempts']} unreadable attempt line(s)."
    )
    console.print(f"Rate card SHA-256: {result['rate_card_sha256']}", markup=False)


@app.command("analyze")
@_errors
def analyze_cmd(
    study: StudyOpt = Path("."),
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the full analysis as JSON.")
    ] = None,
    min_n: Annotated[
        int | None,
        typer.Option(
            min=5,
            help="Minimum observations per group to compare (default: experiment.yaml).",
        ),
    ] = None,
    confidence: ConfidenceOpt = None,
) -> None:
    """Score responses and summarise results per condition, with uncertainty."""
    s = Study.load(study)
    a = analyze(s, _settings(s, confidence=confidence, min_n=min_n))
    d = a.definition
    console.print(f"[bold]{d.title}[/] — {d.experiment_id} v{d.experiment_version}")
    if a.synthetic:
        console.print(f"[bold red]{DEMO_BANNER}[/]")
    if a.pilot:
        console.print(f"[bold yellow]{PILOT_BANNER}[/]")
    coverage = a.coverage
    console.print(
        f"{coverage.planned} planned runs, {coverage.missing_runs} missing. "
        f"{coverage.readable_rows} readable rows: {coverage.included} included, "
        f"{coverage.protocol_excluded} protocol exclusions, {coverage.invalid_rows} invalid. "
        f"{coverage.unreadable_rows} unreadable rows."
    )
    _print_validation_summary(a.validation)
    if json_out:
        write_output_bytes(s.root, json_out, dump_json(a.to_dict()).encode("utf-8"))
        console.print(f"Wrote {json_out}")
    if not a.has_data:
        console.print(coverage.empty_message)
        if a.has_api_usage:
            _print_api_table(a)
        return
    _print_condition_table(a)
    pending = int(a.conditions["n_pending_manual"].sum())
    if pending:
        console.print(
            f"Awaiting manual grading: {pending}. These responses contribute to neither rate."
        )
    if a.definition.execution_method == "official_api":
        _print_api_table(a)
    else:
        _print_label_table(a)
        _print_overrides(a)
    _print_comparisons(a)
    console.print(
        "Accuracy counts format failures as incorrect. Task success also counts errors, refusals "
        "and incomplete responses as failures. Intervals assume independent responses."
    )
    console.print(
        f"{len(a.limitations)} limitation(s) apply. Full write-up: mblab report -s {study}"
    )


def _load_labeled_study(path: Path, label: str) -> Study:
    try:
        return Study.load(path)
    except (StudyError, OSError, UnicodeError):
        raise StudyError(
            f"{label} could not be loaded. Run mblab validate on that directory."
        ) from None


def _comparison_table(*headers: str, title: str | None = None) -> Table:
    """Wrap long cells so distinct labels, timestamps and fractions stay distinguishable."""
    table = Table(title=title, padding=(0, 0) if console.width < 58 else (0, 1))
    for label in headers:
        table.add_column(label, overflow="fold")
    return table


def _print_shared_tasks(result: StudyComparison | ReplicationSummary) -> None:
    compact = console.width < 46
    table = _comparison_table(
        "Cond" if compact else "Condition",
        "Study",
        "Metric",
        "Tasks",
        "Runs",
        "Rate",
        title="Rates on shared tasks",
    )
    for condition in result["conditions"]:
        shared = condition["shared_tasks"]
        for metric, data in (
            ("Accuracy", shared["accuracy"]),
            ("Success" if compact else "Task success", shared["success_rate"]),
        ):
            for study in data["studies"]:
                index = study["study_index"]
                table.add_row(
                    Text(condition["condition_id"]),
                    ("Left", "Right")[index - 1] if "left" in result else str(index),
                    metric,
                    f"{len(data['task_ids'])}/{result['total_tasks']}",
                    str(study["eligible_runs"]),
                    pct(study["rate"]),
                )
        table.add_section()
    console.print(table)
    console.print(
        "Tasks show shared / total for each condition and metric. Runs count eligible attempts "
        "on those tasks. Each study gives equal weight to tasks with eligible runs in every "
        "study. A dash means no shared tasks. These descriptive rates do not pool runs across "
        "studies or test differences.",
        soft_wrap=False,
    )


@app.command("compare")
@_errors
def compare_cmd(
    left: Annotated[Path, typer.Argument(help="First study directory.")],
    right: Annotated[Path, typer.Argument(help="Second study directory.")],
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the comparison as JSON.")
    ] = False,
    shared_tasks: SharedTasksOpt = False,
) -> None:
    """Compare two manual client studies with matching tasks and conditions."""
    result = compare_studies(
        _load_labeled_study(left, "Left study"),
        _load_labeled_study(right, "Right study"),
        shared_tasks=shared_tasks,
    )
    if json_output:
        typer.echo(dump_json(result), nl=False)
        return

    console.print("Cross-study comparison", style="bold")
    if result["synthetic_data"]:
        console.print(DEMO_BANNER, style="bold red")
    overlap = result["overlapping_included_records"]
    if overlap:
        noun = "record" if overlap == 1 else "records"
        console.print(
            f"The studies have {overlap} identical included {noun} in common. "
            "Check the collection history before treating the results as independent.",
            style="yellow",
        )
    for side, summary in (("Left", result["left"]), ("Right", result["right"])):
        platform = json.dumps(summary["platform"], ensure_ascii=False)
        versions = (
            ", ".join(
                f"{json.dumps(version, ensure_ascii=False)} ({count})"
                for version, count in summary["client_versions"].items()
            )
            or "—"
        )
        since = summary["first_recorded_at"]
        until = summary["last_recorded_at"]
        console.print(
            f"{side} {summary['experiment_id']} v{summary['experiment_version']} on {platform}. "
            f"{summary['recorded_runs']}/{summary['planned_runs']} runs recorded.",
            markup=False,
        )
        console.print(
            f"  Sent {f'{since} to {until}' if since else '—'}. Client versions {versions}.",
            markup=False,
        )
        if summary["warnings"]:
            warnings = ", ".join(f"{code} ({count})" for code, count in summary["warnings"].items())
            console.print(
                f"  Validation warnings {warnings}. See mblab validate for this study.",
                markup=False,
            )

    table = _comparison_table(
        "Condition", "Study", "Recorded / plan", "Accuracy", "Task success", "Tasks scored"
    )
    for condition in result["conditions"]:
        for side, counts in (("Left", condition["left"]), ("Right", condition["right"])):
            table.add_row(
                condition["condition_id"],
                side,
                f"{counts['recorded_runs']}/{counts['planned_runs']}",
                counted_rate(counts["correct_runs"], counts["scored_runs"], counts["accuracy"]),
                counted_rate(
                    counts["correct_runs"], counts["success_denominator"], counts["success_rate"]
                ),
                f"{counts['scored_tasks']}/{result['total_tasks']}",
            )
        table.add_section()
    console.print(table)
    console.print(
        "Accuracy uses scored responses. Task success also counts errors, refusals and incomplete "
        "responses. Pending manual grades and protocol deviations are excluded from both rates."
    )
    console.print(
        "Each rate describes its recorded sample. Coverage, collection conditions and client "
        "versions can differ between studies."
    )
    if shared_tasks:
        _print_shared_tasks(result)


@app.command("replications")
@_errors
def replications_cmd(
    directories: Annotated[
        list[Path], typer.Argument(help="Two or more manual UI study directories.")
    ],
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the study counts and rate summaries as JSON.")
    ] = False,
    shared_tasks: SharedTasksOpt = False,
) -> None:
    """Summarize the distribution of condition rates across compatible studies."""
    studies = [
        _load_labeled_study(directory, f"Study {index}")
        for index, directory in enumerate(directories, start=1)
    ]
    result = summarize_replications(studies, shared_tasks=shared_tasks)
    if json_output:
        typer.echo(dump_json(result), nl=False)
        return

    console.print("Outcomes across manual UI studies", style="bold")
    if result["synthetic_data"]:
        console.print(DEMO_BANNER, style="bold red")
    for summary in result["studies"]:
        console.print(
            f"Study {summary['study_index']}: {summary['experiment_id']} "
            f"v{summary['experiment_version']} on {json.dumps(summary['platform'], ensure_ascii=False)}. "
            f"{summary['recorded_runs']}/{summary['planned_runs']} runs recorded.",
            markup=False,
        )
        if summary["warnings"]:
            counts = ", ".join(f"{code} ({n})" for code, n in summary["warnings"].items())
            console.print(f"  Validation warnings: {counts}.", markup=False)

    detail = _comparison_table(
        "Condition", "Study", "Recorded / plan", "Accuracy", "Task success", "Tasks scored"
    )
    distribution = _comparison_table(
        "Condition", "Metric", "Studies with rate", "Median", "Min", "Max"
    )
    for condition in result["conditions"]:
        label = Text(condition["condition_id"])
        for item in condition["studies"]:
            counts = item["counts"]
            detail.add_row(
                label,
                str(item["study_index"]),
                f"{counts['recorded_runs']}/{counts['planned_runs']}",
                counted_rate(counts["correct_runs"], counts["scored_runs"], counts["accuracy"]),
                counted_rate(
                    counts["correct_runs"], counts["success_denominator"], counts["success_rate"]
                ),
                f"{counts['scored_tasks']}/{result['total_tasks']}",
            )
        for metric, stats in (
            ("Accuracy", condition["accuracy"]),
            ("Task success", condition["success_rate"]),
        ):
            distribution.add_row(
                label,
                metric,
                f"{stats['studies_with_rate']}/{result['total_studies']}",
                pct(stats["median"]),
                pct(stats["min"]),
                pct(stats["max"]),
            )
        detail.add_section()
        distribution.add_section()
    console.print(detail)
    console.print(distribution)
    console.print(
        "Each study with a defined rate contributes one value per metric. "
        "Independence of collection is unverified. Task coverage, dates and client versions may differ."
    )
    if shared_tasks:
        _print_shared_tasks(result)


def _version_label(version: str | None) -> str:
    return "Unknown" if version is None else json.dumps(version, ensure_ascii=False)


def _print_shared_trends(result: Trend | ApiTrend) -> None:
    if "versions" in result:
        heading = "Version"
        cohorts = [(v["client_version"], v["conditions"]) for v in result["versions"]]
    else:
        heading = "Model"
        cohorts = [(m["returned_model"], m["conditions"]) for m in result["models"]]
    named = [(label, rows) for label, rows in cohorts if label is not None]
    if len(named) < 2:
        console.print(
            "Rates on shared tasks require at least two groups with a recorded label.",
            soft_wrap=False,
        )
        return

    active = {row["condition_id"] for _, rows in named for row in rows if row["included_runs"]}
    table = _comparison_table(
        heading, "Condition", "Metric", "Tasks", "Runs", "Rate", title="Rates on shared tasks"
    )
    for label, rows in named:
        for row in rows:
            if row["condition_id"] not in active:
                continue
            shared = row["shared_tasks"]
            assert shared is not None
            for metric, data in (
                ("Accuracy", shared["accuracy"]),
                ("Task success", shared["success_rate"]),
            ):
                table.add_row(
                    Text(_version_label(label)),
                    Text(row["condition_id"]),
                    metric,
                    f"{len(data['task_ids'])}/{result['total_tasks']}",
                    str(data["eligible_runs"]),
                    pct(data["rate"]),
                )
        table.add_section()
    console.print(table)
    console.print(
        "Tasks show shared / total for each condition and metric. Each task with eligible runs "
        "in every labelled group has equal weight. Runs count eligible attempts on those tasks. "
        "A dash means no shared tasks. Unlabelled runs remain in the original summaries only.",
        soft_wrap=False,
    )


@app.command("trend")
@_errors
def trend_cmd(
    study: StudyOpt = Path("."),
    json_output: Annotated[
        bool, typer.Option("--json", help="Print client-version summaries as JSON.")
    ] = False,
    shared_tasks: TrendTasksOpt = False,
) -> None:
    """Summarize observed outcomes by client version within a manual UI study."""
    result = summarize_trend(_load_labeled_study(study, "Study"), shared_tasks=shared_tasks)
    if json_output:
        typer.echo(dump_json(result), nl=False)
        return

    console.print("Client-version trends", style="bold")
    if result["synthetic_data"]:
        console.print(DEMO_BANNER, style="bold red")
    console.print(
        f"{result['experiment_id']} v{result['experiment_version']} on "
        f"{json.dumps(result['platform'], ensure_ascii=False)}. "
        f"{result['recorded_runs']}/{result['planned_runs']} runs recorded, "
        f"{result['excluded_runs']} excluded.",
        markup=False,
    )
    if result["warnings"]:
        warnings = ", ".join(f"{code} ({count})" for code, count in result["warnings"].items())
        console.print(
            f"Validation warnings {warnings}. See mblab validate for details.", markup=False
        )
    if not result["versions"]:
        console.print("No included observations to summarize.")
        return

    windows = _comparison_table("Client version", "First sent (UTC)", "Last sent (UTC)", "Included")
    table = _comparison_table(
        "Version", "Condition", "Included", "Accuracy", "Task success", "Tasks scored"
    )
    for cohort in result["versions"]:
        label = _version_label(cohort["client_version"])
        windows.add_row(
            Text(label),
            cohort["first_recorded_at"],
            cohort["last_recorded_at"],
            str(cohort["included_runs"]),
        )
        for row in cohort["conditions"]:
            if not row["included_runs"]:
                continue
            table.add_row(
                Text(label),
                row["condition_id"],
                str(row["included_runs"]),
                counted_rate(row["correct_runs"], row["scored_runs"], row["accuracy"]),
                counted_rate(row["correct_runs"], row["success_denominator"], row["success_rate"]),
                f"{row['scored_tasks']}/{result['total_tasks']}",
            )
    console.print(windows)
    for first, second in result["overlapping_versions"]:
        console.print(
            f"Observation windows overlap for {_version_label(first)} and {_version_label(second)}.",
            markup=False,
        )
    console.print(table)
    console.print(
        "Rates describe separate samples of recorded runs. Task coverage, date and client "
        "configuration can affect the comparison."
    )
    if shared_tasks:
        _print_shared_trends(result)


@app.command("api-trend")
@_errors
def api_trend_cmd(
    study: StudyOpt = Path("."),
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the API model summaries as JSON.")
    ] = False,
    shared_tasks: TrendTasksOpt = False,
) -> None:
    """Summarize outcomes by the model ID returned in recorded API responses."""
    result = summarize_api_trend(_load_labeled_study(study, "Study"), shared_tasks=shared_tasks)
    if json_output:
        typer.echo(dump_json(result), nl=False)
        return

    console.print("Outcomes by API-reported model ID", style="bold")
    if result["synthetic_data"]:
        console.print(DEMO_BANNER, style="bold red")
    cap = result["max_output_tokens"]
    console.print(
        f"{result['experiment_id']} v{result['experiment_version']}. "
        f"Requested model {json.dumps(result['requested_model'], ensure_ascii=False)}, "
        f"output token cap {cap if cap is not None else 'unset'}. "
        f"{result['recorded_runs']}/{result['planned_runs']} runs recorded, "
        f"{result['excluded_runs']} excluded.",
        markup=False,
    )
    if result["warnings"]:
        warnings = ", ".join(f"{code} ({n})" for code, n in result["warnings"].items())
        console.print(
            f"Validation warnings {warnings}. See mblab validate for details.", markup=False
        )
    if not result["models"]:
        console.print("No included API observations to summarize.")
        return

    for cohort in result["models"]:
        label = _version_label(cohort["returned_model"])
        console.print(
            f"Returned model {label}: {cohort['included_runs']} included. "
            f"Sent {cohort['first_recorded_at']} to {cohort['last_recorded_at']} (UTC).",
            markup=False,
        )
        for title, breakdown in (
            ("SDK versions", cohort["sdk_versions"]),
            ("Service tiers", cohort["service_tiers"]),
        ):
            counts = [
                f"{json.dumps(value, ensure_ascii=False)} ({n})"
                for value, n in breakdown["counts"].items()
            ]
            if breakdown["missing_runs"]:
                counts.append(f"unreported ({breakdown['missing_runs']})")
            console.print(f"  {title}: {', '.join(counts)}.", markup=False)

        table = _comparison_table(
            "Condition",
            "Requested effort",
            "Accuracy",
            "Task success",
            "Tasks scored",
            "Echo missing / mismatch",
        )
        for row in cohort["conditions"]:
            if row["included_runs"]:
                table.add_row(
                    Text(row["condition_id"]),
                    Text(row["requested_effort"]),
                    counted_rate(row["correct_runs"], row["scored_runs"], row["accuracy"]),
                    counted_rate(
                        row["correct_runs"], row["success_denominator"], row["success_rate"]
                    ),
                    f"{row['scored_tasks']}/{result['total_tasks']}",
                    f"{row['missing_echoed_effort']} / {row['mismatched_echoed_effort']}",
                )
        console.print(table)
    for first, second in result["overlapping_models"]:
        console.print(
            f"Observation windows overlap for {_version_label(first)} and {_version_label(second)}.",
            markup=False,
        )
    console.print(
        "Model IDs come from API responses. Collection dates, task coverage, requested effort, "
        "SDK version and service tier can differ across samples."
    )
    if shared_tasks:
        _print_shared_trends(result)


@app.command("change-point")
@_errors
def change_point_cmd(
    condition: Annotated[str, typer.Option("--condition", help="Condition ID to scan.")],
    study: StudyOpt = Path("."),
    min_side: Annotated[
        int, typer.Option("--min-side", min=1, help="Minimum eligible runs on each side.")
    ] = 5,
    metric: Annotated[
        str, typer.Option("--metric", help="accuracy (scored) or success_rate (decided).")
    ] = "accuracy",
    shared_tasks: Annotated[
        bool,
        typer.Option(
            "--shared-tasks", help="Compare equally weighted tasks at the selected split."
        ),
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print aggregate change-point results as JSON.")
    ] = False,
) -> None:
    """Explore a change in accuracy or task success within one condition, offline."""
    from mblab.change_point import summarize_change_point

    result = summarize_change_point(
        _load_labeled_study(study, "Study"),
        condition,
        min_side,
        metric=metric,
        shared_tasks=shared_tasks,
    )
    if json_output:
        typer.echo(dump_json(result), nl=False)
        return

    line = functools.partial(console.print, markup=False, soft_wrap=False)
    line("Exploratory change-point scan", style="bold")
    if result["synthetic_data"]:
        line("SYNTHETIC DATA — this scan describes simulated observations.", style="bold red")
    line(
        f"{result['experiment_id']}, condition {result['condition_id']}. "
        f"{result['recorded_runs']}/{result['planned_runs']} runs recorded, "
        f"{result['excluded_runs']} excluded, {result['pending_manual']} pending manual grades, "
        f"{result['not_scorable']} not scorable.",
    )
    success = result["metric"] == "success_rate"
    denominator = "decided" if success else "scored"
    eligible = result["decided_runs"] if success else result["scored_runs"]
    if success:
        line(
            "Task success counts refusals, errors and incomplete responses as failures. "
            f"Scored responses among decided runs: {result['scored_runs']}/{eligible}."
        )
    line(
        f"Correct/{denominator}: {result['correct_runs']}/{eligible}. "
        f"Candidate splits: {result['candidate_splits']}. Minimum per side: {result['min_side']}.",
    )
    if result["warnings"]:
        warnings = ", ".join(f"{code} ({count})" for code, count in result["warnings"].items())
        line(f"Validation warnings {warnings}. See mblab validate for details.")
    test = result["test"]
    if test is None:
        explanations = {
            "insufficient_scored_runs": "Not enough scored runs to meet the minimum on both sides.",
            "insufficient_decided_runs": "Not enough decided runs to meet the minimum on both sides.",
            "no_time_boundary": "No distinct timestamp boundary meets the minimum on both sides.",
            "no_variation": f"All {denominator} outcomes have the same correctness value.",
        }
        line(f"No test: {explanations[result['status']]}")
    else:
        line(
            f"Candidate UTC interval: ({test['last_before_utc']}, {test['first_after_utc']}].",
        )
        before = test["before_decided"] if success else test["before_scored"]
        after = test["after_decided"] if success else test["after_scored"]
        line(
            f"Before correct/{denominator}: {test['before_correct']}/{before}. "
            f"After correct/{denominator}: {test['after_correct']}/{after}.",
        )
        method = {"exact": "exact", "monte_carlo": "Monte Carlo"}[test["method"]]
        line(
            f"Maximum scan statistic: {test['statistic']}. Scan p-value: {test['p_value']:.6g}. "
            f"Method: {method}. Full scan recalculations: {test['permutations']}. "
            f"Seed: {result['seed']}.",
        )
        if "shared_tasks" in test:
            shared = test["shared_tasks"]
            if not shared["task_ids"]:
                line("No shared tasks have eligible runs on both sides of this split.")
            else:
                early, late = shared["before"], shared["after"]
                line(
                    f"Shared tasks: {len(shared['task_ids'])} of {len(test['by_task'])} observed. "
                    f"Equally weighted {'task success' if success else 'accuracy'} before: "
                    f"{pct(early['rate'])} ({early['eligible_runs']} runs). "
                    f"After: {pct(late['rate'])} ({late['eligible_runs']} runs). "
                    "These rates describe the selected split. The p-value applies to the full scan."
                )
    line(
        "Exploratory analysis assumes outcomes are exchangeable over timestamps within each task. "
        "The p-value covers eligible time boundaries in this scan, without correction for trying "
        "multiple metrics, conditions or minimum-side choices. "
        "The selected interval does not establish a causal change, model identity, or provider behavior."
    )


@app.command()
@_errors
def export(
    study: StudyOpt = Path("."),
    fmt: Annotated[str, typer.Option("--format", help="csv or json.")] = "csv",
    out: Annotated[
        Path | None, typer.Option(help="Output path (default: <study>/exports/results.<format>).")
    ] = None,
) -> None:
    """Export records matched to the plan, with scores and protocol exclusions."""
    if fmt not in {"csv", "json"}:
        raise StudyError("--format must be csv or json")
    s = Study.load(study)
    a = analyze(s)
    target = out or study / "exports" / f"results.{fmt}"
    frame = a.results.copy()
    frame.insert(0, "synthetic_data", a.synthetic)
    frame.insert(1, "pilot", a.pilot)
    if fmt == "csv":
        # Text that a spreadsheet would run as a formula gets a leading apostrophe.
        text_columns = [
            c
            for c in frame.columns
            if frame[c].dtype == object or pd.api.types.is_string_dtype(frame[c].dtype)
        ]
        frame[text_columns] = frame[text_columns].map(to_cell)
        with atomic_output_path(s.root, target) as staged:
            frame.to_csv(staged, index=False, encoding="utf-8-sig")
    else:
        rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
        write_output_bytes(s.root, target, dump_json(rows).encode("utf-8"))
    console.print(f"Wrote {target} ({len(frame)} rows).", markup=False)
    coverage = a.coverage
    console.print(
        f"Rows in file — {coverage.included} included, {coverage.protocol_excluded} "
        f"excluded by protocol. Rows omitted — {coverage.invalid_rows} invalid, "
        f"{coverage.unreadable_rows} unreadable."
    )
    _print_validation_summary(a.validation)
    if a.synthetic:
        console.print(f"[bold red]{DEMO_BANNER}[/]")
    if a.pilot:
        console.print(f"[bold yellow]{PILOT_BANNER}[/]")


tasks_app = typer.Typer(help="Share and reuse registered tasks.", no_args_is_help=True)
app.add_typer(tasks_app, name="tasks")


@tasks_app.command("plugins")
@_errors
def tasks_plugins() -> None:
    """List installed dataset plugins and their package versions without loading them."""
    plugins = list_dataset_plugins()
    if not plugins:
        typer.echo("No installed dataset plugins.")
        return
    typer.echo("Name\tDistribution\tVersion")
    for plugin in plugins:
        typer.echo(f"{plugin.name}\t{plugin.distribution}\t{plugin.version}")


@tasks_app.command("build")
@_errors
def tasks_build(
    name: Annotated[str, typer.Argument(help="Installed dataset plugin to run.")],
    out: Annotated[Path, typer.Option("--out", help="New JSON task pack file.")],
) -> None:
    """Run one trusted dataset plugin and save its validated tasks for reuse."""
    target = out.absolute()
    if target.exists() or target.is_symlink():
        raise StudyError(f"{out} already exists; choose a new task pack path.")
    pack = build_dataset_pack(name)
    try:
        atomic_write_bytes(
            target, (pack.model_dump_json(indent=2) + "\n").encode(), overwrite=False
        )
    except FileExistsError:
        raise StudyError(f"{out} already exists; choose a new task pack path.") from None
    except OSError as exc:
        raise StudyError(f"Could not write task pack to {out}: {exc.strerror}") from None
    typer.echo(f"Wrote task pack to {out}.")


@tasks_app.command("export")
@_errors
def tasks_export(
    study: StudyOpt = Path("."),
    task_ids: Annotated[
        list[str] | None, typer.Option("--task", help="Task ID to include. Repeat to select more.")
    ] = None,
) -> None:
    """Print the study's task definitions as a portable JSON task pack."""
    try:
        definition = load_definition(study / DEFINITION_FILE)
    except (OSError, UnicodeError) as exc:
        raise StudyError(f"Could not read the study definition: {exc}") from None
    tasks = definition.tasks
    if task_ids:
        selected = set(task_ids)
        unknown = selected - {task.id for task in tasks}
        if unknown:
            raise StudyError("Unknown task ID(s): " + ", ".join(repr(i) for i in sorted(unknown)))
        tasks = [task for task in tasks if task.id in selected]
    typer.echo(TaskPack(tasks=tasks).model_dump_json(indent=2))


@tasks_app.command("validate")
@_errors
def tasks_validate(
    pack: Annotated[Path, typer.Argument(help="Local JSON task pack to check.")],
    template: TemplateOpt = DEFAULT_TEMPLATE,
) -> None:
    """Check a task pack against a template without creating a study."""
    definition = parse_definition(template_text(template), template)
    validated = definition_with_pack(definition, load_task_pack(pack))
    typer.echo(f"Valid task pack: {len(validated.tasks)} task(s) for {template}.")


grade_app = typer.Typer(
    help="Blind manual grading for tasks scored by hand.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
app.add_typer(grade_app, name="grade")


@grade_app.command("export")
@_errors
def grade_export(
    study: StudyOpt = Path("."),
    out_dir: Annotated[
        Path | None,
        typer.Option(help="Where to write the sheet and key (default: <study>/grading)."),
    ] = None,
) -> None:
    """Write a shuffled grading sheet without condition information, plus a separate key."""
    if not study.is_dir():
        raise StudyError(f"study directory {study} does not exist")
    with write_lock(study, "grade export"):
        s = Study.load(study)
        sheet, key, n = export_blind_sheet(s, out_dir)
    console.print(f"Wrote {sheet} ({n} responses) and {key}.", markup=False)
    console.print("Give graders the sheet only. Keep the key file away from them.")


@grade_app.command("import")
@_errors
def grade_import(
    sheet: Annotated[Path, typer.Argument(help="The filled-in grading sheet (CSV).")],
    study: StudyOpt = Path("."),
    key: Annotated[
        Path | None, typer.Option(help="Key file (default: blind-key.json next to the sheet).")
    ] = None,
    grader: Annotated[
        str | None, typer.Option(help="Grader id for rows without a grader_id.")
    ] = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Skip unchanged verified grades already in the ledger.")
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Check the sheet and show counts without saving grades."),
    ] = False,
) -> None:
    """Import points from a grading sheet into grades.jsonl."""
    if not study.is_dir():
        raise StudyError(f"study directory {study} does not exist")
    with nullcontext() if dry_run else write_lock(study, "grade import"):
        s = Study.load(study)  # read inside the lock: duplicate checks see every saved grade
        result = import_blind_sheet(
            s, sheet, key or sheet.with_name("blind-key.json"), grader, resume=resume
        )
        if result.errors:
            for err in result.errors:
                err_console.print(f"[red]{escape(err)}[/]")  # errors quote file values
            raise StudyError(f"{len(result.errors)} invalid row(s); no grades were imported")
        if result.grades:
            check_ledger_destinations(s.grades_path)
            if not dry_run:
                append_jsonl(s.grades_path, result.grades)
    action = "Would import" if dry_run else "Imported"
    console.print(
        f"{action} {len(result.grades)} grade(s); {result.skipped_blank} row(s) without points."
    )
    if resume:
        console.print(f"Already saved and unchanged: {result.skipped_existing} grade(s).")


@grade_app.command("agreement")
@_errors
def grade_agreement(study: StudyOpt = Path(".")) -> None:
    """Show grading coverage and pairwise agreement for each manually scored task."""
    s = Study.load(study)
    if s.is_synthetic():
        console.print(f"[bold red]{DEMO_BANNER}[/]")
    if s.is_pilot():
        console.print(f"[bold yellow]{PILOT_BANNER}[/]")
    _print_validation_summary(validate_study(s))
    summaries = summarize_agreement(s)
    if not summaries:
        console.print("This study has no manually scored tasks.")
        return
    table = _comparison_table(
        "Task", "Eligible", "Graded", "2+ graders", "Pairs", "Same points", "Same decision"
    )
    for task in summaries:
        table.add_row(*(str(cell) for cell in agreement_cells(task)))
    console.print(table)
    console.print(
        "Each pair compares two graders on the same response. Same decision means both passed "
        "or both failed the task threshold. A dash means there were no pairs."
    )


# -- commands: report and dashboard ----------------------------------------------------


ManifestOut = Annotated[Path | None, typer.Option(help="Save the manifest to a new file.")]
ManifestCheck = Annotated[
    Path | None, typer.Option(help="Compare inputs with a saved manifest. Exit 1 on mismatch.")
]


def _input_manifest(root: Path, out: Path | None, check: Path | None, *, benchmark: bool) -> None:
    kind = "benchmark" if benchmark else "study"
    if check is not None:
        if out is not None:
            raise StudyError("Choose either --check or --out.")
        verify = check_benchmark_manifest if benchmark else check_manifest
        differences = verify(root, check)
        if differences:
            for name, difference in differences.items():
                typer.echo(f"{name}: {difference}")
            raise typer.Exit(1)
        typer.echo(f"All {kind} inputs match the manifest.")
        return

    document = create_benchmark_manifest(root) if benchmark else create_manifest(root)
    text = document.model_dump_json(indent=2)
    if out is None:
        typer.echo(text)
        return
    try:
        if benchmark:
            check_output_path(root, out, reserved=BENCHMARK_INPUT_FILES, kind=kind)
        else:
            check_output_path(root, out)
        atomic_write_bytes(out, (text + "\n").encode("utf-8"), overwrite=False)
    except FileExistsError:
        raise StudyError(f"{out} already exists; choose a new manifest path.") from None
    except (OSError, RuntimeError) as exc:
        raise StudyError(f"Could not write the manifest to {out}: {exc}") from None
    typer.echo(f"Wrote manifest to {out}.")


@app.command()
@_errors
def manifest(
    study: StudyOpt = Path("."), out: ManifestOut = None, check: ManifestCheck = None
) -> None:
    """Print the SHA-256 hashes of study input files, save them, or check a copy."""
    _input_manifest(study, out, check, benchmark=False)


#: Diff lines shown by ``mblab report --check`` before the rest is summarised.
CHECK_DIFF_LINES = 80


def _check_report(path: Path, text: str) -> ReportComparison | None:
    """Compare silently until the archive and study have both passed stability checks."""
    try:
        with stable_report_inputs(path.parent, (path.name,), "Saved report"):
            if not path.is_file():
                raise StudyError(f"{path} not found (--check needs the report to compare with)")
            existing = saved_report_text(path)
            return compare_reports(existing, text) if existing is not None else None
    except OSError as exc:
        raise StudyError(f"Could not access report {path}: {exc.strerror}") from None


def _print_report_check(path: Path, comparison: ReportComparison | None) -> None:
    if comparison is None:
        console.print(f"[red]{escape(str(path))} is not valid UTF-8[/]")
        raise typer.Exit(1)
    current = code_version().label()
    if comparison.same:
        console.print(
            f"[green]{escape(str(path))} matches the report made now[/] (the generation time "
            "and the code version are not compared)."
        )
    else:
        console.print(
            f"[red]{escape(str(path))} differs from the report made now[/] in "
            f"{comparison.changed_lines} line(s), not counting the generation time and the code "
            "version:"
        )
        for line in comparison.diff[:CHECK_DIFF_LINES]:
            console.print(line, markup=False)
        if len(comparison.diff) > CHECK_DIFF_LINES:
            console.print(f"… {len(comparison.diff) - CHECK_DIFF_LINES} more diff line(s)")
        if comparison.settings_differ:
            console.print(
                "One of the two reports uses analysis settings other than the pre-registered "
                "ones: repeat the options shown in the report's Reproduction section."
            )
    if comparison.made_with and comparison.made_with != current:
        console.print(
            f"The report was made with model-behavior-lab {comparison.made_with}; this "
            f"is {current}."
            + (
                ""
                if comparison.same
                else " Install the code named in its Reproduction section to compare like with like."
            ),
            markup=False,
        )
    if not comparison.same:
        raise typer.Exit(1)


def _save_study_report(study: Path, target: Path, text: str, *, force: bool) -> str:
    check_output_path(study, target)
    if force or not target.exists():
        try:
            atomic_write_text(target, text, overwrite=force)
        except FileExistsError:
            if force:
                raise
            # A concurrent writer may have published a report after the existence check.
        else:
            return f"Wrote {target}"

    if not target.is_file():
        raise StudyError(f"{target} is not a regular report file. Choose another --out path.")
    existing = saved_report_text(target)
    if existing is None:
        raise StudyError(
            f"{target} is not valid UTF-8. Choose another --out path or replace it with --force."
        )
    comparison = compare_reports(existing, text)
    if not comparison.same:
        raise StudyError(
            f"{target} already exists and differs from the report made now "
            f"({comparison.changed_lines} line(s), not counting the generation time and the "
            f"code version). See the differences with `mblab report -s {study} --check "
            f"{target}`, write the new report elsewhere with --out, or replace it with --force."
        )
    made = f", made with model-behavior-lab {comparison.made_with}" if comparison.made_with else ""
    return f"{target} already holds this report{made}. Left unchanged."


@app.command()
@_errors
def report(
    study: StudyOpt = Path("."),
    out: Annotated[
        Path | None, typer.Option(help="Output path (default: <study>/reports/report.md).")
    ] = None,
    min_n: Annotated[
        int | None,
        typer.Option(
            min=5,
            help="Minimum observations per group to compare (default: experiment.yaml).",
        ),
    ] = None,
    confidence: ConfidenceOpt = None,
    check: Annotated[
        Path | None,
        typer.Option(
            help="Compare this existing report with one made now and write nothing. Only the "
            "generation time and the code version are ignored; exit code 1 if they differ.",
        ),
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Replace an existing report whose content differs.")
    ] = False,
) -> None:
    """Write a Markdown report: question, hypotheses, method, results, limitations.

    An existing report is never replaced by one with other content unless --force is
    given; --check compares instead of writing.
    """
    if check is not None and (out is not None or force):
        raise StudyError("--check writes nothing, so it cannot be combined with --out or --force")
    with stable_report_inputs(study):
        s = Study.load(study)
        a = analyze(s, _settings(s, confidence=confidence, min_n=min_n))
        text = render_report(a, s)
        comparison = _check_report(check, text) if check is not None else None
    if check is not None:
        _print_report_check(check, comparison)
        return
    target = out or study / "reports" / "report.md"
    try:
        message = _save_study_report(s.root, target, text, force=force)
    except OSError as exc:
        raise StudyError(f"Could not access report {target}: {exc.strerror}") from None
    console.print(message, markup=False)
    if a.synthetic:
        console.print(f"[bold red]{DEMO_BANNER}[/]")
    if a.pilot:
        console.print(f"[bold yellow]{PILOT_BANNER}[/]")
    if a.validation.errors:
        err_console.print(
            f"[yellow]warning:[/] {len(a.validation.errors)} validation error(s); the report "
            "says so at the top. Details: mblab validate"
        )
    if not a.has_data:
        if a.coverage.has_record_lines:
            console.print(a.coverage.empty_message)
        else:
            console.print("No observations yet: the report contains the design but no results.")


@app.command()
@_errors
def dashboard(
    study: StudyOpt = Path("."),
    port: Annotated[int | None, typer.Option(help="Port for the local server.")] = None,
    address: Annotated[
        str,
        typer.Option(
            help="Interface to listen on. The default keeps the dashboard on this computer; "
            "study data can contain response text."
        ),
    ] = "localhost",
    headless: Annotated[bool, typer.Option(help="Do not open a browser window.")] = False,
) -> None:
    """Open the local web dashboard for a study or a benchmark (needs the `dashboard` extra)."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        raise StudyError(install_hint("dashboard", "the dashboard needs Streamlit")) from None
    if is_benchmark_dir(study):  # fail early with a clear message
        Benchmark.load(study)
    else:
        Study.load(study)
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--browser.gatherUsageStats",
        "false",
        "--client.toolbarMode",
        "minimal",
        # A first run in a terminal would otherwise wait for an email address before serving.
        "--server.showEmailPrompt",
        "false",
        "--server.address",
        address,
    ]
    if port:
        cmd += ["--server.port", str(port)]
    if headless:
        cmd += ["--server.headless", "true"]
    root = str(study.resolve())
    cmd += ["--", "--study", root]
    console.print(f"Starting the dashboard for {root} (Ctrl+C to stop)…")
    raise typer.Exit(subprocess.call(cmd, env={**os.environ, "MBLAB_STUDY": root}))


# -- commands: demo ------------------------------------------------------------------------


@app.command()
@_errors
def demo(
    directory: Annotated[Path, typer.Argument(help="New directory for the synthetic study.")],
    seed: Annotated[int, typer.Option(help="Random seed for the synthetic values.")] = 7,
    force: Annotated[
        bool,
        typer.Option(
            help="Use a directory with unrelated files or refresh a matching synthetic demo."
        ),
    ] = False,
) -> None:
    """Create a SYNTHETIC demo study (random values, clearly labelled) to try the tools."""
    s = create_demo_study(directory, seed=seed, force=force)
    console.print(f"[bold red]{DEMO_BANNER}[/]")
    console.print(f"Created {directory} with {len(s.records)} synthetic records.")
    console.print(f"Try: mblab analyze -s {directory}   |   mblab dashboard -s {directory}")


# -- commands: benchmark -------------------------------------------------------------------

benchmark_app = typer.Typer(
    help="Benchmarks: a fixed task with an independently computed ground truth.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
app.add_typer(benchmark_app, name="benchmark")

BenchmarkDir = Annotated[
    Path, typer.Argument(help="Benchmark directory (the one holding benchmark.yaml).")
]


@benchmark_app.command("manifest")
@_errors
def benchmark_manifest(
    directory: BenchmarkDir, out: ManifestOut = None, check: ManifestCheck = None
) -> None:
    """Fingerprint benchmark.yaml and runs.jsonl, save the hashes, or check a copy."""
    _input_manifest(directory, out, check, benchmark=True)


@benchmark_app.command("show")
@_errors
def benchmark_show(
    directory: BenchmarkDir,
    batch: Annotated[
        list[str] | None, typer.Option(help="Only the runs of this batch (repeatable).")
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the verifier's scores and run counts as JSON.")
    ] = False,
) -> None:
    """Recompute the ground truth and score every run (nothing is written)."""
    b = Benchmark.load(directory)
    ev = evaluate(b, batch)
    if json_output:
        typer.echo(dump_json(benchmark_results(ev)), nl=False)
        return
    truth = ev.truth
    console.print(f"[bold]{escape(b.definition.title)}[/] ({escape(b.definition.benchmark_id)})")
    console.print(
        f"{ev.n_runs} observed run(s), recorded by hand, in batch(es) "
        f"{escape(', '.join(ev.batches))}."
    )
    by_first = ", ".join(f"{k}: {v}" for k, v in truth.prefix_counts(1).items())
    console.print(
        f"Ground truth, computed by checking every order: {truth.count} valid orders; the first "
        f"is {truth.lexicographic_first}; by first task {by_first}."
    )
    table = Table(padding=(0, 0) if console.width < 100 else (0, 1))
    for name in ("Run", "Default", "Per-message", "Count", "Exact count", "First order",
                 "Second order", "Full success", "Error"):  # fmt: skip
        table.add_column(name, overflow="fold")
    for row in runs_frame(ev).itertuples():
        count = "—" if row.count_given is None else str(row.count_given)
        table.add_row(
            escape(row.run_id),
            escape(row.default_selection),
            escape(row.per_message_selection),
            count,
            row.exact_count,
            row.lexicographic_first,
            row.other_valid_order,
            row.full_task_success,
            escape(row.error_type),
        )
    console.print(table)
    n = ev.n_runs
    console.print(
        f"Full task success: {ev.full_successes} pass, {n - ev.full_successes} fail (of {n}); "
        f"partially correct: {ev.partials}."
    )
    parts = [
        f"{name} {ev.correct(check)[0]}/{n}"
        for name, check in (
            ("exact count", "count"),
            ("first order", "lexicographic_first"),
            ("second valid order", "other_valid_order"),
        )
    ]
    console.print("By answer: " + "; ".join(parts) + ".")
    for r in ev.runs:
        if not r.full_success or any(not c.matches for c in r.breakdown):
            console.print(f"{escape(r.run.run_id)}: {escape(r.error_detail(truth))}")
    for comp in ev.comparisons:
        console.print(f"[bold]{escape(comp.title)}[/]: {escape(comp.text)}")
    console.print(
        "Descriptive only: with this many runs nothing here is a test or a measure of any "
        "model's general accuracy."
    )


@benchmark_app.command("report")
@_errors
def benchmark_report(
    directory: BenchmarkDir,
    check: Annotated[
        bool,
        typer.Option("--check", help="Make the reports again and compare; write nothing."),
    ] = False,
    report_id: Annotated[
        str | None, typer.Option("--report", help="Write or check only this report ID.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Replace selected reports whose content differs.")
    ] = False,
) -> None:
    """Write the reports benchmark.yaml lists; each covers the runs of its batches."""
    if check and force:
        raise StudyError("--check writes nothing, so it cannot be combined with --force")
    try:
        _benchmark_reports(directory, report_id, check=check, force=force)
    except OSError as exc:
        raise StudyError(f"Could not access benchmark reports in {directory}: {exc}") from None


def _benchmark_reports(directory: Path, report_id: str | None, *, check: bool, force: bool) -> None:
    if not check:
        for path in write_reports(directory, report_id, force=force):
            console.print(f"Report ready: {escape(str(path))}")
        return
    differing = 0
    messages: list[tuple[str, bool]] = []
    with (
        prepare_reports(directory, report_id) as (b, reports),
        stable_report_inputs(b.root, [spec.path for spec, _ in reports], "Saved benchmark report"),
    ):
        for spec, text in reports:
            path = report_path(b, spec)
            if not path.is_file():
                messages.append((f"[red]{escape(str(path))} not found[/]", True))
                differing += 1
                continue
            existing = saved_report_text(path)
            if existing is None:
                messages.append((f"[red]{escape(str(path))} is not valid UTF-8[/]", True))
                differing += 1
                continue
            comparison = compare_reports(existing, text, ignore_volatile=False)
            if comparison.same:
                messages.append(
                    (f"[green]{escape(str(path))} matches the report made now.[/]", True)
                )
                continue
            differing += 1
            messages.append(
                (
                    f"[red]{escape(str(path))} differs from the report made now[/] in "
                    f"{comparison.changed_lines} line(s):",
                    True,
                )
            )
            messages.extend((line, False) for line in comparison.diff[:CHECK_DIFF_LINES])
    for message, markup in messages:
        console.print(message, markup=markup)
    if differing:
        raise typer.Exit(1)
