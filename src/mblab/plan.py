"""Run-plan generation: every condition x task x repetition, in a seeded random order."""

from __future__ import annotations

import random
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from mblab import __version__
from mblab.schema import ExperimentDefinition, PlannedRun, RunPlan

#: Prefix of every run id in a pilot study's plan, so a pilot record or a filled-in
#: pilot CSV can never be taken for a run of the main study.
PILOT_RUN_PREFIX = "pilot:"


def plan_integrity_errors(plan: RunPlan) -> list[str]:
    """Check registration against its original snapshot, allowing custom IDs and order."""
    errors = []
    run_ids = [run.run_id for run in plan.runs]
    if len(set(run_ids)) != len(run_ids):
        errors.append("plan.json contains duplicate run ids.")
    if sorted(run.sequence for run in plan.runs) != list(range(1, len(plan.runs) + 1)):
        errors.append("plan.json sequence numbers are not 1..N.")
    try:
        definition = ExperimentDefinition.model_validate(plan.definition_snapshot)
    except ValidationError:
        errors.append("plan.json definition snapshot is not a valid experiment definition.")
        return errors
    if definition.sha256() != plan.definition_sha256:
        errors.append("plan.json definition snapshot does not match its registered hash.")
    if (
        plan.experiment_id != definition.experiment_id
        or plan.experiment_version != definition.experiment_version
        or plan.strategy != definition.randomization.strategy
    ):
        errors.append("plan identity or strategy differs from the definition.")

    conditions = {condition.id: condition for condition in definition.conditions}
    task_ids = {task.id for task in definition.tasks}
    slots = [(run.condition_id, run.task_id, run.repetition) for run in plan.runs]
    if (
        len(slots) != definition.planned_run_count
        or len(set(slots)) != len(slots)
        or any(
            condition not in conditions
            or task not in task_ids
            or not 1 <= rep <= definition.repetitions
            for condition, task, rep in slots
        )
    ):
        errors.append("plan does not contain the complete registered run matrix.")
    for run in plan.runs:
        condition = conditions.get(run.condition_id)
        if condition is None:
            continue
        block = (
            run.repetition if definition.randomization.strategy == "blocked_by_repetition" else 1
        )
        if (
            run.experiment_id != definition.experiment_id
            or run.experiment_version != definition.experiment_version
            or run.platform != definition.platform
            or run.execution_method != definition.execution_method
            or run.model_selection != condition.model_selection
            or run.message_override != condition.message_override
            or run.block != block
        ):
            errors.append("a planned run differs from its registered condition.")
            break
    return errors


def registered_definition(plan: RunPlan | None) -> ExperimentDefinition | None:
    """Read historical settings only from a snapshot matching its registered hash."""
    if plan is None:
        return None
    try:
        original = ExperimentDefinition.model_validate(plan.definition_snapshot)
    except ValidationError:
        return None
    return original if original.sha256() == plan.definition_sha256 else None


def incompatible_conditions(plan: RunPlan | None, current: ExperimentDefinition) -> set[str]:
    """Registered assignments that cannot be interpreted under the working settings."""
    if plan is None or plan.definition_sha256 == current.sha256():
        return set()
    original = registered_definition(plan)
    if original is None:
        # The registration itself is invalid. Validation reports the specific damage.
        return {run.condition_id for run in plan.runs}
    if (
        original.experiment_id != current.experiment_id
        or original.experiment_version != current.experiment_version
        or original.service != current.service
        or original.platform != current.platform
        or original.execution_method != current.execution_method
        or original.api != current.api
    ):
        return {c.id for c in original.conditions}

    # Selection labels identify settings in the client. Observed aliases, condition
    # descriptions and scoring rules may be edited without changing what was selected.
    options = {o.id: (o.label, o.reasoning_effort) for o in current.selection_options}
    changed = {
        o.id
        for o in original.selection_options
        if options.get(o.id) != (o.label, o.reasoning_effort)
    }
    assignments = {c.id: (c.model_selection, c.message_override) for c in current.conditions}
    return {
        c.id
        for c in original.conditions
        if assignments.get(c.id) != (c.model_selection, c.message_override)
        or c.model_selection in changed
        or c.message_override in changed
    }


def undefined_plan_runs(plan: RunPlan, definition: ExperimentDefinition) -> list[str]:
    """Run IDs whose condition or task no longer exists in the working definition."""
    conditions = {condition.id for condition in definition.conditions}
    tasks = {task.id for task in definition.tasks}
    return [
        run.run_id
        for run in plan.runs
        if run.condition_id not in conditions or run.task_id not in tasks
    ]


def make_run_id(condition_id: str, task_id: str, repetition: int) -> str:
    # ':' cannot appear in identifiers, so run ids are unambiguous.
    return f"{condition_id}:{task_id}:r{repetition}"


def planned_prompt(plan: RunPlan, task_id: str) -> str | None:
    """The prompt of ``task_id`` as pre-registered in plan.json's definition snapshot."""
    tasks = plan.definition_snapshot.get("tasks", [])
    if not isinstance(tasks, list):
        return None
    for task in tasks:
        if isinstance(task, dict) and task.get("id") == task_id:
            prompt = task.get("prompt")
            return prompt if isinstance(prompt, str) else None
    return None


def seeded_shuffle(items: list[Any], rng: random.Random) -> None:
    """Fisher-Yates shuffle driven only by ``rng.random()``.

    ``random.shuffle`` is not guaranteed to give the same order across Python
    versions, but ``Random(seed).random()`` is, so plans stay reproducible.
    """
    for i in range(len(items) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        items[i], items[j] = items[j], items[i]


def generate_plan(
    definition: ExperimentDefinition,
    *,
    seed: int | None = None,
    now: datetime | None = None,
) -> RunPlan:
    seed = definition.randomization.seed if seed is None else seed
    strategy = definition.randomization.strategy
    rng = random.Random(seed)
    cells = [(c.id, t.id) for c in definition.conditions for t in definition.tasks]

    ordered: list[tuple[str, str, int, int]] = []
    if strategy == "blocked_by_repetition":
        for rep in range(1, definition.repetitions + 1):
            block = [(c, t, rep, rep) for c, t in cells]
            seeded_shuffle(block, rng)
            ordered.extend(block)
    else:
        everything = [
            (c, t, rep, 1) for rep in range(1, definition.repetitions + 1) for c, t in cells
        ]
        seeded_shuffle(everything, rng)
        ordered = everything

    prefix = PILOT_RUN_PREFIX if definition.pilot else ""
    runs = []
    for sequence, (cond_id, task_id, rep, block) in enumerate(ordered, start=1):
        cond = definition.condition(cond_id)
        runs.append(
            PlannedRun(
                run_id=prefix + make_run_id(cond_id, task_id, rep),
                sequence=sequence,
                block=block,
                experiment_id=definition.experiment_id,
                experiment_version=definition.experiment_version,
                platform=definition.platform,
                execution_method=definition.execution_method,
                condition_id=cond_id,
                model_selection=cond.model_selection,
                message_override=cond.message_override,
                task_id=task_id,
                repetition=rep,
            )
        )

    return RunPlan(
        experiment_id=definition.experiment_id,
        experiment_version=definition.experiment_version,
        definition_sha256=definition.sha256(),
        definition_snapshot=definition.model_dump(mode="json"),
        seed=seed,
        strategy=strategy,
        generated_at=now or datetime.now().astimezone(),
        tool_version=__version__,
        runs=runs,
    )


def diff_snapshots(old: Any, new: Any, path: str = "") -> list[str]:
    """List dotted paths whose values differ between two JSON-like structures."""
    if isinstance(old, dict) and isinstance(new, dict):
        changes: list[str] = []
        for key in sorted(set(old) | set(new), key=str):
            sub = f"{path}.{key}" if path else str(key)
            if key not in old:
                changes.append(f"{sub} (added)")
            elif key not in new:
                changes.append(f"{sub} (removed)")
            else:
                changes.extend(diff_snapshots(old[key], new[key], sub))
        return changes
    if isinstance(old, list) and isinstance(new, list):
        changes = []
        # Lists of objects with ids (conditions, tasks, ...) are compared by id.
        if all(isinstance(x, dict) and isinstance(x.get("id"), str) for x in old + new):
            old_by = {x["id"]: x for x in old}
            new_by = {x["id"]: x for x in new}
            for key in list(old_by) + [k for k in new_by if k not in old_by]:
                sub = f"{path}[{key}]"
                if key not in new_by:
                    changes.append(f"{sub} (removed)")
                elif key not in old_by:
                    changes.append(f"{sub} (added)")
                else:
                    changes.extend(diff_snapshots(old_by[key], new_by[key], sub))
            return changes
        if old != new:
            return [path]
        return []
    return [] if old == new else [path]
