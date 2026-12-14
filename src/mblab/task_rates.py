"""Outcome counts and equally weighted task rates for comparable groups of runs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TypedDict


@dataclass(slots=True)
class ConditionOutcomes:
    """Accumulate the outcome column from build_results for one condition."""

    included: int = 0
    scored: Counter[str] = field(default_factory=Counter)
    correct: Counter[str] = field(default_factory=Counter)
    decided: Counter[str] = field(default_factory=Counter)

    def add(self, task_id: str, outcome: str) -> None:
        if outcome == "excluded":
            return
        self.included += 1
        if outcome == "pending":
            return
        self.decided[task_id] += 1
        if outcome in ("correct", "incorrect", "format_failure"):
            self.scored[task_id] += 1
            if outcome == "correct":
                self.correct[task_id] += 1


class WeightedRate(TypedDict):
    eligible_runs: int
    rate: float | None
    correct_by_task: dict[str, int]
    eligible_by_task: dict[str, int]


def rates_on_common_tasks(
    groups: Sequence[ConditionOutcomes], *, success: bool
) -> tuple[list[str], list[WeightedRate]]:
    """Compute each group's mean task rate over the same positive denominators."""
    eligible = [g.decided if success else g.scored for g in groups]
    # Only observed tasks have counter entries. Reading a missing key leaves it absent.
    common = sorted(set(eligible[0]).intersection(*eligible[1:])) if eligible else []
    rates: list[WeightedRate] = []
    for group, counts in zip(groups, eligible, strict=True):
        correct = {task: group.correct[task] for task in common}
        denominators = {task: counts[task] for task in common}
        total = sum(Fraction(correct[task], denominators[task]) for task in common)
        rates.append(
            {
                "eligible_runs": sum(denominators.values()),
                "rate": float(total / len(common)) if common else None,
                "correct_by_task": correct,
                "eligible_by_task": denominators,
            }
        )
    return common, rates
