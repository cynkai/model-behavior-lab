"""Task-conditioned, two-sided maximum accuracy change scans."""

from __future__ import annotations

import random
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Final, Literal

_PERMUTATIONS: Final = 9999


@dataclass(frozen=True, slots=True)
class ScanResult:
    split: int
    statistic: int
    p_value: float
    method: Literal["exact", "monte_carlo"]
    permutations: int


@dataclass(frozen=True, slots=True)
class _VariableTask:
    bins: tuple[int, ...]
    minority: int
    sign: int


def _bounded_combinations(n: int, k: int, bound: int) -> int:
    """Return n choose k, or bound + 1 as soon as the bound is exceeded."""
    count = 1
    for i in range(1, min(k, n - k) + 1):
        count = count * (n - i + 1) // i
        if count > bound:
            return bound + 1
    return count


def scan_accuracy(
    outcomes: Sequence[bool], tasks: Sequence[str], cuts: Sequence[int], seed: int
) -> ScanResult:
    """Scan eligible cuts, conditioning on each task's observed success count.

    Inputs are prevalidated: equally sized nonempty outcomes/tasks and nonempty,
    strictly increasing cuts in 1..n-1. The caller supplies the stable time order.
    Ties select the earliest cut. Each permutation tests the inclusive tail of the
    two-sided maximum integer statistic, stopping once any cut reaches it.

    Exact enumeration streams at most 9999 assignments. Larger spaces use 9999
    independent uniform draws with replacement and the plus-one correction.
    Storage is O(n + cuts); each draw costs O(cuts + summed task minorities).
    """
    n = len(outcomes)
    total = sum(outcomes)
    groups: dict[str, list[int]] = {}
    hits: dict[str, int] = {}
    observed = [0] * (len(cuts) + 1)
    for i, (task, outcome) in enumerate(zip(tasks, outcomes, strict=True)):
        bin_index = bisect_right(cuts, i)
        groups.setdefault(task, []).append(bin_index)
        hits[task] = hits.get(task, 0) + outcome
        observed[bin_index] += outcome

    def maximum(bin_hits: Sequence[int]) -> tuple[int, int]:
        prefix = 0
        best = -1
        split = cuts[0]
        for k, count in zip(cuts, bin_hits, strict=False):
            prefix += count
            statistic = abs(n * prefix - k * total)
            if statistic > best:
                best = statistic
                split = k
        return split, best

    split, statistic = maximum(observed)

    def reaches_observed(bin_hits: Sequence[int]) -> bool:
        prefix = 0
        for k, count in zip(cuts, bin_hits, strict=False):
            prefix += count
            if abs(n * prefix - k * total) >= statistic:
                return True
        return False

    baseline = [0] * (len(cuts) + 1)
    variable = []
    space = 1
    for task, bins in groups.items():
        successes = hits[task]
        majority = successes > len(bins) // 2
        minority = min(successes, len(bins) - successes)
        if majority:
            for bin_index in bins:
                baseline[bin_index] += 1
        if minority:
            variable.append(_VariableTask(tuple(bins), minority, -1 if majority else 1))
            if space <= _PERMUTATIONS:
                space *= _bounded_combinations(len(bins), minority, _PERMUTATIONS // space)

    if space <= _PERMUTATIONS:

        def enumerate_tail(depth: int) -> int:
            # Every variable group has at least two assignments, so depth <= 13.
            if depth == len(variable):
                return int(reaches_observed(baseline))
            group = variable[depth]
            extreme = 0
            for selected in combinations(group.bins, group.minority):
                for bin_index in selected:
                    baseline[bin_index] += group.sign
                extreme += enumerate_tail(depth + 1)
                for bin_index in selected:
                    baseline[bin_index] -= group.sign
            return extreme

        extreme = enumerate_tail(0)
        return ScanResult(split, statistic, extreme / space, "exact", space)

    rng = random.Random(seed)
    extreme = 0
    for _ in range(_PERMUTATIONS):
        draw = baseline.copy()
        for group in variable:
            for bin_index in rng.sample(group.bins, group.minority):
                draw[bin_index] += group.sign
        extreme += reaches_observed(draw)
    return ScanResult(
        split, statistic, (extreme + 1) / (_PERMUTATIONS + 1), "monte_carlo", _PERMUTATIONS
    )
