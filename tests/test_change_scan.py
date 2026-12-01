from __future__ import annotations

import random
from collections.abc import Sequence
from itertools import product

import pytest

from mblab.change_scan import ScanResult, scan_accuracy


def _exhaustive_oracle(
    outcomes: Sequence[bool], tasks: Sequence[str], cuts: Sequence[int]
) -> ScanResult:
    """Enumerate all binary strings and retain exactly the conditional sample space."""
    n = len(outcomes)
    totals = {
        task: sum(y for y, t in zip(outcomes, tasks, strict=True) if t == task) for task in tasks
    }

    def score(values: Sequence[bool]) -> tuple[int, int]:
        statistics = [abs(n * sum(values[:k]) - k * sum(values)) for k in cuts]
        best = max(statistics)
        return cuts[statistics.index(best)], best

    split, observed = score(outcomes)
    candidates = [
        values
        for values in product((False, True), repeat=n)
        if all(
            sum(y for y, t in zip(values, tasks, strict=True) if t == task) == total
            for task, total in totals.items()
        )
    ]
    extreme = sum(score(values)[1] >= observed for values in candidates)
    return ScanResult(split, observed, extreme / len(candidates), "exact", len(candidates))


@pytest.mark.parametrize("tasks", [("a",) * 6, tuple("aababb"), tuple("abccba")])
@pytest.mark.parametrize("cuts", [(1, 2, 3, 4, 5), (2, 4), (3,)])
def test_exact_matches_exhaustive_oracle_for_every_binary_outcome(
    tasks: tuple[str, ...], cuts: tuple[int, ...]
) -> None:
    # Given all possible observed binary sequences, including ties and both directions.
    outcomes = list(product((False, True), repeat=len(tasks)))
    expected = [_exhaustive_oracle(values, tasks, cuts) for values in outcomes]
    # When scanning the observed sequences.
    actual = [scan_accuracy(values, tasks, cuts, seed=7) for values in outcomes]
    # Then every result agrees with an independent exhaustive conditional oracle.
    assert actual == expected


def test_exact_conditions_away_change_caused_only_by_task_mix() -> None:
    # Given a perfect-looking time split produced entirely by two constant tasks.
    outcomes = [True] * 5 + [False] * 5
    tasks = ["easy"] * 5 + ["hard"] * 5
    # When scanning all splits.
    result = scan_accuracy(outcomes, tasks, list(range(1, 10)), seed=0)
    # Then the conditional sample space is fixed and the apparent change is unsurprising.
    assert result == ScanResult(5, 25, 1.0, "exact", 1)


def test_exact_handles_many_fixed_groups_without_recursion_depth_growth() -> None:
    # Given more fixed groups than the Python recursion limit plus one variable group.
    outcomes = [False] * 2000 + [False, True]
    tasks = [f"fixed-{i}" for i in range(2000)] + ["variable"] * 2
    # When scanning the only position affected by the variable group.
    result = scan_accuracy(outcomes, tasks, [2001], seed=0)
    # Then both assignments are enumerated without recursing through fixed groups.
    assert result == ScanResult(2001, 2001, 0.5, "exact", 2)


@pytest.mark.parametrize(
    "n, method, permutations", [(9999, "exact", 9999), (10000, "monte_carlo", 9999)]
)
def test_assignment_limit_selects_exact_or_sampled_method(
    n: int, method: str, permutations: int
) -> None:
    # Given a single success and exactly n distinct conditional assignments.
    outcomes = [True] + [False] * (n - 1)
    # When scanning one cut at the exact enumeration limit.
    result = scan_accuracy(outcomes, ["a"] * n, [1], seed=0)
    # Then method and count respect the inclusive 9999-assignment threshold.
    assert (result.method, result.permutations) == (method, permutations)
    assert result.p_value > 0


def test_monte_carlo_is_reproducible_and_does_not_mutate_global_random_state() -> None:
    # Given a conditional sample space above the enumeration limit.
    outcomes = [True] * 10 + [False] * 10
    tasks = ["a"] * 20
    state = random.getstate()
    # When repeating the same scan with a private fixed seed.
    results = [scan_accuracy(outcomes, tasks, list(range(1, 20)), seed=19) for _ in range(2)]
    # Then sampling is repeatable, has a nonzero inclusive tail, and leaves global RNG alone.
    assert results[0] == results[1]
    assert results[0].method == "monte_carlo"
    assert results[0].permutations == 9999
    assert 0 < results[0].p_value <= 1
    assert random.getstate() == state


def test_monte_carlo_plus_one_when_no_sample_is_as_extreme() -> None:
    # Given a perfect half split whose random occurrence is exceptionally rare.
    outcomes = [True] * 40 + [False] * 40
    # When sampling the very large conditional space.
    result = scan_accuracy(outcomes, ["a"] * 80, [40], seed=42)
    # Then the plus-one correction prevents a zero p-value.
    assert result.p_value == 0.0001


def test_monte_carlo_agrees_with_conditional_exhaustive_tail() -> None:
    # Given two variable tasks, one with a majority of successes, and 10584 assignments.
    outcomes = [True] * 3 + [False] * 6 + [True] * 5 + [False] * 4
    tasks = ["a"] * 9 + ["b"] * 9
    cuts = list(range(1, 18))
    expected = _exhaustive_oracle(outcomes, tasks, cuts)
    # When sampling and rescanning every cut for each draw.
    result = scan_accuracy(outcomes, tasks, cuts, seed=31)
    # Then the sampled inclusive tail agrees with the independently enumerated tail.
    assert result.method == "monte_carlo"
    assert (result.split, result.statistic) == (expected.split, expected.statistic)
    assert result.p_value == pytest.approx(expected.p_value, abs=0.02)


@pytest.mark.parametrize("seed, p_value", [(0, 0.375), (19, 0.3807), (31, 0.3795)])
def test_sampled_tail_retains_seeded_results(seed: int, p_value: float) -> None:
    outcomes = [True] * 3 + [False] * 6 + [True] * 5 + [False] * 4
    tasks = ["a"] * 9 + ["b"] * 9
    result = scan_accuracy(outcomes, tasks, list(range(1, 18)), seed)
    assert result == ScanResult(14, 32, p_value, "monte_carlo", 9999)


@pytest.mark.parametrize("seed, p_value", [(0, 0.0001), (19, 0.0001), (31, 0.0002)])
def test_sampled_tail_preserves_rare_full_scan_matches(seed: int, p_value: float) -> None:
    result = scan_accuracy([True] * 10 + [False] * 10, ["a"] * 20, list(range(1, 20)), seed)
    assert result == ScanResult(10, 100, p_value, "monte_carlo", 9999)


def test_zero_statistic_preserves_sample_count_and_earliest_tied_cut() -> None:
    result = scan_accuracy([True, False] * 20, ["a"] * 40, list(range(4, 40, 4)), seed=19)
    assert result == ScanResult(4, 0, 1.0, "monte_carlo", 9999)
