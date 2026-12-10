from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from mblab import stats


def legacy_samples(
    values: NDArray[np.float64], rng: random.Random, resamples: int, *, median: bool
) -> NDArray[np.float64]:
    indices = np.array(
        [[int(rng.random() * values.size) for _ in range(values.size)] for _ in range(resamples)]
    )
    reducer = np.median if median else np.mean
    return reducer(values[indices], axis=1)


@pytest.mark.parametrize("budget", [1, 13, 41, 10000])
@pytest.mark.parametrize("median", [False, True])
def test_batches_preserve_samples_and_random_state(
    monkeypatch: pytest.MonkeyPatch, budget: int, median: bool
) -> None:
    monkeypatch.setattr(stats, "_BOOTSTRAP_ELEMENTS", budget)
    actual_rng, expected_rng = random.Random(519), random.Random(519)
    for group in ([0.1, 9.0, -3.5], [1e16, -1e16, 0.2, 0.3], [42.0]):
        values = np.asarray(group)
        expected = legacy_samples(values, expected_rng, 37, median=median)
        actual = stats._bootstrap_samples(values, actual_rng, 37, median=median)
        np.testing.assert_array_equal(actual, expected)
        assert actual_rng.getstate() == expected_rng.getstate()


def median_difference() -> stats.Interval | None:
    return stats.bootstrap_median_diff(
        [2.3, 7.5, 9.2, 12.4], [0.1, 1.2, 3.4], resamples=37, seed=61
    )


def mean_position() -> stats.Interval | None:
    return stats.bootstrap_position(
        [3.2, 4.1, 5.7], [0.1, 1.2], [7.3, 8.2, 9.1, 10.8], resamples=37, seed=61
    )


def median_position() -> stats.Interval | None:
    return stats.bootstrap_position(
        [3.2, 4.1, 5.7],
        [0.1, 1.2],
        [7.3, 8.2, 9.1, 10.8],
        statistic="median",
        resamples=37,
        seed=61,
    )


def stratified_position() -> stats.Interval | None:
    return stats.bootstrap_position_by_stratum(
        {"z": [0.0, 1.0, 1.0], "a": [0.0, 1.0], "unshared": [1.0]},
        {"a": [0.0, 0.0, 0.0], "z": [0.0, 0.0, 0.0, 1.0]},
        {"z": [1.0, 1.0], "a": [1.0, 1.0, 1.0]},
        resamples=37,
        seed=61,
    )


@pytest.mark.parametrize(
    "call", [median_difference, mean_position, median_position, stratified_position]
)
@pytest.mark.parametrize("budget", [1, 13, 41])
def test_public_intervals_equal_full_matrix_reference(
    monkeypatch: pytest.MonkeyPatch, call: Callable[[], stats.Interval | None], budget: int
) -> None:
    monkeypatch.setattr(stats, "_BOOTSTRAP_ELEMENTS", budget)
    actual = call()
    monkeypatch.setattr(stats, "_bootstrap_samples", legacy_samples)
    expected = call()
    assert actual is not None and expected is not None
    np.testing.assert_array_equal(
        [actual.estimate, actual.low, actual.high], [expected.estimate, expected.low, expected.high]
    )


@pytest.mark.parametrize("budget,size", [(13, 4), (3, 7)])
def test_sample_allocations_fit_budget_or_one_row(
    monkeypatch: pytest.MonkeyPatch, budget: int, size: int
) -> None:
    monkeypatch.setattr(stats, "_BOOTSTRAP_ELEMENTS", budget)
    original = stats._random_doubles
    counts: list[int] = []

    def tracked(rng: random.Random, count: int) -> NDArray[np.float64]:
        counts.append(count)
        return original(rng, count)

    monkeypatch.setattr(stats, "_random_doubles", tracked)
    stats._bootstrap_samples(np.arange(size, dtype=float), random.Random(5), 11, median=True)
    assert len(counts) > 1
    assert sum(counts) == size * 11
    assert max(counts) <= max(budget, size)
    assert all(count % size == 0 for count in counts)


def test_empty_and_undefined_position_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats, "_BOOTSTRAP_ELEMENTS", 3)
    assert stats.bootstrap_median_diff([], [1.0]) is None
    assert stats.bootstrap_position([], [1.0], [2.0]) is None
    assert stats.bootstrap_position([1.0], [1.0], [1.0]) is None
    assert stats.bootstrap_position_by_stratum({"a": [1.0]}, {"b": [0.0]}, {"c": [1.0]}) is None
    for call in (
        lambda: stats.bootstrap_position([0.0, 1.0], [0.0, 0.0], [0.0, 1.0], resamples=37),
        lambda: stats.bootstrap_position_by_stratum(
            {"a": [1.0]}, {"a": [0.0]}, {"a": [1.0]}, resamples=37
        ),
    ):
        actual = call()
        with monkeypatch.context() as patch:
            patch.setattr(stats, "_bootstrap_samples", legacy_samples)
            expected = call()
        assert actual is not None and expected is not None
        assert actual.estimate == expected.estimate
        assert np.isnan(actual.low) and np.isnan(actual.high)
        assert np.isnan(expected.low) and np.isnan(expected.high)


@pytest.mark.parametrize(
    "call", [median_difference, mean_position, median_position, stratified_position]
)
def test_public_bootstraps_allocate_bounded_batches(
    monkeypatch: pytest.MonkeyPatch, call: Callable[[], stats.Interval | None]
) -> None:
    monkeypatch.setattr(stats, "_BOOTSTRAP_ELEMENTS", 13)
    original = stats._random_doubles
    counts: list[int] = []

    def tracked(rng: random.Random, count: int) -> NDArray[np.float64]:
        counts.append(count)
        return original(rng, count)

    monkeypatch.setattr(stats, "_random_doubles", tracked)
    assert call() is not None
    assert len(counts) > 3
    assert max(counts) <= 13
