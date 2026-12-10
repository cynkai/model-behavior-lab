from __future__ import annotations

import random

import numpy as np
import pytest

from mblab.stats import _random_doubles


@pytest.mark.parametrize("seed", [0, 7, 2**40 + 3])
@pytest.mark.parametrize("count", [0, 1, 623, 624, 625, 5000])
def test_bulk_draws_match_random_random_exactly(seed: int, count: int) -> None:
    # Given two generators with the same seed, one already advanced partway through its state.
    reference, bulk = random.Random(seed), random.Random(seed)
    for r in (reference, bulk):
        r.random()
    # When one draws one value at a time and the other draws in bulk,
    expected = [reference.random() for _ in range(count)]
    got = _random_doubles(bulk, count)
    # then the values are identical and both generators continue identically.
    assert got.tolist() == expected
    assert bulk.getstate() == reference.getstate()
    assert bulk.random() == reference.random()


def test_bulk_draws_keep_a_pending_gauss_value() -> None:
    reference, bulk = random.Random(11), random.Random(11)
    reference.gauss(0, 1)
    bulk.gauss(0, 1)
    expected = np.array([reference.random() for _ in range(10)])
    assert np.array_equal(_random_doubles(bulk, 10), expected)
    assert bulk.gauss(0, 1) == reference.gauss(0, 1)
