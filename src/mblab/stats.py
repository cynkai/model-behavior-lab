"""Small, dependency-light statistics with conservative defaults.

* Proportions use the Wilson score interval (sensible at small n and at 0 % or
  100 %), and differences of proportions use Newcombe's hybrid score interval
  (method 10 in Newcombe 1998).
* Differences of medians use a percentile bootstrap driven by
  ``random.Random(seed).random()``, so results are reproducible across Python
  and NumPy versions.

All intervals treat responses as independent observations. Responses to the
same task are correlated, so read them as rough descriptions of uncertainty
for this fixed task set, not as tests of a general claim.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Final

import numpy as np
from numpy.typing import NDArray

_BOOTSTRAP_ELEMENTS: Final = 262_144


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def z_value(confidence: float = 0.95) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    return NormalDist().inv_cdf(0.5 + confidence / 2)


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Interval | None:
    """Wilson score interval for a binomial proportion; ``None`` when n == 0."""
    if n <= 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    return Interval(p, *_wilson_bounds(p, n, z_value(confidence)))


def _wilson_bounds(p: float, n: float, z: float) -> tuple[float, float]:
    """Wilson score bounds for a proportion ``p`` from ``n`` (possibly effective) trials."""
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At either observed boundary the Wilson interval includes that endpoint exactly.
    low = 0.0 if p == 0.0 else max(0.0, centre - half)
    high = 1.0 if p == 1.0 else min(1.0, centre + half)
    return low, high


def newcombe_interval(
    k1: int, n1: int, k2: int, n2: int, confidence: float = 0.95
) -> Interval | None:
    """Newcombe hybrid score interval for p1 - p2; ``None`` if either n is 0."""
    a = wilson_interval(k1, n1, confidence)
    b = wilson_interval(k2, n2, confidence)
    if a is None or b is None:
        return None
    p1, p2 = a.estimate, b.estimate
    diff = p1 - p2
    low = diff - math.sqrt((p1 - a.low) ** 2 + (b.high - p2) ** 2)
    high = diff + math.sqrt((a.high - p1) ** 2 + (p2 - b.low) ** 2)
    return Interval(diff, max(-1.0, low), min(1.0, high))


def stratified_newcombe(
    a: Mapping[str, tuple[int, int]],
    b: Mapping[str, tuple[int, int]],
    confidence: float = 0.95,
) -> Interval | None:
    """Difference of two proportions standardized over strata, with a Newcombe interval.

    ``a`` and ``b`` map a stratum (a task) to ``(successes, n)``. Only strata observed
    in both groups count, each with the same weight, so the estimate is the average of
    the per-stratum differences: what a design that gives every task the same runs sets
    out to measure, and something a different mix of missing or incomplete runs per
    group cannot shift. Each group's standardized proportion gets a Wilson interval with
    the effective sample size ``1 / sum(w**2 / n_k)`` (``w`` = 1 / number of strata), and
    the two are combined as in Newcombe's hybrid score interval — a stratified Newcombe
    interval (cf. Yan & Su, 2010). With the same ``n`` in every stratum it equals
    :func:`newcombe_interval` on the pooled counts. ``None`` without a shared stratum.
    """
    common = [k for k in a if k in b and a[k][1] > 0 and b[k][1] > 0]
    if not common:
        return None
    w = 1 / len(common)
    z = z_value(confidence)
    bounds = []
    for group in (a, b):
        p = sum(group[k][0] / group[k][1] for k in common) * w
        n_effective = 1 / sum(w * w / group[k][1] for k in common)
        bounds.append((p, *_wilson_bounds(p, n_effective, z)))
    (p1, low1, high1), (p2, low2, high2) = bounds
    diff = p1 - p2
    low = diff - math.sqrt((p1 - low1) ** 2 + (high2 - p2) ** 2)
    high = diff + math.sqrt((high1 - p1) ** 2 + (p2 - low2) ** 2)
    return Interval(diff, max(-1.0, low), min(1.0, high))


def _random_doubles(rng: random.Random, count: int) -> NDArray[np.float64]:
    """Return the next ``count`` values of ``rng.random()`` and advance ``rng`` past them.

    ``random.Random`` is MT19937 and builds each double from two 32-bit outputs as
    ``((a >> 5) * 2**26 + (b >> 6)) / 2**53``. numpy's MT19937 takes the same state,
    so the identical sequence is produced in bulk instead of one Python call per draw.
    """
    if count == 0:
        return np.empty(0)
    version, internal, gauss_next = rng.getstate()
    bit_generator = np.random.MT19937()
    bit_generator.state = {
        "bit_generator": "MT19937",
        "state": {"key": np.array(internal[:-1], dtype=np.uint32), "pos": internal[-1]},
    }
    words = bit_generator.random_raw(2 * count).reshape(count, 2)
    high = (words[:, 0] >> np.uint64(5)).astype(np.float64)
    low = (words[:, 1] >> np.uint64(6)).astype(np.float64)
    state = bit_generator.state["state"]
    rng.setstate((version, (*(int(k) for k in state["key"]), int(state["pos"])), gauss_next))
    return (high * 67108864.0 + low) * (1.0 / 9007199254740992.0)


def _median(values: NDArray[np.float64], axis: int | None = None) -> float | NDArray[np.float64]:
    """Keep NumPy rounding, repairing only overflow in the middle-pair sum."""
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.median(values, axis=axis)
    if np.isfinite(result).all():
        return result
    return np.where(np.isfinite(result), result, np.median(values / 2, axis=axis) * 2)


def _quantile(values: NDArray[np.float64], probabilities: Sequence[float]) -> NDArray[np.float64]:
    """Repair overflowing interpolation between finite, opposite-sign endpoints."""
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.quantile(values, probabilities)
    if np.isfinite(result).all() or not np.isfinite(values).all():
        return result
    ordered = np.sort(values)
    indices = (len(ordered) - 1) * np.asarray(probabilities)
    lower = np.floor(indices).astype(np.intp)
    upper = np.ceil(indices).astype(np.intp)
    weight = indices - lower
    repaired = ordered[lower] * (1 - weight) + ordered[upper] * weight
    return np.where(np.isfinite(result), result, repaired)


def _bootstrap_samples(
    values: NDArray[np.float64], rng: random.Random, resamples: int, *, median: bool
) -> NDArray[np.float64]:
    """Reduce batches of draws while retaining the original row-major RNG order."""
    batch_rows = max(1, _BOOTSTRAP_ELEMENTS // values.size)
    reduced = np.empty(resamples)
    reducer = _median if median else np.mean
    for start in range(0, resamples, batch_rows):
        rows = min(batch_rows, resamples - start)
        count = rows * values.size
        indices = (_random_doubles(rng, count) * values.size).astype(np.intp)
        indices = indices.reshape(rows, values.size)
        reduced[start : start + rows] = reducer(values[indices], axis=1)
    return reduced


def bootstrap_median_diff(
    a: Sequence[float],
    b: Sequence[float],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval | None:
    """Percentile-bootstrap interval for median(a) - median(b).

    Sort observations and draw the lexicographically first sample first, so both
    directions of a comparison use the same independent draws. For identical
    samples the bootstrap difference distribution is symmetric. Use the wider of
    the two simulated tails on both sides to retain their full interval.
    """
    left, right = sorted(a), sorted(b)
    if not left or not right:
        return None
    reverse = left > right
    if reverse:
        left, right = right, left
    xa = np.asarray(left, dtype=float)
    xb = np.asarray(right, dtype=float)
    rng = random.Random(seed)
    sampled_a = _bootstrap_samples(xa, rng, resamples, median=True)
    sampled_b = _bootstrap_samples(xb, rng, resamples, median=True)
    diffs = sampled_a - sampled_b
    alpha = 1 - confidence
    low, high = _quantile(diffs, [alpha / 2, 1 - alpha / 2])
    estimate = float(_median(xa) - _median(xb))
    if reverse:
        return Interval(-estimate, float(-high), float(-low))
    if left == right:
        radius = float(max(abs(low), abs(high)))
        return Interval(estimate, -radius, radius)
    return Interval(estimate, float(low), float(high))


def bootstrap_position(
    c: Sequence[float],
    d: Sequence[float],
    o: Sequence[float],
    *,
    statistic: str = "mean",
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval | None:
    """Where ``c`` lies between two references: (S(c) - S(d)) / (S(o) - S(d)).

    S is the mean (for 0/1 outcomes, a proportion) or the median. 0 means "at d", 1 "at
    o", 0.5 halfway, and values outside 0..1 lie beyond a reference. The interval is a
    percentile bootstrap over each group's observations; resamples in which the two
    references coincide are skipped, and no interval is given if more than 5% are.
    An unrepresentable point position is unavailable; any unrepresentable resampled
    position withholds the interval rather than censoring the bootstrap distribution.
    """
    xs = [np.asarray(list(v), dtype=float) for v in (c, d, o)]
    if any(x.size == 0 for x in xs):
        return None
    stat = np.mean if statistic == "mean" else _median
    xc, xd, xo = xs
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        pc, pd, po = (stat(x) for x in (xc, xd, xo))
        gap = po - pd
        estimate = float((pc - pd) / gap)
    if not np.isfinite([pc, pd, po, gap, estimate]).all() or gap == 0:
        return None
    if estimate == 0 and pc != pd:
        # A nonzero ratio underflowed. Zero would place c at the default.
        return None
    rng = random.Random(seed)
    resampled = []
    for x in xs:
        resampled.append(_bootstrap_samples(x, rng, resamples, median=statistic != "mean"))
    rc, rd, ro = resampled
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        gaps = ro - rd
        usable = gaps != 0
        offsets = rc[usable] - rd[usable]
        positions = offsets / gaps[usable]
    if (
        usable.sum() < 0.95 * resamples
        or not np.isfinite(gaps).all()
        or not np.isfinite(positions).all()
        or ((positions == 0) & (offsets != 0)).any()
    ):
        return Interval(estimate, math.nan, math.nan)
    alpha = 1 - confidence
    low, high = _quantile(positions, [alpha / 2, 1 - alpha / 2])
    return Interval(estimate, float(low), float(high))


def bootstrap_position_by_stratum(
    c: Mapping[str, Sequence[float]],
    d: Mapping[str, Sequence[float]],
    o: Mapping[str, Sequence[float]],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval | None:
    """:func:`bootstrap_position` for proportions standardized over strata (tasks).

    Each group's value is the mean of its per-stratum means over the strata observed in
    all three groups, and resampling stays within each stratum. When every resample gives
    the same position (all-or-nothing outcomes in every stratum), the bootstrap says
    nothing about uncertainty, so no interval is given.
    """
    common = sorted(k for k in c if k in d and k in o and len(c[k]) and len(d[k]) and len(o[k]))
    if not common:
        return None

    def point(group: Mapping[str, Sequence[float]]) -> float:
        return float(np.mean([np.mean(group[k]) for k in common]))

    gap = point(o) - point(d)
    if gap == 0:
        return None
    estimate = (point(c) - point(d)) / gap
    rng = random.Random(seed)
    resampled = []
    for group in (c, d, o):
        total = np.zeros(resamples)
        for k in common:
            x = np.asarray(list(group[k]), dtype=float)
            total += _bootstrap_samples(x, rng, resamples, median=False)
        resampled.append(total / len(common))
    rc, rd, ro = resampled
    gaps = ro - rd
    usable = gaps != 0
    if usable.sum() < 0.95 * resamples:
        return Interval(estimate, math.nan, math.nan)
    alpha = 1 - confidence
    low, high = np.quantile((rc[usable] - rd[usable]) / gaps[usable], [alpha / 2, 1 - alpha / 2])
    if low == high:
        return Interval(estimate, math.nan, math.nan)
    return Interval(estimate, float(low), float(high))


def describe(values: Sequence[float]) -> dict[str, float | int | None]:
    """n, median, quartiles, min and max (``None`` when empty)."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"n": 0, "median": None, "q1": None, "q3": None, "min": None, "max": None}
    q1, q3 = np.quantile(arr, [0.25, 0.75])
    # Linear interpolation at 0.5 can round differently from the middle-pair
    # average used by comparisons and relative positions.
    med = _median(arr)
    return {
        "n": int(arr.size),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
