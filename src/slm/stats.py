"""Standard errors, intervals and tests for scores on a fixed question set.

The formulas follow Miller (2024, arXiv 2411.00640), as PROTOCOL.md chapter 6
fixes. Sections 2 and 4 of the paper were read on December 23, 2026.

- The standard error of a mean score is the sample variance with 1/(n - 1)
  over n, under the square root (Miller, equation 1).
- The clustered standard error adds, for every cluster, the cross products
  of the deviations of every pair of distinct questions in it, over n squared
  (equation 4). MMLU's clusters are its subjects.
- A paired comparison of two models on the same questions takes the standard
  error of the per question differences (equation 7), and with clusters the
  sum over every pair of questions in a cluster, the same question twice
  included, under the square root and over n (equation 8).

A single score on a set of fewer than 300 items gets a Wilson interval
(Wilson 1927, doi 10.1080/01621459.1927.10502953). Holm's step down method
(Holm 1979, doi 10.2307/4615733) corrects a family of tests. The ratio of
means that H5 uses gets a percentile interval from a seeded bootstrap of the
pairs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import NormalDist
from typing import Hashable, Sequence

import numpy as np

Z95 = NormalDist().inv_cdf(0.975)


def _array(scores: Sequence[float]) -> np.ndarray:
    a = np.asarray(scores, dtype=np.float64)
    if a.ndim != 1 or a.size < 2:
        raise ValueError("need at least two scores")
    return a


def mean_se(scores: Sequence[float]) -> float:
    """Standard error of the mean score, Miller equation 1."""
    s = _array(scores)
    return math.sqrt(s.var(ddof=1) / s.size)


def clustered_se(scores: Sequence[float], clusters: Sequence[Hashable]) -> float:
    """Standard error of the mean score with questions grouped in clusters, Miller equation 4.

    Within a cluster the sum over pairs of distinct questions of the products
    of their deviations equals the square of the summed deviations less the
    sum of the squared deviations.
    """
    s = _array(scores)
    if len(clusters) != s.size:
        raise ValueError("one cluster label per score")
    dev = s - s.mean()
    sums: dict[Hashable, float] = defaultdict(float)
    squares: dict[Hashable, float] = defaultdict(float)
    for d, c in zip(dev, clusters):
        sums[c] += d
        squares[c] += d * d
    cross = sum(sums[c] ** 2 - squares[c] for c in sums)
    return math.sqrt(mean_se(s) ** 2 + cross / s.size ** 2)


@dataclass(frozen=True)
class PairedDifference:
    """Model A minus model B on the same questions."""

    n: int
    mean_a: float
    mean_b: float
    difference: float
    se: float
    low: float
    high: float
    correlation: float


def paired_difference(a: Sequence[float], b: Sequence[float], clusters: Sequence[Hashable] | None = None,
                      level: float = 0.95) -> PairedDifference:
    """Paired difference of two models' per question scores, Miller equations 7 and 8."""
    x, y = _array(a), _array(b)
    if x.size != y.size:
        raise ValueError("both models must score the same questions")
    d = x - y
    n = d.size
    if clusters is None:
        se = mean_se(d)
    else:
        if len(clusters) != n:
            raise ValueError("one cluster label per score")
        dev = d - d.mean()
        sums: dict[Hashable, float] = defaultdict(float)
        for v, c in zip(dev, clusters):
            sums[c] += v
        se = math.sqrt(sum(v * v for v in sums.values())) / n
    z = NormalDist().inv_cdf(0.5 + level / 2)
    corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    diff = float(d.mean())
    return PairedDifference(n, float(x.mean()), float(y.mean()), diff, se, diff - z * se, diff + z * se, corr)


def two_sided_p(estimate: float, se: float) -> float:
    """Two sided p value of a normal test that the true value is zero."""
    if se <= 0:
        raise ValueError("standard error must be positive")
    return 2 * (1 - NormalDist().cdf(abs(estimate / se)))


def wilson_interval(correct: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion of correct answers."""
    if n <= 0 or not 0 <= correct <= n:
        raise ValueError("need 0 <= correct <= n and n > 0")
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def holm(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Which hypotheses Holm's step down method rejects, in the order given.

    The k smallest p value, counting from 0, is compared with alpha / (m - k),
    and testing stops at the first that is not below its threshold.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    reject = [False] * m
    for k, i in enumerate(order):
        if p_values[i] >= alpha / (m - k):
            break
        reject[i] = True
    return reject


def holm_adjusted(p_values: Sequence[float]) -> list[float]:
    """Holm adjusted p values, in the order given: reject at alpha when the adjusted value is below alpha."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p_values[i]))
        adjusted[i] = running
    return adjusted


@dataclass(frozen=True)
class RatioInterval:
    ratio: float
    low: float
    high: float
    resamples: int
    seed: int
    level: float


def bootstrap_ratio_of_means(numerator: Sequence[float], denominator: Sequence[float], *, resamples: int = 10_000,
                             seed: int = 3002, level: float = 0.95) -> RatioInterval:
    """Mean of the numerators over mean of the denominators, with a paired percentile bootstrap interval.

    Each resample draws pairs with replacement, so a pair's numerator and
    denominator stay together. H5 uses (patched minus corrupted) over (clean
    minus corrupted), 10,000 resamples and seed 3002, at level 0.95 or at
    1 - 0.05 / k under Holm's correction.
    """
    x, y = _array(numerator), _array(denominator)
    if x.size != y.size:
        raise ValueError("numerators and denominators must pair up")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(resamples, x.size))
    ratios = x[idx].mean(axis=1) / y[idx].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(ratios, [tail, 1 - tail])
    return RatioInterval(float(x.mean() / y.mean()), float(low), float(high), resamples, seed, level)
