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
(Wilson 1927, doi 10.1080/01621459.1927.10502953). The chance label of
amendment 6 uses the exact interval of Clopper and Pearson (1934, doi
10.1093/biomet/26.4.404), found from binomial tails summed in log space.
Holm's step down method (Holm 1979, doi 10.2307/4615733) corrects a family
of tests. The ratio of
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
    """Two sided p value of a normal test that the true value is zero.

    A standard error of zero means every question gave the same difference,
    so the p value is 1 when that difference is zero and 0 otherwise.
    """
    if se < 0:
        raise ValueError("standard error cannot be negative")
    if se == 0:
        return 1.0 if estimate == 0 else 0.0
    return math.erfc(abs(estimate / se) / math.sqrt(2))  # 2 (1 - Phi(|z|)), exact in the far tail


def wilson_interval(correct: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion of correct answers."""
    if n <= 0 or not 0 <= correct <= n:
        raise ValueError("need 0 <= correct <= n and n > 0")
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # At 0 or n correct the exact bound is 0 or 1, which the subtraction misses by a rounding error.
    low = 0.0 if correct == 0 else centre - half
    high = 1.0 if correct == n else centre + half
    return low, high


def _binomial_sum(log_coef: Sequence[float], n: int, p: float, lo: int, hi: int) -> float:
    """P(lo <= X <= hi) for X binomial with n trials and success probability p, with 0 < p < 1."""
    lp, lq = math.log(p), math.log1p(-p)
    terms = [log_coef[i] + i * lp + (n - i) * lq for i in range(lo, hi + 1)]
    top = max(terms)
    return math.exp(top) * math.fsum(math.exp(t - top) for t in terms)


def _bisect(f, target: float, increasing: bool) -> float:
    """The p in (0, 1) where a monotone f crosses target, the bracket halved 80 times."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (f(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson_interval(correct: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """The exact interval for a proportion of correct answers (Clopper and Pearson 1934).

    The lower end is the accuracy at which n questions give `correct` or more
    right answers with probability (1 - level) / 2, and the upper end the
    accuracy at which they give `correct` or fewer with that probability. At
    0 correct the lower end is 0, and at n correct the upper end is 1. Its
    coverage is at least `level` at every true accuracy.
    """
    if n <= 0 or not 0 <= correct <= n:
        raise ValueError("need 0 <= correct <= n and n > 0")
    if not 0 < level < 1:
        raise ValueError("the level must lie strictly between 0 and 1")
    tail = (1 - level) / 2
    log_coef = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)]
    low = 0.0 if correct == 0 else _bisect(lambda p: _binomial_sum(log_coef, n, p, correct, n), tail, True)
    high = 1.0 if correct == n else _bisect(lambda p: _binomial_sum(log_coef, n, p, 0, correct), tail, False)
    return low, high


def holm(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Which hypotheses Holm's step down method rejects, in the order given.

    The k smallest p value, counting from 0, is rejected when it is at most
    alpha / (m - k), and testing stops at the first that is above its threshold.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    reject = [False] * m
    for k, i in enumerate(order):
        if p_values[i] > alpha / (m - k):
            break
        reject[i] = True
    return reject


def holm_adjusted(p_values: Sequence[float]) -> list[float]:
    """Holm adjusted p values, in the order given: reject at alpha when the adjusted value is at most alpha."""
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
    1 - 0.05 / k under Holm's correction. The interval is two sided, so its
    lower end at level 1 - 0.05 / k is a one sided bound at 0.025 / k, the
    literal reading of the protocol and the stricter one.

    A clean run that beats the corrupted run gives every denominator above
    zero, so a mean denominator at or below zero, in the data or in any
    resample, means broken input and is refused.
    """
    x, y = _array(numerator), _array(denominator)
    if x.size != y.size:
        raise ValueError("numerators and denominators must pair up")
    if y.mean() <= 0:
        raise ValueError("the mean denominator must be above zero")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(resamples, x.size))
    below = y[idx].mean(axis=1)
    if (below <= 0).any():
        raise ValueError("a resample's mean denominator is at or below zero")
    ratios = x[idx].mean(axis=1) / below
    tail = (1 - level) / 2
    low, high = np.quantile(ratios, [tail, 1 - tail])
    return RatioInterval(float(x.mean() / y.mean()), float(low), float(high), resamples, seed, level)
