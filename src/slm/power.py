"""Power of paired comparisons on a fixed question set.

Two models answer the same n questions. Per question the outcome is 1 for a
correct answer and 0 otherwise, so each model's accuracy has variance
p (1 - p) per question. The paired difference d = x1 - x2 has variance

    var(d) = p1 q1 + p2 q2 - 2 rho sqrt(p1 q1 p2 q2)

where q = 1 - p and rho is the correlation of the two models' outcomes over
questions (Miller 2024, arXiv 2411.00640, section on paired differences).
The standard error of the mean difference is sqrt(var(d) / n). The smallest
true difference a two sided test at level alpha detects with probability
`power` is

    mde = (z(1 - alpha / 2) + z(power)) * sqrt(var(d) / n).

When each arm is averaged over k seeds before pairing, the per question
variance of each arm shrinks to p q (1 + (k - 1) rho_seed) / k, where rho_seed
is the correlation of one arm's outcomes across seeds. The formula below
applies that factor to all of var(d), which holds when rho is the correlation
between the two arms' seed averages. If rho is the correlation between single
runs of the two arms, the true variance is smaller, so the result is
conservative.
"""

from __future__ import annotations

import math
from statistics import NormalDist


def paired_variance(p1: float, p2: float, rho: float) -> float:
    a, b = p1 * (1 - p1), p2 * (1 - p2)
    return a + b - 2 * rho * math.sqrt(a * b)


def seed_factor(k: int, rho_seed: float) -> float:
    if k < 1:
        raise ValueError("k must be at least 1")
    return (1 + (k - 1) * rho_seed) / k


def paired_se(n: int, p1: float, p2: float, rho: float, k: int = 1, rho_seed: float = 1.0) -> float:
    return math.sqrt(paired_variance(p1, p2, rho) * seed_factor(k, rho_seed) / n)


def mde(n: int, p: float, rho: float, *, alpha: float = 0.05, power: float = 0.8,
        k: int = 1, rho_seed: float = 1.0) -> float:
    """Minimum detectable difference in accuracy for two arms near accuracy p."""
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return z * paired_se(n, p, p, rho, k, rho_seed)
