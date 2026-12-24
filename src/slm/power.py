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

import numpy as np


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


def paired_count_distribution(n: int, p1: float, p2: float, rho: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts b and c of questions only the first arm and only the second arm got right, with their probabilities.

    Per question the two outcomes have correlation rho, which fixes the
    probabilities of the four joint outcomes, and (b, c, n - b - c) is
    multinomial. The arrays cover b and c within 12 standard deviations of
    their means, where nearly all the probability lies.
    """
    a, b_var = p1 * (1 - p1), p2 * (1 - p2)
    p11 = p1 * p2 + rho * math.sqrt(a * b_var)
    p10, p01 = p1 - p11, p2 - p11
    if min(p10, p01) <= 0 or 1 - p11 - p10 - p01 <= 0 or p11 < 0:
        raise ValueError("these accuracies and this correlation leave a joint outcome without probability")

    def window(p: float) -> np.ndarray:
        sd = math.sqrt(n * p * (1 - p))
        return np.arange(max(0, math.floor(n * p - 12 * sd)), min(n, math.ceil(n * p + 12 * sd)) + 1)

    log_fact = np.array([math.lgamma(k + 1) for k in range(n + 1)])  # a running sum of logs drifts by about 1e-10
    b, c = np.meshgrid(window(p10), window(p01), indexing="ij")
    keep = b + c <= n
    b, c = b[keep], c[keep]
    rest = n - b - c
    log_p = (log_fact[n] - log_fact[b] - log_fact[c] - log_fact[rest]
             + b * math.log(p10) + c * math.log(p01) + rest * math.log(1 - p10 - p01))
    return b, c, np.exp(log_p)


def exact_paired_power(n: int, p1: float, p2: float, rho: float, *, alpha: float = 0.05) -> float:
    """Exact power of the two sided paired z test that the power table plans, at true accuracies p1 and p2.

    The statistic is the mean paired difference over its standard error
    estimated from the sample, with the sample variance divided by n - 1. It
    depends only on the counts b and c, so the power is the probability of
    every (b, c) whose statistic passes the critical value.
    """
    b, c, prob = paired_count_distribution(n, p1, p2, rho)
    z = NormalDist().inv_cdf(1 - alpha / 2)
    mean = (b - c) / n
    var = ((b + c) / n - mean**2) * n / (n - 1)
    stat = np.divide(np.abs(mean), np.sqrt(np.maximum(var, 0.0) / n), out=np.zeros_like(mean), where=var > 0)
    return float(prob[stat > z].sum())
