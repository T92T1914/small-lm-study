"""The statistics of PROTOCOL.md chapter 6, each against a calculation done by hand."""

import math
import random

import numpy as np
import pytest

from slm.stats import (
    bootstrap_ratio_of_means,
    clustered_se,
    holm,
    holm_adjusted,
    mean_se,
    paired_difference,
    two_sided_p,
    wilson_interval,
)


def test_mean_se_uses_the_sample_variance_over_n():
    # Mean 0.75, sample variance (3 * 0.25**2 + 0.75**2) / 3 = 0.25, so the error is sqrt(0.25 / 4).
    assert mean_se([1, 0, 1, 1]) == pytest.approx(0.25)


def test_clustered_se_by_hand_and_by_the_triple_sum():
    # Deviations 0.5, 0.5, -0.5, -0.5. Equation 1 gives (1/3) / 4 = 1/12. Each cluster's
    # cross products of distinct questions sum to 2 * 0.25, so the extra term is 1.0 / 16.
    assert clustered_se([1, 1, 0, 0], ["a", "a", "b", "b"]) == pytest.approx(math.sqrt(1 / 12 + 1 / 16))
    rng = random.Random(4)
    scores = [rng.random() for _ in range(40)]
    labels = [rng.choice("pqrs") for _ in range(40)]
    m = sum(scores) / 40
    triple = sum((scores[i] - m) * (scores[j] - m) for i in range(40) for j in range(40)
                 if i != j and labels[i] == labels[j])
    assert clustered_se(scores, labels) == pytest.approx(math.sqrt(mean_se(scores) ** 2 + triple / 40 ** 2))
    # One question per cluster leaves no cross products.
    assert clustered_se(scores, list(range(40))) == pytest.approx(mean_se(scores))


def test_paired_difference_by_hand_and_by_the_correlation_form():
    r = paired_difference([1, 1, 0, 1], [1, 0, 0, 0])
    # Differences 0, 1, 0, 1: mean 0.5, sample variance 1/3, error sqrt(1/12).
    assert (r.n, r.difference, r.mean_a, r.mean_b) == (4, 0.5, 0.75, 0.25)
    assert r.se == pytest.approx(math.sqrt(1 / 12))
    assert (r.low, r.high) == pytest.approx((0.5 - 1.959964 * r.se, 0.5 + 1.959964 * r.se), rel=1e-6)
    rng = np.random.default_rng(5)
    a = rng.integers(0, 2, 500)
    b = np.where(rng.random(500) < 0.7, a, rng.integers(0, 2, 500))
    p = paired_difference(a, b)
    sa, sb = mean_se(a), mean_se(b)
    assert p.se == pytest.approx(math.sqrt(sa ** 2 + sb ** 2 - 2 * sa * sb * p.correlation))  # Miller section 4.2
    assert p.se < math.sqrt(sa ** 2 + sb ** 2)  # positively correlated models gain from pairing


def test_paired_clustered_follows_equation_8():
    a, b = [1, 1, 1, 0, 0, 1], [0, 0, 1, 0, 0, 1]
    # Differences 1, 1, 0, 0, 0, 0 with mean 1/3. Cluster {0, 1, 2} has deviations 2/3, 2/3, -1/3, summing
    # to 1, and cluster {3, 4, 5} has three of -1/3, summing to -1. The sum over all pairs in a cluster is
    # the square of its summed deviations, so the error is sqrt(1 + 1) / 6.
    assert paired_difference(a, b, clusters=[0, 0, 0, 1, 1, 1]).se == pytest.approx(math.sqrt(2) / 6)
    # With one question per cluster, equation 8 is equation 7 with 1/n in place of 1/(n - 1).
    assert paired_difference(a, b, clusters=range(6)).se == pytest.approx(
        paired_difference(a, b).se * math.sqrt(5 / 6))


def test_two_sided_p():
    assert two_sided_p(1.959964, 1.0) == pytest.approx(0.05, abs=1e-6)
    assert two_sided_p(-1.959964, 1.0) == pytest.approx(0.05, abs=1e-6)
    assert two_sided_p(0.0, 2.0) == 1.0
    assert 0 < two_sided_p(9.0, 1.0) < 1e-18  # the upper tail keeps its precision
    assert (two_sided_p(0.0, 0.0), two_sided_p(0.2, 0.0)) == (1.0, 0.0)


def test_wilson_interval_matches_known_values():
    # 5 of 10: centre 0.5, half width 1.96 sqrt(0.025 + 1.96**2 / 400) / (1 + 1.96**2 / 10).
    assert wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    assert wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_holm_steps_down_and_stops_at_the_first_failure():
    # Sorted 0.01, 0.03, 0.04 against 0.05/3, 0.05/2, 0.05/1: the first passes, the second fails, so testing stops.
    assert holm([0.01, 0.04, 0.03]) == [True, False, False]
    assert holm([0.01, 0.02, 0.03]) == [True, True, True]
    assert holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    p = [0.001, 0.2, 0.012, 0.03]
    assert holm(p) == [q <= 0.05 for q in holm_adjusted(p)]
    assert holm([0.025, 0.05]) == [True, True]  # a p value equal to its threshold is rejected


def test_bootstrap_by_hand_on_two_pairs():
    # Pairs (1, 1) and (3, 1). A resample of two pairs has numerator mean 1, 2 or 3 with chances 1/4, 1/2
    # and 1/4 and denominator mean 1, so the ratio is 2 and the 2.5% and 97.5% points are 1 and 3.
    r = bootstrap_ratio_of_means([1, 3], [1, 1])
    assert (r.ratio, r.low, r.high) == (2.0, 1.0, 3.0)


def test_bootstrap_refuses_a_denominator_at_or_below_zero():
    with pytest.raises(ValueError):
        bootstrap_ratio_of_means([1, 1, 1], [0.1, -0.1, 0.0])
    with pytest.raises(ValueError):  # a positive mean, but some resamples draw only the negative pair
        bootstrap_ratio_of_means([1, 1], [2.0, -1.0])


def test_bootstrap_keeps_pairs_together_and_repeats_with_its_seed():
    rng = np.random.default_rng(6)
    y = rng.random(200) + 0.5
    same = bootstrap_ratio_of_means(y, y, resamples=500)
    assert (same.ratio, same.low, same.high) == pytest.approx((1.0, 1.0, 1.0))  # pairs drawn apart would not give 1
    x = 0.6 * y + rng.normal(0, 0.05, 200)
    r1 = bootstrap_ratio_of_means(x, y)
    r2 = bootstrap_ratio_of_means(x, y)
    assert r1 == r2 and (r1.resamples, r1.seed, r1.level) == (10_000, 3002, 0.95)
    assert r1.low < r1.ratio < r1.high
    assert r1.ratio == pytest.approx(x.mean() / y.mean())
    wide = bootstrap_ratio_of_means(x, y, level=1 - 0.05 / 4)  # Holm's level for four heads
    assert wide.low < r1.low and wide.high > r1.high


def test_clopper_pearson_matches_closed_forms_and_a_table_value():
    from slm.stats import clopper_pearson_interval

    n = 10
    # At 0, 1, n - 1 and n right answers the tail or its complement has one term, so the end has a closed form.
    assert clopper_pearson_interval(0, n) == (0.0, pytest.approx(1 - 0.025 ** (1 / n), rel=1e-12))
    assert clopper_pearson_interval(n, n) == (pytest.approx(0.025 ** (1 / n), rel=1e-12), 1.0)
    assert clopper_pearson_interval(1, n)[0] == pytest.approx(1 - 0.975 ** (1 / n), rel=1e-12)
    assert clopper_pearson_interval(n - 1, n)[1] == pytest.approx(0.975 ** (1 / n), rel=1e-12)
    # To four places, 5 of 10 gives 0.1871 to 0.8129.
    assert clopper_pearson_interval(5, 10) == pytest.approx((0.1871, 0.8129), abs=5e-5)
    for bad in ((11, 10), (-1, 10), (0, 0)):
        with pytest.raises(ValueError):
            clopper_pearson_interval(*bad)
    with pytest.raises(ValueError):
        clopper_pearson_interval(3, 10, level=1.0)


def test_each_end_of_the_clopper_pearson_interval_leaves_two_and_a_half_percent_in_its_tail():
    from slm.stats import clopper_pearson_interval

    n = 40
    for k in range(1, n):
        low, high = clopper_pearson_interval(k, n)
        at_least = math.fsum(math.comb(n, i) * low ** i * (1 - low) ** (n - i) for i in range(k, n + 1))
        at_most = math.fsum(math.comb(n, i) * high ** i * (1 - high) ** (n - i) for i in range(0, k + 1))
        assert at_least == pytest.approx(0.025, rel=1e-9) and at_most == pytest.approx(0.025, rel=1e-9), k
        assert low < k / n < high
