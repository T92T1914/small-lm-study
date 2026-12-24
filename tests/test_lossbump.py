"""Chapter 9's loss bump rule on planted bumps, smooth curves, correlated noise, the warmup and the schedule."""

import math

import numpy as np
import pytest

from slm import lossbump as lb
from slm.protocol import machine_block
from slm.train import TrainConfig, learning_rate

STEPS = 18_865
WARMUP = 700
NOISE = 0.03
# The exact counts below follow numpy's default Generator stream, which a
# feature release of numpy may change (NEP 19). requirements.lock pins numpy.


def window(steps=STEPS, warmup=WARMUP):
    return lb.search_window(steps, warmup)


def smooth_loss(steps=STEPS):
    """A power law in the step, from about 4.6 nats after the warmup to about 3.6 at the end."""
    return 3.0 + 11.4 * np.arange(1, steps + 1) ** -0.3


def schedule_loss(gain, steps=STEPS, warmup=WARMUP, carry=0.999):
    """A loss driven by the run's own learning rates: progress with their running sum, and a fall of
    `gain` nats from annealing that builds as the rate comes down, in the form of Tissue and colleagues
    (2024, arXiv 2408.11029) with the warmup's rises left out, so the curve steepens during the decay
    and flattens again as the rate nears zero."""
    cfg = TrainConfig(total_steps=steps, warmup_frac=warmup / steps)
    rate = np.array([learning_rate(k - 1, cfg) for k in range(1, steps + 1)]) / cfg.max_lr
    drop = np.maximum(np.concatenate([[0.0], rate[:-1] - rate[1:]]), 0.0)
    momentum = np.zeros(steps)
    for i in range(steps):
        momentum[i] = (carry * momentum[i - 1] if i else 0.0) + drop[i]
    annealing = np.cumsum(momentum)
    return 3.0 + 11.4 * np.cumsum(rate) ** -0.3 - gain * annealing / annealing[-1]


def planted(depth, center=3_000, width=0.04, steps=STEPS):
    """A fall of `depth` nats along a logistic in log10 step around `center`, with scale `width` decades,
    so 90% of the fall happens within 0.088 decades either side of it."""
    x = np.log10(np.arange(1, steps + 1))
    return -depth / (1 + np.exp(-(x - math.log10(center)) / width))


def noisy(curve, seed):
    return list(curve + np.random.default_rng(seed).normal(0, NOISE, len(curve)))


def shard_noise(rng, n, offset, block=190):
    """Independent noise plus an offset shared by each block of 190 steps, the steps one data shard
    of about 99.6M tokens lasts at 524,288 tokens a step."""
    shared = rng.normal(0, offset, n // block + 1)
    return rng.normal(0, NOISE, n) + np.repeat(shared, block)[:n]


def carried_noise(rng, n, rho):
    """Noise of standard deviation 0.03 nats in which each step keeps a share rho of the last step's."""
    fresh = rng.normal(0, NOISE * math.sqrt(1 - rho ** 2), n)
    out = np.empty(n)
    out[0] = rng.normal(0, NOISE)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + fresh[i]
    return out


def test_the_rule_constants_equal_the_protocol_block():
    assert machine_block()["loss_bump"] == {
        "bin_decades": lb.BIN_DECADES, "min_bin_steps": lb.MIN_BIN_STEPS,
        "prominence_standard_errors": lb.PROMINENCE_SE, "prominence_fraction": lb.PROMINENCE_FRACTION,
        "window_starts_after_warmup": True, "window_ends_at_lr_fraction": lb.WINDOW_LR_FRACTION,
        "between_bin_floor": True}


@pytest.mark.parametrize("steps, warmup, expected", [(STEPS, WARMUP, (701, 15_145)), (1_908, 71, (72, 1_532))])
def test_the_window_ends_where_the_learning_rate_falls_below_a_tenth(steps, warmup, expected):
    cfg = TrainConfig(total_steps=steps, warmup_frac=warmup / steps)
    assert cfg.warmup_steps == warmup
    first, last = lb.search_window(steps, warmup)
    assert (first, last) == expected
    # Step k trains at learning_rate(k - 1). The warmup ramps up over steps 1 to w and reaches the
    # maximum at step w, and the decay starts from the maximum at step w + 1, the window's first.
    assert [learning_rate(k - 1, cfg) / cfg.max_lr for k in (warmup - 1, warmup, first)] == pytest.approx(
        [(warmup - 1) / warmup, 1.0, 1.0], rel=1e-12)
    assert learning_rate(last - 1, cfg) >= lb.WINDOW_LR_FRACTION * cfg.max_lr
    assert learning_rate(last, cfg) < lb.WINDOW_LR_FRACTION * cfg.max_lr


def test_prominences_match_scipy():
    signal = pytest.importorskip("scipy.signal")
    rng = np.random.default_rng(4)
    for _ in range(50):
        values = rng.normal(size=40).cumsum()
        ours = lb.peak_prominences(values)
        peaks, _ = signal.find_peaks(values)
        assert [k for k, _ in ours] == list(peaks)
        assert [p for _, p in ours] == pytest.approx(list(signal.peak_prominences(values, peaks)[0]), rel=1e-12)


def test_a_flat_top_counts_at_its_first_point():
    assert lb.peak_prominences(np.array([1.0, 3.0, 3.0, 3.0, 1.0])) == [(1, 2.0)]


def test_a_planted_bump_without_noise_gives_these_steps():
    bumps = lb.loss_bumps(list(smooth_loss() + planted(0.08)), *window())
    assert [(b["from_step"], b["to_step"], b["peak_step"]) for b in bumps] == [(2_488, 3_513, 2_961)]


def test_a_planted_bump_is_found_where_it_was_planted():
    bumps = lb.loss_bumps(noisy(smooth_loss() + planted(0.12), seed=11), *window())
    assert len(bumps) == 1
    bump = bumps[0]
    assert bump["from_step"] <= 3_000 <= bump["to_step"]
    assert 2_000 <= bump["from_step"] and bump["to_step"] <= 4_500
    assert bump["prominence_per_decade"] >= bump["noise_threshold_per_decade"]


def test_the_range_follows_the_planted_bump():
    for center in (1_500, 6_000):
        bumps = lb.loss_bumps(noisy(smooth_loss() + planted(0.12, center=center), seed=12), *window())
        assert [b["from_step"] <= center <= b["to_step"] for b in bumps] == [True]


def test_a_smooth_noisy_curve_has_no_bump():
    for seed in range(20):
        assert lb.loss_bumps(noisy(smooth_loss(), seed=100 + seed), *window()) == []


def test_loss_spikes_make_no_bump():
    loss = np.array(noisy(smooth_loss(), seed=13))
    loss[np.random.default_rng(14).choice(np.arange(WARMUP, STEPS), size=40, replace=False)] += 2.0
    assert lb.loss_bumps(list(loss), *window()) == []


def test_the_warmup_fall_and_the_annealing_of_the_schedule_make_no_bump():
    s = np.arange(1, STEPS + 1)
    loss = schedule_loss(0.5)
    loss = np.where(s <= WARMUP, 10.9 - (10.9 - loss[WARMUP]) * s / WARMUP, loss)
    assert lb.loss_bumps(noisy(loss, seed=15), *window()) == []


def test_over_the_whole_decay_annealing_would_make_a_bump():
    """Why the window ends at a tenth of the learning rate: past it, annealing steepens the curve and
    then flattens it as the rate nears zero, which is a peak of steepness with no induction in it."""
    found = sum(bool(lb.loss_bumps(noisy(schedule_loss(0.5), seed=s), WARMUP + 1, STEPS)) for s in range(20))
    assert found >= 15


def test_bumps_outside_the_window_are_not_seen():
    for center in (300, 16_500):
        assert lb.loss_bumps(noisy(smooth_loss() + planted(0.2, center=center), seed=16), *window()) == []


def test_correlated_noise_raises_the_floor_between_bins():
    rng = np.random.default_rng(18)
    bins = lb.log_bins(list(smooth_loss() + shard_noise(rng, STEPS, 0.01)), *window())
    floor = lb.between_bin_floor(bins.loss)
    assert floor > np.median(bins.se)
    assert lb.between_bin_floor(np.linspace(4.0, 3.0, 30)) == pytest.approx(0, abs=1e-15)


def test_a_small_run_bins_from_its_own_window():
    # Chapter 9's two layer model runs 1,908 steps with a warmup of 71. Its early bins hold 9 to 40
    # steps, so it needs a deeper fall than the main run.
    loss = smooth_loss(1_908) + planted(0.4, center=400, steps=1_908)
    bumps = lb.loss_bumps(noisy(loss, seed=17), *window(1_908, 71))
    assert [b["from_step"] <= 400 <= b["to_step"] for b in bumps] == [True]


def test_bins_cover_the_window_and_hold_enough_steps():
    bins = lb.log_bins([4.0] * 2_000, 101, 2_000)
    assert bins.first_step[0] == 101 and bins.last_step[-1] == 2_000
    assert np.all(bins.last_step - bins.first_step + 1 >= lb.MIN_BIN_STEPS)
    assert np.all(np.log10(bins.last_step) - np.log10(bins.first_step) < lb.BIN_DECADES)
    assert np.all(bins.se == 0)


def test_the_rule_refuses_runs_it_cannot_read():
    with pytest.raises(ValueError, match="holds no window from step 61"):
        lb.loss_bumps([4.0] * 50, 61, 80)
    with pytest.raises(ValueError, match="finite"):
        lb.loss_bumps([4.0, float("nan")] * 500, 11, 900)


# The table in docs/loss-bump.md: (name, steps, warmup, curve, noise, center, runs, found, other bumps).
def iid(rng, n):
    return rng.normal(0, NOISE, n)


TABLE = [
    ("main smooth", STEPS, WARMUP, lambda: smooth_loss(), iid, None, 500, 0, 0),
    ("main 0.05", STEPS, WARMUP, lambda: smooth_loss() + planted(0.05), iid, 3_000, 100, 15, 0),
    ("main 0.08", STEPS, WARMUP, lambda: smooth_loss() + planted(0.08), iid, 3_000, 100, 94, 0),
    ("main 0.12", STEPS, WARMUP, lambda: smooth_loss() + planted(0.12), iid, 3_000, 100, 99, 0),
    ("main 0.12 at 9000", STEPS, WARMUP, lambda: smooth_loss() + planted(0.12, center=9_000), iid, 9_000, 100, 100, 0),
    ("main 0.12 at 11000", STEPS, WARMUP, lambda: smooth_loss() + planted(0.12, center=11_000), iid, 11_000, 100, 48, 0),
    ("main 0.12 at 12000", STEPS, WARMUP, lambda: smooth_loss() + planted(0.12, center=12_000), iid, 12_000, 100, 1, 0),
    ("main shard 0.01", STEPS, WARMUP, lambda: smooth_loss(), lambda r, n: shard_noise(r, n, 0.01), None, 100, 0, 6),
    ("main shard 0.02", STEPS, WARMUP, lambda: smooth_loss(), lambda r, n: shard_noise(r, n, 0.02), None, 100, 0, 11),
    ("main carried 0.9", STEPS, WARMUP, lambda: smooth_loss(), lambda r, n: carried_noise(r, n, 0.9), None, 100, 0, 11),
    ("main carried 0.95", STEPS, WARMUP, lambda: smooth_loss(), lambda r, n: carried_noise(r, n, 0.95), None, 100, 0, 6),
    ("main annealing", STEPS, WARMUP, lambda: schedule_loss(0.5), iid, None, 100, 0, 0),
    ("small smooth", 1_908, 71, lambda: smooth_loss(1_908), iid, None, 500, 0, 0),
    ("small 0.2", 1_908, 71, lambda: smooth_loss(1_908) + planted(0.2, center=400, steps=1_908), iid, 400, 100, 58, 0),
    ("small 0.3", 1_908, 71, lambda: smooth_loss(1_908) + planted(0.3, center=400, steps=1_908), iid, 400, 100, 98, 0),
    ("small 0.4", 1_908, 71, lambda: smooth_loss(1_908) + planted(0.4, center=400, steps=1_908), iid, 400, 100, 100, 0),
]


@pytest.mark.parametrize("name, steps, warmup, curve, noise, center, runs, found, other", TABLE, ids=[t[0] for t in TABLE])
def test_the_detection_rates_in_the_docs(name, steps, warmup, curve, noise, center, runs, found, other):
    base = curve()
    hits = extra = 0
    for seed in range(1000, 1000 + runs):
        rng = np.random.default_rng(seed)
        bumps = lb.loss_bumps(list(base + noise(rng, len(base))), *window(steps, warmup))
        inside = [b for b in bumps if center is not None and b["from_step"] <= center <= b["to_step"]]
        hits += bool(inside)
        extra += len(bumps) > len(inside)
    assert (hits, extra) == (found, other)

