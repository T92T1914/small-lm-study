"""Chapter 9's loss bump rule on planted bumps, smooth curves, spikes, the warmup and the schedule's end."""

import math

import numpy as np
import pytest

from slm import lossbump as lb
from slm.protocol import machine_block

STEPS = 18_865
WARMUP = 700
NOISE = 0.03


def smooth_loss(steps=STEPS):
    """A power law in the step, from about 4.6 nats after the warmup to about 3.6 at the end."""
    s = np.arange(1, steps + 1)
    return 3.0 + 11.4 * s ** -0.3


def planted(depth, centre=3_000, width=0.04, steps=STEPS):
    """A fall of `depth` nats spread over a logistic in log10 step around `centre`, which makes a bump."""
    x = np.log10(np.arange(1, steps + 1))
    return -depth / (1 + np.exp(-(x - math.log10(centre)) / width))


def noisy(curve, seed):
    return list(curve + np.random.default_rng(seed).normal(0, NOISE, len(curve)))


def test_the_rule_constants_equal_the_protocol_block():
    rule = machine_block()["loss_bump"]
    assert rule == {"bin_decades": lb.BIN_DECADES, "min_bin_steps": lb.MIN_BIN_STEPS,
                    "prominence_standard_errors": lb.PROMINENCE_SE, "prominence_fraction": lb.PROMINENCE_FRACTION,
                    "starts_after_warmup": True}


def test_prominences_match_scipy():
    signal = pytest.importorskip("scipy.signal")
    rng = np.random.default_rng(4)
    for _ in range(50):
        values = rng.normal(size=40).cumsum()
        ours = lb.peak_prominences(values)
        peaks, _ = signal.find_peaks(values)
        theirs = signal.peak_prominences(values, peaks)[0]
        assert [k for k, _ in ours] == list(peaks)
        assert [p for _, p in ours] == pytest.approx(list(theirs), rel=1e-12)


def test_a_planted_bump_is_found_where_it_was_planted():
    bumps = lb.loss_bumps(noisy(smooth_loss() + planted(0.08), seed=11), WARMUP)
    assert len(bumps) == 1
    bump = bumps[0]
    assert bump["from_step"] <= 3_000 <= bump["to_step"]
    # The logistic falls 90% of its depth between 10^(log10 3000 -+ 0.088), steps 2,450 and 3,670.
    assert 2_000 <= bump["from_step"] and bump["to_step"] <= 4_500
    assert bump["prominence_per_decade"] >= bump["noise_threshold_per_decade"]


def test_the_range_follows_the_planted_bump():
    for centre in (1_500, 6_000):
        bumps = lb.loss_bumps(noisy(smooth_loss() + planted(0.08, centre=centre), seed=12), WARMUP)
        assert [b["from_step"] <= centre <= b["to_step"] for b in bumps] == [True]


def test_a_smooth_noisy_curve_has_no_bump():
    for seed in range(20):
        assert lb.loss_bumps(noisy(smooth_loss(), seed=100 + seed), WARMUP) == []


def test_loss_spikes_make_no_bump():
    loss = np.array(noisy(smooth_loss(), seed=13))
    spikes = np.random.default_rng(14).choice(np.arange(WARMUP, STEPS), size=40, replace=False)
    loss[spikes] += 2.0
    assert lb.loss_bumps(list(loss), WARMUP) == []


def test_the_fall_of_the_warmup_and_the_steeper_end_of_the_schedule_make_no_bump():
    s = np.arange(1, STEPS + 1)
    loss = smooth_loss()
    # Before the warmup ends the loss falls from its starting value much faster than after.
    loss = np.where(s <= WARMUP, 10.9 - (10.9 - loss) * s / WARMUP, loss)
    # The cosine decay to zero steepens the fall over the last part of the run without a later flatter part.
    loss = loss - 0.05 * (s / STEPS) ** 4
    assert lb.loss_bumps(noisy(loss, seed=15), WARMUP) == []


def test_a_bump_inside_the_warmup_is_not_seen():
    bumps = lb.loss_bumps(noisy(smooth_loss() + planted(0.08, centre=300), seed=16), WARMUP)
    assert bumps == []


def test_a_small_run_bins_from_its_own_warmup():
    # Chapter 9's two layer model runs 1,908 steps, with a warmup of 71. Its
    # early bins hold 9 to 40 steps, so only a deeper bump clears the noise:
    # in 100 simulated runs a fall of 0.3 nats was found every time.
    steps, warmup = 1_908, 71
    loss = smooth_loss(steps) + planted(0.3, centre=400, steps=steps)
    bumps = lb.loss_bumps(noisy(loss, seed=17), warmup)
    assert [b["from_step"] <= 400 <= b["to_step"] for b in bumps] == [True]


def test_bins_start_after_the_warmup_and_hold_enough_steps():
    bins = lb.log_bins([4.0] * 2_000, warmup_steps=100)
    assert bins.first_step[0] == 101 and bins.last_step[-1] == 2_000
    assert np.all(bins.last_step - bins.first_step + 1 >= lb.MIN_BIN_STEPS)
    assert np.all(np.log10(bins.last_step) - np.log10(bins.first_step) < lb.BIN_DECADES)
    assert np.all(bins.se == 0)


def test_the_rule_refuses_runs_it_cannot_read():
    with pytest.raises(ValueError, match="none after a warmup"):
        lb.loss_bumps([4.0] * 50, warmup_steps=60)
    with pytest.raises(ValueError, match="finite"):
        lb.loss_bumps([4.0, float("nan")] * 500, warmup_steps=10)


# The table in docs/loss-bump.md: (steps, warmup, planted fall, centre, runs with it found, runs with another bump).
TABLE = [
    (STEPS, WARMUP, 0.0, None, 0, 0),
    (STEPS, WARMUP, 0.03, 3_000, 5, 0),
    (STEPS, WARMUP, 0.05, 3_000, 58, 0),
    (STEPS, WARMUP, 0.08, 3_000, 100, 0),
    (1_908, 71, 0.0, None, 0, 0),
    (1_908, 71, 0.1, 400, 10, 0),
    (1_908, 71, 0.2, 400, 93, 0),
    (1_908, 71, 0.3, 400, 100, 0),
]


@pytest.mark.parametrize("steps, warmup, depth, centre, found, other", TABLE)
def test_the_detection_rates_in_the_docs(steps, warmup, depth, centre, found, other):
    curve = smooth_loss(steps) + (planted(depth, centre=centre, steps=steps) if depth else 0)
    hits = extra = 0
    for seed in range(1000, 1100):
        bumps = lb.loss_bumps(noisy(curve, seed=seed), warmup)
        inside = [b for b in bumps if centre is not None and b["from_step"] <= centre <= b["to_step"]]
        hits += bool(inside)
        extra += len(bumps) > len(inside)
    assert (hits, extra) == (found, other)
