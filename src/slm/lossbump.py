"""The step ranges of bumps in a run's training loss, as chapter 9 of the protocol defines them.

Olsson and colleagues (2022, doi:10.48550/arxiv.2209.11895) list among the
things that happen together at the formation of induction heads that "the
loss curve undergoes a period of visibly steeper improvement than the parts
of the curve before and after", and they plot the derivative of the loss
with respect to the log of elapsed tokens. Amendment 4 of the protocol turns
that into the rule below.

The search window runs from the first step after the warmup to the last
step whose cosine learning rate is still at least a tenth of its maximum.
The losses in the window are grouped into bins 0.05 decades of step wide,
starting at the first step of the window. Each bin with at least 5 steps gives the median
loss, the median of log10 step and a standard error of that median: the
larger of the bin's own, from its median absolute deviation, and a floor
read from the scatter between bins. The steepness at each inner bin is the
fall in median loss per decade of step between its two neighbors. A bump is
a peak of positive steepness whose prominence is at least 5 times the square
root of 2 times the standard error of the steepness at the peak, and at least
a tenth of the steepness at the peak. Its step range runs over the bins
around the peak whose steepness stays above the peak minus half the
prominence, from the first step of the first bin to the last step of the last.

Step k is the kth optimizer step, counted from 1. Its loss is the one
`Trainer.train_step` records for it, measured on the batch before the update,
so on the weights after k - 1 updates, and it trains at
`slm.train.learning_rate(k - 1)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BIN_DECADES = 0.05
MIN_BIN_STEPS = 5
PROMINENCE_SE = 5.0
PROMINENCE_FRACTION = 0.1
WINDOW_LR_FRACTION = 0.1
# The standard error of a median from the median absolute deviation under a
# normal distribution: 1.4826 turns the deviation into a standard deviation
# and the square root of pi over 2, about 1.2533, is the median's extra spread.
MAD_TO_SD = 1.4826
MEDIAN_SE = math.sqrt(math.pi / 2)
# Independent noise of standard deviation sigma in each bin median gives its
# second differences a standard deviation of sigma times the square root of 6.
SECOND_DIFFERENCE_SD = math.sqrt(6)


@dataclass(frozen=True)
class Bins:
    log_step: np.ndarray
    loss: np.ndarray
    se: np.ndarray
    first_step: np.ndarray
    last_step: np.ndarray


def search_window(total_steps: int, warmup_steps: int) -> tuple[int, int]:
    """The first step after the warmup and the last step whose learning rate is at least a tenth of its maximum.

    Step k trains at `slm.train.learning_rate(k - 1)`. That is the maximum at
    step w + 1, and the cosine decay holds it at or above the fraction f of
    the maximum while (k - 1 - w) / (total_steps - w) stays at or below
    arccos(2f - 1) / pi.
    """
    first = warmup_steps + 1
    progress = math.acos(2 * WINDOW_LR_FRACTION - 1) / math.pi
    return first, first + math.floor(progress * (total_steps - warmup_steps))


def log_bins(losses: list[float], first_step: int, last_step: int) -> Bins:
    """The median loss of each bin of 0.05 decades from the first step to the last, with its own standard error."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("the losses must be one finite value per step")
    if not 1 <= first_step < last_step <= len(values):
        raise ValueError(f"the run has {len(values)} steps, so it holds no window from step {first_step} "
                         f"to step {last_step}")
    steps = np.arange(first_step, last_step + 1)
    values = values[first_step - 1:last_step]
    x = np.log10(steps)
    index = np.floor((x - math.log10(first_step)) / BIN_DECADES + 1e-9).astype(int)
    rows = []
    for b in np.unique(index):
        mask = index == b
        if mask.sum() < MIN_BIN_STEPS:
            continue
        v = values[mask]
        median = float(np.median(v))
        mad = float(np.median(np.abs(v - median)))
        rows.append((float(np.median(x[mask])), median, MEDIAN_SE * MAD_TO_SD * mad / math.sqrt(mask.sum()),
                     int(steps[mask][0]), int(steps[mask][-1])))
    cols = list(zip(*rows)) if rows else [[], [], [], [], []]
    return Bins(*(np.array(c, dtype=float if i < 3 else int) for i, c in enumerate(cols)))


def between_bin_floor(loss: np.ndarray) -> float:
    """The standard error of a bin median read from the scatter between bins.

    The median absolute second difference of the bin medians, turned into a
    standard deviation and divided by the square root of 6. Steps that share
    a data shard, or noise that carries from step to step, move whole bins
    together, which the spread inside a bin cannot see and this can.
    """
    if len(loss) < 3:
        return 0.0
    second = loss[2:] - 2 * loss[1:-1] + loss[:-2]
    return MAD_TO_SD * float(np.median(np.abs(second - np.median(second)))) / SECOND_DIFFERENCE_SD


def steepness(bins: Bins, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """The fall in median loss per decade of step at each inner bin, and its standard error.

    The standard error is the root sum of squares of the two neighbors'
    standard errors, each at least the floor, over the distance between their
    median log10 steps.
    """
    dx = bins.log_step[2:] - bins.log_step[:-2]
    fall = -(bins.loss[2:] - bins.loss[:-2]) / dx
    se = np.maximum(bins.se, floor)
    return fall, np.sqrt(se[2:] ** 2 + se[:-2] ** 2) / dx


def peak_prominences(values: np.ndarray) -> list[tuple[int, float]]:
    """Each peak of the sequence with its prominence.

    A peak is higher than the point before it and at least as high as the
    point after it, so a flat top counts at its first point. On each side
    the search runs until a higher point or the end, and the prominence is
    the peak minus the higher of the two lowest points found. Without flat
    tops this gives the peaks of `scipy.signal.find_peaks` and the
    prominences of `scipy.signal.peak_prominences`.
    """
    out = []
    for k in range(1, len(values) - 1):
        if not (values[k] > values[k - 1] and values[k] >= values[k + 1]):
            continue
        i, left = k, values[k]
        while i > 0 and values[i - 1] <= values[k]:
            i -= 1
            left = min(left, values[i])
        j, right = k, values[k]
        while j < len(values) - 1 and values[j + 1] <= values[k]:
            j += 1
            right = min(right, values[j])
        out.append((k, float(values[k] - max(left, right))))
    return out


def loss_bumps(losses: list[float], first_step: int, last_step: int) -> list[dict]:
    """Every bump in a run's training loss between two steps, in step order, as chapter 9 defines it."""
    bins = log_bins(losses, first_step, last_step)
    floor = between_bin_floor(bins.loss)
    fall, se = steepness(bins, floor)
    bumps = []
    for k, prominence in peak_prominences(fall):
        noise = PROMINENCE_SE * math.sqrt(2) * float(se[k])
        if fall[k] <= 0 or prominence < noise or prominence < PROMINENCE_FRACTION * fall[k]:
            continue
        half = fall[k] - prominence / 2
        i = k
        while i > 0 and fall[i - 1] > half:
            i -= 1
        j = k
        while j < len(fall) - 1 and fall[j + 1] > half:
            j += 1
        # fall[n] is read from bins n and n + 2 and belongs to bin n + 1 between them.
        bumps.append({
            "from_step": int(bins.first_step[i + 1]),
            "to_step": int(bins.last_step[j + 1]),
            "peak_step": int(round(10 ** bins.log_step[k + 1])),
            "peak_fall_per_decade": float(fall[k]),
            "prominence_per_decade": prominence,
            "noise_threshold_per_decade": noise,
            "between_bin_floor": floor,
        })
    return bumps
