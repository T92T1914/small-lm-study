"""The step ranges of bumps in a run's training loss, as chapter 9 of the protocol defines them.

Olsson and colleagues (2022, doi:10.48550/arxiv.2209.11895) describe the bump
that comes with the formation of induction heads as a period in which "the
loss curve undergoes a period of visibly steeper improvement than the parts of
the curve before and after", and read loss curves on a logarithmic axis of
training tokens. Amendment 4 of the protocol turns that into a rule.

The losses of the steps after the warmup are grouped into bins 0.05 decades
of step wide, starting at the first step after the warmup. Each bin with at
least 5 steps gives the median loss and the median of log10 step, and the
standard error of that median from the bin's median absolute deviation. The
steepness at each inner bin is the fall in median loss per decade of step
between its two neighbors. A bump is a peak of the steepness that rises above
the higher of the two lowest points on either side of it, its prominence, by
at least 4 times the standard error of the difference between the peak and a
point as noisy as it, and by at least a tenth of the steepness at the peak.
Its step range runs over the bins around the peak whose steepness is above
half the prominence, from the first step of the first bin to the last step of
the last.

Step k is the k-th optimizer step, counted from 1, and its loss is the one
`Trainer.train_step` records for it, measured on the batch before the update.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BIN_DECADES = 0.05
MIN_BIN_STEPS = 5
PROMINENCE_SE = 4.0
PROMINENCE_FRACTION = 0.1
# The standard error of a median from the median absolute deviation under a
# normal distribution: 1.4826 turns the deviation into a standard deviation
# and 1.2533, the square root of pi over 2, is the median's extra spread.
MAD_TO_SD = 1.4826
MEDIAN_SE = math.sqrt(math.pi / 2)


@dataclass(frozen=True)
class Bins:
    log_step: np.ndarray
    loss: np.ndarray
    se: np.ndarray
    first_step: np.ndarray
    last_step: np.ndarray


def log_bins(losses: list[float], warmup_steps: int) -> Bins:
    """The median loss of each bin of 0.05 decades after the warmup, with its standard error and its steps."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("the losses must be one finite value per step")
    steps = np.arange(1, len(values) + 1)
    start = warmup_steps + 1
    if start > len(values):
        raise ValueError(f"the run has {len(values)} steps, none after a warmup of {warmup_steps}")
    steps, values = steps[start - 1:], values[start - 1:]
    x = np.log10(steps)
    index = np.floor((x - math.log10(start)) / BIN_DECADES + 1e-9).astype(int)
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


def steepness(bins: Bins) -> tuple[np.ndarray, np.ndarray]:
    """The fall in median loss per decade of step at each inner bin, and its standard error."""
    dx = bins.log_step[2:] - bins.log_step[:-2]
    fall = -(bins.loss[2:] - bins.loss[:-2]) / dx
    se = np.sqrt(bins.se[2:] ** 2 + bins.se[:-2] ** 2) / dx
    return fall, se


def peak_prominences(values: np.ndarray) -> list[tuple[int, float]]:
    """Each peak of the sequence with its prominence, as `scipy.signal.peak_prominences` defines it.

    A peak is higher than the point before it and at least as high as the
    point after it. On each side the search runs until a higher point or the
    end, and the prominence is the peak minus the higher of the two lowest
    points found.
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


def loss_bumps(losses: list[float], warmup_steps: int) -> list[dict]:
    """Every bump in a run's training loss after the warmup, in step order, as chapter 9 defines it."""
    bins = log_bins(losses, warmup_steps)
    fall, se = steepness(bins)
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
        # fall[n] belongs to bin n + 1, the middle of the three it is read from.
        bumps.append({
            "from_step": int(bins.first_step[i + 1]),
            "to_step": int(bins.last_step[j + 1]),
            "peak_step": int(round(10 ** bins.log_step[k + 1])),
            "peak_fall_per_decade": float(fall[k]),
            "prominence_per_decade": prominence,
            "noise_threshold_per_decade": noise,
        })
    return bumps
