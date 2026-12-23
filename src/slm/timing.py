"""Timing rules of PROTOCOL.md's performance chapter.

A timing reads CUDA events after a synchronize. One sample times a batch of
back to back calls between two events and divides by their number, so the
gap while the CPU launches the first call stays small against the work.
Samples are taken until the
half width of the 95% interval of their mean falls within 5% of the running
mean, with at least 50 and at most 500 samples. Differences under 3% count
as noise.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Callable

MIN_SAMPLES = 50
MAX_SAMPLES = 500
REL_HALF_WIDTH = 0.05
NOISE = 0.03
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Timing:
    mean: float
    half_width: float
    samples: int
    converged: bool


def half_width(samples: list[float]) -> float:
    """Half width of the normal 95% interval of the mean."""
    if len(samples) < 2:
        return math.inf
    return Z_95 * statistics.stdev(samples) / math.sqrt(len(samples))


def sample_until_stable(measure: Callable[[], float], *, min_samples: int = MIN_SAMPLES,
                        max_samples: int = MAX_SAMPLES, rel: float = REL_HALF_WIDTH) -> Timing:
    """Call measure() until the stopping rule holds, and summarize the samples."""
    samples: list[float] = []
    while len(samples) < max_samples:
        samples.append(float(measure()))
        if len(samples) >= min_samples:
            mean = statistics.fmean(samples)
            if half_width(samples) <= rel * mean:
                return Timing(mean, half_width(samples), len(samples), True)
    return Timing(statistics.fmean(samples), half_width(samples), len(samples), False)


def is_noise(a: float, b: float, threshold: float = NOISE) -> bool:
    """True when two measurements differ by less than the noise threshold, relative to the first."""
    return abs(b - a) < threshold * abs(a)


def cuda_timer(fn: Callable[[], object], repeat: int = 1) -> Callable[[], float]:
    """Wrap fn so each call returns the seconds per call of `repeat` back to back calls, from CUDA events."""
    import torch

    if repeat < 1:
        raise ValueError("repeat must be at least 1")

    def measure() -> float:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(repeat):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 1000.0 / repeat

    return measure


def repeats_for(fn: Callable[[], object], target_seconds: float = 2e-3) -> int:
    """How many back to back calls of fn last about target_seconds, from one timed batch of 10."""
    per_call = cuda_timer(fn, repeat=10)()
    return max(1, math.ceil(target_seconds / per_call)) if per_call > 0 else 1
