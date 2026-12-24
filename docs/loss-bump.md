# Loss bump

Chapter 9 of the [protocol](../PROTOCOL.md) reports, beside the induction scores of the main run, "the step range of any bump in the training loss". Amendment 4, made on December 24, 2026 before any main run loss existed, defines the bump and the rule that finds it. `src/slm/lossbump.py` holds the rule and `tests/test_lossbump.py` tests it.

## Definition

Olsson and colleagues ([2022](https://arxiv.org/abs/2209.11895)) list a bump in the loss among the things that happen in the same window as the formation of induction heads, and describe it as a period in which "the loss curve undergoes a period of visibly steeper improvement than the parts of the curve before and after". They read loss curves on a logarithmic axis of training tokens. The rule measures that steepness and looks for a peak in it.

1. The losses of the steps after the warmup are grouped into bins 0.05 decades of step wide, starting at the first step after the warmup. A bin with fewer than 5 steps is dropped. Step k is the k-th optimizer step, counted from 1, and its loss is the one the trainer records for that step, on the batch before the update.
2. Each bin gives its median loss, the median of log10 step and the standard error of the median, 1.2533 times 1.4826 times the median absolute deviation over the square root of the step count. The median keeps a single loss spike from moving a bin.
3. The steepness at each inner bin is the fall in median loss per decade of step between its two neighbors. Its standard error comes from theirs.
4. A peak of the steepness is a bump when its prominence, measured as `scipy.signal.peak_prominences` measures it, is at least 4 times the square root of 2 times the standard error at the peak, and at least a tenth of the steepness at the peak. The square root of 2 allows for the noise in the point the prominence is measured from.
5. The bump's step range covers the bins around the peak whose steepness stays above the peak minus half the prominence, from the first step of the first bin to the last step of the last.

The warmup is left out because the fall from the starting loss is steeper than anything after it, so a rule that saw it would report a bump in every run. A bump inside the warmup, 700 steps in the main run, is therefore not reported. The steeper fall over the last part of the cosine decay has no flatter part after it, so it makes no peak.

## Behavior on simulated losses

The tests build losses from a power law in the step, 3.0 + 11.4 times the step to the power of minus 0.3, with independent normal noise of 0.03 nats per step, and plant a bump as a logistic fall in log10 step 0.04 decades wide. Each figure below comes from 100 simulated runs with seeds 1000 to 1099, and `tests/test_lossbump.py` recomputes it.

| Run | Planted fall | Runs with the bump found | Runs with any other bump |
| --- | --- | --- | --- |
| main run, 18,865 steps, warmup 700 | none | | 0 |
| main run | 0.03 nats at step 3,000 | 5 | 0 |
| main run | 0.05 nats at step 3,000 | 58 | 0 |
| main run | 0.08 nats at step 3,000 | 100 | 0 |
| two layer model, 1,908 steps, warmup 71 | none | | 0 |
| two layer model | 0.1 nats at step 400 | 10 | 0 |
| two layer model | 0.2 nats at step 400 | 93 | 0 |
| two layer model | 0.3 nats at step 400 | 100 | 0 |

The rule misses small bumps rather than reporting noise. The two layer model's early bins hold 9 to 40 steps, so it needs a deeper fall than the main run.

## Report

With `--run-results`, `scripts/induction_study.py scores` reads the run's recorded losses and warmup and writes the bumps into the induction scores file: each bump's step range, its peak step, the steepness at the peak, its prominence and the threshold it cleared, and whether the interval where the summed induction score rises fastest overlaps a bump.

## Limits

No main run loss exists yet. The noise in the simulations is independent from step to step, and a real run's loss also moves with the data it reads, so the rates above describe the rule, not a measurement. A bump is a description of the loss curve and says nothing about its cause, as chapter 9 states for the main run. A loss spike that lasts for a few hundred steps and then recovers also shows as a period of steeper improvement, and the rule reports it as a bump.
