# Loss bump

Chapter 9 of the [protocol](../PROTOCOL.md) reports, beside the induction scores of the main run, "the step range of any bump in the training loss". Amendment 4, made on December 24, 2026 before any main run loss existed, defines the bump, the window it is searched in and the rule that finds it. `src/slm/lossbump.py` holds the rule and `tests/test_lossbump.py` tests it.

## Definition

Olsson and colleagues ([2022](https://arxiv.org/abs/2209.11895)) list among the things that happen in the same window as the formation of induction heads, in the section "Strength of Argument for Sub-Claims", that "the loss curve undergoes a period of visibly steeper improvement than the parts of the curve before and after". In the section "Phase Change Effect on Loss Derivatives" they compare models of different sizes by plotting "the derivative of loss with respect to the log of elapsed tokens", and the rule borrows that measure. The rule measures that steepness and looks for a peak in it.

1. The search window runs from the first step after the warmup to the last step whose cosine learning rate is still at least a tenth of its maximum, steps 701 to 15,145 of the main run and 72 to 1,532 of the two layer model. Step k is the kth optimizer step, counted from 1. Its loss is the one the trainer records for that step, on the batch before the update, and it trains at `learning_rate(k - 1)` in `src/slm/train.py`.
2. The losses in the window are grouped into bins 0.05 decades of step wide, starting at the window's first step. A bin with fewer than 5 steps is dropped.
3. Each bin gives its median loss, the median of its log10 steps and a standard error of the median, the larger of two values. The first is the square root of pi over 2 times 1.4826 times the bin's median absolute deviation over the square root of its step count. The second is a floor shared by all bins: 1.4826 times the median absolute deviation of the second differences of the bin medians, over the square root of 6. The median keeps a single loss spike from moving a bin, and the floor catches noise that moves whole bins together, which the spread inside a bin cannot show.
4. The steepness at each inner bin is the fall in median loss between its two neighbors over the distance between their median log10 steps. Its standard error is the root sum of squares of their standard errors over the same distance.
5. A peak of the steepness, higher than the bin before it and at least as high as the bin after it, is a bump when the steepness there is positive and its prominence, measured as `scipy.signal.peak_prominences` measures it, is at least 5 times the square root of 2 times the standard error at the peak, and at least a tenth of the steepness at the peak. The square root of 2 allows for the noise in the point the prominence is measured from.
6. The bump's step range covers the bins around the peak whose steepness stays above the peak minus half the prominence, from the first step of the first bin to the last step of the last.

The warmup is left out because the fall from the starting loss is steeper than anything after it, so a rule that saw it would report a bump in every run. The window ends at a tenth of the learning rate because the falling rate late in the decay first steepens the loss curve and then flattens it as the rate nears zero, a peak of steepness with no induction in it. A peak needs lower steepness after it inside the window, so a bump centered within about 0.1 decades of the window's end, after about step 12,000 of the main run, is rarely found. An earlier version of the amendment ended the window at half the rate, step 9,783, and a review measured that it could not find bumps centered after about step 7,500. The window now leaves room after the 2.5 to 5 billion tokens where Olsson and colleagues saw the phase change, steps 4,768 to 9,537 at 524,288 tokens a step, and a 0.12 nat bump planted at step 9,000 is found in every run of the table.

## Behavior on simulated losses

The tests build losses from a power law in the step, 3.0 + 11.4 times the step to the power of minus 0.3, with normal noise of 0.03 nats per step, and plant a bump as a logistic fall in log10 step with a scale of 0.04 decades, so 90% of the fall happens within 0.088 decades either side of its center. Three other cases test the noise model and the schedule. In the first, each block of 190 steps, the steps one data shard lasts in the main run, shares an offset of standard deviation 0.01 or 0.02 nats. In the second, each step keeps 0.9 or 0.95 of the last step's noise. The third drives the loss by the run's own learning rates, with progress following their running sum and a fall of 0.5 nats from annealing that builds as the rate comes down. That is the form of Tissue and colleagues ([2024](https://arxiv.org/abs/2408.11029)), a power of the summed learning rate minus an annealing area with momentum, here with a momentum factor of 0.999 and the rises of the warmup left out. Each row uses seeds from 1000 up, and `tests/test_lossbump.py` recomputes every count.

| Run | Losses | Runs | Bump found | Runs with another bump |
| --- | --- | --- | --- | --- |
| main run, 18,865 steps | smooth, independent noise | 500 | | 0 |
| main run | 0.05 nats planted at step 3,000 | 100 | 15 | 0 |
| main run | 0.08 nats planted at step 3,000 | 100 | 94 | 0 |
| main run | 0.12 nats planted at step 3,000 | 100 | 99 | 0 |
| main run | 0.12 nats planted at step 9,000 | 100 | 100 | 0 |
| main run | 0.12 nats planted at step 11,000 | 100 | 48 | 0 |
| main run | 0.12 nats planted at step 12,000 | 100 | 1 | 0 |
| main run | smooth, shard offsets of 0.01 nats | 100 | | 6 |
| main run | smooth, shard offsets of 0.02 nats | 100 | | 11 |
| main run | smooth, noise kept at 0.9 from step to step | 100 | | 11 |
| main run | smooth, noise kept at 0.95 from step to step | 100 | | 6 |
| main run | driven by the learning rate, 0.5 nats of annealing | 100 | | 0 |
| two layer model, 1,908 steps | smooth, independent noise | 500 | | 0 |
| two layer model | 0.2 nats planted at step 400 | 100 | 58 | 0 |
| two layer model | 0.3 nats planted at step 400 | 100 | 98 | 0 |
| two layer model | 0.4 nats planted at step 400 | 100 | 100 | 0 |

Over the whole decay, without the window's end, the same annealed losses give a bump in at least 15 of 20 runs, which a test also checks. In a separate simulation with the window ending at half the rate and seeds from 5000 up, which the tests do not repeat, 4 standard errors instead of 5 found the 0.08 nat bump in 95 runs of 100 but reported a bump in 13 of 100 runs with shard offsets of 0.01 nats and 23 of 100 with noise kept at 0.9, so the amendment fixes 5.

## Report

With `--run-results`, `scripts/induction_study.py scores` reads the run's recorded losses and schedule before it scores any checkpoint, and refuses a run whose losses are missing or do not number one per step. The induction scores file gets the window, each bump's step range, peak step, steepness at the peak, prominence, the threshold it cleared and the floor, and whether the interval where the summed induction score rises fastest overlaps a bump. A checkpoint at step s holds the weights after s updates and the loss of step k is measured on the weights after k minus 1, so a bump from step a to step b covers the weights after a minus 1 to b minus 1 updates. The overlap is null when the fastest rise lies wholly outside the window.

## Limits

No main run loss exists yet. A bump in the warmup, the first 367,001,600 tokens of the main run, or after step 15,145 is not reported, although the induction scores still cover both, and one centered after about step 12,000 is rarely found. The simulated noise and schedules are models, and a real run's loss can move with its data in other ways, so the rates above describe the rule under those models, not a measurement. Under the correlated noise in the table the rule reports a false bump in 6 to 11 runs of 100, and noise correlated in other ways could give more. A bump describes the loss curve and says nothing about its cause, as chapter 9 states for the main run. A loss spike that lasts a few hundred steps and then recovers also shows as a period of steeper improvement, and the rule reports it as a bump.
