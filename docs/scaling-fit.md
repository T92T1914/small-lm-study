# Scaling fit

Chapter 2 of [`PROTOCOL.md`](../PROTOCOL.md) predicts the final validation loss of the main run from a sweep of six smaller runs, before the main run starts. `src/slm/scaling.py` holds the fits and `scripts/fit_scaling.py` turns the sweep's results files into `results/scaling-prediction-main-run.json`. The primary fit was merged before any sweep run started, so its method could not be chosen after seeing a loss.

## Method

The primary fit is L(N, D) = E + A / N^alpha + B / D^beta, as in Hoffmann and colleagues ([2022](https://arxiv.org/abs/2203.15556), section 3.3 and appendix D.2). N counts every parameter at vocabulary 50,257, both embeddings and every bias included, and D is the steps of the run times 524,288 tokens. With A = exp(a), B = exp(b) and E = exp(e), the predicted log loss is the log of exp(a - alpha log N) + exp(b - beta log D) + exp(e). The objective is the Huber loss with delta 1e-3 between that and the log of each run's final validation loss, summed over the runs.

L-BFGS minimizes the objective from each of the 4,500 points of the protocol's grid: alpha and beta in {0, 0.5, 1, 1.5, 2}, e in {-1, -0.5, 0, 0.5, 1}, and a and b in {0, 5, 10, 15, 20, 25}. The start with the lowest objective is kept, and its parameters give the point prediction for N = 124,439,808 and D = 9,890,693,120.

The 95% prediction interval for H1 refits the model six times, each time with one run left out, and runs from the lowest to the highest of the six predictions. Each end is then moved out by 1.96 times the standard deviation of the final validation loss over the three S2 seeds of chapter 3, which stands for the noise of a single main run. The standard deviation divides the sum of squared deviations by 2, one less than the number of seeds.

The secondary fit is L(C) = E + K / C^gamma over the four runs at 20 tokens per parameter, with C = 6ND. It uses the same objective, optimizer and stopping rules, from the 150 points that pair the grid of e with the grid of a for log K and the grid of alpha for gamma. It gives a point prediction only, and H1 does not use it.

## The optimizer

The 4,500 starts run together as independent problems in NumPy, each with its own history of 10 pairs, its own step and its own backtracking line search, after Nocedal and Wright (2006, algorithm 7.4). The line search tries at most 60 steps, from 1 down to 2^-59, halving each time, and accepts the first that meets the Armijo condition with constant 1e-4. A pair enters a start's history only when the curvature s . y exceeds 1e-10 times the product of the lengths of s and y, which keeps the inverse Hessian estimate positive definite without a Wolfe line search. A test checks that a start reaches the same point and takes the same number of steps whether it runs alone or beside others, and another checks that from two starts it ends at least as low as `torch.optim.LBFGS` with a strong Wolfe line search, which on this objective often stops higher.

A start stops on one of four rules. The protocol counts three of them as converged: the largest entry of the gradient is at most 1e-10, the objective fell by less than 1e-12 of its own value over the last 25 accepted steps, or the line search accepts no step along the negative gradient. A start whose L-BFGS step fails first clears its history and tries the negative gradient, so the third rule never fires on a stale history. The fourth rule, 5,000 passes of the optimizer with failed passes counted, means not converged, and the gradient rule is checked once more at the point the last pass reached. Amendment 2 of the protocol fixed these rules before any sweep run. They test that a start has stopped moving, not that it sits at the bottom of its basin. A start on a plateau where one term of the law has almost vanished can meet the gradient rule or the stall rule with an objective far above the kept one, which is why the results file reports how many starts reach the kept objective.

The objective is summed because averaging it is what ended the original fit early. Besiroglu and colleagues ([2024](https://doi.org/10.48550/arXiv.2404.10102), section 3, read for this page on December 24, 2026) report that Hoffmann and colleagues averaged the Huber loss over their runs and that the loss scale this gave their L-BFGS-B minimizer ended the optimization before it converged, in the fit and in the bootstrap. The stall rule here is relative to the objective's own value, so its scale cannot end a start early.

## What the script checks

`scripts/fit_scaling.py` takes the eight training results files, the six sweep runs and S2 at 1,964 steps with seeds 1 and 2, in any order. It identifies each file by model shape, steps and seed, and refuses to fit when any of these fail:

1. Every one of the six sweep runs at seed 0 is present, and seeds 0, 1 and 2 of S2 at 1,964 steps.
2. No two files give the same run, and no file gives a run outside chapters 2 and 3.
3. Each run trained on the card, and each file passes the results schema, names the protocol committed at its own revision and records the platform amendment 1 fixed.
4. Each run started from a clean checkout, trained on FineWeb shards alone with the protocol's batch of 524,288 tokens, finished its last step and has a finite final validation loss.

It then writes no prediction when the kept start of any of the eight fits, the fit on all six runs, the six leave one out refits and the secondary fit, has not converged, or when a start at the kept objective predicts a loss outside the float range. The results file holds every run's file name, SHA-256, revision and loss, every fit's parameters, objective, stopping rule and step count, how many starts reached the kept objective within one part in a million or 1e-12, the spread of their predictions, the six leave one out predictions, the seed standard deviation and the interval.

```
python scripts/fit_scaling.py results/<the six sweep runs>.json results/<the two seed runs>.json
```

## Exploratory coupled fit

Amendment 5, written after the first sweep run, adds a second form beside the primary fit, L(N, D) = E + (A / N^alpha + B / D^beta)^k, from Videau and colleagues ([2026](https://doi.org/10.48550/arXiv.2608.07222), a preprint). The amendment cites their finding that the additive form errs in opposite directions at the overtrained and data scarce corners of a grid, and the main run sits in the overtrained corner, near 80 tokens per parameter at the largest size. The additive form is the case k = 1. Their section 4.2 reports a fitted k of about 0.31 to 0.45 across the grids of their Table 2 (read December 25, 2026). With k free the form has six parameters, as many as the sweep has runs, so the protocol fixes k at 0.31, 0.38 and 0.45, that range's ends and midpoint. With u the log of A / N^alpha + B / D^beta, the predicted log loss is the log of exp(k u) + exp(e), and the gradient follows through both log sums by the chain rule.

`fit_coupled` in `src/slm/scaling.py` fits each k on all six runs from the same 4,500 starts, with the same objective, optimizer and stopping rules as the primary fit, no leave one out refits and no interval. `scripts/fit_scaling.py` writes the three fits under `coupled_exploratory` in the same results file, labeled exploratory, each with its parameters, objective, stopping rule and point prediction for the main run. A coupled fit whose kept start has not converged, that reaches no finite objective or whose parameters fall outside the float range is written with no prediction and the reason. Unlike a primary fit, it does not stop the file from being written, because no hypothesis, decision or README claim rests on it.

On losses generated from the coupled form at k = 0.38 with Hoffmann and colleagues' constants, the fit at that k recovers all five constants to a relative error under 1e-5 from every ninth start of the grid, and the main run loss to within 1e-8. The additive fit passes through the same six losses with an objective under 1e-10 and predicts the main run loss to within 1e-5 as well, so six runs drawn from this law cannot tell the two forms apart.

## Numerical behavior

The tests fit losses generated from Hoffmann and colleagues' published constants (E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28) at the sweep's six points. Without noise, the full grid recovers all five constants to a relative error under 1e-6 and the main run loss to within 1e-9. On those losses 3,270 of the 4,500 starts stop on the gradient rule, 332 stall and 898 reach the cap of 5,000 passes. In 892 of those 898, one of the three terms of the law is below 0.1% of the predicted loss at every run, a plateau where that term's gradient almost vanishes. The lowest objective among them is 7.3e-6 against 1.5e-29 for the kept start, so they cost most of the run time without coming near the kept fit. With noise of 0.3% on each loss, many starts reach the same minimum and their predictions agree to within 1e-5.

## Limits

1. Six runs against five parameters leave the fit weakly constrained. The protocol's interval reflects that through the leave one out spread, and the README will report a miss as a miss.
2. The sweep uses the same learning rate, batch and warmup fraction at every size, so the fit describes this recipe and not each size's best loss.
3. The tests use synthetic losses from another study's constants. They show that the code recovers a law it was given, not that this study's losses follow one.
4. The coupled fit fixes k at values taken from another study's grids. Each of its three predictions rests on that choice, and a k outside the three is not tried. The same section of Videau and colleagues reports k of about 0.77 to 0.90 on two other datasets, Farseer-code and the original Chinchilla measurements, where the coupled law did about as well as the additive one.
