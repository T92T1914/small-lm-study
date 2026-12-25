"""Chapter 2 of PROTOCOL.md: the scaling fits and the main run prediction.

The primary fit is L(N, D) = E + A / N^alpha + B / D^beta on the six final
validation losses of the sweep, fitted as Hoffmann and colleagues (2022,
section 3.3 and appendix D.2) describe. With A = exp(a), B = exp(b) and
E = exp(e), the predicted log loss is

    LSE(a - alpha log N, b - beta log D, e)

where LSE is the log of the sum of the exponentials. The objective is the
Huber loss with delta 1e-3 between that and the observed log loss, summed
over the runs. It is minimized by L-BFGS from each of the 4,500 points of
the protocol's grid, and the fit with the lowest objective is kept.

The objective is summed, not averaged, and every start runs until it meets
one of the stopping rules below or reaches the cap on passes. Besiroglu and colleagues (2024, doi:10.48550/arxiv.2404.10102,
section 3) report that Hoffmann and colleagues averaged the Huber loss
over their runs, and that the loss scale this gave their L-BFGS-B
minimizer ended the original fit before it converged. The stall rule here
is relative, so the objective's scale cannot end a start early.

L-BFGS runs on all starts at once as independent problems, each with its
own history, step and line search, so NumPy moves every running start in
the same array operations. Each step is the two loop recursion of Nocedal and Wright (2006, algorithm 7.4)
with a backtracking line search under the Armijo condition. A pair (s, y)
enters a start's history only when s . y exceeds 1e-10 times |s| |y|, so the
inverse Hessian estimate stays positive definite without a Wolfe line search.

The interval of H1 runs from the lowest to the highest of the six
predictions made by refitting with one run left out, widened on each side by
1.96 times the sample standard deviation of the three seed losses of
chapter 3. The secondary fit L(C) = E + K / C^gamma over the four runs at 20
tokens per parameter, with C = 6ND, uses the same objective, optimizer and
rules, with k = log K on the grid of a and gamma on the grid of alpha. It
gives a point prediction only.

Amendment 5 adds an exploratory coupled fit, L(N, D) = E + (A / N^alpha +
B / D^beta)^k, at each of the fixed exponents k = 0.31, 0.38 and 0.45 from
Videau and colleagues (2026, doi:10.48550/arXiv.2608.07222). With u the log
of A / N^alpha + B / D^beta, the predicted log loss is LSE(k u, e). It uses
the primary fit's parameters, objective, grid, optimizer and stopping rules,
on all six runs, with no leave one out refits. No hypothesis rests on it.
"""

from __future__ import annotations

import itertools
import math
import statistics
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

HUBER_DELTA = 1e-3
ALPHA_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)
BETA_GRID = ALPHA_GRID
E_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)
A_GRID = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0)
B_GRID = A_GRID
PRIMARY_NAMES = ("a", "b", "e", "alpha", "beta")
COMPUTE_NAMES = ("k", "e", "gamma")
# Amendment 5: the fixed exponents of the exploratory coupled fit.
COUPLED_K = (0.31, 0.38, 0.45)

BATCH_TOKENS = 524_288
# The sweep of chapter 2: size, parameters N with both embeddings and every
# bias at vocabulary 50,257, and steps. Tokens D are steps times the batch.
SWEEP = (
    ("S1", 30_339_456, 1_158),
    ("S1", 30_339_456, 4_630),
    ("S2", 51_475_968, 1_964),
    ("S2", 51_475_968, 7_855),
    ("S3", 82_056_320, 3_131),
    ("S4", 124_439_808, 4_748),
)
# The runs at 20 tokens per parameter, which the secondary fit uses.
COMPUTE_RUNS = (("S1", 1_158), ("S2", 1_964), ("S3", 3_131), ("S4", 4_748))
# Chapter 3: S2 at 1,964 steps with seeds 0, 1 and 2. Seed 0 is the sweep's run.
SEED_RUN = ("S2", 1_964)
MAIN_RUN_N = 124_439_808
MAIN_RUN_STEPS = 18_865
MAIN_RUN_D = MAIN_RUN_STEPS * BATCH_TOKENS  # 9,890,693,120
SEED_Z = 1.96

# Stopping rules for each start, as amendment 2 of the protocol fixes them. A
# start stops when the largest entry of its gradient is at most GTOL, when its
# objective fell by less than STALL_RTOL of itself over the last STALL_ITERS
# accepted steps, or when the line search accepts no step along the negative
# gradient, after a failed L-BFGS step has cleared its history. The protocol
# counts these as converged. They say the start stopped moving, not that it
# reached the bottom of its basin, and starts on plateaus where one term of the
# law has almost vanished stop on them too. A start still running after
# MAX_ITER passes, or whose starting point has no finite objective, has not
# converged.
GTOL = 1e-10
STALL_ITERS = 25
STALL_RTOL = 1e-12
MAX_ITER = 5_000
MEMORY = 10
ARMIJO_C1 = 1e-4
MAX_HALVINGS = 60  # the line search tries steps 1, 1/2, ..., 2^-59
CURVATURE_TOL = 1e-10  # a pair enters the history only when s . y > CURVATURE_TOL |s| |y|
# Starts whose objective is within SAME_MINIMUM_RTOL of the best, or within
# SAME_MINIMUM_ATOL of it when both are near zero, count as reaching the same
# minimum, and the spread of their predictions is reported.
SAME_MINIMUM_RTOL = 1e-6
SAME_MINIMUM_ATOL = 1e-12

STATUS = ("running", "gradient", "stalled", "no_descent", "iteration_cap", "nonfinite")
CONVERGED = {"gradient", "stalled", "no_descent"}


@dataclass(frozen=True)
class Run:
    """One training run as the fit sees it: a name, parameters N, tokens D and the final validation loss."""

    name: str
    n: float
    d: float
    loss: float


def huber(r: np.ndarray, delta: float = HUBER_DELTA) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))


def _lse_weights(terms: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Log of the sum of exponentials of the terms, and each term's share of that sum."""
    top = terms[0]
    for t in terms[1:]:
        top = np.maximum(top, t)
    exps = [np.exp(t - top) for t in terms]
    total = sum(exps)
    return top + np.log(total), [e / total for e in exps]


def primary_objective_fn(runs: Sequence[Run], delta: float = HUBER_DELTA
                         ) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """The summed Huber objective of L(N, D) over the runs, as a function of rows theta = (a, b, e, alpha, beta)."""
    log_n = np.log([r.n for r in runs])[None, :]
    log_d = np.log([r.d for r in runs])[None, :]
    log_loss = np.log([r.loss for r in runs])[None, :]
    return lambda theta: _primary(np.atleast_2d(theta), log_n, log_d, log_loss, delta)


def primary_objective(theta: np.ndarray, runs: Sequence[Run], delta: float = HUBER_DELTA
                      ) -> tuple[np.ndarray, np.ndarray]:
    """The summed Huber objective and its gradient for each row of theta = (a, b, e, alpha, beta)."""
    return primary_objective_fn(runs, delta)(theta)


def _primary(theta, log_n, log_d, log_loss, delta):
    a, b, e, alpha, beta = (theta[:, i:i + 1] for i in range(5))
    t1, t2 = a - alpha * log_n, b - beta * log_d
    t3 = np.broadcast_to(e, t1.shape)
    lse, (w1, w2, w3) = _lse_weights([t1, t2, t3])
    resid = lse - log_loss
    h = np.clip(resid, -delta, delta)  # the derivative of the Huber loss
    grad = np.stack([
        (h * w1).sum(1), (h * w2).sum(1), (h * w3).sum(1),
        -(h * w1 * log_n).sum(1), -(h * w2 * log_d).sum(1),
    ], axis=1)
    return huber(resid, delta).sum(1), grad


def compute_objective_fn(runs: Sequence[Run], delta: float = HUBER_DELTA
                         ) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """The summed Huber objective of L(C) over the runs, with C = 6ND, as a function of rows theta = (k, e, gamma)."""
    log_c = np.log([6.0 * r.n * r.d for r in runs])[None, :]
    log_loss = np.log([r.loss for r in runs])[None, :]
    return lambda theta: _compute(np.atleast_2d(theta), log_c, log_loss, delta)


def compute_objective(theta: np.ndarray, runs: Sequence[Run], delta: float = HUBER_DELTA
                      ) -> tuple[np.ndarray, np.ndarray]:
    """The summed Huber objective and its gradient for each row of theta = (k, e, gamma), with C = 6ND."""
    return compute_objective_fn(runs, delta)(theta)


def _compute(theta, log_c, log_loss, delta):
    k, e, gamma = (theta[:, i:i + 1] for i in range(3))
    t1 = k - gamma * log_c
    t2 = np.broadcast_to(e, t1.shape)
    lse, (w1, w2) = _lse_weights([t1, t2])
    resid = lse - log_loss
    h = np.clip(resid, -delta, delta)
    grad = np.stack([(h * w1).sum(1), (h * w2).sum(1), -(h * w1 * log_c).sum(1)], axis=1)
    return huber(resid, delta).sum(1), grad


def coupled_objective_fn(runs: Sequence[Run], k: float, delta: float = HUBER_DELTA
                         ) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """The summed Huber objective of the coupled form at a fixed k, as a function of rows theta = (a, b, e, alpha, beta)."""
    if not k > 0:
        raise ValueError("the coupled exponent k must be positive")
    log_n = np.log([r.n for r in runs])[None, :]
    log_d = np.log([r.d for r in runs])[None, :]
    log_loss = np.log([r.loss for r in runs])[None, :]
    return lambda theta: _coupled(np.atleast_2d(theta), k, log_n, log_d, log_loss, delta)


def coupled_objective(theta: np.ndarray, runs: Sequence[Run], k: float, delta: float = HUBER_DELTA
                      ) -> tuple[np.ndarray, np.ndarray]:
    """The summed Huber objective of the coupled form at a fixed k and its gradient for each row of theta."""
    return coupled_objective_fn(runs, k, delta)(theta)


def _coupled(theta, k, log_n, log_d, log_loss, delta):
    a, b, e, alpha, beta = (theta[:, i:i + 1] for i in range(5))
    t1, t2 = a - alpha * log_n, b - beta * log_d
    u, (w1, w2) = _lse_weights([t1, t2])  # u is the log of A / N^alpha + B / D^beta
    lse, (v1, v2) = _lse_weights([k * u, np.broadcast_to(e, u.shape)])
    resid = lse - log_loss
    h = np.clip(resid, -delta, delta)
    hu = h * k * v1  # the Huber derivative times the derivative of the predicted log loss in u
    grad = np.stack([
        (hu * w1).sum(1), (hu * w2).sum(1), (h * v2).sum(1),
        -(hu * w1 * log_n).sum(1), -(hu * w2 * log_d).sum(1),
    ], axis=1)
    return huber(resid, delta).sum(1), grad


@dataclass
class LbfgsResult:
    x: np.ndarray
    objective: np.ndarray
    gradient: np.ndarray
    iterations: np.ndarray
    status: np.ndarray  # indices into STATUS

    def converged(self) -> np.ndarray:
        return np.isin(self.status, [STATUS.index(s) for s in CONVERGED])


def lbfgs(fun: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], x0: np.ndarray, *,
          memory: int = MEMORY, max_iter: int = MAX_ITER, gtol: float = GTOL,
          stall_iters: int = STALL_ITERS, stall_rtol: float = STALL_RTOL) -> LbfgsResult:
    """Minimize fun from every row of x0 at once, each row an independent L-BFGS problem.

    fun maps a (k, p) array to the k objectives and their (k, p) gradients,
    and each objective must depend on its own row only. The working arrays
    hold only the rows still running, each with its history of (s, y) pairs
    stored newest first, and a row that stops is written to the result.
    """
    x_out = np.array(x0, dtype=np.float64)
    rows, p = x_out.shape
    f0, g0 = fun(x_out)
    f_out, g_out = np.array(f0, dtype=np.float64), np.array(g0, dtype=np.float64)
    it_out = np.zeros(rows, dtype=np.int64)
    status_out = np.zeros(rows, dtype=np.int64)
    bad = ~np.isfinite(f_out) | ~np.isfinite(g_out).all(1)
    status_out[bad] = STATUS.index("nonfinite")

    ids = np.flatnonzero(~bad)
    x, f, g = x_out[ids], f_out[ids], g_out[ids]
    s_hist = np.zeros((ids.size, memory, p))
    y_hist = np.zeros((ids.size, memory, p))
    rho = np.zeros((ids.size, memory))  # 0 marks an empty slot, which the recursion skips
    gamma = np.ones(ids.size)
    its = np.zeros(ids.size, dtype=np.int64)
    past = np.full((ids.size, stall_iters + 1), np.inf)
    past[:, -1] = f

    def stop(mask: np.ndarray, why: str) -> None:
        sel = ids[mask]
        x_out[sel], f_out[sel], g_out[sel], it_out[sel] = x[mask], f[mask], g[mask], its[mask]
        status_out[sel] = STATUS.index(why)

    for _ in range(max_iter):
        done = np.abs(g).max(1) <= gtol
        if done.any():
            stop(done, "gradient")
            go = ~done
            ids, x, f, g, s_hist, y_hist, rho, gamma, its, past = (
                a[go] for a in (ids, x, f, g, s_hist, y_hist, rho, gamma, its, past))
        if ids.size == 0:
            break
        filled = (rho != 0).sum(1)
        # Pairs sit newest first and a reset empties every slot, so a row's
        # filled slots come first. Empty slots, with rho 0, change nothing.
        q = g.copy()
        depth = int(filled.max())
        alphas = np.zeros((ids.size, depth))
        for i in range(depth):  # newest pair first
            alphas[:, i] = rho[:, i] * (s_hist[:, i] * q).sum(1)
            q -= alphas[:, i, None] * y_hist[:, i]
        r = gamma[:, None] * q
        for i in reversed(range(depth)):  # oldest pair first
            b = rho[:, i] * (y_hist[:, i] * r).sum(1)
            r += s_hist[:, i] * (alphas[:, i] - b)[:, None]
        d = -r
        slope = (g * d).sum(1)
        steepest = filled == 0  # an empty history makes d the negative gradient
        reset = ~(slope < 0) | ~np.isfinite(slope)
        if reset.any():  # not a descent direction: forget the history and take the gradient step
            d[reset] = -g[reset]
            slope[reset] = -(g[reset] ** 2).sum(1)
            rho[reset] = 0.0
            gamma[reset] = 1.0
            steepest |= reset

        x_new, f_new, g_new = x.copy(), f.copy(), g.copy()
        step = np.ones(ids.size)
        searching = np.ones(ids.size, dtype=bool)
        for _ in range(MAX_HALVINGS):
            look = np.flatnonzero(searching)
            if look.size == 0:
                break
            xt = x[look] + step[look, None] * d[look]
            ft, gt = fun(xt)
            ok = np.isfinite(ft) & np.isfinite(gt).all(1) & (ft <= f[look] + ARMIJO_C1 * step[look] * slope[look])
            hit = look[ok]
            x_new[hit], f_new[hit], g_new[hit] = xt[ok], ft[ok], gt[ok]
            searching[hit] = False
            step[look[~ok]] *= 0.5
        failed = searching
        # A failed L-BFGS step clears the history, so the next try follows the
        # negative gradient. Only a failed step along the negative gradient stops the start.
        retry = failed & ~steepest
        rho[retry] = 0.0
        gamma[retry] = 1.0

        moved = ~failed
        s = x_new - x
        y = g_new - g
        sy = (s * y).sum(1)
        yy = (y * y).sum(1)
        keep = moved & (sy > CURVATURE_TOL * np.sqrt((s * s).sum(1) * yy)) & (yy > 0)
        if keep.any():
            s_hist[keep, 1:], y_hist[keep, 1:], rho[keep, 1:] = s_hist[keep, :-1], y_hist[keep, :-1], rho[keep, :-1]
            s_hist[keep, 0], y_hist[keep, 0] = s[keep], y[keep]
            rho[keep, 0] = 1.0 / sy[keep]
            gamma[keep] = sy[keep] / yy[keep]

        x[moved], f[moved], g[moved] = x_new[moved], f_new[moved], g_new[moved]
        its[moved] += 1
        past[moved] = np.roll(past[moved], -1, axis=1)
        past[moved, -1] = f[moved]
        stalled = moved & ((past[:, 0] - past[:, -1]) <= stall_rtol * np.abs(past[:, -1]))
        stuck = failed & steepest
        if stalled.any() or stuck.any():
            stop(stalled, "stalled")
            stop(stuck, "no_descent")
            go = ~(stalled | stuck)
            ids, x, f, g, s_hist, y_hist, rho, gamma, its, past = (
                a[go] for a in (ids, x, f, g, s_hist, y_hist, rho, gamma, its, past))
    # The point after the last pass has not been checked against the gradient rule yet.
    done = np.abs(g).max(1) <= gtol if ids.size else np.zeros(0, dtype=bool)
    stop(done, "gradient")
    stop(~done, "iteration_cap")
    return LbfgsResult(x=x_out, objective=f_out, gradient=g_out, iterations=it_out, status=status_out)


def primary_grid() -> np.ndarray:
    """The protocol's 4,500 starting points as rows of (a, b, e, alpha, beta)."""
    points = itertools.product(A_GRID, B_GRID, E_GRID, ALPHA_GRID, BETA_GRID)
    return np.array(list(points), dtype=np.float64)


def compute_grid() -> np.ndarray:
    """The secondary fit's 150 starting points as rows of (k, e, gamma)."""
    return np.array(list(itertools.product(A_GRID, E_GRID, ALPHA_GRID)), dtype=np.float64)


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:  # a start that ran away can predict a loss past the float range
        return math.inf


def primary_predict(theta: Sequence[float], n: float, d: float) -> float:
    a, b, e, alpha, beta = (float(v) for v in theta)
    return _exp(float(np.logaddexp.reduce([a - alpha * math.log(n), b - beta * math.log(d), e])))


def coupled_predict(theta: Sequence[float], k: float, n: float, d: float) -> float:
    a, b, e, alpha, beta = (float(v) for v in theta)
    u = float(np.logaddexp(a - alpha * math.log(n), b - beta * math.log(d)))
    return _exp(float(np.logaddexp(k * u, e)))


def compute_predict(theta: Sequence[float], c: float) -> float:
    k, e, gamma = (float(v) for v in theta)
    return _exp(float(np.logaddexp(k - gamma * math.log(c), e)))


@dataclass
class Fit:
    """The kept start of a grid fit, with what the other starts say about it."""

    names: tuple[str, ...]
    theta: list[float]
    objective: float
    gradient_max: float
    iterations: int
    status: str
    starts: int
    starts_converged: int
    starts_at_minimum: int
    minimum_prediction_spread: float
    runs: list[str] = field(default_factory=list)

    @property
    def converged(self) -> bool:
        return self.status in CONVERGED

    @property
    def params(self) -> dict[str, float]:
        named = dict(zip(self.names, self.theta))
        out = {name: value for name, value in named.items()}
        if "a" in named:
            out.update(A=_exp(named["a"]), B=_exp(named["b"]), E=_exp(named["e"]))
        else:
            out.update(K=_exp(named["k"]), E=_exp(named["e"]))
        return out

    def to_dict(self) -> dict:
        return {
            "params": self.params, "objective": self.objective, "gradient_max": self.gradient_max,
            "iterations": self.iterations, "status": self.status, "converged": self.converged,
            "starts": self.starts, "starts_converged": self.starts_converged,
            "starts_at_minimum": self.starts_at_minimum,
            "minimum_prediction_spread": self.minimum_prediction_spread, "runs": self.runs,
        }


def _keep_best(result: LbfgsResult, names: tuple[str, ...], runs: Sequence[Run],
               predict: Callable[[np.ndarray], float]) -> Fit:
    finite = np.isfinite(result.objective)
    if not finite.any():
        raise ArithmeticError("no start of the fit reached a finite objective")
    objective = np.where(finite, result.objective, np.inf)
    best = int(np.argmin(objective))
    f_best = float(objective[best])
    near = np.flatnonzero(objective <= f_best + max(SAME_MINIMUM_RTOL * abs(f_best), SAME_MINIMUM_ATOL))
    predictions = [predict(result.x[i]) for i in near]
    if not all(math.isfinite(p) for p in predictions):
        raise ArithmeticError("a start at the kept objective predicts a loss outside the float range")
    return Fit(
        names=names, theta=[float(v) for v in result.x[best]], objective=f_best,
        gradient_max=float(np.abs(result.gradient[best]).max()), iterations=int(result.iterations[best]),
        status=STATUS[int(result.status[best])], starts=len(objective),
        starts_converged=int(result.converged().sum()), starts_at_minimum=int(near.size),
        minimum_prediction_spread=float(max(predictions) - min(predictions)), runs=[r.name for r in runs],
    )


def fit_primary(runs: Sequence[Run], *, n: float = MAIN_RUN_N, d: float = MAIN_RUN_D,
                grid: np.ndarray | None = None, max_iter: int = MAX_ITER) -> Fit:
    """Fit L(N, D) from every grid point and keep the start with the lowest objective."""
    start = primary_grid() if grid is None else grid
    result = lbfgs(primary_objective_fn(runs), start, max_iter=max_iter)
    return _keep_best(result, PRIMARY_NAMES, runs, lambda th: primary_predict(th, n, d))


def fit_coupled(runs: Sequence[Run], k: float, *, n: float = MAIN_RUN_N, d: float = MAIN_RUN_D,
                grid: np.ndarray | None = None, max_iter: int = MAX_ITER) -> Fit:
    """Fit the coupled form at a fixed k from every point of the primary grid and keep the lowest objective."""
    start = primary_grid() if grid is None else grid
    result = lbfgs(coupled_objective_fn(runs, k), start, max_iter=max_iter)
    return _keep_best(result, PRIMARY_NAMES, runs, lambda th: coupled_predict(th, k, n, d))


def fit_compute(runs: Sequence[Run], *, c: float = 6.0 * MAIN_RUN_N * MAIN_RUN_D,
                grid: np.ndarray | None = None, max_iter: int = MAX_ITER) -> Fit:
    """Fit L(C) with C = 6ND from every grid point and keep the start with the lowest objective."""
    start = compute_grid() if grid is None else grid
    result = lbfgs(compute_objective_fn(runs), start, max_iter=max_iter)
    return _keep_best(result, COMPUTE_NAMES, runs, lambda th: compute_predict(th, c))


def seed_sd(losses: Sequence[float]) -> float:
    """The sample standard deviation, with n - 1 in the denominator, of the seed runs' final losses."""
    if len(losses) < 2:
        raise ValueError("a standard deviation needs at least two seeds")
    return statistics.stdev(losses)


def leave_one_out(runs: Sequence[Run], *, n: float = MAIN_RUN_N, d: float = MAIN_RUN_D,
                  fitter: Callable[[Sequence[Run]], Fit] = fit_primary,
                  predict: Callable[[Fit], float] | None = None) -> list[tuple[str, Fit, float]]:
    """Refit with each run left out once, and predict the main run from each refit."""
    predict = predict or (lambda fit: primary_predict(fit.theta, n, d))
    out = []
    for i, left in enumerate(runs):
        fit = fitter([r for j, r in enumerate(runs) if j != i])
        out.append((left.name, fit, predict(fit)))
    return out


def prediction_interval(loo_predictions: Sequence[float], sd: float, z: float = SEED_Z) -> tuple[float, float]:
    """From the lowest to the highest leave one out prediction, widened by z seed standard deviations each side."""
    if not loo_predictions:
        raise ValueError("the interval needs the leave one out predictions")
    if sd < 0:
        raise ValueError("a standard deviation is never negative")
    return min(loo_predictions) - z * sd, max(loo_predictions) + z * sd

