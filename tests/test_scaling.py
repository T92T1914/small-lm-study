"""Chapter 2's fits: the objective, the optimizer, the grid, the interval and the script."""

import copy
import importlib.util
import json
import math
import re
import statistics

import numpy as np
import pytest
import torch

from slm import scaling as sc
from slm.envrecord import detect_attention_backend, environment_record, validate_results
from slm.protocol import PROTOCOL_PATH, REPO_ROOT, machine_block, protocol_sha256, protocol_sha256_at

# Hoffmann and colleagues' fitted constants (2022, equation 10), used as the
# known truth that the synthetic losses come from.
TRUE = {"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28}


def true_loss(n, d):
    return TRUE["E"] + TRUE["A"] / n ** TRUE["alpha"] + TRUE["B"] / d ** TRUE["beta"]


def sweep_runs(noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    runs = []
    for size, n, steps in sc.SWEEP:
        d = steps * sc.BATCH_TOKENS
        runs.append(sc.Run(f"{size}-{steps}", n, d, true_loss(n, d) * math.exp(rng.normal(0, noise))))
    return runs


def test_the_sweep_table_equals_the_protocol():
    text = PROTOCOL_PATH.read_text(encoding="utf-8")
    section = text.split("## Chapter 2", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| (S\d) \| \d+ \| \d+ \| \d+ \| ([\d,]+) \| [\d.]+B \| ([\d,]+) \| (.+) \|$", section, re.M)
    assert len(rows) == 4
    table = []
    for size, n, steps, over in rows:
        n, steps = int(n.replace(",", "")), int(steps.replace(",", ""))
        table.append((size, n, steps))
        if over != "none":
            table.append((size, n, int(re.search(r"([\d,]+) steps", over).group(1).replace(",", ""))))
    assert sorted(table) == sorted(sc.SWEEP)
    for size, n, steps in sc.SWEEP:
        # Steps are tokens over the batch, rounded up, at 20 or 80 tokens per parameter.
        assert steps in (math.ceil(20 * n / sc.BATCH_TOKENS), math.ceil(80 * n / sc.BATCH_TOKENS))
    assert f"N = {sc.MAIN_RUN_N:,} and D = {sc.MAIN_RUN_D:,} tokens" in section
    assert sc.MAIN_RUN_D == 9_890_693_120


def test_the_fit_settings_equal_the_protocol_block():
    assert machine_block()["scaling_fit"] == {
        "huber_delta": sc.HUBER_DELTA, "starts": len(sc.primary_grid()), "secondary_starts": len(sc.compute_grid()),
        "history_pairs": sc.MEMORY, "gradient_tolerance": sc.GTOL, "stall_steps": sc.STALL_ITERS,
        "stall_relative_tolerance": sc.STALL_RTOL, "max_steps": sc.MAX_ITER, "armijo_c1": sc.ARMIJO_C1,
        "max_halvings": sc.MAX_HALVINGS, "curvature_tolerance": sc.CURVATURE_TOL, "seed_sd_ddof": 1,
        "seed_z": sc.SEED_Z,
    }
    assert sc.seed_sd([0.0, 2.0]) == statistics.stdev([0.0, 2.0])  # ddof 1


def test_the_grid_holds_the_protocols_4500_starts():
    grid = sc.primary_grid()
    assert grid.shape == (4500, 5)
    assert len({tuple(row) for row in grid}) == 4500
    for i, axis in enumerate((sc.A_GRID, sc.B_GRID, sc.E_GRID, sc.ALPHA_GRID, sc.BETA_GRID)):
        assert sorted(set(grid[:, i])) == list(axis)
    assert sc.ALPHA_GRID == (0, 0.5, 1, 1.5, 2) and sc.E_GRID == (-1, -0.5, 0, 0.5, 1)
    assert sc.A_GRID == (0, 5, 10, 15, 20, 25)
    assert sc.compute_grid().shape == (150, 3)


def test_huber_is_quadratic_inside_delta_and_linear_outside():
    r = np.array([0.0, 5e-4, -1e-3, 2e-3, -0.01])
    want = [0.0, 0.5 * 25e-8, 0.5 * 1e-6, 1e-3 * (2e-3 - 5e-4), 1e-3 * (0.01 - 5e-4)]
    assert sc.huber(r) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("which", ["primary", "compute"])
def test_the_gradient_matches_central_differences(which):
    runs = sweep_runs(noise=0.01, seed=4)
    if which == "primary":
        fun = lambda th: sc.primary_objective(th, runs)  # noqa: E731
        theta = np.array([[6.0, 6.0, 0.5, 0.34, 0.28], [5.9, 6.1, 0.6, 0.30, 0.31]])
    else:
        fun = lambda th: sc.compute_objective(th, runs[::2])  # noqa: E731
        theta = np.array([[7.0, 0.5, 0.15], [6.5, 0.4, 0.14]])
    f, g = fun(theta)
    h = 1e-7
    for i in range(theta.shape[1]):
        step = np.zeros_like(theta)
        step[:, i] = h
        numeric = (fun(theta + step)[0] - fun(theta - step)[0]) / (2 * h)
        assert g[:, i] == pytest.approx(numeric, rel=1e-5, abs=1e-12), i


def test_the_objective_is_the_sum_of_huber_losses_on_the_log_loss():
    runs = sweep_runs(noise=0.01, seed=5)
    theta = [6.0, 6.0, 0.5, 0.34, 0.28]
    by_hand = sum(sc.huber(np.array([math.log(sc.primary_predict(theta, r.n, r.d)) - math.log(r.loss)]))[0]
                  for r in runs)
    assert sc.primary_objective(np.array(theta), runs)[0][0] == pytest.approx(by_hand, rel=1e-12)


def rosenbrock(x):
    a, b = x[:, 0], x[:, 1]
    f = (1 - a) ** 2 + 100 * (b - a * a) ** 2
    g = np.stack([-2 * (1 - a) - 400 * a * (b - a * a), 200 * (b - a * a)], axis=1)
    return f, g


def test_lbfgs_solves_each_row_as_its_own_problem():
    starts = np.array([[-1.2, 1.0], [0.0, 0.0], [2.0, -1.0], [-3.0, 5.0]])
    together = sc.lbfgs(rosenbrock, starts)
    assert together.converged().all()
    assert together.x == pytest.approx(np.ones_like(starts), abs=1e-6)
    for i in range(len(starts)):
        alone = sc.lbfgs(rosenbrock, starts[i:i + 1])
        # The same steps whatever else runs beside it.
        assert np.array_equal(alone.x[0], together.x[i])
        assert alone.iterations[0] == together.iterations[i]


def torch_lbfgs(runs, start):
    """torch.optim.LBFGS with a strong Wolfe line search on the same objective, from one start."""
    x = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    log_n = torch.tensor([math.log(r.n) for r in runs], dtype=torch.float64)
    log_d = torch.tensor([math.log(r.d) for r in runs], dtype=torch.float64)
    log_l = torch.tensor([math.log(r.loss) for r in runs], dtype=torch.float64)
    opt = torch.optim.LBFGS([x], lr=1, max_iter=20_000, tolerance_grad=1e-12, tolerance_change=0,
                            history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        pred = torch.logsumexp(torch.stack([x[0] - x[3] * log_n, x[1] - x[4] * log_d, x[2].expand(len(runs))]), 0)
        loss = torch.nn.functional.huber_loss(pred, log_l, delta=sc.HUBER_DELTA, reduction="sum")
        loss.backward()
        return loss

    opt.step(closure)
    return float(closure().detach()), x.detach().numpy()


@pytest.mark.parametrize("noise, start", [
    (0.0, [6.31, 5.72, 0.575, 0.36, 0.26]),  # near the truth: a = 6.007, b = 6.018, e = 0.525
    (0.003, [5.0, 5.0, 0.5, 0.5, 0.5]),
])
def test_lbfgs_goes_at_least_as_low_as_torch(noise, start):
    # torch.optim.LBFGS with a strong Wolfe search is the reference. It often
    # stops higher on this objective: near the truth it ended at 2.6e-7 on
    # Windows, and from the far start on CI's Linux runner at 1.77e-5 where
    # this optimizer ended at 7.5e-6.
    runs = sweep_runs(noise=noise, seed=6)
    ours = sc.lbfgs(sc.primary_objective_fn(runs), np.array([start]))
    theirs, _ = torch_lbfgs(runs, start)
    assert ours.converged()[0]
    assert ours.objective[0] <= theirs * (1 + 1e-6) + 1e-30
    if noise == 0.0:
        want = true_loss(sc.MAIN_RUN_N, sc.MAIN_RUN_D)
        assert sc.primary_predict(ours.x[0], sc.MAIN_RUN_N, sc.MAIN_RUN_D) == pytest.approx(want, abs=1e-9)


def test_a_start_at_the_iteration_cap_has_not_converged():
    result = sc.lbfgs(rosenbrock, np.array([[-1.2, 1.0]]), max_iter=3)
    assert sc.STATUS[result.status[0]] == "iteration_cap" and not result.converged()[0]


def test_the_point_after_the_last_pass_is_checked_against_the_gradient_rule():
    start = np.array([[-1.2, 1.0]])
    free = sc.lbfgs(rosenbrock, start)
    assert sc.STATUS[free.status[0]] == "gradient"
    # Allowed exactly the passes it needed, the start ends on the same point and still counts as converged.
    capped = sc.lbfgs(rosenbrock, start, max_iter=int(free.iterations[0]))
    assert np.array_equal(capped.x[0], free.x[0])
    assert sc.STATUS[capped.status[0]] == "gradient"


def test_the_fit_recovers_known_parameters_and_the_prediction():
    runs = sweep_runs()
    fit = sc.fit_primary(runs)  # all 4,500 starts
    assert fit.converged and fit.starts == 4500
    p = fit.params
    for name in TRUE:
        assert p[name] == pytest.approx(TRUE[name], rel=1e-6), name
    want = true_loss(sc.MAIN_RUN_N, sc.MAIN_RUN_D)
    assert sc.primary_predict(fit.theta, sc.MAIN_RUN_N, sc.MAIN_RUN_D) == pytest.approx(want, abs=1e-9)


def test_noisy_losses_lead_many_starts_to_one_minimum():
    runs = sweep_runs(noise=0.003, seed=0)
    fit = sc.fit_primary(runs, grid=sc.primary_grid()[::9], max_iter=2_500)
    assert fit.converged
    assert fit.starts_at_minimum >= 10
    assert fit.minimum_prediction_spread < 1e-5
    # The noise moves the prediction but not far from the truth at this scale.
    assert sc.primary_predict(fit.theta, sc.MAIN_RUN_N, sc.MAIN_RUN_D) == pytest.approx(
        true_loss(sc.MAIN_RUN_N, sc.MAIN_RUN_D), abs=0.01)


def test_the_secondary_fit_recovers_known_compute_parameters():
    E, K, gamma = 1.7, 1000.0, 0.15
    runs = []
    for size, n, steps in sc.SWEEP:
        if (size, steps) in sc.COMPUTE_RUNS:
            d = steps * sc.BATCH_TOKENS
            runs.append(sc.Run(size, n, d, E + K / (6 * n * d) ** gamma))
    assert len(runs) == 4
    fit = sc.fit_compute(runs)
    assert fit.converged and fit.starts == 150
    assert fit.params["E"] == pytest.approx(E, rel=1e-4)
    assert fit.params["gamma"] == pytest.approx(gamma, rel=1e-4)
    c = 6.0 * sc.MAIN_RUN_N * sc.MAIN_RUN_D
    assert sc.compute_predict(fit.theta, c) == pytest.approx(E + K / c ** gamma, abs=1e-5)


def test_the_seed_standard_deviation_divides_by_n_minus_one():
    assert sc.seed_sd([1.0, 2.0, 3.0]) == 1.0
    with pytest.raises(ValueError):
        sc.seed_sd([3.3])


def test_the_interval_follows_the_leave_one_out_rule_on_a_hand_made_case():
    runs = [sc.Run(f"r{i}", 1.0, 1.0, 1.0) for i in range(6)]
    by_left_out = {"r0": 3.30, "r1": 3.28, "r2": 3.31, "r3": 3.29, "r4": 3.27, "r5": 3.32}
    seen = []

    def fitter(subset):
        names = {r.name for r in subset}
        seen.append(names)
        (left,) = {r.name for r in runs} - names
        return sc.Fit(names=("a",), theta=[by_left_out[left]], objective=0.0, gradient_max=0.0, iterations=1,
                      status="gradient", starts=1, starts_converged=1, starts_at_minimum=1,
                      minimum_prediction_spread=0.0)

    loo = sc.leave_one_out(runs, fitter=fitter, predict=lambda fit: fit.theta[0])
    assert [name for name, _, _ in loo] == [r.name for r in runs]
    assert all(len(s) == 5 for s in seen) and len({frozenset(s) for s in seen}) == 6
    assert [p for _, _, p in loo] == [by_left_out[f"r{i}"] for i in range(6)]
    # Seeds 3.50, 3.52 and 3.47: mean 3.49667, squared deviations 1.111e-5,
    # 5.444e-4 and 7.111e-4, sum 1.26667e-3, over 2 is 6.3333e-4, sd 0.025166.
    sd = sc.seed_sd([3.50, 3.52, 3.47])
    assert sd == pytest.approx(0.025166, abs=1e-6)
    low, high = sc.prediction_interval([p for _, _, p in loo], sd)
    # 3.27 - 1.96 * 0.025166 = 3.220675 and 3.32 + 1.96 * 0.025166 = 3.369325.
    assert low == pytest.approx(3.220675, abs=1e-6)
    assert high == pytest.approx(3.369325, abs=1e-6)


# The script.

def load_script():
    spec = importlib.util.spec_from_file_location("fit_scaling", REPO_ROOT / "scripts" / "fit_scaling.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return load_script()


@pytest.fixture(scope="module")
def committed_env():
    """The record of a run on the card that names the protocol committed at this checkout's revision.

    The GPU fields are filled in by hand, so the files look like the sweep's
    on a machine without a card as well.
    """
    env = environment_record(attention=detect_attention_backend(device="cpu", dtype=torch.float32, seq_len=64,
                                                                requires_grad=False))
    committed = protocol_sha256_at(env["revision"])
    if committed is None:
        pytest.skip("PROTOCOL.md is not committed at this revision")
    env.update(device="cuda", platform="native-windows", revision_dirty=False, protocol_sha256=committed,
               gpu="NVIDIA GeForce RTX 4090", driver="621.47", cuda="13.2", cudnn=92600, triton="3.9.0",
               compute_capability="8.9", power_limit_w=450.0, cuda_matmul_fp32_precision="ieee",
               peak_memory_bytes=1 << 30,
               clocks_mhz={"sm": 2520.0, "memory": 10501.0, "max_sm": 3105.0, "max_memory": 10501.0})
    assert validate_results({"environment": env}) == []
    return env


SHAPES = {"S1": (6, 6, 384), "S2": (8, 8, 512), "S3": (10, 10, 640), "S4": (12, 12, 768)}


def run_doc(env, size, steps, seed, loss, prefix="fineweb_train_"):
    layers, heads, width = SHAPES[size]
    return {
        "environment": copy.deepcopy(env), "kind": "training_run",
        "config": {"model": {"block_size": 1024, "vocab_size": 50_304, "n_layer": layers, "n_head": heads,
                             "n_embd": width, "mlp": True},
                   "total_steps": steps, "batch_tokens": sc.BATCH_TOKENS, "seed": seed},
        "steps": steps, "tokens": steps * sc.BATCH_TOKENS,
        "shards": [[f"{prefix}000001.bin", 100_000_000], [f"{prefix}000002.bin", 100_000_000]],
        "final_validation": {"step": steps, "loss": loss, "tokens": 99_999_999},
        "segments": [{"environment": copy.deepcopy(env), "start_step": 0, "end_step": steps}],
    }


SEED_LOSS_FACTOR = {1: 1.004, 2: 0.997}


def write_runs(tmp_path, env, skip=(), change=None):
    """The eight results files, with sweep losses from the known parameters and the two extra seeds off by a little."""
    paths = []
    keys = [(size, steps, 0) for size, _, steps in sc.SWEEP] + [("S2", 1964, 1), ("S2", 1964, 2)]
    for size, steps, s in keys:
        n = dict((sz, nn) for sz, nn, _ in sc.SWEEP)[size]
        loss = true_loss(n, steps * sc.BATCH_TOKENS) * SEED_LOSS_FACTOR.get(s, 1.0)
        if (size, steps, s) in skip:
            continue
        doc = run_doc(env, size, steps, s, loss)
        if change is not None:
            change(size, steps, s, doc)
        path = tmp_path / f"train-{size}-seed{s}-steps{steps}.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        paths.append(path)
    return paths


def test_the_script_writes_a_results_file_whose_numbers_recompute(script, committed_env, tmp_path):
    paths = write_runs(tmp_path, committed_env)
    out = tmp_path / "results"
    args = ["--results-dir", str(out), "--grid-stride", "30", "--max-iter", "1000", "--name", "t"]
    assert script.main([*map(str, paths), *args]) == 0
    doc = json.loads((out / "scaling-prediction-t.json").read_text(encoding="utf-8"))
    assert validate_results(doc) == []
    assert doc["kind"] == "scaling_prediction" and doc["settings"]["settings_follow_protocol"] is False
    assert [r["size"] for r in doc["sweep_runs"]] == ["S1", "S1", "S2", "S2", "S3", "S4"]
    assert [r["seed"] for r in doc["seed_runs"]] == [0, 1, 2]
    assert [r["n"] for r in doc["sweep_runs"]] == [n for _, n, _ in sc.SWEEP]
    pred = doc["prediction"]
    theta = [doc["primary"]["params"][k] for k in sc.PRIMARY_NAMES]
    assert pred["loss"] == sc.primary_predict(theta, sc.MAIN_RUN_N, sc.MAIN_RUN_D)
    loo = [entry["prediction"] for entry in doc["leave_one_out"]]
    assert [entry["left_out"] for entry in doc["leave_one_out"]] == [f"{s}-{n}" for s, _, n in sc.SWEEP]
    assert pred["seed_sd"] == statistics.stdev([r["loss"] for r in doc["seed_runs"]])
    assert pred["interval_95"] == [min(loo) - 1.96 * pred["seed_sd"], max(loo) + 1.96 * pred["seed_sd"]]
    assert pred["interval_95"][0] < pred["loss"] < pred["interval_95"][1]
    # The sweep losses come from known parameters, so every fit finds them.
    assert pred["loss"] == pytest.approx(true_loss(sc.MAIN_RUN_N, sc.MAIN_RUN_D), abs=1e-6)
    assert max(loo) - min(loo) < 1e-6
    assert doc["primary"]["converged"] and doc["secondary"]["converged"]
    assert len(doc["secondary"]["runs"]) == 4


def test_the_script_refuses_fewer_than_six_sweep_runs(script, committed_env, tmp_path):
    paths = write_runs(tmp_path, committed_env, skip={("S3", 3131, 0)})
    with pytest.raises(SystemExit, match="found 5, missing S3 at 3131 steps"):
        script.main([*map(str, paths), "--results-dir", str(tmp_path / "results")])
    assert not (tmp_path / "results").exists()


def test_the_script_refuses_a_run_from_another_protocol(script, committed_env, tmp_path):
    def edit(size, steps, seed, doc):
        if (size, steps) == ("S2", 7855):
            doc["environment"]["protocol_sha256"] = protocol_sha256("an edited protocol\n")

    paths = write_runs(tmp_path, committed_env, change=edit)
    with pytest.raises(SystemExit, match="differs from PROTOCOL.md"):
        script.main([*map(str, paths), "--results-dir", str(tmp_path / "results")])


@pytest.mark.parametrize("change, message", [
    (lambda doc: doc["environment"].update(revision_dirty=True), "tracked files differed"),
    (lambda doc: doc.update(shards=[["finewebedu_train_000001.bin", 100]]), "FineWeb shards alone"),
    (lambda doc: doc.update(steps=doc["steps"] - 1), "stopped before its last step"),
    (lambda doc: doc["config"].update(batch_tokens=262_144), "the batch is 262144 tokens"),
    (lambda doc: doc.update(final_validation=None), "no final validation loss"),
    (lambda doc: doc.update(kind="throughput"), "not a training run"),
    (lambda doc: doc["final_validation"].update(loss=math.inf), "no final validation loss"),
    (lambda doc: doc["environment"].update(device="cpu", peak_memory_bytes=None), "did not train on the card"),
    (lambda doc: doc["segments"][0]["environment"].update(platform="wsl2"), "segment 0 ran on 'wsl2'"),
])
def test_the_script_refuses_a_run_that_breaks_the_recipe(script, committed_env, tmp_path, change, message):
    def edit(size, steps, seed, doc):
        if (size, steps, seed) == ("S4", 4748, 0):
            change(doc)

    paths = write_runs(tmp_path, committed_env, change=edit)
    with pytest.raises(SystemExit, match=message):
        script.main([*map(str, paths), "--results-dir", str(tmp_path / "results")])


def test_the_script_writes_nothing_when_a_kept_start_has_not_converged(script, committed_env, tmp_path):
    paths = write_runs(tmp_path, committed_env)
    out = tmp_path / "results"
    with pytest.raises(SystemExit, match="did not converge, so no prediction is written: primary"):
        script.main([*map(str, paths), "--results-dir", str(out), "--grid-stride", "30", "--max-iter", "1"])
    assert not out.exists()


def test_the_script_turns_a_prediction_out_of_range_into_a_refusal(script, committed_env, tmp_path, monkeypatch):
    def overflow(*args, **kwargs):
        raise ArithmeticError("a start at the kept objective predicts a loss outside the float range")

    monkeypatch.setattr(script.sc, "fit_primary", overflow)
    paths = write_runs(tmp_path, committed_env)
    with pytest.raises(SystemExit, match="no prediction is written: a start at the kept objective"):
        script.main([*map(str, paths), "--results-dir", str(tmp_path / "results")])
    assert not (tmp_path / "results").exists()


def test_the_script_refuses_missing_seeds_and_duplicates(script, committed_env, tmp_path):
    paths = write_runs(tmp_path, committed_env, skip={("S2", 1964, 2)})
    with pytest.raises(SystemExit, match="missing seeds 2"):
        script.main([*map(str, paths)])
    with pytest.raises(SystemExit, match="two files give S1 at 1158 steps with seed 0"):
        script.main([*map(str, paths), str(paths[0])])


# Amendment 5's exploratory coupled fit.

COUPLED_TRUE = {"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28, "k": 0.38}


def coupled_loss(n, d, t=COUPLED_TRUE):
    return t["E"] + (t["A"] / n ** t["alpha"] + t["B"] / d ** t["beta"]) ** t["k"]


def coupled_runs():
    return [sc.Run(f"{size}-{steps}", n, steps * sc.BATCH_TOKENS, coupled_loss(n, steps * sc.BATCH_TOKENS))
            for size, n, steps in sc.SWEEP]


def test_the_coupled_exponents_equal_the_protocol_block():
    assert list(sc.COUPLED_K) == machine_block()["coupled_fit"]["k_values"]


def test_the_coupled_gradient_matches_central_differences():
    runs = sweep_runs(noise=0.01, seed=4)
    theta = np.array([[6.0, 6.0, 0.5, 0.34, 0.28], [5.9, 6.1, 0.6, 0.30, 0.31]])
    for k in sc.COUPLED_K:
        f, g = sc.coupled_objective(theta, runs, k)
        h = 1e-7
        for i in range(theta.shape[1]):
            step = np.zeros_like(theta)
            step[:, i] = h
            numeric = (sc.coupled_objective(theta + step, runs, k)[0]
                       - sc.coupled_objective(theta - step, runs, k)[0]) / (2 * h)
            assert g[:, i] == pytest.approx(numeric, rel=1e-5, abs=1e-12), (k, i)


def test_the_coupled_form_at_k_1_is_the_primary_form():
    runs = sweep_runs(noise=0.01, seed=4)
    theta = np.array([[6.0, 6.0, 0.5, 0.34, 0.28], [5.9, 6.1, 0.6, 0.30, 0.31]])
    f1, g1 = sc.coupled_objective(theta, runs, 1.0)
    f0, g0 = sc.primary_objective(theta, runs)
    assert f1 == pytest.approx(f0, rel=1e-12) and g1 == pytest.approx(g0, rel=1e-10)
    assert sc.coupled_predict(theta[0], 1.0, 1e8, 1e10) == pytest.approx(sc.primary_predict(theta[0], 1e8, 1e10))
    with pytest.raises(ValueError):
        sc.coupled_objective_fn(runs, 0.0)


def test_the_coupled_fit_recovers_a_planted_coupled_law_at_a_fixed_k():
    runs = coupled_runs()
    k = COUPLED_TRUE["k"]
    fit = sc.fit_coupled(runs, k, grid=sc.primary_grid()[::9])
    assert fit.converged and fit.starts == 500
    for name in ("E", "A", "B", "alpha", "beta"):
        assert fit.params[name] == pytest.approx(COUPLED_TRUE[name], rel=1e-5), name
    want = coupled_loss(sc.MAIN_RUN_N, sc.MAIN_RUN_D)
    assert sc.coupled_predict(fit.theta, k, sc.MAIN_RUN_N, sc.MAIN_RUN_D) == pytest.approx(want, abs=1e-8)
    # The additive form fits the same six points almost as well, so they cannot tell the two forms apart.
    primary = sc.fit_primary(runs, grid=sc.primary_grid()[::9])
    assert primary.converged and primary.objective < 1e-10
    assert sc.primary_predict(primary.theta, sc.MAIN_RUN_N, sc.MAIN_RUN_D) == pytest.approx(want, abs=1e-5)


def test_a_coupled_fit_stopped_at_the_cap_has_not_converged():
    fit = sc.fit_coupled(coupled_runs(), COUPLED_TRUE["k"], grid=sc.primary_grid()[::90], max_iter=1)
    assert not fit.converged and fit.status == "iteration_cap"


def test_the_script_writes_the_coupled_fits_beside_the_primary_as_exploratory(script, committed_env, tmp_path,
                                                                             monkeypatch):
    real, calls = sc.fit_coupled, []

    def counted(runs, k, **kwargs):
        calls.append((len(runs), k))
        return real(runs, k, **kwargs)

    monkeypatch.setattr(script.sc, "fit_coupled", counted)
    paths = write_runs(tmp_path, committed_env)
    out = tmp_path / "results"
    args = ["--results-dir", str(out), "--grid-stride", "30", "--max-iter", "1000", "--name", "t"]
    assert script.main([*map(str, paths), *args]) == 0
    doc = json.loads((out / "scaling-prediction-t.json").read_text(encoding="utf-8"))
    assert validate_results(doc) == []
    block = doc["coupled_exploratory"]
    assert block["exploratory"] is True and block["protocol_amendment"] == 5
    assert [entry["k"] for entry in block["fits"]] == list(sc.COUPLED_K) == doc["settings"]["coupled_k"]
    assert doc["settings"]["coupled_starts"] == doc["settings"]["primary_starts"]
    for entry in block["fits"]:
        assert set(entry) == {"k", "fit", "prediction", "withheld"}  # one fit each, with no refits inside
        fit = entry["fit"]
        assert fit["runs"] == doc["primary"]["runs"] and fit["starts"] == doc["settings"]["primary_starts"]
        theta = [fit["params"][name] for name in sc.PRIMARY_NAMES]
        assert fit["converged"] and entry["withheld"] is None  # every k converges on these losses and settings
        assert entry["prediction"] == sc.coupled_predict(theta, entry["k"], sc.MAIN_RUN_N, sc.MAIN_RUN_D)
    # One coupled fit per k on all six runs, no leave one out refit of the coupled form, and the primary prediction
    # unchanged by it.
    assert calls == [(6, k) for k in sc.COUPLED_K]
    assert len(doc["leave_one_out"]) == 6
    assert doc["prediction"]["loss"] == sc.primary_predict([doc["primary"]["params"][n] for n in sc.PRIMARY_NAMES],
                                                           sc.MAIN_RUN_N, sc.MAIN_RUN_D)


def test_the_script_writes_no_coupled_prediction_from_an_unconverged_or_failed_fit(script, committed_env, tmp_path,
                                                                                   monkeypatch):
    real = sc.fit_coupled

    def capped(runs, k, **kwargs):
        if k == sc.COUPLED_K[0]:
            raise ArithmeticError("no start of the fit reached a finite objective")
        return real(runs, k, grid=kwargs["grid"], max_iter=1)

    monkeypatch.setattr(script.sc, "fit_coupled", capped)
    paths = write_runs(tmp_path, committed_env)
    out = tmp_path / "results"
    args = ["--results-dir", str(out), "--grid-stride", "30", "--max-iter", "1000", "--name", "t"]
    assert script.main([*map(str, paths), *args]) == 0
    doc = json.loads((out / "scaling-prediction-t.json").read_text(encoding="utf-8"))
    failed, *capped_fits = doc["coupled_exploratory"]["fits"]
    assert failed["fit"] is None and failed["prediction"] is None
    assert failed["withheld"] == "no prediction: no start of the fit reached a finite objective"
    for entry in capped_fits:
        assert entry["fit"]["status"] == "iteration_cap" and entry["prediction"] is None
        assert entry["withheld"] == "no prediction: the kept start did not converge (iteration_cap)"
    # The primary prediction is still written, since no hypothesis rests on the coupled fits.
    assert doc["primary"]["converged"] and doc["prediction"]["loss"] > 0


def test_a_coupled_fit_with_a_parameter_past_the_float_range_is_withheld(script, committed_env, tmp_path,
                                                                        monkeypatch):
    def runaway(runs, k, **kwargs):
        return sc.Fit(names=sc.PRIMARY_NAMES, theta=[800.0, 5.0, 0.5, 0.3, 0.3], objective=1.0, gradient_max=0.0,
                      iterations=1, status="gradient", starts=1, starts_converged=1, starts_at_minimum=1,
                      minimum_prediction_spread=0.0, runs=[r.name for r in runs])

    monkeypatch.setattr(script.sc, "fit_coupled", runaway)
    paths = write_runs(tmp_path, committed_env)
    out = tmp_path / "results"
    args = ["--results-dir", str(out), "--grid-stride", "30", "--max-iter", "1000", "--name", "t"]
    assert script.main([*map(str, paths), *args]) == 0
    doc = json.loads((out / "scaling-prediction-t.json").read_text(encoding="utf-8"))
    for entry in doc["coupled_exploratory"]["fits"]:
        assert entry["fit"] is None and entry["prediction"] is None
        assert entry["withheld"] == "no prediction: a parameter of the kept start is outside the float range"
