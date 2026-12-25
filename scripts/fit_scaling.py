"""Fit chapter 2's scaling laws to the sweep and write the main run prediction as a results file.

Give it the training results files of the six sweep runs and of the two
extra seeds of chapter 3, in any order:

    python scripts/fit_scaling.py results/sweep-*.json results/seed-S2-*.json

Each file is identified by its model shape, steps and seed. The script
refuses to fit unless it has all six sweep runs at seed 0 and S2 at 1,964
steps with seeds 1 and 2, each trained on FineWeb with the protocol's batch,
each run on the card, passing the results schema, naming the protocol
committed at its own revision, recording the platform the protocol fixes and
coming from a clean checkout. It then fits L(N, D) on the six runs, refits with each run left
out, takes the seed standard deviation from the three S2 seeds, fits L(C)
on the four runs at 20 tokens per parameter, and writes
`results/scaling-prediction-<name>.json`. It refuses to write when the kept
start of any fit has not converged.

Beside the primary fit the file holds amendment 5's exploratory coupled fit
at each fixed k, on all six runs with the primary fit's grid and stopping
rules and no leave one out refits. A coupled fit whose kept start has not
converged, that reaches no finite objective or whose parameters fall outside
the float range is recorded with no prediction and the reason, and does not
stop the file from being written, since no hypothesis rests on it.

`--grid-stride` keeps one start in every k of each grid and `--max-iter`
lowers the cap on passes for each start. Both exist for tests. A results file says
whether its settings are the ones the protocol fixes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from slm import scaling as sc  # noqa: E402
from slm.envrecord import RESULTS_DIR, detect_attention_backend, environment_record, validate_results, write_results  # noqa: E402
from slm.model import GPTConfig  # noqa: E402
from slm.perfmodel import parameters  # noqa: E402
from slm.protocol import platform_errors, protocol_errors  # noqa: E402

STATED_VOCAB = 50_257
SHAPES = {
    "S1": {"n_layer": 6, "n_head": 6, "n_embd": 384},
    "S2": {"n_layer": 8, "n_head": 8, "n_embd": 512},
    "S3": {"n_layer": 10, "n_head": 10, "n_embd": 640},
    "S4": {"n_layer": 12, "n_head": 12, "n_embd": 768},
}
CONTEXT = 1024
FINEWEB_PREFIX = "fineweb_train_"


class Refused(SystemExit):
    """The inputs cannot give the protocol's fit. The message says why."""


def size_of(model: dict) -> str | None:
    for size, shape in SHAPES.items():
        if all(model.get(k) == v for k, v in shape.items()) and model.get("block_size") == CONTEXT \
                and model.get("mlp", True) is True:
            return size
    return None


def stated_parameters(size: str) -> int:
    return parameters(GPTConfig(**SHAPES[size], block_size=CONTEXT, vocab_size=STATED_VOCAB))


def read_run(path: Path) -> dict:
    """One training results file, checked, as (size, steps, seed, n, d, loss) with its provenance."""
    raw = Path(path).read_bytes()
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise Refused(f"{path}: not JSON ({exc})") from exc
    errors = validate_results(doc) or protocol_errors(doc) or platform_errors(doc)
    if errors:
        raise Refused(f"{path}: " + "; ".join(errors))
    if doc.get("kind") != "training_run":
        raise Refused(f"{path}: not a training run results file")
    env = doc["environment"]
    if env["device"] != "cuda":
        raise Refused(f"{path}: the run did not train on the card, so the protocol's platform rule cannot apply to it")
    if env["revision_dirty"]:
        raise Refused(f"{path}: the run started from a checkout whose tracked files differed from {env['revision'][:12]}")
    cfg = doc["config"]
    size = size_of(cfg.get("model") or {})
    if size is None:
        raise Refused(f"{path}: the model shape is not one of the sweep sizes")
    if cfg.get("batch_tokens") != sc.BATCH_TOKENS:
        raise Refused(f"{path}: the batch is {cfg.get('batch_tokens')} tokens, not {sc.BATCH_TOKENS}")
    steps = cfg.get("total_steps")
    if doc.get("steps") != steps or doc.get("tokens") != steps * sc.BATCH_TOKENS:
        raise Refused(f"{path}: the run stopped before its last step")
    shards = [s[0] for s in doc.get("shards") or []]
    if not shards or not all(str(s).startswith(FINEWEB_PREFIX) for s in shards):
        raise Refused(f"{path}: the run did not train on FineWeb shards alone")
    final = doc.get("final_validation") or {}
    loss = final.get("loss")
    if not isinstance(loss, (int, float)) or isinstance(loss, bool) or not math.isfinite(loss) or not loss > 0:
        raise Refused(f"{path}: no final validation loss")
    return {
        "file": Path(path).name, "sha256": hashlib.sha256(raw).hexdigest(), "revision": env["revision"],
        "protocol_sha256": env["protocol_sha256"], "size": size, "steps": steps, "seed": cfg.get("seed"),
        "n": stated_parameters(size), "d": steps * sc.BATCH_TOKENS, "loss": float(loss),
        "validation_tokens": final.get("tokens"),
    }


def sort_runs(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """The six sweep runs in the protocol's order and the three S2 seed runs, or a refusal saying what is missing."""
    by_key: dict[tuple[str, int, int], dict] = {}
    for r in records:
        key = (r["size"], r["steps"], r["seed"])
        if key in by_key:
            raise Refused(f"two files give {key[0]} at {key[1]} steps with seed {key[2]}: {by_key[key]['file']}, {r['file']}")
        by_key[key] = r
    sweep_keys = [(size, steps, 0) for size, _, steps in sc.SWEEP]
    seed_keys = [(*sc.SEED_RUN, seed) for seed in (0, 1, 2)]
    unknown = sorted(set(by_key) - set(sweep_keys) - set(seed_keys))
    if unknown:
        raise Refused(f"these runs are not part of chapter 2 or 3: {unknown}")
    missing = [k for k in sweep_keys if k not in by_key]
    if missing:
        found = len(sweep_keys) - len(missing)
        raise Refused(f"the fit needs the six sweep runs and found {found}, missing "
                      + ", ".join(f"{s} at {n} steps" for s, n, _ in missing))
    missing_seeds = [k for k in seed_keys if k not in by_key]
    if missing_seeds:
        raise Refused("the interval needs S2 at 1964 steps with seeds 0, 1 and 2, missing seeds "
                      + ", ".join(str(k[2]) for k in missing_seeds))
    return [by_key[k] for k in sweep_keys], [by_key[k] for k in seed_keys]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help="training results files of the sweep and the seed runs")
    ap.add_argument("--name", default="main-run", help="results file name after scaling-prediction-")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--grid-stride", type=int, default=1, help="keep one start in every k of each grid, for tests")
    ap.add_argument("--max-iter", type=int, default=sc.MAX_ITER, help="steps allowed to each start, for tests")
    args = ap.parse_args(argv)
    if args.grid_stride < 1 or args.max_iter < 1:
        raise Refused("--grid-stride and --max-iter must be at least 1")

    attention = detect_attention_backend(device="cpu", dtype=torch.float32, seq_len=64,
                                         requires_grad=False)
    environment = environment_record(attention=attention)
    environment["device"], environment["peak_memory_bytes"] = "cpu", None

    sweep, seeds = sort_runs([read_run(p) for p in args.runs])
    runs = [sc.Run(f"{r['size']}-{r['steps']}", r["n"], r["d"], r["loss"]) for r in sweep]
    primary_grid = sc.primary_grid()[::args.grid_stride]
    compute_grid = sc.compute_grid()[::args.grid_stride]

    compute_set = [run for run, r in zip(runs, sweep) if (r["size"], r["steps"]) in set(sc.COMPUTE_RUNS)]
    main_c = 6.0 * sc.MAIN_RUN_N * sc.MAIN_RUN_D
    try:
        primary = sc.fit_primary(runs, grid=primary_grid, max_iter=args.max_iter)
        loo = sc.leave_one_out(runs, fitter=lambda rs: sc.fit_primary(rs, grid=primary_grid, max_iter=args.max_iter))
        secondary = sc.fit_compute(compute_set, grid=compute_grid, max_iter=args.max_iter)
    except ArithmeticError as exc:
        raise Refused(f"no prediction is written: {exc}") from exc
    point = sc.primary_predict(primary.theta, sc.MAIN_RUN_N, sc.MAIN_RUN_D)
    sd = sc.seed_sd([r["loss"] for r in seeds])
    low, high = sc.prediction_interval([p for _, _, p in loo], sd)

    fits = [("primary", primary), ("secondary", secondary)] + [(f"leave out {name}", f) for name, f, _ in loo]
    unconverged = [f"{label} ({fit.status})" for label, fit in fits if not fit.converged]
    if unconverged:
        raise Refused("the kept start of these fits did not converge, so no prediction is written: "
                      + ", ".join(unconverged))

    coupled = []
    for k in sc.COUPLED_K:
        entry = {"k": k, "fit": None, "prediction": None, "withheld": None}
        try:
            fit = sc.fit_coupled(runs, k, grid=primary_grid, max_iter=args.max_iter)
        except ArithmeticError as exc:
            entry["withheld"] = f"no prediction: {exc}"
        else:
            if not all(math.isfinite(v) for v in fit.params.values()):
                # A results file holds no infinities, so the kept start cannot be written out.
                entry["withheld"] = "no prediction: a parameter of the kept start is outside the float range"
                coupled.append(entry)
                continue
            entry["fit"] = fit.to_dict()
            if fit.converged:
                entry["prediction"] = sc.coupled_predict(fit.theta, k, sc.MAIN_RUN_N, sc.MAIN_RUN_D)
            else:
                entry["withheld"] = f"no prediction: the kept start did not converge ({fit.status})"
        coupled.append(entry)

    payload = {
        "kind": "scaling_prediction",
        "protocol_chapter": 2,
        "settings": {
            "huber_delta": sc.HUBER_DELTA, "grid_stride": args.grid_stride,
            "primary_starts": len(primary_grid), "secondary_starts": len(compute_grid),
            "gtol": sc.GTOL, "stall_iters": sc.STALL_ITERS, "stall_rtol": sc.STALL_RTOL,
            "max_iter": args.max_iter, "memory": sc.MEMORY, "armijo_c1": sc.ARMIJO_C1,
            "max_halvings": sc.MAX_HALVINGS, "curvature_tolerance": sc.CURVATURE_TOL, "seed_z": sc.SEED_Z,
            "coupled_k": list(sc.COUPLED_K), "coupled_starts": len(primary_grid),
            "settings_follow_protocol": args.grid_stride == 1 and args.max_iter == sc.MAX_ITER,
        },
        "sweep_runs": sweep,
        "seed_runs": seeds,
        "primary": primary.to_dict(),
        "leave_one_out": [{"left_out": name, "prediction": p, "fit": f.to_dict()} for name, f, p in loo],
        "secondary": {**secondary.to_dict(), "c": main_c,
                      "prediction": sc.compute_predict(secondary.theta, main_c)},
        "prediction": {
            "n": sc.MAIN_RUN_N, "d": sc.MAIN_RUN_D, "steps": sc.MAIN_RUN_STEPS,
            "loss": point, "seed_sd": sd,
            "leave_one_out_low": min(p for _, _, p in loo), "leave_one_out_high": max(p for _, _, p in loo),
            "interval_95": [low, high],
        },
        "coupled_exploratory": {
            "exploratory": True,
            "form": "L = E + (A / N^alpha + B / D^beta)^k at a fixed k",
            "protocol_amendment": 5,
            "note": "no hypothesis, decision or README claim rests on these fits",
            "fits": coupled,
        },
    }
    path = write_results(f"scaling-prediction-{args.name}", payload, environment=environment,
                         results_dir=args.results_dir)
    print(f"predicted main run loss {point:.4f}, 95% interval {low:.4f} to {high:.4f}, written to {path}")
    for entry in coupled:
        shown = f"{entry['prediction']:.4f}" if entry["prediction"] is not None else entry["withheld"]
        print(f"exploratory coupled fit at k = {entry['k']}: {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
