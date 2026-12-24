"""Run the measurements of the protocol's chapter 9 on saved weights and write results files.

`scores` loads every bfloat16 weight file in a folder, as the segment runner
saves them, computes each head's induction score on the protocol's 200
repeated sequences, and writes `results/induction-scores-<name>.json` with the
score of every head at every step, the summed score and the checkpoint
interval where the summed score rises fastest per step. With `--run-results`
the folder must hold exactly the files the run's results file lists, each
with the recorded SHA-256 and step, and the file also gets the bumps that
amendment 4 of the protocol finds in the run's training loss, with whether
the fastest rise overlaps one.

`patching` loads one weight file of the two layer attention only model,
computes its induction scores, patches each head alone from the clean into
the corrupted run over the protocol's 500 pairs, and writes
`results/patching-<name>.json` with every head's recovery ratio and its 95%
interval, the logit ratio beside it and the H5 decision.

The options that change sequence counts, lengths or token ranges exist for
tests. A results file says whether its settings, and for `patching` its
weights, are the ones the protocol fixes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from slm import induction as ind  # noqa: E402
from slm import lossbump  # noqa: E402
from slm.envrecord import RESULTS_DIR, detect_attention_backend, environment_record, write_results  # noqa: E402
from slm.train import TrainConfig, sha256_file  # noqa: E402

SCORE_DEFAULTS = {"sequences": ind.SCORE_SEQUENCES, "half": ind.HALF, "low": ind.TOKEN_LOW, "high": ind.TOKEN_HIGH}
PATCHING_DEFAULTS = {**SCORE_DEFAULTS, "pairs": ind.PATCHING_PAIRS, "resamples": ind.BOOTSTRAP_RESAMPLES}
MAIN_RUN_CHECKPOINTS = 82
# Chapter 9's model: 1B tokens at 524,288 per step is 1,908 steps, with seed 0.
ATTENTION_ONLY_RUN = {"seed": 0, "total_steps": 1_908, "batch_tokens": 524_288}
SHAPE_KEYS = ("n_layer", "n_head", "n_embd", "block_size", "mlp")


def settings(args, defaults: dict) -> dict:
    chosen = {k: getattr(args, k) for k in defaults}
    return {**chosen, "seeds": ind.protocol_seeds(), "device": str(args.device),
            "settings_follow_protocol": chosen == defaults}


def start_environment(device: str, heads: int, half: int) -> dict:
    """The record at the start, with the attention probe run at the study's own device, shape and dtype."""
    kind = str(device).split(":")[0]
    attention = detect_attention_backend(batch=1, heads=heads, seq_len=2 * half, head_dim=64, dtype=torch.float32,
                                         device=kind, requires_grad=False)
    environment = environment_record(attention=attention)
    if kind == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return environment


def finish_environment(environment: dict, device: str) -> dict:
    """The record with the device this run used and its peak memory read after the work."""
    if str(device).startswith("cuda"):
        environment["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
    else:
        environment["device"], environment["peak_memory_bytes"] = "cpu", None
    return environment


def run_losses(run: dict) -> tuple[list[float], int, int, int]:
    """A run's recorded losses, its warmup and the rule's search window, or a refusal saying what is missing."""
    try:
        config, losses = run["config"], run["train_loss"]
        total, warmup = config["total_steps"], TrainConfig(total_steps=config["total_steps"],
                                                           warmup_frac=config["warmup_frac"]).warmup_steps
    except (KeyError, TypeError) as exc:
        raise SystemExit(f"the run's results file has no training loss and schedule to read bumps from: {exc!r}")
    if len(losses) != total:
        raise SystemExit(f"the run records {len(losses)} losses for {total} steps")
    first, last = lossbump.search_window(total, warmup)
    return losses, warmup, first, last


def loss_bump_report(losses: list[float], warmup: int, first: int, last: int, rise: dict | None) -> dict:
    """The bumps in a run's recorded loss inside the rule's window, and whether the fastest rise overlaps one.

    A checkpoint at step s holds the weights after s updates, and the loss of
    step k is measured on the weights after k - 1, so a bump from step a to
    step b covers the weights after a - 1 to b - 1 updates. The overlap is
    null when there is no rise or the rise lies wholly outside the window,
    where the rule cannot see a bump.
    """
    try:
        bumps = lossbump.loss_bumps(losses, first, last)
    except ValueError as exc:
        raise SystemExit(f"the run's training loss cannot be read for bumps: {exc}") from exc
    overlaps = None
    if rise is not None and rise["to_step"] >= first - 1 and rise["from_step"] <= last - 1:
        overlaps = any(b["from_step"] - 1 <= rise["to_step"] and rise["from_step"] <= b["to_step"] - 1 for b in bumps)
    return {"warmup_steps": warmup, "steps": len(losses), "window": [first, last], "bumps": bumps,
            "fastest_rise_overlaps_bump": overlaps}


def check_against_record(entries: list[dict], doc: dict) -> None:
    want = {w["file"]: w for w in doc["weights"]}
    have = {e["file"]: e for e in entries}
    if set(want) != set(have):
        raise SystemExit(f"the folder and the run's record differ: missing {sorted(set(want) - set(have))}, "
                         f"not recorded {sorted(set(have) - set(want))}")
    wrong = [f for f in have if want[f]["sha256"] != have[f]["sha256"] or want[f]["step"] != have[f]["step"]]
    if wrong:
        raise SystemExit(f"these files do not match the run's record: {sorted(wrong)}")


def run_scores(args) -> Path:
    run = json.loads(Path(args.run_results).read_text(encoding="utf-8")) if args.run_results else None
    # The losses are checked before any checkpoint is scored.
    losses = run_losses(run) if run is not None else None
    paths = sorted(Path(args.weights_dir).glob("step_*.pt"))
    if not paths:
        raise SystemExit(f"no step_*.pt files in {args.weights_dir}")
    first, _, _ = ind.load_weights(paths[0])
    environment = start_environment(args.device, first.config.n_head, args.half)
    idx = ind.repeated_sequences(args.sequences, args.half, low=args.low, high=args.high)
    try:
        entries = ind.score_checkpoints(paths, idx, args.device)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if run is not None:
        check_against_record(entries, run)
    rise = ind.fastest_rise([e["step"] for e in entries], [e["summed"] for e in entries])
    bumps = loss_bump_report(*losses, rise) if losses is not None else None
    chosen = settings(args, SCORE_DEFAULTS)
    payload = {
        "kind": "induction_scores",
        "settings": chosen,
        "run_results": Path(args.run_results).name if args.run_results else None,
        "checked_against_run": args.run_results is not None,
        "main_run_schedule": len(entries) == MAIN_RUN_CHECKPOINTS,
        "checkpoints": entries,
        "fastest_rise": rise,
        "loss_bump": bumps,
    }
    environment = finish_environment(environment, args.device)
    return write_results(f"induction-scores-{args.name}", payload, environment=environment,
                         results_dir=args.results_dir)


def weights_follow_protocol(config: dict, run_settings: dict, step: int) -> bool:
    """True for the final weights of chapter 9's model: its shape, seed 0, 1,908 steps of 524,288 tokens."""
    return (config == {k: getattr(ind.ATTENTION_ONLY, k) for k in SHAPE_KEYS}
            and run_settings == ATTENTION_ONLY_RUN and step == run_settings["total_steps"])


def run_patching(args) -> Path:
    model, step, train = ind.load_weights(args.weights, args.device)
    if model.config.n_layer < 2:
        raise SystemExit("H5 reads the second layer, and this model has one")
    environment = start_environment(args.device, model.config.n_head, args.half)
    idx = ind.repeated_sequences(args.sequences, args.half, low=args.low, high=args.high)
    scores = ind.induction_scores(model, idx)
    clean, corrupted = ind.patching_pairs(args.pairs, args.half, low=args.low, high=args.high)
    run = ind.patch_heads(model, clean, corrupted, half=args.half)
    try:
        result = ind.h5_decision(scores, run, resamples=args.resamples)
        report = ind.patching_report(run, scores, result, resamples=args.resamples)
    except ValueError as exc:
        raise SystemExit(f"no ratio can be formed: {exc}. Mean clean {float(run.clean_logprob.mean()):.4f}, "
                         f"mean corrupted {float(run.corrupted_logprob.mean()):.4f}")
    config = {k: getattr(model.config, k) for k in SHAPE_KEYS}
    run_settings = {k: train[k] for k in ATTENTION_ONLY_RUN}
    weights_ok = weights_follow_protocol(config, run_settings, step)
    chosen = settings(args, PATCHING_DEFAULTS)
    payload = {
        "kind": "activation_patching",
        "settings": chosen,
        "weights": {"file": Path(args.weights).name, "sha256": sha256_file(Path(args.weights)), "step": step},
        "config": config,
        "training": run_settings,
        "weights_follow_protocol": weights_ok,
        "follows_protocol": weights_ok and chosen["settings_follow_protocol"],
        **report,
    }
    environment = finish_environment(environment, args.device)
    return write_results(f"patching-{args.name}", payload, environment=environment, results_dir=args.results_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("scores", "patching"):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True, help="the results file is named after this")
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
        for key, value in (SCORE_DEFAULTS if name == "scores" else PATCHING_DEFAULTS).items():
            p.add_argument(f"--{key}", type=int, default=value)
        if name == "scores":
            p.add_argument("--weights-dir", type=Path, required=True)
            p.add_argument("--run-results", type=Path, help="the training run's results file, to check the files")
        else:
            p.add_argument("--weights", type=Path, required=True)
    args = ap.parse_args(argv)
    path = run_scores(args) if args.command == "scores" else run_patching(args)
    print(f"results written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
