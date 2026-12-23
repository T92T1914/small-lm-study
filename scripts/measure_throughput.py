"""Measure training throughput at each sweep size and set it against the committed predictions.

For each size the script builds the model as the training script does,
compiled and with the vocabulary padded to 50,304, and trains from seed 0 on
the first shards. The first step and the 10 after it are excluded, as chapter
1 of PROTOCOL.md says, and later steps are timed with CUDA events until the
95% interval half width is within 5% of the mean, between 50 and 500 steps.
Short window throughput is the batch over the mean step time.

The parts that end to end throughput adds are measured once each: the
compile and the excluded steps, one validation pass over 10,485,760 tokens
and one checkpoint save. End to end throughput is then derived for a
segment of 110 minutes with validation every 250 steps, the same accounting
as docs/performance-model.md, so the two can be compared directly. The
tokens of the excluded steps count, since a real segment trains on them.

A prediction misses by the gap between it and the measurement as a share
of the measurement, as chapter 1 of PROTOCOL.md words it, and a miss over
25% is marked. Model FLOPs utilization is reported against the ceiling of
the newest GEMM benchmark results file, which must exist, and beside the
rated 165.2 TFLOPS. Each size runs after the compiler's caches are reset.

The script takes the machine's lock and frees it, refuses to start when the
machine is not free, and writes results/throughput-<date>.json, stopping
before any work if that file exists.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slm.envrecord import RESULTS_DIR, environment_record, write_results  # noqa: E402
from slm.flops import flops_per_token, six_n  # noqa: E402
from slm.machine import append_lock, heavy_job_blocker  # noqa: E402
from slm.model import GPTConfig  # noqa: E402
from slm.perfmodel import CEILING_TFLOPS, SWEEP, predict  # noqa: E402
from slm.timing import MAX_SAMPLES, MIN_SAMPLES, REL_HALF_WIDTH, half_width  # noqa: E402
from slm.train import TrainConfig, Trainer, validation_loss  # noqa: E402

PADDED_VOCAB = 50_304
EXCLUDED_STEPS = 11  # the first compiled step and the 10 after it
VALIDATION_TOKENS = 10_485_760
SEGMENT_SECONDS = 110 * 60
VALIDATION_EVERY = 250
MISS = 0.25


def end_to_end(step_seconds: float, batch_tokens: int, startup: float, validation: float, checkpoint: float,
               startup_steps: int = 0) -> float:
    """Tokens per second over a segment of SEGMENT_SECONDS with these overheads, as the performance model counts them.

    `startup` is the wall time of the compile and the first `startup_steps`
    steps, whose tokens count toward the segment.
    """
    validation_per_step = validation / VALIDATION_EVERY
    steps = startup_steps + (SEGMENT_SECONDS - startup - checkpoint) / (step_seconds + validation_per_step)
    return steps * batch_tokens / SEGMENT_SECONDS


def miss(measured: float, predicted: float) -> dict[str, float | bool]:
    """The prediction against the measurement, with the gap as a share of the measurement."""
    gap = abs(predicted - measured) / measured
    return {"measured": measured, "predicted": predicted, "ratio": measured / predicted,
            "miss_share_of_measured": gap, "over_25_percent": gap > MISS}


def measured_ceiling(results_dir: Path = RESULTS_DIR) -> tuple[str, float]:
    """The newest GEMM benchmark results file and its ceiling in TFLOPS."""
    files = sorted(Path(results_dir).glob("gemm-*.json"))
    if not files:
        raise SystemExit("no results/gemm-*.json, so run scripts/gemm_bench.py first")
    doc = json.loads(files[-1].read_text(encoding="utf-8"))
    return files[-1].name, float(doc["ceiling_tflops"])


def measure_size(name: str, shards: list[Path], val_shard: Path, checkpoint_dir: Path, ceiling_tflops: float) -> dict:
    stated = SWEEP[name]
    model_cfg = GPTConfig(n_layer=stated.n_layer, n_head=stated.n_head, n_embd=stated.n_embd, vocab_size=PADDED_VOCAB)
    cfg = TrainConfig(model=model_cfg, total_steps=EXCLUDED_STEPS + MAX_SAMPLES, seed=0, compile=True)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    trainer = Trainer(cfg, shards, device="cuda")
    for _ in range(EXCLUDED_STEPS):
        trainer.train_step()
    torch.cuda.synchronize()
    startup = time.perf_counter() - begin

    samples: list[float] = []
    while len(samples) < MAX_SAMPLES:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        trainer.train_step()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / 1000.0)
        if len(samples) >= MIN_SAMPLES and half_width(samples) <= REL_HALF_WIDTH * statistics.fmean(samples):
            break
    step = statistics.fmean(samples)
    training_peak = torch.cuda.max_memory_allocated()

    # Validation runs on the model without the compiler, as the timing records.
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    val = validation_loss(trainer.model, val_shard, VALIDATION_TOKENS, cfg.micro_batch, "cuda")
    torch.cuda.synchronize()
    validation = time.perf_counter() - t0
    t0 = time.perf_counter()
    trainer.save(checkpoint_dir / f"{name}.pt")
    checkpoint = time.perf_counter() - t0

    predicted = predict(name, stated)
    short = cfg.batch_tokens / step
    e2e = end_to_end(step, cfg.batch_tokens, startup, validation, checkpoint, EXCLUDED_STEPS)
    fpt = flops_per_token(stated)
    return {
        "steps_timed": len(samples), "converged": half_width(samples) <= REL_HALF_WIDTH * step,
        "step_seconds": step, "step_half_width": half_width(samples), "step_samples": samples,
        "startup_seconds": startup, "validation_seconds": validation, "validation_compiled": False,
        "checkpoint_seconds": checkpoint,
        "validation_loss_after_steps": val, "steps_trained": trainer.step, "last_train_loss": trainer.losses[-1],
        "flops_per_token": fpt, "six_n": six_n(stated),
        "short_window_tokens_per_second": miss(short, predicted.tokens_per_second),
        "end_to_end_tokens_per_second": miss(e2e, predicted.end_to_end_tokens_per_second),
        "mfu_rated": short * fpt / 165.2e12, "mfu_measured_ceiling": short * fpt / (ceiling_tflops * 1e12),
        "mfu_predicted_ceiling": short * fpt / (CEILING_TFLOPS * 1e12),
        "training_peak_memory_bytes": training_peak, "peak_memory_bytes": torch.cuda.max_memory_allocated(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="the FineWeb folder with train and val shards")
    ap.add_argument("--sizes", nargs="+", default=list(SWEEP), choices=list(SWEEP))
    ap.add_argument("--lock-file", type=Path)
    ap.add_argument("--job-name", default="small-lm-study")
    ap.add_argument("--defer-to", action="append", default=[])
    ap.add_argument("--idle-minutes", type=float, default=0.0)
    ap.add_argument("--block-process", action="append", default=[])
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA device")
    name = f"throughput-{date.today().isoformat()}"
    if (RESULTS_DIR / f"{name}.json").exists():
        raise SystemExit(f"results/{name}.json exists and is never overwritten")
    shards = sorted(args.data.glob("*_train_*.bin"))[:3]  # 511 steps of 524,288 tokens need about 268M tokens
    val_shard = next(iter(sorted(args.data.glob("*_val_*.bin"))), None)
    if len(shards) < 3 or val_shard is None:
        raise SystemExit(f"{args.data} needs three training shards and a validation shard")
    gemm_file, ceiling = measured_ceiling()
    blocker = heavy_job_blocker(args.lock_file, args.job_name, args.defer_to, args.idle_minutes, args.block_process)
    if blocker:
        print(f"not started: {blocker}")
        return 4
    environment = environment_record()
    if args.lock_file:
        append_lock(args.lock_file, "busy", args.job_name, f"throughput measurement of {' '.join(args.sizes)}")
    try:
        sizes = {}
        with tempfile.TemporaryDirectory() as tmp:
            for size in args.sizes:
                gc.collect()
                torch._dynamo.reset()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                sizes[size] = measure_size(size, shards, val_shard, Path(tmp), ceiling)
                r = sizes[size]["short_window_tokens_per_second"]
                print(f"{size}: {r['measured']:,.0f} tokens/s against {r['predicted']:,.0f} predicted", flush=True)
                torch.cuda.empty_cache()
    finally:
        if args.lock_file:
            append_lock(args.lock_file, "free", args.job_name, "throughput measurement done")
    environment["peak_memory_bytes"] = max(s["peak_memory_bytes"] for s in sizes.values())
    payload = {"kind": "throughput_measurement", "micro_batch": 16, "batch_tokens": 524_288,
               "excluded_steps": EXCLUDED_STEPS, "segment_seconds": SEGMENT_SECONDS,
               "gemm_results": gemm_file, "ceiling_tflops": ceiling, "miss_threshold": MISS, "sizes": sizes}
    path = write_results(name, payload, environment=environment)
    print(f"written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
