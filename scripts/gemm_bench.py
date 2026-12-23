"""Measure the card's bfloat16 matrix multiply throughput.

Two sets of shapes are timed. The ceiling set is square products of side
4096, 8192 and 16384, and the highest of their throughputs is the measured
GEMM ceiling against which model FLOPs utilization is reported. The model
set is every matrix product of one training step of a sweep model at 16
sequences of 1024 tokens: the forward product and the two backward products
of each linear layer and of the output head at the padded vocabulary.

Each shape is timed under the rules of PROTOCOL.md's performance chapter:
CUDA events after a synchronize, 10 warmup calls, then samples until the 95%
interval half width is within 5% of the mean, between 50 and 500 samples.
Each sample covers enough back to back calls to last about 2 ms, and the
calls rotate through copies of the inputs that together exceed twice the
card's 72 MB L2 cache, so no product reads inputs the previous one left in
cache. The results file goes to results/gemm-<date>.json and is never
overwritten, and the script stops before timing if that file exists.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slm.envrecord import environment_record, write_results  # noqa: E402
from slm.flops import RTX_4090_BF16_TFLOPS  # noqa: E402
from slm.machine import append_lock, heavy_job_blocker  # noqa: E402
from slm.envrecord import RESULTS_DIR  # noqa: E402
from slm.timing import cuda_timer, repeats_for, sample_until_stable  # noqa: E402

PADDED_VOCAB = 50_304
WARMUP = 10
L2_BYTES = 72 * 2**20
MAX_COPIES = 64
SIZES = {"S1": 384, "S2": 512, "S3": 640, "S4": 768}
LAYERS = {"S1": 6, "S2": 8, "S3": 10, "S4": 12}


def model_shapes(d: int, rows: int) -> dict[str, tuple[int, int, int]]:
    """(m, k, n) of every distinct product in one step, for an m by k times k by n product."""
    shapes = {}
    for name, (k, n) in {"attn_in": (d, 3 * d), "attn_out": (d, d), "mlp_in": (d, 4 * d),
                         "mlp_out": (4 * d, d), "head": (d, PADDED_VOCAB)}.items():
        shapes[f"{name}.forward"] = (rows, k, n)          # X W
        shapes[f"{name}.grad_input"] = (rows, n, k)       # dY W^T
        shapes[f"{name}.grad_weight"] = (k, rows, n)      # X^T dY
    return shapes


def copies_needed(m: int, k: int, n: int) -> int:
    """Input pairs whose total size is at least twice the L2 cache."""
    pair = 2 * (m * k + k * n)
    return min(MAX_COPIES, max(1, -(-2 * L2_BYTES // pair)))


def time_shape(m: int, k: int, n: int) -> dict[str, float | int | bool]:
    copies = copies_needed(m, k, n)
    pairs = [(torch.randn(m, k, device="cuda", dtype=torch.bfloat16),
              torch.randn(k, n, device="cuda", dtype=torch.bfloat16)) for _ in range(copies)]
    turn = [0]

    def product():
        a, b = pairs[turn[0] % copies]
        turn[0] += 1
        return a @ b

    for _ in range(WARMUP):
        product()
    repeat = repeats_for(product)
    t = sample_until_stable(cuda_timer(product, repeat=repeat))
    del pairs
    torch.cuda.empty_cache()
    return {"m": m, "k": k, "n": n, "seconds": t.mean, "half_width": t.half_width, "samples": t.samples,
            "repeat": repeat, "input_copies": copies, "converged": t.converged,
            "tflops": 2 * m * k * n / t.mean / 1e12}


def layer_share(shapes: dict[str, dict], n_layer: int, ceiling: float) -> float:
    """Summed FLOPs over summed time of one step's 12 layer products, as a share of the ceiling.

    Every layer has the same products, so weighting by the number of layers
    cancels, and the head is left out because it has its own prediction.
    """
    layer = {k: v for k, v in shapes.items() if not k.startswith("head")}
    flops = sum(2 * v["m"] * v["k"] * v["n"] for v in layer.values()) * n_layer
    seconds = sum(v["seconds"] for v in layer.values()) * n_layer
    return flops / seconds / 1e12 / ceiling


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=16 * 1024, help="tokens per micro batch")
    ap.add_argument("--lock-file", type=Path)
    ap.add_argument("--job-name", default="small-lm-study")
    ap.add_argument("--defer-to", action="append", default=[])
    ap.add_argument("--idle-minutes", type=float, default=0.0)
    ap.add_argument("--block-process", action="append", default=[])
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA device")
    name = f"gemm-{date.today().isoformat()}"
    if (RESULTS_DIR / f"{name}.json").exists():
        raise SystemExit(f"results/{name}.json exists and is never overwritten")
    blocker = heavy_job_blocker(args.lock_file, args.job_name, args.defer_to, args.idle_minutes, args.block_process)
    if blocker:
        print(f"not started: {blocker}")
        return 4
    environment = environment_record()
    torch.cuda.reset_peak_memory_stats()
    if args.lock_file:
        append_lock(args.lock_file, "busy", args.job_name, "GEMM microbenchmark")
    try:
        ceiling = {f"square_{s}": time_shape(s, s, s) for s in (4096, 8192, 16384)}
        model = {size: {shape_name: time_shape(*shape) for shape_name, shape in model_shapes(d, args.rows).items()}
                 for size, d in SIZES.items()}
    finally:
        if args.lock_file:
            append_lock(args.lock_file, "free", args.job_name, "GEMM microbenchmark done")
    environment["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    best = max(v["tflops"] for v in ceiling.values())
    shares = {size: layer_share(model[size], cfg_layers, best) for size, cfg_layers in LAYERS.items()}
    head_shares = {size: sum(2 * v["m"] * v["k"] * v["n"] for k, v in model[size].items() if k.startswith("head"))
                   / sum(v["seconds"] for k, v in model[size].items() if k.startswith("head")) / 1e12 / best
                   for size in SIZES}
    payload = {"kind": "gemm_benchmark", "rows": args.rows, "rated_tflops": RTX_4090_BF16_TFLOPS,
               "allow_bf16_reduced_precision_reduction":
                   torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
               "ceiling_tflops": best, "layer_share": shares, "head_share": head_shares,
               "ceiling": ceiling, "model": model}
    path = write_results(name, payload, environment=environment)
    print(f"ceiling {best:.1f} TFLOPS, written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
