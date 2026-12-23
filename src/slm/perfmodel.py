"""Throughput predictions for training on the RTX 4090, written before any timing.

The model adds up four kinds of work per training token and divides each by
the rate it is assumed to run at:

1. Matrix products of the linear layers and the output head, 6 FLOPs per
   weight per token, the head at the padded vocabulary of 50,304.
2. Causal attention through the flash kernel, which skips the masked half
   of the score matrix and in the backward pass recomputes the score product
   and does four more, so it does 3.5 times the 2 T d forward FLOPs per
   token per layer.
3. Memory bound work: LayerNorm, GELU, residual adds and their gradients in
   each layer, and the logits, the loss and its gradient at the head, as
   bytes moved per token at an assumed share of the card's bandwidth.
4. Gradient accumulation and the AdamW update, as bytes moved per step.

Every rate is an assumption stated here, before any measurement, and the
GEMM rates are fractions of a predicted GEMM ceiling. docs/performance-model.md
gives the table this module produces and the reasoning for each constant.
"""

from __future__ import annotations

from dataclasses import dataclass

from slm.flops import RTX_4090_BF16_TFLOPS, flops_per_token
from slm.model import GPTConfig

PADDED_VOCAB = 50_304
MICRO_BATCH = 16  # sequences of 1024 tokens per forward and backward pass
BATCH_TOKENS = 524_288
BANDWIDTH_GBPS = 1008.0  # RTX 4090 rated memory bandwidth

# Predictions of the GEMM microbenchmark.
CEILING_TFLOPS = 150.0  # best square bfloat16 product, about 91% of the 165.2 rating
GEMM_SHARE = {384: 0.60, 512: 0.68, 640: 0.72, 768: 0.76}  # layer products, share of the ceiling, by width
HEAD_SHARE = 0.85  # output head products, share of the ceiling

# Assumptions for the rest of the step.
ATTENTION_TFLOPS = 66.0  # flash attention, head size 64, forward and backward together
ATTENTION_WORK = 3.5  # forward 2 products, backward recomputes the score product and adds 4
BYTES_PER_LAYER_WIDTH = 150  # memory bound bytes per token per layer, in units of the width
BYTES_PER_LOGIT = 28  # memory bound bytes per token per vocabulary entry at the head
BANDWIDTH_SHARE = 0.80  # achieved share of the rated bandwidth in memory bound kernels
OPTIMIZER_BYTES_PER_PARAM = 28  # AdamW in float32: parameter, gradient, two moments
ACCUMULATE_BYTES_PER_PARAM = 12  # read and write of the float32 gradient each micro batch

# End to end, against the short window.
EVAL_SHARE = 0.027  # 10,485,760 validation tokens forward only every 250 steps
CHECKPOINT_SHARE = 0.002
RESTART_SHARE = 0.0125  # about 90 seconds of start and compile per segment of two hours


@dataclass(frozen=True)
class Prediction:
    name: str
    layer_gemm_us: float
    head_gemm_us: float
    attention_us: float
    memory_us: float
    optimizer_us: float
    tokens_per_second: float
    mfu_rated: float
    mfu_ceiling: float
    end_to_end_tokens_per_second: float

    @property
    def total_us(self) -> float:
        return self.layer_gemm_us + self.head_gemm_us + self.attention_us + self.memory_us + self.optimizer_us


def parameters(cfg: GPTConfig) -> int:
    """All parameters at the stated vocabulary, biases included, as the sweep table counts them."""
    if not cfg.mlp:
        raise ValueError("the performance model covers models with an MLP only")
    d, L = cfg.n_embd, cfg.n_layer
    per_layer = 12 * d * d + 13 * d  # four weight matrices, their biases, two LayerNorms
    return cfg.vocab_size * d + cfg.block_size * d + L * per_layer + 2 * d


def predict(name: str, cfg: GPTConfig) -> Prediction:
    if not cfg.mlp:
        raise ValueError("the performance model covers models with an MLP only")
    d, L, T = cfg.n_embd, cfg.n_layer, cfg.block_size
    us = 1e6
    layer_flops = 6 * 12 * d * d * L
    head_flops = 6 * d * PADDED_VOCAB
    layer_gemm = layer_flops / (GEMM_SHARE[d] * CEILING_TFLOPS * 1e12) * us
    head_gemm = head_flops / (HEAD_SHARE * CEILING_TFLOPS * 1e12) * us
    attention = ATTENTION_WORK * 2 * T * d * L / (ATTENTION_TFLOPS * 1e12) * us
    bandwidth = BANDWIDTH_SHARE * BANDWIDTH_GBPS * 1e9
    memory = (BYTES_PER_LAYER_WIDTH * d * L + BYTES_PER_LOGIT * PADDED_VOCAB) / bandwidth * us
    n = parameters(cfg)
    micro_batches = BATCH_TOKENS // (MICRO_BATCH * T)
    step_bytes = n * (OPTIMIZER_BYTES_PER_PARAM + micro_batches * ACCUMULATE_BYTES_PER_PARAM)
    optimizer = step_bytes / bandwidth / BATCH_TOKENS * us
    total = layer_gemm + head_gemm + attention + memory + optimizer
    tps = us / total
    fpt = flops_per_token(cfg)
    end_to_end = tps * (1 - EVAL_SHARE - CHECKPOINT_SHARE - RESTART_SHARE)
    return Prediction(name, layer_gemm, head_gemm, attention, memory, optimizer, tps,
                      tps * fpt / (RTX_4090_BF16_TFLOPS * 1e12), tps * fpt / (CEILING_TFLOPS * 1e12), end_to_end)


SWEEP = {
    "S1": GPTConfig(n_layer=6, n_head=6, n_embd=384),
    "S2": GPTConfig(n_layer=8, n_head=8, n_embd=512),
    "S3": GPTConfig(n_layer=10, n_head=10, n_embd=640),
    "S4": GPTConfig(n_layer=12, n_head=12, n_embd=768),
}


def predictions() -> list[Prediction]:
    return [predict(name, cfg) for name, cfg in SWEEP.items()]
