"""Training FLOPs per token, as PROTOCOL.md's performance chapter defines them.

FLOPs per token for one forward and backward pass are 6N + 12 L d T, after
the count of PaLM (Chowdhery and colleagues 2022, appendix B). N counts every parameter except the biases of
linear layers: both embeddings and the LayerNorm parameters are included, and
the output head shares its weights with the token embedding, so it counts
once. 6N covers the multiply and add of every weight in the forward pass and
twice that in the backward pass. 12 L d T covers the attention score and
value products, which have no weights: 2 matrix products of T by d per
token per layer, times 2 for multiply and add, times 3 for forward and
backward.
"""

from __future__ import annotations

from slm.model import GPTConfig

RTX_4090_BF16_TFLOPS = 165.2  # dense BF16 tensor throughput with FP32 accumulate


def non_bias_parameters(cfg: GPTConfig) -> int:
    """N: every parameter of the model except the biases of linear layers."""
    d, L = cfg.n_embd, cfg.n_layer
    embeddings = cfg.vocab_size * d + cfg.block_size * d
    per_layer_weights = d * 3 * d + d * d  # attention in and out
    per_layer_norms = 2 * d
    if cfg.mlp:
        per_layer_weights += d * 4 * d + 4 * d * d  # MLP in and out
        per_layer_norms += 2 * d
    final_norm = 2 * d
    return embeddings + L * (per_layer_weights + per_layer_norms) + final_norm


def flops_per_token(cfg: GPTConfig, context: int | None = None) -> int:
    """Forward and backward FLOPs per token at the given context length."""
    T = cfg.block_size if context is None else context
    return 6 * non_bias_parameters(cfg) + 12 * cfg.n_layer * cfg.n_embd * T


def mfu(tokens_per_second: float, cfg: GPTConfig, peak_tflops: float = RTX_4090_BF16_TFLOPS) -> float:
    """Model FLOPs utilization: achieved FLOPs over the card's peak."""
    return tokens_per_second * flops_per_token(cfg) / (peak_tflops * 1e12)


def six_n(cfg: GPTConfig) -> int:
    """6N alone, logged beside the full count, since how the last layer and attention are counted differs between scaling papers."""
    return 6 * non_bias_parameters(cfg)
