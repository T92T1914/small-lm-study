"""A two layer attention only model with an induction circuit built by hand, for the chapter 9 tests.

The residual stream holds three features in its first 256 dimensions: the
token as a one hot vector (dimensions 0 to 63), the position as cosines and
sines at 16 frequencies (64 to 95), and the previous token as a one hot
vector (96 to 159). Dimensions 256 to 511 hold the negated copy, so every
residual vector has mean zero and LayerNorm only rescales it.

Head 0 of layer 0 attends from each position to the one before it and writes
that position's token into the previous token feature. Head 0 of layer 1
attends to the position whose previous token equals the current token and
copies its token into the token feature, which the tied output head reads.
Head 3 of layer 0 carries small random weights. Head 5 of layer 1 carries
random weights scaled so that its attention is sharp and its output is
larger than the induction head's, so it changes the logits in both runs and
still copies nothing. Every other head is zero.
"""

from __future__ import annotations

import math

import torch

from slm.model import GPT, GPTConfig

VOCAB = 64
HALF = 24
CONFIG = GPTConfig(block_size=64, vocab_size=VOCAB, n_layer=2, n_head=8, n_embd=512, mlp=False)
TOK, POS, PREV, MIRROR = 0, 64, 96, 256
FREQS = 16
INDUCTION_HEAD = (1, 0)
PREVIOUS_TOKEN_HEAD = (0, 0)
RANDOM_HEADS = [(0, 3), (1, 5)]
RANDOM_SCALES = [(0.01, 0.01, 0.01), (0.3, 0.01, 0.3)]


def _sigma(features: float) -> float:
    """LayerNorm's divisor for a mirrored vector whose first half has this squared norm."""
    return math.sqrt(2 * features / CONFIG.n_embd)


def build(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    model = GPT(CONFIG).eval()
    C, hd = CONFIG.n_embd, CONFIG.n_embd // CONFIG.n_head
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for ln in [model.ln_f] + [b.ln_1 for b in model.h]:
            ln.weight.fill_(1.0)
        eye = torch.eye(VOCAB)
        model.wte.weight[:, TOK:TOK + VOCAB] = eye
        model.wte.weight[:, MIRROR + TOK:MIRROR + TOK + VOCAB] = -eye
        omega = torch.tensor([2 * math.pi * (k + 1) / 256 for k in range(FREQS)])
        pos = torch.arange(CONFIG.block_size, dtype=torch.float32)[:, None] * omega
        enc = torch.stack([pos.cos(), pos.sin()], dim=-1).reshape(CONFIG.block_size, 2 * FREQS)
        model.wpe.weight[:, POS:POS + 2 * FREQS] = enc
        model.wpe.weight[:, MIRROR + POS:MIRROR + POS + 2 * FREQS] = -enc

        s0 = _sigma(1 + FREQS)  # token and position
        s1 = _sigma(1 + FREQS + 1)  # and the previous token
        # Layer 0, head 0: the query is the position rotated back by one step.
        attn0 = model.h[0].attn
        beta0 = 40.0
        for k in range(FREQS):
            c, s = math.cos(-omega[k]), math.sin(-omega[k])
            rot = torch.tensor([[c, -s], [s, c]])
            attn0.c_attn.weight[2 * k:2 * k + 2, POS + 2 * k:POS + 2 * k + 2] = beta0 * rot
            attn0.c_attn.weight[C + 2 * k:C + 2 * k + 2, POS + 2 * k:POS + 2 * k + 2] = torch.eye(2)
        attn0.c_attn.weight[2 * C:2 * C + VOCAB, TOK:TOK + VOCAB] = eye
        attn0.c_proj.weight[PREV:PREV + VOCAB, 0:VOCAB] = s0 * eye
        attn0.c_proj.weight[MIRROR + PREV:MIRROR + PREV + VOCAB, 0:VOCAB] = -s0 * eye
        # Layer 1, head 0: the query is the token, the key the previous token, the value the token.
        attn1 = model.h[1].attn
        beta1, gamma = 20.0, 5.0
        attn1.c_attn.weight[0:VOCAB, TOK:TOK + VOCAB] = beta1 * eye
        attn1.c_attn.weight[C:C + VOCAB, PREV:PREV + VOCAB] = eye
        attn1.c_attn.weight[2 * C:2 * C + VOCAB, TOK:TOK + VOCAB] = eye
        attn1.c_proj.weight[TOK:TOK + VOCAB, 0:VOCAB] = gamma * s1 * eye
        attn1.c_proj.weight[MIRROR + TOK:MIRROR + TOK + VOCAB, 0:VOCAB] = -gamma * s1 * eye
        # Two heads with random weights: (query and key, value, output) standard deviations.
        g = torch.Generator().manual_seed(seed + 1)
        for (layer, head), (qk, v, out) in zip(RANDOM_HEADS, RANDOM_SCALES):
            attn = model.h[layer].attn
            for part, std in enumerate((qk, qk, v)):
                rows = slice(part * C + head * hd, part * C + (head + 1) * hd)
                attn.c_attn.weight[rows] = std * torch.randn(hd, C, generator=g)
            attn.c_proj.weight[:, head * hd:(head + 1) * hd] = out * torch.randn(C, hd, generator=g)
    return model
