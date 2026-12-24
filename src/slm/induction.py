"""Induction scores and activation patching, as PROTOCOL.md's chapter 9 defines them.

The induction score of a head is its mean attention weight from each position
in the repeated half of a sequence to the position just after the same
token's first occurrence. The causal test patches one head's output at every
position from a clean run into a corrupted run and measures how much of the
gap between the two the head closes, as a ratio of means with a paired
bootstrap interval.

The protocol draws tokens uniformly from ids 1,000 to 49,999 and does not say
whether a sequence may hold a token twice. Here the tokens of one sequence
are drawn without replacement, so that the first occurrence of every token in
the repeat is the one 50 positions back, and the corrupted half of a patching
pair shares no token with the clean half. Each token is still uniform over the
range on its own.

The defaults are the protocol's: 200 sequences of 50 tokens with seed 3000
for the score, 500 pairs with seed 3001 for patching, 10,000 resamples with
seed 3002 for the interval, and an induction score of at least 0.4 for a head
to enter H5. Tests pass smaller values to run on hand built models.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from slm.model import GPT, GPTConfig
from slm.protocol import machine_block
from slm.stats import RatioInterval, bootstrap_ratio_of_means

# The two layer attention only model of chapter 9: 8 heads of 64, context
# 1024, no MLP. Training pads the vocabulary as every other size does.
ATTENTION_ONLY = GPTConfig(block_size=1024, vocab_size=50257, n_layer=2, n_head=8, n_embd=512, mlp=False)

HALF = 50  # tokens in each half of a repeated sequence
TOKEN_LOW, TOKEN_HIGH = 1_000, 50_000  # ids 1,000 to 49,999
SCORE_SEQUENCES = 200
PATCHING_PAIRS = 500
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 3002  # named in chapter 9's prose, not in the machine readable block
H5_MIN_SCORE = 0.4
H5_MIN_RECOVERY = 0.5
H5_ALPHA = 0.05


def protocol_seeds() -> dict[str, int]:
    """The seeds chapter 9 uses, read from the protocol's machine readable block."""
    seeds = machine_block()["seeds"]
    return {"induction_sequences": seeds["induction_sequences"], "patching_pairs": seeds["patching_pairs"],
            "bootstrap": BOOTSTRAP_SEED}


def _distinct_tokens(rng: np.random.Generator, count: int, n: int, low: int, high: int) -> np.ndarray:
    if n > high - low:
        raise ValueError(f"cannot draw {n} distinct tokens from {high - low} ids")
    return np.stack([rng.choice(high - low, size=n, replace=False) + low for _ in range(count)])


def repeated_sequences(n: int = SCORE_SEQUENCES, half: int = HALF, *, seed: int | None = None,
                       low: int = TOKEN_LOW, high: int = TOKEN_HIGH) -> torch.Tensor:
    """n sequences of `half` distinct random tokens, each repeated once, shape (n, 2 * half)."""
    seed = protocol_seeds()["induction_sequences"] if seed is None else seed
    first = _distinct_tokens(np.random.default_rng(seed), n, half, low, high)
    return torch.from_numpy(np.concatenate([first, first], axis=1)).long()


def patching_pairs(n: int = PATCHING_PAIRS, half: int = HALF, *, seed: int | None = None,
                   low: int = TOKEN_LOW, high: int = TOKEN_HIGH) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean and corrupted inputs, each (n, 2 * half).

    The clean input is A A. The corrupted input is C A, with C drawn so that
    it shares no token with A, so its second half is no longer a repeat.
    """
    seed = protocol_seeds()["patching_pairs"] if seed is None else seed
    tokens = _distinct_tokens(np.random.default_rng(seed), n, 2 * half, low, high)
    a, c = tokens[:, :half], tokens[:, half:]
    clean = np.concatenate([a, a], axis=1)
    corrupted = np.concatenate([c, a], axis=1)
    return torch.from_numpy(clean).long(), torch.from_numpy(corrupted).long()


def _heads(model: GPT) -> tuple[int, int]:
    return model.config.n_head, model.config.n_embd // model.config.n_head


@torch.no_grad()
def attention_patterns(model: GPT, idx: torch.Tensor) -> torch.Tensor:
    """Attention weights of every head, shape (n_layer, batch, n_head, T, T), in float32.

    `scaled_dot_product_attention` does not return its weights, so a hook on
    each attention layer recomputes them from that layer's input with the
    same scale and causal mask. A test checks that the weights times the
    values give the layer's own output.
    """
    n_head, hd = _heads(model)
    patterns: list[torch.Tensor] = []

    def hook(module, args):
        (x,) = args
        B, T, C = x.shape
        q, k, _ = module.c_attn(x).float().split(C, dim=2)
        q = q.view(B, T, n_head, hd).transpose(1, 2)
        k = k.view(B, T, n_head, hd).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(hd)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        patterns.append(scores.masked_fill(~mask, float("-inf")).softmax(dim=-1))

    handles = [block.attn.register_forward_pre_hook(hook) for block in model.h]
    try:
        model(idx)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(patterns)


def induction_targets(idx: torch.Tensor) -> list[list[tuple[int, int]]]:
    """For each sequence, the (position, target) pairs the score averages over.

    A position counts when its token occurred earlier in the sequence, and its
    target is the position just after that token's first occurrence.
    """
    out = []
    for row in idx.tolist():
        first: dict[int, int] = {}
        pairs = []
        for i, tok in enumerate(row):
            if tok in first:
                pairs.append((i, first[tok] + 1))
            else:
                first[tok] = i
        out.append(pairs)
    return out


@torch.no_grad()
def induction_scores(model: GPT, idx: torch.Tensor | None = None, *, batch: int = 50) -> torch.Tensor:
    """Each head's induction score, shape (n_layer, n_head), on the protocol's sequences by default."""
    idx = repeated_sequences() if idx is None else idx
    device = next(model.parameters()).device
    total, count = None, 0
    for start in range(0, idx.size(0), batch):
        chunk = idx[start:start + batch]
        pat = attention_patterns(model, chunk.to(device))  # (L, B, H, T, T)
        for b, pairs in enumerate(induction_targets(chunk)):
            if not pairs:
                continue
            q = torch.tensor([p for p, _ in pairs], device=device)
            k = torch.tensor([t for _, t in pairs], device=device)
            weights = pat[:, b][:, :, q, k].sum(dim=-1)  # (L, H)
            total = weights if total is None else total + weights
            count += len(pairs)
    if not count:
        raise ValueError("no position repeats an earlier token")
    return (total / count).cpu()


@contextmanager
def capture_or_patch(model: GPT, store: dict[int, torch.Tensor],
                     patch: list[tuple[int, int]] | None) -> Iterator[None]:
    """Capture each layer's concatenated head outputs, or replace the listed heads' outputs with the stored ones.

    The input of `c_proj` holds every head's output side by side, 64 columns
    each, before the output projection mixes them. Replacing one head's
    columns patches that head's contribution at every position and leaves
    the projection's bias, which no head owns, as it was.
    """
    n_head, hd = _heads(model)

    def make(layer: int):
        def hook(module, args):
            (y,) = args
            if patch is None:
                store[layer] = y.detach().clone()
                return None
            mine = [h for pl, h in patch if pl == layer]
            if not mine:
                return None
            y = y.clone()
            for h in mine:
                y[..., h * hd:(h + 1) * hd] = store[layer][..., h * hd:(h + 1) * hd]
            return (y,)
        return hook

    handles = [block.attn.c_proj.register_forward_pre_hook(make(i)) for i, block in enumerate(model.h)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def metric_positions(half: int = HALF) -> slice:
    """The predicting positions of chapter 9: 50 to 98 of a 100 token input, which predict tokens 51 to 99."""
    return slice(half, 2 * half - 1)


def _metrics(logits: torch.Tensor, idx: torch.Tensor, half: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean log probability and mean logit of the correct next token per sequence over the metric positions."""
    pos = metric_positions(half)
    lg = logits[:, pos].float()
    target = idx[:, pos.start + 1:pos.stop + 1]
    logit = lg.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    logprob = logit - torch.logsumexp(lg, dim=-1)
    return logprob.mean(dim=1), logit.mean(dim=1)


@dataclass
class PatchingRun:
    """Per pair metrics of the clean, corrupted and patched runs.

    `patched_logprob[l, h]` holds the per pair mean log probability with head
    h of layer l patched from the clean run, and `patched_logit` the mean
    logit of the correct token beside it.
    """
    clean_logprob: torch.Tensor
    corrupted_logprob: torch.Tensor
    patched_logprob: torch.Tensor  # (n_layer, n_head, pairs)
    clean_logit: torch.Tensor
    corrupted_logit: torch.Tensor
    patched_logit: torch.Tensor

    def recovery(self, layer: int, head: int, *, logit: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Numerators (patched minus corrupted) and denominators (clean minus corrupted) for one head."""
        if logit:
            clean, corrupted, patched = self.clean_logit, self.corrupted_logit, self.patched_logit[layer, head]
        else:
            clean, corrupted, patched = self.clean_logprob, self.corrupted_logprob, self.patched_logprob[layer, head]
        return (patched - corrupted).numpy(), (clean - corrupted).numpy()


@torch.no_grad()
def patch_heads(model: GPT, clean: torch.Tensor | None = None, corrupted: torch.Tensor | None = None, *,
                half: int = HALF, batch: int = 20, heads: list[tuple[int, int]] | None = None) -> PatchingRun:
    """Patch each head alone from the clean run into the corrupted run, on the protocol's pairs by default.

    The patched head's change flows on through every later layer. `heads`
    limits the run to some heads, and the others are left as NaN.
    """
    if clean is None or corrupted is None:
        clean, corrupted = patching_pairs(half=half)
    if clean.shape != corrupted.shape or clean.size(1) != 2 * half:
        raise ValueError("clean and corrupted inputs must both be (pairs, 2 * half)")
    if not torch.equal(clean[:, half:], corrupted[:, half:]):
        raise ValueError("a corrupted input must keep the clean second half")
    L, H = model.config.n_layer, model.config.n_head
    heads = [(lay, h) for lay in range(L) for h in range(H)] if heads is None else heads
    device = next(model.parameters()).device
    n = clean.size(0)
    out = {k: torch.empty(n) for k in ("clean_lp", "corr_lp", "clean_lg", "corr_lg")}
    p_lp = torch.full((L, H, n), float("nan"))
    p_lg = torch.full((L, H, n), float("nan"))
    for start in range(0, n, batch):
        sl = slice(start, start + batch)
        cl, co = clean[sl].to(device), corrupted[sl].to(device)
        store: dict[int, torch.Tensor] = {}
        with capture_or_patch(model, store, None):
            logits, _ = model(cl)
        out["clean_lp"][sl], out["clean_lg"][sl] = (t.cpu() for t in _metrics(logits, cl, half))
        logits, _ = model(co)
        out["corr_lp"][sl], out["corr_lg"][sl] = (t.cpu() for t in _metrics(logits, co, half))
        for lay, h in heads:
            with capture_or_patch(model, store, [(lay, h)]):
                logits, _ = model(co)
            lp, lg = _metrics(logits, co, half)
            p_lp[lay, h, sl], p_lg[lay, h, sl] = lp.cpu(), lg.cpu()
    return PatchingRun(out["clean_lp"], out["corr_lp"], p_lp, out["clean_lg"], out["corr_lg"], p_lg)


@dataclass(frozen=True)
class H5Result:
    """The H5 decision: which second layer heads entered, each one's interval, and the verdict."""
    entered: list[int]  # second layer heads with induction score at or above the minimum
    level: float | None  # 1 - 0.05 / k, or None when no head entered
    intervals: dict[int, RatioInterval]
    best: int | None
    passed: bool


def h5_decision(scores: torch.Tensor, run: PatchingRun, *, layer: int = 1, min_score: float = H5_MIN_SCORE,
                min_recovery: float = H5_MIN_RECOVERY, alpha: float = H5_ALPHA,
                resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> H5Result:
    """Apply H5: among the k heads of `layer` with induction score at least `min_score`, the head with the
    highest lower bound at level 1 - alpha / k passes when that bound is at least `min_recovery`."""
    entered = [h for h in range(scores.size(1)) if float(scores[layer, h]) >= min_score]
    if not entered:
        return H5Result([], None, {}, None, False)
    unpatched = [h for h in entered if torch.isnan(run.patched_logprob[layer, h]).any()]
    if unpatched:
        raise ValueError(f"heads {unpatched} of layer {layer} reach the score but were not patched")
    level = 1 - alpha / len(entered)
    intervals = {h: bootstrap_ratio_of_means(*run.recovery(layer, h), resamples=resamples, seed=seed, level=level)
                 for h in entered}
    best = max(entered, key=lambda h: intervals[h].low)
    return H5Result(entered, level, intervals, best, intervals[best].low >= min_recovery)



def load_weights(path: str | Path, device: str | torch.device = "cpu") -> tuple[GPT, int, dict]:
    """A model in float32 from a bfloat16 weight file of the segment runner, the step it holds and the run's
    training configuration.

    The runner stores the tied output head once, under `wte.weight`, so
    `lm_head.weight` is the only key the file may lack.
    """
    from slm.train import stored_config

    state = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**stored_config(state["config"])["model"]))
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in state["model"].items()}, strict=False)
    if unexpected or set(missing) != {"lm_head.weight"}:
        raise ValueError(f"{path}: missing {sorted(missing)}, unexpected {sorted(unexpected)}")
    return model.to(device).eval(), int(state["step"]), stored_config(state["config"])


def fastest_rise(steps: list[int], values: list[float]) -> dict[str, float] | None:
    """The interval between consecutive checkpoints where the value rises fastest per training step.

    Checkpoints sit 50, 250 or 1,000 steps apart, and the last two of the main
    run 865, so the rise is divided by the gap. None when no interval rises.
    """
    if len(steps) != len(values) or any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError("steps must rise and pair up with the values")
    best = None
    for (s0, v0), (s1, v1) in zip(zip(steps, values), zip(steps[1:], values[1:])):
        rate = (v1 - v0) / (s1 - s0)
        if rate > 0 and (best is None or rate > best["per_step"]):
            best = {"from_step": s0, "to_step": s1, "per_step": rate}
    return best


def score_checkpoints(paths: list[Path], idx: torch.Tensor | None = None,
                      device: str | torch.device = "cpu") -> list[dict]:
    """Every head's induction score at each weight file, in step order.

    A file must be named after the step it holds, as the segment runner names it.
    """
    from slm.train import sha256_file

    out = []
    for path in paths:
        model, step, _ = load_weights(path, device)
        if Path(path).name != f"step_{step:06d}.pt":
            raise ValueError(f"{Path(path).name} holds step {step}")
        scores = induction_scores(model, idx)
        out.append({"step": step, "file": Path(path).name, "sha256": sha256_file(Path(path)),
                    "scores": scores.tolist(), "summed": float(scores.sum())})
        del model
    out.sort(key=lambda e: e["step"])
    if len({e["step"] for e in out}) != len(out):
        raise ValueError("two weight files hold the same step")
    return out


def patching_report(run: PatchingRun, scores: torch.Tensor, result: H5Result, *,
                    resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    """Each head's recovery ratio with its 95% interval, the logit ratio beside it, and the H5 decision."""
    L, H = scores.shape
    heads = []
    for layer in range(L):
        for head in range(H):
            if torch.isnan(run.patched_logprob[layer, head]).any():
                continue
            lp = bootstrap_ratio_of_means(*run.recovery(layer, head), resamples=resamples, seed=seed)
            lg = bootstrap_ratio_of_means(*run.recovery(layer, head, logit=True), resamples=resamples, seed=seed)
            heads.append({"layer": layer, "head": head, "induction_score": float(scores[layer, head]),
                          "ratio": lp.ratio, "low": lp.low, "high": lp.high,
                          "logit_ratio": lg.ratio, "logit_low": lg.low, "logit_high": lg.high})
    return {
        "pairs": int(run.clean_logprob.numel()),
        "clean_logprob": float(run.clean_logprob.mean()),
        "corrupted_logprob": float(run.corrupted_logprob.mean()),
        "clean_logit": float(run.clean_logit.mean()),
        "corrupted_logit": float(run.corrupted_logit.mean()),
        "heads": heads,
        "h5": {
            "entered": result.entered, "level": result.level, "best": result.best, "passed": result.passed,
            "intervals": {str(h): {"ratio": i.ratio, "low": i.low, "high": i.high}
                          for h, i in result.intervals.items()},
        },
    }
