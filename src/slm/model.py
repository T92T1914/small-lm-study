"""GPT-2 shaped decoder only transformer.

The layout follows OpenAI's GPT-2 and the llm.c PyTorch reference
(train_gpt2.py): learned position embeddings, pre LayerNorm blocks, GELU with
the tanh approximation, biases on every linear layer, and an output head tied
to the token embedding. Parameter names match the Hugging Face GPT-2
checkpoint so OpenAI's weights load with a transpose of the Conv1D layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# OpenAI's GPT-2 124M weights on the Hugging Face Hub, pinned to one commit so
# the logits test always reads the same bytes. No account is needed.
GPT2_REPO = "openai-community/gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


@dataclass(frozen=True)
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    mlp: bool = True  # False gives the attention only model of the protocol's chapter 9

    def __post_init__(self):
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be a multiple of n_head")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.residual_scale = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.residual_scale = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        if config.mlp:
            self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
            self.mlp = MLP(config)
        else:
            self.ln_2 = self.mlp = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        if self.mlp is None:
            return x
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.h = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        # GPT-2 initialization: normal with std 0.02, and the projections that
        # write into the residual stream scaled by 1/sqrt(2 * n_layer). A model
        # with no MLP keeps the same scale, so it shares the recipe unchanged.
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "residual_scale", False):
                std /= math.sqrt(2 * self.config.n_layer)
            if module is not self.lm_head:
                nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        """Every parameter counted once, so the tied head adds nothing."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.config.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.h:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss

    @classmethod
    def from_gpt2_state_dict(cls, hf_state: dict[str, torch.Tensor]) -> "GPT":
        """Build GPT-2 124M from a Hugging Face GPT-2 state dict.

        OpenAI stored the attention and MLP weights as Conv1D with shape
        (in, out), so they are transposed into nn.Linear's (out, in).
        """
        state = {k.removeprefix("transformer."): v for k, v in hf_state.items()}
        # attn.bias and attn.masked_bias are causal mask buffers, not weights.
        state = {k: v for k, v in state.items() if not k.endswith((".attn.bias", ".attn.masked_bias"))}
        state.pop("lm_head.weight", None)  # tied to wte.weight
        model = cls(GPTConfig())
        own = model.state_dict()
        conv1d = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        expected = {k for k in own if k != "lm_head.weight"}
        if set(state) != expected:
            missing, extra = expected - set(state), set(state) - expected
            raise KeyError(f"checkpoint keys differ: missing {sorted(missing)}, extra {sorted(extra)}")
        with torch.no_grad():
            for k, v in state.items():
                v = v.t() if k.endswith(conv1d) else v
                if own[k].shape != v.shape:
                    raise ValueError(f"{k}: checkpoint shape {tuple(v.shape)}, model {tuple(own[k].shape)}")
                own[k].copy_(v)
        return model

    @classmethod
    def from_pretrained_gpt2(cls, cache_dir: str | Path | None = None) -> "GPT":
        """Download OpenAI's GPT-2 124M at the pinned revision and load it."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        path = hf_hub_download(GPT2_REPO, "model.safetensors", revision=GPT2_REVISION, cache_dir=cache_dir)
        return cls.from_gpt2_state_dict(load_file(path))
