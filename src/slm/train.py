"""The training loop, run in segments that stop at a checkpoint and resume.

The recipe follows PROTOCOL.md: AdamW with betas 0.9 and 0.95, weight decay
0.1 on weight matrices and embeddings and none on biases or LayerNorm,
gradient clipping at 1.0, linear warmup then cosine decay to zero, bfloat16
autocast on CUDA with float32 weights. Data is read from llm.c token shards
in an order the seed fixes, and never twice.

The model is built at the vocabulary it is given, and the training script
pads it to 50,304 for speed, as the protocol does. The padded rows never
appear as targets because no token id reaches them.

A checkpoint holds everything the next segment needs to continue as if it
had never stopped: the weights, the optimizer moments, the step, the data
position and the state of every random number generator. It is written to a
temporary file and renamed, so a crash never leaves half a checkpoint.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from slm.data.shards import load_tokens
from slm.model import GPT, GPTConfig


@dataclass
class TrainConfig:
    model: GPTConfig = field(default_factory=GPTConfig)
    total_steps: int = 18_865
    batch_tokens: int = 524_288
    micro_batch: int = 16
    max_lr: float = 6e-4
    warmup_frac: float = 0.0371
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    seed: int = 0
    compile: bool = False

    @property
    def warmup_steps(self) -> int:
        return max(1, round(self.warmup_frac * self.total_steps))

    @property
    def accumulation(self) -> int:
        per_micro = self.micro_batch * self.model.block_size
        if self.batch_tokens % per_micro:
            raise ValueError("batch_tokens must be a multiple of micro_batch * block_size")
        return self.batch_tokens // per_micro


def learning_rate(step: int, cfg: TrainConfig) -> float:
    """Linear warmup over the first steps, then cosine decay to zero at the last step."""
    w = cfg.warmup_steps
    if step < w:
        return cfg.max_lr * (step + 1) / w
    progress = (step - w) / max(1, cfg.total_steps - w)
    return cfg.max_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


class OutOfData(RuntimeError):
    """The shards hold no further micro batch. Training data is never read twice."""


class ShardLoader:
    """Reads (input, target) micro batches across shards in an order the seed fixes.

    The seed permutes the order of the shards, and within each shard the
    order of its sequences of `context` + 1 tokens, which start every
    `context` tokens. A micro batch takes the next `batch` sequences, and
    the sequences left over at the end of a shard are not used. The state is
    the place in the shard order and the number of sequences already read
    from the current shard, so a loader built with the same shards and seed
    continues exactly where another stopped.
    """

    def __init__(self, paths: list[Path], batch: int, context: int, seed: int = 0):
        if not paths:
            raise ValueError("no shards")
        self.paths = [Path(p) for p in paths]
        self.batch, self.context, self.seed = batch, context, seed
        self.order = np.random.default_rng(seed).permutation(len(self.paths)).tolist()
        self.shard, self.cursor = 0, 0
        self._open()

    def _open(self) -> None:
        self._tokens = load_tokens(self.paths[self.order[self.shard]])
        sequences = (self._tokens.size - 1) // self.context
        self._starts = np.random.default_rng([self.seed, self.order[self.shard]]).permutation(sequences) * self.context

    def micro_batches(self) -> int:
        """Micro batches in all the shards together, from the start."""
        from slm.data.shards import read_header

        return sum(((read_header(p) - 1) // self.context) // self.batch for p in self.paths)

    def identity(self) -> list[tuple[str, int]]:
        from slm.data.shards import read_header

        return [(p.name, read_header(p)) for p in self.paths]

    def state(self) -> dict[str, int]:
        return {"shard": self.shard, "cursor": self.cursor}

    def load_state(self, state: dict[str, int]) -> None:
        self.shard, self.cursor = int(state["shard"]), int(state["cursor"])
        self._open()

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        while self.cursor + self.batch > self._starts.size:
            if self.shard + 1 == len(self.paths):
                raise OutOfData(f"the {len(self.paths)} shards hold no further micro batch")
            self.shard += 1
            self.cursor = 0
            self._open()
        starts = self._starts[self.cursor:self.cursor + self.batch]
        self.cursor += self.batch
        rows = np.stack([self._tokens[i:i + self.context + 1] for i in starts]).astype(np.int64)
        chunk = torch.from_numpy(rows)
        return chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()


def optimizer_for(model: GPT, cfg: TrainConfig, device: str) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.max_lr, betas=cfg.betas, fused=device == "cuda")


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


@dataclass
class Trainer:
    cfg: TrainConfig
    shards: list[Path]
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    step: int = 0
    losses: list[float] = field(default_factory=list)

    def __post_init__(self):
        random.seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        self.model = GPT(self.cfg.model).to(self.device)
        self.optimizer = optimizer_for(self.model, self.cfg, self.device)
        self.loader = ShardLoader(self.shards, self.cfg.micro_batch, self.cfg.model.block_size, self.cfg.seed)
        self.forward = torch.compile(self.model) if self.cfg.compile else self.model

    def train_step(self) -> float:
        lr = learning_rate(self.step, self.cfg)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        total = 0.0
        accumulation = self.cfg.accumulation
        for _ in range(accumulation):
            x, y = (t.to(self.device, non_blocking=True) for t in self.loader.next())
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                _, loss = self.forward(x, y)
            (loss / accumulation).backward()
            total += loss.item() / accumulation
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        self.losses.append(total)
        return total

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "config": asdict(self.cfg), "step": self.step, "losses": self.losses,
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "loader": self.loader.state(), "shards": self.loader.identity(), "rng": rng_state(),
        }
        tmp = path.with_suffix(path.suffix + ".part")
        torch.save(state, tmp)
        os.replace(tmp, path)

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=False)  # the optimizer and model copy to their device, the RNG states stay on the CPU
        if state["config"] != asdict(self.cfg):
            raise ValueError("checkpoint was written under a different configuration")
        if [tuple(x) for x in state["shards"]] != self.loader.identity():
            raise ValueError("checkpoint was written over different shards")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.loader.load_state(state["loader"])
        set_rng_state(state["rng"])
        self.step, self.losses = state["step"], list(state["losses"])


@torch.no_grad()
@torch.no_grad()
def validation_loss(model: GPT, path: Path, tokens: int, batch: int, device: str) -> float:
    """Mean cross entropy per token over the first `tokens` predictions of a shard, read in order, with no gradients kept."""
    context = model.config.block_size
    data = load_tokens(Path(path))
    sequences = tokens // context
    if sequences * context + 1 > data.size:
        raise ValueError(f"{Path(path).name} holds fewer than {tokens} tokens")
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for first in range(0, sequences, batch):
        n = min(batch, sequences - first)
        chunk = torch.from_numpy(data[first * context:(first + n) * context + 1].astype(np.int64)).to(device)
        x, y = chunk[:-1].view(n, context), chunk[1:].view(n, context)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        total += loss.item() * n * context
        count += n * context
    model.train(was_training)
    return total / count


@dataclass
class StopRule:
    """When a segment must end: out of time, input from the machine's user, or a blocking process."""

    max_seconds: float = 110 * 60
    idle: Callable[[], float | None] | None = None
    blocked: Callable[[], str | None] | None = None
    blocked_every: float = 30.0
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self):
        self.start = self.clock()
        self.last_check = self.start
        self.last_blocked_check = self.start

    def reason(self) -> str | None:
        now = self.clock()
        since_check, self.last_check = now - self.last_check, now
        if now - self.start >= self.max_seconds:
            return "segment time is up"
        if self.idle is not None:
            idle = self.idle()
            if idle is None or idle < since_check:
                return "the machine's user is back"
        if self.blocked is not None and now - self.last_blocked_check >= self.blocked_every:
            self.last_blocked_check = now
            found = self.blocked()
            if found:
                return found
        return None


def finished_step(checkpoint: Path, cfg: TrainConfig, shards: list[Path]) -> int | None:
    """The step a checkpoint holds when it is the last one of this configuration over these shards, or None.

    The file is memory mapped, so only its small entries are read, and the
    shards are compared by name and the token count in their headers, as
    Trainer.load compares them. A finished run's later starts cost a few
    milliseconds of disk.
    """
    from slm.data.shards import read_header

    if not Path(checkpoint).exists():
        return None
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    step, config, written = state.get("step", 0), state.get("config"), state.get("shards")
    del state  # releases the memory map, so a later save can replace the file on Windows
    if config != asdict(cfg) or step < cfg.total_steps:
        return None
    if written is None or [tuple(x) for x in written] != [(Path(p).name, read_header(Path(p))) for p in shards]:
        return None
    return int(step)


def run_segment(trainer: Trainer, checkpoint: Path, stop: StopRule, log: Callable[[str], None] = print) -> str:
    """Train until the last step or a stop, then save. Returns why the segment ended."""
    if Path(checkpoint).exists():
        trainer.load(checkpoint)
        log(f"resumed at step {trainer.step}")
    why = "finished"
    while trainer.step < trainer.cfg.total_steps:
        loss = trainer.train_step()
        log(f"step {trainer.step} loss {loss:.4f}")
        reason = stop.reason()
        if reason and trainer.step < trainer.cfg.total_steps:
            why = reason
            break
    trainer.save(checkpoint)
    log(f"saved step {trainer.step}: {why}")
    return why
