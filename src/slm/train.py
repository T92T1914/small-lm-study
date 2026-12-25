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

The checkpoint also carries the run's history: the validation estimate
every 250 steps, the wall time of every step, the bfloat16 weight files
saved for the induction study with their hashes, one environment record
for each segment and, at the last step, the loss over the whole validation
shard. A results file is built from that history alone.

A results file is published, so each segment's record gives the kind of
stop and nothing about what else runs on the machine. `run_results`
refuses a history with any other reason, such as one written before
December 25, 2026, when the record named the process that stopped it.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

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
    history: dict[str, Any] = field(default_factory=lambda: new_history())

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
            "history": self.history,
        }
        tmp = path.with_suffix(path.suffix + ".part")
        torch.save(state, tmp)
        os.replace(tmp, path)

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=False)  # the optimizer and model copy to their device, the RNG states stay on the CPU
        if stored_config(state["config"]) != asdict(self.cfg):
            raise ValueError("checkpoint was written under a different configuration")
        if [tuple(x) for x in state["shards"]] != self.loader.identity():
            raise ValueError("checkpoint was written over different shards")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.loader.load_state(state["loader"])
        set_rng_state(state["rng"])
        self.step, self.losses = state["step"], list(state["losses"])
        self.history = state.get("history") or new_history()


@torch.no_grad()
def validation_loss(model: GPT, path: Path, tokens: int, batch: int, device: str) -> float:
    """Mean cross entropy per token over the first `tokens` predictions of a shard, read in order, with no gradients kept.

    The predictions come in sequences of the context length. When `tokens`
    is not a multiple of it, the rest is scored as one shorter sequence.
    """
    context = model.config.block_size
    data = load_tokens(Path(path))
    if tokens + 1 > data.size:
        raise ValueError(f"{Path(path).name} holds fewer than {tokens} tokens")
    sequences, rest = divmod(tokens, context)
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    pieces = [(first, min(batch, sequences - first), context) for first in range(0, sequences, batch)]
    if rest:
        pieces.append((sequences, 1, rest))
    for first, n, length in pieces:
        start = first * context
        chunk = torch.from_numpy(data[start:start + n * length + 1].astype(np.int64)).to(device)
        x, y = chunk[:-1].view(n, length), chunk[1:].view(n, length)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        total += loss.item() * n * length
        count += n * length
    model.train(was_training)
    return total / count


PROCESS_STOP = "a process named by --block-process is running"
QUIET_STOP = "another job asked for quiet timing"
# Every reason a segment record may give, since the record is copied into the published results file.
SEGMENT_REASONS = frozenset({"finished", "segment time is up", "the machine's user is back", PROCESS_STOP,
                             QUIET_STOP, "the process list cannot be read"})
_LOCK_UNREADABLE = re.compile(r"the lock file cannot be read \(\w+\)")


def publishable_reason(reason: object) -> bool:
    """Whether a segment's stop reason may appear in a results file: one of the fixed kinds of stop."""
    return isinstance(reason, str) and (reason in SEGMENT_REASONS or _LOCK_UNREADABLE.fullmatch(reason) is not None)


# The two forms the runner wrote, until its change of December 25, 2026, for a stop that named something on the machine.
_OLD_PROCESS_STOP = re.compile(r"[^,]+(?:, [^,]+)* is running")
_OLD_QUIET_STOP = re.compile(r"\S+ asked for quiet timing at \d{2}:\d{2}")


def stop_kind(reason: object) -> str | None:
    """The kind of stop a segment's reason belongs to, or None when it fits no kind.

    A publishable reason is its own kind. A runner from before the change of
    December 25, 2026 recorded `<names> is running` for a segment stopped by a
    process and `<job> asked for quiet timing at HH:MM` for one stopped by
    another job's quiet timing, and those two forms map to their kinds. A run
    records them for as long as its checkout keeps that runner, so the date
    is no cutoff. Nothing else is guessed.
    """
    if publishable_reason(reason):
        return str(reason)
    if not isinstance(reason, str):
        return None
    if _OLD_QUIET_STOP.fullmatch(reason):
        return QUIET_STOP
    if _OLD_PROCESS_STOP.fullmatch(reason):
        return PROCESS_STOP
    return None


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


def stored_config(config: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint's configuration with fields added after it was written set to their old meaning.

    GPTConfig gained `mlp` on 2026-12-23, and every model before it had an MLP.
    """
    model = config.get("model")
    if isinstance(model, dict) and "mlp" not in model:
        config = {**config, "model": {**model, "mlp": True}}
    return config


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
    if config is None or stored_config(config) != asdict(cfg) or step < cfg.total_steps:
        return None
    if written is None or [tuple(x) for x in written] != [(Path(p).name, read_header(Path(p))) for p in shards]:
        return None
    return int(step)


def new_history() -> dict[str, Any]:
    return {"validation": [], "step_seconds": [], "weights": [], "segments": [], "final_validation": None}


VALIDATION_EVERY = 250
VALIDATION_TOKENS = 10_485_760


@dataclass
class RunRecords:
    """What a run records besides its checkpoint: validation losses and weight files for the induction study.

    `final_tokens` of None means the whole validation shard, every token
    but the first as a target.
    """

    val_shard: Path | None = None
    val_every: int = VALIDATION_EVERY
    val_tokens: int = VALIDATION_TOKENS
    final_tokens: int | None = None
    weights_dir: Path | None = None
    weight_steps: frozenset[int] = frozenset()


def whole_shard_tokens(path: Path) -> int:
    """Every prediction a shard allows: each token but the first is a target once."""
    return load_tokens(Path(path)).size - 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def save_weights(trainer: Trainer, path: Path) -> str:
    """Write the model's weights in bfloat16 under a temporary name, rename it, and return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # lm_head.weight is tied to wte.weight, so it is stored once. Load with load_state_dict(strict=False).
    weights = {k: v.detach().to("cpu", torch.bfloat16) for k, v in trainer.model.state_dict().items()
               if k != "lm_head.weight"}
    tmp = path.with_suffix(path.suffix + ".part")
    torch.save({"step": trainer.step, "config": asdict(trainer.cfg), "model": weights}, tmp)
    os.replace(tmp, path)
    return sha256_file(path)


def record_settings(records: RunRecords) -> dict[str, Any]:
    """What a run promised to record, kept in its checkpoint so a later segment cannot change it."""
    shard = None
    if records.val_shard is not None:
        shard = {"name": Path(records.val_shard).name, "sha256": sha256_file(Path(records.val_shard))}
    return {"val_shard": shard, "val_every": records.val_every, "val_tokens": records.val_tokens,
            "final_tokens": records.final_tokens, "weights": records.weights_dir is not None,
            "weight_steps": sorted(records.weight_steps)}


def _record(trainer: Trainer, records: RunRecords, log: Callable[[str], None]) -> None:
    """Take the records due at the trainer's current step, once each."""
    step, history = trainer.step, trainer.history
    if records.val_shard is not None and step % records.val_every == 0 and \
            all(v["step"] != step for v in history["validation"]):
        started = time.perf_counter()
        loss = validation_loss(trainer.model, records.val_shard, records.val_tokens, trainer.cfg.micro_batch,
                               trainer.device)
        history["validation"].append({"step": step, "loss": loss, "tokens": records.val_tokens,
                                      "seconds": time.perf_counter() - started})
        log(f"step {step} validation loss {loss:.4f}")
    if records.weights_dir is not None and step in records.weight_steps and \
            all(w["step"] != step for w in history["weights"]):
        path = Path(records.weights_dir) / f"step_{step:06d}.pt"
        history["weights"].append({"step": step, "file": path.name, "sha256": save_weights(trainer, path)})


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def run_segment(trainer: Trainer, checkpoint: Path, stop: StopRule, log: Callable[[str], None] = print,
                records: RunRecords | None = None, environment: dict[str, Any] | None = None) -> str:
    """Train until the last step or a stop, take the records due on the way, then save. Returns why the segment ended."""
    records = records or RunRecords()
    if Path(checkpoint).exists():
        trainer.load(checkpoint)
        log(f"resumed at step {trainer.step}")
    settings = record_settings(records)
    promised = trainer.history.setdefault("records", settings)
    if promised != settings:
        raise ValueError(f"this segment would record {settings}, the run began with {promised}")
    segment = {"environment": environment, "start_step": trainer.step}
    started = time.perf_counter()
    if trainer.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _record(trainer, records, log)
    why = "finished"
    while trainer.step < trainer.cfg.total_steps:
        _sync(trainer.device)
        t0 = time.perf_counter()
        loss = trainer.train_step()
        _sync(trainer.device)  # the optimizer step is queued after the last loss.item()
        trainer.history["step_seconds"].append(time.perf_counter() - t0)
        log(f"step {trainer.step} loss {loss:.4f}")
        _record(trainer, records, log)
        reason = stop.reason()
        if reason and trainer.step < trainer.cfg.total_steps:
            why = reason
            break
    if why == "finished" and records.val_shard is not None and trainer.history["final_validation"] is None:
        tokens = records.final_tokens or whole_shard_tokens(records.val_shard)
        loss = validation_loss(trainer.model, records.val_shard, tokens, trainer.cfg.micro_batch, trainer.device)
        trainer.history["final_validation"] = {"step": trainer.step, "loss": loss, "tokens": tokens,
                                               "shard": Path(records.val_shard).name}
        log(f"final validation loss {loss:.4f} over {tokens:,} tokens")
    if environment is not None and trainer.device == "cuda":
        environment["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    segment.update(end_step=trainer.step, reason=why, seconds=time.perf_counter() - started)
    trainer.history["segments"].append(segment)
    trainer.save(checkpoint)
    log(f"saved step {trainer.step}: {why}")
    return why


REBUILD_RULE = "stop reasons that named what stopped a segment reduced to their kind"


def run_results(checkpoint: Path, *, rebuilt_by: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The payload of a finished run's results file and the environment record of its last segment.

    Everything comes from the checkpoint's history, so the file can be
    written again after a crash without touching the card.

    With `rebuilt_by`, the full hash of the commit doing it, the payload is
    built again from a history whose segments still name what stopped them:
    each such reason is replaced by its kind under `stop_kind`, and the
    payload gains a `rebuilt` record with that commit and the segments that
    changed. Every number and the checkpoint hash come from the same
    checkpoint as before. A history with nothing to reduce is refused, so the
    record never marks a file that the run itself could have written.
    """
    if rebuilt_by is not None and not re.fullmatch(r"[0-9a-f]{40}", rebuilt_by):
        raise ValueError("a rebuild must name the full hash of the commit doing it")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if not state.get("history"):
        raise ValueError("the checkpoint holds no run history")
    cfg, history, step = state["config"], state["history"], state["step"]
    shards, losses = state["shards"], state["losses"]
    del state
    if step < cfg["total_steps"] or not history["segments"]:
        raise ValueError("the run has not finished")
    segments, changed = history["segments"], []
    if rebuilt_by is not None:
        segments = [dict(s) for s in segments]
        for n, segment in enumerate(segments, 1):
            kind = stop_kind(segment.get("reason"))
            if kind is None:
                raise ValueError(f"segment {n} records a stop reason that fits no kind of stop")
            if kind != segment.get("reason"):
                segment["reason"] = kind
                changed.append(n)
        if not changed:
            raise ValueError("no segment names what stopped it, so the run writes its own results file")
    for n, segment in enumerate(segments, 1):
        if not publishable_reason(segment.get("reason")):
            raise ValueError(f"segment {n} records a stop reason that a results file may not publish")
    if history["final_validation"] is None:
        raise ValueError("the run has no final validation loss")
    saved = sorted(w["step"] for w in history["weights"])
    promised = history.get("records")
    if promised is None:
        raise ValueError("the checkpoint does not say what the run promised to record")
    if promised["weights"] and saved != promised["weight_steps"]:
        raise ValueError(f"weights were saved at {saved}, not at the run's schedule")
    environment = dict(history["segments"][-1]["environment"] or {})
    if not environment:
        raise ValueError("the run's last segment has no environment record")
    peaks = [s["environment"]["peak_memory_bytes"] for s in history["segments"]
             if s["environment"] and s["environment"].get("peak_memory_bytes") is not None]
    environment["peak_memory_bytes"] = max(peaks) if peaks else environment.get("peak_memory_bytes")
    seconds = history["step_seconds"]
    payload = {
        "kind": "training_run",
        "config": cfg,
        "steps": step,
        "tokens": step * cfg["batch_tokens"],
        "shards": [list(s) for s in shards],
        "train_loss": losses,
        "validation": history["validation"],
        "final_validation": history["final_validation"],
        "step_seconds": seconds,
        "mean_step_seconds": sum(seconds) / len(seconds) if seconds else None,
        "weights": history["weights"],
        "checkpoint_sha256": sha256_file(Path(checkpoint)),
        "segments": segments,
    }
    if rebuilt_by is not None:
        payload["rebuilt"] = {"commit": rebuilt_by, "segments": changed, "rule": REBUILD_RULE}
    return payload, environment
