"""Run one training segment: check the machine, take the lock, train, save, free the lock.

A segment starts only when the machine's user has been away for the given
number of minutes, by the system's last input time, when none of the named
processes runs, when no other job holds the lock file and when the shards
hold enough data for every step. It takes the lock,
trains from the last checkpoint, and saves a checkpoint and exits when the
last step is done, when its time is up (110 minutes at most, inside the
lock's two hours), as soon as a step ends after the user comes back, or at
the first check after a named process starts or another job writes a busy
line that asks for quiet timing (checked every 30 seconds). The
lock is freed whatever happens. When the checkpoint already holds the last
step of this configuration, the script exits at once with 0 and checks
nothing else and touches no lock. The exit code is 0 when the run finished,
3 when the segment stopped early and should be started again later, 4 when
it did not start, and 1 when an error ended it, with the error printed.

With `--val-shard` the run logs the validation loss over the shard's first
10,485,760 tokens every 250 steps, from step 0, and at its last step the loss
over the whole shard, every token but the first as a target. With
`--weights-dir` it saves bfloat16 weights at every step of the protocol's
induction schedule that the run reaches, and at its last step. A resumed
segment must ask for the same records as the run's first one. Each segment takes an environment record when it starts. When the
run finishes, the script writes `results/<name>.json` from the checkpoint's
history. A later start that finds the run finished and the results file
missing writes it from the checkpoint without touching the card.

With `--rebuild-results` and the run's own arguments, the script writes the
results file of a finished run whose segments named what stopped them, as a
segment stopped by a process or by another job's quiet timing did before
December 25, 2026. Each such reason becomes its kind of stop, and the file
records the commit that rebuilt it and which segments changed. It checks
nothing on the machine, touches no lock and needs a checkout whose tracked
files match that commit. It exits with 0 when the file is written and 1 when
it is refused.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slm.envrecord import RESULTS_DIR, environment_record, git_revision, platform_kind, write_results  # noqa: E402
from slm.machine import (  # noqa: E402
    LOCK_HOURS, append_lock, idle_seconds, in_console_session, lock_blocker, quiet_timing_blocker, running_processes,
)
from slm.model import GPTConfig  # noqa: E402
from slm.protocol import base_version, induction_checkpoint_steps, machine_block  # noqa: E402
from slm.train import (  # noqa: E402
    PROCESS_STOP, QUIET_STOP, RunRecords, StopRule, TrainConfig, Trainer, finished_step, run_results, run_segment,
)

PADDED_VOCAB = 50_304  # the protocol pads 50,257 for speed, and no token id reaches the padding
SIZES = {
    "S1": GPTConfig(n_layer=6, n_head=6, n_embd=384, vocab_size=PADDED_VOCAB),
    "S2": GPTConfig(n_layer=8, n_head=8, n_embd=512, vocab_size=PADDED_VOCAB),
    "S3": GPTConfig(n_layer=10, n_head=10, n_embd=640, vocab_size=PADDED_VOCAB),
    "S4": GPTConfig(n_layer=12, n_head=12, n_embd=768, vocab_size=PADDED_VOCAB),
    # The two layer attention only model of the protocol's chapter 9.
    "A2": GPTConfig(n_layer=2, n_head=8, n_embd=512, vocab_size=PADDED_VOCAB, mlp=False),
}
FINISHED, STOPPED, NOT_STARTED = 0, 3, 4
MAX_MINUTES = LOCK_HOURS * 60 - 10  # room inside the lock's hours for compiling and saving


def shard_paths(items: list[Path]) -> list[Path]:
    """The given shards, with a folder standing for its training shards in name order."""
    out: list[Path] = []
    for item in items:
        out += sorted(item.glob("*_train_*.bin")) if item.is_dir() else [item]
    return out


def blocking_process(names: list[str]) -> str | None:
    if not names:
        return None
    running = running_processes()
    if running is None:
        return "the process list cannot be read"
    found = sorted({p.lower() for p in names} & running)
    return f"{', '.join(found)} is running" if found else None


def segment_blocker(args, log: Callable[[str], None]) -> str | None:
    """Why a running segment must save and stop: a named process, or another job's quiet timing.

    The reason becomes the segment's record in the checkpoint and so in the
    results file, which is published. It names the kind of stop and not the
    process or the other job, since those names say what else runs on the
    machine, and the full reason goes to the log alone.
    """
    found, kind = blocking_process(args.block_process), PROCESS_STOP
    if found is None and args.lock_file:
        found, kind = quiet_timing_blocker(args.lock_file, args.job_name), QUIET_STOP
    if found is None or found.startswith(("the process list cannot be read", "the lock file cannot be read (")):
        return found  # an unreadable process list or lock file names nothing on the machine
    log(f"stop check: {found}")
    return kind


def installed_triton() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("triton-windows" if os.name == "nt" else "triton")
    except PackageNotFoundError:
        return None


def preflight(args, cfg: TrainConfig, shards: list[Path]) -> str | None:
    """Why the segment may not start, or None."""
    if not shards:
        return "no training shards were given"
    import torch

    if torch.cuda.is_available():
        want = machine_block()["long_run_platform"]
        if platform_kind() != want:
            return f"this machine runs {platform_kind()} and the protocol's amendment 1 requires {want} for runs on the card"
    if args.max_minutes > MAX_MINUTES:
        return f"--max-minutes may not exceed {MAX_MINUTES}"
    if torch.cuda.is_available():
        pinned = machine_block().get("long_run_software") or {}
        software = {"torch": base_version(torch.__version__), "triton_windows": installed_triton()}
        for name, version in software.items():
            if version != pinned.get(name):
                return (f"this machine has {name.replace('_', '-')} {version} and the protocol's amendment 5 requires "
                        f"{pinned.get(name)} for runs on the card")
    from slm.train import ShardLoader

    have = ShardLoader(shards, cfg.micro_batch, cfg.model.block_size, cfg.seed).micro_batches()
    need = cfg.total_steps * cfg.accumulation
    if have < need:
        return f"the shards hold {have} micro batches and the run needs {need}"
    if args.lock_file:
        blocker = lock_blocker(args.lock_file, args.job_name, args.defer_to)
        if blocker:
            return blocker
    if args.idle_minutes > 0:
        if in_console_session() is not True:
            return "this process does not run in the console session, so the last input time would mislead"
        idle = idle_seconds()
        if idle is None:
            return "the last input time cannot be read here"
        if idle < args.idle_minutes * 60:
            return f"the machine's user was active {idle / 60:.1f} minutes ago"
    return blocking_process(args.block_process)


def weight_steps(total_steps: int) -> frozenset[int]:
    """The protocol's induction schedule up to the run's last step, and the last step itself."""
    return frozenset(s for s in induction_checkpoint_steps() if s <= total_steps) | {total_steps}


def write_run_results(checkpoint: Path, name: str, log, *, rebuild: bool = False) -> bool:
    """Write results/<name>.json from a finished checkpoint, and say whether a file was written.

    With `rebuild` the stop reasons that name something on the machine are
    reduced to their kind and the file records the commit doing it, which
    must have no change to tracked files.
    """
    if (RESULTS_DIR / f"{name}.json").exists():
        if rebuild:
            log(f"no results file: {RESULTS_DIR / f'{name}.json'} already exists")
        return False
    try:
        rebuilt_by = None
        if rebuild:
            rebuilt_by, dirty = git_revision()
            if dirty:
                raise ValueError("tracked files differ from the commit, so it would not name the code that ran")
        payload, environment = run_results(checkpoint, rebuilt_by=rebuilt_by)
        path = write_results(name, payload, environment=environment, results_dir=RESULTS_DIR)
    except (ValueError, RuntimeError) as exc:  # git_revision raises RuntimeError when git cannot be read
        log(f"no results file: {exc}")
        return False
    log(f"results {'rebuilt' if rebuild else 'written'} to {path}")
    return True


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", choices=sorted(SIZES), required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shards", type=Path, nargs="+", required=True,
                    help="training shards, or a folder of them, which the seed puts in order")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--lock-file", type=Path)
    ap.add_argument("--job-name", default="small-lm-study")
    ap.add_argument("--defer-to", action="append", default=[], help="a job whose waiting line goes first")
    ap.add_argument("--idle-minutes", type=float, default=20.0)
    ap.add_argument("--block-process", action="append", default=[], help="an image name that keeps the run from starting")
    ap.add_argument("--max-minutes", type=float, default=float(MAX_MINUTES))
    ap.add_argument("--log-file", type=Path, help="append every line here as well, for runs with no console")
    ap.add_argument("--val-shard", type=Path, help="the validation shard, for the loss every 250 steps and at the end")
    ap.add_argument("--weights-dir", type=Path, help="where the bfloat16 weights of the induction schedule go")
    ap.add_argument("--results-name", help="name of the results file, by default train-<size>-seed<seed>-steps<steps>")
    ap.add_argument("--rebuild-results", action="store_true",
                    help="write the results file of a finished run whose segments named what stopped them, and train nothing")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_name = args.results_name or f"train-{args.size}-seed{args.seed}-steps{args.steps}"

    def log(line: str) -> None:
        stamped = f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}"
        if sys.stdout is not None:
            print(stamped, flush=True)
        if args.log_file:
            with open(args.log_file, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(stamped + "\n")

    cfg = TrainConfig(model=SIZES[args.size], total_steps=args.steps, seed=args.seed, compile=args.compile)
    shards = shard_paths(list(args.shards))
    try:
        done = finished_step(args.checkpoint, cfg, shards)
    except BaseException as exc:
        log(f"error: {exc!r}")
        raise
    if args.rebuild_results:
        if done is None:
            log("no results file: the checkpoint does not hold the finished run these arguments describe")
            return 1
        return FINISHED if write_run_results(args.checkpoint, results_name, log, rebuild=True) else 1
    if done is not None:
        log(f"already finished at step {done}, nothing to do")
        write_run_results(args.checkpoint, results_name, log)
        return FINISHED
    why_not = preflight(args, cfg, shards)
    if why_not:
        log(f"not started: {why_not}")
        return NOT_STARTED
    # The stop rule starts its clock and its input watch before anything slow happens.
    stop = StopRule(max_seconds=args.max_minutes * 60, idle=idle_seconds if args.idle_minutes > 0 else None,
                    blocked=lambda: segment_blocker(args, log))
    if args.lock_file:
        append_lock(args.lock_file, "busy", args.job_name, f"training segment {args.size} to step {args.steps}")
    try:
        environment = environment_record()
        records = RunRecords(val_shard=args.val_shard, weights_dir=args.weights_dir,
                             weight_steps=weight_steps(args.steps) if args.weights_dir else frozenset())
        trainer = Trainer(cfg, shards)
        why = run_segment(trainer, args.checkpoint, stop, log=log, records=records, environment=environment)
    except BaseException as exc:
        log(f"error: {exc!r}")
        raise
    finally:
        if args.lock_file:
            append_lock(args.lock_file, "free", args.job_name, "training segment done")
    if why != "finished":
        return STOPPED
    write_run_results(args.checkpoint, results_name, log)
    return FINISHED


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
