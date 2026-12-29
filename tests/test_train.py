import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from slm.data.shards import write_shard
from slm.machine import append_lock, idle_seconds, lock_blocker, parse_lock
from slm.model import GPTConfig
from slm.train import OutOfData, ShardLoader, StopRule, TrainConfig, Trainer, learning_rate, run_segment

REPO_ROOT = Path(__file__).resolve().parents[1]
TINY = GPTConfig(block_size=32, vocab_size=96, n_layer=2, n_head=2, n_embd=32)


def tiny_cfg(steps=8):
    return TrainConfig(model=TINY, total_steps=steps, batch_tokens=4 * 32 * 2, micro_batch=4,
                       max_lr=3e-3, warmup_frac=0.25, seed=7)


@pytest.fixture
def shards(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(2):
        tokens = rng.integers(0, 95, size=1500)
        tokens[::50] = 95  # stands in for the document separator of the tiny vocabulary
        paths.append(tmp_path / f"train_{i}.bin")
        write_shard(paths[-1], tokens)
    return paths


def test_learning_rate_warms_up_linearly_and_decays_to_zero_by_cosine():
    cfg = TrainConfig(total_steps=1000, warmup_frac=0.1, max_lr=1.0)
    assert learning_rate(0, cfg) == pytest.approx(0.01)
    assert learning_rate(99, cfg) == pytest.approx(1.0)
    assert learning_rate(100, cfg) == pytest.approx(1.0)
    assert learning_rate(550, cfg) == pytest.approx(0.5)
    assert learning_rate(1000, cfg) == pytest.approx(0.0, abs=1e-12)
    assert TrainConfig().warmup_steps == 700  # 3.71% of 18,865 steps, as in the reference run


def test_weight_decay_falls_on_matrices_and_embeddings_only(shards):
    t = Trainer(tiny_cfg(), shards, device="cpu")
    decay, no_decay = t.optimizer.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() == 2 for p in decay["params"]) and all(p.dim() == 1 for p in no_decay["params"])
    assert any(p is t.model.wte.weight for p in decay["params"])


def test_loader_follows_the_seed_and_resumes_where_it_was(shards):
    a = ShardLoader(shards, 4, 32, seed=7)
    assert a.micro_batches() == 22  # 46 sequences of 33 tokens per shard, 11 micro batches of 4
    batches = [a.next() for _ in range(22)]
    with pytest.raises(OutOfData):  # data is never read twice
        a.next()
    b = ShardLoader(shards, 4, 32, seed=7)
    for _ in range(10):
        b.next()
    c = ShardLoader(shards, 4, 32, seed=7)
    c.load_state(b.state())
    for x, y in batches[10:]:
        cx, cy = c.next()
        assert torch.equal(cx, x) and torch.equal(cy, y)
    x, y = batches[0]
    assert torch.equal(x[:, 1:], y[:, :-1])
    seen = {tuple(row.tolist()) for x, _ in batches for row in x}
    assert len(seen) == 88  # every sequence used once
    other = ShardLoader(shards, 4, 32, seed=8).next()[0]
    assert not torch.equal(other, batches[0][0])


def test_a_stopped_and_resumed_run_matches_an_unbroken_one(shards, tmp_path):
    import random

    whole = Trainer(tiny_cfg(), shards, device="cpu")
    for _ in range(8):
        whole.train_step()
    from slm.train import rng_state, set_rng_state

    saved = rng_state()
    whole_rng = (torch.rand(4), np.random.rand(), random.random())
    set_rng_state(saved)

    ckpt = tmp_path / "ckpt.pt"
    first = Trainer(tiny_cfg(), shards, device="cpu")
    ticks = iter(range(100))
    stop_after_3 = StopRule(max_seconds=3, clock=lambda: next(ticks))
    assert run_segment(first, ckpt, stop_after_3, log=lambda s: None) == "segment time is up"
    assert first.step == 3

    second = Trainer(tiny_cfg(), shards, device="cpu")
    torch.rand(100), np.random.rand(7), __import__("random").random()  # move every generator on
    assert run_segment(second, ckpt, StopRule(max_seconds=1e9), log=lambda s: None) == "finished"
    assert second.step == 8
    assert second.losses == whole.losses
    for p, q in zip(second.model.parameters(), whole.model.parameters()):
        assert torch.equal(p, q)
    import random

    # Training draws no random numbers, so the generators of both runs stand where
    # the checkpoint left them only if it restored them.
    assert torch.equal(torch.rand(4), (whole_state := whole_rng)[0])
    assert np.random.rand() == whole_state[1] and random.random() == whole_state[2]


def test_a_checkpoint_from_another_configuration_is_refused(shards, tmp_path):
    t = Trainer(tiny_cfg(), shards, device="cpu")
    t.save(tmp_path / "c.pt")
    other = Trainer(tiny_cfg(steps=9), shards, device="cpu")
    with pytest.raises(ValueError, match="different configuration"):
        other.load(tmp_path / "c.pt")
    swapped = Trainer(tiny_cfg(), shards[::-1], device="cpu")
    with pytest.raises(ValueError, match="different shards"):
        swapped.load(tmp_path / "c.pt")


def test_input_from_the_user_stops_the_segment_after_the_current_step(shards, tmp_path):
    idle = iter([1000.0, 1001.0, 0.4])
    clock = iter(range(100))
    stop = StopRule(max_seconds=1e9, idle=lambda: next(idle), clock=lambda: next(clock))
    t = Trainer(tiny_cfg(), shards, device="cpu")
    assert run_segment(t, tmp_path / "c.pt", stop, log=lambda s: None) == "the machine's user is back"
    assert t.step == 3 and (tmp_path / "c.pt").exists()


def test_a_process_that_starts_mid_segment_stops_it(shards, tmp_path):
    clock = iter(range(0, 1000, 20))
    found = iter([None, "game.exe is running"])
    stop = StopRule(max_seconds=1e9, blocked=lambda: next(found), blocked_every=30, clock=lambda: next(clock))
    t = Trainer(tiny_cfg(), shards, device="cpu")
    assert run_segment(t, tmp_path / "c.pt", stop, log=lambda s: None) == "game.exe is running"
    assert t.step == 4  # checked at 40 and 80 seconds of a fake clock that moves 20 per step


def test_unreadable_idle_time_stops_the_segment(shards, tmp_path):
    stop = StopRule(max_seconds=1e9, idle=lambda: None)
    t = Trainer(tiny_cfg(), shards, device="cpu")
    assert run_segment(t, tmp_path / "c.pt", stop, log=lambda s: None) == "the machine's user is back"
    assert t.step == 1


def test_lock_rules(tmp_path):
    lock = tmp_path / "heavy.lock"
    now = datetime(2026, 12, 23, 12, 0)
    assert lock_blocker(lock, "me", now=now) is None
    lock.write_text("busy other 2026-12-23 11:00 CST a benchmark\nbusy me 2026-12-23 11:30\n", encoding="utf-8")
    assert "other holds" in lock_blocker(lock, "me", now=now)
    lock.write_text("busy other 2026-12-23 09:00 CST\nwaiting first 2026-12-23 11:50 CST tests\n", encoding="utf-8")
    assert lock_blocker(lock, "me", now=now) is None
    assert "first has been waiting" in lock_blocker(lock, "me", defer_to=["first"], now=now)
    lock.write_text("waiting first 2026-12-23 11:50\nbusy first 2026-12-23 11:51\nfree first 2026-12-23 11:55\n", encoding="utf-8")
    assert lock_blocker(lock, "me", defer_to=["first"], now=now) is None
    before = lock.read_text(encoding="utf-8")
    append_lock(lock, "busy", "me", "training", now=now)
    append_lock(lock, "free", "me", "done", now=now)
    assert lock.read_text(encoding="utf-8").startswith(before)
    assert [(line.state, line.job) for line in parse_lock(lock.read_text(encoding="utf-8"))][-2:] == [
        ("busy", "me"), ("free", "me")]


def test_a_waiting_line_holds_for_45_minutes_unless_renewed(tmp_path):
    lock = tmp_path / "heavy.lock"
    lock.write_text("waiting first 2026-12-24 14:00 CST tests\n", encoding="utf-8")
    assert "first has been waiting since 14:00" in lock_blocker(lock, "me", defer_to=["first"], now=datetime(2026, 12, 24, 14, 44))
    assert lock_blocker(lock, "me", defer_to=["first"], now=datetime(2026, 12, 24, 14, 45)) is None
    lock.write_text(lock.read_text(encoding="utf-8") + "waiting first 2026-12-24 14:40 CST tests again\n", encoding="utf-8")
    assert "first has been waiting since 14:40" in lock_blocker(lock, "me", defer_to=["first"], now=datetime(2026, 12, 24, 15, 0))
    assert lock_blocker(lock, "me", defer_to=["first"], now=datetime(2026, 12, 24, 15, 25)) is None


def test_quiet_timing_rules(tmp_path):
    from slm.machine import quiet_timing_blocker

    lock = tmp_path / "heavy.lock"
    now = datetime(2026, 12, 24, 15, 0)
    assert quiet_timing_blocker(lock, "me", now=now) is None
    lock.write_text("busy me 2026-12-24 14:30 CST training segment S1 to step 1158\n"
                    "waiting timer 2026-12-24 14:50 CST quiet timing of the decode step\n", encoding="utf-8")
    assert quiet_timing_blocker(lock, "me", now=now) is None  # a waiting line asks for nothing yet
    lock.write_text(lock.read_text(encoding="utf-8")
                    + "busy timer 2026-12-24 14:50 CST Quiet Timing of the decode step, 1 process\n", encoding="utf-8")
    assert quiet_timing_blocker(lock, "me", now=now) == "timer asked for quiet timing at 14:50"
    assert quiet_timing_blocker(lock, "timer", now=now) is None  # never for its own line
    assert quiet_timing_blocker(lock, "me", now=datetime(2026, 12, 24, 15, 9, 59)) is not None
    assert quiet_timing_blocker(lock, "me", now=datetime(2026, 12, 24, 15, 10)) is None  # 20 minutes have passed
    # Later lines of other jobs, and a later waiting line of the same job, leave the turn standing.
    quiet = lock.read_text(encoding="utf-8")
    lock.write_text(quiet + "busy other 2026-12-24 14:52 CST card checks\nfree me 2026-12-24 14:53 CST segment done\n"
                    "waiting timer 2026-12-24 14:54 CST quiet timing again\n", encoding="utf-8")
    assert quiet_timing_blocker(lock, "me", now=now) == "timer asked for quiet timing at 14:50"
    freed = quiet + "free timer 2026-12-24 14:56 CST timing done\n"
    lock.write_text(freed, encoding="utf-8")
    assert quiet_timing_blocker(lock, "me", now=now) is None
    lock.write_text(freed + "busy other 2026-12-24 14:58 CST card checks, 4 processes\n", encoding="utf-8")
    assert quiet_timing_blocker(lock, "me", now=now) is None  # an ordinary busy line does not stop a running segment
    # A lock file that cannot be read stops a running segment, which saves first.
    assert "cannot be read" in quiet_timing_blocker(tmp_path, "me", now=now)  # a folder in place of the file


def test_a_quiet_timing_line_holds_the_lock_for_20_minutes_not_two_hours(tmp_path):
    lock = tmp_path / "heavy.lock"
    lock.write_text("busy timer 2026-12-24 14:50 CST quiet timing of the decode step\n"
                    "busy other 2026-12-24 13:30 CST card checks\n", encoding="utf-8")
    assert "timer holds" in lock_blocker(lock, "me", now=datetime(2026, 12, 24, 15, 9))
    assert "other holds" in lock_blocker(lock, "me", now=datetime(2026, 12, 24, 15, 10))  # the ordinary line still holds
    lock.write_text("busy timer 2026-12-24 14:50 CST quiet timing of the decode step\n", encoding="utf-8")
    assert lock_blocker(lock, "me", now=datetime(2026, 12, 24, 15, 10)) is None


def test_a_quiet_timing_line_stops_a_running_segment_and_the_next_start_waits(shards, tmp_path, big_shard, capsys):
    import argparse

    mod = load_script()
    lock = tmp_path / "heavy.lock"
    args = argparse.Namespace(block_process=[], lock_file=lock, job_name="small-lm-study")
    assert mod.segment_blocker(args, print) is None
    lock.write_text(f"busy small-lm-study {datetime.now():%Y-%m-%d %H:%M} CST training segment S1 to step 1158\n"
                    f"busy timer {datetime.now():%Y-%m-%d %H:%M} CST quiet timing of the kernels\n", encoding="utf-8")
    clock = iter(range(0, 1000, 20))
    stop = StopRule(max_seconds=1e9, blocked=lambda: mod.segment_blocker(args, print), blocked_every=30,
                    clock=lambda: next(clock))
    t = Trainer(tiny_cfg(), shards, device="cpu")
    why = run_segment(t, tmp_path / "c.pt", stop, log=lambda s: None)
    assert why == "another job asked for quiet timing"
    assert t.step == 2 and (tmp_path / "c.pt").exists()  # the first check comes 40 seconds in on the fake clock
    # A game still wins, and without a lock file only the game counts.
    mod.running_processes = lambda: {"game.exe"}
    assert mod.segment_blocker(argparse.Namespace(block_process=["Game.exe"], lock_file=lock,
                                                  job_name="small-lm-study"), print) == mod.PROCESS_STOP
    assert mod.segment_blocker(argparse.Namespace(block_process=[], lock_file=None, job_name="x"), print) is None
    # Once the segment has freed its own line, the next start of the task waits while the quiet timing line holds,
    # through lock_blocker, which held any busy line before this change too.
    lock.write_text(lock.read_text(encoding="utf-8")
                    + f"free small-lm-study {datetime.now():%Y-%m-%d %H:%M} CST training segment done\n", encoding="utf-8")
    assert run_script(mod, tmp_path, big_shard, "--lock-file", str(lock), "--idle-minutes", "0") == mod.NOT_STARTED
    assert "timer holds the lock" in capsys.readouterr().out


def test_a_stopped_segment_records_the_kind_of_stop_and_only_the_log_names_what_stopped_it(shards, tmp_path,
                                                                                          monkeypatch):
    import argparse

    mod = load_script()
    lines: list[str] = []
    lock = tmp_path / "heavy.lock"
    args = argparse.Namespace(block_process=["Game.exe"], lock_file=lock, job_name="small-lm-study")

    def segment(checkpoint):
        clock = iter(range(0, 1000, 20))
        stop = StopRule(max_seconds=1e9, blocked=lambda: mod.segment_blocker(args, lines.append), blocked_every=30,
                        clock=lambda: next(clock))
        t = Trainer(tiny_cfg(), shards, device="cpu")
        why = run_segment(t, tmp_path / checkpoint, stop, log=lines.append)
        return why, json.dumps(t.history["segments"])

    # The results file is built from the segment records, so a game's name must not reach them.
    monkeypatch.setattr(mod, "running_processes", lambda: {"game.exe", "python.exe"})
    why, record = segment("a.pt")
    assert "game" not in record.lower()
    assert why == "a process named by --block-process is running"
    assert "stop check: game.exe is running" in lines
    # Nor the name of another job on the lock.
    monkeypatch.setattr(mod, "running_processes", lambda: {"python.exe"})
    lock.write_text(f"busy timer {datetime.now():%Y-%m-%d %H:%M} CST quiet timing of the kernels\n", encoding="utf-8")
    why, record = segment("b.pt")
    assert "timer" not in record
    assert why == "another job asked for quiet timing"
    assert any(line.startswith("stop check: timer asked for quiet timing at ") for line in lines)
    # A list or a lock that cannot be read names nothing and is recorded as it is.
    monkeypatch.setattr(mod, "running_processes", lambda: None)
    assert mod.segment_blocker(args, print) == "the process list cannot be read"
    monkeypatch.setattr(mod, "running_processes", lambda: set())
    lock.unlink()
    lock.mkdir()
    found = mod.segment_blocker(args, print)
    assert found.startswith("the lock file cannot be read (")
    from slm.train import publishable_reason

    assert publishable_reason(found) and publishable_reason(mod.PROCESS_STOP) and publishable_reason(mod.QUIET_STOP)
    assert not publishable_reason("game.exe is running") and not publishable_reason("the lock file cannot be read (a b)")


def load_script():
    spec = importlib.util.spec_from_file_location("train_script", REPO_ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_script"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.modules["train_script"]
    return mod


@pytest.fixture
def big_shard(tmp_path):
    path = tmp_path / "big_train_000001.bin"
    write_shard(path, np.random.default_rng(1).integers(0, 50_000, size=600_000))
    return path  # 36 micro batches of 16 sequences, enough for one step of 32


def run_script(mod, tmp_path, shard, *extra):
    return mod.main(["--size", "S1", "--steps", "1", "--shards", str(shard), "--checkpoint",
                     str(tmp_path / "c.pt"), *extra])


def test_the_script_does_not_start_while_another_job_holds_the_lock(tmp_path, big_shard, capsys):
    mod = load_script()
    lock = tmp_path / "heavy.lock"
    lock.write_text(f"busy other {datetime.now():%Y-%m-%d %H:%M} CST\n", encoding="utf-8")
    assert run_script(mod, tmp_path, big_shard, "--lock-file", str(lock), "--idle-minutes", "0") == mod.NOT_STARTED
    assert "other holds the lock" in capsys.readouterr().out
    assert not (tmp_path / "c.pt").exists()
    # The one line it appends is its own waiting line, since only another job's busy line holds it back.
    assert [(line.state, line.job) for line in parse_lock(lock.read_text(encoding="utf-8"))] == [
        ("busy", "other"), ("waiting", "small-lm-study")]


def test_keep_place_waits_only_when_the_job_wants_the_turn(tmp_path):
    from slm.machine import holds_waiting_line, keep_place

    lock = tmp_path / "heavy.lock"
    lock.write_text("busy other 2026-12-25 10:00 CST card checks\n", encoding="utf-8")
    lines = lambda: [(line.state, line.job, f"{line.when:%H:%M}") for line in parse_lock(lock.read_text(encoding="utf-8"))]
    # A job with no waiting line of its own appends nothing when it does not want the turn.
    assert keep_place(lock, "me", False, "gives its place back", now=datetime(2026, 12, 25, 10, 5)) is None
    assert lines() == [("busy", "other", "10:00")]
    # A job that wants the turn appends one waiting line, and the next try renews it with a new line.
    assert keep_place(lock, "me", True, "training", now=datetime(2026, 12, 25, 10, 10)) == "waiting"
    assert keep_place(lock, "me", True, "training", now=datetime(2026, 12, 25, 10, 25)) == "waiting"
    assert lines()[1:] == [("waiting", "me", "10:10"), ("waiting", "me", "10:25")]
    # Once the other job is done, a job that defers to it sees the renewed line, which holds 45 minutes from the renewal.
    append_lock(lock, "free", "other", "card checks done", now=datetime(2026, 12, 25, 10, 30))
    assert "me has been waiting since 10:25" in lock_blocker(lock, "reader", defer_to=["me"], now=datetime(2026, 12, 25, 11, 9))
    assert holds_waiting_line(lock, "me", now=datetime(2026, 12, 25, 11, 9))
    assert not holds_waiting_line(lock, "me", now=datetime(2026, 12, 25, 11, 10))
    assert not holds_waiting_line(lock, "other", now=datetime(2026, 12, 25, 10, 30))  # a busy line is not a place in line
    # When it no longer wants the turn, one free line gives the place back and later tries append nothing.
    assert keep_place(lock, "me", False, "gives its place back", now=datetime(2026, 12, 25, 10, 40)) == "free"
    assert keep_place(lock, "me", False, "gives its place back", now=datetime(2026, 12, 25, 10, 55)) is None
    assert lines()[4:] == [("free", "me", "10:40")]
    assert lock_blocker(lock, "reader", defer_to=["me"], now=datetime(2026, 12, 25, 10, 41)) is None
    # A waiting line that has lapsed holds nobody, so there is nothing to give back.
    assert keep_place(lock, "me", True, "training", now=datetime(2026, 12, 25, 11, 0)) == "waiting"
    assert keep_place(lock, "me", False, "gives its place back", now=datetime(2026, 12, 25, 11, 45)) is None
    assert lines()[-1] == ("waiting", "me", "11:00")
    assert not holds_waiting_line(tmp_path / "missing.lock", "me")


def test_a_start_held_back_by_a_busy_line_alone_writes_a_waiting_line_and_renews_it(tmp_path, big_shard, capsys):
    mod = load_script()
    lock = tmp_path / "heavy.lock"
    lock.write_text(f"busy other {datetime.now():%Y-%m-%d %H:%M} CST card checks\n", encoding="utf-8")
    for _ in range(2):
        assert run_script(mod, tmp_path, big_shard, "--lock-file", str(lock), "--idle-minutes", "0") == mod.NOT_STARTED
        out = capsys.readouterr().out
        assert "not started: other holds the lock" in out and "wrote a waiting line to the lock file" in out
    lines = parse_lock(lock.read_text(encoding="utf-8"))
    assert [(line.state, line.job) for line in lines] == [
        ("busy", "other"), ("waiting", "small-lm-study"), ("waiting", "small-lm-study")]
    assert lines[-1].note.endswith("training segment S1 to step 1, up to 110 minutes")
    append_lock(lock, "free", "other", "card checks done")
    assert "small-lm-study has been waiting since" in lock_blocker(lock, "reader", defer_to=["small-lm-study"])
    # A waiting line of a job it defers to holds it back as well, and then it appends nothing and keeps its place.
    queued = lock.read_text(encoding="utf-8") + f"waiting first {datetime.now():%Y-%m-%d %H:%M} CST tests\n"
    lock.write_text(queued, encoding="utf-8")
    assert run_script(mod, tmp_path, big_shard, "--lock-file", str(lock), "--idle-minutes", "0",
                      "--defer-to", "first") == mod.NOT_STARTED
    assert "first has been waiting since" in (out := capsys.readouterr().out) and "wrote" not in out
    assert lock.read_text(encoding="utf-8") == queued
    assert not (tmp_path / "c.pt").exists()


def test_a_lock_file_that_cannot_be_written_still_ends_a_refused_start_with_4(tmp_path, big_shard, monkeypatch, capsys):
    mod = load_script()
    lock = tmp_path / "heavy.lock"
    lock.write_text(f"busy other {datetime.now():%Y-%m-%d %H:%M} CST card checks\n", encoding="utf-8")

    def refuse(*args, **kwargs):
        raise PermissionError("the file is open elsewhere")

    monkeypatch.setattr(mod, "keep_place", refuse)
    assert run_script(mod, tmp_path, big_shard, "--lock-file", str(lock), "--idle-minutes", "0") == mod.NOT_STARTED
    assert "the lock file could not be written (PermissionError)" in capsys.readouterr().out


def test_a_start_held_back_by_input_or_a_game_writes_no_waiting_line(tmp_path, big_shard, monkeypatch, capsys):
    mod = load_script()
    lock = tmp_path / "heavy.lock"
    busy = f"busy other {datetime.now():%Y-%m-%d %H:%M} CST card checks\n"
    lock.write_text(busy, encoding="utf-8")
    monkeypatch.setattr(mod, "in_console_session", lambda: True)
    monkeypatch.setattr(mod, "idle_seconds", lambda: 30.0)  # the user is at the machine
    monkeypatch.setattr(mod, "running_processes", lambda: set())
    with_input = ("--lock-file", str(lock), "--idle-minutes", "20")
    with_game = ("--lock-file", str(lock), "--idle-minutes", "0", "--block-process", "Game.exe")
    # When the lock and the user's input both hold it back, the log names both and the lock file is left alone.
    assert run_script(mod, tmp_path, big_shard, *with_input) == mod.NOT_STARTED
    assert "other holds the lock since" in (out := capsys.readouterr().out) and "user was active 0.5 minutes ago" in out
    assert "wrote" not in out and lock.read_text(encoding="utf-8") == busy
    # The lock and a game both hold it back.
    monkeypatch.setattr(mod, "running_processes", lambda: {"game.exe"})
    assert run_script(mod, tmp_path, big_shard, *with_game) == mod.NOT_STARTED
    assert "game.exe is running" in capsys.readouterr().out and lock.read_text(encoding="utf-8") == busy
    # Too little data for the run holds it back before the lock is read.
    assert mod.main(["--size", "S1", "--steps", "2", "--shards", str(big_shard), "--checkpoint", str(tmp_path / "c.pt"),
                     "--lock-file", str(lock), "--idle-minutes", "0"]) == mod.NOT_STARTED
    assert "the run needs 64" in capsys.readouterr().out and lock.read_text(encoding="utf-8") == busy
    # With the game closed the busy line alone holds it back, so it waits. A setup refusal leaves that place alone.
    # When the game starts again it gives its place back with one free line, and the next try, with the lock free
    # and the user at the machine, appends nothing.
    monkeypatch.setattr(mod, "running_processes", lambda: set())
    assert run_script(mod, tmp_path, big_shard, *with_game) == mod.NOT_STARTED
    waiting = lock.read_text(encoding="utf-8")
    assert mod.main(["--size", "S1", "--steps", "2", "--shards", str(big_shard), "--checkpoint", str(tmp_path / "c.pt"),
                     "--lock-file", str(lock), "--idle-minutes", "0"]) == mod.NOT_STARTED
    assert lock.read_text(encoding="utf-8") == waiting
    monkeypatch.setattr(mod, "running_processes", lambda: {"game.exe"})
    assert run_script(mod, tmp_path, big_shard, *with_game) == mod.NOT_STARTED
    assert "wrote a free line to the lock file" in capsys.readouterr().out
    lines = parse_lock(lock.read_text(encoding="utf-8"))
    assert [(line.state, line.job) for line in lines] == [
        ("busy", "other"), ("waiting", "small-lm-study"), ("free", "small-lm-study")]
    assert lines[-1].note.endswith("gives its place back, game.exe is running")
    lock.write_text(lock.read_text(encoding="utf-8")
                    + f"free other {datetime.now():%Y-%m-%d %H:%M} CST card checks done\n", encoding="utf-8")
    freed = lock.read_text(encoding="utf-8")
    assert run_script(mod, tmp_path, big_shard, *with_input) == mod.NOT_STARTED
    assert "not started: the machine's user was active" in capsys.readouterr().out
    assert lock.read_text(encoding="utf-8") == freed
    assert not (tmp_path / "c.pt").exists()


def test_the_script_refuses_while_a_named_process_runs(tmp_path, big_shard, monkeypatch, capsys):
    mod = load_script()
    monkeypatch.setattr(mod, "running_processes", lambda: {"game.exe", "python.exe"})
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "0", "--block-process", "Game.exe") == mod.NOT_STARTED
    assert "game.exe is running" in capsys.readouterr().out


def test_the_script_refuses_while_the_user_is_active_or_outside_the_console(tmp_path, big_shard, monkeypatch, capsys):
    mod = load_script()
    monkeypatch.setattr(mod, "in_console_session", lambda: True)
    monkeypatch.setattr(mod, "idle_seconds", lambda: 60.0)
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "20") == mod.NOT_STARTED
    assert "active 1.0 minutes ago" in capsys.readouterr().out
    monkeypatch.setattr(mod, "in_console_session", lambda: False)
    monkeypatch.setattr(mod, "idle_seconds", lambda: 3600.0)
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "20") == mod.NOT_STARTED
    assert "console session" in capsys.readouterr().out


def test_the_script_refuses_a_run_on_the_card_outside_the_protocol_platform(tmp_path, big_shard, monkeypatch, capsys):
    mod = load_script()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "platform_kind", lambda: "wsl2")
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "0") == mod.NOT_STARTED
    assert "runs wsl2 and the protocol's amendment 1 requires native-windows" in capsys.readouterr().out
    assert not (tmp_path / "c.pt").exists()
    # A run on the CPU is not held to the platform, so the next rule is the one that refuses.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "0", "--max-minutes", "111") == mod.NOT_STARTED
    assert "may not exceed 110" in capsys.readouterr().out
    # On the card under native Windows the platform rule passes too.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "platform_kind", lambda: "native-windows")
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "0", "--max-minutes", "111") == mod.NOT_STARTED
    assert "may not exceed 110" in capsys.readouterr().out


def test_the_script_refuses_a_run_on_the_card_with_other_software(tmp_path, big_shard, monkeypatch, capsys):
    mod = load_script()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "platform_kind", lambda: "native-windows")
    monkeypatch.setattr(mod, "installed_triton", lambda: "3.9.0.post30")
    monkeypatch.setattr(torch, "__version__", "2.16.0+cu132")
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "0") == mod.NOT_STARTED
    assert "has torch 2.16.0 and the protocol's amendment 5 requires 2.15.0" in capsys.readouterr().out
    monkeypatch.setattr(torch, "__version__", "2.15.0+cu132")
    monkeypatch.setattr(mod, "installed_triton", lambda: None)
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "0") == mod.NOT_STARTED
    assert "has triton-windows None and the protocol's amendment 5 requires 3.9.0.post30" in capsys.readouterr().out
    # With the pinned pair the next rule is the one that refuses.
    monkeypatch.setattr(mod, "installed_triton", lambda: "3.9.0.post30")
    assert mod.main(["--size", "S1", "--steps", "2", "--shards", str(big_shard), "--checkpoint",
                     str(tmp_path / "c.pt"), "--idle-minutes", "0"]) == mod.NOT_STARTED
    assert "hold 36 micro batches and the run needs 64" in capsys.readouterr().out
    assert not (tmp_path / "c.pt").exists()


def test_the_script_refuses_too_little_data_and_too_long_a_segment(tmp_path, big_shard, capsys):
    mod = load_script()
    assert mod.main(["--size", "S1", "--steps", "2", "--shards", str(big_shard), "--checkpoint",
                     str(tmp_path / "c.pt"), "--idle-minutes", "0"]) == mod.NOT_STARTED
    assert "hold 36 micro batches and the run needs 64" in capsys.readouterr().out
    assert run_script(mod, tmp_path, big_shard, "--idle-minutes", "0", "--max-minutes", "111") == mod.NOT_STARTED
    assert "may not exceed 110" in capsys.readouterr().out
    assert mod.shard_paths([big_shard.parent]) == [big_shard]


def test_a_finished_checkpoint_exits_at_once_and_leaves_the_lock_alone(tmp_path, big_shard, monkeypatch, capsys):
    from dataclasses import asdict

    mod = load_script()
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path / "results")
    cfg = mod.TrainConfig(model=mod.SIZES["S1"], total_steps=1, seed=0)
    lock = tmp_path / "heavy.lock"
    busy = f"busy other {datetime.now():%Y-%m-%d %H:%M} CST\n"
    lock.write_text(busy, encoding="utf-8")
    monkeypatch.setattr(mod, "in_console_session", lambda: True)
    monkeypatch.setattr(mod, "idle_seconds", lambda: 0.0)  # the user is at the machine
    args = ("--lock-file", str(lock), "--idle-minutes", "20")

    # A checkpoint one step short of the end goes through every check and is refused by the lock.
    from slm.data.shards import read_header

    written = [(big_shard.name, read_header(big_shard))]
    torch.save({"config": asdict(cfg), "step": 0, "shards": written}, tmp_path / "c.pt")
    assert run_script(mod, tmp_path, big_shard, *args) == mod.NOT_STARTED
    assert "other holds the lock" in capsys.readouterr().out

    # The same configuration at its last step returns 0 before any check.
    torch.save({"config": asdict(cfg), "step": 1, "shards": written}, tmp_path / "c.pt")
    assert run_script(mod, tmp_path, big_shard, *args) == mod.FINISHED
    assert "already finished at step 1" in capsys.readouterr().out
    assert lock.read_text(encoding="utf-8") == busy

    # A finished checkpoint of another configuration is not taken for this one.
    torch.save({"config": asdict(mod.TrainConfig(model=mod.SIZES["S1"], total_steps=1, seed=1)), "step": 1,
                "shards": written}, tmp_path / "c.pt")
    assert run_script(mod, tmp_path, big_shard, *args) == mod.NOT_STARTED
    assert lock.read_text(encoding="utf-8") == busy

    # Nor is one written over other shards.
    torch.save({"config": asdict(cfg), "step": 1, "shards": [(big_shard.name, 1)]}, tmp_path / "c.pt")
    assert run_script(mod, tmp_path, big_shard, *args) == mod.NOT_STARTED

    # A file that cannot be read is logged before the error ends the script.
    (tmp_path / "c.pt").write_bytes(b"not a checkpoint")
    log_file = tmp_path / "run.log"
    with pytest.raises(Exception):
        run_script(mod, tmp_path, big_shard, *args, "--log-file", str(log_file))
    assert "error:" in log_file.read_text(encoding="utf-8")
    assert lock.read_text(encoding="utf-8") == busy


@pytest.mark.skipif(sys.platform != "win32", reason="the last input time is read only on Windows")
def test_idle_time_reads_on_windows():
    idle = idle_seconds()
    assert idle is not None and idle >= 0


@pytest.mark.gpu
def test_a_segment_trains_and_resumes_on_the_gpu(shards, tmp_path):
    cfg = tiny_cfg(steps=4)
    t = Trainer(cfg, shards, device="cuda")
    run_segment(t, tmp_path / "c.pt", StopRule(max_seconds=1e9), log=lambda s: None)
    assert t.step == 4 and all(np.isfinite(t.losses))
    again = Trainer(tiny_cfg(steps=4), shards, device="cuda")
    again.load(tmp_path / "c.pt")
    assert again.step == 4 and again.losses == t.losses and again.loader.state() == t.loader.state()


def test_validation_loss_is_the_mean_over_the_first_tokens_in_order(shards):
    from slm.train import validation_loss

    t = Trainer(tiny_cfg(), shards, device="cpu")
    got = validation_loss(t.model, shards[0], tokens=32 * 10, batch=4, device="cpu")
    from slm.data.shards import load_tokens

    data = torch.from_numpy(load_tokens(shards[0])[:321].astype(np.int64))
    with torch.no_grad():
        _, want = t.model(data[:-1].view(10, 32), data[1:].view(10, 32))
    assert got == pytest.approx(want.item(), rel=1e-5)
    assert t.model.training
    seen = []
    forward = t.model.forward
    t.model.forward = lambda *a, **k: (seen.append(torch.is_grad_enabled()), forward(*a, **k))[1]
    validation_loss(t.model, shards[0], tokens=32 * 4, batch=4, device="cpu")
    assert seen == [False]  # no autograd graph is built during validation

    # A count that is not a multiple of the context scores the rest as one shorter sequence.
    got = validation_loss(t.model, shards[0], tokens=32 * 10 + 5, batch=4, device="cpu")
    data = torch.from_numpy(load_tokens(shards[0])[:326].astype(np.int64))
    with torch.no_grad():
        _, tail = t.model(data[320:325].view(1, 5), data[321:326].view(1, 5))
    assert got == pytest.approx((want.item() * 320 + tail.item() * 5) / 325, rel=1e-5)
    with pytest.raises(ValueError, match="fewer than"):
        validation_loss(t.model, shards[0], tokens=32 * 100, batch=4, device="cpu")


@pytest.fixture
def long_shards(tmp_path):
    """Enough tokens for 130 steps of the tiny configuration, and a validation shard."""
    rng = np.random.default_rng(2)
    paths = []
    for i in range(2):
        tokens = rng.integers(0, 95, size=20_000)
        tokens[::50] = 95
        paths.append(tmp_path / f"long_train_{i}.bin")
        write_shard(paths[-1], tokens)
    val = tmp_path / "long_val.bin"
    write_shard(val, rng.integers(0, 95, size=2_000))
    return paths, val


class StopAt:
    """A stop rule that ends the segment after a given step."""

    def __init__(self, trainer, step):
        self.trainer, self.step = trainer, step

    def reason(self):
        return "segment time is up" if self.trainer.step == self.step else None


def test_a_run_records_validation_weights_and_segments_and_writes_its_results(long_shards, tmp_path, monkeypatch):
    from slm.envrecord import environment_record, validate_results
    from slm.train import RunRecords, run_results, sha256_file

    shards, val = long_shards
    mod = load_script()
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path / "results")
    steps = 130
    # The protocol validates every 250 steps over 10,485,760 tokens. The test shrinks both.
    assert (RunRecords().val_every, RunRecords().val_tokens) == (250, 10_485_760)
    records = RunRecords(val_shard=val, val_every=50, val_tokens=32 * 8, weights_dir=tmp_path / "weights",
                         weight_steps=mod.weight_steps(steps))
    ckpt = tmp_path / "run.pt"

    first = Trainer(tiny_cfg(steps), shards, device="cpu")
    assert run_segment(first, ckpt, StopAt(first, 60), log=lambda s: None, records=records,
                       environment=environment_record()) == "segment time is up"
    assert first.history["final_validation"] is None
    second = Trainer(tiny_cfg(steps), shards, device="cpu")
    assert run_segment(second, ckpt, StopAt(second, -1), log=lambda s: None, records=records,
                       environment=environment_record()) == "finished"

    # The records do not change training: the losses equal an unbroken run without them.
    plain = Trainer(tiny_cfg(steps), shards, device="cpu")
    run_segment(plain, tmp_path / "plain.pt", StopAt(plain, -1), log=lambda s: None)
    assert second.losses == plain.losses

    h = second.history
    assert [v["step"] for v in h["validation"]] == [0, 50, 100]
    assert all(v["tokens"] == 256 and np.isfinite(v["loss"]) for v in h["validation"])
    assert h["final_validation"]["tokens"] == 1_999  # every token of the shard but the first is a target
    assert len(h["step_seconds"]) == steps
    assert [(s["start_step"], s["end_step"], s["reason"]) for s in h["segments"]] == [
        (0, 60, "segment time is up"), (60, 130, "finished")]

    # Weights at the protocol's schedule up to step 130, and at step 130, each matching its recorded hash.
    assert [w["step"] for w in sorted(h["weights"], key=lambda w: w["step"])] == [0, 50, 100, 130]
    for w in h["weights"]:
        path = tmp_path / "weights" / w["file"]
        assert sha256_file(path) == w["sha256"]
        saved = torch.load(path, weights_only=False)
        assert saved["step"] == w["step"]
        assert all(v.dtype == torch.bfloat16 for v in saved["model"].values())
        assert "lm_head.weight" not in saved["model"]  # tied to wte.weight and stored once
    last = torch.load(tmp_path / "weights" / "step_000130.pt", weights_only=False)["model"]
    assert all(torch.equal(last[k], v.to(torch.bfloat16)) for k, v in second.model.state_dict().items()
               if k != "lm_head.weight")

    # A segment that would record something other than the run began with is refused.
    other = Trainer(tiny_cfg(steps), shards, device="cpu")
    with pytest.raises(ValueError, match="the run began with"):
        run_segment(other, ckpt, StopAt(other, -1), log=lambda s: None, records=RunRecords(val_shard=val))

    # The results file comes from the checkpoint alone, passes the schema and is never overwritten.
    payload, env = run_results(ckpt)
    assert validate_results({"environment": env, **payload}) == []
    assert payload["final_validation"] == h["final_validation"] and payload["tokens"] == steps * 256
    mod.write_run_results(ckpt, "tiny", lambda s: None)
    written = (tmp_path / "results" / "tiny.json").read_text(encoding="utf-8")
    mod.write_run_results(ckpt, "tiny", lambda s: None)
    assert (tmp_path / "results" / "tiny.json").read_text(encoding="utf-8") == written


def test_weight_steps_follow_the_protocol_schedule():
    from slm.protocol import induction_checkpoint_steps

    mod = load_script()
    assert mod.weight_steps(18_865) == frozenset(induction_checkpoint_steps())
    assert len(mod.weight_steps(18_865)) == 82
    assert mod.weight_steps(120) == {0, 50, 100, 120}


def test_the_script_writes_the_results_file_when_the_run_finishes(long_shards, tmp_path, monkeypatch, capsys):
    import json

    from slm.envrecord import validate_results

    shards, val = long_shards
    mod = load_script()
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setitem(mod.SIZES, "S1", TINY)
    monkeypatch.setattr(mod, "TrainConfig", lambda **kw: TrainConfig(**kw, batch_tokens=4 * 32 * 2, micro_batch=4))
    records = mod.RunRecords
    monkeypatch.setattr(mod, "RunRecords", lambda **kw: records(**kw, val_tokens=256))  # the tiny shard holds 2,000
    args = ["--size", "S1", "--steps", "3", "--shards", *map(str, shards), "--checkpoint", str(tmp_path / "c.pt"),
            "--idle-minutes", "0", "--val-shard", str(val), "--weights-dir", str(tmp_path / "w"),
            "--results-name", "tiny"]
    assert mod.main(args) == mod.FINISHED
    doc = json.loads((tmp_path / "results" / "tiny.json").read_text(encoding="utf-8"))
    assert validate_results(doc) == []
    assert doc["steps"] == 3 and doc["final_validation"]["tokens"] == 1_999
    assert [w["step"] for w in doc["weights"]] == [0, 3]
    written = (tmp_path / "results" / "tiny.json").read_bytes()
    assert mod.main(args) == mod.FINISHED  # the finished run writes nothing again
    assert "already finished at step 3" in capsys.readouterr().out
    assert (tmp_path / "results" / "tiny.json").read_bytes() == written


def test_the_results_file_goes_to_the_folder_results_dir_names(long_shards, tmp_path, monkeypatch, capsys):
    shards, val = long_shards
    mod = load_script()
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setitem(mod.SIZES, "S1", TINY)
    monkeypatch.setattr(mod, "TrainConfig", lambda **kw: TrainConfig(**kw, batch_tokens=4 * 32 * 2, micro_batch=4))
    records = mod.RunRecords
    monkeypatch.setattr(mod, "RunRecords", lambda **kw: records(**kw, val_tokens=256))
    folder = tmp_path / "runs" / "tiny"
    args = ["--size", "S1", "--steps", "2", "--shards", *map(str, shards), "--checkpoint", str(tmp_path / "c.pt"),
            "--idle-minutes", "0", "--val-shard", str(val), "--results-name", "tiny", "--results-dir", str(folder)]
    assert mod.main(args) == mod.FINISHED
    assert [f.name for f in folder.iterdir()] == ["tiny.json"]
    assert not (tmp_path / "results").exists()
    written = (folder / "tiny.json").read_bytes()

    # The same checkpoint written to the default folder gives the same bytes.
    assert mod.write_run_results(tmp_path / "c.pt", "tiny", lambda s: None)
    assert (tmp_path / "results" / "tiny.json").read_bytes() == written

    # A later start that finds the file missing writes it again into the named folder, and only there.
    (folder / "tiny.json").unlink()
    (tmp_path / "results" / "tiny.json").unlink()
    assert mod.main(args) == mod.FINISHED
    assert "already finished at step 2" in capsys.readouterr().out
    assert (folder / "tiny.json").read_bytes() == written
    assert list((tmp_path / "results").iterdir()) == []


def test_results_need_the_final_validation(long_shards, tmp_path):
    from slm.envrecord import environment_record
    from slm.train import run_results

    shards, _ = long_shards
    t = Trainer(tiny_cfg(2), shards, device="cpu")
    run_segment(t, tmp_path / "c.pt", StopAt(t, -1), log=lambda s: None, environment=environment_record())
    with pytest.raises(ValueError, match="no final validation"):
        run_results(tmp_path / "c.pt")

    # A finished checkpoint from before the record settings were kept raises ValueError, which the script logs.
    state = torch.load(tmp_path / "c.pt", weights_only=False)
    state["history"]["final_validation"] = {"step": 2, "loss": 1.0, "tokens": 10, "shard": "v.bin"}
    del state["history"]["records"]
    torch.save(state, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="promised to record"):
        run_results(tmp_path / "old.pt")


def test_a_results_file_is_refused_when_a_segment_names_what_stopped_it(long_shards, tmp_path, monkeypatch, capsys):
    from slm.envrecord import environment_record
    from slm.train import RunRecords, run_results

    shards, val = long_shards
    mod = load_script()
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path / "results")
    records = RunRecords(val_shard=val, val_every=50, val_tokens=32 * 8)
    ckpt = tmp_path / "run.pt"
    first = Trainer(tiny_cfg(8), shards, device="cpu")
    named = StopRule(max_seconds=1e9, blocked=lambda: "game.exe is running", blocked_every=0)
    assert run_segment(first, ckpt, named, log=lambda s: None, records=records,
                       environment=environment_record()) == "game.exe is running"
    second = Trainer(tiny_cfg(8), shards, device="cpu")
    assert run_segment(second, ckpt, StopAt(second, -1), log=lambda s: None, records=records,
                       environment=environment_record()) == "finished"
    # A checkpoint written before the record gave only the kind of stop finishes, and writes no results file.
    with pytest.raises(ValueError, match="segment 1 records a stop reason that a results file may not publish"):
        run_results(ckpt)
    mod.write_run_results(ckpt, "tiny", print)
    assert not (tmp_path / "results" / "tiny.json").exists()
    out = capsys.readouterr().out
    assert "no results file: segment 1 records a stop reason" in out and "game" not in out


def test_stop_kind_maps_the_two_old_forms_and_guesses_nothing_else():
    from slm.train import PROCESS_STOP, QUIET_STOP, SEGMENT_REASONS, stop_kind

    assert stop_kind("game.exe is running") == PROCESS_STOP
    assert stop_kind("Game Two.exe, game.exe is running") == PROCESS_STOP
    assert stop_kind("timer asked for quiet timing at 09:05") == QUIET_STOP
    for reason in SEGMENT_REASONS | {"the lock file cannot be read (PermissionError)"}:
        assert stop_kind(reason) == reason
    for reason in ["planned stop", "is running", " is running", "timer asked for quiet timing", "", None, 4,
                   "the lock file cannot be read (a b)", "timer asked for quiet timing at 9:05 today"]:
        assert stop_kind(reason) is None, reason


def legacy_checkpoint(long_shards, tmp_path, name, first_reason):
    """A finished tiny run whose first segment recorded `first_reason`, as the runner from before December 25, 2026 recorded it."""
    from slm.envrecord import environment_record
    from slm.train import RunRecords

    shards, val = long_shards
    records = RunRecords(val_shard=val, val_every=50, val_tokens=32 * 8)
    ckpt = tmp_path / name
    first = Trainer(tiny_cfg(8), shards, device="cpu")
    once = iter([first_reason])
    stop = StopRule(max_seconds=1e9, blocked=lambda: next(once, None), blocked_every=0)
    assert run_segment(first, ckpt, stop, log=lambda s: None, records=records,
                       environment=environment_record()) == first_reason
    second = Trainer(tiny_cfg(8), shards, device="cpu")
    assert run_segment(second, ckpt, StopAt(second, -1), log=lambda s: None, records=records,
                       environment=environment_record()) == "finished"
    return ckpt


def test_a_rebuilt_results_file_differs_from_the_run_s_own_only_in_the_reduced_reasons(long_shards, tmp_path):
    from slm.train import PROCESS_STOP, REBUILD_RULE, run_results, sha256_file

    ckpt = legacy_checkpoint(long_shards, tmp_path, "run.pt", "game.exe is running")
    commit = "a" * 40
    payload, environment = run_results(ckpt, rebuilt_by=commit)
    assert "game" not in json.dumps(payload).lower()
    assert [s["reason"] for s in payload["segments"]] == [PROCESS_STOP, "finished"]
    assert payload["rebuilt"] == {"commit": commit, "segments": [1], "rule": REBUILD_RULE}
    assert payload["checkpoint_sha256"] == sha256_file(ckpt)
    # The same history written with the kind in the first place gives the same payload, the rebuild record aside.
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state["history"]["segments"][0]["reason"] = PROCESS_STOP
    torch.save(state, tmp_path / "kind.pt")
    own, own_environment = run_results(tmp_path / "kind.pt")
    assert own_environment == environment
    skip = {"rebuilt", "checkpoint_sha256"}
    assert {k: v for k, v in payload.items() if k not in skip} == {k: v for k, v in own.items() if k not in skip}
    # The checkpoint itself is not changed by a rebuild.
    assert torch.load(ckpt, map_location="cpu", weights_only=False)["history"]["segments"][0]["reason"] == \
        "game.exe is running"
    # Refusals: no full hash, nothing to reduce, a reason that fits no kind.
    with pytest.raises(ValueError, match="full hash"):
        run_results(ckpt, rebuilt_by="abc1234")
    with pytest.raises(ValueError, match="no segment names what stopped it"):
        run_results(tmp_path / "kind.pt", rebuilt_by=commit)
    other = legacy_checkpoint(long_shards, tmp_path, "other.pt", "planned stop")
    with pytest.raises(ValueError, match="segment 1 records a stop reason that fits no kind of stop"):
        run_results(other, rebuilt_by=commit)


def test_the_script_rebuilds_a_results_file_once_from_a_clean_checkout(long_shards, tmp_path, monkeypatch, capsys):
    from slm.envrecord import validate_results

    shards, val = long_shards
    mod = load_script()
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setitem(mod.SIZES, "S1", TINY)
    monkeypatch.setattr(mod, "TrainConfig", lambda **kw: TrainConfig(**kw, batch_tokens=4 * 32 * 2, micro_batch=4))
    records = mod.RunRecords
    monkeypatch.setattr(mod, "RunRecords", lambda **kw: records(**kw, val_tokens=256))
    args = ["--size", "S1", "--steps", "3", "--shards", *map(str, shards), "--checkpoint", str(tmp_path / "c.pt"),
            "--idle-minutes", "0", "--val-shard", str(val), "--results-name", "tiny"]
    rebuild = [*args, "--rebuild-results"]
    commit = "b" * 40
    monkeypatch.setattr(mod, "git_revision", lambda: (commit, False))
    assert mod.main(rebuild) == 1  # nothing trained yet
    assert "does not hold the finished run" in capsys.readouterr().out

    # The first segment stops as under the runner from before December 25, 2026, naming the process.
    stop_rule = mod.StopRule
    once = iter(["game.exe is running"])
    monkeypatch.setattr(mod, "StopRule", lambda **kw: stop_rule(**{**kw, "blocked": lambda: next(once, None),
                                                                   "blocked_every": 0}))
    assert mod.main(args) == mod.STOPPED
    monkeypatch.setattr(mod, "StopRule", stop_rule)
    assert mod.main(args) == mod.FINISHED
    assert not (tmp_path / "results" / "tiny.json").exists()  # the run's own writer refuses the old reason
    capsys.readouterr()

    monkeypatch.setattr(mod, "git_revision", lambda: (commit, True))
    assert mod.main(rebuild) == 1
    assert "tracked files differ from the commit" in capsys.readouterr().out

    def no_git():
        raise RuntimeError("git revision unavailable, so no environment record can be made")

    monkeypatch.setattr(mod, "git_revision", no_git)
    assert mod.main(rebuild) == 1
    assert "no results file: git revision unavailable" in capsys.readouterr().out
    assert not (tmp_path / "results" / "tiny.json").exists()

    monkeypatch.setattr(mod, "git_revision", lambda: (commit, False))
    assert mod.main(rebuild) == mod.FINISHED
    assert "results rebuilt to" in capsys.readouterr().out
    doc = json.loads((tmp_path / "results" / "tiny.json").read_text(encoding="utf-8"))
    assert validate_results(doc) == []
    assert doc["rebuilt"]["commit"] == commit and doc["rebuilt"]["segments"] == [1]
    payload, environment = mod.run_results(tmp_path / "c.pt", rebuilt_by=commit)
    assert doc == json.loads(json.dumps({"environment": environment, **payload}))  # the file is run_results, nothing added
    assert "game" not in json.dumps(doc).lower()
    written = (tmp_path / "results" / "tiny.json").read_bytes()
    assert mod.main(rebuild) == 1  # an existing file is never overwritten
    assert "already exists" in capsys.readouterr().out
    assert (tmp_path / "results" / "tiny.json").read_bytes() == written
    # With --results-dir the rebuild writes into the named folder, the same bytes, and refuses there once it exists.
    folder = tmp_path / "runs" / "tiny"
    assert mod.main([*rebuild, "--results-dir", str(folder)]) == mod.FINISHED
    assert (folder / "tiny.json").read_bytes() == written
    assert mod.main([*rebuild, "--results-dir", str(folder)]) == 1
    assert "already exists" in capsys.readouterr().out
