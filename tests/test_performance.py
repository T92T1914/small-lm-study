import importlib.util
import re
import sys
from pathlib import Path

import pytest
import torch

from slm.flops import flops_per_token, mfu, non_bias_parameters, six_n
from slm.model import GPT, GPTConfig
from slm.perfmodel import MICRO_BATCH, PADDED_VOCAB, SWEEP, parameters, predictions
from slm.timing import is_noise, sample_until_stable

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC = REPO_ROOT / "docs" / "performance-model.md"


def build_on_meta(cfg):
    with torch.device("meta"):
        return GPT(cfg)


def test_gpt2_124m_counts_859_4m_flops_per_token():
    cfg = GPTConfig()
    assert non_bias_parameters(cfg) == 124_356_864
    assert flops_per_token(cfg) == 859_387_392
    assert round(flops_per_token(cfg) / 1e6, 1) == 859.4
    assert six_n(cfg) == 6 * 124_356_864


@pytest.mark.parametrize("size", list(SWEEP))
def test_counts_match_the_model_and_the_sweep_table(size):
    cfg = SWEEP[size]
    model = build_on_meta(cfg)
    params = dict(model.named_parameters())  # a tied weight appears once
    linear_biases = sum(m.bias.numel() for m in model.modules()
                        if isinstance(m, torch.nn.Linear) and m.bias is not None)
    total = sum(p.numel() for p in params.values())
    assert total == parameters(cfg)
    assert total - linear_biases == non_bias_parameters(cfg)
    table = re.search(rf"\| {size} \| [^|]+ \| [^|]+ \| [^|]+ \| ([\d,]+) \|", (REPO_ROOT / "PROTOCOL.md").read_text("utf-8"))
    assert table and int(table.group(1).replace(",", "")) == total


def test_mfu_of_one_token_per_second():
    cfg = GPTConfig()
    assert mfu(1.0, cfg) == pytest.approx(859_387_392 / 165.2e12)


def test_sampling_stops_at_fifty_when_steady_and_at_five_hundred_when_not():
    steady = sample_until_stable(lambda: 1.0)
    assert (steady.samples, steady.converged, steady.mean) == (50, True, 1.0)
    values = iter([0.1, 10.0] * 300)
    noisy = sample_until_stable(lambda: next(values))
    assert (noisy.samples, noisy.converged) == (500, False)


def test_noise_threshold_is_three_percent():
    assert is_noise(100.0, 102.9)
    assert not is_noise(100.0, 103.1)


def test_gemm_shapes_cover_every_weight_flop_of_a_step():
    spec = importlib.util.spec_from_file_location("gemm_bench", REPO_ROOT / "scripts" / "gemm_bench.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gemm_bench"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.modules["gemm_bench"]
    rows = MICRO_BATCH * 1024
    assert mod.copies_needed(16384, 16384, 16384) == 1
    for m, k, n in [(rows, 384, 384), (384, rows, 1152), (rows, 768, 3072)]:
        c = mod.copies_needed(m, k, n)
        assert c * 2 * (m * k + k * n) >= 2 * mod.L2_BYTES > (c - 1) * 2 * (m * k + k * n)
    timed = {name: {"m": m, "k": k, "n": n, "seconds": 2 * m * k * n / 100e12}
             for name, (m, k, n) in mod.model_shapes(384, rows).items()}
    assert mod.layer_share(timed, 6, 125.0) == pytest.approx(0.8)
    for size, cfg in SWEEP.items():
        shapes = mod.model_shapes(cfg.n_embd, rows)
        assert len(shapes) == 15
        flops = sum(2 * m * k * n * (1 if name.startswith("head") else cfg.n_layer)
                    for name, (m, k, n) in shapes.items())
        weights = 12 * cfg.n_embd ** 2 * cfg.n_layer + cfg.n_embd * PADDED_VOCAB
        assert flops == 6 * weights * rows


def test_committed_prediction_table_matches_the_model():
    text = DOC.read_text(encoding="utf-8")
    for p in predictions():
        row = re.search(rf"\| {p.name} \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d,]+) \| ([\d,]+) \| (\d+)% \| (\d+)% \|", text)
        assert row, p.name
        got = [float(x.replace(",", "")) for x in row.groups()]
        want = [p.layer_gemm_us, p.head_gemm_us, p.attention_us, p.memory_us, p.optimizer_us, p.total_us,
                p.tokens_per_second, p.end_to_end_tokens_per_second, 100 * p.mfu_rated, 100 * p.mfu_ceiling]
        assert got[:6] == pytest.approx([round(w, 2) for w in want[:6]], abs=0.006), p.name
        assert got[6:8] == [round(w, -2) for w in want[6:8]], p.name
        assert got[8:] == [round(w) for w in want[8:]], p.name


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.modules[name]
    return mod


def test_end_to_end_accounting_matches_the_performance_model():
    mod = load("measure_throughput")
    from slm import perfmodel

    assert mod.end_to_end(2.0, 524_288, 0.0, 0.0, 0.0) == pytest.approx(524_288 / 2.0)
    # The model's overheads, written as measured seconds, give back its end to end figure.
    p = perfmodel.predict("S4", SWEEP["S4"])
    step = 524_288 / p.tokens_per_second
    validation = perfmodel.EVAL_SHARE * 250 * step / (1 - perfmodel.EVAL_SHARE)
    startup = perfmodel.RESTART_SHARE * mod.SEGMENT_SECONDS
    checkpoint = perfmodel.CHECKPOINT_SHARE * mod.SEGMENT_SECONDS
    assert mod.end_to_end(step, 524_288, startup, validation, checkpoint) == pytest.approx(
        p.end_to_end_tokens_per_second, rel=0.002)
    # The excluded steps' tokens count: 11 steps of 2 s inside the startup add 11 batches.
    assert mod.end_to_end(2.0, 524_288, 22.0, 0.0, 0.0, 11) == pytest.approx(
        (11 + (mod.SEGMENT_SECONDS - 22.0) / 2.0) * 524_288 / mod.SEGMENT_SECONDS)
    # A miss is the gap as a share of the measurement, as PROTOCOL.md chapter 1 rule 7 words it.
    assert mod.miss(78.0, 100.0)["over_25_percent"]          # 22 short of 100 is 28% of 78
    assert not mod.miss(125.0, 100.0)["over_25_percent"]     # 25 over 100 is 20% of 125
    assert mod.miss(130.0, 100.0)["miss_share_of_measured"] == pytest.approx(30 / 130)


def test_utilization_uses_the_newest_measured_ceiling(tmp_path):
    mod = load("measure_throughput")
    with pytest.raises(SystemExit, match="run scripts/gemm_bench.py first"):
        mod.measured_ceiling(tmp_path)
    (tmp_path / "gemm-2026-12-23.json").write_text('{"ceiling_tflops": 151.5}', encoding="utf-8")
    (tmp_path / "gemm-2026-12-24.json").write_text('{"ceiling_tflops": 149.0}', encoding="utf-8")
    assert mod.measured_ceiling(tmp_path) == ("gemm-2026-12-24.json", 149.0)


def test_heavy_jobs_refuse_a_busy_machine(tmp_path, monkeypatch):
    from datetime import datetime

    from slm import machine

    lock = tmp_path / "heavy.lock"
    lock.write_text(f"busy other {datetime.now():%Y-%m-%d %H:%M} CST\n", encoding="utf-8")
    assert "other holds" in machine.heavy_job_blocker(lock, "me")
    monkeypatch.setattr(machine, "running_processes", lambda: {"game.exe"})
    assert "game.exe is running" in machine.heavy_job_blocker(None, "me", block_process=["Game.exe"])
    monkeypatch.setattr(machine, "in_console_session", lambda: True)
    monkeypatch.setattr(machine, "idle_seconds", lambda: 120.0)
    assert "active 2.0 minutes ago" in machine.heavy_job_blocker(None, "me", idle_minutes=20)
    assert machine.heavy_job_blocker(None, "me", idle_minutes=1) is None
