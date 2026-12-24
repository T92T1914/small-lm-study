import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import induction_circuit as circuit
from slm import induction as ind
from slm import lossbump
from slm.data.shards import write_shard
from slm.envrecord import validate_results
from slm.protocol import protocol_errors
from slm.train import TrainConfig, Trainer, save_weights, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL = ["--half", "24", "--low", "0", "--high", "64", "--device", "cpu"]


def load_script():
    spec = importlib.util.spec_from_file_location("induction_study", REPO_ROOT / "scripts" / "induction_study.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["induction_study"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.modules["induction_study"]
    return mod


@pytest.fixture
def shards(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "train_0.bin"
    write_shard(path, rng.integers(0, 64, size=4000))
    return [path]


def trainer_for(shards, steps=3):
    cfg = TrainConfig(model=circuit.CONFIG, total_steps=steps, batch_tokens=2 * 64, micro_batch=2, max_lr=1e-3, seed=3)
    return Trainer(cfg, shards, device="cpu")


def test_a_weight_file_loads_back_into_the_same_model_in_bfloat16(shards, tmp_path):
    trainer = trainer_for(shards)
    trainer.train_step()
    path = tmp_path / "w" / "step_000001.pt"
    save_weights(trainer, path)
    model, step, train = ind.load_weights(path)
    assert step == 1 and model.config == circuit.CONFIG
    assert train["seed"] == 3 and train["total_steps"] == 3
    want = {k: v.to(torch.bfloat16).float() for k, v in trainer.model.state_dict().items()}
    for k, v in model.state_dict().items():
        assert torch.equal(v, want[k]), k
    assert model.lm_head.weight is model.wte.weight


def test_a_weight_file_with_a_missing_layer_is_refused(shards, tmp_path):
    path = tmp_path / "step_000000.pt"
    save_weights(trainer_for(shards), path)
    state = torch.load(path, weights_only=True)
    del state["model"]["h.1.attn.c_proj.weight"]
    torch.save(state, path)
    with pytest.raises(ValueError, match="h.1.attn.c_proj.weight"):
        ind.load_weights(path)


def test_fastest_rise_divides_by_the_gap_between_checkpoints():
    assert ind.fastest_rise([0, 50, 100, 350], [0.0, 0.1, 0.5, 0.6]) == {
        "from_step": 50, "to_step": 100, "per_step": pytest.approx(0.008)}
    # The larger rise sits over a gap twenty times as long, so the first interval rises faster per step.
    assert ind.fastest_rise([0, 50, 1050], [0.0, 1.0, 3.0])["to_step"] == 50
    assert ind.fastest_rise([0, 50, 100], [1.0, 1.0, 0.5]) is None
    with pytest.raises(ValueError):
        ind.fastest_rise([0, 100, 50], [0.0, 1.0, 2.0])


def test_scores_over_a_run_end_to_end(shards, tmp_path):
    trainer = trainer_for(shards)
    weights = tmp_path / "weights"
    record = []
    for step in range(3):
        path = weights / f"step_{trainer.step:06d}.pt"
        record.append({"step": trainer.step, "file": path.name, "sha256": save_weights(trainer, path)})
        trainer.train_step()
    trainer.model.load_state_dict(circuit.build().state_dict())  # the last file holds an induction head
    path = weights / f"step_{trainer.step:06d}.pt"
    record.append({"step": trainer.step, "file": path.name, "sha256": save_weights(trainer, path)})
    run = tmp_path / "train-run.json"
    # The weights come from a tiny run, and the recorded loss stands in for a run of 3,000 steps
    # with a fall of 0.25 nats planted at step 700, inside the rule's window from step 112 to 2,409.
    s = np.arange(1, 3_001)
    loss = 3.0 + 11.4 * s ** -0.3 - 0.25 / (1 + np.exp(-(np.log10(s) - np.log10(700)) / 0.04))
    loss = list(loss + np.random.default_rng(21).normal(0, 0.03, len(s)))
    run_doc = {"weights": record, "config": {"total_steps": 3_000, "warmup_frac": 0.0371}, "train_loss": loss}
    run.write_text(json.dumps(run_doc), encoding="utf-8")

    mod = load_script()
    out = tmp_path / "results"
    assert mod.main(["scores", "--name", "tiny", "--weights-dir", str(weights), "--run-results", str(run),
                     "--results-dir", str(out), "--sequences", "20", *SMALL]) == 0
    doc = json.loads((out / "induction-scores-tiny.json").read_text(encoding="utf-8"))
    assert validate_results(doc) == [] and protocol_errors(doc) == []
    assert [c["step"] for c in doc["checkpoints"]] == [0, 1, 2, 3]
    assert [c["sha256"] for c in doc["checkpoints"]] == [r["sha256"] for r in record]
    assert doc["checkpoints"][-1]["scores"][1][0] > 0.9
    assert doc["checkpoints"][-1]["summed"] == pytest.approx(sum(sum(r) for r in doc["checkpoints"][-1]["scores"]))
    assert doc["fastest_rise"]["from_step"] == 2 and doc["fastest_rise"]["to_step"] == 3
    assert doc["settings"]["settings_follow_protocol"] is False and doc["settings"]["sequences"] == 20

    assert doc["checked_against_run"] is True and doc["main_run_schedule"] is False
    bump = doc["loss_bump"]
    assert bump["warmup_steps"] == 111 and bump["steps"] == 3_000 and bump["window"] == [112, 2_409]
    assert bump["bumps"] == lossbump.loss_bumps(loss, 112, 2_409)
    assert [b["from_step"] <= 700 <= b["to_step"] for b in bump["bumps"]] == [True]
    # The fastest rise, from step 2 to 3, lies inside the warmup, where the rule sees nothing.
    assert bump["fastest_rise_overlaps_bump"] is None
    assert doc["environment"]["device"] == "cpu" and doc["environment"]["peak_memory_bytes"] is None
    assert doc["environment"]["attention_probe"]["device"] == "cpu"

    def refused(entries, match, name):
        run.write_text(json.dumps(dict(run_doc, weights=entries)), encoding="utf-8")
        with pytest.raises(SystemExit, match=match):
            mod.main(["scores", "--name", name, "--weights-dir", str(weights), "--run-results", str(run),
                      "--results-dir", str(out), "--sequences", "20", *SMALL])

    refused([dict(r, sha256="0" * 64) if r["step"] == 1 else r for r in record], "step_000001.pt", "a")
    refused([dict(r, step=7) if r["step"] == 2 else r for r in record], "step_000002.pt", "b")
    refused(record + [{"step": 4, "file": "step_000004.pt", "sha256": "0" * 64}], "missing", "c")
    refused(record[1:], "not recorded", "d")
    for broken, match in ((dict(run_doc, train_loss=loss[:100]), "records 100 losses for 3000 steps"),
                          ({"weights": record}, "has no training loss and schedule"),
                          (dict(run_doc, train_loss=None), "has no training loss and schedule"),
                          (dict(run_doc, train_loss=[float("nan")] * 3_000), "cannot be read for bumps")):
        run.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(SystemExit, match=match):
            mod.main(["scores", "--name", "e", "--weights-dir", str(weights), "--run-results", str(run),
                      "--results-dir", str(out), "--sequences", "20", *SMALL])
        assert not (out / "induction-scores-e.json").exists()
    assert not (out / "induction-scores-a.json").exists()


def test_a_run_whose_losses_cannot_be_read_is_refused_before_any_checkpoint_is_scored(tmp_path, monkeypatch):
    mod = load_script()
    weights = tmp_path / "weights"
    weights.mkdir()
    run = tmp_path / "train-run.json"
    run.write_text(json.dumps({"weights": [], "config": {"total_steps": 3_000, "warmup_frac": 0.0371},
                               "train_loss": [float("nan")] * 3_000}), encoding="utf-8")

    def scored(*args, **kwargs):
        raise AssertionError("a checkpoint was scored before the losses were read")

    monkeypatch.setattr(mod.ind, "score_checkpoints", scored)
    with pytest.raises(SystemExit, match="cannot be read for bumps"):
        mod.main(["scores", "--name", "e", "--weights-dir", str(weights), "--run-results", str(run),
                  "--results-dir", str(tmp_path / "results"), "--sequences", "20", *SMALL])


def test_the_overlap_of_the_fastest_rise_with_a_bump_counts_weights_after_updates():
    mod = load_script()
    s = np.arange(1, 3_001)
    loss = list(3.0 + 11.4 * s ** -0.3 - 0.25 / (1 + np.exp(-(np.log10(s) - np.log10(700)) / 0.04)))
    report = mod.run_bumps({"config": {"total_steps": 3_000, "warmup_frac": 0.0371}, "train_loss": loss})
    assert report["window"] == list(lossbump.search_window(3_000, 111))
    (bump,) = report["bumps"]
    a, b = bump["from_step"], bump["to_step"]

    def overlaps(rise):
        return mod.overlap(report, rise)

    # The loss of step a is measured on the weights after a - 1 updates.
    assert overlaps({"from_step": a - 50, "to_step": a - 1, "per_step": 1.0}) is True
    assert overlaps({"from_step": a - 50, "to_step": a - 2, "per_step": 1.0}) is False
    assert overlaps({"from_step": b - 1, "to_step": b + 50, "per_step": 1.0}) is True
    assert overlaps({"from_step": b, "to_step": b + 50, "per_step": 1.0}) is False
    assert overlaps(None) is None
    assert overlaps({"from_step": 2, "to_step": 3, "per_step": 1.0}) is None
    assert overlaps({"from_step": 2_500, "to_step": 2_750, "per_step": 1.0}) is None


def test_a_weight_file_named_for_another_step_is_refused(shards, tmp_path):
    weights = tmp_path / "weights"
    save_weights(trainer_for(shards), weights / "step_000005.pt")  # holds step 0
    with pytest.raises(SystemExit, match="holds step 0"):
        load_script().main(["scores", "--name", "x", "--weights-dir", str(weights),
                            "--results-dir", str(tmp_path / "r"), "--sequences", "4", *SMALL])


def test_patching_the_hand_built_circuit_through_the_script(shards, tmp_path):
    trainer = trainer_for(shards)
    trainer.model.load_state_dict(circuit.build().state_dict())
    path = tmp_path / "step_000000.pt"
    digest = save_weights(trainer, path)
    mod = load_script()
    out = tmp_path / "results"
    assert mod.main(["patching", "--name", "circuit", "--weights", str(path), "--results-dir", str(out),
                     "--sequences", "40", "--pairs", "30", "--resamples", "2000", *SMALL]) == 0
    doc = json.loads((out / "patching-circuit.json").read_text(encoding="utf-8"))
    assert validate_results(doc) == [] and protocol_errors(doc) == []
    assert doc["kind"] == "activation_patching" and doc["weights"]["sha256"] == digest == sha256_file(path)
    assert doc["config"] == {"n_layer": 2, "n_head": 8, "n_embd": 512, "block_size": 64, "mlp": False}
    assert len(doc["heads"]) == 16 and doc["pairs"] == 30
    by_head = {(h["layer"], h["head"]): h for h in doc["heads"]}
    assert by_head[circuit.INDUCTION_HEAD]["low"] > 0.9 and by_head[circuit.INDUCTION_HEAD]["logit_ratio"] > 0.9
    for head in circuit.RANDOM_HEADS:
        assert abs(by_head[head]["ratio"]) < 0.1
    assert doc["h5"]["entered"] == [0] and doc["h5"]["best"] == 0 and doc["h5"]["passed"] is True
    assert doc["clean_logprob"] > doc["corrupted_logprob"]
    assert doc["settings"]["settings_follow_protocol"] is False
    assert doc["training"] == {"seed": 3, "total_steps": 3, "batch_tokens": 128}
    assert doc["weights_follow_protocol"] is False and doc["follows_protocol"] is False
    assert doc["environment"]["device"] == "cpu" and doc["environment"]["peak_memory_bytes"] is None
    assert doc["environment"]["attention_probe"] == {
        "device": "cpu", "dtype": "float32", "shape": [1, 8, 48, 64], "is_causal": True, "requires_grad": False}


def test_the_script_defaults_are_the_protocol_settings():
    mod = load_script()
    assert mod.PATCHING_DEFAULTS == {"sequences": 200, "half": 50, "low": 1_000, "high": 50_000,
                                     "pairs": 500, "resamples": 10_000}
    assert mod.ATTENTION_ONLY_RUN["total_steps"] == -(-1_000_000_000 // 524_288)


def test_only_the_final_weights_of_chapter_9s_model_follow_the_protocol():
    mod = load_script()
    shape = {"n_layer": 2, "n_head": 8, "n_embd": 512, "block_size": 1024, "mlp": False}
    run = {"seed": 0, "total_steps": 1_908, "batch_tokens": 524_288}
    assert mod.weights_follow_protocol(shape, run, 1_908)
    assert not mod.weights_follow_protocol(shape, run, 1_900)  # an earlier checkpoint
    assert not mod.weights_follow_protocol(shape, dict(run, seed=1), 1_908)
    assert not mod.weights_follow_protocol(dict(shape, n_layer=12, mlp=True), run, 1_908)
    assert not mod.weights_follow_protocol(shape, dict(run, total_steps=1_000), 1_000)


@pytest.mark.gpu
def test_patching_on_the_gpu_records_its_peak_memory(shards, tmp_path):
    trainer = trainer_for(shards)
    trainer.model.load_state_dict(circuit.build().state_dict())
    path = tmp_path / "step_000000.pt"
    save_weights(trainer, path)
    out = tmp_path / "results"
    gpu = [a if a != "cpu" else "cuda" for a in SMALL]
    assert load_script().main(["patching", "--name", "gpu", "--weights", str(path), "--results-dir", str(out),
                               "--sequences", "40", "--pairs", "30", "--resamples", "2000", *gpu]) == 0
    doc = json.loads((out / "patching-gpu.json").read_text(encoding="utf-8"))
    assert validate_results(doc) == [] and doc["environment"]["device"] == "cuda"
    assert doc["environment"]["peak_memory_bytes"] > 0 and doc["settings"]["device"] == "cuda"
    assert doc["environment"]["attention_probe"]["device"] == "cuda"
    assert doc["environment"]["attention_backend"] != "unknown"
    assert doc["h5"]["passed"] is True
