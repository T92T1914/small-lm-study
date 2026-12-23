import dataclasses
import math

import numpy as np
import pytest
import torch

import induction_circuit as circuit
from slm import induction as ind
from slm.flops import non_bias_parameters
from slm.model import GPT, GPTConfig
from slm.protocol import machine_block

TINY_ATTN = GPTConfig(block_size=64, vocab_size=64, n_layer=2, n_head=4, n_embd=64, mlp=False)


def small_inputs(pairs=30, sequences=40):
    seqs = ind.repeated_sequences(sequences, circuit.HALF, seed=3000, low=0, high=circuit.VOCAB)
    clean, corrupted = ind.patching_pairs(pairs, circuit.HALF, seed=3001, low=0, high=circuit.VOCAB)
    return seqs, clean, corrupted


def test_attention_only_model_has_the_protocol_shape():
    cfg = ind.ATTENTION_ONLY
    assert (cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size) == (2, 8, 64, 1024)
    assert cfg.mlp is False
    names = [n for n, _ in GPT(cfg).named_parameters()]
    assert not any(".mlp." in n or ".ln_2." in n for n in names)


def test_training_script_trains_the_attention_only_model_at_the_padded_vocabulary():
    from test_train import load_script

    mod = load_script()
    assert mod.SIZES["A2"] == dataclasses.replace(ind.ATTENTION_ONLY, vocab_size=mod.PADDED_VOCAB)


@pytest.mark.parametrize("cfg", [GPTConfig(), ind.ATTENTION_ONLY, TINY_ATTN])
def test_flops_parameter_count_follows_the_model_with_and_without_mlp(cfg):
    model = GPT(cfg)
    biases = sum(p.numel() for n, p in model.named_parameters()
                 if n.endswith(("c_attn.bias", "c_proj.bias", "c_fc.bias")))
    assert non_bias_parameters(cfg) == model.num_parameters() - biases


def test_attention_only_parameter_count_by_hand():
    # Embeddings 50,257 * 512 + 1,024 * 512, two layers of 4 * 512^2 weights and one LayerNorm, the final LayerNorm.
    assert non_bias_parameters(ind.ATTENTION_ONLY) == 25_731_584 + 524_288 + 2 * (1_048_576 + 1_024) + 1_024


def test_seeds_come_from_the_protocol():
    seeds = machine_block()["seeds"]
    got = ind.protocol_seeds()
    assert got["induction_sequences"] == seeds["induction_sequences"] == 3000
    assert got["patching_pairs"] == seeds["patching_pairs"] == 3001
    assert got["bootstrap"] == 3002


def test_score_sequences_follow_chapter_9():
    seqs = ind.repeated_sequences()
    assert seqs.shape == (200, 100)
    assert int(seqs.min()) >= 1_000 and int(seqs.max()) <= 49_999
    assert torch.equal(seqs[:, :50], seqs[:, 50:])
    assert all(len(set(row)) == 50 for row in seqs[:, :50].tolist())
    assert torch.equal(seqs, ind.repeated_sequences())
    assert not torch.equal(seqs, ind.repeated_sequences(seed=1))


def test_patching_pairs_follow_chapter_9():
    clean, corrupted = ind.patching_pairs()
    assert clean.shape == corrupted.shape == (500, 100)
    assert int(clean.min()) >= 1_000 and int(corrupted.max()) <= 49_999
    assert torch.equal(clean[:, 50:], corrupted[:, 50:])
    assert torch.equal(clean[:, :50], clean[:, 50:])
    for a, c in zip(clean[:, :50].tolist(), corrupted[:, :50].tolist()):
        assert len(set(a)) == 50 and len(set(c)) == 50 and not set(a) & set(c)


def test_metric_positions_are_50_to_98():
    pos = ind.metric_positions()
    assert list(range(100))[pos] == list(range(50, 99))


def test_metric_reads_the_token_after_each_position():
    idx = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    logits = torch.zeros(1, 8, 4)
    logits[0, torch.arange(8), torch.roll(idx[0], -1)] = 5.0  # every position predicts its next token
    logprob, logit = ind._metrics(logits, idx, half=4)
    assert logit.item() == pytest.approx(5.0)
    assert logprob.item() == pytest.approx(5.0 - math.log(math.exp(5.0) + 3), rel=1e-5)


def test_induction_targets_use_the_first_occurrence():
    assert ind.induction_targets(torch.tensor([[5, 6, 5, 7, 6, 5]])) == [[(2, 1), (4, 2), (5, 1)]]


def test_attention_patterns_reproduce_each_layer_output():
    torch.manual_seed(0)
    model = GPT(dataclasses.replace(TINY_ATTN, mlp=True)).eval()
    idx = torch.randint(0, 64, (3, 20))
    pat = ind.attention_patterns(model, idx)
    assert pat.shape == (2, 3, 4, 20, 20)
    assert torch.allclose(pat.sum(-1), torch.ones(2, 3, 4, 20))
    assert (pat.triu(1) == 0).all()
    seen = {}

    def keep(layer):
        def hook(module, args, out):
            seen[layer] = (args[0], out)
        return hook

    handles = [b.attn.register_forward_hook(keep(i)) for i, b in enumerate(model.h)]
    with torch.no_grad():
        model(idx)
    for h in handles:
        h.remove()
    for layer, block in enumerate(model.h):
        x, out = seen[layer]
        v = block.attn.c_attn(x)[..., 128:].view(3, 20, 4, 16).transpose(1, 2)
        y = (pat[layer] @ v).transpose(1, 2).reshape(3, 20, 64)
        assert torch.allclose(block.attn.c_proj(y), out, atol=1e-5)


def test_hand_built_induction_head_scores_high_and_others_do_not():
    model = circuit.build()
    seqs, _, _ = small_inputs()
    scores = ind.induction_scores(model, seqs)
    assert scores[circuit.INDUCTION_HEAD] > 0.9
    assert scores[circuit.PREVIOUS_TOKEN_HEAD] < 0.05
    for head in circuit.RANDOM_HEADS:
        assert scores[head] < 0.1


def test_hand_built_induction_head_recovers_the_metric_and_a_random_head_does_not():
    model = circuit.build()
    seqs, clean, corrupted = small_inputs()
    run = ind.patch_heads(model, clean, corrupted, half=circuit.HALF)
    assert (run.clean_logprob - run.corrupted_logprob).min() > 1.0
    from slm.stats import bootstrap_ratio_of_means

    induction = bootstrap_ratio_of_means(*run.recovery(*circuit.INDUCTION_HEAD), resamples=2000)
    assert induction.low > 0.9
    for head in circuit.RANDOM_HEADS:
        assert abs(bootstrap_ratio_of_means(*run.recovery(*head), resamples=2000).ratio) < 0.1
    # The strong random head moves the metric pair by pair, so a ratio near zero is not for lack of an effect.
    numerators, _ = run.recovery(1, 5)
    assert numerators.std() > 0.05
    assert bootstrap_ratio_of_means(*run.recovery(*circuit.PREVIOUS_TOKEN_HEAD), resamples=2000).ratio < 0.5
    by_logit = bootstrap_ratio_of_means(*run.recovery(*circuit.INDUCTION_HEAD, logit=True), resamples=2000)
    assert by_logit.ratio > 0.9

    result = ind.h5_decision(ind.induction_scores(model, seqs), run, resamples=2000)
    assert result.entered == [0] and result.best == 0 and result.passed
    assert result.level == pytest.approx(0.95)


def test_patching_one_head_moves_only_that_head():
    model = circuit.build()
    _, clean, corrupted = small_inputs(pairs=6)
    run = ind.patch_heads(model, clean, corrupted, half=circuit.HALF, heads=[(1, 0), (1, 2)])
    # Head 2 of layer 1 is all zeros, so patching it changes nothing.
    assert torch.equal(run.patched_logprob[1, 2], run.corrupted_logprob)
    assert torch.isnan(run.patched_logprob[0]).all()


def test_patching_every_head_restores_the_clean_metric():
    # In an attention only model the second half's residual is its embedding plus the heads'
    # outputs, and the embedding is the same in both runs, so patching every head gives the clean run.
    torch.manual_seed(1)
    model = GPT(TINY_ATTN).eval()
    clean, corrupted = ind.patching_pairs(8, 24, seed=5, low=0, high=64)
    store = {}
    with torch.no_grad():
        with ind.capture_or_patch(model, store, None):
            want, _ = model(clean)
        every = [(lay, h) for lay in range(2) for h in range(4)]
        with ind.capture_or_patch(model, store, every):
            got, _ = model(corrupted)
        plain, _ = model(corrupted)
    pos = ind.metric_positions(24)
    assert torch.allclose(got[:, pos], want[:, pos], atol=1e-5)
    assert not torch.allclose(plain[:, pos], want[:, pos], atol=1e-3)


def test_patch_heads_refuses_a_corrupted_second_half():
    clean, corrupted = ind.patching_pairs(2, 24, seed=5, low=0, high=64)
    corrupted[0, 30] = (corrupted[0, 30] + 1) % 64
    with pytest.raises(ValueError, match="second half"):
        ind.patch_heads(GPT(TINY_ATTN), clean, corrupted, half=24)


def _run_with(numerators: dict[int, list[float]], pairs: int) -> ind.PatchingRun:
    clean = torch.zeros(pairs)
    corrupted = torch.full((pairs,), -1.0)  # every denominator is 1
    patched = torch.full((2, 8, pairs), -1.0)
    for head, values in numerators.items():
        patched[1, head] = torch.tensor(values) - 1.0
    return ind.PatchingRun(clean, corrupted, patched, clean, corrupted, patched)


def test_h5_takes_only_second_layer_heads_at_the_score_threshold():
    rng = np.random.default_rng(0)
    run = _run_with({2: list(0.8 + 0.05 * rng.standard_normal(200)), 4: list(0.3 + 0.05 * rng.standard_normal(200)),
                     6: [1.0] * 200}, pairs=200)
    scores = torch.zeros(2, 8, dtype=torch.float64)  # float32 would store 0.4 as slightly more than 0.4
    scores[1, 2], scores[1, 4], scores[1, 6], scores[0, 1] = 0.6, 0.4, 0.39, 0.9
    result = ind.h5_decision(scores, run, resamples=2000)
    assert result.entered == [2, 4]  # head 6 recovers everything but scores under 0.4, and layer 0 never enters
    assert result.level == pytest.approx(1 - 0.05 / 2)
    assert result.best == 2 and result.passed
    assert result.intervals[2].level == pytest.approx(0.975)


def test_h5_fails_when_the_best_lower_bound_is_under_half():
    run = _run_with({3: [0.52 + 0.5, 0.52 - 0.5] * 50}, pairs=100)  # mean 0.52, standard error 0.05
    scores = torch.zeros(2, 8)
    scores[1, 3] = 0.5
    result = ind.h5_decision(scores, run, resamples=2000)
    assert result.entered == [3] and result.best == 3
    assert result.intervals[3].ratio > 0.5 and result.intervals[3].low < 0.5
    assert not result.passed


def test_h5_picks_the_highest_lower_bound_not_the_highest_ratio():
    run = _run_with({1: [0.7 + 2.0, 0.7 - 2.0] * 50, 2: [0.6 + 0.1, 0.6 - 0.1] * 50}, pairs=100)
    scores = torch.zeros(2, 8, dtype=torch.float64)
    scores[1, 1], scores[1, 2] = 0.8, 0.5
    result = ind.h5_decision(scores, run, resamples=2000)
    assert result.intervals[1].ratio > result.intervals[2].ratio
    assert result.intervals[1].low < 0.5 < result.intervals[2].low
    assert result.best == 2 and result.passed


def test_h5_refuses_an_entered_head_that_was_not_patched():
    run = _run_with({4: [1.0] * 10}, pairs=10)
    run.patched_logprob[1, 2] = float("nan")
    scores = torch.zeros(2, 8, dtype=torch.float64)
    scores[1, 2], scores[1, 4] = 0.5, 0.5
    with pytest.raises(ValueError, match="not patched"):
        ind.h5_decision(scores, run)


def test_h5_fails_when_no_head_reaches_the_score():
    run = _run_with({1: [1.0] * 10}, pairs=10)
    result = ind.h5_decision(torch.full((2, 8), 0.39), run)
    assert result.entered == [] and result.level is None and result.best is None and not result.passed


@pytest.mark.gpu
def test_patching_on_the_gpu_matches_the_cpu():
    model = circuit.build()
    _, clean, corrupted = small_inputs(pairs=8)
    cpu = ind.patch_heads(model, clean, corrupted, half=circuit.HALF, heads=[(1, 0), (1, 5)])
    before = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        gpu = ind.patch_heads(model.cuda(), clean, corrupted, half=circuit.HALF, heads=[(1, 0), (1, 5)])
    finally:
        torch.backends.cuda.matmul.fp32_precision = before
    for a, b in [(cpu.clean_logprob, gpu.clean_logprob), (cpu.patched_logprob[1], gpu.patched_logprob[1])]:
        assert torch.allclose(a, b, atol=1e-3, equal_nan=True)


def test_a_checkpoint_written_before_the_mlp_field_still_matches():
    from slm.train import TrainConfig, stored_config

    old = dataclasses.asdict(TrainConfig())
    del old["model"]["mlp"]
    assert stored_config(old) == dataclasses.asdict(TrainConfig())
    no_mlp = dataclasses.asdict(TrainConfig(model=ind.ATTENTION_ONLY))
    assert stored_config(no_mlp) == no_mlp


def test_performance_model_refuses_a_model_without_mlp():
    from slm import perfmodel

    with pytest.raises(ValueError, match="MLP"):
        perfmodel.parameters(ind.ATTENTION_ONLY)
    with pytest.raises(ValueError, match="MLP"):
        perfmodel.predict("A2", ind.ATTENTION_ONLY)
