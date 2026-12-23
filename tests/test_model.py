"""The GPT-2 model: shape, causality, OpenAI's weights and the overfit check.

The tolerance on logits and the evidence behind it are in
docs/model-correctness.md.
"""

import pytest
import torch
import torch.nn.functional as F

from slm import model as model_module
from slm.model import GPT, GPT2_REPO, GPT2_REVISION, GPTConfig

# Largest absolute difference allowed between this model's float32 logits and
# the Hugging Face GPT-2 implementation's on the same weights and tokens.
LOGIT_ATOL = 1e-3

TINY = GPTConfig(block_size=32, vocab_size=128, n_layer=2, n_head=2, n_embd=64)

# Fixed text so the reference comparison is the same on every machine.
TEXT = (
    "The quick brown fox jumps over the lazy dog. In 1859 Charles Darwin "
    "published On the Origin of Species, which argued that"
)


def test_gpt2_124m_parameter_count():
    # 124,439,808 is the published count for GPT-2 124M with the output head
    # tied to the token embedding.
    assert GPT(GPTConfig()).num_parameters() == 124_439_808


def test_output_head_is_tied_to_token_embedding():
    m = GPT(TINY)
    assert m.lm_head.weight.data_ptr() == m.wte.weight.data_ptr()


def test_future_tokens_do_not_change_earlier_logits():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    x = torch.randint(0, TINY.vocab_size, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % TINY.vocab_size
    with torch.no_grad():
        a, _ = m(x)
        b, _ = m(y)
    torch.testing.assert_close(a[:, :10], b[:, :10], rtol=0, atol=0)
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_tiny_model_overfits_one_batch():
    torch.manual_seed(0)
    m = GPT(TINY)
    x = torch.randint(0, TINY.vocab_size, (4, TINY.block_size))
    y = torch.randint(0, TINY.vocab_size, (4, TINY.block_size))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    _, first = m(x, y)
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # The first loss sits near ln(128) = 4.85 for random targets. A model that
    # can memorize one batch drives it close to zero.
    assert first.item() > 4.0
    assert loss.item() < 0.05


@pytest.fixture(scope="module")
def gpt2_pair():
    tiktoken = pytest.importorskip("tiktoken")
    transformers = pytest.importorskip("transformers")
    ours = GPT.from_pretrained_gpt2().eval()
    ref = transformers.GPT2LMHeadModel.from_pretrained(
        GPT2_REPO, revision=GPT2_REVISION, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    idx = torch.tensor([tiktoken.get_encoding("gpt2").encode(TEXT)])
    with torch.no_grad():
        ref_logits = ref(idx).logits
    return ours, idx, ref_logits, ref


def test_openai_gpt2_logits_match_reference_on_cpu(gpt2_pair):
    ours, idx, ref_logits, _ = gpt2_pair
    with torch.no_grad():
        logits, _ = ours(idx)
    diff = (logits - ref_logits).abs().max().item()
    assert diff <= LOGIT_ATOL, f"max |logit difference| {diff:.3e}"
    assert torch.equal(logits.argmax(-1), ref_logits.argmax(-1))


def test_openai_gpt2_logits_match_reference_at_full_context(gpt2_pair):
    # Random tokens over all 1024 positions reach every row of the position
    # table and the longest attention sums.
    ours, _, _, ref = gpt2_pair
    idx = torch.randint(0, 50257, (1, 1024), generator=torch.Generator().manual_seed(1234))
    with torch.no_grad():
        logits, _ = ours(idx)
        ref_logits = ref(idx).logits
    diff = (logits - ref_logits).abs().max().item()
    assert diff <= LOGIT_ATOL, f"max |logit difference| {diff:.3e}"


def test_tolerance_catches_exact_gelu(gpt2_pair, monkeypatch):
    # Exact GELU in place of GPT-2's tanh approximation.
    ours, idx, ref_logits, _ = gpt2_pair
    monkeypatch.setattr(model_module.MLP, "forward", lambda self, x: self.c_proj(F.gelu(self.c_fc(x))))
    with torch.no_grad():
        logits, _ = ours(idx)
    assert (logits - ref_logits).abs().max().item() > 100 * LOGIT_ATOL


def test_tolerance_catches_a_wrong_layernorm_epsilon(gpt2_pair):
    # LayerNorm epsilon 1e-6 in place of GPT-2's 1e-5 is the smallest port
    # mistake found so far. It moves the logits by about 7e-3.
    ours, idx, ref_logits, _ = gpt2_pair
    norms = [m for m in ours.modules() if isinstance(m, torch.nn.LayerNorm)]
    try:
        for m in norms:
            m.eps = 1e-6
        with torch.no_grad():
            logits, _ = ours(idx)
    finally:
        for m in norms:
            m.eps = 1e-5
    assert (logits - ref_logits).abs().max().item() > 5 * LOGIT_ATOL


@pytest.mark.gpu
def test_openai_gpt2_logits_match_reference_on_gpu(gpt2_pair):
    ours, idx, ref_logits, ref = gpt2_pair
    random_idx = torch.randint(0, 50257, (1, 1024), generator=torch.Generator().manual_seed(1234))
    with torch.no_grad():
        random_ref = ref(random_idx).logits
    gpu = GPT(GPTConfig()).cuda().eval()
    gpu.load_state_dict(ours.state_dict())
    # Full float32 matmuls. TF32 would round inputs to 10 mantissa bits and
    # moves these logits by about 0.15.
    before = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        for name, x, expected in (("sentence", idx, ref_logits), ("1024 random tokens", random_idx, random_ref)):
            with torch.no_grad():
                logits, _ = gpu(x.cuda())
            diff = (logits.cpu() - expected).abs().max().item()
            print(f"GPU float32 max |logit difference| {diff:.3e} on {name}, {torch.cuda.get_device_name(0)}")
            assert diff <= LOGIT_ATOL, f"{name}: max |logit difference| {diff:.3e}"
    finally:
        torch.backends.cuda.matmul.fp32_precision = before
