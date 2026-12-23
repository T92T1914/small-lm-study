# Model correctness

`src/slm/model.py` implements the GPT-2 architecture with the layout of OpenAI's GPT-2 and of the PyTorch reference in llm.c (`train_gpt2.py`): learned position embeddings, pre LayerNorm blocks with epsilon 1e-5, GELU with the tanh approximation, biases on every linear layer and an output head tied to the token embedding. Two tests check that it matches GPT-2. The first loads OpenAI's GPT-2 124M weights and compares the logits with an independent implementation. The second trains a tiny configuration until it memorizes one batch.

## Reference logits

The weights are `model.safetensors` from [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2) on the Hugging Face Hub, pinned to commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`. No account is needed to download them. OpenAI stored the attention and MLP weights in the Conv1D layout, with shape (in, out), so the loader transposes those four matrices into the (out, in) layout of `nn.Linear` and drops the causal mask buffers. Loading fails if any key or shape differs.

The reference is `GPT2LMHeadModel` from Hugging Face transformers 5.27.1, loaded from the same commit in float32 with eager attention. The two implementations share no code. They differ in the order of floating point operations: fused or separate attention kernels, `addmm` on Conv1D weights against `nn.Linear`, and the masking and softmax inside `scaled_dot_product_attention` against an explicit mask.

`tests/test_model.py` compares them on two inputs: a fixed English sentence of 25 GPT-2 tokens, and 1024 random tokens drawn with seed 1234, which reach every row of the position table and the longest attention sums. A third test runs this model on the GPU with full float32 matrix multiplications (`torch.backends.cuda.matmul.fp32_precision = "ieee"`) on both inputs against the reference on the CPU.

## The tolerance

The test allows a largest absolute logit difference of 1e-3. The value comes from three quantities.

1. The size of a rounding step. float32 carries 24 significant bits, so the unit roundoff is u = 2^-24, about 6.0e-8. The largest logits in these inputs have magnitude 164, where one unit in the last place is 2^-16, about 1.5e-5. A tolerance of 1e-3 is about 65 such units.
2. How reordering grows. Each order of summing n terms has an error of at most about n u times the sum of the absolute terms, so two orders can differ by up to about 2 n u times that sum. Under the usual model of rounding errors as independent and zero mean, the change grows like the square root of n times u instead (El Arar and colleagues, 2025, [doi:10.1137/24m1681458](https://doi.org/10.1137/24m1681458), and Hallman and Ipsen, 2023, [doi:10.1007/s00211-023-01370-y](https://doi.org/10.1007/s00211-023-01370-y), both read in abstract only). The longest sums here have n = 3072, in the second MLP projection, where n u is about 1.8e-4 and the square root of n times u about 3.3e-6, both relative to the sum of the absolute terms. Chaining the worst case through 12 layers gives a bound too loose to test against, so the tolerance is set from measurement instead, with the bound as the reason a difference of this order is expected.
3. The measured differences and the effect of real bugs. The table gives the measurements on the RTX 4090 at the revision that added the test.

| Comparison | Largest absolute logit difference |
| --- | --- |
| CPU, 25 token sentence | 8.8e-5 |
| CPU, 1024 random tokens | 6.9e-5 |
| GPU float32, 25 token sentence | 2.4e-4 |
| GPU float32, 1024 random tokens | 2.6e-4 |
| CPU, LayerNorm epsilon 1e-6 in place of 1e-5, sentence | 7.0e-3 |
| CPU, LayerNorm epsilon 1e-6 in place of 1e-5, 1024 random tokens | 1.2e-2 |
| CPU, exact GELU in place of the tanh approximation, sentence | 0.239 |
| GPU with TF32 matrix multiplications in place of float32, sentence | 0.148 |

The tolerance is about 4 times the largest GPU difference and about 7 times smaller than the change from a wrong LayerNorm epsilon, the smallest port mistake tried. `test_tolerance_catches_a_wrong_layernorm_epsilon` asserts that the epsilon change moves the logits by more than 5 times the tolerance, and `test_tolerance_catches_exact_gelu` asserts more than 100 times for exact GELU. TF32 would also fail the test, which is why the GPU test sets full float32 and restores the setting afterward. The argmax of every position also agrees with the reference on the sentence.

## Overfit test

`test_tiny_model_overfits_one_batch` builds a model with 2 layers, 2 heads, width 64, context 32 and vocabulary 128, and trains it with AdamW at learning rate 3e-3 on one batch of 4 random sequences with random targets. The first loss sits near ln 128, about 4.85, and after 300 steps the test requires a loss below 0.05. On the CPU of the study machine it reached 0.003 in about 2 seconds. A model that cannot memorize one batch has a broken gradient path, a broken loss or a broken optimizer step.

## Other checks

The parameter count of GPT-2 124M with a tied head is 124,439,808, and a test asserts it. A causality test changes the tokens after position 10 and asserts that the logits at positions 0 to 9 stay bit for bit equal.

## Limits

The reference is the Hugging Face port of GPT-2, not OpenAI's original TensorFlow code, so agreement with it shows agreement with that port. The sentence and the random sequence are two inputs, not a sweep over inputs. The comparison runs in float32 only. Training will run in bfloat16 autocast, which this test does not cover, and the GPU comparison covers the PyTorch attention backend that the dispatcher picked on native Windows on that run.
