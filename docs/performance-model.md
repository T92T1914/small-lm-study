# Performance model

This file holds the throughput predictions for training on the RTX 4090. They were committed in `f991c03` at 13:10 CST on December 23, 2026, 91 minutes before the first timing, and `git merge-base --is-ancestor f991c03 98f7fb2` shows the order. Chapter 1 of `PROTOCOL.md` fixes how they are checked: every prediction that misses its measurement by more than 25% carries a reason or the words not explained, and differences under 3% count as noise.

## FLOPs per token

`src/slm/flops.py` counts forward and backward FLOPs per token as 6N + 12 L d T, the count of PaLM (Chowdhery and colleagues, [2022](https://arxiv.org/abs/2204.02311), appendix B). N is every parameter except the biases of linear layers, with both embeddings and the LayerNorm parameters included and the tied output head counted once. At vocabulary 50,257 and context 1024, GPT-2 124M has N = 124,356,864 and costs 859,387,392 FLOPs per token, which a test checks against the model built in `src/slm/model.py`. The code also gives 6N alone, 746,141,184, because scaling papers differ on how the last layer and attention are counted. Model FLOPs utilization is tokens per second times the size's FLOPs per token (859.4M at S4) over the card's rate: against NVIDIA's rated 165.2 TFLOPS for dense bfloat16 with float32 accumulation ([Ada whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)) and against the measured GEMM ceiling.

## The model

`src/slm/perfmodel.py` predicts the time of one training token as the sum of five parts, each a quantity of work over a rate. Every sweep size runs at 16 sequences of 1024 tokens per forward and backward pass and accumulates gradients to the batch of 524,288 tokens.

1. **Layer products.** Each of the four weight matrices in a layer costs 6 FLOPs per weight per token, 72 d² per layer. They run at a share of the GEMM ceiling that grows with the width.
2. **Head products.** The output head costs 6 d V FLOPs per token at the padded vocabulary V = 50,304, which the training run uses, and runs at 85% of the ceiling, since its output dimension is large.
3. **Attention.** The flash kernel skips the masked half of the causal score matrix, so its forward pass costs 2 T d FLOPs per token per layer. Its backward pass recomputes the score product and does four more products, five against the forward's two, so the total is 3.5 times the forward. All four sizes have heads of size 64.
4. **Memory bound work.** In the forward pass of one layer, the LayerNorms, residual adds and GELU read and write about 48 d bytes per token, with the residual stream in float32 and the rest in bfloat16: 6 d at each LayerNorm, 10 d at each residual add and 16 d at the GELU over the 4 d hidden layer. The backward pass moves about twice that, and the model rounds the total up to 150 d. At the head, `src/slm/model.py` casts the bfloat16 logits to float32 before the loss. Per vocabulary entry per token, the cast reads 2 bytes and writes 4, the loss reads the 4 byte copy and keeps a 4 byte intermediate that it writes and reads again, its gradient writes 4 bytes, and the cast back reads 4 and writes 2, 28 bytes in all, if `torch.compile` fuses none of it. These run at 80% of the rated 1008 GB/s.
5. **Optimizer.** Each micro batch adds its gradient into a float32 buffer, 12 bytes per parameter, and AdamW in float32 moves about 28 bytes per parameter once per step. Spread over the batch, this is under 2% of the step at every size.

End to end throughput is the short window figure less 2.7% for validation (10,485,760 tokens forward only every 250 steps, at a third of a training step's cost), 0.2% for checkpoints and 1.25% for restarting and compiling at the start of each segment of at most two hours.

## Constants

These are the assumptions the predictions rest on, each chosen before measurement.

| Constant | Value | Reason |
| --- | --- | --- |
| GEMM ceiling | 150 TFLOPS | The 165.2 TFLOPS rating assumes the boost clock. A sustained tensor load at the card's power limit is expected to run slower, and the prediction is that the library's best square product reaches about 90% of the rating. |
| Layer product share at width 384, 512, 640, 768 | 60%, 68%, 72%, 76% of the ceiling | At 16,384 rows the products have inner or outer sizes of only d to 4 d. With an inner size of 384, a tile does few steps along it, so loading and storing the tile weigh more, and the share rises with the width. |
| Head product share | 85% of the ceiling | One dimension is 50,304, so each product is large and fills the card with many tiles. |
| Attention rate | 66 TFLOPS, 40% of the rating | The prediction is that the flash kernel reaches a lower share of peak than plain products, lower again at head size 64 and in the backward pass. |
| Memory bound share | 80% of 1008 GB/s | The prediction is that elementwise kernels fused by `torch.compile` reach most, not all, of the rated bandwidth. |
| Memory bound bytes | 150 d per layer, 28 per logit | Counted above. Fusion by `torch.compile` could lower them. |

## Predictions

Times are microseconds per training token. Tokens per second are rounded to the hundred and utilization to the percent.

| Size | Layer products | Head products | Attention | Memory bound | Optimizer | Total | Short window tokens/s | End to end tokens/s | MFU, rated | MFU, ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 0.71 | 0.91 | 0.25 | 2.18 | 0.03 | 4.07 | 245,600 | 235,400 | 31% | 34% |
| S2 | 1.48 | 1.21 | 0.44 | 2.51 | 0.05 | 5.70 | 175,600 | 168,300 | 38% | 42% |
| S3 | 2.73 | 1.52 | 0.70 | 2.94 | 0.08 | 7.96 | 125,700 | 120,400 | 43% | 48% |
| S4 | 4.47 | 1.82 | 1.00 | 3.46 | 0.12 | 10.87 | 92,000 | 88,200 | 48% | 53% |

At 88,200 tokens per second end to end, the main run of 18,865 steps takes about 31.2 hours of training, inside the 40 hour cap of `PROTOCOL.md`. The model says the small sizes spend more of each token on the head and on memory bound work, so their utilization is lower: at S1 the memory bound work alone takes three times as long as the layer products, mostly at the head.

The GEMM microbenchmark is predicted to give a ceiling of 150 TFLOPS on the best square product. For each size, the layer share is the summed FLOPs of that size's 12 layer products over their summed time, as a share of the measured ceiling, and it is predicted to equal the share in the table of constants. The head share is computed the same way over the head's three products and is predicted to be 85%.

## How the predictions are checked

`scripts/gemm_bench.py` times bfloat16 products under the rules of chapter 1: CUDA events after a synchronize, 10 warmup calls, then samples until the 95% interval half width is within 5% of the mean, between 50 and 500 samples. It times square products of side 4096, 8192 and 16384, whose best throughput is the measured ceiling, and every product of one training step at each sweep size: the forward product and both backward products of each linear layer and of the head. Each sample covers enough back to back calls to last about 2 ms, so the gap while the CPU launches the first call stays small, and the calls rotate through copies of the inputs larger than twice the 72 MB L2 cache together. The file also records whether cuBLAS may use reduced precision in bfloat16 reductions, which the script leaves at its default. It writes a results file with the environment record, and a test checks that its shapes add up to 6 FLOPs per weight per token.

The training measurement, `scripts/measure_throughput.py`, trains a few hundred steps of each size with the segment runner's trainer. The short window figure excludes the first compiled step and the 10 after it and samples step times under the same stopping rule. A whole segment of 110 minutes for each size would take more than seven hours of the card, so the end to end figure is derived instead: the compile with the excluded steps, one validation pass and one checkpoint save are each timed once, and they are put into a segment of 110 minutes with validation every 250 steps under this model's accounting. That figure has not been checked against wall time. No segment of the first three sweep runs lasted the full 110 minutes, and the last segment of each also holds the final validation over the whole validation shard, which no field times on its own. Utilization is reported against the ceiling the GEMM benchmark measured and beside the rated figure. Both runs take the machine's lock and wait for a quiet machine, and both results files are compared with this table, with every miss over 25% of the measurement named. This paragraph was changed on December 23, 2026, after a review of the measurement script and before any timing ran, and its wall time sentences on December 29, 2026.

## Measurements of December 23, 2026

Both runs used `main` at `100b219` on native Windows, with torch 2.15.0 for CUDA 13.2, Triton 3.9.0.post30, driver 621.47 and the card's 450 W power limit. The dispatcher chose the flash attention kernel. Each run took the machine's lock and started only after the same checks the training runner uses found the user away for more than 20 minutes and no game running. Both ran at below normal priority, as the machine's rules require of heavy jobs. Neither the checks nor the priority is stored in the results files. Every timing converged, within 50 to 56 samples. The files are `results/gemm-2026-12-23.json` and `results/throughput-2026-12-23.json`.

The GEMM ceiling measured 160.6 TFLOPS on the square product of side 8192, against the predicted 150. Side 4096 gave 131.4 and side 16384 gave 154.6.

| Size | Short window tokens/s, measured | Predicted | Miss, share of measured | End to end tokens/s, measured | Predicted | Miss | MFU, rated | MFU, measured ceiling | Layer share, measured | Predicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 400,000 | 245,600 | 38.6% | 379,900 | 235,400 | 38.0% | 51% | 52% | 81% | 60% |
| S2 | 255,200 | 175,600 | 31.2% | 244,700 | 168,300 | 31.2% | 55% | 57% | 95% | 68% |
| S3 | 175,300 | 125,700 | 28.3% | 168,700 | 120,400 | 28.6% | 61% | 62% | 87% | 72% |
| S4 | 118,200 | 92,000 | 22.2% | 113,500 | 88,200 | 22.3% | 62% | 63% | 89% | 76% |

The figure shows the short window columns with the 95% interval of each measurement, which comes from the interval of the mean step time. `scripts/draw_figures.py` draws it from `results/throughput-2026-12-23.json`.

<picture>
  <source media="(max-width: 700px)" srcset="../figures/throughput-narrow.png">
  <img src="../figures/throughput-wide.png" alt="Measured training throughput of the four sweep sizes, each beside the prediction committed before the run">
</picture>

The head share measured 86%, 91%, 87% and 76% of the ceiling at S1 to S4, against 85% predicted at every size, so no head prediction missed by more than 25%. At the measured end to end rate of S4, the main run of 9,890,693,120 tokens takes about 24.2 hours of training, against the predicted 31.2.

Every miss over 25% and its reason:

1. Short window and end to end throughput at S1, S2 and S3, 28% to 39% too low, and both utilization columns of the prediction table, which scale with throughput and miss by the same shares. The predicted column against the ceiling used the predicted 150 TFLOPS. Against that same figure the measured utilization is 56%, 61%, 67% and 68% at S1 to S4. The products alone do not account for the throughput gap. At the short window rate, with the measured ceiling and shares in place of the predicted ones, the model's GEMM time falls by 18% of the gap at S1 and by 34% to 37% at S2 to S4. The rest of the gap lies in the attention, memory bound and optimizer terms: the measured step leaves 48% of their predicted time at S1 and 60% to 65% at the other sizes. The model counted the memory bound bytes as if `torch.compile` fused none of the elementwise work, and the constants table says fusion could lower them. That is the likely reason, inferred from these totals. No kernel trace was taken, so the split among the three terms is not measured.
2. Layer product share at S1 and S2, 26% and 29% too low. The prediction had the share rise with the width. The measurement does not rise with the width: S2 at width 512 reached 95% and S4 at 768 reached 89%. Not explained.

The end to end figures are derived from timed parts, as the section above describes. Validation was timed without the compiler: one pass over 10,485,760 tokens took 16.0 s at S1 and 41.8 s at S4. These are native Windows numbers only. No WSL2 run was made.

## Limits

The model ignores the overlap of work on the card, the launch overhead of small kernels and the embedding lookups. The memory bound byte counts are estimates, not traces. The ceiling and the shares are guesses before measurement, and a miss in them carries into every row. The model says nothing about native Windows against WSL2, and the measurements so far cover native Windows only.
