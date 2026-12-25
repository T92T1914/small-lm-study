# Study protocol

This protocol fixes the hypotheses, metrics, benchmarks, seeds, statistical methods, compute caps and test set rules of Small Language Model Study before any training result or timing exists. It was committed on December 23, 2026, after the model and its correctness tests and before the first training run. Its purpose is to make every later deviation visible. It does not make a result correct, and preregistration helps only when it is followed ([Nosek and colleagues, 2018](https://doi.org/10.1073/pnas.1708274114)).

## How the protocol is used

Every results file records the SHA-256 hash of this file, computed over its bytes with line endings normalized to LF (`slm.protocol.protocol_sha256`). A test fails when a results file names a hash other than the hash of `PROTOCOL.md` at the commit the results file records. A change to this file is an amendment. An amendment is its own commit with a subject that starts with `Amend the protocol`, it is listed in the amendment log at the end of this file with its reason, and it never changes a hypothesis, a metric or a test set rule after the result it concerns has been seen. A result produced under an earlier version keeps that version's hash.

The machine readable block at the end holds the seeds, the held out splits, the test set scoring caps, the induction checkpoint schedule, the compute caps, the settings of the scaling fit, the pinned evaluation and the loss bump rule. Code reads them from there, so the prose and the code cannot disagree.

## Shared model and training recipe

Every pretraining run uses the GPT-2 architecture in `src/slm/model.py`, the GPT-2 tokenizer through tiktoken, context 1024, and the recipe of llm.c's GPT-2 124M run ([llm.c discussion 481](https://github.com/karpathy/llm.c/discussions/481)): AdamW with betas 0.9 and 0.95, weight decay 0.1 on weight matrices and embeddings and none on biases or LayerNorm, gradient clipping at 1.0, a batch of 524,288 tokens, a maximum learning rate of 6e-4, linear warmup over 3.71% of the steps (700 of 18,865 in the reference run), then cosine decay to zero, as in `train_gpt2.cu` at commit `daa95e0` with `final_learning_rate_frac` 0. Training runs in bfloat16 autocast with float32 master weights. The vocabulary is padded to 50,304 for speed in training, with the padded rows never used as targets, and FLOPs are counted at the stated vocabulary under the rule in the performance chapter.

The seed of a run sets the weight initialization and the order of data shards and sequences. The sweep uses the same learning rate, batch and warmup fraction at every size. A smaller model would likely reach a lower loss with a tuned learning rate, so the sweep measures this recipe, not each size's best loss, and the README says so.

Validation loss is the mean cross entropy per token over the whole FineWeb validation shard, the first 100,000,000 tokens of the tokenized FineWeb `sample-10BT` stream, which no training run reads. During training a cheaper estimate over its first 10,485,760 tokens is logged every 250 steps. The data chapter commits the shard's hash.

## Chapter 1: performance model

The throughput predictions are committed in `docs/performance-model.md` before any timing runs. The rules here fix how predictions are checked.

1. FLOPs per token for forward and backward are 6N + 12 L d T, with N every parameter of the model except the biases of linear layers, both embeddings and the LayerNorm parameters included, L layers, width d and context T. At vocabulary 50,257, GPT-2 124M has N = 124,356,864 and gives 859,387,392 FLOPs per token, about 859.4M. The code logs 6N beside it, because how the last layer is counted is part of the known gap between the Kaplan and Chinchilla fits ([Porian and colleagues, 2024](https://arxiv.org/abs/2406.19146)).
2. Model FLOPs utilization is reported against the measured bfloat16 GEMM ceiling of the card and beside NVIDIA's rated 165.2 TFLOPS for dense bfloat16 with float32 accumulation ([Ada whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)).
3. Timing uses CUDA events with a synchronize before each reading. The first `torch.compile` step and the 10 steps after it are excluded.
4. Short window throughput and end to end throughput are reported separately.
5. A timing is sampled until the 95% interval half width falls within 5% of the running mean, with at least 50 and at most 500 samples.
6. Differences under 3% count as noise.
7. Every prediction that misses its measurement by more than 25% carries a reason or the words not explained.

Before the scaling sweep, native Windows or WSL2 for the long runs is chosen from chapter 1's measured numbers and recorded as an amendment. Amendment 1 chose native Windows. Every run of the segment runner on a CUDA device, from the sweep, the seed spread, the main run, the FineWeb-Edu arm and the two layer model of chapter 9, runs on native Windows and records `native-windows` as its platform in the environment record of every segment. A test fails when a training results file in the repository records any other platform or comes from a revision older than amendment 1. Fine tuning is outside this rule and chooses its platform in its own amendment if it needs one.

Amendment 5 holds the software of those runs fixed for the whole study. Every run of the segment runner on a CUDA device uses torch 2.15.0 and triton-windows 3.9.0.post30, the pair `requirements.lock` pins, and records both in the environment record of every segment. The version that torch reports is compared without its local build tag, so `2.15.0+cu132` counts as 2.15.0. PyTorch 2.16.0 was released on December 17, 2026. Its [release notes](https://github.com/pytorch/pytorch/releases/tag/v2.16.0) say that the Windows CUDA wheels now load the CUDA runtime from NVIDIA's PyPI packages instead of bundling it, that a profiler session now records only the activities it asks for, and that `Optimizer.load_state_dict` now warns that a future release will stop casting optimizer state to the parameter's dtype. In this study the environment record names the attention backend from the operator names of a CPU profiler session, and a resumed segment calls `Optimizer.load_state_dict` on AdamW state that is float32 like its parameters, so none of these changes is known to alter a result here. A run of the study on another version would mix two software stacks in one fit, and the sweep, the seed runs and the main run are fitted and compared together. A test fails when a training results file on a CUDA device records other versions, and the runner refuses to start a segment on the card under them.

## Chapter 2: scaling sweep and prediction

**H1.** The main run's final validation loss falls inside the 95% prediction interval that the sweep's fit gives for N = 124,439,808 and D = 9,890,693,120 tokens.

| Size | Layers | Width | Heads | Parameters N | Tokens at 20 per parameter | Steps | Overtrained run, 80 per parameter |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 6 | 384 | 6 | 30,339,456 | 0.607B | 1,158 | 2.427B, 4,630 steps |
| S2 | 8 | 512 | 8 | 51,475,968 | 1.030B | 1,964 | 4.118B, 7,855 steps |
| S3 | 10 | 640 | 10 | 82,056,320 | 1.641B | 3,131 | none |
| S4 | 12 | 768 | 12 | 124,439,808 | 2.489B | 4,748 | none |

Parameter counts include both embeddings and every bias at vocabulary 50,257, and this N is the one the fit uses. Steps are tokens divided by 524,288, rounded up. All six runs use seed 0 and train on FineWeb. The S4 run is also the FineWeb arm of the data ablation.

The primary fit is L(N, D) = E + A / N^alpha + B / D^beta on the six final validation losses, fitted as in Hoffmann and colleagues ([2022](https://arxiv.org/abs/2203.15556), section 3.3 and appendix D.2): Huber loss with delta 1e-3 on the log of the loss, with A = exp(a), B = exp(b) and E = exp(e), minimized by L-BFGS from every point of the grid alpha and beta in {0, 0.5, 1, 1.5, 2}, e in {-1, -0.5, 0, 0.5, 1} and a and b in {0, 5, 10, 15, 20, 25}, keeping the fit with the lowest objective. The point prediction comes from the fit on all six runs. Six points against five parameters leave the fit weakly constrained, so the 95% prediction interval runs from the lowest to the highest of the six predictions made by refitting with one run left out, widened on each side by 1.96 times the seed standard deviation of the final validation loss measured in chapter 3, which stands for the noise of a single main run. The secondary fit is L(C) = E + K / C^gamma over the four runs at 20 tokens per parameter, with C = 6ND. It gives a point prediction only, with no interval, and H1 does not use it. The fit, both predictions and their intervals are committed before the main run starts. The README reports the measured loss against them, a miss included.

Amendment 2 fixes the details of the fit that the paragraph above leaves open. L-BFGS keeps a history of 10 pairs, adds a pair only when s . y exceeds 1e-10 times the product of their lengths, and takes each step with a backtracking line search that tries at most 60 steps, from 1 down to 2^-59, halving each time, and accepts the first that meets the Armijo condition with constant 1e-4. Each start stops when the largest entry of the gradient is at most 1e-10, when the objective falls by less than 1e-12 of its own value over 25 accepted steps, or when no step of that search along the negative gradient is accepted. The protocol counts a start that stops on one of these rules as converged. The rules test that a start has stopped moving, not that it has reached the lowest point of its basin, and a start can stop on a plateau where one term of the law has almost vanished. The stall rule is relative to the objective's own value, so its scale cannot end a start early. Hoffmann and colleagues averaged the Huber loss over their runs, and the loss scale this gave their L-BFGS-B minimizer ended the original fit before it converged ([Besiroglu and colleagues, 2024](https://doi.org/10.48550/arXiv.2404.10102), section 3). A start still running after 5,000 passes of the optimizer, a pass whose step failed included, has not converged. The kept start is still the one with the lowest objective, and no prediction is written when the kept start of the fit on all six runs, of any of the six leave one out refits or of the secondary fit has not converged. The results file also reports how many starts reach the kept objective, within one part in a million or 1e-12, and the spread of their predictions. The seed standard deviation is the sample standard deviation of the three final losses, with the sum of squared deviations divided by 2. The secondary fit uses the same objective, optimizer and rules, starting from the 150 points of the grids of e, a for log K and alpha for gamma. `src/slm/scaling.py` holds the fits and `scripts/fit_scaling.py` writes them.

Amendment 5 adds an exploratory coupled fit beside the primary fit. It changes nothing in H1, in the primary fit, in its interval or in the secondary fit. The weakest point of the primary fit is the corner the main run sits in. The main run has about 79.5 tokens per parameter at the largest size, and the sweep reaches 80 tokens per parameter only at S1 and S2, so the prediction extrapolates in N along the overtrained edge. Three 2026 preprints describe how fits fail there. Kricheli and colleagues find that designs at one or a few fixed token to parameter ratios leave the coefficients practically unidentifiable and extrapolate poorly off those ratios ([doi:10.48550/arXiv.2605.08541](https://doi.org/10.48550/arXiv.2605.08541)). Videau and colleagues find that the additive form above errs in opposite directions at the overtrained and data scarce corners, and that raising the sum of its two terms to one free exponent k cut the mean absolute percentage error 1.5 to 3 times on their grids ([doi:10.48550/arXiv.2608.07222](https://doi.org/10.48550/arXiv.2608.07222), sections 3.1 and 4.2). Lourie and colleagues name untuned hyperparameters as the main reason small scale fits fail ([doi:10.48550/arXiv.2608.11859](https://doi.org/10.48550/arXiv.2608.11859)), and every size here uses one learning rate. The coupled form is L(N, D) = E + (A / N^alpha + B / D^beta)^k. It has six parameters, as many as the sweep has runs, so with k free it could pass through every point and say nothing, and Videau and colleagues report that k and E trade off against each other even on grids of hundreds of runs. The exploratory fit therefore fixes k. It is fitted three times, with k = 0.31, 0.38 and 0.45, the lowest and highest k Videau and colleagues report across their grids and the midpoint, each time on all six runs with the objective, starting grid, optimizer and stopping rules of the primary fit, with no leave one out refits, and with no prediction written when the kept start has not converged. Each gives a point prediction of the main run's loss and its objective, reported beside the primary fit's, with no interval. No hypothesis, decision or README claim rests on them, and the README labels them exploratory.

## Chapter 3: seed spread

S2 at 1.030B tokens is trained with seeds 0, 1 and 2. The sweep's S2 run is seed 0. The result is the standard deviation of the three final validation losses and the range over the three seeds of HellaSwag `acc_norm`, ARC-Easy `acc_norm` and `mmlu_continuation` `acc`, all at 0 shot, reported beside every single seed comparison in the README. A test fails if any row that the protocol gives three seeds has fewer. The spread is descriptive and carries no hypothesis.

## Chapter 4: main run

The main run trains GPT-2 124M with seed 0 for 18,865 steps, 9,890,693,120 tokens of FineWeb, as llm.c did. It saves full checkpoints with optimizer, random number and data position state for resuming, and bfloat16 weight checkpoints for the induction study at step 0, every 50 steps to step 2,000, every 250 steps to step 10,000, then every 1,000 steps and at the last step, 82 in all.

The README reports the final validation loss on the full validation shard beside the loss of about 3.29 that llm.c reports after 10B tokens, with 3.28 from the modded nanogpt speedrun as a stretch ([modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)). Both are other trainers' numbers, so they are reference points, not tests, and the README states which loss and which data each source reports.

**H2.** On HellaSwag `acc_norm` at 0 shot under the pinned harness, this model is not more than 1.5 points below OpenAI GPT-2 124M: the lower end of the 95% interval of the paired difference (this model minus GPT-2) is above minus 1.5 points. At the planning values below (accuracy 0.30, correlation 0.5, standard error 0.46 points) the test has power of about 0.91 when the true difference is zero. HellaSwag `acc` and `acc_norm` at 0 and 10 shot are all reported. llm.c's own HellaSwag script, which gave 29.9 for llm.c's run (discussion 481) and 29.55 `acc_norm` for OpenAI GPT-2 124M (the header of [`dev/data/hellaswag.py`](https://github.com/karpathy/llm.c/blob/master/dev/data/hellaswag.py)), checks that the pipeline matches. That check is the last of the monitoring scorings below and is never the comparison.

During the run, HellaSwag is scored with llm.c's script on its validation split every 2,000 steps and at the last step, 10 scorings, for the curve in the README. These scorings are logged as monitoring and capped. The step count and schedule are fixed, so no training decision can depend on them.

## Chapter 5: data ablation

FineWeb-Edu `sample-10BT` trains a second S4 model with seed 0 for 2.489B tokens, the same budget as the sweep's S4 FineWeb run. Both are scored on the core suite under the pinned harness.

**H3.** FineWeb-Edu gives a higher score than FineWeb on the two primary metrics: ARC-Easy `acc_norm` at 0 shot and MMLU in continuation form (`mmlu_continuation`) `acc` at 0 shot. Each is a two sided test of the paired difference at level 0.05 with Holm's correction over the two. Each arm has one seed, so H3 is a statement about seed 0 of each arm, and the README sets the difference beside the seed range that chapter 3 measures on the same two benchmarks at a smaller size. The FineWeb-Edu card reports gains on MMLU, ARC and OpenBookQA as a plot only ([FineWeb-Edu card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)), which is the claim under test. Every other core benchmark is secondary and reported with its interval and no test.

## Chapter 6: evaluation

All models are scored by `lm-evaluation-harness` at one pinned version and one task configuration, committed as an amendment before the first test scoring, with `--log_samples` so that every number can be recomputed from the logged samples. The task names, shots and metrics below are fixed now.

| Benchmark | Harness task | Split | Questions | Chance | Metric | Role |
| --- | --- | --- | --- | --- | --- | --- |
| HellaSwag | `hellaswag` | validation | 10,042 | 25% | `acc_norm`, `acc` | core, H2 |
| LAMBADA | `lambada_openai` | test | 5,153 | about 0% | `acc`, perplexity | core |
| PIQA | `piqa` | validation | 1,838 | 50% | `acc_norm` | core |
| ARC-Easy | `arc_easy` | test | 2,376 | about 25% | `acc_norm` | core, H3 |
| SciQ | `sciq` | test | 1,000 | 25% | `acc_norm` | core |
| MMLU, continuation form | `mmlu_continuation` | test | 14,042 | 25% | `acc` | core, H3 |
| WinoGrande | `winogrande` | validation | 1,267 | 50% | `acc` | labeled at chance if inside the chance interval |
| ARC-Challenge | `arc_challenge` | test | 1,172 | about 25% | `acc_norm` | labeled at chance if inside the chance interval |

Chance for a multiple choice benchmark is the mean over its questions of one over the number of choices, computed from the data. Every row shows the question count, the chance level, the accuracy with its standard error, a continuous metric and the training tokens of each model. The continuous metric is the mean log likelihood the model assigns to the correct answer, read from the logged samples, because continuous metrics are less noisy than accuracy at this scale ([Madaan and colleagues, 2024](https://arxiv.org/abs/2406.10229)). All benchmarks are scored at 0 shot, and HellaSwag also at 10 shot. No subset of a benchmark is used for any comparison.

The models are this study's main run, OpenAI GPT-2 124M (training tokens not published), Pythia-160M at its final checkpoint (about 300B tokens) and SmolLM2-135M (2T tokens), each at a Hugging Face commit pinned in the same amendment as the harness.

Amendment 3 pins the harness, its task configuration and the baselines. Scoring uses `lm_eval` 0.4.13 from PyPI, installed with its `hf` extra, and the task files that release ships for the eight tasks in the table, unchanged. Each of them reads the dataset repository the data chapter hashed and scores the split in the table: `hellaswag`, `lambada_openai`, `piqa`, `arc_easy`, `sciq`, `winogrande` and `arc_challenge` at task version 1.0, and `mmlu_continuation` as the release's group of 57 subject tasks at task version 1.0 under group version 2. Every model runs through the harness's Hugging Face backend in float32 with batch size 16 on the card, with `log_samples` on and the release's default seeds: 0 for Python's generator and 1234 for NumPy, torch and the sampling of few shot examples. The baselines are pinned at these Hub commits: `openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`, the commit the model tests load, `EleutherAI/pythia-160m` at `b56d9bee36300031aeea723b73c4d62ac7fa71a2`, the head of its `step143000` branch, which holds the final checkpoint, and `HuggingFaceTB/SmolLM2-135M` at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Each model this study trains, the main run first, joins the block once it exists, named by the SHA-256 of its weights, in an amendment that also states how its weights are converted for the harness. `scripts/score.py` runs every final scoring and rerun of the eight benchmarks in the table, and calls the guard before the harness reads a held out split. The monitoring scorings and the test sets of chapter 8 do not go through it. Its samples file keeps, for every question, the task, the log likelihood and greedy flag of each choice, the index of the right choice and the length of each choice as the harness's own task gives them, each metric and the harness's hashes of the document, prompt and target, and leaves out the text of questions and answers. That is enough to recompute every number this chapter reports, including the continuous metric and the chance level, and keeps benchmark text out of the repository. The harness loads each dataset from the main branch of its repository as it stands on the day of the scoring, while the data chapter hashed the Hub's parquet export at a fixed commit, so every results file records how many questions were scored and a count that differs from the table fails the scoring.

Amendment 6 defines the chance interval that the table's WinoGrande and ARC-Challenge rows name. A model's score on either set is labeled at chance when the exact Clopper Pearson 95% interval of its accuracy, from its count of right answers out of the set's question count, holds the set's chance level, the ends included. The chance level is 0.5 for WinoGrande and, for ARC-Challenge, the mean over its questions of one over the number of choices, computed from the samples file as above. The label belongs to the accuracy in the table's Metric column, `acc` for WinoGrande and `acc_norm` for ARC-Challenge. Read the other way, the chance interval is the range of right answer counts whose exact interval holds the chance level, 599 to 668 of WinoGrande's 1,267 questions. The exact interval inverts two one sided binomial tests at 2.5% each and needs no prior, and its coverage is at least 95% at every true accuracy ([Clopper and Pearson, 1934](https://doi.org/10.1093/biomet/26.4.404)). `slm.evalstats` computes the interval and the label. A score labeled at chance is still reported with its standard error, and the label says only that the set does not tell the model from guessing at that question count.

Statistics follow Miller ([2024](https://arxiv.org/abs/2411.00640)). A score's standard error is the standard error of the mean over questions, clustered by subject for MMLU. A comparison of two models on the same benchmark reports the paired difference, its standard error, a 95% interval and the correlation of the two models' per question scores. A set with fewer than 300 items uses a Wilson interval for a single score. The README test asserts that every number in the README equals its recomputation from the logged samples.

### Power

For two models near accuracy p on n shared questions with per question correlation rho, the paired difference has variance p(1 - p) + p(1 - p) - 2 rho p(1 - p), and the smallest difference a two sided test at 0.05 detects with power 0.80 is (1.960 + 0.842) times the square root of that variance over n. The planning values are rho = 0.5, the value of Miller's worked example, and accuracies near those published for GPT-2 124M class models. Where each arm averages three seeds, the variance of the paired difference is multiplied by (1 + 2 rho_seed) / 3 with rho_seed = 0.5. That holds when rho is the correlation between the two arms' seed averages. If rho is instead the correlation between single runs of the two arms, the true variance is smaller and the three seed column is conservative. `slm.power` computes the table, and a test asserts that this table equals its recomputation.

| Benchmark | Questions | Planning accuracy | Detectable difference, one seed | Three seeds per arm |
| --- | --- | --- | --- | --- |
| HellaSwag | 10,042 | 0.30 | 1.28 points | 1.05 points |
| LAMBADA | 5,153 | 0.33 | 1.84 points | 1.50 points |
| PIQA | 1,838 | 0.63 | 3.16 points | 2.58 points |
| ARC-Easy | 2,376 | 0.42 | 2.84 points | 2.32 points |
| SciQ | 1,000 | 0.75 | 3.84 points | 3.13 points |
| MMLU, continuation form | 14,042 | 0.30 | 1.08 points | 0.88 points |
| GSM8K | 1,319 | 0.10 | 2.31 points | 1.89 points |
| Synthetic arithmetic | 10,000 | 0.50 | 1.40 points | 1.14 points |

Amendment 5 checks the one seed column against an exact calculation. For each row it sets the two arms' accuracies at the planning accuracy plus and minus half the detectable difference, with correlation rho = 0.5 between their outcomes on a question, which fixes the probabilities of the four joint outcomes. The paired test the table plans is a two sided z test at 0.05 on the mean difference, with the standard error estimated from the sample. Its statistic depends only on the counts of questions the first arm alone and the second arm alone answered correctly, which follow a multinomial distribution, so its power is a finite sum over those two counts. `slm.power.exact_paired_power` computes that sum, and a test asserts that the exact power at every detectable difference, taken from `slm.power` before it is rounded for the table, lies within 0.006 of 0.80. The normal approximation behind the table is the reason for any gap. The printed values, rounded to 0.01 points, are checked by the test that recomputes the table. The check answers Kotawala's finding that the common shortcut of taking the per arm sample size from Cohen's h and multiplying it by 1 minus rho misses the sample a paired comparison needs by about a factor of two for close comparisons ([Kotawala, 2026](https://doi.org/10.48550/arXiv.2605.30315), a preprint). This table uses the paired variance directly and not that shortcut. The three seed column averages seeds and is not covered by the exact check.

The data ablation's primary metrics can detect about 2.8 points on ARC-Easy and 1.1 points on MMLU. A smaller true effect would likely read as no difference, and the README reports the interval either way. The MMLU figure ignores clustering by subject, so the clustered analysis will detect less.

## Chapter 7: contamination

Every evaluation and fine tuning set is hashed with SHA-256 as downloaded, and the hashes are committed. A scan in the style of GPT-3 ([Brown and colleagues, 2020](https://arxiv.org/abs/2005.14165)) lowercases text, removes punctuation, splits on whitespace and marks an evaluation item as overlapping when any of its word 13 grams occurs in the training shards. GPT-3 filtered its training data with 13 grams and analyzed overlap with n between 8 and 13 by dataset. This study fixes n at 13 for every set, and the report counts the items shorter than 13 words, which the scan cannot flag. The report gives the overlapping fraction of each set. It covers the FineWeb and FineWeb-Edu training shards against every benchmark above, and the fine tuning training sets against GSM8K test, the arithmetic test set and the core benchmarks. Every benchmark with more than 5% of its items overlapping is flagged in the report and in the README, and its score on the items that do not overlap is reported beside the score on all items. The threshold test passes when every set over 5% carries both the flag and that second score. The score on all items stays primary, and the score on the clean items is never used in a comparison. String matching misses paraphrased items ([Yang and colleagues, 2023](https://arxiv.org/abs/2311.04850)), so the report states that limit.

## Chapter 8: fine tuning

Two arms compare full fine tuning with LoRA at ranks 16, 64 and 256, with alpha equal to twice the rank and adapters on every linear layer of attention and MLP, the settings of Biderman and colleagues ([2024](https://arxiv.org/abs/2405.09673)).

1. This study's main run model on synthetic arithmetic. Each problem is either addition of two integers with 1 to 5 digits or multiplication of two integers with 1 to 3 digits, half of each, written as `a+b=` or `a*b=` with the answer in plain digits. The training set holds 100,000 problems from seed 1000, the validation set 2,000 from seed 1001 and the test set 10,000 from seed 1002. A problem that appears in the test set is removed from training and validation.
2. SmolLM2-360M on GSM8K. The validation set is 500 problems drawn from the GSM8K training split with seed 2000, and the rest of the training split is the training set. The test set is GSM8K test, 1,319 problems.

Each method gets the same tuning budget: four learning rates at seed 0, chosen on the validation set only. The grids are 1e-5, 2e-5, 5e-5 and 1e-4 for full fine tuning and 1e-4, 2e-4, 5e-4 and 1e-3 for LoRA. GSM8K runs 3 epochs at 32 sequences per batch and length 512. Arithmetic runs 1 epoch at 64 sequences per batch. The chosen learning rate is then run with seeds 1 and 2, the seed 0 run from the search is reused, and each of the three runs is scored once on the test set at the end of its last epoch, with no checkpoint selection. The target metric is exact match of the final answer under greedy decoding with at most 256 new tokens, in the training format at 0 shot. Forgetting is measured against the base model as H4b defines it. The change in the mean of the four benchmark means, which weights each benchmark equally where the pooled measure is about two thirds HellaSwag, and the change in LAMBADA `acc` are secondary reports.

**H4a.** On both arms, full fine tuning reaches a higher target accuracy than LoRA at each rank, by a paired difference over test questions of the three seed averages, two sided at 0.05 with Holm's correction over the three ranks within each arm. The standard deviation between seeds is reported for every method.

**H4b.** On both arms, LoRA at each rank loses less of the core suite than full fine tuning. The primary measure pools the questions of HellaSwag, PIQA, ARC-Easy and SciQ, and the test is the paired difference over those questions between the three seed average of LoRA and that of full fine tuning, two sided at 0.05 with Holm's correction over the three ranks within each arm. LAMBADA is secondary.

Expected validation accuracy against the number of learning rates tried is reported for each method ([Dodge and colleagues, 2019](https://arxiv.org/abs/1909.03004)). SmolLM2-360M base scores 3.2 on GSM8K at 5 shot on its card ([model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)), and it is also scored here at 0 shot in the training format as the base row.

## Chapter 9: interpretability

The induction score of an attention head is its mean attention weight, over 200 sequences of 50 random tokens repeated once with seed 3000, from each position in the repeat to the position just after the same token's first occurrence. The tokens are drawn uniformly from ids 1,000 to 49,999 so that rare and special tokens are excluded. Every head of the main run is scored at all 82 bfloat16 checkpoints, and the curve is aligned with the training loss.

The causal test uses a two layer attention only model with 8 heads of 64, context 1024 and no MLP, trained with seed 0 on 1B FineWeb tokens under the shared recipe. Activation patching follows Zhang and Nanda ([2024](https://arxiv.org/abs/2309.16042)) with symmetric token replacement and no Gaussian noise. The clean input is a sequence of 50 random tokens repeated once. The corrupted input keeps the second half and replaces the first half with 50 other random tokens, so the second half is no longer a repeat. The metric is the mean log probability of the correct next token over positions in the second half. Zhang and Nanda recommend logit difference and advise against probability as a metric, but a logit difference needs a counterfactual answer token, and in this corrupted input no token is the answer an induction head would copy. The mean log probability is therefore the primary metric, and the mean logit of the correct token is reported beside it. The metric is taken over the predictions made at positions 50 to 98 of the 100 token input, counting from 0, which predict tokens 51 to 99. Each head's output at every position is patched from the clean run into the corrupted run, one head at a time, over 500 input pairs with seed 3001. The effect is a ratio of means: the mean over pairs of (patched minus corrupted) divided by the mean over pairs of (clean minus corrupted). Its 95% interval comes from 10,000 bootstrap resamples of the pairs with seed 3002.

**H5.** In the two layer model, at least one head in the second layer (layer 1, counting from 0) with induction score of at least 0.4 recovers at least 50% of the metric when patched alone. The test applies Holm's correction over the k second layer heads that reach the induction score: the head with the highest lower bound passes when the lower end of its interval at level 1 minus 0.05 / k is at least 0.5.

The 124M alignment is descriptive. The report gives the step at which the summed induction score of the main run's heads rises fastest and the step range of any bump in the training loss, and makes no causal claim about the 124M model, since evidence there is correlational ([Olsson and colleagues, 2022](https://arxiv.org/abs/2209.11895)).

Amendment 4 defines the bump. Olsson and colleagues list among the things that happen together at the phase change that the loss curve undergoes a period of visibly steeper improvement than the parts of the curve before and after, and they plot the derivative of the loss with respect to the log of elapsed tokens. The rule searches the steps from the first step after the warmup to the last step whose cosine learning rate is still at least a tenth of its maximum, steps 701 to 15,145 of the main run, as the run records them. The search ends there because the falling learning rate later in the decay first steepens the loss curve and then flattens it as the rate nears zero, which would make a peak of steepness with no induction in it. The warmup is left out because the fall from the starting loss is steeper than anything after it, so a rule that saw it would report a bump in every run. A bump in the warmup, the first 367,001,600 tokens of the main run, or after step 15,145 is therefore not reported, while the dense induction checkpoints every 50 steps to step 2,000 still cover the warmup. A peak also needs lower steepness after it inside the window, so a bump centered within about 0.1 decades of the window's end, after about step 12,000 of the main run, is rarely found. The losses in the window are grouped into bins 0.05 decades of step wide, starting at the first step of the window, and a bin with fewer than 5 steps is dropped. Each bin gives its median loss, the median of its log10 steps and a standard error of the median, the larger of two values. The first is the square root of pi over 2, about 1.2533, times 1.4826 times the bin's median absolute deviation over the square root of its step count. The second is a floor shared by all bins, 1.4826 times the median absolute deviation of the second differences of the bin medians, over the square root of 6, which catches noise that moves whole bins together, such as the steps that read one data shard. The steepness at each inner bin is the fall in median loss between its two neighbors over the distance between their median log10 steps, and its standard error is the root sum of squares of their standard errors over the same distance. A bump is a peak of positive steepness, higher than the bin before it and at least as high as the bin after it, whose prominence, measured as in `scipy.signal.peak_prominences`, is at least 5 times the square root of 2 times the standard error of the steepness at the peak, and at least a tenth of the steepness at the peak. Its step range covers the bins around the peak whose steepness stays above the peak minus half the prominence, from the first step of the first bin to the last step of the last. The report gives each bump's step range, its peak and prominence, and whether the interval where the summed induction score rises fastest overlaps one, counting a checkpoint at step s as the weights after s updates and the loss of step k as measured on the weights after k minus 1. `src/slm/lossbump.py` holds the rule.

## Test set rules

Selection of learning rates, checkpoints and formats uses the fine tuning validation sets and the FineWeb validation loss only. Every split in the evaluation table is a held out split for this study, whether its source calls it validation or test, and so are the GSM8K test set and the arithmetic test set. A test scoring is any scoring of one of these splits, and it runs only through `slm.guard.authorize_test_scoring`, which appends the model, task, shots, purpose, revision, protocol hash and time to `ledger/test-scorings.jsonl` before the scoring starts and refuses a scoring past the cap. The caps are:

1. One final scoring per model, task and shot setting.
2. One rerun per model, task and shot setting, only after a recorded technical failure, with the failure written in the ledger entry.
3. Ten monitoring scorings in total, only of HellaSwag at 0 shot, only in the main run, with llm.c's script. The machine readable block names that task and run, and the guard refuses monitoring of anything else.

The guard also refuses a scoring when tracked files other than the ledger differ from the commit or when the working `PROTOCOL.md` differs from the one committed at that commit, so the caps it applies are always the committed ones. The ledger is committed with the results it records. A monitoring scoring must name a checkpoint of the main run, as `main_run@<step>`. A results file that holds a test scoring with no matching ledger entry breaks this rule, and the evaluation chapter adds the test for it.

A scoring that the guard refused does not run. A rerun replaces the failed scoring and both stay in the ledger.

## Compute caps

Caps are in card hours on the RTX 4090 and include evaluation inside the chapter. They come from one planning figure, a main run of 30 hours, which sits between the 20 hours one llm.c run of 10B tokens took on a 4090 capped at 350 W ([rhysjones/gpt2-124M-edu-fineweb-10B](https://huggingface.co/rhysjones/gpt2-124M-edu-fineweb-10B)) and the 29 to 36 hours a throughput model gives at 40 to 50% utilization. Each pretraining chapter's cap is its share of the main run's training FLOPs (6ND summed over its runs: sweep 0.65, seed spread 0.09, FineWeb-Edu arm 0.25) times 30 hours, times 1.33 for slower small models and interruptions, rounded up to a whole hour. The main run's cap is 30 hours times 1.33, 40 hours. The total is about 2.3 times the main run's cap. Exceeding a chapter's cap needs an amendment before the excess is spent.

| Chapter | Cap |
| --- | --- |
| Performance model and short measured run | 3 hours |
| Scaling sweep | 26 hours |
| Seed spread | 4 hours |
| Main run | 40 hours |
| FineWeb-Edu arm | 10 hours |
| Evaluation of all models | 3 hours |
| Fine tuning, both arms | 5 hours |
| Interpretability | 1 hour |
| Total | 92 hours |

## Machine readable block

```json
{
  "protocol_version": 7,
  "long_run_platform": "native-windows",
  "long_run_software": {"torch": "2.15.0", "triton_windows": "3.9.0.post30"},
  "coupled_fit": {"k_values": [0.31, 0.38, 0.45]},
  "chance_label": {"tasks": {"winogrande": "acc", "arc_challenge": "acc_norm"}, "interval": "clopper_pearson", "level": 0.95},
  "scaling_fit": {
    "huber_delta": 0.001,
    "starts": 4500,
    "secondary_starts": 150,
    "history_pairs": 10,
    "gradient_tolerance": 1e-10,
    "stall_steps": 25,
    "stall_relative_tolerance": 1e-12,
    "max_steps": 5000,
    "armijo_c1": 0.0001,
    "max_halvings": 60,
    "curvature_tolerance": 1e-10,
    "seed_sd_ddof": 1,
    "seed_z": 1.96
  },
  "seeds": {
    "sweep": [0],
    "seed_spread_S2": [0, 1, 2],
    "main_run": [0],
    "fineweb_edu_arm": [0],
    "fine_tuning_lr_search": [0],
    "fine_tuning_final": [0, 1, 2],
    "arithmetic_data": {"train": 1000, "validation": 1001, "test": 1002},
    "gsm8k_validation_split": 2000,
    "induction_sequences": 3000,
    "patching_pairs": 3001,
    "attention_only_model": [0]
  },
  "induction_checkpoints": {
    "every_50_to": 2000,
    "every_250_to": 10000,
    "every_1000_after": true,
    "main_run_steps": 18865,
    "count": 82
  },
  "loss_bump": {
    "bin_decades": 0.05,
    "min_bin_steps": 5,
    "prominence_standard_errors": 5.0,
    "prominence_fraction": 0.1,
    "window_starts_after_warmup": true,
    "window_ends_at_lr_fraction": 0.1,
    "between_bin_floor": true
  },
  "evaluation": {
    "harness": {
      "package": "lm_eval",
      "version": "0.4.13",
      "backend": "hf",
      "dtype": "float32",
      "batch_size": 16,
      "log_samples": true,
      "random_seed": 0,
      "numpy_seed": 1234,
      "torch_seed": 1234,
      "fewshot_seed": 1234
    },
    "tasks": {
      "hellaswag": {"split": "validation", "questions": 10042, "metrics": ["acc_norm", "acc"], "shots": [0, 10], "task_version": 1.0},
      "lambada_openai": {"split": "test", "questions": 5153, "metrics": ["acc", "perplexity"], "shots": [0], "task_version": 1.0},
      "piqa": {"split": "validation", "questions": 1838, "metrics": ["acc_norm"], "shots": [0], "task_version": 1.0},
      "arc_easy": {"split": "test", "questions": 2376, "metrics": ["acc_norm"], "shots": [0], "task_version": 1.0},
      "sciq": {"split": "test", "questions": 1000, "metrics": ["acc_norm"], "shots": [0], "task_version": 1.0},
      "mmlu_continuation": {"split": "test", "questions": 14042, "metrics": ["acc"], "shots": [0], "task_version": 1.0, "subtasks": 57, "group_version": 2},
      "winogrande": {"split": "validation", "questions": 1267, "metrics": ["acc"], "shots": [0], "task_version": 1.0},
      "arc_challenge": {"split": "test", "questions": 1172, "metrics": ["acc_norm"], "shots": [0], "task_version": 1.0}
    },
    "models": {
      "gpt2": {"repository": "openai-community/gpt2", "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e"},
      "pythia-160m": {"repository": "EleutherAI/pythia-160m", "revision": "b56d9bee36300031aeea723b73c4d62ac7fa71a2"},
      "smollm2-135m": {"repository": "HuggingFaceTB/SmolLM2-135M", "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"}
    }
  },
  "held_out_splits": {
    "hellaswag": "validation",
    "lambada_openai": "test",
    "piqa": "validation",
    "arc_easy": "test",
    "sciq": "test",
    "mmlu_continuation": "test",
    "winogrande": "validation",
    "arc_challenge": "test",
    "gsm8k": "test",
    "arithmetic": "test"
  },
  "test_scoring_caps": {
    "final": 1,
    "rerun": 1,
    "monitoring_total": 10,
    "monitoring_task": "hellaswag",
    "monitoring_shots": 0,
    "monitoring_run": "main_run"
  },
  "compute_caps_hours": {
    "performance": 3,
    "scaling_sweep": 26,
    "seed_spread": 4,
    "main_run": 40,
    "fineweb_edu_arm": 10,
    "evaluation": 3,
    "fine_tuning": 5,
    "interpretability": 1,
    "total": 92
  }
}
```

## Amendment log

1. December 23, 2026. The long runs use native Windows, and WSL2 is left out. Chapter 1's measured run on native Windows at `100b219` (`results/throughput-2026-12-23.json`) found that the dispatcher selected the flash attention kernel, which a 2024 [PyTorch forum report](https://discuss.pytorch.org/t/flash-attention-compilation-warning/196692) said the native Windows wheels of that time lacked, and trained GPT-2 124M at 118,200 tokens per second in the short window, 63% of the measured 160.6 TFLOPS matrix multiply ceiling. At the end to end rate of 113,500 tokens per second the main run takes about 24 hours, inside its 40 hour cap. The scheduled task that starts the segments is a Windows task, and its idle check reads the Windows console session, which a WSL2 process cannot see. No WSL2 run was made, so the choice rests on one measured platform and on the 22% to 39% by which every size beat its prediction, not on a measured gap between the two. No training result existed when this amendment was made. `protocol_version` becomes 2 and `long_run_platform` is added to the machine readable block.
2. December 24, 2026. Chapter 2 gains the stopping rules of the fit, the rule that a fit whose kept start has not converged writes no prediction, the sample standard deviation of the seed losses and the method of the secondary fit, all of which the chapter had left open. No sweep run had started and no training result existed when this amendment was made. `protocol_version` becomes 3 and `scaling_fit` is added to the machine readable block.
3. December 24, 2026. Chapter 6 gains the pinned harness, `lm_eval` 0.4.13 with the task files it ships, the backend, precision, batch size and seeds every scoring uses, the Hub commits of the three baselines, which the chapter required before the first test scoring, the scope of the scoring script and what its samples file keeps. No test set had been scored and the ledger was empty when this amendment was made. `protocol_version` becomes 4 and `evaluation` is added to the machine readable block.
4. December 24, 2026. Chapter 9 gains the definition of a bump in the training loss, the window it is searched in and the rule that finds its step range, which the chapter asked for and did not define. No main run loss existed when this amendment was made. `protocol_version` becomes 5 and `loss_bump` is added to the machine readable block.
5. December 24, 2026. Chapter 1 fixes torch 2.15.0 and triton-windows 3.9.0.post30 for every run on the card, after PyTorch 2.16.0 changed how the Windows wheels load CUDA and what a profiler session records, and announced a change to how optimizer state loads. Chapter 2 gains an exploratory coupled fit at three fixed values of k and names the overtrained corner of the main run as the weakest point of the primary fit, after three 2026 preprints on how small scale fits fail there. The power section gains a check of its one seed column against an exact calculation. This amendment came after the first sweep run, S1 at 20 tokens per parameter, had finished on the machine at 11:30 CST with a final validation loss of 4.8607, and before its results file was committed or any other sweep run had started. Every fit needs all six sweep runs, and no fit or prediction had been made when this amendment was written. The amendment rests on the release notes and the papers it cites, and it changes no hypothesis, metric, prediction rule or interval. `protocol_version` becomes 6, and `long_run_software` and `coupled_fit` are added to the machine readable block.
6. December 25, 2026. Chapter 6 defines the chance interval that its WinoGrande and ARC-Challenge rows named without defining. A score is labeled at chance when the exact Clopper Pearson 95% interval of its accuracy at the set's question count holds the chance level. No test set had been scored when this amendment was written, and `ledger/test-scorings.jsonl` was empty. The amendment changes no hypothesis, metric or test set rule. `protocol_version` becomes 7, and `chance_label` is added to the machine readable block.
