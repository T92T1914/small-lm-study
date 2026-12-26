# REFORMS checklist

REFORMS is a checklist of 32 items in eight modules for reporting science that uses machine learning, written by Kapoor and colleagues from a consensus of 19 researchers ([Science Advances, 2024](https://doi.org/10.1126/sciadv.adk3452), DOI 10.1126/sciadv.adk3452, read December 24, 2026). This file records where the study stands on each item, with the file that addresses it. The checklist was written for studies that use a model to support a claim about the world. In this study the model is itself the subject, so a few items apply in a narrower sense, and the entry says so.

Each item has one of four statuses. Met means the committed files address the item now. Partly met means part of the item is addressed, and a sentence starting with Missing names the rest. Waits on the runs means the method is fixed in the protocol and nothing of the item can be shown until the training runs and scorings exist. Not applicable gives its reason. The item wording is shortened here, and the paper's Table 1 holds the full text.

As of this revision, 20 items are met, 10 are partly met, 1 waits on the runs and 1 is not applicable. A test counts the statuses below and fails when this sentence disagrees with them.

## Module 1: study goals

| Item | Status | Where |
| --- | --- | --- |
| 1a. The population or distribution the claim is about | Met | The claims concern one GPT-2 124M shaped model trained with the llm.c recipe on FineWeb `sample-10BT`, smaller models of the same recipe, SmolLM2-360M as a second fine tuning subject, the held out splits of eight benchmarks, GSM8K test and the synthetic arithmetic sets. `PROTOCOL.md`, the shared recipe and chapters 2 to 9. |
| 1b. Why that population | Met | The recipe and the data follow llm.c so that the losses and scores compare with published runs. `PROTOCOL.md`, shared recipe and chapter 4, and the README lead. |
| 1c. Why machine learning methods | Not applicable | Not applicable because the study measures a language model and does not use one as a tool to study other data. The lead of `README.md` states the question. |

## Module 2: computational reproducibility

| Item | Status | Where |
| --- | --- | --- |
| 2a. The datasets, with a link that identifies them | Met | Each data card gives the Hub repository and the commit it was read at, and `data/hashes/` holds the SHA-256 of every file. `docs/data/fineweb.md`, `docs/data/fineweb-edu.md`, `docs/data/eval-sets.md`. |
| 2b. The code, with a link that identifies its version | Met | Every results file records the commit it ran at and whether the checkout was clean. `docs/environment-record.md`. |
| 2c. The computing infrastructure | Met | Every results file records the GPU, driver, CUDA, cuDNN, torch and Triton versions, the platform, clocks, power limit, peak memory and the attention backend, and a schema test checks them. `docs/environment-record.md`, `tests/test_results_schema.py`. |
| 2d. A README that says how to produce the results | Partly met | The README gives the commands for the environment, the data, every pretraining run the protocol defines, the three committed measurements and the figures. The pretraining runs are the six sweep runs, the two further seeds, the main run, the FineWeb-Edu arm and the two layer attention only model. Missing: the commands for the scaling fit, the scoring, the paired statistics and the induction study, which so far only `docs/scaling-fit.md`, `docs/scoring.md` and `docs/induction-patching.md` give, and any command for fine tuning, which has no script yet. `README.md`. |
| 2e. A reproduction script for every result | Partly met | Each committed result has its own script: `scripts/gemm_bench.py`, `scripts/measure_throughput.py`, `scripts/scan_contamination.py`, `scripts/draw_figures.py`, and `scripts/train.py` for the sweep results files, with `--rebuild-results` for the S1 run at 80 tokens per parameter. Missing: a single script that runs the whole study. |

## Module 3: data quality

| Item | Status | Where |
| --- | --- | --- |
| 3a. The sources of the data, when they were collected and how labels were made | Partly met | The data cards give each source, its license and its pinned commit, and the benchmark labels are the sources' own. Missing: the Common Crawl dumps behind each corpus, and the date the third party built the token shards, which is unknown. `docs/data/fineweb.md`, `docs/data/fineweb-edu.md`, `docs/data/eval-sets.md`. |
| 3b. The sampling frame | Met | Training text is the `sample-10BT` subset of each corpus, read from the start of the training shards. Validation is the first 100,000,000 tokens of the FineWeb stream, which no run trains on. `PROTOCOL.md`, shared recipe, and `docs/data/fineweb.md`. |
| 3c. Why the data suits the task | Met | FineWeb matches the llm.c reference run, and FineWeb-Edu is the corpus whose claimed gains chapter 5 tests. `PROTOCOL.md`, chapters 4 and 5. |
| 3d. The outcome variable, its definition and descriptive statistics | Partly met | The outcomes are defined: validation cross entropy per token, and each benchmark's `acc` or `acc_norm` with a continuous metric. Missing: their descriptive statistics, which wait on the runs. `PROTOCOL.md`, shared recipe and chapter 6. |
| 3e. The sample size and outcome frequencies | Met | The question count and the chance level of every benchmark, and the token count of every run. `PROTOCOL.md`, chapters 2, 4, 5 and 6. |
| 3f. The share of missing data | Met | No benchmark question may be missing. Every results file records how many questions were scored, and a count that differs from the protocol's table fails the scoring. The token shards are checked whole against their hashes. `PROTOCOL.md`, amendment 3 in chapter 6. |
| 3g. Why the sampling frame represents the population | Met | The claims are stated for these corpora, this recipe and these benchmark splits only, so the frame is the population. `PROTOCOL.md`, shared recipe, which says the sweep measures this recipe and not each size's best loss. |

## Module 4: data preprocessing

| Item | Status | Where |
| --- | --- | --- |
| 4a. Excluded samples and why | Met | The validation shard is never trained on, arithmetic problems that appear in the test set are removed from training and validation, and a flagged benchmark keeps its score on all items as primary. `PROTOCOL.md`, shared recipe and chapters 7 and 8. |
| 4b. How impossible or corrupt samples are handled | Partly met | Every file is checked against the SHA-256 the Hub records before use, and a provenance check compares the shards with the source rows. Missing: any filter of single documents beyond the corpora's own pipelines. `docs/data/fineweb.md`, `docs/data/fineweb-edu.md`. |
| 4c. Every transformation from raw data to model input | Partly met | The shards are GPT-2 tokens made by a third party from the source text, and the provenance check measures how far they match it. The harness formats benchmark items with its own preprocessing. Missing: a flow chart of these steps. `docs/data/fineweb.md`, `docs/data/eval-sets.md`. |

## Module 5: modeling

| Item | Status | Where |
| --- | --- | --- |
| 5a. Every model trained | Met | The four sweep sizes, the seed replicas, the main run, the FineWeb-Edu arm, the two layer attention only model and the fine tuning arms, each with its shape, tokens and seed. `PROTOCOL.md`, chapters 2 to 5, 8 and 9. |
| 5b. Why these model types | Met | The GPT-2 architecture and the llm.c recipe keep the numbers comparable with published runs, and new architectures are outside the study. `PROTOCOL.md`, shared recipe. |
| 5c. How the models are evaluated | Met | Validation loss on the held out shard, and the eight benchmarks under one pinned harness configuration with every sample logged. `PROTOCOL.md`, chapter 6, and `docs/scoring.md`. |
| 5d. How the reported models are selected | Met | Pretraining reports the last step of a fixed schedule. Fine tuning chooses a learning rate on its validation set and scores each run once at the end of its last epoch, with no checkpoint selection. `PROTOCOL.md`, chapter 8 and the test set rules. |
| 5e. Hyperparameter tuning | Met | Pretraining uses llm.c's settings at every size without tuning, which the protocol states as a limit. Fine tuning gives each method the same budget of four learning rates, on separate grids for full fine tuning and LoRA. `PROTOCOL.md`, shared recipe and chapter 8. |
| 5f. Why the baselines are appropriate | Met | OpenAI GPT-2 124M, Pythia-160M and SmolLM2-135M are scored under the same pinned harness at fixed Hub commits, with each model's training tokens beside its row. `PROTOCOL.md`, chapter 6 and amendment 3. |

## Module 6: data leakage

| Item | Status | Where |
| --- | --- | --- |
| 6a. Preprocessing and modeling use only training data | Met | The tokenizer is GPT-2's fixed vocabulary, nothing is fitted on evaluation data, and the scaling fit uses the sweep's runs only and is committed before the main run starts. `PROTOCOL.md`, chapter 2 and the test set rules. |
| 6b. Duplicates between training and test data | Partly met | The 13 gram scan covers every training shard the runs read, from both corpora, against every benchmark, and the GSM8K training set against them as well. A set over 5% is flagged, and its score on the clean items will be reported beside its score on all items. Missing: the scan of the synthetic arithmetic sets, which runs when they are generated. `docs/data/eval-sets.md`, `results/contamination-2026-12-23.json`. |
| 6c. Each input is legitimate for the task | Met | The model sees only the benchmark prompt as the pinned harness formats it, and answers are scored by log likelihood. Test splits are read only through the guard, which logs and caps every scoring. `docs/scoring.md`, `src/slm/guard.py`. |

## Module 7: metrics and uncertainty

| Item | Status | Where |
| --- | --- | --- |
| 7a. Every metric, and why the selection metric suits the task | Met | Each benchmark's metric and role is fixed in a table, with a continuous metric beside accuracy. No final model is selected by a benchmark score. `PROTOCOL.md`, chapter 6. |
| 7b. Uncertainty estimates and how they are computed | Partly met | The methods are fixed: standard errors over questions, clustered by subject for MMLU, paired intervals, Wilson intervals for small sets, the exact Clopper Pearson interval behind the chance label of WinoGrande and ARC-Challenge and the prediction interval of the scaling fit. The committed timings carry 95% intervals. Missing: the intervals of the benchmark scores and the fit, which wait on the runs. `PROTOCOL.md`, chapters 1, 2 and 6, `src/slm/stats.py` and `results/throughput-2026-12-23.json`. |
| 7c. Why each statistical test, and a check of its assumptions | Partly met | Paired tests with Holm's correction where a hypothesis has several comparisons, and an exact check of the normal approximation behind the power table at its planning values. Missing: a check of the tests' assumptions on the observed scores, which waits on the scorings. `PROTOCOL.md`, chapter 6 and amendment 5, and `src/slm/power.py`. |

## Module 8: generalizability and limitations

| Item | Status | Where |
| --- | --- | --- |
| 8a. Evidence of external validity | Waits on the runs | The comparisons with llm.c's reported loss and with the three public baselines under the same harness are the study's external check. Missing: all of them, since none has run yet. `PROTOCOL.md`, chapters 4 and 6. |
| 8b. Where the findings are not expected to hold | Partly met | The protocol states limits now: one seed per data arm, the untuned recipe at small sizes and native Windows only. The contamination shares bound contamination in neither direction, since string matching misses paraphrases and counts quoted public passages. Missing: the README section of negative results and limits, written once the results exist. `PROTOCOL.md`, chapters 1, 2 and 5, and `docs/data/eval-sets.md`. |
