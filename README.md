# Small Language Model Study

Small Language Model Study is a set of five measured experiments with one language model as their subject. The model will have the shape of GPT-2 124M, follow the training recipe of [llm.c](https://github.com/karpathy/llm.c) and be trained from scratch on 10 billion tokens of [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) on a single NVIDIA GeForce RTX 4090. The study asks what one consumer card can establish about scaling, training data, fine tuning, evaluation and interpretability when every reported number is recomputed from logged samples and stated with its uncertainty.

As of December 26, 2026 the results of the first three of the six scaling sweep runs are committed, and no test set has been scored. The repository holds those results files, the model checked against the logits of OpenAI GPT-2 124M, the study protocol, the hashes of the tokenized training data, a 13 gram contamination scan of that data, a performance model with its measured throughput, a training runner that stops and resumes, and the fitting, scoring, statistics and induction code for the later steps, tested so far on synthetic or planted inputs. The protocol in [`PROTOCOL.md`](PROTOCOL.md) was committed before any training result, so that no hypothesis, metric, benchmark or seed list is chosen after a result has been seen. Its fifth amendment, which pinned the software of the long runs, added an exploratory coupled fit and checked the power table against an exact calculation, was written after the first sweep run had finished and changed no hypothesis, metric, prediction rule or interval.

## Planned measurements

1. Scaling prediction. A sweep of smaller models is fitted, and the predicted final loss of the main run is committed before the main run starts. The measured loss is reported against the prediction, a miss included.
2. Data ablation. FineWeb and [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) are compared at 124M parameters and 2.5 billion tokens each, question by question with paired differences.
3. Fine tuning. Full fine tuning is compared with LoRA at three ranks under equal tuning budgets and at least three seeds each, on synthetic arithmetic for this model and on GSM8K for SmolLM2-360M. Gain on the target task and forgetting elsewhere are both reported.
4. Evaluation. This model, OpenAI GPT-2 124M, Pythia-160M and SmolLM2-135M are scored under one pinned configuration of the EleutherAI [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), with question counts, chance levels, standard errors and paired intervals. A 13 gram overlap report checks the training data against every evaluation set.
5. Induction heads. Induction scores are computed for every attention head across the main run's checkpoints and aligned with the loss curve, and a causal patching experiment runs on a two layer attention only model.

A separate chapter predicts training throughput from a performance model, built from floating point operations per token and a measured matrix multiply ceiling, and then measures it.

For the main run, the reference points are a validation loss of about 3.29 after 10 billion tokens reported by llm.c ([discussion 481](https://github.com/karpathy/llm.c/discussions/481)) and the HellaSwag accuracy of OpenAI GPT-2 124M scored under the same harness configuration as this model.

## Status

| Step | Work | Status |
| --- | --- | --- |
| 1 | Environment, the model checked against OpenAI GPT-2 124M reference logits, an overfit test, an environment record in every results file, CPU tests in CI | Done. The locked environment, CPU tests in CI, the model checked against OpenAI GPT-2 124M logits ([model correctness](docs/model-correctness.md)) and the [environment record](docs/environment-record.md) exist |
| 2 | Protocol committed before any training result, with a cap on test set scorings | Done. [`PROTOCOL.md`](PROTOCOL.md) holds the hypotheses, metrics, seeds, power calculation and caps, and a guard logs every test set scoring |
| 3 | FineWeb and FineWeb-Edu as GPT-2 tokens, evaluation set hashes, the 13 gram scan, a data card for each dataset | Done. The token shards download without an account at pinned commits, each file is checked against the SHA-256 the Hub records and the hashes are committed, and each source has a data card ([FineWeb](docs/data/fineweb.md), [FineWeb-Edu](docs/data/fineweb-edu.md), [evaluation sets](docs/data/eval-sets.md)). The 13 gram scan is tested on planted overlaps and ran over every training shard on December 23, 2026 |
| 4 | Performance model with committed throughput predictions, and a training runner that stops at a checkpoint and resumes | Done. The FLOPs count and the [throughput predictions](docs/performance-model.md) were committed before any timing, and the [segment runner](docs/segment-runner.md) resumes a stopped run to the same losses in a test and records validation loss, step times and the weights the induction study needs. In the measured run on December 23, 2026 every size trained faster than predicted: GPT-2 124M ran at 118,200 tokens per second against 92,000 predicted, 63% of the measured 160.6 TFLOPS matrix multiply ceiling, and the smallest size at 400,000 against 245,600. Each miss over 25% carries a reason or the words not explained in the performance model |
| 5 | Scaling sweep and seed replicas | In progress. The first of the six sweep runs, at the smallest size of 30.3 million parameters, reached a final validation loss of 4.8607 nats per token over the whole FineWeb validation shard after 0.607 billion tokens, 20 tokens per parameter ([results file](results/sweep-S1-seed0.json)). The second, at the same size with four times the tokens, reached 4.0325 nats per token over the whole FineWeb validation shard after 2.427 billion tokens, 80 tokens per parameter ([results file](results/sweep-S1-80tpp-seed0.json)). Its file was written again from the run's checkpoint, with one stop record reduced to the kind of stop and the commit that rebuilt it in the `rebuilt` field. The third, at the next size of 51.5 million parameters, reached 4.1732 nats per token over the whole FineWeb validation shard after 1.030 billion tokens, 20 tokens per parameter ([results file](results/sweep-S2-seed0.json)). Each run comes from one seed and carries no interval. The scaling fits and the script that writes the main run prediction from the sweep's results files exist, with their stopping rules fixed in the protocol first. On losses generated from known constants the fit recovers the constants and the prediction ([scaling fit](docs/scaling-fit.md)). No fit is made before all six runs exist |
| 6 | Main run of 10 billion tokens and the FineWeb-Edu arm | Not started |
| 7 | Evaluation against the three public baselines and the contamination report | In progress. The paired statistics are in `src/slm/stats.py` with hand checked tests, and `src/slm/evalstats.py` recomputes each benchmark row and each paired comparison from the logged samples, matching the harness's own scores and standard errors on the tasks its tests build ([statistics from the samples](docs/scoring.md#statistics-from-the-samples)). The contamination scan flags SciQ for the FineWeb-Edu arm, with 90 of its 1,000 test items sharing a 13 gram with the training text, most of them in the support passage shown with each question, and finds no other set above 5% in either corpus ([scan](docs/data/eval-sets.md#contamination-scan)). The harness is pinned in the protocol as `lm_eval` 0.4.13, with the three baselines at fixed Hub commits, and the [scoring script](docs/scoring.md) asks the test set guard for each scoring before the harness reads a held out split, then logs each question's log likelihoods and hashes without its text. A test recomputes every measured number in this README from the committed results files, and fails on any other number that is not listed with its reason, such as a model name, a date or a design value. No model has been scored yet |
| 8 | Fine tuning | Not started |
| 9 | Induction head study | In progress. The induction score and the activation patching test of H5 are in `src/slm/induction.py`, checked on a model whose induction circuit is built by hand, where the induction head recovers the whole patching metric and two random heads recover none of it ([induction and patching](docs/induction-patching.md)). A bump in the training loss is defined in the protocol before any main run loss exists, and the rule that finds its step range is tested on planted bumps ([loss bump](docs/loss-bump.md)). The two layer attention only model is defined and has not been trained |
| 10 | Model card, figures and reproduction commands | In progress. Two figures, the measured throughput beside its prediction and the [contamination scan](docs/data/eval-sets.md#contamination-scan), are drawn from their results files with receipts that a test checks. The [REFORMS checklist](docs/reforms.md) records where the study stands on each of its items. The model card and the other figures wait on the runs |

The figure sets the measured training throughput of each sweep size beside the prediction committed before the run. It is drawn from the results file by `scripts/draw_figures.py`, as the section on figures below describes.

<picture>
  <source media="(max-width: 700px)" srcset="figures/throughput-narrow.png">
  <img src="figures/throughput-wide.png" alt="Measured training throughput of the four sweep sizes, each beside the prediction committed before the run">
</picture>

## Environment

The environment is pinned in `requirements.lock`: Python 3.13, torch 2.15.0 built for CUDA 13.2, triton-windows 3.9 for `torch.compile` on Windows, and tiktoken for the GPT-2 tokenizer. On the Windows 11 machine with the RTX 4090 it installs and checks with these commands.

```
python -m pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu132
python -m pytest -q
```

Tests marked `gpu` are skipped on a machine without a CUDA device. Continuous integration runs the rest on Linux with the CPU build of torch.

## Data

The training data is about 26 GB of token shards, downloaded at a throttled 20 MB per second and kept outside the repository. Set `SLM_DATA_DIR` to the folder for them, or leave it unset to use `data/shards/`, which git ignores.

```
python scripts/download_data.py fineweb
python scripts/download_data.py fineweb-edu
python scripts/hash_eval_sets.py
```

Each command checks every file against the SHA-256 the Hugging Face Hub records and writes the hashes under `data/hashes/`, so `git diff` shows any change from the committed copies.

## Training

Every pretraining run of the study is trained by `scripts/train.py`, with one command for each run that the protocol defines. The sizes, step counts, seeds and data come from [`PROTOCOL.md`](PROTOCOL.md), and a test fails when a command below differs from the protocol's list of runs or no longer parses. The commands are in the protocol's order: the six runs of the scaling sweep, the two further seeds of the seed spread, the main run, the FineWeb-Edu arm and the two layer attention only model of the induction study.

```
python scripts/train.py --size S1 --steps 1158 --seed 0 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/sweep-S1-seed0/checkpoint.pt --results-name sweep-S1-seed0 --compile --idle-minutes 0
python scripts/train.py --size S1 --steps 4630 --seed 0 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/sweep-S1-80tpp-seed0/checkpoint.pt --results-name sweep-S1-80tpp-seed0 --compile --idle-minutes 0
python scripts/train.py --size S2 --steps 1964 --seed 0 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/sweep-S2-seed0/checkpoint.pt --results-name sweep-S2-seed0 --compile --idle-minutes 0
python scripts/train.py --size S2 --steps 7855 --seed 0 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/sweep-S2-80tpp-seed0/checkpoint.pt --results-name sweep-S2-80tpp-seed0 --compile --idle-minutes 0
python scripts/train.py --size S3 --steps 3131 --seed 0 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/sweep-S3-seed0/checkpoint.pt --results-name sweep-S3-seed0 --compile --idle-minutes 0
python scripts/train.py --size S4 --steps 4748 --seed 0 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/sweep-S4-seed0/checkpoint.pt --results-name sweep-S4-seed0 --compile --idle-minutes 0
python scripts/train.py --size S2 --steps 1964 --seed 1 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/seed-S2-seed1/checkpoint.pt --results-name seed-S2-seed1 --compile --idle-minutes 0
python scripts/train.py --size S2 --steps 1964 --seed 2 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/seed-S2-seed2/checkpoint.pt --results-name seed-S2-seed2 --compile --idle-minutes 0
python scripts/train.py --size S4 --steps 18865 --seed 0 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/main-S4-seed0/checkpoint.pt --weights-dir runs/main-S4-seed0/weights --results-name main-S4-seed0 --compile --idle-minutes 0
python scripts/train.py --size S4 --steps 4748 --seed 0 --shards data/shards/fineweb-edu --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/edu-S4-seed0/checkpoint.pt --results-name edu-S4-seed0 --compile --idle-minutes 0
python scripts/train.py --size A2 --steps 1908 --seed 0 --shards data/shards/fineweb --val-shard data/shards/fineweb/fineweb_val_000000.bin --checkpoint runs/attn-A2-seed0/checkpoint.pt --weights-dir runs/attn-A2-seed0/weights --results-name attn-A2-seed0 --compile --idle-minutes 0
```

Each command runs one segment of under two hours and exits. Running the same command again resumes from the checkpoint, and once the last step is done the run writes `results/<name>.json` and later starts exit at once. Every run validates on the FineWeb validation shard, the FineWeb-Edu arm included, as the protocol defines validation loss. The main run and the two layer model also save bfloat16 weights for the induction study. Checkpoints and weights go under `runs/`, which git ignores. The paths assume the default data folder of the Data section, and with `SLM_DATA_DIR` set the same prefix changes in `--shards` and `--val-shard`. Without `--idle-minutes 0` a run refuses to start unless it runs in the console session and the keyboard has been idle for the minutes the flag gives, and once started it stops at the next input. On a shared machine, `--lock-file`, `--block-process` and a positive `--idle-minutes` hold a segment back while another job or a person needs the machine, as the [segment runner](docs/segment-runner.md) describes.

## Measurements

Each committed measurement has one command. Every one is a heavy job on the card or the processor, and each stops before any work if its dated results file already exists, so a committed result is never overwritten.

```
python scripts/gemm_bench.py
python scripts/measure_throughput.py --data data/shards/fineweb
python scripts/scan_contamination.py --data-dir data/shards
```

The first times the matrix multiply ceiling into `results/gemm-<date>.json`. The second trains each sweep size briefly and writes `results/throughput-<date>.json`, using the newest GEMM results file for utilization. The third scans every training shard against every evaluation set and writes `results/contamination-<date>.json`, resuming from its part files when it is run again after stopping at its time budget. The paths assume the default data folder of the Data section. On a shared machine, `--lock-file` names a lock file that each script checks before it starts and marks while it runs.

## Figures

Every figure is drawn by code from a committed results file and never edited by hand. The type is Inter, which the first command downloads from its official release and checks against pinned hashes.

```
python scripts/draw_figures.py fetch-fonts
python scripts/draw_figures.py draw
```

Each figure comes in a wide and a narrow edition, as PNG and as SVG with its text drawn as outlines. A receipt beside it in `figures/` records the hashes of its results file, the drawing code, the fonts and every output, and a test fails when a committed figure no longer matches them.

## Hardware

Training runs on one NVIDIA GeForce RTX 4090 with 24 GB of memory under Windows 11, and evaluation will run there too. The first amendment to the protocol fixed native Windows for every pretraining run on the card, after the measured run on December 23, 2026 found the flash attention kernel selected there, and WSL2 was not measured. Every results file records the platform it ran on, and the tests reject a training results file from a run on the card that names any other platform. The machine is shared, so long runs execute in segments. The [segment runner](docs/segment-runner.md) saves the full optimizer, random number generator and data position state at each checkpoint, and the next segment resumes from it.

## License

No license has been chosen yet, so default copyright applies. Whether trained weights will be published has not been decided, and until it is, no weights are kept in this repository. Once the training code exists, this README will give the commands that rebuild them.
