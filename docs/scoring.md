# Scoring

Chapter 6 of the [protocol](../PROTOCOL.md) scores every model with one pinned version of EleutherAI's lm-evaluation-harness and one task configuration. Amendment 3, made on December 24, 2026 before any test set was scored, fixes both, together with the Hub commits of the three baselines. `scripts/score.py` runs each scoring, and `tests/test_score.py` checks the configuration and the script.

## What amendment 3 pins

The harness is `lm_eval` 0.4.13 from PyPI with its `hf` extra, listed in `requirements.lock` with every package it brings. The scoring uses the task files that release ships, unchanged, for the eight tasks in chapter 6's table. The `evaluation` entry of the protocol's machine readable block holds each task's split, question count, metrics, shot counts and task version, the backend (`hf`), the precision (float32), the batch size (16) and the four seeds (0 for Python, 1234 for NumPy, torch and the few shot sampler, the release's defaults).

| Model | Hub repository | Commit | Why this commit |
| --- | --- | --- | --- |
| `gpt2` | `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | the commit the model tests already load |
| `pythia-160m` | `EleutherAI/pythia-160m` | `b56d9bee36300031aeea723b73c4d62ac7fa71a2` | the head of the `step143000` branch, the final checkpoint |
| `smollm2-135m` | `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | the head of `main` on December 24, 2026 |

The main run does not exist yet. The amendment that adds its scoring will name its weights by SHA-256.

## Running a scoring

```
python scripts/score.py --model pythia-160m --task hellaswag --shots 0 --purpose final
```

The script refuses a model, task or shot count the evaluation block does not list, and an installed `lm_eval` other than 0.4.13, before anything is recorded. It then calls `authorize_test_scoring` from `src/slm/guard.py`, which appends the scoring to `ledger/test-scorings.jsonl` or refuses it under the protocol's limits on final, monitoring and rerun scorings. Only after the ledger entry exists does the harness load a held out split.

Each scoring writes two files. `results/eval-<model>-<task>-<shots>shot-<purpose>.json` holds the harness's results, its configuration of the task, the task versions, the question counts, the ledger entry, the environment record, the SHA-256 of the samples file and whether the harness scored as many questions as the protocol fixes. When it did not, the script also exits with status 1. `results/samples/` gets one JSON line per question with the task, the log likelihood and greedy flag of each choice, the index of the right choice, the length of each choice in characters, each metric and the harness's hashes of the document, prompt and target. The text of questions and answers is left out, so the repository republishes no benchmark text. The hashes tie each line to its question in the dataset.

Those numbers are enough for every figure chapter 6 reports. Accuracy is the share of questions whose right choice has the highest log likelihood, normalized accuracy divides each log likelihood by the length of its choice first, the continuous metric is the mean log likelihood of the right choice, and the chance level is the mean of one over the number of choices.

`--include-path`, `--device` and `--batch-size` exist for the tests, and a results file records whether its settings are the ones the protocol fixes.

## Tests

`tests/test_score.py` compares the evaluation block with chapter 6's table, with the held out splits of the guard and with the repositories and row counts in `data/hashes/eval-sets.json`. It reads the task files of the installed harness and checks that each reads the hashed repository, scores the protocol's split at the pinned task version and offers the protocol's metrics, and that `mmlu_continuation` groups 57 subject tasks over `cais/mmlu`. It also scores pinned GPT-2 on CPU on a four question task built for the test, checks that the ledger entry is written first, that a refused scoring never starts the harness and that accuracy and normalized accuracy recomputed from the samples file equal the harness's.

## Limits

No benchmark has been scored, and the ledger is empty. The harness loads each dataset at its current revision on the Hub, not at the commit `data/hashes/eval-sets.json` records, so a change to a dataset upstream that keeps its question count would go unnoticed. Each sample line carries the harness's hash of its document, which a later check could compare with the documents at the hashed commit. No such check exists yet. The task file test needs the harness installed and is skipped without it.
