# Scoring

Chapter 6 of the [protocol](../PROTOCOL.md) scores every model with one pinned version of EleutherAI's lm-evaluation-harness and one task configuration. Amendment 3, made on December 24, 2026 before any test set was scored, fixes both, together with the Hub commits of the three baselines. `scripts/score.py` runs each final scoring and rerun of the eight benchmarks in chapter 6's table, and `tests/test_score.py` checks the configuration and the script. The monitoring scorings of the main run use llm.c's script, as the test set rules say, and the GSM8K and arithmetic test sets of chapter 8 are scored elsewhere.

## What amendment 3 pins

The harness is `lm_eval` 0.4.13 from PyPI with its `hf` extra, listed in `requirements.lock` with every package it brings. The scoring uses the task files that release ships, unchanged, for the eight tasks in chapter 6's table. The `evaluation` entry of the protocol's machine readable block holds each task's split, question count, metrics, shot counts and task version, the backend (`hf`), the precision (float32), the batch size (16) and the four seeds (0 for Python, 1234 for NumPy, torch and the few shot sampler, the release's defaults).

| Model | Hub repository | Commit | Why this commit |
| --- | --- | --- | --- |
| `gpt2` | `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | the commit the model tests already load |
| `pythia-160m` | `EleutherAI/pythia-160m` | `b56d9bee36300031aeea723b73c4d62ac7fa71a2` | the head of the `step143000` branch, the final checkpoint |
| `smollm2-135m` | `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | the head of `main` on December 24, 2026 |

The models this study trains do not exist yet. Each joins the block in a later amendment, named by the SHA-256 of its weights, with the way its weights are converted for the harness.

## Running a scoring

```
python scripts/score.py --model pythia-160m --task hellaswag --shots 0 --purpose final
```

Before anything is recorded, the script refuses a model, task or shot count the evaluation block does not list, settings other than the protocol's, an installed `lm_eval` other than 0.4.13 and a results or samples file that exists already. It then fetches the model's configuration, tokenizer and safetensors weights at the pinned commit, so a failed download of the weights cannot use up a capped scoring. The datasets still download after the guard. Only then does it call `authorize_test_scoring` from `src/slm/guard.py`, which appends the scoring to `ledger/test-scorings.jsonl` or refuses it under the protocol's caps on final scorings and reruns. The harness loads a held out split only after the ledger entry exists.

Each scoring writes two files. `results/eval-<model>-<task>-<shots>shot-<purpose>.json` holds the harness's results, its configuration of the task, the task versions, the question counts, the ledger entry, the environment record, the `datasets` version, the SHA-256 of the samples file and whether the harness scored as many questions as the protocol fixes. When it did not, the script also exits with status 1. The environment record counts the tree as dirty only for files other than the ledger, as the guard does, since each scoring changes the ledger before its results are committed.

`results/samples/` gets one JSON line per question with the task, the log likelihood and greedy flag of each choice, the index of the right choice, the length of each choice in characters, each metric and the harness's hashes of the document, prompt and target. The script builds the task objects once after the guard and hands them to the harness, and the index and the lengths come from those objects through the same calls the harness's metrics make, so they hold for WinoGrande too, where the right answer is kept in the task's `doc_to_text` and every choice is a context. The text of questions and answers is left out, so the repository republishes no benchmark text. The document hash covers the document after the task's own processing, such as HellaSwag's, not the raw row, and the prompt hash covers the first request of the question.

The samples are enough for every figure chapter 6 reports. Accuracy is the share of questions whose right choice has the highest log likelihood, normalized accuracy divides each log likelihood by the length of its choice first, LAMBADA's perplexity is the exponential of minus the mean log likelihood of the last word, the continuous metric is the mean log likelihood of the right choice, and the chance level is the mean of one over the number of choices. The harness's own bootstrap of LAMBADA's perplexity error runs in one process, because on Windows its pool of every CPU would import torch once per worker, and chapter 6 computes its standard errors from the samples.

`--include-path`, `--device`, `--batch-size` and `--results-dir` exist for the tests. The first three change the scoring away from the protocol, so the script refuses them unless `--test-settings` is given too, and the results file then records that its settings are not the protocol's.

## Statistics from the samples

`src/slm/evalstats.py` computes every number chapter 6 reports from a samples file, not from the harness's summary. Accuracy takes the choice with the highest log likelihood, normalized accuracy divides each log likelihood by the length of its choice in characters first, and a tie goes to the first choice, as `numpy.argmax` breaks it inside the harness. On a cloze task such as LAMBADA, accuracy is the harness's flag that the target was the greedy continuation, and the perplexity is the exponential of minus the mean log likelihood of the target. Each recomputed accuracy is checked against the value the harness logged for that question, and a file whose values do not match is refused.

A row holds the question count, the chance level, the score with its standard error, a Wilson interval when the set has fewer than 300 questions, and the mean log likelihood of the right answer with its standard error. A WinoGrande `acc` row and an ARC-Challenge `acc_norm` row also hold the exact Clopper Pearson 95% interval of the accuracy and the label `at_chance`, true when that interval holds the chance level, as amendment 6 fixes. The interval is found from binomial tails summed in log space, and a test checks the label at the edge against exact integer arithmetic. MMLU is clustered by subject, read from the task name on each line. Two scorings are compared on the same questions, matched by task and document number and checked by the document hash and the right choice, with the paired difference, its standard error, a 95% interval, the correlation of the two models' per question scores and a two sided p value. Each comparison records the shot count and the two model names. `decide_h2` applies the threshold of chapter 4 and refuses a comparison at another shot count or in the other direction, and `decide_h3` runs the two tests of chapter 5 with the Holm correction and reports each metric on its own, since chapter 5 makes each a separate two sided test.

```
python scripts/eval_stats.py results/eval-gpt2-hellaswag-0shot-final.json
python scripts/eval_stats.py results/eval-gpt2-hellaswag-0shot-final.json --against results/eval-pythia-160m-hellaswag-0shot-final.json
```

The script prints one model's rows, or the comparison of the first model minus the second, for every metric the protocol lists for the task. It writes nothing and scores nothing.

## Tests

`tests/test_score.py` compares the evaluation block with chapter 6's table, with the held out splits of the guard and with the repositories, configurations and row counts in `data/hashes/eval-sets.json`. It reads the task files of the installed harness and checks that each reads the hashed repository and configuration, scores the protocol's split at the pinned task version and offers the protocol's metrics. It checks that `mmlu_continuation` groups, through four category tags, 57 subject tasks over `cais/mmlu` and aggregates `acc` weighted by size, and that every task file, helper module and template in the task folders used hashes to the value the wheel's `RECORD` lists.

The script tests score pinned GPT-2 on CPU on three small tasks built for the test: a multiple choice task, one shaped like WinoGrande and one shaped like LAMBADA. They check that the ledger holds the entry when the harness starts, that accuracy, normalized accuracy and perplexity recomputed from the samples file equal the harness's, that the right answer of the WinoGrande shaped task is kept, and that no question text reaches the samples. A further test reads those samples files through `slm.evalstats` and checks that each score and its standard error equal the harness's own, which divides the sample standard deviation by the square root of the question count. `tests/test_evalstats.py` checks the figures of a row and a comparison against hand worked sets of two to four questions, and checks that a pairing of files with different questions, document hashes or right choices is refused. Other tests check that a scoring the guard refuses never starts the harness, that settings outside the protocol, a failed download and a leftover samples file are refused before the guard, and that every evaluation results file in `results/` has its entry in the ledger.

## Limits

No benchmark has been scored, and the ledger is empty. The harness loads each dataset from the main branch of its repository as it stands on the day of the scoring, while `docs/data/eval-sets.md` hashed the Hub's parquet export at a fixed commit. The two can differ in format, as LAMBADA's main branch holds JSON lines files, and a change upstream that keeps the question count would go unnoticed. None of the eight datasets has been loaded through `datasets` 5.2.0 yet, because loading one is a read of a held out split. Each sample line carries the harness's hash of its document, which a later check could compare with the documents at the hashed commit. No such check exists yet. Only the WinoGrande `acc` and ARC-Challenge `acc_norm` rows get the chance label, since amendment 6 defines it for those two, so a score near chance on any other set carries its standard error and no label. Three of the harness's dependencies, `rouge_score`, `sqlitedict` and `word2number`, ship only as source and are built at install time. The task file tests need the harness installed and are skipped without it.
