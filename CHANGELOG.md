# Changelog

Versions follow semantic versioning. The version in `pyproject.toml` matches the newest entry.

## 0.1.0, December 25, 2026

The first version. It holds steps 1 to 4 of the study's ten, the work that comes before any training result: the environment, the protocol, the data, and the performance model with the segment runner. It holds no training result, and no model has been scored.

### Environment and model

- The environment is locked in `requirements.lock` on Python 3.13 with torch 2.15.0 and triton-windows 3.9.0.post30.
- The GPT-2 model loads OpenAI's GPT-2 124M weights and matches their reference logits within the tolerance [model correctness](docs/model-correctness.md) states. A tiny configuration overfits one batch.
- Every results file carries an [environment record](docs/environment-record.md), and a schema test reads all of them.
- Continuous integration runs the CPU tests on Linux as the `cpu-tests` job.

### Protocol

- [`PROTOCOL.md`](PROTOCOL.md) holds the hypotheses, metrics, seeds, power calculation and caps, committed before any training result, with five amendments dated December 23 and 24, 2026.
- A test fails when a results file names a protocol hash other than that of `PROTOCOL.md` at the commit it records.
- The test set guard logs every scoring in `ledger/test-scorings.jsonl` and refuses one beyond the protocol's cap.

### Data

- FineWeb and FineWeb-Edu token shards download without an account at pinned commits, and each file is checked against the SHA-256 the Hub records.
- Each source has a data card, and the evaluation sets have committed hashes.
- The 13 gram contamination scan ran over every training shard on December 23, 2026 and flags SciQ for the FineWeb-Edu arm ([scan](docs/data/eval-sets.md#contamination-scan)).

### Performance model and segment runner

- The FLOPs per token count is computed in code with a unit test, and the [throughput predictions](docs/performance-model.md) were committed before any timing.
- In the measured run on December 23, 2026 each of the four sweep sizes ran faster than predicted. GPT-2 124M ran at 118,200 tokens per second against 92,000 predicted.
- The [segment runner](docs/segment-runner.md) resumes a stopped run to the same losses in a test. With `--lock-file` it takes and frees a lock file, steps aside for other jobs and for input on the machine, and saves a checkpoint when it stops early or finishes.

### Work toward later steps

- Step 5. The scaling fits and the script that writes the main run prediction from the sweep's results files, checked on losses generated from known constants ([scaling fit](docs/scaling-fit.md)).
- Step 7. The paired statistics, the scoring script with `lm_eval` 0.4.13 pinned, and `src/slm/evalstats.py`, which recomputes each benchmark row and paired comparison from the logged samples ([scoring](docs/scoring.md)).
- Step 9. The induction score and the activation patching test of H5, checked on a hand built induction circuit, and the rule that finds a bump in the training loss ([induction and patching](docs/induction-patching.md), [loss bump](docs/loss-bump.md)).
- Step 10. Two figures drawn from their results files, the [REFORMS checklist](docs/reforms.md), and one README command for each measurement and each pretraining run.

### Limits

- No sweep, main run, data ablation, fine tuning or induction study result is committed.
- No license has been chosen for the code, so default copyright applies. No trained weights are kept in the repository.
