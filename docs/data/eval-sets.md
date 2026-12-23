# Data card: evaluation and fine tuning sets

## Source

Each set is the split that the evaluation chapter of `PROTOCOL.md` names, read from the Hugging Face dataset repository that lm-evaluation-harness v0.4.13 uses for that task. The files are the Hub's own parquet export of each split, on the `refs/convert/parquet` branch of each repository, pinned to the commit of that branch read on December 23, 2026. None of the repositories is gated, so no account is needed.

`scripts/hash_eval_sets.py` downloads every file, checks it against the SHA-256 the Hub records for it and writes `data/hashes/eval-sets.json`, which holds the commit, the row count and the SHA-256 and size of every file. The row counts there come from the Hugging Face dataset viewer, and every one equals the count in the protocol's evaluation table.

| Set | Repository, config and split | Rows | Bytes | License on the dataset card | Use |
| --- | --- | ---: | ---: | --- | --- |
| `hellaswag` | [`Rowan/hellaswag`](https://huggingface.co/datasets/Rowan/hellaswag) default, validation | 10,042 | 6,315,951 | not stated | core suite, monitoring |
| `lambada_openai` | [`EleutherAI/lambada_openai`](https://huggingface.co/datasets/EleutherAI/lambada_openai) default, test | 5,153 | 1,157,764 | MIT | core suite |
| `piqa` | [`baber/piqa`](https://huggingface.co/datasets/baber/piqa) default, validation | 1,838 | 299,694 | not stated | core suite |
| `arc_easy` | [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) ARC-Easy, test | 2,376 | 346,257 | CC BY-SA 4.0 | core suite |
| `arc_challenge` | [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) ARC-Challenge, test | 1,172 | 203,808 | CC BY-SA 4.0 | reported, no hypothesis |
| `sciq` | [`allenai/sciq`](https://huggingface.co/datasets/allenai/sciq) default, test | 1,000 | 342,808 | CC BY-NC 3.0 | core suite |
| `mmlu` | [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) all, test | 14,042 | 3,504,718 | MIT | core suite, as `mmlu_continuation` |
| `winogrande` | [`allenai/winogrande`](https://huggingface.co/datasets/allenai/winogrande) winogrande_xl, validation | 1,267 | 85,928 | not stated | reported, no hypothesis |
| `gsm8k_test` | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) main, test | 1,319 | 419,088 | MIT | fine tuning test set |
| `gsm8k_train` | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) main, train | 7,473 | 2,306,545 | MIT | fine tuning training set |

## License and attribution

The license column gives what each dataset card on the Hub states. Where a card states none, this study has not checked the license of the original release. SciQ is licensed for noncommercial use only, which covers this study. The study commits only hashes and counts, never the items themselves, and it reports scores, not text from the sets.

## Download

On December 23, 2026 all ten splits, 14,982,561 bytes in all, downloaded and verified in under a minute.

## Limits

The harness reads some of these sets through its own preprocessing, so an item as scored can differ from the row as stored, for example HellaSwag's cleanup of bracketed tags. The hashes pin the stored rows, not the harness's version of them. The synthetic arithmetic sets are generated from seeds in `PROTOCOL.md` and have no download, so they are not listed here. The 13 gram scan of the training shards against these sets runs in the contamination step, and its result is not yet recorded.
