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

## Contamination scan

The 13 gram scan of chapter 7 ran on December 23, 2026 at `bc0982c` on native Windows and is recorded in `results/contamination-2026-12-23.json`. It read all 103 FineWeb training shards (14,730,235 documents) and all 25 FineWeb-Edu training shards (2,424,659 documents), each checked against its committed hash first, and marked an item as overlapping when any of its word 13 grams occurs in a training document. Each cell gives the overlapping items and their share of the set.

| Set | Items | Shorter than 13 words | FineWeb | FineWeb-Edu |
| --- | --- | --- | --- | --- |
| HellaSwag | 10,042 | 0 | 113 (1.13%) | 33 (0.33%) |
| LAMBADA | 5,153 | 0 | 15 (0.29%) | 0 (0.00%) |
| PIQA | 1,838 | 153 | 20 (1.09%) | 2 (0.11%) |
| ARC-Easy | 2,376 | 82 | 7 (0.29%) | 24 (1.01%) |
| ARC-Challenge | 1,172 | 19 | 3 (0.26%) | 3 (0.26%) |
| SciQ | 1,000 | 11 | 43 (4.30%) | 90 (9.00%), flagged |
| MMLU | 14,042 | 300 | 298 (2.12%) | 354 (2.52%) |
| WinoGrande | 1,267 | 0 | 0 (0.00%) | 0 (0.00%) |
| GSM8K test | 1,319 | 0 | 0 (0.00%) | 0 (0.00%) |

The figure shows the same counts and shares, with the 5% line. `scripts/draw_figures.py` draws it from `results/contamination-2026-12-23.json`.

<picture>
  <source media="(max-width: 700px)" srcset="../../figures/contamination-narrow.png">
  <img src="../../figures/contamination-wide.png" alt="Bar chart of the share of each evaluation set's test items with a word 13 gram in the FineWeb and FineWeb-Edu training shards. Only SciQ in FineWeb-Edu, at 9.00%, passes the 5% flag.">
</picture>

SciQ is flagged for the FineWeb-Edu arm: 90 of its 1,000 test items share a 13 gram with the FineWeb-Edu shards, above the 5% line of chapter 7. The item text includes the support passage the model reads with each question, and 77 of the 90 match only in that passage. Its score on the 910 clean items will be reported beside the score on all 1,000 for every model trained on FineWeb-Edu. No other set passes 5% in either corpus. The next highest shares are SciQ at 4.30% in FineWeb and MMLU at 2.52% in FineWeb-Edu. The GSM8K training set shares a 13 gram with 6 of the 1,319 test questions (0.45%) and with no item of any other set.

An item shorter than 13 words cannot overlap, so the scan cannot flag the short items counted above, most of them PIQA and MMLU questions.

## Limits

The harness reads some of these sets through its own preprocessing, so an item as scored can differ from the row as stored, for example HellaSwag's cleanup of bracketed tags. The hashes pin the stored rows, not the harness's version of them. The synthetic arithmetic sets are generated from seeds in `PROTOCOL.md` and have no download, so they are not listed here, and they are scanned when they are generated. String matching after lowercasing and deleting punctuation misses paraphrased items (Yang and colleagues, 2023, arXiv 2311.04850). It also counts an item whose shared text is a passage quoted from a public source, as in MMLU's history questions, which make up 208 of its 354 overlapping items in FineWeb-Edu. The shares therefore bound contamination in neither direction.
