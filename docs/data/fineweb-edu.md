# Data card: FineWeb-Edu

## Source

FineWeb-Edu is the part of FineWeb that a classifier scored as educational ([HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)). Its card says FineWeb-Edu outperforms FineWeb on popular benchmarks. This study uses its `sample-10BT` subset for the data ablation, which tests that claim at 124M parameters. The dataset card was read on December 23, 2026 at commit `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, and the dataset is not gated.

## License and attribution

FineWeb-Edu is released under ODC-By v1.0, and its use is also subject to Common Crawl's terms of use, as its card states. Attribution: Penedo and colleagues, Hugging Face, "The FineWeb Datasets", 2024 ([arXiv 2406.17557](https://arxiv.org/abs/2406.17557)). The token shards come from [`kjj0/finewebedu10B-gpt2`](https://huggingface.co/datasets/kjj0/finewebedu10B-gpt2), which has no dataset card and states no license of its own, so the FineWeb-Edu terms apply.

## What is used

The study downloads `kjj0/finewebedu10B-gpt2` at commit `440d9d739f970c5d80492e12e81d63d60622ca30`: the validation shard and the first 25 of its 99 training shards, in the same format as the FineWeb shards.

| Part | Files | Tokens |
| --- | --- | --- |
| Validation shard, `finewebedu_val_000000.bin` | 1 | 100,000,000 |
| Training shards, `finewebedu_train_000001.bin` to `000025` | 25 | 2,500,000,000 |

The FineWeb-Edu arm reads 2,489,319,424 training tokens. `data/hashes/fineweb-edu.sha256` holds the SHA-256 of every file.

## Provenance check

On December 23, 2026 `scripts/check_provenance.py fineweb-edu` found all of the first 100 documents of the validation shard among the first 200 rows of FineWeb-Edu `sample-10BT`, tokenized the llm.c way, and all 100 matched the first 100 rows in order.

## Download

On December 23, 2026 the 26 files (5.2 GB) downloaded in about 5 minutes at 20 MB per second, including one wait for another job on the machine.

## Limits

The classifier that defines FineWeb-Edu was trained on scores that Llama3-70B-Instruct gave 500,000 FineWeb samples, so what counts as educational follows that model's judgment, as the card describes. The study did not tokenize the data itself.
