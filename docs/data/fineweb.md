# Data card: FineWeb

## Source

FineWeb is a corpus of English web text that Hugging Face filtered and deduplicated from Common Crawl ([HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)). This study uses its `sample-10BT` subset, about 10 billion GPT-2 tokens. The dataset card was read on December 23, 2026 at commit `9bb295ddab0e05d785b879661af7260fed5140fc`, and the dataset is not gated.

## License and attribution

FineWeb is released under the Open Data Commons Attribution License (ODC-By) v1.0, and its use is also subject to Common Crawl's terms of use, as its card states. Attribution: Penedo and colleagues, Hugging Face, "The FineWeb Datasets", 2024 ([arXiv 2406.17557](https://arxiv.org/abs/2406.17557)). The token shards come from the repository [`kjj0/fineweb10B-gpt2`](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2), whose card gives an MIT license for its own work. The shards are a tokenization of FineWeb, so the FineWeb terms apply to them as well.

## What is used

The study downloads `kjj0/fineweb10B-gpt2` at commit `889765ea1f903759787add96995d81171b632d0c`: one validation shard and 103 training shards in llm.c's format, a 1,024 byte header followed by GPT-2 token ids as 16 bit integers. Every document starts with the end of text token 50256.

| Part | Files | Tokens |
| --- | --- | --- |
| Validation shard, `fineweb_val_000000.bin` | 1 | 100,000,000 |
| Training shards, `fineweb_train_000001.bin` to `000103` | 103 | 10,255,324,043 |

The main run reads 9,890,693,120 training tokens and the sweep's largest run 2,489,319,424, both from the start of the training shards. No run reads the validation shard for training. `data/hashes/fineweb.sha256` holds the SHA-256 of every file, which `scripts/download_data.py fineweb` checks on download against the hash the Hub records.

## Provenance check

`scripts/check_provenance.py fineweb` compares the first 100 documents of the validation shard with the first rows of FineWeb `sample-10BT` as the Hugging Face dataset viewer serves them, tokenized the way llm.c's `fineweb.py` does. On December 23, 2026, 99 of the 100 documents equaled a row among the first 200, and the first 81 matched the first 81 rows in order. Document 81, counting from 0, matched none of the first 1,000 rows (`--rows 1000`). The shards were made by a third party at an unknown date, and FineWeb has had several releases, so a changed row order or a changed document is a possible cause. It was not established.

## Download

On December 23, 2026 the 104 files (20.7 GB) downloaded in 19 minutes at a throttle of 20 MB per second. `scripts/download_data.py` writes to `SLM_DATA_DIR`, or to `data/shards/` in the repository when that variable is unset, and the shards are never committed.

## Limits

The study did not tokenize FineWeb itself, so the shards rest on the third party's tokenization and on the partial check above. FineWeb is English web text with the biases of Common Crawl and of FineWeb's filters, which its card describes.
