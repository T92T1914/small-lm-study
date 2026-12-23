"""Check that a pretokenized shard holds the documents of its source dataset.

The first documents of a validation shard are compared with the first rows
of the source dataset, read through the Hugging Face dataset viewer and
tokenized here the way llm.c's `fineweb.py` does: the end of text token,
then `encode_ordinary` of the text. A shard document counts as matched when
some row among the first ones gives exactly the same tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import requests
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slm.data.shards import documents, load_tokens  # noqa: E402

VIEWER = "https://datasets-server.huggingface.co/rows"
SOURCES = {
    "fineweb": ("HuggingFaceFW/fineweb", "sample-10BT", "fineweb/fineweb_val_000000.bin"),
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "fineweb-edu/finewebedu_val_000000.bin"),
}


def source_rows(dataset: str, config: str, count: int) -> list[str]:
    rows = []
    while len(rows) < count:
        page = requests.get(VIEWER, params={"dataset": dataset, "config": config, "split": "train",
                                            "offset": len(rows), "length": min(100, count - len(rows))},
                            timeout=60).json()
        if not page.get("rows"):
            break
        rows += [r["row"]["text"] for r in page["rows"]]
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--docs", type=int, default=100, help="shard documents to check")
    ap.add_argument("--rows", type=int, default=200, help="source rows to compare against")
    args = ap.parse_args(argv)

    dataset, config, rel = SOURCES[args.source]
    enc = tiktoken.get_encoding("gpt2")
    rows = source_rows(dataset, config, args.rows)
    expected = {tuple(enc.encode_ordinary(t)) for t in rows}
    shard_docs = []
    for doc in documents(load_tokens(args.data_dir / rel)):
        shard_docs.append(tuple(np.asarray(doc).tolist()))
        if len(shard_docs) == args.docs:
            break
    in_order = 0
    while in_order < min(len(shard_docs), len(rows)) and shard_docs[in_order] == tuple(enc.encode_ordinary(rows[in_order])):
        in_order += 1
    unmatched = [i for i, d in enumerate(shard_docs) if d not in expected]
    print(json.dumps({"source": args.source, "dataset": dataset, "config": config,
                      "shard_documents": len(shard_docs), "source_rows": len(rows),
                      "matched": len(shard_docs) - len(unmatched), "matched_in_order_from_start": in_order,
                      "unmatched_documents": unmatched}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
