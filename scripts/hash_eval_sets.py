"""Download and hash every evaluation and fine tuning set at a pinned commit.

Each set is the Hugging Face Hub's parquet export of one split, read from the
dataset repository named by the evaluation harness's task file, at the commit
of its `refs/convert/parquet` branch recorded below. Every file is checked
against the SHA-256 the Hub records for it, and `data/hashes/eval-sets.json`
records the hash, size and row count of each.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "data" / "hashes" / "eval-sets.json"
HUB = "https://huggingface.co"

# name: (repository, config, split, commit of refs/convert/parquet), read December 23, 2026.
SETS = {
    "hellaswag": ("Rowan/hellaswag", "default", "validation", "382ffb520660cc2ba98092cd8aa07cafc9c47f6d"),
    "lambada_openai": ("EleutherAI/lambada_openai", "default", "test", "fbb69b0a7114b27e902939b0e515db7b8be5737d"),
    "piqa": ("baber/piqa", "default", "validation", "3996a4ce88dbf8f1447973117bc6a38b2c5ef1d4"),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test", "5a61ed188b8810abf32686fa83eb93787cbc5f25"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test", "5a61ed188b8810abf32686fa83eb93787cbc5f25"),
    "sciq": ("allenai/sciq", "default", "test", "fe5e87d205330055013e07e9d40377da385c6dc1"),
    "mmlu": ("cais/mmlu", "all", "test", "d183e18c31b6d5563d00fb87257819c64e76b985"),
    "winogrande": ("allenai/winogrande", "winogrande_xl", "validation", "546d5aa0e42fc0fa9ad2c13260322ec969e083ee"),
    "gsm8k_test": ("openai/gsm8k", "main", "test", "a05f38c23a0e9ab0b71de8a2b4947e20f74f68f7"),
    "gsm8k_train": ("openai/gsm8k", "main", "train", "a05f38c23a0e9ab0b71de8a2b4947e20f74f68f7"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SLM_DATA_DIR", REPO_ROOT / "data" / "shards")))
    args = ap.parse_args(argv)
    out_dir = args.data_dir / "eval-sets"
    record = {}
    for name, (repo, config, split, commit) in SETS.items():
        tree = requests.get(f"{HUB}/api/datasets/{repo}/tree/{commit}/{config}/{split}", timeout=60).json()
        files = sorted((f for f in tree if f["path"].endswith(".parquet")), key=lambda f: f["path"])
        sizes = requests.get("https://datasets-server.huggingface.co/size", params={"dataset": repo}, timeout=60).json()
        rows = next(s["num_rows"] for s in sizes["size"]["splits"] if s["config"] == config and s["split"] == split)
        entry = {"repository": repo, "config": config, "split": split, "parquet_commit": commit, "rows": rows, "files": []}
        for f in files:
            data = requests.get(f"{HUB}/datasets/{repo}/resolve/{commit}/{f['path']}", timeout=120).content
            digest = sha256_bytes(data)
            if digest != f["lfs"]["oid"] or len(data) != f["size"]:
                raise RuntimeError(f"{name}: {f['path']} does not match the Hub's hash")
            dest = out_dir / name / Path(f["path"]).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            entry["files"].append({"path": f["path"], "bytes": len(data), "sha256": digest})
        record[name] = entry
        print(f"{name}: {rows} rows, {sum(x['bytes'] for x in entry['files'])} bytes", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
