"""Scan the training shards and the fine tuning set for 13 gram overlap with every evaluation set.

The evaluation items come from the parquet files that `data/hashes/eval-sets.json`
pins, each checked against its recorded SHA-256 before use. Every training
shard is checked against `data/hashes/<corpus>.sha256` as it is read. Shards
are scanned by up to four worker processes below normal priority, and each
finished shard leaves a part file in the work folder, so a scan that stops at
its time budget picks up where it left off at the same revision. When every
shard of every corpus is done, the report goes to
`results/contamination-<date>.json` with the overlapping items of each set.

The scan is a heavy job. It refuses to start while another job holds the lock
file, takes the lock for itself and frees it when it ends.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slm.contamination import (  # noqa: E402
    ITEM_TEXT, N, OverlapIndex, init_worker, matched_grams, report, scan_shard, sha256_file,
)
from slm.envrecord import (  # noqa: E402
    RESULTS_DIR, detect_attention_backend, environment_record, git_revision, write_results,
)
from slm.machine import append_lock, lock_blocker  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
HASHES = REPO_ROOT / "data" / "hashes"
CORPORA = {"fineweb": "fineweb", "fineweb-edu": "fineweb-edu"}
FINE_TUNING = "gsm8k_train"
FLAG_FRACTION = 0.05  # PROTOCOL.md chapter 7
MAX_WORKERS = 4

def load_eval_items(eval_dir: Path, record_path: Path | None = None) -> dict[str, list[str]]:
    """The text of every item of every pinned set, after checking each file against its recorded hash."""
    import pyarrow.parquet as pq

    record_path = record_path or HASHES / "eval-sets.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    items: dict[str, list[str]] = {}
    for name, entry in record.items():
        rows: list[dict[str, Any]] = []
        for f in entry["files"]:
            path = eval_dir / name / Path(f["path"]).name
            digest = sha256_file(path)
            if digest != f["sha256"] or path.stat().st_size != f["bytes"]:
                raise SystemExit(f"{path} does not match the hash recorded in {record_path.name}")
            rows += pq.read_table(path).to_pylist()
        if len(rows) != entry["rows"]:
            raise SystemExit(f"{name} holds {len(rows)} rows, the record says {entry['rows']}")
        items[name] = [ITEM_TEXT[name](r) for r in rows]
    return items


def index_sha256(items: dict[str, list[str]]) -> str:
    """Fingerprint of the items and n, so a part file is reused only for the same index."""
    return hashlib.sha256(json.dumps({"n": N, "items": items}, sort_keys=True).encode("utf-8")).hexdigest()


def shard_hashes(corpus: str) -> dict[str, str]:
    out = {}
    for line in (HASHES / f"{corpus}.sha256").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split()
            out[name] = digest
    return out


def part_path(work: Path, corpus: str, shard: str) -> Path:
    return work / corpus / f"{Path(shard).stem}.json"


def pending_shards(work: Path, corpus: str, paths: list[Path], revision: str, fingerprint: str) -> list[int]:
    """Indices of shards with no part file from this revision and this index."""
    todo = []
    for i, p in enumerate(paths):
        part = part_path(work, corpus, p.name)
        if part.exists():
            doc = json.loads(part.read_text(encoding="utf-8"))
            if doc.get("revision") == revision and doc.get("index_sha256") == fingerprint:
                continue
        todo.append(i)
    return todo


def corpus_report(index: OverlapIndex, grams: set[str], documents: int, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Per set overlap of one training corpus, from the grams found in it."""
    hits = index.items_of(grams)
    per_set = report(index, hits)
    overlapping: dict[str, list[int]] = {name: [] for name in index.sizes}
    for name, i in hits:
        overlapping[name].append(i)
    for name, r in per_set.items():
        r["flagged"] = r["overlapping_fraction"] > FLAG_FRACTION
        r["overlapping_items"] = sorted(overlapping[name])
    return {"sources": sources, "documents": documents, "sets": per_set}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, required=True, help="folder holding eval-sets, fineweb and fineweb-edu")
    ap.add_argument("--work-dir", type=Path, help="part files, default <data-dir>/contamination-work")
    ap.add_argument("--corpora", nargs="+", default=list(CORPORA), choices=list(CORPORA))
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--budget-minutes", type=float, default=100.0, help="start no shard after this many minutes")
    ap.add_argument("--lock-file", type=Path)
    ap.add_argument("--job-name", default="small-lm-study")
    ap.add_argument("--defer-to", action="append", default=[])
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be between 1 and {MAX_WORKERS}")
    work = args.work_dir or args.data_dir / "contamination-work"

    revision, dirty = git_revision()
    if dirty:
        raise SystemExit("tracked files differ from the commit, so the scan would not match its revision")
    name = f"contamination-{date.today().isoformat()}"
    if (RESULTS_DIR / f"{name}.json").exists():
        raise SystemExit(f"results/{name}.json exists and is never overwritten")

    # A busy machine is refused before any work, so a waiting scan costs the
    # machine nothing. The check runs again just before the lock is taken.
    blocker = lock_blocker(args.lock_file, args.job_name, args.defer_to) if args.lock_file else None
    if blocker:
        print(f"not started: {blocker}")
        return 4
    items = load_eval_items(args.data_dir / "eval-sets")
    fingerprint = index_sha256(items)
    eval_names = [n for n in items if n != FINE_TUNING]
    index = OverlapIndex()
    for n in eval_names:
        index.add_set(n, items[n])
    # The shards are the training files the hash record names, in order, and nothing else on disk.
    recorded = {c: shard_hashes(c) for c in args.corpora}
    shards = {c: [args.data_dir / CORPORA[c] / n for n in sorted(recorded[c]) if "_train_" in n] for c in args.corpora}
    expected = {c: [recorded[c][p.name] for p in shards[c]] for c in args.corpora}
    for c, paths in shards.items():
        missing = [p.name for p in paths if not p.exists()]
        if missing or not paths:
            raise SystemExit(f"{c} lacks {len(missing)} training shards, first {missing[:1]}")
    todo = [(c, i) for c in args.corpora for i in pending_shards(work, c, shards[c], revision, fingerprint)]
    print(f"{len(todo)} shards to scan at {revision[:12]}", flush=True)

    if todo:
        blocker = lock_blocker(args.lock_file, args.job_name, args.defer_to) if args.lock_file else None
        if blocker:
            print(f"not started: {blocker}")
            return 4
        if args.lock_file:
            append_lock(args.lock_file, "busy", args.job_name,
                        f"13 gram contamination scan, CPU, {args.workers} processes below normal priority")
        # The record is taken as the round starts, under the lock. The scan runs on
        # the CPU, and the record's attention probe is this process's only GPU work,
        # so the peak memory recorded is the probe's own.
        environment = environment_record(attention=detect_attention_backend())
        started = time.monotonic()
        try:
            grams, vocabulary = sorted(index.grams), sorted(index.vocabulary)
            with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(grams, vocabulary)) as pool:
                queue, running = list(todo), {}
                while queue or running:
                    while queue and len(running) < args.workers and time.monotonic() - started < args.budget_minutes * 60:
                        c, i = queue.pop(0)
                        fut = pool.submit(scan_shard, [str(p) for p in shards[c]], i, expected[c])
                        running[fut] = c
                    if not running:
                        break
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for fut in done:
                        c = running.pop(fut)
                        part = fut.result()
                        part.update(revision=revision, index_sha256=fingerprint)
                        out = part_path(work, c, part["shard"])
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_text(json.dumps(part) + "\n", encoding="utf-8")
                        print(f"{c} {part['shard']}: {part['documents']:,} documents, {len(part['grams'])} grams,"
                              f" {part['seconds']} s", flush=True)
        finally:
            if args.lock_file:
                append_lock(args.lock_file, "free", args.job_name, "13 gram contamination scan done")
        left = [(c, i) for c in args.corpora for i in pending_shards(work, c, shards[c], revision, fingerprint)]
        if left:
            print(f"{len(left)} shards left after the budget, run again to go on")
            return 3

    if not todo:  # every shard was scanned in earlier rounds at this revision
        environment = environment_record(attention=detect_attention_backend())
    corpora = {}
    for c in args.corpora:
        parts = [json.loads(part_path(work, c, p.name).read_text(encoding="utf-8")) for p in shards[c]]
        corpora[c] = corpus_report(
            index, {g for part in parts for g in part["grams"]}, sum(part["documents"] for part in parts),
            [{k: part[k] for k in ("shard", "bytes", "sha256", "documents")} for part in parts])
    tuning_file = args.data_dir / "eval-sets" / FINE_TUNING / "0000.parquet"
    corpora[FINE_TUNING] = corpus_report(
        index, matched_grams(items[FINE_TUNING], index.grams, index.vocabulary), len(items[FINE_TUNING]),
        [{"shard": f"{FINE_TUNING}/0000.parquet", "bytes": tuning_file.stat().st_size,
          "sha256": sha256_file(tuning_file), "documents": len(items[FINE_TUNING])}])
    payload = {
        "kind": "contamination_scan",
        "n": N,
        "flag_fraction": FLAG_FRACTION,
        "index_sha256": fingerprint,
        "eval_sets": eval_names,
        "corpora": corpora,
        "limits": "String matching after lowercasing and deleting punctuation misses paraphrased items. "
                  "Items shorter than 13 words cannot overlap and are counted under items_shorter_than_n. "
                  "The synthetic arithmetic sets do not exist yet and are scanned when they are generated.",
    }
    path = write_results(name, payload, environment=environment, results_dir=RESULTS_DIR)
    for c, r in corpora.items():
        flagged = [n for n, s in r["sets"].items() if s["flagged"]]
        print(f"{c}: {r['documents']:,} documents, flagged {flagged or 'none'}")
    print(f"written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
