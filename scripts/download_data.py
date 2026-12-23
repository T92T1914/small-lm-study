"""Download the pretokenized FineWeb and FineWeb-Edu shards at pinned commits.

The shards are GPT-2 tokens in llm.c's format: a 1,024 byte header of 256
int32 values (magic 20240520, version 1, token count) followed by the tokens
as uint16. They come from Hugging Face dataset repositories that need no
account. Every file is checked against the SHA-256 that the Hub records for
it, and the hashes are written to `data/hashes/`.

Downloads are throttled, and when a lock file is given, a download waits
while another job on the machine holds it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
HASH_DIR = REPO_ROOT / "data" / "hashes"
HUB = "https://huggingface.co"


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    revision: str
    prefix: str
    train_shards: int  # how many train shards the study uses, starting at 1

    def files(self) -> list[str]:
        val = [f"{self.prefix}_val_000000.bin"]
        return val + [f"{self.prefix}_train_{i:06d}.bin" for i in range(1, self.train_shards + 1)]


SOURCES = {
    # The main run reads 9,890,693,120 tokens, so it needs 99 train shards of 100M.
    # All 103 are kept so the token count can be checked against the source.
    "fineweb": Source("fineweb", "kjj0/fineweb10B-gpt2", "889765ea1f903759787add96995d81171b632d0c", "fineweb", 103),
    # The FineWeb-Edu arm reads 2.489B tokens, so 25 train shards.
    "fineweb-edu": Source("fineweb-edu", "kjj0/finewebedu10B-gpt2", "440d9d739f970c5d80492e12e81d63d60622ca30", "finewebedu", 25),
}


def hub_hashes(src: Source) -> dict[str, tuple[str, int]]:
    """SHA-256 and size of every file at the pinned commit, from the Hub's tree API."""
    url = f"{HUB}/api/datasets/{src.repo}/tree/{src.revision}"
    tree = requests.get(url, timeout=60).json()
    return {f["path"]: (f["lfs"]["oid"], f["size"]) for f in tree if "lfs" in f}


def other_job_holds_lock(lock: Path, me: str, now: datetime | None = None) -> str | None:
    """Name of another job whose last line in the lock says busy within two hours."""
    if not lock.exists():
        return None
    now = now or datetime.now()
    last: dict[str, tuple[str, datetime]] = {}
    for line in lock.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[0] not in ("busy", "free", "waiting"):
            continue
        try:
            when = datetime.strptime(f"{parts[2]} {parts[3]}", "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        if parts[0] != "waiting":
            last[parts[1]] = (parts[0], when)
    for job, (state, when) in last.items():
        if job != me and state == "busy" and now - when < timedelta(hours=2):
            return job
    return None


def download(url: str, dest: Path, expected_sha: str, size: int, rate: float) -> float:
    """Stream url to dest at no more than `rate` bytes per second. Returns seconds taken."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha256()
    start = time.monotonic()
    done = 0
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                ahead = done / rate - (time.monotonic() - start)
                if ahead > 0:
                    time.sleep(ahead)
    if done != size or digest.hexdigest() != expected_sha:
        tmp.unlink()
        raise RuntimeError(f"{dest.name}: got {done} bytes and sha256 {digest.hexdigest()}, expected {size} and {expected_sha}")
    os.replace(tmp, dest)
    return time.monotonic() - start


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SLM_DATA_DIR", REPO_ROOT / "data" / "shards")))
    ap.add_argument("--rate-mb", type=float, default=20.0, help="throttle in MB per second")
    ap.add_argument("--lock-file", type=Path, help="wait while another job's last line in this file says busy")
    ap.add_argument("--job-name", default="small-lm-study")
    args = ap.parse_args(argv)

    src = SOURCES[args.source]
    out_dir = args.data_dir / src.name
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = hub_hashes(src)
    log = []
    for name in src.files():
        sha, size = hashes[name]
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size == size and sha256_file(dest) == sha:
            log.append({"file": name, "bytes": size, "seconds": 0.0, "status": "present"})
            continue
        while args.lock_file and (holder := other_job_holds_lock(args.lock_file, args.job_name)):
            print(f"waiting: {holder} holds the lock", flush=True)
            time.sleep(60)
        url = f"{HUB}/datasets/{src.repo}/resolve/{src.revision}/{name}"
        seconds = download(url, dest, sha, size, args.rate_mb * 1e6)
        log.append({"file": name, "bytes": size, "seconds": round(seconds, 1), "status": "downloaded"})
        print(f"{name} {size / 1e6:.0f} MB in {seconds:.0f} s", flush=True)
    HASH_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"{hashes[n][0]}  {n}" for n in src.files()]
    (HASH_DIR / f"{src.name}.sha256").write_text(
        f"# {src.repo} at {src.revision}\n" + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    json.dump(log, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
