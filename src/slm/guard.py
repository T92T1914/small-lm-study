"""The guard every test set scoring passes through.

A scoring is allowed only if the ledger shows room under the caps in
PROTOCOL.md. The entry is appended before the scoring runs, so a scoring
that crashes still counts, and a refused scoring writes nothing.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from slm.envrecord import git_revision
from slm.protocol import REPO_ROOT, current_protocol_sha256, machine_block

LEDGER = REPO_ROOT / "ledger" / "test-scorings.jsonl"
PURPOSES = ("final", "rerun", "monitoring")


class ScoringRefused(RuntimeError):
    """The protocol does not allow this test set scoring."""


def read_ledger(ledger: Path = LEDGER) -> list[dict[str, Any]]:
    if not Path(ledger).exists():
        return []
    lines = Path(ledger).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _key(entry: dict[str, Any]) -> tuple:
    return entry["model"], entry["task"], entry["shots"]


def cap_violations(entries: list[dict[str, Any]], block: dict[str, Any]) -> list[str]:
    """Every way a list of ledger entries breaks the caps, in ledger order."""
    caps, splits = block["test_scoring_caps"], block["test_splits"]
    finals, reruns, monitoring = Counter(), Counter(), Counter()
    problems = []
    for n, e in enumerate(entries, 1):
        if e.get("task") not in splits:
            problems.append(f"entry {n}: task {e.get('task')!r} is not a test split in the protocol")
            continue
        if e.get("purpose") not in PURPOSES:
            problems.append(f"entry {n}: purpose {e.get('purpose')!r} is not one of {PURPOSES}")
            continue
        if e["purpose"] == "final":
            finals[_key(e)] += 1
            if finals[_key(e)] > caps["final"]:
                problems.append(f"entry {n}: more than {caps['final']} final scoring of {_key(e)}")
        elif e["purpose"] == "rerun":
            reruns[_key(e)] += 1
            if not e.get("reason"):
                problems.append(f"entry {n}: a rerun needs the technical failure written as its reason")
            if finals[_key(e)] == 0:
                problems.append(f"entry {n}: a rerun of {_key(e)} with no final scoring before it")
            if reruns[_key(e)] > caps["rerun"]:
                problems.append(f"entry {n}: more than {caps['rerun']} rerun of {_key(e)}")
        else:
            if not e.get("run"):
                problems.append(f"entry {n}: a monitoring scoring needs the training run it belongs to")
                continue
            monitoring[e["run"]] += 1
            if monitoring[e["run"]] > caps["monitoring_per_run"]:
                problems.append(f"entry {n}: more than {caps['monitoring_per_run']} monitoring scorings in run {e['run']!r}")
    return problems


def authorize_test_scoring(
    *, model: str, task: str, shots: int, purpose: str, run: str | None = None,
    reason: str | None = None, ledger: Path = LEDGER, block: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a test set scoring in the ledger, or raise ScoringRefused.

    Call this immediately before the scoring and run nothing if it raises.
    """
    block = block or machine_block()
    revision, dirty = git_revision()
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model, "task": task, "shots": shots, "purpose": purpose,
        "run": run, "reason": reason,
        "revision": revision, "revision_dirty": dirty,
        "protocol_sha256": current_protocol_sha256(),
    }
    entries = read_ledger(ledger)
    problems = cap_violations(entries + [entry], block)
    if problems:
        raise ScoringRefused("; ".join(problems))
    Path(ledger).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry
