"""The guard every test set scoring passes through.

A scoring is allowed only if the ledger shows room under the caps in
PROTOCOL.md. The entry is appended before the scoring runs, so a scoring
that crashes still counts, and a refused scoring writes nothing.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from slm.protocol import REPO_ROOT, current_protocol_sha256, machine_block, protocol_sha256_at

LEDGER = REPO_ROOT / "ledger" / "test-scorings.jsonl"
PURPOSES = ("final", "rerun", "monitoring")
_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def git_revision(root: Path = REPO_ROOT) -> tuple[str, bool]:
    """Commit hash, and whether tracked files other than the ledger differ from it.

    The ledger itself changes with every scoring, so it is left out of the
    check. It is committed with the results it records.
    """

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                              check=True, timeout=30, **_NO_WINDOW).stdout.strip()

    try:
        revision = git("rev-parse", "HEAD")
        changes = git("status", "--porcelain", "--untracked-files=no", "--", ".",
                      ":(exclude)ledger/test-scorings.jsonl")
    except (OSError, subprocess.SubprocessError) as exc:
        raise ScoringRefused("git revision unavailable") from exc
    return revision, bool(changes)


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
    caps, splits = block["test_scoring_caps"], block["held_out_splits"]
    finals, reruns = Counter(), Counter()
    monitoring = 0
    problems = []
    for n, e in enumerate(entries, 1):
        if not isinstance(e.get("model"), str) or not e["model"].strip():
            problems.append(f"entry {n}: model must be a non empty name")
            continue
        if not isinstance(e.get("shots"), int) or isinstance(e.get("shots"), bool) or e["shots"] < 0:
            problems.append(f"entry {n}: shots must be a non negative integer")
            continue
        if e.get("task") not in splits:
            problems.append(f"entry {n}: task {e.get('task')!r} is not a held out split in the protocol")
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
            allowed = (caps["monitoring_task"], caps["monitoring_shots"], caps["monitoring_run"])
            if (e["task"], e["shots"], e.get("run")) != allowed:
                problems.append(f"entry {n}: monitoring is allowed only for task, shots and run {allowed}")
                continue
            if not e["model"].startswith(f"{caps['monitoring_run']}@"):
                problems.append(f"entry {n}: a monitoring scoring must name a {caps['monitoring_run']}@<step> checkpoint")
                continue
            monitoring += 1
            if monitoring > caps["monitoring_total"]:
                problems.append(f"entry {n}: more than {caps['monitoring_total']} monitoring scorings")
    return problems


def authorize_test_scoring(
    *, model: str, task: str, shots: int, purpose: str, run: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Record a test set scoring in the ledger, or raise ScoringRefused.

    Call this immediately before the scoring and run nothing if it raises.
    The caps come from PROTOCOL.md, and the guard refuses to work from a
    tree whose tracked files or protocol differ from the commit, so the caps
    it applies are the committed ones.
    """
    revision, dirty = git_revision()
    if dirty:
        raise ScoringRefused("tracked files differ from the commit, so the scoring could not be tied to a revision")
    if protocol_sha256_at(revision) != current_protocol_sha256():
        raise ScoringRefused("PROTOCOL.md differs from the one committed at the current revision")
    block = machine_block()
    ledger = LEDGER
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
