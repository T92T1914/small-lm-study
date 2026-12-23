"""PROTOCOL.md as code: its hash, its machine readable block and its schedules."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "PROTOCOL.md"
_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")


def protocol_sha256(content: str | bytes) -> str:
    """SHA-256 of the protocol with line endings normalized to LF.

    Git stores the file with LF and a Windows checkout may write CRLF, so the
    hash is taken over the LF form and is the same on every machine.
    """
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def current_protocol_sha256(path: Path = PROTOCOL_PATH) -> str:
    return protocol_sha256(Path(path).read_bytes())


def protocol_sha256_at(revision: str) -> str | None:
    """Hash of PROTOCOL.md as committed at `revision`, or None if it is absent there."""
    try:
        data = subprocess.run(
            ["git", "show", f"{revision}:PROTOCOL.md"], cwd=REPO_ROOT, capture_output=True,
            check=True, timeout=30, **_NO_WINDOW,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return protocol_sha256(data)


def protocol_errors(doc: dict[str, Any]) -> list[str]:
    """Check that a results document names the protocol committed at its own revision."""
    env = doc.get("environment") or {}
    named, revision = env.get("protocol_sha256"), env.get("revision")
    if not isinstance(named, str) or not _HEX64.fullmatch(named):
        return ["environment.protocol_sha256 is not a SHA-256 hex digest"]
    if not isinstance(revision, str) or not _HEX40.fullmatch(revision):
        return ["environment.revision is not a full commit hash"]
    committed = protocol_sha256_at(revision)
    if committed is None:
        return [f"PROTOCOL.md is not committed at revision {revision!r}"]
    if named != committed:
        return [f"environment.protocol_sha256 {named[:12]} differs from PROTOCOL.md at {revision[:12]}, {committed[:12]}"]
    return []


def machine_block(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    """The JSON block under the heading Machine readable block."""
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r"^## Machine readable block\s*```json\n(.*?)\n```", text, re.S | re.M)
    if not match:
        raise ValueError("PROTOCOL.md has no machine readable block")
    return json.loads(match.group(1))


def induction_checkpoint_steps(block: dict[str, Any] | None = None) -> list[int]:
    """Steps of the main run that keep bfloat16 weights for the induction study."""
    rule = (block or machine_block())["induction_checkpoints"]
    last = rule["main_run_steps"]
    steps = set(range(0, rule["every_50_to"] + 1, 50))
    steps |= set(range(rule["every_50_to"], rule["every_250_to"] + 1, 250))
    if rule["every_1000_after"]:
        steps |= set(range(rule["every_250_to"], last, 1000))
    steps.add(last)
    return sorted(s for s in steps if s <= last)
