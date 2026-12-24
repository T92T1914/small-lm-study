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
    return machine_block_from_text(Path(path).read_text(encoding="utf-8"))


def machine_block_at(revision: str) -> dict[str, Any] | None:
    """The machine readable block of PROTOCOL.md as committed at `revision`, or None if it is absent there."""
    if not _HEX40.fullmatch(revision):
        return None
    try:
        data = subprocess.run(
            ["git", "show", f"{revision}:PROTOCOL.md"], cwd=REPO_ROOT, capture_output=True,
            check=True, timeout=30, **_NO_WINDOW,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return machine_block_from_text(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):  # json.JSONDecodeError is a ValueError
        return None


def platform_errors(doc: dict[str, Any], block_at=None) -> list[str]:
    """Check a training results file against the platform amendment 1 fixed for runs on a CUDA device.

    The protocol committed at the file's own revision must name the platform,
    so a run from before the amendment fails, and the top environment record
    and every segment's record must name that platform.
    """
    if doc.get("kind") != "training_run":
        return []
    env = doc.get("environment") or {}
    segments = doc.get("segments") or []
    cuda = env.get("device") == "cuda" or any((s.get("environment") or {}).get("device") == "cuda" for s in segments)
    if not cuda:
        return []
    revision = env.get("revision")
    block = (block_at or machine_block_at)(revision) if isinstance(revision, str) else None
    want = (block or {}).get("long_run_platform")
    if want is None:
        return [f"PROTOCOL.md at revision {str(revision)[:12]} names no long run platform, so the run predates amendment 1"]
    errors = []
    if env.get("platform") != want:
        errors.append(f"environment.platform is {env.get('platform')!r}, the protocol requires {want!r}")
    for i, segment in enumerate(segments):
        seg_env = segment.get("environment")
        if not seg_env:
            errors.append(f"segment {i} has no environment record")
        elif seg_env.get("platform") != want:
            errors.append(f"segment {i} ran on {seg_env.get('platform')!r}, the protocol requires {want!r}")
    return errors


def base_version(version: Any) -> str | None:
    """A version string without its local build tag, so `2.15.0+cu132` reads as `2.15.0`."""
    return version.split("+", 1)[0] if isinstance(version, str) else None


def software_errors(doc: dict[str, Any], block: dict[str, Any] | None = None) -> list[str]:
    """Check a training results file against the torch and triton-windows versions amendment 5 fixed for runs on the card.

    The pin holds for every run of the study, so the check reads the current
    protocol's block, and the top environment record and every segment's
    record must name the pinned versions.
    """
    if doc.get("kind") != "training_run":
        return []
    env = doc.get("environment") or {}
    segments = doc.get("segments") or []
    records = [("environment", env)] + [(f"segment {i}", s.get("environment") or {}) for i, s in enumerate(segments)]
    if not any(record.get("device") == "cuda" for _, record in records):
        return []
    want = (block if block is not None else machine_block()).get("long_run_software") or {}
    errors = []
    for where, record in records:
        if base_version(record.get("torch")) != want.get("torch"):
            errors.append(f"{where} used torch {record.get('torch')!r}, the protocol requires {want.get('torch')!r}")
        if record.get("triton") != want.get("triton_windows"):
            errors.append(f"{where} used triton {record.get('triton')!r}, the protocol requires {want.get('triton_windows')!r}")
    return errors


def machine_block_from_text(text: str) -> dict[str, Any]:
    """The JSON block of a protocol text."""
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
