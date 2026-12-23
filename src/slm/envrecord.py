"""The environment record that every results file carries.

A result means little without the machine it came from. Every results file
written through `write_results` holds this record, and
`tests/test_results_schema.py` checks every results file in the repository
against `validate_results`.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
SCHEMA_VERSION = 1

# Profiler op names of each scaled_dot_product_attention backend in torch 2.15.
# The first match wins, so the more specific CPU name comes first.
_BACKEND_OPS = (
    ("aten::_scaled_dot_product_flash_attention_for_cpu", "cpu_flash"),
    ("aten::_scaled_dot_product_flash_attention", "flash"),
    ("aten::_scaled_dot_product_efficient_attention", "efficient"),
    ("aten::_scaled_dot_product_cudnn_attention", "cudnn"),
)
ATTENTION_BACKENDS = {name for _, name in _BACKEND_OPS} | {"math"}

# Keys every environment record must hold, and the type of each value.
# None is allowed only where the value cannot exist, as for GPU fields on a
# machine without a GPU, and validate_results enforces that.
REQUIRED: dict[str, type | tuple[type, ...]] = {
    "schema_version": int,
    "recorded_at": str,
    "revision": str,
    "revision_dirty": bool,
    "python": str,
    "os": str,
    "platform": str,
    "torch": str,
    "triton": (str, type(None)),
    "cuda": (str, type(None)),
    "cudnn": (int, type(None)),
    "device": str,
    "gpu": (str, type(None)),
    "driver": (str, type(None)),
    "compute_capability": (str, type(None)),
    "clocks_mhz": (dict, type(None)),
    "power_limit_w": (float, type(None)),
    "fp32_matmul_precision": (str, type(None)),
    "triton_fp_fusion": (str, type(None)),
    "attention_backend": str,
    "attention_probe": dict,
    "peak_memory_bytes": (int, type(None)),
}
GPU_FIELDS = ("gpu", "driver", "cuda", "compute_capability", "clocks_mhz", "power_limit_w", "peak_memory_bytes")
PLATFORMS = {"native-windows", "wsl2", "linux", "other"}


def platform_kind() -> str:
    system = platform.system()
    if system == "Windows":
        return "native-windows"
    if system == "Linux":
        return "wsl2" if "microsoft" in platform.release().lower() else "linux"
    return "other"


def git_revision() -> tuple[str, bool]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def _nvidia_smi(fields: str) -> list[str] | None:
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, check=True, timeout=30, **flags,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [v.strip() for v in out.strip().splitlines()[0].split(",")]


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def detect_attention_backend(
    *, batch: int = 1, heads: int = 12, seq_len: int = 1024, head_dim: int = 64,
    dtype: torch.dtype | None = None, device: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run one causal attention call and read which kernel the dispatcher ran.

    The answer depends on device, dtype and shape, so the probe should use the
    run's own. The profiler records the op that actually executed, which is
    what a results file needs, not what the dispatcher might pick.
    """
    from torch.profiler import ProfilerActivity, profile

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.bfloat16 if device == "cuda" else torch.float32)
    q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        F.scaled_dot_product_attention(q, q, q, is_causal=True)
    names = {e.name for e in prof.events()}
    backend = next((label for op, label in _BACKEND_OPS if op in names), "math")
    probe = {
        "device": device, "dtype": str(dtype).removeprefix("torch."),
        "shape": [batch, heads, seq_len, head_dim], "is_causal": True,
    }
    return backend, probe


def environment_record(
    *, attention: tuple[str, dict[str, Any]] | None = None, peak_memory_bytes: int | None = None
) -> dict[str, Any]:
    """Describe this machine, this checkout and the attention backend in use.

    Pass `attention` from detect_attention_backend with the run's own shape
    and dtype. Without it the record probes GPT-2 124M's attention shape.
    """
    revision, dirty = git_revision()
    cuda = torch.cuda.is_available()
    try:
        triton = version("triton-windows") if os.name == "nt" else version("triton")
    except PackageNotFoundError:
        triton = None
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "revision": revision,
        "revision_dirty": dirty,
        "python": platform.python_version(),
        "os": platform.platform(),
        "platform": platform_kind(),
        "torch": torch.__version__,
        "triton": triton,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device": "cuda" if cuda else "cpu",
        "gpu": None,
        "driver": None,
        "compute_capability": None,
        "clocks_mhz": None,
        "power_limit_w": None,
        "fp32_matmul_precision": None,
        "triton_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "peak_memory_bytes": peak_memory_bytes,
    }
    if cuda:
        major, minor = torch.cuda.get_device_capability(0)
        record["gpu"] = torch.cuda.get_device_name(0)
        record["compute_capability"] = f"{major}.{minor}"
        record["fp32_matmul_precision"] = torch.backends.cuda.matmul.fp32_precision
        smi = _nvidia_smi(
            "driver_version,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.limit"
        )
        if smi:
            record["driver"] = smi[0]
            record["clocks_mhz"] = {
                "sm": _number(smi[1]), "memory": _number(smi[2]),
                "max_sm": _number(smi[3]), "max_memory": _number(smi[4]),
            }
            record["power_limit_w"] = _number(smi[5])
        if peak_memory_bytes is None:
            record["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(0))
    backend, probe = attention or detect_attention_backend()
    record["attention_backend"] = backend
    record["attention_probe"] = probe
    return record


def validate_results(doc: Any) -> list[str]:
    """Return every way a results document breaks the schema. Empty means valid."""
    if not isinstance(doc, dict):
        return ["results document is not a JSON object"]
    env = doc.get("environment")
    if not isinstance(env, dict):
        return ["missing environment record"]
    errors = []
    for key, kind in REQUIRED.items():
        if key not in env:
            errors.append(f"environment.{key} is missing")
        elif not isinstance(env[key], kind) or (kind is int and isinstance(env[key], bool)):
            errors.append(f"environment.{key} has type {type(env[key]).__name__}")
    if errors:
        return errors
    if env["schema_version"] != SCHEMA_VERSION:
        errors.append(f"environment.schema_version is {env['schema_version']}, expected {SCHEMA_VERSION}")
    if env["attention_backend"] not in ATTENTION_BACKENDS:
        errors.append(f"environment.attention_backend {env['attention_backend']!r} is not a known backend")
    if env["platform"] not in PLATFORMS:
        errors.append(f"environment.platform {env['platform']!r} is not one of {sorted(PLATFORMS)}")
    if len(env["revision"]) != 40:
        errors.append("environment.revision is not a full commit hash")
    if env["device"] == "cuda":
        errors += [f"environment.{k} is null on a CUDA run" for k in GPU_FIELDS if env[k] is None]
    elif env["device"] != "cpu":
        errors.append(f"environment.device {env['device']!r} is neither cuda nor cpu")
    return errors


def write_results(name: str, payload: dict[str, Any], *, environment: dict[str, Any] | None = None,
                  results_dir: Path = RESULTS_DIR) -> Path:
    """Write payload with its environment record to results/<name>.json.

    The document is validated before it is written, and an existing file is
    never overwritten, so a result cannot be changed by rerunning a script.
    """
    if "environment" in payload:
        raise ValueError("payload must not carry its own environment key")
    doc = {"environment": environment or environment_record(), **payload}
    errors = validate_results(doc)
    if errors:
        raise ValueError("results document breaks the schema: " + "; ".join(errors))
    path = Path(results_dir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2, sort_keys=False)
        fh.write("\n")
    return path


def iter_results_files(results_dir: Path = RESULTS_DIR):
    return sorted(Path(results_dir).rglob("*.json")) if Path(results_dir).exists() else []


if __name__ == "__main__":
    json.dump(environment_record(), sys.stdout, indent=2)
    print()
