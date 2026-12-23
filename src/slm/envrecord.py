"""The environment record that every results file carries.

Throughput, loss and benchmark scores depend on the card, the driver, the
library versions and the attention kernel that ran. Every results file
written through `write_results` holds a record of them, and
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

from slm.protocol import current_protocol_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
SCHEMA_VERSION = 1

# Profiler op names of each scaled_dot_product_attention backend in torch 2.15.
_BACKEND_OPS = {
    "aten::_scaled_dot_product_flash_attention_for_cpu": "cpu_flash",
    "aten::_scaled_dot_product_flash_attention": "flash",
    "aten::_scaled_dot_product_efficient_attention": "efficient",
    "aten::_scaled_dot_product_cudnn_attention": "cudnn",
    "aten::_scaled_dot_product_attention_math": "math",
}
ATTENTION_BACKENDS = set(_BACKEND_OPS.values())

_NONE = type(None)
# Keys every environment record must hold, and the types each value may take.
# None is allowed only where the value cannot exist on a CPU run, and
# validate_results rejects None in GPU_FIELDS when device is cuda.
REQUIRED: dict[str, tuple[type, ...]] = {
    "schema_version": (int,),
    "recorded_at": (str,),
    "revision": (str,),
    "revision_dirty": (bool,),
    "protocol_sha256": (str,),
    "python": (str,),
    "os": (str,),
    "platform": (str,),
    "torch": (str,),
    "triton": (str, _NONE),
    "cuda": (str, _NONE),
    "cudnn": (int, _NONE),
    "device": (str,),
    "gpu": (str, _NONE),
    "driver": (str, _NONE),
    "compute_capability": (str, _NONE),
    "clocks_mhz": (dict, _NONE),
    "power_limit_w": (float, _NONE),
    "float32_matmul_precision": (str,),
    "cuda_matmul_fp32_precision": (str, _NONE),
    "triton_fp_fusion": (str, _NONE),
    "attention_backend": (str,),
    "attention_probe": (dict,),
    "peak_memory_bytes": (int, _NONE),
}
GPU_FIELDS = (
    "gpu", "driver", "cuda", "cudnn", "triton", "compute_capability", "clocks_mhz",
    "power_limit_w", "cuda_matmul_fp32_precision", "peak_memory_bytes",
)
CLOCK_KEYS = {"sm", "memory", "max_sm", "max_memory"}
PROBE_KEYS = {"device", "dtype", "shape", "is_causal", "requires_grad"}
PLATFORMS = {"native-windows", "wsl2", "linux", "other"}
_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def platform_kind() -> str:
    system = platform.system()
    if system == "Windows":
        return "native-windows"
    if system == "Linux":
        return "wsl2" if "microsoft" in platform.release().lower() else "linux"
    return "other"


def git_revision() -> tuple[str, bool]:
    """Full commit hash of the checkout, and whether tracked files differ from it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
            check=True, timeout=30, **_NO_WINDOW,
        ).stdout.strip()

    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("git revision unavailable, so no environment record can be made") from exc


def _nvidia_smi(fields: list[str], gpu_id: str) -> list[str] | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-i", gpu_id],
            capture_output=True, text=True, check=True, timeout=30, **_NO_WINDOW,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.strip().splitlines()
    values = [v.strip() for v in lines[0].split(",")] if lines else []
    return values if len(values) == len(fields) else None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def detect_attention_backend(
    *, batch: int = 1, heads: int = 12, seq_len: int = 1024, head_dim: int = 64,
    dtype: torch.dtype | None = None, device: str | None = None, requires_grad: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Run one causal attention call and read which kernel the dispatcher ran.

    The choice depends on device, dtype, shape and whether gradients are
    needed, so a run should pass its own settings. The answer is the kernel
    this probe ran under those settings. An op the table does not know is
    reported as "unknown", which fails validation.
    """
    from torch.profiler import ProfilerActivity, profile

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.bfloat16 if device == "cuda" else torch.float32)
    q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=requires_grad)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        F.scaled_dot_product_attention(q, q, q, is_causal=True)
    ran = {_BACKEND_OPS[e.name] for e in prof.events() if e.name in _BACKEND_OPS}
    backend = ran.pop() if len(ran) == 1 else "unknown"
    probe = {
        "device": device, "dtype": str(dtype).removeprefix("torch."),
        "shape": [batch, heads, seq_len, head_dim], "is_causal": True, "requires_grad": requires_grad,
    }
    return backend, probe


def environment_record(
    *, attention: tuple[str, dict[str, Any]] | None = None, peak_memory_bytes: int | None = None
) -> dict[str, Any]:
    """Describe this machine, this checkout and the attention kernel in use.

    Call it when a run starts, so the revision is the one the run used, and
    pass the run's peak memory before writing. `attention` comes from
    detect_attention_backend with the run's own settings. Without it the
    record probes GPT-2 124M's attention shape in bfloat16 with gradients.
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
        "protocol_sha256": current_protocol_sha256(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "platform": platform_kind(),
        "torch": torch.__version__,
        "triton": triton,
        "cuda": torch.version.cuda,
        "cudnn": None,
        "device": "cuda" if cuda else "cpu",
        "gpu": None,
        "driver": None,
        "compute_capability": None,
        "clocks_mhz": None,
        "power_limit_w": None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_fp32_precision": None,
        "triton_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "peak_memory_bytes": peak_memory_bytes,
    }
    if cuda:
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        record["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        record["gpu"] = props.name
        record["compute_capability"] = f"{props.major}.{props.minor}"
        record["cuda_matmul_fp32_precision"] = torch.backends.cuda.matmul.fp32_precision
        # nvidia-smi numbers cards in PCI order and ignores CUDA_VISIBLE_DEVICES,
        # so it is asked for the card by the UUID torch reports.
        fields = ["driver_version", "clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem", "power.limit"]
        smi = _nvidia_smi(fields, f"GPU-{props.uuid}")
        if smi:
            record["driver"] = smi[0]
            record["clocks_mhz"] = {
                "sm": _number(smi[1]), "memory": _number(smi[2]),
                "max_sm": _number(smi[3]), "max_memory": _number(smi[4]),
            }
            record["power_limit_w"] = _number(smi[5])
        if peak_memory_bytes is None:
            record["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(index))
    backend, probe = attention if attention is not None else detect_attention_backend()
    record["attention_backend"] = backend
    record["attention_probe"] = probe
    return record


def _type_ok(value: Any, kinds: tuple[type, ...]) -> bool:
    # bool is a subclass of int in Python, so it passes only where bool is listed.
    if isinstance(value, bool):
        return bool in kinds
    return isinstance(value, kinds)


def validate_results(doc: Any) -> list[str]:
    """Return every way a results document breaks the schema. Empty means valid."""
    if not isinstance(doc, dict):
        return ["results document is not a JSON object"]
    env = doc.get("environment")
    if not isinstance(env, dict):
        return ["missing environment record"]
    errors = []
    for key, kinds in REQUIRED.items():
        if key not in env:
            errors.append(f"environment.{key} is missing")
        elif not _type_ok(env[key], kinds):
            errors.append(f"environment.{key} has type {type(env[key]).__name__}")
    if errors:
        return errors
    if env["schema_version"] != SCHEMA_VERSION:
        errors.append(f"environment.schema_version is {env['schema_version']}, expected {SCHEMA_VERSION}")
    if env["attention_backend"] not in ATTENTION_BACKENDS:
        errors.append(f"environment.attention_backend {env['attention_backend']!r} is not a known backend")
    if set(env["attention_probe"]) != PROBE_KEYS:
        errors.append(f"environment.attention_probe must hold exactly {sorted(PROBE_KEYS)}")
    if env["platform"] not in PLATFORMS:
        errors.append(f"environment.platform {env['platform']!r} is not one of {sorted(PLATFORMS)}")
    if len(env["revision"]) != 40:
        errors.append("environment.revision is not a full commit hash")
    if len(env["protocol_sha256"]) != 64:
        errors.append("environment.protocol_sha256 is not a SHA-256 hex digest")
    if env["device"] == "cuda":
        errors += [f"environment.{k} is null on a CUDA run" for k in GPU_FIELDS if env[k] is None]
        if env["clocks_mhz"] is not None and set(env["clocks_mhz"]) != CLOCK_KEYS:
            errors.append(f"environment.clocks_mhz must hold exactly {sorted(CLOCK_KEYS)}")
        if env["peak_memory_bytes"] is not None and env["peak_memory_bytes"] <= 0:
            errors.append("environment.peak_memory_bytes is not positive on a CUDA run")
    elif env["device"] != "cpu":
        errors.append(f"environment.device {env['device']!r} is neither cuda nor cpu")
    return errors


def write_results(name: str, payload: dict[str, Any], *, environment: dict[str, Any],
                  results_dir: Path = RESULTS_DIR) -> Path:
    """Write payload with its environment record to results/<name>.json.

    The record is required so that it is taken when the run starts, not when
    it ends. The document is validated and serialized before the file is
    opened, NaN and infinity are refused because JSON has no such values, and
    an existing file is never overwritten.
    """
    if "environment" in payload:
        raise ValueError("payload must not carry its own environment key")
    doc = {"environment": environment, **payload}
    errors = validate_results(doc)
    if errors:
        raise ValueError("results document breaks the schema: " + "; ".join(errors))
    text = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    path = Path(results_dir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


def iter_results_files(results_dir: Path = RESULTS_DIR):
    return sorted(Path(results_dir).rglob("*.json")) if Path(results_dir).exists() else []


if __name__ == "__main__":
    json.dump(environment_record(), sys.stdout, indent=2)
    print()
