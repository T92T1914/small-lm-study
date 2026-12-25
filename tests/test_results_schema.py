"""Every results file carries a complete environment record."""

import copy
import json

import pytest
import torch

from slm import envrecord
from slm.protocol import platform_errors, protocol_errors, software_errors
from slm.envrecord import (
    ATTENTION_BACKENDS,
    detect_attention_backend,
    environment_record,
    iter_results_files,
    validate_results,
    write_results,
)


@pytest.fixture(scope="module")
def record():
    if torch.cuda.is_available():
        torch.ones(1024, device="cuda")  # so peak memory is positive, as in a real run
    return environment_record()


def test_every_results_file_in_the_repository_passes_the_schema():
    # No results file exists before the protocol is committed. The test still
    # runs so that the first one is checked the moment it lands.
    failures = {}
    for path in iter_results_files():
        doc = json.loads(path.read_text(encoding="utf-8"))
        errors = validate_results(doc) or protocol_errors(doc) or platform_errors(doc) or software_errors(doc)
        if errors:
            failures[str(path)] = errors
    assert not failures, failures


def test_every_committed_training_run_gives_only_publishable_stop_reasons():
    from slm.train import publishable_reason

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in iter_results_files()]
    runs = [doc for doc in runs if doc.get("kind") == "training_run"]
    for doc in runs:
        assert doc["segments"] and all(publishable_reason(s["reason"]) for s in doc["segments"])


def holds_the_rebuild(commit: str) -> bool:
    """Whether `commit` is in this checkout's history and its `slm.train` holds the rebuild rule."""
    import subprocess

    from slm.envrecord import _NO_WINDOW, REPO_ROOT
    from slm.train import REBUILD_RULE

    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, timeout=30, **_NO_WINDOW)

    if git("merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        return False
    shown = git("show", f"{commit}:src/slm/train.py")
    return shown.returncode == 0 and f'REBUILD_RULE = "{REBUILD_RULE}"' in shown.stdout.decode("utf-8")


def rebuild_errors(doc, ancestor=holds_the_rebuild) -> list[str]:
    """How a results file's `rebuilt` record fails: the commit, the segments it changed, or the rule."""
    import re

    from slm.train import PROCESS_STOP, QUIET_STOP, REBUILD_RULE

    rebuilt = doc.get("rebuilt")
    if rebuilt is None:
        return []
    if set(rebuilt) != {"commit", "segments", "rule"}:
        return [f"rebuilt holds {sorted(rebuilt)}"]
    errors = []
    commit = rebuilt["commit"]
    if not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) and ancestor(commit)):
        errors.append("rebuilt.commit is not a commit in this repository's history that holds the rebuild")
    segments, count = rebuilt["segments"], len(doc.get("segments") or [])
    if (not segments or segments != sorted(set(segments))
            or not all(isinstance(n, int) and 1 <= n <= count for n in segments)):
        errors.append("rebuilt.segments is not a sorted list of the run's segments")
    elif any(doc["segments"][n - 1]["reason"] not in {PROCESS_STOP, QUIET_STOP} for n in segments):
        errors.append("a segment rebuilt.segments names gives no kind a rebuild writes")
    if rebuilt["rule"] != REBUILD_RULE:
        errors.append("rebuilt.rule is not the rule of slm.train")
    return errors


def test_every_rebuilt_results_file_names_a_commit_with_the_rebuild_and_what_it_changed():
    failures = {}
    for path in iter_results_files():
        errors = rebuild_errors(json.loads(path.read_text(encoding="utf-8")))
        if errors:
            failures[str(path)] = errors
    assert not failures, failures


def test_a_bad_rebuild_record_fails():
    from slm.train import PROCESS_STOP, REBUILD_RULE

    import subprocess

    head = envrecord.git_revision()[0]
    root = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=envrecord.REPO_ROOT,
                          capture_output=True, text=True, timeout=30, **envrecord._NO_WINDOW).stdout.split()[0]
    good = {"segments": [{"reason": PROCESS_STOP}, {"reason": "finished"}],
            "rebuilt": {"commit": head, "segments": [1], "rule": REBUILD_RULE}}
    assert rebuild_errors(good) == [] and rebuild_errors({"segments": []}) == []
    bad = {
        "unknown commit": {"commit": "0" * 40},
        "commit from before the rebuild": {"commit": root},
        "short commit": {"commit": head[:12]},
        "no segments": {"segments": []},
        "segment out of range": {"segments": [3]},
        "segment that kept its reason": {"segments": [2]},
        "other rule": {"rule": "edited"},
    }
    for label, change in bad.items():
        doc = copy.deepcopy(good)
        doc["rebuilt"].update(change)
        assert rebuild_errors(doc), label
    doc = copy.deepcopy(good)
    doc["rebuilt"]["by"] = "hand"
    assert rebuild_errors(doc)


def test_a_fresh_record_passes_the_schema(record):
    assert validate_results({"environment": record}) == []
    assert record["attention_backend"] in ATTENTION_BACKENDS
    assert len(record["revision"]) == 40


def test_a_results_file_without_the_attention_backend_fails(record, tmp_path):
    env = copy.deepcopy(record)
    del env["attention_backend"]
    planted = tmp_path / "planted.json"
    planted.write_text(json.dumps({"environment": env, "loss": 3.3}), encoding="utf-8")
    failures = {p.name: validate_results(json.loads(p.read_text(encoding="utf-8")))
                for p in iter_results_files(tmp_path)}
    assert failures == {"planted.json": ["environment.attention_backend is missing"]}


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda e: e.update(attention_backend="guess"), "is not a known backend"),
        (lambda e: e.update(platform="windows"), "is not one of"),
        (lambda e: e.update(revision="abc123"), "not a full commit hash"),
        (lambda e: e.update(cudnn="9.26"), "environment.cudnn has type str"),
        (lambda e: e.update(revision_dirty=1), "environment.revision_dirty has type int"),
        (lambda e: e.update(cudnn=True), "environment.cudnn has type bool"),
        (lambda e: e.update(peak_memory_bytes=True), "environment.peak_memory_bytes has type bool"),
        (lambda e: e.update(attention_probe={}), "attention_probe must hold exactly"),
        (lambda e: e.update(device="cuda", gpu=None), "gpu is null on a CUDA run"),
        (lambda e: e.update(device="cuda", cudnn=None), "cudnn is null on a CUDA run"),
        (lambda e: e.update(device="cuda", triton=None), "triton is null on a CUDA run"),
        (lambda e: e.update(device="cuda", clocks_mhz={}), "clocks_mhz must hold exactly"),
        (lambda e: e.update(device="cuda", peak_memory_bytes=0), "peak_memory_bytes is not positive"),
    ],
)
def test_the_schema_rejects_bad_values(record, change, message):
    env = copy.deepcopy(record)
    change(env)
    errors = validate_results({"environment": env})
    assert any(message in e for e in errors), errors


def test_a_document_without_an_environment_fails():
    assert validate_results({"loss": 3.3}) == ["missing environment record"]


def test_write_results_adds_the_record_and_never_overwrites(record, tmp_path):
    path = write_results("demo", {"loss": 3.3}, environment=record, results_dir=tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["loss"] == 3.3 and validate_results(doc) == []
    with pytest.raises(FileExistsError):
        write_results("demo", {"loss": 1.0}, environment=record, results_dir=tmp_path)


def test_write_results_leaves_no_file_when_the_payload_cannot_be_written(record, tmp_path):
    with pytest.raises(ValueError):
        write_results("diverged", {"loss": float("nan")}, environment=record, results_dir=tmp_path)
    with pytest.raises(TypeError):
        write_results("odd", {"loss": object()}, environment=record, results_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_write_results_refuses_an_incomplete_record(record, tmp_path):
    env = copy.deepcopy(record)
    del env["torch"]
    with pytest.raises(ValueError, match="environment.torch is missing"):
        write_results("demo", {"loss": 3.3}, environment=env, results_dir=tmp_path)
    assert not (tmp_path / "demo.json").exists()


def test_platform_kind_reads_wsl_from_the_kernel_release(monkeypatch):
    monkeypatch.setattr(envrecord.platform, "system", lambda: "Linux")
    monkeypatch.setattr(envrecord.platform, "release", lambda: "6.6.87.2-microsoft-standard-WSL2")
    assert envrecord.platform_kind() == "wsl2"
    monkeypatch.setattr(envrecord.platform, "release", lambda: "6.8.0-1017-azure")
    assert envrecord.platform_kind() == "linux"


def test_cpu_probe_reports_the_cpu_kernel():
    backend, probe = detect_attention_backend(device="cpu", dtype=torch.float32, seq_len=64)
    assert backend == "cpu_flash"
    assert probe["device"] == "cpu" and probe["shape"] == [1, 12, 64, 64]


def test_probe_reports_math_when_only_math_is_allowed():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        backend, _ = detect_attention_backend(device="cpu", dtype=torch.float32, seq_len=64)
    assert backend == "math"


@pytest.mark.gpu
def test_gpu_probe_matches_the_dispatcher_choice():
    # torch._fused_sdp_choice is the dispatcher's own decision. The profiler
    # reading must agree with it for the run's dtype on this card.
    from torch.nn.attention import SDPBackend

    names = {
        SDPBackend.FLASH_ATTENTION.value: "flash",
        SDPBackend.EFFICIENT_ATTENTION.value: "efficient",
        SDPBackend.CUDNN_ATTENTION.value: "cudnn",
        SDPBackend.MATH.value: "math",
    }
    for dtype in (torch.bfloat16, torch.float32):
        backend, _ = detect_attention_backend(device="cuda", dtype=dtype)
        q = torch.randn(1, 12, 1024, 64, device="cuda", dtype=dtype, requires_grad=True)
        assert backend == names[torch._fused_sdp_choice(q, q, q, None, 0.0, True)]


@pytest.mark.gpu
def test_gpu_record_has_every_gpu_field(record):
    assert record["device"] == "cuda"
    assert all(record[k] is not None for k in envrecord.GPU_FIELDS)
    assert record["platform"] in {"native-windows", "wsl2"}
