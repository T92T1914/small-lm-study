"""The installed environment matches requirements.lock and can see the GPU."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
import torch
from packaging.markers import Marker
from packaging.utils import canonicalize_name
from packaging.version import Version

LOCK = Path(__file__).resolve().parents[1] / "requirements.lock"


def locked_pins():
    """Yield (name, version) for every pin in the lock that applies here."""
    for raw in LOCK.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        spec, _, marker = line.partition(";")
        if marker.strip() and not Marker(marker.strip()).evaluate():
            continue
        name, _, pinned = spec.strip().partition("==")
        assert pinned, f"lock line is not an exact pin: {raw!r}"
        yield canonicalize_name(name), pinned


def test_lock_is_not_empty():
    names = {name for name, _ in locked_pins()}
    assert {"torch", "tiktoken", "pytest", "numpy"} <= names


def test_installed_versions_match_lock():
    mismatches = []
    for name, pinned in locked_pins():
        try:
            installed = version(name)
        except PackageNotFoundError:
            mismatches.append(f"{name}: not installed, lock pins {pinned}")
            continue
        # A CUDA or CPU build of torch carries a local tag such as +cu132.
        if Version(installed).public != Version(pinned).public:
            mismatches.append(f"{name}: installed {installed}, lock pins {pinned}")
    assert not mismatches, "\n".join(mismatches)


def test_gpt2_tokenizer_ids():
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    assert enc.n_vocab == 50257
    assert enc.encode("Hello world") == [15496, 995]
    assert enc.eot_token == 50256


@pytest.mark.gpu
def test_cuda_device_is_an_ada_card():
    major, minor = torch.cuda.get_device_capability(0)
    assert (major, minor) == (8, 9), torch.cuda.get_device_name(0)
    x = torch.ones(4, device="cuda")
    assert x.sum().item() == 4.0


@pytest.mark.gpu
def test_torch_compile_runs_through_triton():
    # On Windows this needs triton-windows. A failure here means torch.compile
    # cannot build kernels on this machine.
    def f(x):
        return torch.nn.functional.gelu(x) * 2.0 + 1.0

    x = torch.randn(1024, device="cuda")
    compiled = torch.compile(f)
    torch.testing.assert_close(compiled(x), f(x))
