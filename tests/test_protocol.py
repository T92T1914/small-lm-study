"""PROTOCOL.md: its hash in results files, its block, its power table and the guard."""

import copy
import json
import re

import pytest

from slm import power
from slm.envrecord import environment_record
from slm.guard import LEDGER, ScoringRefused, authorize_test_scoring, cap_violations, read_ledger
from slm.protocol import (
    PROTOCOL_PATH,
    current_protocol_sha256,
    induction_checkpoint_steps,
    machine_block,
    machine_block_at,
    platform_errors,
    REPO_ROOT,
    protocol_errors,
    protocol_sha256,
    protocol_sha256_at,
)


@pytest.fixture(scope="module")
def block():
    return machine_block()


def test_hash_ignores_line_endings():
    assert protocol_sha256("a\r\nb\n") == protocol_sha256("a\nb\n")
    assert protocol_sha256("a\nb\n") != protocol_sha256("a\nc\n")


def test_results_file_naming_another_protocol_hash_fails():
    env = environment_record(attention=("math", {
        "device": "cpu", "dtype": "float32", "shape": [1, 1, 1, 1], "is_causal": True, "requires_grad": False,
    }))
    # The first commit that holds PROTOCOL.md, so the check has something to compare with.
    import subprocess

    first = subprocess.run(
        ["git", "log", "--diff-filter=A", "--format=%H", "--", "PROTOCOL.md"],
        capture_output=True, text=True, check=True, cwd=REPO_ROOT,
    ).stdout.split()
    if not first:
        pytest.skip("PROTOCOL.md is not committed yet")
    env["revision"] = first[-1]
    env["protocol_sha256"] = protocol_sha256(
        subprocess.run(["git", "show", f"{first[-1]}:PROTOCOL.md"], capture_output=True, check=True, cwd=REPO_ROOT).stdout
    )
    assert protocol_errors({"environment": env}) == []
    planted = copy.deepcopy(env)
    planted["protocol_sha256"] = protocol_sha256("an edited protocol\n")
    assert "differs from PROTOCOL.md" in protocol_errors({"environment": planted})[0]


def test_results_file_at_a_revision_without_the_protocol_fails():
    env = {"protocol_sha256": "0" * 64, "revision": "0" * 40}
    assert "is not committed" in protocol_errors({"environment": env})[0]
    env["revision"] = "--output=x"
    assert protocol_errors({"environment": env}) == ["environment.revision is not a full commit hash"]


def test_fresh_record_names_the_current_protocol():
    assert len(current_protocol_sha256()) == 64


def test_compute_caps_add_up_and_follow_the_flops_shares(block):
    caps = block["compute_caps_hours"]
    assert sum(v for k, v in caps.items() if k != "total") == caps["total"] == 92
    # 6ND of each chapter over 6ND of the main run, from the sweep table.
    n = {"S1": 30_339_456, "S2": 51_475_968, "S3": 82_056_320, "S4": 124_439_808}
    main = n["S4"] * 18_865 * 524_288
    sweep = sum(n[s] * 20 * n[s] for s in n) + 80 * n["S1"] ** 2 + 80 * n["S2"] ** 2
    shares = {"scaling_sweep": sweep / main, "seed_spread": 2 * 20 * n["S2"] ** 2 / main,
              "fineweb_edu_arm": 20 * n["S4"] ** 2 / main}
    assert [round(shares[k], 2) for k in shares] == [0.65, 0.09, 0.25]
    import math
    for k, share in shares.items():
        # The protocol gives the shares to two decimals and rounds the product up.
        assert caps[k] == math.ceil(round(share, 2) * 30 * 1.33), k
    assert caps["main_run"] == round(30 * 1.33)


def test_seed_lists_give_three_seeds_where_the_protocol_says_three(block):
    assert block["seeds"]["seed_spread_S2"] == [0, 1, 2]
    assert block["seeds"]["fine_tuning_final"] == [0, 1, 2]


def test_induction_checkpoint_count(block):
    steps = induction_checkpoint_steps(block)
    assert len(steps) == block["induction_checkpoints"]["count"] == 82
    assert steps[0] == 0 and steps[-1] == 18865
    assert "82 in all" in PROTOCOL_PATH.read_text(encoding="utf-8")


def test_power_table_equals_its_recomputation():
    text = PROTOCOL_PATH.read_text(encoding="utf-8")
    section = text.split("### Power", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| ([^|]+) \| ([\d,]+) \| ([\d.]+) \| ([\d.]+) points \| ([\d.]+) points \|$", section, re.M)
    assert len(rows) == 8
    for name, n, p, one, three in rows:
        n, p = int(n.replace(",", "")), float(p)
        assert f"{100 * power.mde(n, p, 0.5):.2f}" == one, name
        assert f"{100 * power.mde(n, p, 0.5, k=3, rho_seed=0.5):.2f}" == three, name


def test_power_matches_a_hand_calculation():
    # HellaSwag: var(d) = 2(0.21) - 2(0.5)(0.21) = 0.21, se = sqrt(0.21 / 10042).
    se = (0.21 / 10042) ** 0.5
    assert power.paired_se(10042, 0.3, 0.3, 0.5) == pytest.approx(se)
    assert power.mde(10042, 0.3, 0.5) == pytest.approx(2.8016 * se, rel=1e-4)


def test_committed_ledger_is_within_the_caps(block):
    entries = read_ledger(LEDGER)
    assert cap_violations(entries, block) == []
    for e in entries:
        assert e["protocol_sha256"] == protocol_sha256_at(e["revision"]), e


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    """Point the guard at an empty ledger in a temporary folder."""
    from slm import guard

    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(guard, "LEDGER", path)
    return path


@pytest.fixture
def clean_tree(ledger, monkeypatch):
    """Let the guard run in a working tree that is being edited, as during development."""
    from slm import guard

    monkeypatch.setattr(guard, "git_revision", lambda: ("a" * 40, False))
    monkeypatch.setattr(guard, "protocol_sha256_at", lambda rev: current_protocol_sha256())
    return ledger


def test_guard_refuses_a_dirty_tree_or_an_uncommitted_protocol(ledger, monkeypatch):
    from slm import guard

    monkeypatch.setattr(guard, "git_revision", lambda: ("a" * 40, True))
    with pytest.raises(ScoringRefused, match="tracked files differ"):
        authorize_test_scoring(model="m", task="piqa", shots=0, purpose="final")
    monkeypatch.setattr(guard, "git_revision", lambda: ("a" * 40, False))
    monkeypatch.setattr(guard, "protocol_sha256_at", lambda rev: "0" * 64)
    with pytest.raises(ScoringRefused, match="PROTOCOL.md differs"):
        authorize_test_scoring(model="m", task="piqa", shots=0, purpose="final")
    assert not ledger.exists()


def test_guard_refuses_bad_shots_and_models(clean_tree):
    ledger = clean_tree
    with pytest.raises(ScoringRefused, match="shots must be"):
        authorize_test_scoring(model="m", task="piqa", shots="0", purpose="final")
    with pytest.raises(ScoringRefused, match="model must be"):
        authorize_test_scoring(model=" ", task="piqa", shots=0, purpose="final")
    assert not ledger.exists()


def test_guard_allows_one_final_and_refuses_a_second(clean_tree):
    ledger = clean_tree
    entry = authorize_test_scoring(model="m", task="hellaswag", shots=0, purpose="final")
    assert entry["protocol_sha256"] == current_protocol_sha256()
    with pytest.raises(ScoringRefused, match="more than 1 final"):
        authorize_test_scoring(model="m", task="hellaswag", shots=0, purpose="final")
    assert len(read_ledger(ledger)) == 1
    # Another shot setting is another configuration.
    authorize_test_scoring(model="m", task="hellaswag", shots=10, purpose="final")


def test_guard_rerun_rules(clean_tree):
    ledger = clean_tree
    kw = dict(model="m", task="piqa", shots=0)
    with pytest.raises(ScoringRefused, match="no final scoring before it"):
        authorize_test_scoring(purpose="rerun", reason="driver crash", **kw)
    authorize_test_scoring(purpose="final", **kw)
    with pytest.raises(ScoringRefused, match="needs the technical failure"):
        authorize_test_scoring(purpose="rerun", **kw)
    authorize_test_scoring(purpose="rerun", reason="driver crash at item 900", **kw)
    with pytest.raises(ScoringRefused, match="more than 1 rerun"):
        authorize_test_scoring(purpose="rerun", reason="again", **kw)
    assert [e["purpose"] for e in read_ledger(ledger)] == ["final", "rerun"]


def test_guard_caps_monitoring_and_limits_it_to_hellaswag_in_the_main_run(clean_tree):
    ledger = clean_tree
    for step in range(10):
        authorize_test_scoring(model=f"main_run@{step}", task="hellaswag", shots=0, purpose="monitoring",
                               run="main_run")
    with pytest.raises(ScoringRefused, match="more than 10 monitoring"):
        authorize_test_scoring(model="main_run@10", task="hellaswag", shots=0, purpose="monitoring",
                               run="main_run")
    for task, shots, run in (("arc_easy", 0, "main_run"), ("hellaswag", 10, "main_run"),
                             ("hellaswag", 0, "edu_arm"), ("hellaswag", 0, None)):
        with pytest.raises(ScoringRefused, match="monitoring is allowed only"):
            authorize_test_scoring(model="x", task=task, shots=shots, purpose="monitoring",
                                   run=run)
    with pytest.raises(ScoringRefused, match="main_run@<step>"):
        authorize_test_scoring(model="edu_arm@100", task="hellaswag", shots=0, purpose="monitoring", run="main_run")
    assert len(read_ledger(ledger)) == 10


def test_dirty_check_ignores_the_ledger_and_nothing_else(tmp_path):
    import subprocess

    from slm.guard import git_revision

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "ledger").mkdir()
    (tmp_path / "ledger" / "test-scorings.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "PROTOCOL.md").write_text("protocol\n", encoding="utf-8")
    git("add", "-A")
    # A throwaway repository in a temporary folder, so a placeholder identity is enough.
    git("-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
        "commit", "-q", "-m", "Add a protocol and an empty ledger")
    assert git_revision(tmp_path)[1] is False
    (tmp_path / "ledger" / "test-scorings.jsonl").write_text("{}\n", encoding="utf-8")
    assert git_revision(tmp_path)[1] is False
    (tmp_path / "PROTOCOL.md").write_text("edited\n", encoding="utf-8")
    assert git_revision(tmp_path)[1] is True


def test_guard_refuses_unknown_tasks_and_purposes(clean_tree):
    ledger = clean_tree
    with pytest.raises(ScoringRefused, match="not a held out split"):
        authorize_test_scoring(model="m", task="hellaswag_subset", shots=0, purpose="final")
    with pytest.raises(ScoringRefused, match="purpose"):
        authorize_test_scoring(model="m", task="piqa", shots=0, purpose="peek")
    assert not ledger.exists()


def test_the_version_counts_the_amendments_and_amendment_1_fixes_native_windows(block):
    text = PROTOCOL_PATH.read_text(encoding="utf-8")
    log = text.split("## Amendment log", 1)[1]
    entries = re.findall(r"^\d+\. ", log, re.M)
    assert block["protocol_version"] == 1 + len(entries)
    assert block["long_run_platform"] == "native-windows"
    assert "1. December 23, 2026. The long runs use native Windows" in log


def test_the_first_committed_protocol_names_no_platform():
    import subprocess

    first = subprocess.run(
        ["git", "log", "--diff-filter=A", "--format=%H", "--", "PROTOCOL.md"],
        capture_output=True, text=True, check=True, cwd=REPO_ROOT,
    ).stdout.split()
    if not first:
        pytest.skip("PROTOCOL.md is not committed yet")
    old = machine_block_at(first[-1])
    assert old is not None and old["protocol_version"] == 1 and "long_run_platform" not in old
    assert machine_block_at("--output=x") is None
    assert machine_block_at("0" * 40) is None


def _training_doc(platform="native-windows", device="cuda", segments=2):
    env = {"device": device, "platform": platform, "revision": "a" * 40}
    return {"kind": "training_run", "environment": dict(env),
            "segments": [{"environment": dict(env), "start_step": i} for i in range(segments)]}


AMENDED = {"long_run_platform": "native-windows"}


def test_a_training_run_on_the_card_must_name_the_protocol_platform():
    amended = lambda rev: AMENDED  # noqa: E731
    assert platform_errors(_training_doc(), block_at=amended) == []

    doc = _training_doc()
    doc["environment"]["platform"] = "wsl2"
    assert platform_errors(doc, block_at=amended) == [
        "environment.platform is 'wsl2', the protocol requires 'native-windows'"]

    doc = _training_doc()
    doc["segments"][1]["environment"]["platform"] = "wsl2"
    assert platform_errors(doc, block_at=amended) == [
        "segment 1 ran on 'wsl2', the protocol requires 'native-windows'"]

    doc = _training_doc()
    doc["segments"][0]["environment"] = None
    assert platform_errors(doc, block_at=amended) == ["segment 0 has no environment record"]


def test_a_training_run_from_before_amendment_1_fails():
    doc = _training_doc()
    errors = platform_errors(doc, block_at=lambda rev: {"protocol_version": 1})
    assert errors == ["PROTOCOL.md at revision aaaaaaaaaaaa names no long run platform, so the run predates amendment 1"]
    assert "predates amendment 1" in platform_errors(doc, block_at=lambda rev: None)[0]


def test_the_platform_rule_leaves_cpu_runs_and_other_files_alone():
    never = lambda rev: pytest.fail("the protocol should not be read")  # noqa: E731
    assert platform_errors(_training_doc(platform="linux", device="cpu"), block_at=never) == []
    timing = _training_doc(platform="linux")
    timing["kind"] = "throughput"
    assert platform_errors(timing, block_at=never) == []


def test_an_unreadable_committed_block_reads_as_no_block(monkeypatch):
    from types import SimpleNamespace

    from slm import protocol

    for stdout in (b"\xff\xfe", b"# Study protocol\n\nNo block here.\n"):
        monkeypatch.setattr(protocol.subprocess, "run", lambda *a, stdout=stdout, **k: SimpleNamespace(stdout=stdout))
        assert machine_block_at("a" * 40) is None


def test_power_table_reaches_its_power_in_an_exact_calculation():
    """Amendment 5: the one seed column against the exact power of the paired z test it plans."""
    rows = re.findall(r"^\| ([^|]+) \| ([\d,]+) \| (0\.\d+) \| ([\d.]+) points \|", PROTOCOL_PATH.read_text(encoding="utf-8"), re.M)
    assert len(rows) == 8
    for name, n, p, _ in rows:
        n, p = int(n.replace(",", "")), float(p)
        d = power.mde(n, p, 0.5)  # before rounding, since rounding to 0.01 points alone moves power by about 0.003
        b, c, prob = power.paired_count_distribution(n, p + d / 2, p - d / 2, 0.5)
        # The window spans 12 standard deviations of each count, so what it leaves out is far below 1e-9.
        # Log factorials up to about 120,000 in float64 leave about 2e-11 of rounding in the sum,
        # so 1e-9 tests the window and not the rounding.
        assert prob.sum() == pytest.approx(1.0, abs=1e-9), name
        assert abs(power.exact_paired_power(n, p + d / 2, p - d / 2, 0.5) - 0.80) <= 0.006, name


def test_exact_power_matches_a_brute_force_enumeration():
    from math import comb, sqrt
    from statistics import NormalDist

    n, p1, p2, rho = 14, 0.6, 0.35, 0.3
    a, b = p1 * (1 - p1), p2 * (1 - p2)
    p11 = p1 * p2 + rho * sqrt(a * b)
    cells = [p11, p1 - p11, p2 - p11, 1 - p1 - p2 + p11]
    z = NormalDist().inv_cdf(0.975)
    want = 0.0
    for n11 in range(n + 1):
        for n10 in range(n + 1 - n11):
            for n01 in range(n + 1 - n11 - n10):
                n00 = n - n11 - n10 - n01
                diffs = [1] * n10 + [-1] * n01 + [0] * (n11 + n00)
                mean = sum(diffs) / n
                var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
                if var > 0 and abs(mean) / sqrt(var / n) > z:
                    want += (comb(n, n11) * comb(n - n11, n10) * comb(n - n11 - n10, n01)
                             * cells[0] ** n11 * cells[1] ** n10 * cells[2] ** n01 * cells[3] ** n00)
    assert power.exact_paired_power(n, p1, p2, rho) == pytest.approx(want, rel=1e-12)
    with pytest.raises(ValueError):
        power.paired_count_distribution(100, 0.9, 0.1, 0.9)  # no joint distribution has these


def test_amendment_5_pins_the_software_of_the_lock_file_and_the_coupled_fit(block):
    lock = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8")
    assert block["long_run_software"] == {
        "torch": re.search(r"^torch==([^\s;]+)", lock, re.M).group(1),
        "triton_windows": re.search(r"^triton-windows==([^\s;]+)", lock, re.M).group(1),
    }
    assert block["long_run_software"]["torch"] == "2.15.0"
    assert block["coupled_fit"] == {"k_values": [0.31, 0.38, 0.45]}


PINNED = {"long_run_software": {"torch": "2.15.0", "triton_windows": "3.9.0.post30"}}


def _software_doc(torch_version="2.15.0+cu132", triton="3.9.0.post30", device="cuda"):
    doc = _training_doc(device=device)
    for record in [doc["environment"]] + [s["environment"] for s in doc["segments"]]:
        record.update(torch=torch_version, triton=triton)
    return doc


def test_a_training_run_on_the_card_must_use_the_pinned_software():
    from slm.protocol import base_version, software_errors

    assert base_version("2.15.0+cu132") == "2.15.0" and base_version(None) is None
    assert software_errors(_software_doc(), block=PINNED) == []
    doc = _software_doc()
    doc["segments"][1]["environment"]["torch"] = "2.16.0+cu132"
    assert software_errors(doc, block=PINNED) == ["segment 1 used torch '2.16.0+cu132', the protocol requires '2.15.0'"]
    assert software_errors(_software_doc(triton="3.10.0"), block=PINNED) == [
        f"{where} used triton '3.10.0', the protocol requires '3.9.0.post30'"
        for where in ("environment", "segment 0", "segment 1")]
    assert software_errors(_software_doc(torch_version="2.16.0", device="cpu"), block=PINNED) == []
    assert software_errors({"kind": "throughput", "environment": {"device": "cuda", "torch": "2.16.0"}}, block=PINNED) == []
    assert software_errors(_software_doc()) == []  # against the committed protocol

