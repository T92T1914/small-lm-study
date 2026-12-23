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
    protocol_errors,
    protocol_sha256,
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
        capture_output=True, text=True, check=True,
    ).stdout.split()
    if not first:
        pytest.skip("PROTOCOL.md is not committed yet")
    env["revision"] = first[-1]
    env["protocol_sha256"] = protocol_sha256(
        subprocess.run(["git", "show", f"{first[-1]}:PROTOCOL.md"], capture_output=True, check=True).stdout
    )
    assert protocol_errors({"environment": env}) == []
    planted = copy.deepcopy(env)
    planted["protocol_sha256"] = protocol_sha256("an edited protocol\n")
    assert "differs from PROTOCOL.md" in protocol_errors({"environment": planted})[0]


def test_results_file_at_a_revision_without_the_protocol_fails():
    env = {"protocol_sha256": "0" * 64, "revision": "0" * 40}
    assert "is not committed" in protocol_errors({"environment": env})[0]


def test_fresh_record_names_the_current_protocol():
    assert len(current_protocol_sha256()) == 64


def test_compute_caps_add_up(block):
    caps = block["compute_caps_hours"]
    assert sum(v for k, v in caps.items() if k != "total") == caps["total"]
    assert caps["total"] == 2 * caps["main_run"]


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
    assert cap_violations(read_ledger(LEDGER), block) == []


def test_guard_allows_one_final_and_refuses_a_second(tmp_path, block):
    ledger = tmp_path / "ledger.jsonl"
    entry = authorize_test_scoring(model="m", task="hellaswag", shots=0, purpose="final", ledger=ledger, block=block)
    assert entry["protocol_sha256"] == current_protocol_sha256()
    with pytest.raises(ScoringRefused, match="more than 1 final"):
        authorize_test_scoring(model="m", task="hellaswag", shots=0, purpose="final", ledger=ledger, block=block)
    assert len(read_ledger(ledger)) == 1
    # Another shot setting is another configuration.
    authorize_test_scoring(model="m", task="hellaswag", shots=10, purpose="final", ledger=ledger, block=block)


def test_guard_rerun_rules(tmp_path, block):
    ledger = tmp_path / "ledger.jsonl"
    kw = dict(model="m", task="piqa", shots=0, ledger=ledger, block=block)
    with pytest.raises(ScoringRefused, match="no final scoring before it"):
        authorize_test_scoring(purpose="rerun", reason="driver crash", **kw)
    authorize_test_scoring(purpose="final", **kw)
    with pytest.raises(ScoringRefused, match="needs the technical failure"):
        authorize_test_scoring(purpose="rerun", **kw)
    authorize_test_scoring(purpose="rerun", reason="driver crash at item 900", **kw)
    with pytest.raises(ScoringRefused, match="more than 1 rerun"):
        authorize_test_scoring(purpose="rerun", reason="again", **kw)
    assert [e["purpose"] for e in read_ledger(ledger)] == ["final", "rerun"]


def test_guard_caps_monitoring_per_run(tmp_path, block):
    ledger = tmp_path / "ledger.jsonl"
    for step in range(10):
        authorize_test_scoring(model=f"main@{step}", task="hellaswag", shots=0, purpose="monitoring",
                               run="main", ledger=ledger, block=block)
    with pytest.raises(ScoringRefused, match="more than 10 monitoring"):
        authorize_test_scoring(model="main@10", task="hellaswag", shots=0, purpose="monitoring",
                               run="main", ledger=ledger, block=block)
    with pytest.raises(ScoringRefused, match="needs the training run"):
        authorize_test_scoring(model="x", task="hellaswag", shots=0, purpose="monitoring", ledger=ledger, block=block)


def test_guard_refuses_unknown_tasks_and_purposes(tmp_path, block):
    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(ScoringRefused, match="not a test split"):
        authorize_test_scoring(model="m", task="hellaswag_subset", shots=0, purpose="final", ledger=ledger, block=block)
    with pytest.raises(ScoringRefused, match="purpose"):
        authorize_test_scoring(model="m", task="piqa", shots=0, purpose="peek", ledger=ledger, block=block)
    assert not ledger.exists()
