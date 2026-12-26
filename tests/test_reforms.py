"""docs/reforms.md: every REFORMS item once, a known status, a true summary and files that exist."""

from __future__ import annotations

import re
from collections import Counter

from slm.protocol import REPO_ROOT

DOC = REPO_ROOT / "docs" / "reforms.md"
# The 32 items of Table 1 in Kapoor and colleagues, Science Advances 2024, doi:10.1126/sciadv.adk3452
ITEMS = ["1a", "1b", "1c", "2a", "2b", "2c", "2d", "2e", "3a", "3b", "3c", "3d", "3e", "3f", "3g",
         "4a", "4b", "4c", "5a", "5b", "5c", "5d", "5e", "5f", "6a", "6b", "6c", "7a", "7b", "7c", "8a", "8b"]
STATUSES = {"Met": "met", "Partly met": "partly met", "Waits on the runs": "waits? on the runs",
            "Not applicable": "not applicable"}
FILE_PATTERN = r"`((?:docs|src|tests|scripts|results|data)/[^`]*|PROTOCOL\.md|README\.md)`"


def rows(text: str) -> list[tuple[str, str, str]]:
    found = []
    for line in text.splitlines():
        m = re.match(r"^\| (\d[a-g])\. [^|]+\| ([^|]+) \| (.+) \|$", line)
        if m:
            found.append((m.group(1), m.group(2).strip(), m.group(3)))
    return found


def test_every_item_appears_once_in_order():
    assert len(ITEMS) == 32
    assert [r[0] for r in rows(DOC.read_text(encoding="utf-8"))] == ITEMS


def test_every_status_is_one_of_the_four():
    for item, status, _where in rows(DOC.read_text(encoding="utf-8")):
        assert status in STATUSES, (item, status)


def test_an_item_short_of_met_says_what_is_missing():
    for item, status, where in rows(DOC.read_text(encoding="utf-8")):
        if status in ("Partly met", "Waits on the runs"):
            assert "Missing: " in where, f"{item} is {status!r} and names nothing missing"
        elif status == "Not applicable":
            assert "because" in where, f"{item} is not applicable and gives no reason"
        else:
            assert "Missing: " not in where, f"{item} is met and still names something missing"


def test_every_item_names_a_file():
    for item, _status, where in rows(DOC.read_text(encoding="utf-8")):
        assert re.search(FILE_PATTERN, where), f"{item} names no file"


def summary_counts(text: str) -> dict[str, int]:
    sentence = re.search(r"As of this revision, (.+?)\. A test", text, flags=re.S).group(1)
    counts = {}
    for status, phrase in STATUSES.items():
        m = re.search(rf"(\d+) (?:items? )?(?:are |is )?{phrase}", sentence)
        counts[status] = int(m.group(1)) if m else 0
    return counts


def test_the_summary_sentence_matches_the_table():
    text = DOC.read_text(encoding="utf-8")
    table = Counter(status for _item, status, _where in rows(text))
    assert summary_counts(text) == {s: table.get(s, 0) for s in STATUSES}


def test_a_changed_status_breaks_the_summary():
    text = DOC.read_text(encoding="utf-8").replace("| 2d. A README that says how to produce the results | Partly met",
                                                   "| 2d. A README that says how to produce the results | Met")
    table = Counter(status for _item, status, _where in rows(text))
    assert summary_counts(text) != {s: table.get(s, 0) for s in STATUSES}


def test_every_named_file_exists():
    text = DOC.read_text(encoding="utf-8")
    paths = set(re.findall(FILE_PATTERN, text))
    assert paths, "the checklist names no files"
    for rel in sorted(paths):
        assert (REPO_ROOT / rel).exists(), rel


# The script a reader runs to rebuild each kind of results file. Training runs are written by
# src/slm/train.py, which scripts/train.py drives.
SCRIPT_FOR_KIND = {
    "training_run": "scripts/train.py",
    "scaling_prediction": "scripts/fit_scaling.py",
    "gemm_benchmark": "scripts/gemm_bench.py",
    "throughput_measurement": "scripts/measure_throughput.py",
    "contamination_scan": "scripts/scan_contamination.py",
    "evaluation": "scripts/score.py",
    "induction_scores": "scripts/induction_study.py",
    "activation_patching": "scripts/induction_study.py",
}


def scripts_named_in_2e(text: str) -> set[str]:
    where = next(w for item, _status, w in rows(text) if item == "2e")
    return set(re.findall(r"`(scripts/[^`]+)`", where))


def results_kinds() -> set[str]:
    import json

    return {json.loads(p.read_text(encoding="utf-8")).get("kind") for p in (REPO_ROOT / "results").glob("*.json")}


def test_row_2e_names_the_script_of_every_committed_results_file():
    kinds = results_kinds()
    unknown = kinds - SCRIPT_FOR_KIND.keys()
    assert not unknown, f"results kinds with no script listed here: {sorted(unknown)}"
    named = scripts_named_in_2e(DOC.read_text(encoding="utf-8"))
    missing = {SCRIPT_FOR_KIND[k] for k in kinds} - named
    assert not missing, f"row 2e leaves out {sorted(missing)}"


def test_row_2e_without_the_training_script_fails():
    text = DOC.read_text(encoding="utf-8")
    assert "training_run" in results_kinds()
    named = scripts_named_in_2e(text.replace("`scripts/train.py`", "train.py"))
    assert SCRIPT_FOR_KIND["training_run"] not in named
