"""Every number in the README is either recomputed from a committed record or named as fixed.

A result goes into `MEASURED` with the function that recomputes its text from
the results files. Anything else with a digit in it, a model name, a date, a
design value of the protocol or a reference from elsewhere, goes into `FIXED`
with its reason, and where a committed file holds it, a check against that
file. A fixed value also states how many times the README uses it, so the
same words cannot carry a new measured claim unnoticed. A number in the
README that neither list covers fails the test, so a new claim cannot land
without its recomputation. Code blocks, link targets, the numbers of list
items and the step column of the status table are not read.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import pytest

from slm.protocol import REPO_ROOT, machine_block

README = REPO_ROOT / "README.md"
RESULTS = REPO_ROOT / "results"


@cache
def results(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@cache
def protocol() -> str:
    return (REPO_ROOT / "PROTOCOL.md").read_text(encoding="utf-8")


def throughput() -> dict:
    return results("throughput-2026-12-23.json")


def contamination() -> dict:
    return results("contamination-2026-12-23.json")


def tokens_per_second(size: str, which: str) -> str:
    """Tokens per second rounded to the nearest hundred, the README's precision."""
    value = throughput()["sizes"][size]["short_window_tokens_per_second"][which]
    return f"{round(value, -2):,.0f}"


def percent(fraction: float) -> str:
    return f"{100 * fraction:.0f}%"


def sciq_edu() -> dict:
    return contamination()["corpora"]["fineweb-edu"]["sets"]["sciq"]


def flagged(stats: dict) -> bool:
    """The scan's rule, recomputed from the counts instead of read from the stored flag."""
    return stats["overlapping"] / stats["items"] > contamination()["flag_fraction"]


def every_size_beat_its_prediction() -> bool:
    return all(s["short_window_tokens_per_second"]["measured"] > s["short_window_tokens_per_second"]["predicted"]
               for s in throughput()["sizes"].values())


def no_other_set_flagged() -> bool:
    corpora = contamination()["corpora"]
    return all(not flagged(stats)
               for corpus in ("fineweb", "fineweb-edu")
               for name, stats in corpora[corpus]["sets"].items()
               if (corpus, name) != ("fineweb-edu", "sciq"))


FIRST_SWEEP_RUN = "sweep-S1-seed0.json"
SECOND_SWEEP_RUN = "sweep-S1-80tpp-seed0.json"
THIRD_SWEEP_RUN = "sweep-S2-seed0.json"
# Layers, heads and width of each sweep size, as the protocol's size table gives them.
SWEEP_SHAPES = {"S1": (6, 6, 384), "S2": (8, 8, 512)}


def protocol_parameters(size: str) -> int:
    match = re.search(rf"^\| {size} \| \d+ \| \d+ \| \d+ \| ([\d,]+) \|", protocol(), re.M)
    assert match, size
    return int(match.group(1).replace(",", ""))


def sweep_run(name: str, size: str) -> str:
    """A sweep run as the README states it, or a mismatch when its size or validation is another."""
    run = results(name)
    model = run["config"]["model"]
    if (model["n_layer"], model["n_head"], model["n_embd"]) != SWEEP_SHAPES[size]:
        return "a run of another size"
    final = run["final_validation"]
    if (final["shard"], final["tokens"], final["step"]) != ("fineweb_val_000000.bin", 99_999_999, run["steps"]):
        return "a run validated on something other than the whole shard"
    return (f"{final['loss']:.4f} nats per token over the whole FineWeb validation shard after "
            f"{run['tokens'] / 1e9:.3f} billion tokens, {round(run['tokens'] / protocol_parameters(size))} tokens per "
            f"parameter")


def committed_sweep_runs() -> str:
    """The lead's count of committed sweep runs, from the sweep results files and the protocol's six runs."""
    if "All six runs use seed 0" not in protocol():
        return "the protocol's number of sweep runs changed"
    count = len(list(RESULTS.glob("sweep-*.json")))
    words = ("no", "one", "two", "three", "four", "five", "six")
    return f"the results of the first {words[count]} of the six scaling sweep runs are committed"


def shape_in_protocol(size: str) -> bool:
    """Whether the protocol's size table gives the layers, width and heads the README's sweep shapes assume."""
    layers, heads, width = SWEEP_SHAPES[size]
    return re.search(rf"^\| {size} \| {layers} \| {width} \| {heads} \|", protocol(), re.M) is not None


def lock_pin(package: str) -> str:
    text = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(package)}==([^\s;]+)", text, re.M)
    assert match, package
    return match.group(1)


def doc_gigabytes(path: str) -> float:
    text = (REPO_ROOT / path).read_text(encoding="utf-8")
    match = re.search(r"\((\d+\.\d) GB\) downloaded", text)
    assert match, path
    return float(match.group(1))


def second_run_stop() -> str:
    """The first segment of the second sweep run, which a named process ended, and the segment after it."""
    doc = results(SECOND_SWEEP_RUN)
    first, second = doc["segments"][:2]
    if first["reason"] != "a process named by --block-process is running" or second["start_step"] != first["end_step"]:
        return "the second sweep run's segments changed"
    return f"The second sweep run stopped at step {first['end_step']} of {doc['steps']:,} for a named process and resumed there"


# Each entry: the exact README text, and the same text rebuilt from the records.
MEASURED = [
    ("every size trained faster than predicted",
     lambda: "every size trained faster than predicted" if every_size_beat_its_prediction() else "a size was slower"),
    ("GPT-2 124M ran at 118,200 tokens per second against 92,000 predicted",
     lambda: f"GPT-2 124M ran at {tokens_per_second('S4', 'measured')} tokens per second against "
             f"{tokens_per_second('S4', 'predicted')} predicted"),
    ("63% of the measured 160.6 TFLOPS matrix multiply ceiling",
     lambda: f"{percent(throughput()['sizes']['S4']['mfu_measured_ceiling'])} of the measured "
             f"{throughput()['ceiling_tflops']:.1f} TFLOPS matrix multiply ceiling"),
    ("the smallest size at 400,000 against 245,600",
     lambda: f"the smallest size at {tokens_per_second('S1', 'measured')} against {tokens_per_second('S1', 'predicted')}"),
    ("Each miss over 25% carries a reason",
     lambda: f"Each miss over {percent(throughput()['miss_threshold'])} carries a reason"),
    ("with 90 of its 1,000 test items sharing a 13 gram with the training text",
     lambda: f"with {sciq_edu()['overlapping']} of its {sciq_edu()['items']:,} test items sharing a "
             f"{contamination()['n']} gram with the training text"),
    ("the results of the first three of the six scaling sweep runs are committed", committed_sweep_runs),
    ("4.8607 nats per token over the whole FineWeb validation shard after 0.607 billion tokens, 20 tokens per parameter",
     lambda: sweep_run(FIRST_SWEEP_RUN, "S1")),
    ("4.0325 nats per token over the whole FineWeb validation shard after 2.427 billion tokens, 80 tokens per parameter",
     lambda: sweep_run(SECOND_SWEEP_RUN, "S1")),
    ("4.1732 nats per token over the whole FineWeb validation shard after 1.030 billion tokens, 20 tokens per parameter",
     lambda: sweep_run(THIRD_SWEEP_RUN, "S2")),
    ("The second sweep run stopped at step 250 of 4,630 for a named process and resumed there", second_run_stop),
    ("finds no other set above 5% in either corpus",
     lambda: f"finds no other set above {percent(contamination()['flag_fraction'])} in either corpus"
             if no_other_set_flagged() and flagged(sciq_edu()) else "the flagged sets changed"),
]

# Each entry: the exact README text, why it is not a result, a check where a committed file holds it,
# and for a value (not a name) the number of times the README uses it.
FIXED = [
    ("GPT-2 124M", "the name of OpenAI's model and of the shape this study trains", None, None),
    ("GPT-2", "the name of a model family and of its tokenizer", None, None),
    ("RTX 4090", "the name of the card", lambda: throughput()["environment"]["gpu"] == "NVIDIA GeForce RTX 4090", None),
    ("Pythia-160M", "the name of a public model", None, None),
    ("SmolLM2-135M", "the name of a public model", None, None),
    ("SmolLM2-360M", "the name of a public model", None, None),
    ("SHA-256", "the name of a hash function", None, None),
    ("GSM8K", "the name of a benchmark", None, None),
    ("WSL2", "the name of the Windows Subsystem for Linux, version 2", None, None),
    ("H5", "the name of a hypothesis in the protocol",
     lambda: "**H5.**" in protocol(), None),
    ("Windows 11", "the name of the operating system", lambda: throughput()["environment"]["os"].startswith("Windows-11-"), None),
    ("December 26, 2026", "the date this account of the repository was written", None, 1),
    ("30.3 million parameters", "the design size of the smallest sweep model, N = 30,339,456 at vocabulary 50,257 "
     "in the protocol, the shape the first sweep run trained",
     lambda: round(protocol_parameters("S1") / 1e6, 1) == 30.3 and shape_in_protocol("S1")
     and results(FIRST_SWEEP_RUN)["config"]["model"]["n_layer"] == 6
     and results(FIRST_SWEEP_RUN)["config"]["model"]["n_embd"] == 384, 1),
    ("51.5 million parameters", "the design size of the second sweep model, N = 51,475,968 at vocabulary 50,257 "
     "in the protocol, the shape the third sweep run trained",
     lambda: round(protocol_parameters("S2") / 1e6, 1) == 51.5 and shape_in_protocol("S2")
     and results(THIRD_SWEEP_RUN)["config"]["model"]["n_layer"] == 8
     and results(THIRD_SWEEP_RUN)["config"]["model"]["n_embd"] == 512, 1),
    ("December 23, 2026", "the date of the measured run and the scan",
     lambda: throughput()["environment"]["recorded_at"].startswith("2026-12-23")
     and contamination()["environment"]["recorded_at"].startswith("2026-12-23"), None),
    ("discussion 481", "the number of the llm.c discussion the link opens, which the protocol cites",
     lambda: "llm.c/discussions/481" in protocol(), 1),
    ("10 billion tokens", "the main run's design size, 18,865 steps of 524,288 tokens in the protocol, rounded",
     lambda: round(machine_block()["induction_checkpoints"]["main_run_steps"] * 524_288 / 1e9) == 10, 3),
    ("124M parameters", "the design size of the FineWeb-Edu arm, the S4 model of N = 124,439,808 in the protocol",
     lambda: "N = 124,439,808" in protocol(), 1),
    ("2.5 billion tokens", "the FineWeb-Edu arm's design size, 2.489B tokens in the protocol, rounded",
     lambda: "for 2.489B tokens" in protocol(), 1),
    ("13 gram", "the overlap length the protocol fixes for the contamination scan",
     lambda: "word 13 grams" in protocol() and contamination()["n"] == 13, 5),
    ("about 3.29", "llm.c's reported validation loss after 10B tokens, a reference from elsewhere the protocol names",
     lambda: "the loss of about 3.29 that llm.c reports" in protocol(), 1),
    ("Python 3.13", "the interpreter the environment is built on",
     lambda: '"3.13"' in (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"), 1),
    ("torch 2.15.0", "a pinned version", lambda: lock_pin("torch") == "2.15.0", 1),
    ("CUDA 13.2", "the CUDA build of the pinned torch, the cu132 index",
     lambda: throughput()["environment"]["cuda"] == "13.2" and throughput()["environment"]["torch"] == "2.15.0+cu132", 1),
    ("triton-windows 3.9", "a pinned version", lambda: lock_pin("triton-windows").startswith("3.9."), 1),
    ("`lm_eval` 0.4.13", "the harness version amendment 3 pins",
     lambda: lock_pin("lm_eval") == "0.4.13" and machine_block()["evaluation"]["harness"]["version"] == "0.4.13", 1),
    ("24 GB of memory", "the card's memory", None, 1),
    ("about 26 GB", "the downloaded shard sizes the two data cards record, 20.7 GB and 5.2 GB",
     lambda: round(doc_gigabytes("docs/data/fineweb.md") + doc_gigabytes("docs/data/fineweb-edu.md")) == 26, 1),
    ("(max-width: 700px)", "the page width below which the README shows the narrow edition of the figure",
     None, 1),
    ("20 MB per second", "the download throttle's default in scripts/download_data.py",
     lambda: 'default=20.0, help="throttle in MB per second"' in (REPO_ROOT / "scripts/download_data.py").read_text(encoding="utf-8"), 1),
    ("bfloat16", "the name of the number format the runner saves the induction study's weights in",
     lambda: "bfloat16" in (REPO_ROOT / "scripts/train.py").read_text(encoding="utf-8"), 1),
    ("`--idle-minutes 0`", "the runner's flag value that turns off its idle check, a design value of scripts/train.py",
     lambda: "if args.idle_minutes > 0:" in (REPO_ROOT / "scripts/train.py").read_text(encoding="utf-8"), 1),
]


def readme_prose() -> str:
    """The README without code blocks, link targets, list numbers and the step column of the status table."""
    text = README.read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"^\d+\. (?=[A-Z])", "", text, flags=re.M)
    head, sep, rest = text.partition("## Status\n")
    status, sep2, tail = rest.partition("\n## ")
    return head + sep + re.sub(r"^\| \d+ \|", "|", status, flags=re.M) + sep2 + tail


@pytest.mark.parametrize("claim, recompute", MEASURED, ids=[m[0][:40] for m in MEASURED])
def test_each_measured_number_equals_its_recomputation(claim, recompute):
    assert claim in readme_prose(), f"the README no longer says {claim!r}, so remove or update its entry"
    assert recompute() == claim


@pytest.mark.parametrize("text, reason, check, count", FIXED, ids=[f[0] for f in FIXED])
def test_each_fixed_number_is_in_the_readme_and_matches_its_source(text, reason, check, count):
    prose = readme_prose()
    assert text in prose, f"the README no longer says {text!r}, so remove its entry"
    assert reason
    if count is not None:
        assert prose.count(text) == count, f"{text!r} appears {prose.count(text)} times, not {count}"
    if check is not None:
        assert check(), f"{text!r} no longer matches its source: {reason}"


def uncovered_numbers(prose: str) -> list[str]:
    for claim, _ in MEASURED:
        prose = prose.replace(claim, " ")
    for text, *_ in sorted(FIXED, key=lambda f: -len(f[0])):
        prose = prose.replace(text, " ")
    return [prose[max(0, m.start() - 30):m.end() + 30].replace("\n", " ")
            for m in re.finditer(r"\d", prose)]


def test_every_number_in_the_readme_is_covered():
    assert uncovered_numbers(readme_prose()) == []


def test_a_new_number_without_an_entry_fails():
    for planted_line in ("The main run reached a loss of 3.31.", "The main run reached `3.31`."):
        planted = readme_prose() + "\n" + planted_line + "\n"
        assert any(planted_line[-8:-1] in context for context in uncovered_numbers(planted)), planted_line


def test_a_fixed_value_reused_for_a_new_claim_changes_its_count():
    planted = readme_prose() + "\nThe main run reached about 3.29.\n"
    entry = next(f for f in FIXED if f[0] == "about 3.29")
    assert planted.count(entry[0]) != entry[3]


def test_a_changed_result_changes_the_recomputed_text(monkeypatch):
    import copy

    import test_readme_numbers as here

    changed = copy.deepcopy(throughput())
    changed["sizes"]["S4"]["short_window_tokens_per_second"]["measured"] = 120_049.0
    monkeypatch.setattr(here, "throughput", lambda: changed)
    claim, recompute = next(m for m in MEASURED if "118,200" in m[0])
    assert recompute() == claim.replace("118,200", "120,000")
