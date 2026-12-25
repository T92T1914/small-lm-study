"""The README's Training section holds one command for each run the protocol defines.

Each command must parse with the runner's own parser, and the size, steps,
seed, data and weights of the commands, in order, must equal the protocol's
runs: the six sweep runs and the seed spread from `slm.scaling` and the
machine readable block, the main run, the FineWeb-Edu arm at the sweep's S4
budget and the two layer attention only model at the steps the induction
study accepts. A command that drifts from the protocol fails here.
"""

from __future__ import annotations

import importlib.util
import math
import re
import shlex
import sys
from pathlib import Path

import pytest

from slm import scaling
from slm.protocol import REPO_ROOT, machine_block

README = REPO_ROOT / "README.md"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.modules[name]
    return mod


def scripts():
    return (load("train_script", REPO_ROOT / "scripts" / "train.py"),
            load("download_script", REPO_ROOT / "scripts" / "download_data.py"),
            load("induction_script", REPO_ROOT / "scripts" / "induction_study.py"))


def data_dir(download, source: str) -> str:
    """The folder `scripts/download_data.py` fills by default, relative to the repository."""
    return f"data/shards/{download.SOURCES[source].name}"


def sweep_name(size: str, steps: int, seed: int) -> str:
    """The sweep runs at 80 tokens per parameter carry `-80tpp`, so `scripts/fit_scaling.py` can tell them apart."""
    overtrained = (size, steps) not in scaling.COMPUTE_RUNS
    return f"sweep-{size}{'-80tpp' if overtrained else ''}-seed{seed}"


def protocol_runs(download, induction) -> list[tuple[str, str, int, int, str, bool]]:
    """(results name, size, steps, seed, data folder, saves weights) of every run, in the protocol's order."""
    seeds = machine_block()["seeds"]
    fineweb, edu = data_dir(download, "fineweb"), data_dir(download, "fineweb-edu")
    runs = [(sweep_name(size, steps, seed), size, steps, seed, fineweb, False)
            for size, _, steps in scaling.SWEEP for seed in seeds["sweep"]]
    size, steps = scaling.SEED_RUN
    runs += [(f"seed-{size}-seed{seed}", size, steps, seed, fineweb, False)
             for seed in seeds["seed_spread_S2"] if seed not in seeds["sweep"]]
    main_steps = machine_block()["induction_checkpoints"]["main_run_steps"]
    assert main_steps == scaling.MAIN_RUN_STEPS
    runs += [(f"main-S4-seed{seed}", "S4", main_steps, seed, fineweb, True) for seed in seeds["main_run"]]
    s4_steps = next(steps for size, _, steps in scaling.SWEEP if size == "S4")
    runs += [(f"edu-S4-seed{seed}", "S4", s4_steps, seed, edu, False) for seed in seeds["fineweb_edu_arm"]]
    attention = induction.ATTENTION_ONLY_RUN
    assert attention["seed"] in seeds["attention_only_model"]
    runs.append((f"attn-A2-seed{attention['seed']}", "A2", attention["total_steps"], attention["seed"], fineweb, True))
    return runs


# The flags a README command sets. Every other flag must keep the runner's default.
SET_BY_COMMAND = {"size", "steps", "seed", "shards", "val_shard", "checkpoint", "weights_dir", "results_name",
                  "compile", "idle_minutes"}


def training_section(text: str) -> str:
    _, sep, rest = text.partition("\n## Training\n")
    assert sep, "the README has no Training section"
    return rest.partition("\n## ")[0]


def commands(text: str) -> list[list[str]]:
    blocks = re.findall(r"```\n(.*?)```", training_section(text), flags=re.S)
    lines = [line for block in blocks for line in block.splitlines() if line.strip()]
    assert lines, "the Training section holds no command"
    for line in lines:
        assert line.startswith("python scripts/train.py "), line
    return [shlex.split(line)[2:] for line in lines]


def command_runs(text: str, train, download) -> list[tuple[str, str, int, int, str, bool]]:
    val = f"{data_dir(download, 'fineweb')}/{download.SOURCES['fineweb'].files()[0]}"
    defaults = vars(train.build_parser().parse_args(["--size", "S1", "--steps", "1", "--shards", "x",
                                                     "--checkpoint", "x"]))
    out = []
    names = set()
    for argv in commands(text):
        flags = [a.split("=")[0] for a in argv if a.startswith("--")]
        assert len(flags) == len(set(flags)), f"a flag is given twice in {argv}"
        args = train.build_parser().parse_args(argv)
        extra = {k: v for k, v in vars(args).items() if k not in SET_BY_COMMAND and v != defaults[k]}
        assert not extra, f"{args.results_name} sets {sorted(extra)}, which no protocol run needs"
        name = args.results_name
        assert name and name not in names, f"results name {name!r} is missing or used twice"
        names.add(name)
        assert args.checkpoint == Path("runs") / name / "checkpoint.pt", name
        assert args.weights_dir in (None, Path("runs") / name / "weights"), name
        assert [str(p).replace("\\", "/") for p in args.shards] in (
            [data_dir(download, "fineweb")], [data_dir(download, "fineweb-edu")]), name
        assert str(args.val_shard).replace("\\", "/") == val, f"{name} validates on {args.val_shard}"
        assert args.compile, f"{name} runs without the compiler the throughput measurement used"
        assert args.idle_minutes == 0, f"{name} would wait for an idle keyboard, which the prose says it does not"
        out.append((name, args.size, args.steps, args.seed, str(args.shards[0]).replace("\\", "/"),
                    args.weights_dir is not None))
    return out


def test_every_protocol_run_has_one_command_in_order():
    train, download, induction = scripts()
    text = README.read_text(encoding="utf-8")
    assert command_runs(text, train, download) == protocol_runs(download, induction)


def test_the_attention_only_steps_are_the_protocols_tokens_in_whole_batches():
    _, _, induction = scripts()
    protocol = (REPO_ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
    assert "trained with seed 0 on 1B FineWeb tokens" in protocol
    run = induction.ATTENTION_ONLY_RUN
    # Chapter 2's rule: steps are tokens divided by the batch, rounded up.
    assert run["total_steps"] == math.ceil(1e9 / run["batch_tokens"]) == 1_908


@pytest.mark.parametrize("old, new", [
    ("--steps 4630 ", "--steps 4631 "),
    ("--seed 2 ", "--seed 3 "),
    ("--shards data/shards/fineweb-edu ", "--shards data/shards/fineweb "),
    ("--weights-dir runs/main-S4-seed0/weights ", ""),
])
def test_a_command_that_drifts_from_the_protocol_fails(old, new):
    train, download, induction = scripts()
    text = README.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    changed = text.replace(old, new)
    assert command_runs(changed, train, download) != protocol_runs(download, induction)


def test_a_results_name_that_does_not_name_its_run_fails():
    # Named this way, the FineWeb-Edu arm would match the fit script's sweep-*.json pattern as a seventh sweep run.
    train, download, induction = scripts()
    text = README.read_text(encoding="utf-8")
    assert text.count("edu-S4-seed0") == 2
    changed = text.replace("edu-S4-seed0", "sweep-S4-edu-seed0")
    assert command_runs(changed, train, download) != protocol_runs(download, induction)


def test_a_dropped_command_fails():
    train, download, induction = scripts()
    text = README.read_text(encoding="utf-8")
    line = next(line for line in training_section(text).splitlines() if "--results-name seed-S2-seed1 " in line)
    changed = text.replace(line + "\n", "")
    assert command_runs(changed, train, download) != protocol_runs(download, induction)


@pytest.mark.parametrize("extra", ["--max-minutes 5", "--log-file x.log", "--steps 1158", "--lock-file x.lock"])
def test_a_command_with_a_flag_no_run_needs_fails(extra):
    train, download, _ = scripts()
    text = README.read_text(encoding="utf-8").replace("--results-name sweep-S1-seed0 ",
                                                       f"--results-name sweep-S1-seed0 {extra} ")
    with pytest.raises(AssertionError):
        command_runs(text, train, download)


def test_a_command_that_does_not_parse_fails():
    train, download, _ = scripts()
    text = README.read_text(encoding="utf-8").replace("--size S3 ", "--size S9 ")
    with pytest.raises(SystemExit):
        command_runs(text, train, download)
