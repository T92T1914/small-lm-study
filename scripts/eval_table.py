"""Print chapter 6's tables for every model scored so far, recomputed from the samples files.

    python scripts/eval_table.py
    python scripts/eval_table.py --check docs/baselines.md

The first prints two Markdown tables, the scores with their standard errors
and the mean log likelihood of the right answer. The second exits with
status 1 when the page does not hold exactly that output. Every number comes
from `slm.evalstats` reading the samples file of a final scoring, or of its
rerun when there is one, after checking it against the SHA-256 its results
file records. None comes from the harness's summary. The rows follow
chapter 6's table, its shot counts and its metrics, and the columns follow
the protocol's list of models, leaving out any model that has no scoring
yet. It writes nothing and scores nothing.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm import evalstats  # noqa: E402
from slm.envrecord import RESULTS_DIR  # noqa: E402
from slm.protocol import PROTOCOL_PATH, machine_block  # noqa: E402

MODEL_NAMES = {"gpt2": "OpenAI GPT-2 124M", "pythia-160m": "Pythia-160M", "smollm2-135m": "SmolLM2-135M"}


def benchmark_names() -> dict[str, str]:
    """Each harness task's benchmark name, as chapter 6's table gives it."""
    section = PROTOCOL_PATH.read_text(encoding="utf-8").split("## Chapter 6", 1)[1].split("\n## ", 1)[0]
    return {task: name for name, task in re.findall(r"^\| ([^|]+?) \| `([a-z_]+)` \|", section, re.M)}


def scoring_path(results_dir: Path, model: str, task: str, shots: int) -> Path | None:
    """The scoring that counts: the rerun when one exists, since a rerun replaces a failed scoring."""
    for purpose in ("rerun", "final"):
        path = results_dir / f"eval-{model}-{task}-{shots}shot-{purpose}.json"
        if path.exists():
            return path
    return None


def collect(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Every model with a scoring, and each row of chapter 6 with each such model's samples."""
    block = machine_block()["evaluation"]
    rows, models = [], []
    for task, cfg in block["tasks"].items():
        for shots in cfg["shots"]:
            found = {m: p for m in block["models"] if (p := scoring_path(results_dir, m, task, shots))}
            rows.append({"task": task, "shots": shots, "metrics": cfg["metrics"], "paths": found})
            models += [m for m in found if m not in models]
    order = [m for m in block["models"] if m in models]
    samples = {}
    for row in rows:
        for model, path in row["paths"].items():
            doc, lines = evalstats.load_scoring(path)
            if (doc["model"]["name"], doc["task"], doc["shots"]) != (model, row["task"], row["shots"]):
                raise evalstats.SamplesError(f"{path} holds another scoring")
            samples[(model, row["task"], row["shots"])] = lines
    return {"models": order, "rows": rows, "samples": samples}


def score_cell(summary: dict[str, Any]) -> str:
    """A score and its standard error in percent, with the label amendment 6 gives a score at chance."""
    cell = f"{100 * summary['score']:.1f} ± {100 * summary['se']:.1f}"
    return cell + ", at chance" if summary["at_chance"] else cell


def count(n: int) -> str:
    return f"{n:,}"


def chance_cell(chance: float | None) -> str:
    return "none" if chance is None else f"{100 * chance:.1f}%"


def score_table(data: dict[str, Any]) -> str:
    names = benchmark_names()
    models = data["models"]
    head = ["Benchmark", "Shots", "Metric", "Questions", "Chance"] + [MODEL_NAMES.get(m, m) for m in models]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * 3 + " ---: |" * (len(head) - 3)]
    for row in data["rows"]:
        task, shots = row["task"], row["shots"]
        scored = [m for m in models if (m, task, shots) in data["samples"]]
        if not scored:
            continue
        sizes = {len(data["samples"][(m, task, shots)]) for m in scored}
        if len(sizes) != 1:
            raise evalstats.SamplesError(f"{task} at {shots} shots has different question counts across models")
        n = sizes.pop()
        chance = chance_cell(evalstats.chance_level(data["samples"][(scored[0], task, shots)]))
        for metric in row["metrics"]:
            cells = []
            for m in models:
                lines_m = data["samples"].get((m, task, shots))
                if lines_m is None:
                    cells.append("not scored")
                elif metric == "perplexity":
                    cells.append(f"{evalstats.summarize(lines_m, task, 'gold_loglik')['perplexity']:.1f}")
                else:
                    cells.append(score_cell(evalstats.summarize(lines_m, task, metric)))
            label = "perplexity" if metric == "perplexity" else f"`{metric}`"
            lines.append("| " + " | ".join([names[task], str(shots), label, count(n), chance] + cells) + " |")
    return "\n".join(lines)


def loglik_table(data: dict[str, Any]) -> str:
    names = benchmark_names()
    models = data["models"]
    head = ["Benchmark", "Shots"] + [MODEL_NAMES.get(m, m) for m in models]
    lines = ["| " + " | ".join(head) + " |", "| --- | --- |" + " ---: |" * len(models)]
    for row in data["rows"]:
        task, shots = row["task"], row["shots"]
        if not any((m, task, shots) in data["samples"] for m in models):
            continue
        cells = []
        for m in models:
            lines_m = data["samples"].get((m, task, shots))
            if lines_m is None:
                cells.append("not scored")
                continue
            s = evalstats.summarize(lines_m, task, "gold_loglik")
            cells.append(f"{s['score']:.3f} ± {s['se']:.3f}")
        lines.append("| " + " | ".join([names[task], str(shots)] + cells) + " |")
    return "\n".join(lines)


def tables(results_dir: Path = RESULTS_DIR) -> str:
    data = collect(results_dir)
    return score_table(data) + "\n\n" + loglik_table(data) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", type=Path, help="a page that must hold the tables exactly as printed")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    text = tables(args.results_dir)
    if args.check is None:
        sys.stdout.write(text)
        return 0
    page = args.check.read_text(encoding="utf-8")
    score_part, loglik_part = text.rstrip("\n").split("\n\n")
    missing = [name for name, part in (("scores", score_part), ("log likelihoods", loglik_part)) if part not in page]
    if missing:
        print(f"{args.check} does not hold the recomputed tables of {' and '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
