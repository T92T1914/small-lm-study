"""Print chapter 6's numbers for a scoring, or for two scorings compared on the same questions.

    python scripts/eval_stats.py results/eval-gpt2-hellaswag-0shot-final.json
    python scripts/eval_stats.py results/eval-a-arc_easy-0shot-final.json --against results/eval-b-arc_easy-0shot-final.json

Each argument is a results file that `scripts/score.py` wrote. Its samples
file is read from `samples/` beside it and checked against the SHA-256 the
results file records. For every metric the protocol lists for the task, and
for the log likelihood of the right answer, the script prints one model's row
or the paired comparison of the first model minus the second, computed by
`slm.evalstats` from the samples and not from the harness's summary. It
writes nothing and scores nothing, so it reads no held out split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm import evalstats  # noqa: E402
from slm.protocol import machine_block  # noqa: E402


def protocol_metrics(task: str) -> list[str]:
    """The task's metrics in the protocol's order, with perplexity read from the log likelihood row."""
    listed = machine_block()["evaluation"]["tasks"][task]["metrics"]
    return [m for m in listed if m != "perplexity"] + ["gold_loglik"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", type=Path, help="a results file of scripts/score.py")
    ap.add_argument("--against", type=Path, help="a second results file on the same task and shots")
    args = ap.parse_args(argv)

    doc, samples = evalstats.load_scoring(args.results)
    task = doc["task"]
    out: dict = {"task": task, "shots": doc["shots"], "model": doc["model"]["name"]}
    if args.against is None:
        out["rows"] = [evalstats.summarize(samples, task, m) for m in protocol_metrics(task)]
    else:
        other, other_samples = evalstats.load_scoring(args.against)
        if (other["task"], other["shots"]) != (task, doc["shots"]):
            print(f"the two scorings differ: {task} at {doc['shots']} shots against "
                  f"{other['task']} at {other['shots']} shots", file=sys.stderr)
            return 2
        out["against"] = other["model"]["name"]
        out["comparisons"] = [evalstats.compare(samples, other_samples, task, m, shots=doc["shots"],
                                                 model_a=out["model"], model_b=out["against"])
                              for m in protocol_metrics(task)]
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
