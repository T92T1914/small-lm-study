"""Score one model on one benchmark with the pinned harness, through the test set guard.

    python scripts/score.py --model gpt2 --task hellaswag --shots 0 --purpose final

The model, the task and the shot count must be ones the protocol's
evaluation block lists. The script then asks `slm.guard.authorize_test_scoring`
for the scoring, which appends it to `ledger/test-scorings.jsonl` or refuses
it, and only after that runs `lm_eval.simple_evaluate` with `log_samples` on.
It writes `results/eval-<model>-<task>-<shots>shot-<purpose>.json` with the
harness's results, task configuration and versions, the ledger entry and the
SHA-256 of the samples file, and whether the harness scored as many questions
as the protocol fixes, which it also reports with exit status 1 when it did
not. `results/samples/` gets one JSON line per
question with the log likelihood and greedy flag of every choice, the length
of every choice in characters, the index of the right one, each metric and
the harness's hashes of the document, prompt and target. That is enough to
recompute accuracy, normalized accuracy, perplexity and the log likelihood
of the right answer. No line holds the text of a question or an answer, so
the repository republishes no benchmark text, and the hashes tie each line
to its question in the dataset.

`--include-path` adds a folder of task files to the harness, `--device` and
`--batch-size` change where and how the model runs, and `--results-dir`
moves the output. They exist for tests. A results file says whether its
settings are the ones the protocol fixes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from slm import guard  # noqa: E402
from slm.envrecord import RESULTS_DIR, detect_attention_backend, environment_record, write_results  # noqa: E402
from slm.protocol import machine_block  # noqa: E402


class Refused(SystemExit):
    """The protocol does not allow this scoring. The message says why."""


def evaluation_block() -> dict[str, Any]:
    return machine_block()["evaluation"]


def check_request(block: dict[str, Any], model: str, task: str, shots: int) -> dict[str, Any]:
    """The pinned model, or a refusal when the model, task or shot count is not in the protocol."""
    models, tasks = block["models"], block["tasks"]
    if model not in models:
        raise Refused(f"model {model!r} is not pinned in the protocol, which lists {sorted(models)}")
    if task not in tasks:
        raise Refused(f"task {task!r} is not in the protocol's evaluation table, which lists {sorted(tasks)}")
    if shots not in tasks[task]["shots"]:
        raise Refused(f"{task} is scored at {tasks[task]['shots']} shots in the protocol, not {shots}")
    return models[model]


def plain(value: Any) -> Any:
    """The value as JSON can hold it: dtypes, paths and other objects as their text."""
    return json.loads(json.dumps(value, default=str))


KEPT = ("doc_id", "filtered_resps", "filter", "metrics", "doc_hash", "prompt_hash", "target_hash")


def sample_record(sample: dict[str, Any], delimiter: str) -> dict[str, Any]:
    """The numbers of one logged sample, without the text of the question or its answers.

    The harness normalizes accuracy by the length of each choice without the
    delimiter it puts before a continuation, so that length is kept.
    """
    record = {k: sample[k] for k in KEPT if k in sample}
    record.update({m: sample[m] for m in sample.get("metrics", []) if m in sample})
    target = sample.get("target")
    record["target"] = target if isinstance(target, int) and not isinstance(target, bool) else None
    continuations = [a[1] for a in sample.get("arguments") or []
                     if isinstance(a, (list, tuple)) and len(a) >= 2 and isinstance(a[1], str)]
    record["choice_chars"] = [len(c) - len(delimiter) if delimiter and c.startswith(delimiter) else len(c)
                              for c in continuations]
    return plain(record)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="a model name from the protocol's evaluation block")
    ap.add_argument("--task", required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--purpose", choices=guard.PURPOSES, required=True)
    ap.add_argument("--run", help="the run a monitoring scoring belongs to")
    ap.add_argument("--reason", help="the technical failure a rerun replaces")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--include-path", type=Path, help="a folder of extra task files, for tests")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)

    block = evaluation_block()
    harness = block["harness"]
    pinned = check_request(block, args.model, args.task, args.shots)
    batch_size = harness["batch_size"] if args.batch_size is None else args.batch_size
    name = f"eval-{args.model}-{args.task}-{args.shots}shot-{args.purpose}"
    if (args.results_dir / f"{name}.json").exists():
        raise Refused(f"{args.results_dir / name}.json exists already")

    import lm_eval
    from lm_eval.tasks import TaskManager

    from importlib.metadata import version
    if version("lm_eval") != harness["version"]:
        raise Refused(f"lm_eval {version('lm_eval')} is installed and the protocol pins {harness['version']}")
    kind = str(args.device).split(":")[0]
    attention = detect_attention_backend(device=kind, dtype=torch.float32, seq_len=128, requires_grad=False)
    environment = environment_record(attention=attention)
    if kind == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)

    try:
        entry = guard.authorize_test_scoring(model=args.model, task=args.task, shots=args.shots,
                                             purpose=args.purpose, run=args.run, reason=args.reason)
    except guard.ScoringRefused as exc:
        raise Refused(f"the guard refused the scoring: {exc}") from exc

    task_manager = TaskManager(include_path=str(args.include_path) if args.include_path else None)
    out = lm_eval.simple_evaluate(
        model=harness["backend"],
        model_args={"pretrained": pinned["repository"], "revision": pinned["revision"], "dtype": harness["dtype"]},
        tasks=[args.task], num_fewshot=args.shots, batch_size=batch_size, device=args.device,
        log_samples=True, task_manager=task_manager,
        random_seed=harness["random_seed"], numpy_random_seed=harness["numpy_seed"],
        torch_random_seed=harness["torch_seed"], fewshot_random_seed=harness["fewshot_seed"],
    )

    samples_dir = args.results_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    samples_path = samples_dir / f"{name}.jsonl"
    lines = []
    for task_name in sorted(out["samples"]):
        delimiter = (out["configs"].get(task_name) or {}).get("target_delimiter", " ")
        for sample in out["samples"][task_name]:
            lines.append(json.dumps({"task": task_name, **sample_record(sample, delimiter)}, sort_keys=True))
    text = "\n".join(lines) + "\n"
    with open(samples_path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)

    if kind == "cuda":
        environment["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(args.device))
    else:
        environment["device"], environment["peak_memory_bytes"] = "cpu", None
    config = plain(out["config"])
    scored = sum(int(count["effective"]) for count in out["n-samples"].values())
    expected = block["tasks"][args.task]["questions"]
    follows = args.include_path is None and args.batch_size in (None, harness["batch_size"]) and kind == "cuda"
    payload = {
        "kind": "evaluation",
        "model": {"name": args.model, **pinned},
        "task": args.task, "shots": args.shots, "purpose": args.purpose,
        "ledger_entry": entry,
        "results": plain(out["results"]),
        "group_subtasks": plain(out.get("group_subtasks", {})),
        "versions": plain(out["versions"]),
        "n_shot": plain(out["n-shot"]),
        "n_samples": plain(out["n-samples"]),
        "task_configs": plain(out["configs"]),
        "harness_config": config,
        "lm_eval_version": out.get("lm_eval_version"),
        "transformers_version": out.get("transformers_version"),
        "samples_file": samples_path.name,
        "samples_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "samples_count": len(lines),
        "questions_scored": scored,
        "questions_match_protocol": scored == expected == len(lines),
        "settings_follow_protocol": follows,
    }
    path = write_results(name, payload, environment=environment, results_dir=args.results_dir)
    print(f"scored {args.model} on {args.task} at {args.shots} shots, written to {path}")
    if scored != expected:
        print(f"the harness scored {scored} questions and the protocol fixes {expected}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
