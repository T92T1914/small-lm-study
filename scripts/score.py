"""Score one model on one of chapter 6's benchmarks with the pinned harness, through the test set guard.

    python scripts/score.py --model gpt2 --task hellaswag --shots 0 --purpose final

The model, the task and the shot count must be ones the protocol's
evaluation block lists, and the settings must be the protocol's. Before
anything is recorded the script also checks the installed `lm_eval` and
fetches the model's weights and tokenizer at the pinned commit. Only then
does it ask `slm.guard.authorize_test_scoring` for the scoring, which appends
it to `ledger/test-scorings.jsonl` or refuses it, and after that it runs
`lm_eval.simple_evaluate` with `log_samples` on.

It writes `results/eval-<model>-<task>-<shots>shot-<purpose>.json` with the
harness's results, task configuration and versions, the ledger entry, the
SHA-256 of the samples file and whether the harness scored as many questions
as the protocol fixes. When it did not, the script exits with status 1.
`results/samples/` gets one JSON line per question with the log likelihood
and greedy flag of every choice, the length of every choice in characters,
the index of the right one, each metric and the harness's hashes of the
document, prompt and target. The index and the lengths come from the
harness's own task, so they are the ones its metrics use. That is enough to
recompute accuracy, normalized accuracy, perplexity and the log likelihood
of the right answer. No line holds the text of a question or an answer, so
the repository republishes no benchmark text.

The GSM8K and arithmetic test sets of chapter 8 and the monitoring scorings
of the main run do not go through this script.

`--include-path`, `--device`, `--batch-size` and `--results-dir` exist for
tests. The first three change the scoring away from the protocol, so the
script refuses them unless `--test-settings` is also given, and the results
file then says its settings are not the protocol's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

# The harness bootstraps LAMBADA's perplexity error over a pool of every CPU,
# each worker importing torch again on Windows. The protocol's own standard
# errors are computed from the samples, so the harness runs that in one process.
os.environ.setdefault("DISABLE_MULTIPROC", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from slm import guard  # noqa: E402
from slm.envrecord import RESULTS_DIR, detect_attention_backend, environment_record, write_results  # noqa: E402
from slm.protocol import machine_block  # noqa: E402

PURPOSES = ("final", "rerun")
# Enough of a Hub repository to load the model and its tokenizer: the
# configs, safetensors weights, vocabularies and sentencepiece models at its
# top level, not the exports some repositories keep in subfolders.
WEIGHT_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]
KEPT = ("doc_id", "filtered_resps", "filter", "metrics", "doc_hash", "prompt_hash", "target_hash")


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


def follows_protocol(harness: dict[str, Any], include_path: Path | None, batch_size: int, device: str) -> bool:
    """Whether a scoring uses the harness's own task files, the protocol's batch size and the card."""
    return include_path is None and batch_size == harness["batch_size"] and str(device).split(":")[0] == "cuda"


def plain(value: Any) -> Any:
    """The value as JSON can hold it: dtypes, paths and other objects as their text."""
    return json.loads(json.dumps(value, default=str))


def gold_and_lengths(task: Any, doc: dict[str, Any]) -> tuple[Any, list[int] | None]:
    """The right choice's index and each choice's length, found the way the harness scores a question.

    Multiple choice tasks with one context per choice, such as WinoGrande,
    keep the index in `doc_to_text`. Others keep it in `doc_to_target`, as
    an index or as the text of the right choice. Tasks that score one
    continuation, such as LAMBADA, have neither.
    """
    if task.OUTPUT_TYPE != "multiple_choice":
        return None, None
    choices = task.doc_to_choice(doc)
    gold = task.doc_to_text(doc) if task.multiple_input else task.doc_to_target(doc)
    if isinstance(gold, str):
        gold = choices.index(gold) if gold in choices else None
    elif isinstance(gold, int) and not 0 <= gold < len(choices):
        gold = None
    return gold, [len(c) for c in choices]


def sample_record(task_name: str, sample: dict[str, Any], task: Any) -> dict[str, Any]:
    """The numbers of one logged sample, without the text of the question or its answers."""
    record = {"task": task_name, **{k: sample[k] for k in KEPT if k in sample}}
    record.update({m: sample[m] for m in sample.get("metrics", []) if m in sample})
    record["gold"], record["choice_chars"] = gold_and_lengths(task, sample["doc"])
    return plain(record)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="a model name from the protocol's evaluation block")
    ap.add_argument("--task", required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--purpose", choices=PURPOSES, required=True)
    ap.add_argument("--reason", help="the technical failure a rerun replaces")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--include-path", type=Path, help="a folder of extra task files, for tests")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--test-settings", action="store_true", help="allow settings other than the protocol's")
    args = ap.parse_args(argv)

    block = evaluation_block()
    harness = block["harness"]
    pinned = check_request(block, args.model, args.task, args.shots)
    batch_size = harness["batch_size"] if args.batch_size is None else args.batch_size
    follows = follows_protocol(harness, args.include_path, batch_size, args.device)
    if not follows and not args.test_settings:
        raise Refused("these settings are not the protocol's: it scores on the card at batch size "
                      f"{harness['batch_size']} with the harness's own task files, and other settings "
                      "need --test-settings, which only tests use")
    name = f"eval-{args.model}-{args.task}-{args.shots}shot-{args.purpose}"
    results_path = args.results_dir / f"{name}.json"
    samples_path = args.results_dir / "samples" / f"{name}.jsonl"
    for path in (results_path, samples_path):
        if path.exists():
            raise Refused(f"{path} exists already")
    if version("lm_eval") != harness["version"]:
        raise Refused(f"lm_eval {version('lm_eval')} is installed and the protocol pins {harness['version']}")

    from huggingface_hub import snapshot_download

    try:
        snapshot_download(pinned["repository"], revision=pinned["revision"], allow_patterns=WEIGHT_PATTERNS,
                          ignore_patterns=["*/*"])
    except Exception as exc:  # any failure here must stop the scoring before the ledger records it
        raise Refused(f"the weights of {pinned['repository']} at {pinned['revision']} could not be fetched: "
                      f"{exc}") from exc

    import lm_eval
    from lm_eval.tasks import TaskManager

    kind = str(args.device).split(":")[0]
    attention = detect_attention_backend(device=kind, dtype=torch.float32, seq_len=128, requires_grad=False)
    environment = environment_record(attention=attention)
    if kind == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)

    try:
        entry = guard.authorize_test_scoring(model=args.model, task=args.task, shots=args.shots,
                                             purpose=args.purpose, reason=args.reason)
    except guard.ScoringRefused as exc:
        raise Refused(f"the guard refused the scoring: {exc}") from exc

    # The task objects are built once and handed to the harness, so the
    # right answers and choice lengths below come from the objects it scored.
    task_manager = TaskManager(include_path=str(args.include_path) if args.include_path else None)
    loaded = task_manager.load([args.task])
    groups = loaded.get("groups") or {}
    scored_object = groups[args.task] if args.task in groups else loaded["tasks"][args.task]
    tasks = loaded["tasks"]
    out = lm_eval.simple_evaluate(
        model=harness["backend"],
        model_args={"pretrained": pinned["repository"], "revision": pinned["revision"], "dtype": harness["dtype"]},
        tasks=[scored_object], num_fewshot=args.shots, batch_size=batch_size, device=args.device,
        log_samples=True, task_manager=task_manager,
        random_seed=harness["random_seed"], numpy_random_seed=harness["numpy_seed"],
        torch_random_seed=harness["torch_seed"], fewshot_random_seed=harness["fewshot_seed"],
    )
    lines = [json.dumps(sample_record(task_name, sample, tasks[task_name]), sort_keys=True)
             for task_name in sorted(out["samples"]) for sample in out["samples"][task_name]]
    text = "\n".join(lines) + "\n"
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    with open(samples_path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)

    if kind == "cuda":
        environment["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(args.device))
    else:
        environment["device"], environment["peak_memory_bytes"] = "cpu", None
    # The ledger changed with this scoring and is committed with its results,
    # so the tree counts as dirty only for other files, as the guard counts it.
    environment["revision_dirty"] = guard.git_revision()[1]
    scored = sum(int(count["effective"]) for count in out["n-samples"].values())
    matches = scored == block["tasks"][args.task]["questions"] == len(lines)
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
        "harness_config": plain(out["config"]),
        "lm_eval_version": out.get("lm_eval_version"),
        "transformers_version": out.get("transformers_version"),
        "datasets_version": version("datasets"),
        "samples_file": samples_path.name,
        "samples_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "samples_count": len(lines),
        "questions_scored": scored,
        "questions_match_protocol": matches,
        "settings_follow_protocol": follows,
    }
    path = write_results(name, payload, environment=environment, results_dir=args.results_dir)
    print(f"scored {args.model} on {args.task} at {args.shots} shots, written to {path}")
    if not matches:
        print(f"the harness scored {scored} questions, the samples file holds {len(lines)} and the protocol "
              f"fixes {block['tasks'][args.task]['questions']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
