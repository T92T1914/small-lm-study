"""Chapter 6's pinned harness: the configuration against the protocol and the harness, and the scoring script."""

import copy
import hashlib
import importlib.util
import json
import re
from importlib.metadata import version
from pathlib import Path

import pytest

from slm import guard
from slm.envrecord import validate_results
from slm.model import GPT2_REPO, GPT2_REVISION
from slm.protocol import PROTOCOL_PATH, REPO_ROOT, current_protocol_sha256, machine_block

EVAL_SETS = json.loads((REPO_ROOT / "data" / "hashes" / "eval-sets.json").read_text(encoding="utf-8"))
# The hash file keys MMLU by its dataset and the protocol by the harness group.
EVAL_SET_KEY = {"mmlu_continuation": "mmlu"}


@pytest.fixture(scope="module")
def evaluation():
    return machine_block()["evaluation"]


def chapter_6_table():
    text = PROTOCOL_PATH.read_text(encoding="utf-8")
    section = text.split("## Chapter 6", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| ([^|]+) \| `([a-z_]+)` \| (\w+) \| ([\d,]+) \| [^|]+ \| ([^|]+) \| ([^|]+) \|$", section, re.M)
    return section, rows


def test_the_configured_tasks_shots_and_metrics_equal_the_chapter_6_table(evaluation):
    section, rows = chapter_6_table()
    assert len(rows) == 8
    tasks = evaluation["tasks"]
    assert set(tasks) == {task for _, task, *_ in rows}
    for _, task, split, questions, metrics, _ in rows:
        cfg = tasks[task]
        assert cfg["split"] == split, task
        assert cfg["questions"] == int(questions.replace(",", "")), task
        named = re.findall(r"`(\w+)`|(perplexity)", metrics)
        assert cfg["metrics"] == [a or b for a, b in named], task
        # All benchmarks at 0 shot, and HellaSwag also at 10 shot.
        assert cfg["shots"] == ([0, 10] if task == "hellaswag" else [0]), task
    assert "All benchmarks are scored at 0 shot, and HellaSwag also at 10 shot." in section


def test_the_configured_splits_and_counts_equal_the_held_out_splits_and_the_hashed_sets(evaluation):
    held_out = machine_block()["held_out_splits"]
    for task, cfg in evaluation["tasks"].items():
        assert held_out[task] == cfg["split"], task
        hashed = EVAL_SETS[EVAL_SET_KEY.get(task, task)]
        assert hashed["split"] == cfg["split"] and hashed["rows"] == cfg["questions"], task


def test_the_installed_harness_is_the_pinned_one_and_its_tasks_match(evaluation):
    pytest.importorskip("lm_eval")
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    harness = evaluation["harness"]
    assert version("lm_eval") == harness["version"]
    index = TaskManager().task_index
    for task, cfg in evaluation["tasks"].items():
        entry = index[task]
        if cfg.get("subtasks"):
            subtasks = [name for name, e in index.items()
                        if name.startswith("mmlu_") and name.endswith("_continuation") and e.yaml_path
                        and "continuation" in str(e.yaml_path) and str(e.kind) == "Kind.TASK"]
            assert len(subtasks) == cfg["subtasks"]
            group = load_yaml(entry.yaml_path, resolve_func=False)
            assert group["metadata"]["version"] == cfg["group_version"]
            for name in subtasks:
                sub = load_yaml(index[name].yaml_path, resolve_func=False)
                assert sub["dataset_path"] == EVAL_SETS["mmlu"]["repository"]
                assert sub["test_split"] == cfg["split"]
                assert sub["metadata"]["version"] == cfg["task_version"]
            continue
        yaml = load_yaml(entry.yaml_path, resolve_func=False)
        assert yaml["dataset_path"] == EVAL_SETS[task]["repository"], task
        scored = yaml.get("test_split") or yaml.get("validation_split")
        assert scored == cfg["split"], task
        assert yaml["metadata"]["version"] == cfg["task_version"], task
        have = {m["metric"] for m in yaml["metric_list"]}
        assert set(cfg["metrics"]) <= have, task


def test_the_baselines_are_pinned_to_full_commits(evaluation):
    models = evaluation["models"]
    assert set(models) == {"gpt2", "pythia-160m", "smollm2-135m"}
    for name, m in models.items():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]), name
    assert models["gpt2"] == {"repository": GPT2_REPO, "revision": GPT2_REVISION}


# The script, scored on a task built for the test.

@pytest.fixture(scope="module")
def score():
    spec = importlib.util.spec_from_file_location("score", REPO_ROOT / "scripts" / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MADE = [
    {"question": "The capital of France is", "choices": [" Paris", " Berlin", " Rome", " Madrid"], "label": 0},
    {"question": "Two plus two equals", "choices": [" seven", " four", " ten", " one"], "label": 1},
    {"question": "The opposite of hot is", "choices": [" loud", " blue", " cold", " fast"], "label": 2},
    {"question": "A dog says", "choices": [" meow", " moo", " quack", " woof"], "label": 3},
]


@pytest.fixture
def made_task(tmp_path, monkeypatch, score):
    """A four question task in a temporary folder, which the guard and the script treat as held out."""
    data = tmp_path / "made.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in MADE), encoding="utf-8")
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "made_choice.yaml").write_text(
        "task: made_choice\n"
        "dataset_path: json\n"
        "dataset_kwargs:\n"
        "  data_files:\n"
        f"    test: {data.as_posix()}\n"
        "output_type: multiple_choice\n"
        "test_split: test\n"
        'doc_to_text: "{{question}}"\n'
        "doc_to_target: label\n"
        "doc_to_choice: choices\n"
        "metric_list:\n"
        "  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n"
        "  - metric: acc_norm\n    aggregation: mean\n    higher_is_better: true\n"
        "metadata:\n  version: 1.0\n",
        encoding="utf-8")
    block = copy.deepcopy(machine_block())
    block["held_out_splits"]["made_choice"] = "test"
    block["evaluation"]["tasks"]["made_choice"] = {"split": "test", "questions": 4, "metrics": ["acc", "acc_norm"],
                                                   "shots": [0], "task_version": 1.0}
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(guard, "LEDGER", ledger)
    monkeypatch.setattr(guard, "machine_block", lambda: block)
    monkeypatch.setattr(guard, "git_revision", lambda: ("a" * 40, False))
    monkeypatch.setattr(guard, "protocol_sha256_at", lambda rev: current_protocol_sha256())
    monkeypatch.setattr(score, "machine_block", lambda: block)
    return {"tasks": tasks, "ledger": ledger, "results": tmp_path / "results"}


def run_made(score, made, **extra):
    args = ["--model", "gpt2", "--task", "made_choice", "--shots", "0", "--purpose", "final",
            "--device", "cpu", "--batch-size", "4", "--include-path", str(made["tasks"]),
            "--results-dir", str(made["results"])]
    for key, value in extra.items():
        args += [f"--{key.replace('_', '-')}", str(value)]
    return score.main(args)


def test_scoring_a_made_task_records_the_ledger_first_and_samples_that_recompute(score, made_task):
    assert run_made(score, made_task) == 0
    entries = guard.read_ledger(made_task["ledger"])
    assert [(e["model"], e["task"], e["shots"], e["purpose"]) for e in entries] == [("gpt2", "made_choice", 0, "final")]
    doc = json.loads((made_task["results"] / "eval-gpt2-made_choice-0shot-final.json").read_text(encoding="utf-8"))
    assert validate_results(doc) == []
    assert doc["ledger_entry"] == entries[0]
    assert doc["model"] == {"name": "gpt2", "repository": GPT2_REPO, "revision": GPT2_REVISION}
    assert doc["harness_config"]["model_args"]["revision"] == GPT2_REVISION
    assert doc["settings_follow_protocol"] is False
    text = (made_task["results"] / "samples" / doc["samples_file"]).read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == doc["samples_sha256"]
    samples = [json.loads(line) for line in text.splitlines()]
    assert len(samples) == doc["samples_count"] == doc["questions_scored"] == len(MADE)
    assert doc["questions_match_protocol"] is True
    # Accuracy from the logged log likelihoods: the choice with the highest
    # wins, and for acc_norm the highest per character of the choice.
    acc, acc_norm = [], []
    for s, row in zip(sorted(samples, key=lambda s: s["doc_id"]), MADE):
        lls = [r[0] for r in s["filtered_resps"]]
        assert s["choice_chars"] == [len(c) for c in row["choices"]]
        acc.append(float(max(range(4), key=lambda i: lls[i]) == s["target"]))
        acc_norm.append(float(max(range(4), key=lambda i: lls[i] / s["choice_chars"][i]) == s["target"]))
        assert (s["acc"], s["acc_norm"]) == (acc[-1], acc_norm[-1])
    assert doc["results"]["made_choice"]["acc,none"] == sum(acc) / len(acc)
    assert doc["results"]["made_choice"]["acc_norm,none"] == sum(acc_norm) / len(acc_norm)
    # No benchmark text reaches the repository, only numbers and hashes.
    for word in ("France", "Paris", "woof", "capital"):
        assert word not in text


def test_a_question_count_other_than_the_protocols_is_recorded_and_fails(score, made_task, monkeypatch):
    block = score.machine_block()
    block["evaluation"]["tasks"]["made_choice"]["questions"] = 5
    assert run_made(score, made_task) == 1
    doc = json.loads((made_task["results"] / "eval-gpt2-made_choice-0shot-final.json").read_text(encoding="utf-8"))
    assert (doc["questions_scored"], doc["questions_match_protocol"]) == (4, False)


def test_a_refused_scoring_runs_nothing(score, made_task, monkeypatch):
    assert run_made(score, made_task) == 0
    import lm_eval

    def must_not_run(*args, **kwargs):
        raise AssertionError("the harness ran after the guard refused")

    monkeypatch.setattr(lm_eval, "simple_evaluate", must_not_run)
    (made_task["results"] / "eval-gpt2-made_choice-0shot-final.json").rename(made_task["results"] / "first.json")
    with pytest.raises(SystemExit, match="the guard refused the scoring: .*more than 1 final scoring"):
        run_made(score, made_task)
    assert len(guard.read_ledger(made_task["ledger"])) == 1
    assert not (made_task["results"] / "eval-gpt2-made_choice-0shot-final.json").exists()


@pytest.mark.parametrize("model, task, shots, message", [
    ("gpt2-xl", "hellaswag", 0, "is not pinned in the protocol"),
    ("gpt2", "hellaswag_subset", 0, "is not in the protocol's evaluation table"),
    ("gpt2", "hellaswag", 5, "hellaswag is scored at \\[0, 10\\] shots in the protocol, not 5"),
    ("gpt2", "piqa", 10, "piqa is scored at \\[0\\] shots"),
])
def test_the_script_refuses_what_the_protocol_does_not_list_before_the_guard(score, tmp_path, monkeypatch,
                                                                              model, task, shots, message):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(guard, "LEDGER", ledger)
    with pytest.raises(SystemExit, match=message):
        score.main(["--model", model, "--task", task, "--shots", str(shots), "--purpose", "final",
                    "--results-dir", str(tmp_path / "results")])
    assert not ledger.exists()
