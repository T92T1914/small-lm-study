"""Chapter 6's pinned harness: the configuration against the protocol and the harness, and the scoring script."""

import base64
import copy
import hashlib
import importlib.util
import json
import math
import re
import subprocess
from importlib.metadata import distribution, version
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


@pytest.fixture(scope="module")
def harness_index():
    pytest.importorskip("lm_eval")
    from lm_eval.tasks import TaskManager

    return TaskManager().task_index


def load_task_yaml(path):
    from lm_eval.tasks._yaml_loader import load_yaml

    return load_yaml(path, resolve_func=False)


def mmlu_subtasks(index):
    """The leaf tasks of `mmlu_continuation`, found through the tags its group lists."""
    from lm_eval.tasks._index import Kind

    group = load_task_yaml(index["mmlu_continuation"].yaml_path)
    tags = {name for part in group["task"] for name in part["task"]}
    return group, tags, sorted(n for n, e in index.items() if e.kind == Kind.TASK and e.tags & tags)


def test_the_installed_harness_is_the_pinned_one_and_its_tasks_match(evaluation, harness_index):
    assert version("lm_eval") == evaluation["harness"]["version"]
    for task, cfg in evaluation["tasks"].items():
        if task == "mmlu_continuation":
            continue
        yaml = load_task_yaml(harness_index[task].yaml_path)
        hashed = EVAL_SETS[task]
        assert yaml["dataset_path"] == hashed["repository"], task
        assert (yaml.get("dataset_name") or "default") == hashed["config"], task
        assert (yaml.get("test_split") or yaml.get("validation_split")) == cfg["split"], task
        assert yaml["metadata"]["version"] == cfg["task_version"], task
        assert set(cfg["metrics"]) <= {m["metric"] for m in yaml["metric_list"]}, task


def test_mmlu_continuation_groups_the_57_subjects_of_the_hashed_set(evaluation, harness_index):
    from lm_eval.api.registry import DEFAULT_METRIC_REGISTRY

    cfg = evaluation["tasks"]["mmlu_continuation"]
    group, tags, subtasks = mmlu_subtasks(harness_index)
    assert len(tags) == 4 and len(subtasks) == cfg["subtasks"]
    assert group["metadata"]["version"] == cfg["group_version"]
    for part in group["task"]:
        assert part["aggregate_metric_list"] == [{"metric": "acc", "weight_by_size": True}]
    assert group["aggregate_metric_list"] == [{"metric": "acc", "weight_by_size": True}] and cfg["metrics"] == ["acc"]
    subjects = set()
    for name in subtasks:
        sub = load_task_yaml(harness_index[name].yaml_path)
        assert sub["dataset_path"] == EVAL_SETS["mmlu"]["repository"], name
        assert sub["test_split"] == cfg["split"] and sub["output_type"] == "multiple_choice", name
        assert sub["metadata"]["version"] == cfg["task_version"], name
        # No metric list, so the harness scores its default multiple choice metrics, acc among them.
        assert sub.get("metric_list") is None, name
        assert "acc" in DEFAULT_METRIC_REGISTRY["multiple_choice"]
        subjects.add(sub["dataset_name"])
    # The hashed set is the "all" configuration, the 57 subject configurations together.
    assert len(subjects) == 57 and EVAL_SETS["mmlu"]["config"] == "all"


def test_the_task_files_are_the_ones_the_release_ships(evaluation, harness_index):
    """Every file beside the task files used hashes to what the wheel's RECORD lists."""
    record = {str(f): f for f in distribution("lm_eval").files if f.hash is not None}
    folders = {harness_index[t].yaml_path.parent for t in evaluation["tasks"] if t != "mmlu_continuation"}
    folders |= {harness_index[n].yaml_path.parent for n in mmlu_subtasks(harness_index)[2]}
    checked = 0
    for folder in folders:
        for path in folder.iterdir():
            if path.suffix in (".yaml", ".py") or path.name.startswith("_"):
                if not path.is_file():
                    continue
                key = path.relative_to(Path(distribution("lm_eval").locate_file(""))).as_posix()
                entry = record[key]
                digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
                assert entry.hash.mode == "sha256" and entry.hash.value == digest, key
                checked += 1
    assert checked > 57


def test_the_baselines_are_pinned_to_full_commits(evaluation):
    models = evaluation["models"]
    assert set(models) == {"gpt2", "pythia-160m", "smollm2-135m"}
    for name, m in models.items():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]), name
    assert models["gpt2"] == {"repository": GPT2_REPO, "revision": GPT2_REVISION}


def test_every_evaluation_results_file_has_its_ledger_entry():
    """The test set rules: a results file holding a test scoring with no ledger entry breaks them."""
    ledger = guard.read_ledger(guard.LEDGER)
    for path in sorted((REPO_ROOT / "results").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("kind") == "evaluation":
            assert doc["ledger_entry"] in ledger, path.name


# The script, scored on tasks built for the test.

@pytest.fixture(scope="module")
def score():
    spec = importlib.util.spec_from_file_location("score", REPO_ROOT / "scripts" / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_the_protocols_settings_follow_it(score, evaluation):
    harness = evaluation["harness"]
    assert score.follows_protocol(harness, None, 16, "cuda") and score.follows_protocol(harness, None, 16, "cuda:0")
    assert not score.follows_protocol(harness, Path("tasks"), 16, "cuda")
    assert not score.follows_protocol(harness, None, 8, "cuda")
    assert not score.follows_protocol(harness, None, 16, "cpu")


CHOICE = [
    {"question": "The capital of France is", "choices": [" Paris", " Berlin", " Rome", " Madrid"], "label": 0},
    {"question": "Two plus two equals", "choices": [" seven", " four", " ten", " one"], "label": 1},
    {"question": "The opposite of hot is", "choices": [" loud", " blue", " cold", " fast"], "label": 2},
    {"question": "A dog says", "choices": [" meow", " moo", " quack", " woof"], "label": 3},
]
# Shaped like WinoGrande: one context per choice, one shared continuation, the answer index in doc_to_text.
WINO = [
    {"option1": "The cup was full because the jug", "option2": "The cup was full because the cup",
     "rest": " had been poured into it.", "answer": 0},
    {"option1": "She thanked the doctor because the nurse", "option2": "She thanked the nurse because the doctor",
     "rest": " was very kind to her.", "answer": 1},
]
# Shaped like LAMBADA: one context and the single word that ends it.
CLOZE = [
    {"context": "The sun rises in the east and sets in the", "word": " west"},
    {"context": "She opened the door with her", "word": " key"},
]
TASK_FILES = {
    "made_choice": (CHOICE, "output_type: multiple_choice\n"
                            'doc_to_text: "{{question}}"\ndoc_to_target: label\ndoc_to_choice: choices\n'
                            "metric_list:\n"
                            "  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n"
                            "  - metric: acc_norm\n    aggregation: mean\n    higher_is_better: true\n"),
    "made_wino": (WINO, "output_type: multiple_choice\n"
                        "doc_to_text: !function made_utils.wino_text\n"
                        "doc_to_target: !function made_utils.wino_target\n"
                        "doc_to_choice: !function made_utils.wino_choice\n"
                        "metric_list:\n  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n"),
    "made_cloze": (CLOZE, "output_type: loglikelihood\n"
                          'doc_to_text: "{{context}}"\ndoc_to_target: "{{word}}"\ntarget_delimiter: ""\n'
                          "metric_list:\n"
                          "  - metric: perplexity\n    aggregation: perplexity\n    higher_is_better: false\n"
                          "  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n"),
}
UTILS = '''def wino_text(doc):
    return doc["answer"]


def wino_target(doc):
    return doc["rest"]


def wino_choice(doc):
    return [doc["option1"], doc["option2"]]
'''


@pytest.fixture
def made(tmp_path, monkeypatch, score):
    """Three tasks in a temporary folder, which the guard and the script treat as held out."""
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "made_utils.py").write_text(UTILS, encoding="utf-8")
    block = copy.deepcopy(machine_block())
    for name, (rows, body) in TASK_FILES.items():
        data = tmp_path / f"{name}.jsonl"
        data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        (tasks / f"{name}.yaml").write_text(
            f"task: {name}\ndataset_path: json\ndataset_kwargs:\n  data_files:\n    test: {data.as_posix()}\n"
            f"test_split: test\n{body}metadata:\n  version: 1.0\n", encoding="utf-8")
        block["held_out_splits"][name] = "test"
        block["evaluation"]["tasks"][name] = {"split": "test", "questions": len(rows), "metrics": ["acc"],
                                              "shots": [0], "task_version": 1.0}
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(guard, "LEDGER", ledger)
    monkeypatch.setattr(guard, "machine_block", lambda: block)
    monkeypatch.setattr(guard, "git_revision", lambda: ("a" * 40, False))
    monkeypatch.setattr(guard, "protocol_sha256_at", lambda rev: current_protocol_sha256())
    monkeypatch.setattr(score, "machine_block", lambda: block)
    return {"tasks": tasks, "ledger": ledger, "results": tmp_path / "results", "block": block}


def run_made(score, made, task, *extra):
    return score.main(["--model", "gpt2", "--task", task, "--shots", "0", "--purpose", "final",
                       "--device", "cpu", "--batch-size", "4", "--include-path", str(made["tasks"]),
                       "--results-dir", str(made["results"]), "--test-settings", *extra])


def written(made, task):
    doc = json.loads((made["results"] / f"eval-gpt2-{task}-0shot-final.json").read_text(encoding="utf-8"))
    text = (made["results"] / "samples" / doc["samples_file"]).read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == doc["samples_sha256"]
    samples = sorted((json.loads(line) for line in text.splitlines()), key=lambda s: s["doc_id"])
    return doc, samples, text


def argmax(values):
    return max(range(len(values)), key=lambda i: values[i])


def test_a_multiple_choice_scoring_writes_the_ledger_first_and_samples_that_recompute(score, made, monkeypatch):
    import lm_eval

    real = lm_eval.simple_evaluate

    def ledger_first(*args, **kwargs):
        assert [e["task"] for e in guard.read_ledger(made["ledger"])] == ["made_choice"]
        return real(*args, **kwargs)

    monkeypatch.setattr(lm_eval, "simple_evaluate", ledger_first)
    assert run_made(score, made, "made_choice") == 0
    entries = guard.read_ledger(made["ledger"])
    assert [(e["model"], e["task"], e["shots"], e["purpose"]) for e in entries] == [("gpt2", "made_choice", 0, "final")]
    doc, samples, text = written(made, "made_choice")
    assert validate_results(doc) == []
    assert doc["ledger_entry"] == entries[0]
    assert doc["model"] == {"name": "gpt2", "repository": GPT2_REPO, "revision": GPT2_REVISION}
    assert doc["harness_config"]["model_args"]["revision"] == GPT2_REVISION
    assert doc["settings_follow_protocol"] is False and doc["environment"]["revision_dirty"] is False
    assert len(samples) == doc["samples_count"] == doc["questions_scored"] == len(CHOICE)
    assert doc["questions_match_protocol"] is True
    # Accuracy: the choice with the highest log likelihood wins. Normalized
    # accuracy divides each log likelihood by the length of its choice first.
    acc, acc_norm = [], []
    for s, row in zip(samples, CHOICE):
        lls = [r[0] for r in s["filtered_resps"]]
        assert s["gold"] == row["label"] and s["choice_chars"] == [len(c) for c in row["choices"]]
        acc.append(float(argmax(lls) == s["gold"]))
        acc_norm.append(float(argmax([ll / n for ll, n in zip(lls, s["choice_chars"])]) == s["gold"]))
        assert (s["acc"], s["acc_norm"]) == (acc[-1], acc_norm[-1])
    assert doc["results"]["made_choice"]["acc,none"] == sum(acc) / len(acc)
    assert doc["results"]["made_choice"]["acc_norm,none"] == sum(acc_norm) / len(acc_norm)
    # No benchmark text reaches the repository, only numbers and hashes.
    for word in ("France", "Paris", "woof", "capital"):
        assert word not in text


def test_a_task_with_one_context_per_choice_keeps_its_right_answer(score, made):
    assert run_made(score, made, "made_wino") == 0
    doc, samples, text = written(made, "made_wino")
    lls_right = []
    for s, row in zip(samples, WINO):
        lls = [r[0] for r in s["filtered_resps"]]
        assert s["gold"] == row["answer"]
        assert s["choice_chars"] == [len(row["option1"]), len(row["option2"])]
        assert s["acc"] == float(argmax(lls) == s["gold"])
        lls_right.append(lls[s["gold"]])
    assert doc["results"]["made_wino"]["acc,none"] == sum(s["acc"] for s in samples) / len(samples)
    # Chapter 6's continuous metric: the mean log likelihood of the right answer.
    assert all(ll < 0 for ll in lls_right)
    assert "nurse" not in text


def test_a_cloze_task_recomputes_its_perplexity_and_accuracy(score, made):
    assert run_made(score, made, "made_cloze") == 0
    doc, samples, text = written(made, "made_cloze")
    lls = [s["filtered_resps"][0][0] for s in samples]
    greedy = [float(s["filtered_resps"][0][1]) for s in samples]
    assert all(s["gold"] is None and s["choice_chars"] is None for s in samples)
    assert doc["results"]["made_cloze"]["perplexity,none"] == pytest.approx(math.exp(-sum(lls) / len(lls)), rel=1e-12)
    assert doc["results"]["made_cloze"]["acc,none"] == sum(greedy) / len(greedy)
    assert "west" not in text


@pytest.mark.parametrize("task, metrics", [("made_choice", ("acc", "acc_norm")), ("made_wino", ("acc",)),
                                           ("made_cloze", ("acc",))])
def test_chapter_6_statistics_from_the_samples_equal_the_harnesss_own(score, made, task, metrics):
    # slm.evalstats recomputes every score from the samples file. The
    # harness's own mean and its standard error of the mean, the sample
    # standard deviation over the square root of n, are an independent check.
    from slm import evalstats

    assert run_made(score, made, task) == 0
    doc, samples = evalstats.load_scoring(made["results"] / f"eval-gpt2-{task}-0shot-final.json")
    for metric in metrics:
        row = evalstats.summarize(samples, task, metric)
        assert row["score"] == pytest.approx(doc["results"][task][f"{metric},none"], abs=1e-12)
        # A standard error of zero would match any formula, so the check needs a spread.
        assert doc["results"][task][f"{metric}_stderr,none"] > 0
        assert row["se"] == pytest.approx(doc["results"][task][f"{metric}_stderr,none"], rel=1e-9)
    if task == "made_cloze":
        assert row["perplexity"] == pytest.approx(doc["results"][task]["perplexity,none"], rel=1e-12)


def test_a_question_count_other_than_the_protocols_is_recorded_and_fails(score, made, monkeypatch):
    made["block"]["evaluation"]["tasks"]["made_choice"]["questions"] = 5
    # Clean for the guard, then dirty when the script records the tree after the run.
    states = iter([("a" * 40, False), ("a" * 40, True)])
    monkeypatch.setattr(guard, "git_revision", lambda: next(states))
    assert run_made(score, made, "made_choice") == 1
    doc, _, _ = written(made, "made_choice")
    assert (doc["questions_scored"], doc["questions_match_protocol"]) == (4, False)
    assert doc["environment"]["revision_dirty"] is True


def must_not_run(*args, **kwargs):
    raise AssertionError("the scoring went further than it should")


def test_a_scoring_the_guard_refuses_runs_nothing(score, made, monkeypatch):
    import lm_eval

    guard.authorize_test_scoring(model="gpt2", task="made_choice", shots=0, purpose="final")
    monkeypatch.setattr(lm_eval, "simple_evaluate", must_not_run)
    with pytest.raises(SystemExit, match="the guard refused the scoring: .*more than 1 final scoring"):
        run_made(score, made, "made_choice")
    assert len(guard.read_ledger(made["ledger"])) == 1
    assert not made["results"].exists()


@pytest.mark.parametrize("extra, message", [
    ([], "these settings are not the protocol's"),
    (["--test-settings"], "could not be fetched"),
])
def test_settings_and_weights_are_checked_before_the_guard(score, made, monkeypatch, extra, message):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise OSError("no connection")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    monkeypatch.setattr(guard, "authorize_test_scoring", must_not_run)
    with pytest.raises(SystemExit, match=message):
        score.main(["--model", "gpt2", "--task", "made_choice", "--shots", "0", "--purpose", "final",
                    "--device", "cpu", "--include-path", str(made["tasks"]), "--results-dir", str(made["results"]),
                    *extra])
    assert not made["ledger"].exists()


def test_a_leftover_samples_file_is_refused_before_the_guard(score, made, monkeypatch):
    monkeypatch.setattr(guard, "authorize_test_scoring", must_not_run)
    leftover = made["results"] / "samples" / "eval-gpt2-made_choice-0shot-rerun.jsonl"
    leftover.parent.mkdir(parents=True)
    leftover.write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="exists already"):
        score.main(["--model", "gpt2", "--task", "made_choice", "--shots", "0", "--purpose", "rerun",
                    "--reason", "a crash", "--device", "cpu", "--include-path", str(made["tasks"]),
                    "--results-dir", str(made["results"]), "--test-settings"])


@pytest.mark.parametrize("model, task, shots, message", [
    ("gpt2-xl", "hellaswag", 0, "is not pinned in the protocol"),
    ("gpt2", "hellaswag_subset", 0, "is not in the protocol's evaluation table"),
    ("gpt2", "hellaswag", 5, "hellaswag is scored at \\[0, 10\\] shots in the protocol, not 5"),
    ("gpt2", "piqa", 10, "piqa is scored at \\[0\\] shots"),
])
def test_the_script_refuses_what_the_protocol_does_not_list_before_the_guard(score, tmp_path, monkeypatch,
                                                                              model, task, shots, message):
    monkeypatch.setattr(guard, "authorize_test_scoring", must_not_run)
    with pytest.raises(SystemExit, match=message):
        score.main(["--model", model, "--task", task, "--shots", str(shots), "--purpose", "final",
                    "--results-dir", str(tmp_path / "results")])


def test_monitoring_is_not_a_purpose_of_this_script(score, tmp_path):
    with pytest.raises(SystemExit):
        score.main(["--model", "gpt2", "--task", "hellaswag", "--shots", "0", "--purpose", "monitoring",
                    "--results-dir", str(tmp_path / "results")])


def test_a_checkout_keeps_the_bytes_of_every_samples_file():
    """The results file records the SHA-256 of the samples file, so git must not change its line ends on any platform."""
    out = subprocess.run(["git", "check-attr", "text", "--", "results/samples/eval-gpt2-hellaswag-0shot-final.jsonl"],
                         cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip().endswith("text: unset"), out
    for path in sorted((REPO_ROOT / "results" / "samples").glob("*.jsonl")):
        assert b"\r\n" not in path.read_bytes(), path.name
