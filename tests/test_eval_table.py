"""Chapter 6's tables as `scripts/eval_table.py` prints them, from hand built scorings and from the committed ones."""

import hashlib
import importlib.util
import json
import math

import pytest

from slm.protocol import REPO_ROOT

PAGE = REPO_ROOT / "docs" / "baselines.md"


@pytest.fixture(scope="module")
def table():
    spec = importlib.util.spec_from_file_location("eval_table", REPO_ROOT / "scripts" / "eval_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mc(doc_id, lls, chars, gold, task):
    """A multiple choice line shaped like the ones scripts/score.py writes, with the harness's logged values."""
    acc = float(max(range(len(lls)), key=lambda i: (lls[i], -i)) == gold)
    norm = [ll / n for ll, n in zip(lls, chars)]
    acc_norm = float(max(range(len(norm)), key=lambda i: (norm[i], -i)) == gold)
    return {"task": task, "doc_id": doc_id, "doc_hash": f"h{task}{doc_id}", "gold": gold, "choice_chars": chars,
            "filtered_resps": [[ll, False] for ll in lls], "acc": acc, "acc_norm": acc_norm}


def cloze(doc_id, ll, greedy, task="lambada_openai"):
    return {"task": task, "doc_id": doc_id, "doc_hash": f"h{doc_id}", "gold": None, "choice_chars": None,
            "filtered_resps": [[ll, greedy]], "acc": float(greedy), "perplexity": ll}


def write_scoring(results_dir, model, task, shots, lines, purpose="final"):
    name = f"eval-{model}-{task}-{shots}shot-{purpose}"
    text = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)
    (results_dir / "samples").mkdir(parents=True, exist_ok=True)
    (results_dir / "samples" / f"{name}.jsonl").write_text(text, encoding="utf-8", newline="\n")
    doc = {"kind": "evaluation", "model": {"name": model}, "task": task, "shots": shots, "purpose": purpose,
           "samples_file": f"{name}.jsonl", "samples_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
           "samples_count": len(lines)}
    (results_dir / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")


# Four HellaSwag questions. Raw log likelihood picks the right choice in q0 and q2, per character in q0 and q1.
HELLASWAG = [
    mc(0, [-1.0, -2.0, -3.0, -4.0], [1, 1, 1, 1], 0, "hellaswag"),
    mc(1, [-2.0, -1.0, -3.0, -4.0], [8, 1, 1, 1], 0, "hellaswag"),
    mc(2, [-1.0, -2.0, -3.0, -4.0], [1, 4, 1, 1], 0, "hellaswag"),
    mc(3, [-3.0, -1.0, -2.0, -4.0], [1, 1, 1, 1], 0, "hellaswag"),
]


def test_a_hand_built_scoring_gives_its_rows(table, tmp_path):
    write_scoring(tmp_path, "gpt2", "hellaswag", 0, HELLASWAG)
    out = table.tables(tmp_path)
    scores, logliks = out.rstrip("\n").split("\n\n")
    lines = scores.splitlines()
    assert lines[0] == "| Benchmark | Shots | Metric | Questions | Chance | OpenAI GPT-2 124M |"
    # acc_norm: q0 and q1 right, 0.5 with standard error sqrt(1/3 / 4). acc: q0 and q2 right, the same.
    se = 100 * math.sqrt(1 / 3 / 4)
    assert lines[2] == f"| HellaSwag | 0 | `acc_norm` | 4 | 25.0% | 50.0 ± {se:.1f} |"
    assert lines[3] == f"| HellaSwag | 0 | `acc` | 4 | 25.0% | 50.0 ± {se:.1f} |"
    assert len(lines) == 4, "only the scored row appears"
    # Right answers' log likelihoods -1, -2, -1, -3: mean -1.75, squared deviations sum to 2.75.
    assert logliks.splitlines()[2] == f"| HellaSwag | 0 | -1.750 ± {math.sqrt(2.75 / 3 / 4):.3f} |"


def test_columns_follow_the_protocols_models_and_an_unscored_cell_says_so(table, tmp_path):
    write_scoring(tmp_path, "smollm2-135m", "hellaswag", 0, HELLASWAG)
    write_scoring(tmp_path, "gpt2", "hellaswag", 0, HELLASWAG)
    write_scoring(tmp_path, "gpt2", "lambada_openai", 0, [cloze(0, -2.0, True), cloze(1, -4.0, False)])
    lines = table.tables(tmp_path).split("\n\n")[0].splitlines()
    assert lines[0].endswith("| OpenAI GPT-2 124M | SmolLM2-135M |")
    lambada = [line for line in lines if line.startswith("| LAMBADA")]
    assert lambada[0] == "| LAMBADA | 0 | `acc` | 2 | none | 50.0 ± 50.0 | not scored |"
    # Perplexity is the exponential of minus the mean log likelihood, exp(3).
    assert lambada[1] == f"| LAMBADA | 0 | perplexity | 2 | none | {math.exp(3):.1f} | not scored |"


def test_a_rerun_replaces_the_failed_scoring(table, tmp_path):
    write_scoring(tmp_path, "gpt2", "hellaswag", 0, HELLASWAG)
    rerun = [mc(i, [-1.0, -2.0, -3.0, -4.0], [1, 1, 1, 1], 0, "hellaswag") for i in range(4)]
    write_scoring(tmp_path, "gpt2", "hellaswag", 0, rerun, purpose="rerun")
    assert "| HellaSwag | 0 | `acc` | 4 | 25.0% | 100.0 ± 0.0 |" in table.tables(tmp_path)


def test_a_score_inside_the_chance_interval_is_labeled(table, tmp_path):
    # Two choices, one right of two: the exact interval of 1 in 2 holds 0.5.
    lines = [mc(0, [-1.0, -2.0], [1, 1], 0, "winogrande"), mc(1, [-1.0, -2.0], [1, 1], 1, "winogrande")]
    write_scoring(tmp_path, "gpt2", "winogrande", 0, lines)
    assert "| WinoGrande | 0 | `acc` | 2 | 50.0% | 50.0 ± 50.0, at chance |" in table.tables(tmp_path)


def test_a_changed_sample_or_a_mismatched_file_fails(table, tmp_path):
    write_scoring(tmp_path, "gpt2", "hellaswag", 0, HELLASWAG)
    page = tmp_path / "page.md"
    page.write_text("# Scores\n\n" + table.tables(tmp_path), encoding="utf-8")
    assert table.main(["--check", str(page), "--results-dir", str(tmp_path)]) == 0
    changed = [dict(line) for line in HELLASWAG]
    changed[3] = mc(3, [-1.0, -3.0, -2.0, -4.0], [1, 1, 1, 1], 0, "hellaswag")
    write_scoring(tmp_path, "gpt2", "hellaswag", 0, changed)
    assert table.main(["--check", str(page), "--results-dir", str(tmp_path)]) == 1
    samples = tmp_path / "samples" / "eval-gpt2-hellaswag-0shot-final.jsonl"
    samples.write_text(samples.read_text(encoding="utf-8") + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(table.evalstats.SamplesError):
        table.tables(tmp_path)


def test_the_page_holds_the_tables_recomputed_from_the_committed_scorings(table):
    scorings = sorted((REPO_ROOT / "results").glob("eval-*.json"))
    if not scorings:
        pytest.skip("no scoring is committed yet")
    assert PAGE.exists(), "committed scorings need their page"
    assert table.main(["--check", str(PAGE)]) == 0
