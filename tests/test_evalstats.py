"""Chapter 6's numbers from samples files, checked against hand calculations."""

import copy
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path

import pytest

from slm import evalstats, stats
from slm.evalstats import SamplesError

ROOT = Path(__file__).resolve().parents[1]


def mc(doc_id, lls, chars, gold, task="hellaswag", **logged):
    """A multiple choice line shaped like the ones scripts/score.py writes."""
    return {"task": task, "doc_id": doc_id, "doc_hash": f"h{task}{doc_id}", "gold": gold, "choice_chars": chars,
            "filtered_resps": [[ll, False] for ll in lls], **logged}


def cloze(doc_id, ll, greedy, task="lambada_openai"):
    return {"task": task, "doc_id": doc_id, "doc_hash": f"h{doc_id}", "gold": None, "choice_chars": None,
            "filtered_resps": [[ll, greedy]], "acc": float(greedy), "perplexity": ll}


# Four questions worked by hand.
# q0: the right choice has the highest log likelihood, raw and per character.
# q1: choice 1 wins raw, and per character (-0.25 against -2) too.
# q2: choice 0 wins raw (-4 against -6), choice 1 wins per character (-1 against -2).
# q3: a tie between choices 0 and 1 goes to choice 0, raw and per character.
HAND = [
    mc(0, [-1.0, -2.0, -3.0, -4.0], [1, 1, 1, 1], 0, acc=1.0, acc_norm=1.0),
    mc(1, [-2.0, -1.0, -3.0, -4.0], [1, 4, 1, 1], 0, acc=0.0, acc_norm=0.0),
    mc(2, [-4.0, -6.0], [2, 6], 1, acc=0.0, acc_norm=1.0),
    mc(3, [-1.0, -1.0, -5.0], [3, 3, 3], 1, acc=0.0, acc_norm=0.0),
]


def test_a_hand_worked_set_recomputes_every_figure_of_its_row():
    acc = evalstats.summarize(HAND, "hellaswag", "acc")
    assert acc["questions"] == 4
    assert acc["score"] == 0.25
    # Scores 1, 0, 0, 0: deviations squared sum to 0.75, over n - 1 = 3, over n = 4.
    assert acc["se"] == pytest.approx(math.sqrt(0.75 / 3 / 4))
    # One over the number of choices: 1/4, 1/4, 1/2 and 1/3.
    assert acc["chance"] == pytest.approx((0.25 + 0.25 + 0.5 + 1 / 3) / 4)
    # Right answers' log likelihoods -1, -2, -6, -1: mean -2.5, squared deviations sum to 17.
    assert acc["gold_loglik"] == -2.5
    assert acc["gold_loglik_se"] == pytest.approx(math.sqrt(17 / 3 / 4))
    assert acc["clustered_by_subject"] is False and acc["clusters"] is None
    assert acc["perplexity"] is None
    norm = evalstats.summarize(HAND, "hellaswag", "acc_norm")
    assert norm["score"] == 0.5
    assert norm["se"] == pytest.approx(math.sqrt(1 / 12))


def test_a_set_under_300_questions_gets_a_wilson_interval_and_a_larger_one_does_not():
    small = evalstats.summarize(HAND, "hellaswag", "acc")
    assert (small["wilson_low"], small["wilson_high"]) == stats.wilson_interval(1, 4)
    rows = [mc(i, [-1.0, -2.0], [1, 1], i % 2) for i in range(300)]
    big = evalstats.summarize(rows, "hellaswag", "acc")
    assert big["score"] == 0.5
    assert big["wilson_low"] is None and big["wilson_high"] is None
    under = evalstats.summarize(rows[:299], "hellaswag", "acc")
    assert under["wilson_low"] is not None


def test_a_recomputed_accuracy_that_differs_from_the_logged_one_is_refused():
    bad = copy.deepcopy(HAND)
    bad[2]["acc"] = 1.0
    with pytest.raises(SamplesError, match="acc recomputes to 0.0 and the harness logged 1.0"):
        evalstats.summarize(bad, "hellaswag", "acc")
    bad = copy.deepcopy(HAND)
    bad[3]["acc_norm"] = 1.0
    with pytest.raises(SamplesError, match="acc_norm recomputes"):
        evalstats.summarize(bad, "hellaswag", "acc_norm")


def test_a_cloze_task_reads_the_greedy_flag_and_gives_its_perplexity():
    rows = [cloze(0, -1.0, True), cloze(1, -3.0, False)]
    row = evalstats.summarize(rows, "lambada_openai", "acc")
    assert row["score"] == 0.5
    assert row["chance"] is None
    assert row["gold_loglik"] == -2.0
    assert row["perplexity"] == pytest.approx(math.exp(2.0))
    with pytest.raises(SamplesError, match="no normalized accuracy"):
        evalstats.summarize(rows, "lambada_openai", "acc_norm")


def test_mmlu_is_clustered_by_subject_and_other_tasks_are_not():
    rows = [mc(0, [-1.0, -2.0], [1, 1], 0, task="mmlu_a"), mc(1, [-1.0, -2.0], [1, 1], 0, task="mmlu_a"),
            mc(0, [-1.0, -2.0], [1, 1], 1, task="mmlu_b"), mc(1, [-1.0, -2.0], [1, 1], 1, task="mmlu_b")]
    row = evalstats.summarize(rows, "mmlu_continuation", "acc")
    # Scores 1, 1, 0, 0 in two subjects. Unclustered variance 1/12. Each
    # subject's deviations are 0.5 and 0.5 (or -0.5 twice), so the cross
    # products of distinct pairs add 2 * 0.25 per subject, 1 in all, over n^2 = 16.
    assert row["se"] == pytest.approx(math.sqrt(1 / 12 + 1 / 16))
    assert row["clustered_by_subject"] is True and row["clusters"] == 2
    flat = evalstats.summarize(rows, "arc_easy", "acc")
    assert flat["se"] == pytest.approx(math.sqrt(1 / 12))
    assert flat["clustered_by_subject"] is False


def test_two_models_pair_by_question_whatever_their_order():
    # Model B gets only question 2 right, so the differences are 1, 0, -1, 0.
    b = [mc(0, [-2.0, -1.0, -3.0, -4.0], [1, 1, 1, 1], 0),
         mc(1, [-2.0, -1.0, -3.0, -4.0], [1, 4, 1, 1], 0),
         mc(2, [-6.0, -4.0], [2, 6], 1),
         mc(3, [-1.0, -1.0, -5.0], [3, 3, 3], 1)]
    shuffled = b[:]
    random.Random(7).shuffle(shuffled)
    got = evalstats.compare(HAND, shuffled, "hellaswag", "acc")
    assert got["questions"] == 4
    assert (got["score_a"], got["score_b"], got["difference"]) == (0.25, 0.25, 0.0)
    # Differences 1, 0, -1, 0: squared deviations sum to 2, over 3, over 4.
    assert got["se"] == pytest.approx(math.sqrt(2 / 3 / 4))
    assert got["low"] == pytest.approx(-stats.Z95 * got["se"]) and got["high"] == pytest.approx(stats.Z95 * got["se"])
    # Scores 1, 0, 0, 0 and 0, 0, 1, 0: covariance sum -0.25, each sum of squares 0.75.
    assert got["correlation"] == pytest.approx(-1 / 3)
    assert got["p_two_sided"] == 1.0
    assert got == evalstats.compare(HAND, b, "hellaswag", "acc")


@pytest.mark.parametrize("change, message", [
    (lambda b: b.pop(), "different questions: 1 only in the first, 0 only in the second"),
    (lambda b: b.append(copy.deepcopy(b[0])), "appears twice"),
    (lambda b: b[1].update(doc_hash="other"), "different document hashes"),
    (lambda b: b[1].update(gold=1), "different right choices"),
])
def test_two_files_that_do_not_hold_the_same_questions_are_not_paired(change, message):
    b = copy.deepcopy(HAND)
    change(b)
    with pytest.raises(SamplesError, match=message):
        evalstats.compare(HAND, b, "hellaswag", "acc")


def h2_comparison(low):
    return {"task": "hellaswag", "metric": "acc_norm", "level": 0.95, "low": low}


def test_h2_needs_the_lower_end_strictly_above_minus_one_and_a_half_points():
    assert evalstats.decide_h2(h2_comparison(-0.0149))["supported"] is True
    assert evalstats.decide_h2(h2_comparison(-0.015))["supported"] is False
    assert evalstats.decide_h2(h2_comparison(-0.02))["supported"] is False
    with pytest.raises(ValueError, match="H2 is decided on hellaswag acc_norm"):
        evalstats.decide_h2({**h2_comparison(0.0), "metric": "acc"})


def test_h3_applies_holm_over_its_two_metrics_and_needs_the_sign_to_favor_fineweb_edu():
    def comp(task, metric, diff, p):
        return {"task": task, "metric": metric, "difference": diff, "p_two_sided": p}

    both = evalstats.decide_h3(comp("arc_easy", "acc_norm", 0.03, 0.03), comp("mmlu_continuation", "acc", 0.01, 0.02))
    # Holm: 0.02 is at most 0.05 / 2, then 0.03 is at most 0.05 / 1.
    assert [m["rejected"] for m in both["metrics"]] == [True, True]
    assert [m["p_holm"] for m in both["metrics"]] == pytest.approx([0.04, 0.04])
    assert [m["favors_fineweb_edu"] for m in both["metrics"]] == [True, True]
    # The smallest p value, 0.03, is above 0.025, so neither test rejects.
    none = evalstats.decide_h3(comp("arc_easy", "acc_norm", 0.03, 0.04), comp("mmlu_continuation", "acc", 0.01, 0.03))
    assert [m["rejected"] for m in none["metrics"]] == [False, False]
    # A rejected test with FineWeb ahead does not support H3.
    against = evalstats.decide_h3(comp("arc_easy", "acc_norm", -0.03, 0.001),
                                  comp("mmlu_continuation", "acc", 0.01, 0.5))
    assert [m["rejected"] for m in against["metrics"]] == [True, False]
    assert [m["favors_fineweb_edu"] for m in against["metrics"]] == [False, False]
    with pytest.raises(ValueError, match="first comparison of H3"):
        evalstats.decide_h3(comp("piqa", "acc_norm", 0, 1), comp("mmlu_continuation", "acc", 0, 1))


def test_the_thresholds_are_the_ones_the_protocol_states():
    text = (ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
    assert "the lower end of the 95% interval of the paired difference (this model minus GPT-2) is above minus 1.5 points" in text
    assert "Each is a two sided test of the paired difference at level 0.05 with Holm's correction over the two" in text
    assert "A set with fewer than 300 items uses a Wilson interval for a single score" in text
    assert "clustered by subject for MMLU" in text
    assert (evalstats.H2_MARGIN, evalstats.H2_LEVEL, evalstats.H3_ALPHA, evalstats.WILSON_BELOW) == (-0.015, 0.95, 0.05, 300)


def write_scoring(folder, model, samples, task="hellaswag"):
    """A results file and samples file in the layout scripts/score.py writes."""
    text = "".join(json.dumps(s, sort_keys=True) + "\n" for s in samples)
    name = f"eval-{model}-{task}-0shot-final"
    (folder / "samples").mkdir(parents=True, exist_ok=True)
    (folder / "samples" / f"{name}.jsonl").write_text(text, encoding="utf-8", newline="\n")
    doc = {"kind": "evaluation", "model": {"name": model}, "task": task, "shots": 0, "samples_file": f"{name}.jsonl",
           "samples_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "samples_count": len(samples)}
    path = folder / f"{name}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_a_scoring_loads_only_with_the_samples_its_results_file_records(tmp_path):
    path = write_scoring(tmp_path, "a", HAND)
    doc, samples = evalstats.load_scoring(path)
    assert samples == HAND
    sample_file = tmp_path / "samples" / doc["samples_file"]
    sample_file.write_text(sample_file.read_text(encoding="utf-8").replace("-6.0", "-5.0"), encoding="utf-8")
    with pytest.raises(SamplesError, match="SHA-256"):
        evalstats.load_scoring(path)


def test_the_script_prints_a_row_and_a_comparison_from_the_samples(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("eval_stats", ROOT / "scripts" / "eval_stats.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    a = write_scoring(tmp_path, "a", HAND)
    assert script.protocol_metrics("hellaswag") == ["acc_norm", "acc", "gold_loglik"]
    assert script.protocol_metrics("lambada_openai") == ["acc", "gold_loglik"]
    assert script.main([str(a)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [(r["metric"], r["score"]) for r in out["rows"]] == [("acc_norm", 0.5), ("acc", 0.25), ("gold_loglik", -2.5)]
    b = write_scoring(tmp_path, "b", [dict(s) for s in HAND])
    assert script.main([str(a), "--against", str(b)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["against"] == "b" and all(c["difference"] == 0 for c in out["comparisons"])
    other = write_scoring(tmp_path, "c", HAND, task="piqa")
    assert script.main([str(a), "--against", str(other)]) == 2
