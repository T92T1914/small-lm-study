"""Chapter 6's numbers recomputed from the samples files that `scripts/score.py` writes.

A samples file holds one line per question with the log likelihood of each
choice, the index of the right choice and the length of each choice, so every
figure chapter 6 reports comes from it and not from the harness's summary:

- Accuracy is the share of questions whose right choice has the highest log
  likelihood. Normalized accuracy divides each log likelihood by the length
  of its choice in characters first. A tie goes to the first choice, as
  `numpy.argmax` breaks it in the harness. For a cloze task such as LAMBADA,
  accuracy is the harness's flag that the target was the greedy continuation.
- The continuous metric is the mean log likelihood of the right answer, and
  for a cloze task the perplexity is the exponential of minus that mean.
- The chance level is the mean over questions of one over the number of
  choices. A cloze task has none. Under amendment 6, a WinoGrande `acc` or
  ARC-Challenge `acc_norm` score is labeled at chance when the exact Clopper
  Pearson 95% interval of the accuracy holds the chance level, the ends
  included.
- A score's standard error is the standard error of the mean over questions,
  clustered by subject for MMLU, and a set of fewer than 300 questions also
  gets a Wilson interval, as `slm.stats` computes them.
- Two models are compared on the same questions, matched by task and
  document number and checked by the harness's hash of each document, with
  the paired difference, its standard error, a 95% interval, the correlation
  of the two models' per question scores and a two sided p value.

Each recomputed accuracy is checked against the per question value the
harness logged, so a samples file that the rules above do not reproduce is
refused rather than reported.

H2 is decided here from its comparison, and H3's two tests are run with the
correction chapter 5 fixes. Each comparison carries the shot count and the
two model names, so a comparison at the wrong shot count or in the wrong
direction is refused rather than decided.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from slm import stats

METRICS = ("acc", "acc_norm", "gold_loglik")
# Chapter 6: "clustered by subject for MMLU". Each line of an MMLU samples
# file names its subject task, so the subject is the line's task.
CLUSTERED_TASKS = frozenset({"mmlu_continuation"})
# Chapter 6: "A set with fewer than 300 items uses a Wilson interval for a single score."
WILSON_BELOW = 300
# Amendment 6: the sets labeled at chance, each with the metric of its row in chapter 6's table, and the level of
# the exact interval that decides the label.
CHANCE_LABELED = {"winogrande": "acc", "arc_challenge": "acc_norm"}
CHANCE_INTERVAL_LEVEL = 0.95
# Chapter 4, H2: the lower end of the 95% interval of the paired difference is above minus 1.5 points.
H2_MARGIN = -0.015
H2_LEVEL = 0.95
# Chapter 5, H3: two sided tests at level 0.05 with Holm's correction over the two.
H3_ALPHA = 0.05


class SamplesError(ValueError):
    """A samples file that the rules of chapter 6 cannot score, or two that cannot be paired."""


def read_samples(path: Path, expected_sha256: str | None = None) -> list[dict[str, Any]]:
    """The lines of a samples file, after checking its SHA-256 when one is given."""
    data = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise SamplesError(f"{path} does not have the SHA-256 its results file records")
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def load_scoring(results_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A results file of `scripts/score.py` and its samples, checked against each other.

    The samples file sits in `samples/` beside the results file, its SHA-256
    must be the one the results file records and its line count the recorded
    count.
    """
    results_path = Path(results_path)
    doc = json.loads(results_path.read_text(encoding="utf-8"))
    if doc.get("kind") != "evaluation":
        raise SamplesError(f"{results_path} is not an evaluation results file")
    samples = read_samples(results_path.parent / "samples" / doc["samples_file"], doc["samples_sha256"])
    if len(samples) != doc["samples_count"]:
        raise SamplesError(f"{results_path} records {doc['samples_count']} samples and its file holds {len(samples)}")
    return doc, samples


def _argmax(values: Sequence[float]) -> int:
    """The index of the largest value, the first one on a tie, as `numpy.argmax` gives it."""
    return int(np.argmax(np.asarray(values, dtype=np.float64)))


def _is_choice(sample: dict[str, Any]) -> bool:
    if sample.get("gold") is None:
        if sample.get("choice_chars") is not None:
            raise SamplesError(f"question {sample.get('doc_id')} of {sample.get('task')} has choices and no right one")
        return False
    if not isinstance(sample["gold"], int) or not 0 <= sample["gold"] < len(sample["filtered_resps"]):
        raise SamplesError(f"question {sample.get('doc_id')} of {sample.get('task')} has no valid right choice")
    if len(sample.get("choice_chars") or []) != len(sample["filtered_resps"]):
        raise SamplesError(f"question {sample.get('doc_id')} of {sample.get('task')} has one length per choice missing")
    return True


def question_score(sample: dict[str, Any], metric: str) -> float:
    """One question's score on `acc`, `acc_norm` or `gold_loglik`, checked against the logged value."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, not {metric!r}")
    resps = sample["filtered_resps"]
    if _is_choice(sample):
        lls = [float(r[0]) for r in resps]
        gold = sample["gold"]
        if metric == "gold_loglik":
            return lls[gold]
        if metric == "acc":
            value = float(_argmax(lls) == gold)
        else:
            value = float(_argmax([ll / n for ll, n in zip(lls, sample["choice_chars"])]) == gold)
    else:
        if len(resps) != 1:
            raise SamplesError(f"question {sample.get('doc_id')} of {sample.get('task')} is a cloze with "
                               f"{len(resps)} continuations")
        if metric == "gold_loglik":
            return float(resps[0][0])
        if metric == "acc_norm":
            raise SamplesError(f"{sample.get('task')} is a cloze task and has no normalized accuracy")
        value = float(bool(resps[0][1]))
    if metric in sample and float(sample[metric]) != value:
        raise SamplesError(f"question {sample.get('doc_id')} of {sample.get('task')}: {metric} recomputes to "
                           f"{value} and the harness logged {sample[metric]}")
    return value


def question_scores(samples: Iterable[dict[str, Any]], metric: str) -> np.ndarray:
    return np.array([question_score(s, metric) for s in samples], dtype=np.float64)


def _clusters(samples: Sequence[dict[str, Any]], task: str) -> list[str] | None:
    return [s["task"] for s in samples] if task in CLUSTERED_TASKS else None


def _se(scores: np.ndarray, clusters: list[str] | None) -> float:
    return stats.mean_se(scores) if clusters is None else stats.clustered_se(scores, clusters)


def chance_level(samples: Sequence[dict[str, Any]]) -> float | None:
    """The mean over questions of one over the number of choices, or None for a cloze task."""
    kinds = {_is_choice(s) for s in samples}
    if kinds == {False}:
        return None
    if kinds != {True}:
        raise SamplesError("a samples file mixes multiple choice and cloze questions")
    return float(np.mean([1.0 / len(s["filtered_resps"]) for s in samples]))


def summarize(samples: Sequence[dict[str, Any]], task: str, metric: str) -> dict[str, Any]:
    """One model's row on one benchmark: count, chance, the score with its error and the continuous metric."""
    samples = list(samples)
    if len(samples) < 2:
        raise SamplesError("need at least two questions")
    clusters = _clusters(samples, task)
    scores = question_scores(samples, metric)
    gold = question_scores(samples, "gold_loglik")
    chance = chance_level(samples)
    row: dict[str, Any] = {
        "task": task,
        "metric": metric,
        "questions": len(samples),
        "chance": chance,
        "score": float(scores.mean()),
        "se": _se(scores, clusters),
        "clustered_by_subject": clusters is not None,
        "clusters": len(set(clusters)) if clusters is not None else None,
        "wilson_low": None,
        "wilson_high": None,
        "exact_low": None,
        "exact_high": None,
        "at_chance": None,
        "gold_loglik": float(gold.mean()),
        "gold_loglik_se": _se(gold, clusters),
        "perplexity": None,
    }
    if metric != "gold_loglik" and len(samples) < WILSON_BELOW:
        row["wilson_low"], row["wilson_high"] = stats.wilson_interval(int(scores.sum()), len(samples))
    if chance is None:
        row["perplexity"] = math.exp(-row["gold_loglik"])
    if CHANCE_LABELED.get(task) == metric and chance is not None:
        low, high = stats.clopper_pearson_interval(int(scores.sum()), len(samples), CHANCE_INTERVAL_LEVEL)
        row["exact_low"], row["exact_high"] = low, high
        row["at_chance"] = low <= chance <= high
    return row


def _key(sample: dict[str, Any]) -> tuple[str, int]:
    return sample["task"], int(sample["doc_id"])


def pair(samples_a: Sequence[dict[str, Any]], samples_b: Sequence[dict[str, Any]]
         ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The two models' samples in one order, matched by task and document number.

    Both files must hold the same questions, each once, with the same
    document hash and the same right choice, or the pairing is refused.
    """
    by_a: dict[tuple[str, int], dict[str, Any]] = {}
    by_b: dict[tuple[str, int], dict[str, Any]] = {}
    for samples, index in ((samples_a, by_a), (samples_b, by_b)):
        for s in samples:
            if _key(s) in index:
                raise SamplesError(f"question {_key(s)} appears twice in one samples file")
            index[_key(s)] = s
    if by_a.keys() != by_b.keys():
        only_a, only_b = len(by_a.keys() - by_b.keys()), len(by_b.keys() - by_a.keys())
        raise SamplesError(f"the two files hold different questions: {only_a} only in the first, "
                           f"{only_b} only in the second")
    keys = sorted(by_a)
    for k in keys:
        a, b = by_a[k], by_b[k]
        if not a.get("doc_hash") or a.get("doc_hash") != b.get("doc_hash"):
            raise SamplesError(f"question {k} has a missing or different document hash in the two files")
        if a.get("gold") != b.get("gold"):
            raise SamplesError(f"question {k} has different right choices in the two files")
    return [by_a[k] for k in keys], [by_b[k] for k in keys]


def compare(samples_a: Sequence[dict[str, Any]], samples_b: Sequence[dict[str, Any]], task: str, metric: str, *,
            shots: int, model_a: str, model_b: str, level: float = 0.95) -> dict[str, Any]:
    """Model A minus model B on the same questions, with chapter 6's paired statistics."""
    a, b = pair(samples_a, samples_b)
    clusters = _clusters(a, task)
    d = stats.paired_difference(question_scores(a, metric), question_scores(b, metric), clusters, level)
    return {
        "task": task,
        "metric": metric,
        "shots": shots,
        "model_a": model_a,
        "model_b": model_b,
        "questions": d.n,
        "score_a": d.mean_a,
        "score_b": d.mean_b,
        "difference": d.difference,
        "se": d.se,
        "level": level,
        "low": d.low,
        "high": d.high,
        "correlation": d.correlation,
        "p_two_sided": stats.two_sided_p(d.difference, d.se),
        "clustered_by_subject": clusters is not None,
    }


def decide_h2(comparison: dict[str, Any], this_model: str) -> dict[str, Any]:
    """H2 from the comparison of this model minus GPT-2 on HellaSwag `acc_norm` at 0 shot."""
    key = (comparison["task"], comparison["metric"], comparison["shots"], comparison["level"])
    if key != ("hellaswag", "acc_norm", 0, H2_LEVEL):
        raise ValueError("H2 is decided on hellaswag acc_norm at 0 shot with a 95% interval")
    if (comparison["model_a"], comparison["model_b"]) != (this_model, "gpt2"):
        raise ValueError(f"H2 compares {this_model} minus gpt2, not {comparison['model_a']} minus "
                         f"{comparison['model_b']}")
    return {"hypothesis": "H2", "margin": H2_MARGIN, "low": comparison["low"],
            "supported": comparison["low"] > H2_MARGIN}


def decide_h3(arc_easy: dict[str, Any], mmlu: dict[str, Any], *, edu_model: str, fineweb_model: str
              ) -> dict[str, Any]:
    """H3's two tests, from the comparisons of FineWeb-Edu minus FineWeb on its two primary metrics.

    Each two sided test rejects at level 0.05 under Holm's correction over
    the two, and a metric favors FineWeb-Edu only when its test rejects and
    the difference is above zero. The protocol states the result per metric,
    so no single verdict over the two is returned.
    """
    for comp in (arc_easy, mmlu):
        if comp["shots"] != 0 or (comp["model_a"], comp["model_b"]) != (edu_model, fineweb_model):
            raise ValueError(f"H3 compares {edu_model} minus {fineweb_model} at 0 shot, not "
                             f"{comp['model_a']} minus {comp['model_b']} at {comp['shots']} shots")
    if (arc_easy["task"], arc_easy["metric"]) != ("arc_easy", "acc_norm"):
        raise ValueError("the first comparison of H3 is arc_easy acc_norm")
    if (mmlu["task"], mmlu["metric"]) != ("mmlu_continuation", "acc"):
        raise ValueError("the second comparison of H3 is mmlu_continuation acc")
    p = [arc_easy["p_two_sided"], mmlu["p_two_sided"]]
    rejected = stats.holm(p, H3_ALPHA)
    adjusted = stats.holm_adjusted(p)
    rows = []
    for comp, rej, adj in zip((arc_easy, mmlu), rejected, adjusted):
        rows.append({"task": comp["task"], "metric": comp["metric"], "difference": comp["difference"],
                     "p_two_sided": comp["p_two_sided"], "p_holm": adj, "rejected": rej,
                     "favors_fineweb_edu": rej and comp["difference"] > 0})
    return {"hypothesis": "H3", "alpha": H3_ALPHA, "metrics": rows}
