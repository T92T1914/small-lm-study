"""The fast parts of the 13 gram scan agree with the plain definitions, and the scan script finds a planted overlap."""

import importlib.util
import json
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from slm.contamination import (
    ITEM_TEXT,
    OverlapIndex,
    matched_grams,
    ngrams,
    scan,
    shard_documents,
    shard_part_documents,
    words,
)
from slm.data.shards import EOT, write_shard

REPO_ROOT = Path(__file__).resolve().parents[1]


def reference_words(text: str) -> list[str]:
    """GPT-3's word, as the scan defined it before the fast version: strip P and S inside each word."""
    out = []
    for w in text.lower().split():
        w = "".join(c for c in w if unicodedata.category(c)[0] not in "PS")
        if w:
            out.append(w)
    return out


def test_fast_words_equal_the_per_character_definition():
    rng = random.Random(0)
    # Letters, digits, every kind of space, punctuation, symbols and marks from
    # several scripts, with case pairs whose lowercase changes length.
    alphabet = ("abcXYZ019 \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0\u1680\u2000\u2028\u2029\u3000"
                ".,;:!?'\"-_()[]{}<>@#$%^&*+=|\\/~`\u2014\u2013\u2026\u00ab\u00bb\u00a9\u00ae\u20ac\u00b0"
                "\u0130\u00df\u03a3\u0301\u0915\u093f\u4e2d\u6587\U0001f600\U0001d400")
    for _ in range(2000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert words(text) == reference_words(text), repr(text)


def test_run_filtered_matching_equals_looking_up_every_gram():
    rng = random.Random(1)
    vocab = [f"w{i}" for i in range(12)]
    items = [" ".join(rng.choice(vocab) for _ in range(rng.randint(10, 30))) for _ in range(40)]
    index = OverlapIndex(n=5)
    index.add_set("s", items)
    docs = [" ".join(rng.choice(vocab + ["x", "y"]) for _ in range(rng.randint(0, 60))) for _ in range(300)]
    brute = {g for d in docs for g in ngrams(words(d), 5) if g in index.grams}
    assert brute, "the fixture should produce some matches"
    assert matched_grams(docs, index.grams, index.vocabulary, 5) == brute


def _shards(tmp_path, streams):
    paths = []
    for k, tokens in enumerate(streams):
        path = tmp_path / f"x_train_{k:06d}.bin"
        write_shard(path, np.array(tokens, dtype=np.int64))
        paths.append(path)
    return paths


@pytest.mark.parametrize("streams", [
    [[EOT, 1, 2, EOT, 3], [4, 5, EOT, 6], [EOT, 7, EOT, 8, 9]],  # one document crosses a shard edge
    [[1, 2, EOT, 3, 4], [EOT, 5], [6, EOT, 7]],                  # the first shard opens inside a document
    [[EOT, 1, 2, EOT], [3, 4, EOT, 5], [EOT]],                    # a shard ends on the end of text token
    [[EOT, 1], [EOT, 2], [EOT, 3]],                               # no document crosses an edge
])
def test_shard_parts_together_equal_the_serial_reading(tmp_path, streams):
    paths = _shards(tmp_path, streams)
    parts = [d for i in range(len(paths)) for d in shard_part_documents(paths, i)]
    assert parts == list(shard_documents(paths))


def test_a_document_over_three_shards_is_refused(tmp_path):
    paths = _shards(tmp_path, [[EOT, 1], [2, 3], [4, EOT, 5]])
    with pytest.raises(ValueError, match="spans three shards"):
        list(shard_part_documents(paths, 0))


def test_every_pinned_set_has_an_item_text():
    record = json.loads((REPO_ROOT / "data" / "hashes" / "eval-sets.json").read_text(encoding="utf-8"))
    assert set(record) == set(ITEM_TEXT)


ROWS = {
    "hellaswag": {"ctx": "A man sits on a roof. he", "endings": ["is ripping tiles off.", "starts pulling up roofing."],
                  "label": "1"},
    "lambada_openai": {"text": "a passage that ends in a word"},
    "piqa": {"goal": "How do I dry a towel?", "sol1": "Freeze it.", "sol2": "Hang it.", "label": 1},
    "arc_easy": {"question": "Which is a gas?", "choices": {"text": ["Rock", "Air"], "label": ["A", "B"]}, "answerKey": "B"},
    "arc_challenge": {"question": "Which is a gas?", "choices": {"text": ["Rock", "Air"], "label": ["1", "2"]},
                      "answerKey": "2"},
    "sciq": {"support": "Gases expand.", "question": "What expands?", "distractor1": "rock",
             "distractor2": "ice", "distractor3": "wood", "correct_answer": "gas"},
    "mmlu": {"question": "Two and two make", "choices": ["three", "four"], "answer": 1},
    "winogrande": {"sentence": "Sarah beat Maria so _ won.", "option1": "Sarah", "option2": "Maria"},
    "gsm8k_test": {"question": "How many?", "answer": "Two.\n#### 2"},
    "gsm8k_train": {"question": "How many?", "answer": "Three.\n#### 3"},
}


# The first line of each item's text: the question with its correct answer right after it.
FIRST_LINE = {
    "hellaswag": "A man sits on a roof. he starts pulling up roofing.",
    "lambada_openai": "a passage that ends in a word",
    "piqa": "How do I dry a towel? Hang it.",
    "arc_easy": "Which is a gas? Air",
    "arc_challenge": "Which is a gas? Air",
    "sciq": "Gases expand.",
    "mmlu": "Two and two make four",
    "winogrande": "Sarah beat Maria so Sarah won.",
    "gsm8k_test": "How many?",
    "gsm8k_train": "How many?",
}


@pytest.mark.parametrize("name", sorted(ROWS))
def test_item_text_puts_the_answer_after_the_question_and_keeps_every_choice(name):
    row = ROWS[name]
    text = ITEM_TEXT[name](row)
    assert text.split("\n")[0] == FIRST_LINE[name]
    pieces = []
    for key, value in row.items():
        if key in ("label", "answer", "answerKey") and not name.startswith("gsm8k"):
            continue
        if isinstance(value, dict):
            value = value["text"]
        pieces += value if isinstance(value, list) else [value]
    if name == "winogrande":
        pieces = ["Sarah beat Maria so Sarah won.", "Sarah beat Maria so Maria won."]
    for piece in pieces:
        assert str(piece) in text
    assert ITEM_TEXT["sciq"](ROWS["sciq"]).split("\n")[1] == "What expands? gas"


def _load_script(monkeypatch):
    spec = importlib.util.spec_from_file_location("scan_contamination", REPO_ROOT / "scripts" / "scan_contamination.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "scan_contamination", mod)
    spec.loader.exec_module(mod)
    return mod


PLANTED = ("the quick brown fox jumps over the lazy dog near the old stone bridge at dawn "
           "while the river runs cold")


def test_the_script_finds_a_planted_item_and_resumes_from_part_files(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import tiktoken

    from slm.contamination import sha256_file

    mod = _load_script(monkeypatch)
    enc = tiktoken.get_encoding("gpt2")
    data, hashes, results = tmp_path / "data", tmp_path / "hashes", tmp_path / "results"
    hashes.mkdir()

    # Every pinned set, two items each, with the planted passage as LAMBADA item 1
    # and as the second GSM8K training question.
    record = {}
    for name, row in ROWS.items():
        rows = [row, dict(row)]
        if name == "lambada_openai":
            rows[1] = {"text": PLANTED}
        if name == "gsm8k_train":
            rows[1] = {"question": PLANTED, "answer": "#### 1"}
        path = data / "eval-sets" / name / "0000.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
        record[name] = {"rows": 2, "files": [{"path": f"default/x/{path.name}", "bytes": path.stat().st_size,
                                              "sha256": sha256_file(path)}]}
    (hashes / "eval-sets.json").write_text(json.dumps(record), encoding="utf-8")

    # FineWeb holds the planted passage split across its two shards. FineWeb-Edu holds none of it.
    half = len(PLANTED) // 2
    first, second = enc.encode_ordinary("Notes. " + PLANTED[:half]), enc.encode_ordinary(PLANTED[half:])
    streams = {"fineweb": [[EOT] + enc.encode_ordinary("a page about tides") + [EOT] + first,
                           second + [EOT] + enc.encode_ordinary("another page")],
               "fineweb-edu": [[EOT] + enc.encode_ordinary("a lesson about cells")]}
    for corpus, shards in streams.items():
        lines = [f"# {corpus} fixture"]
        for k, tokens in enumerate(shards):
            path = data / corpus / f"x_train_{k + 1:06d}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_shard(path, np.array(tokens, dtype=np.int64))
            lines.append(f"{sha256_file(path)}  {path.name}")
        (hashes / f"{corpus}.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(mod, "HASHES", hashes)
    monkeypatch.setattr(mod, "RESULTS_DIR", results)
    monkeypatch.setattr(mod, "git_revision", lambda: ("a" * 40, False))
    lock = tmp_path / "heavy.lock"

    # A budget of zero starts no shard, takes and frees the lock and reports what is left.
    assert mod.main(["--data-dir", str(data), "--workers", "1", "--budget-minutes", "0", "--lock-file", str(lock)]) == 3
    assert [line.split()[0] for line in lock.read_text(encoding="utf-8").splitlines()] == ["busy", "free"]

    # A shard whose bytes differ from the recorded hash is refused.
    bad = data / "fineweb-edu" / "x_train_000001.bin"
    original = bad.read_bytes()
    bad.write_bytes(original[:-2] + b"\x01\x00")
    with pytest.raises(RuntimeError, match="does not match its recorded hash"):
        mod.main(["--data-dir", str(data), "--workers", "1"])
    bad.write_bytes(original)

    assert mod.main(["--data-dir", str(data), "--workers", "2"]) == 0
    doc = json.loads(next(results.glob("contamination-*.json")).read_text(encoding="utf-8"))
    fineweb = doc["corpora"]["fineweb"]["sets"]
    assert fineweb["lambada_openai"]["overlapping_items"] == [1]
    assert fineweb["lambada_openai"]["flagged"] is True
    assert fineweb["gsm8k_test"]["overlapping"] == 0
    assert "gsm8k_train" not in fineweb
    assert all(s["overlapping"] == 0 for s in doc["corpora"]["fineweb-edu"]["sets"].values())
    assert doc["corpora"]["gsm8k_train"]["sets"]["lambada_openai"]["overlapping_items"] == [1]
    assert doc["corpora"]["fineweb"]["documents"] == 3

    # A second run refuses to overwrite the results. Part files count only at their own revision and index.
    with pytest.raises(SystemExit, match="never overwritten"):
        mod.main(["--data-dir", str(data)])
    work = data / "contamination-work"
    paths = sorted((data / "fineweb").glob("*.bin"))
    items = mod.load_eval_items(data / "eval-sets")
    fingerprint = mod.index_sha256(items)
    assert mod.pending_shards(work, "fineweb", paths, "a" * 40, fingerprint) == []
    assert mod.pending_shards(work, "fineweb", paths, "b" * 40, fingerprint) == [0, 1]
    assert mod.pending_shards(work, "fineweb", paths, "a" * 40, "0" * 64) == [0, 1]


def test_a_changed_eval_file_is_refused(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    mod = _load_script(monkeypatch)
    path = tmp_path / "eval-sets" / "piqa" / "0000.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([ROWS["piqa"]]), path)
    record = tmp_path / "eval-sets.json"
    record.write_text(json.dumps({"piqa": {"rows": 1, "files": [
        {"path": "default/validation/0000.parquet", "bytes": path.stat().st_size, "sha256": "0" * 64}]}}),
        encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match the hash"):
        mod.load_eval_items(tmp_path / "eval-sets", record)


def test_a_shard_is_scanned_only_when_it_and_the_next_one_match_their_hashes(tmp_path, monkeypatch):
    from slm import contamination
    from slm.contamination import scan_shard, sha256_file

    paths = _shards(tmp_path, [[EOT, 1, 2], [3, EOT, 4]])
    good = [sha256_file(p) for p in paths]
    monkeypatch.setattr(contamination, "_GRAMS", set())  # as init_worker sets it, without lowering this process's priority
    monkeypatch.setattr(contamination, "_VOCABULARY", set())
    assert scan_shard([str(p) for p in paths], 0, good)["documents"] == 1
    with pytest.raises(RuntimeError, match="x_train_000001.bin does not match"):
        scan_shard([str(p) for p in paths], 0, [good[0], "0" * 64])
    assert scan_shard([str(p) for p in paths], 1, [good[0], good[1]])["documents"] == 1


def test_a_busy_lock_refuses_the_scan_before_any_work(tmp_path, monkeypatch):
    from datetime import datetime

    mod = _load_script(monkeypatch)
    monkeypatch.setattr(mod, "git_revision", lambda: ("a" * 40, False))
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(mod, "load_eval_items", lambda *a: pytest.fail("loaded the eval sets while the lock was busy"))
    monkeypatch.setattr(mod, "environment_record", lambda **k: pytest.fail("probed the card while the lock was busy"))
    lock = tmp_path / "heavy.lock"
    lock.write_text(f"busy other {datetime.now():%Y-%m-%d %H:%M} CST a timing run\n", encoding="utf-8")
    assert mod.main(["--data-dir", str(tmp_path), "--lock-file", str(lock)]) == 4
    assert lock.read_text(encoding="utf-8").count("\n") == 1
