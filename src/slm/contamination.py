"""Word 13 gram overlap between training documents and evaluation items.

Text is split on whitespace and lowercased, and punctuation and symbols
(Unicode categories P and S) are deleted from each word, after GPT-3's
definition of a gram as a lowercase, whitespace delimited word with no
punctuation (Brown and colleagues 2020, appendix C). An evaluation item
overlaps when any of its 13 grams occurs in any training document. As
PROTOCOL.md fixes, items shorter than 13 words cannot overlap under this
rule, and the report counts them.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

N = 13

# Set in each worker process by init_worker.
_GRAMS: set[str] = set()
_VOCABULARY: set[str] = set()


@lru_cache(maxsize=1)
def _deletions() -> dict[int, None]:
    """Every code point in Unicode categories P and S, mapped to None for str.translate."""
    return {cp: None for cp in range(sys.maxunicode + 1) if unicodedata.category(chr(cp))[0] in "PS"}


def words(text: str) -> list[str]:
    """Split on whitespace, lowercase, and delete every punctuation and symbol character.

    GPT-3 defined a gram as "a lowercase, whitespace delimited word with no
    punctuation", so punctuation is removed inside a word, not treated as a
    break, and a word made only of punctuation disappears. No whitespace
    character is in category P or S, so deleting them before the split gives
    the same words as deleting them inside each word after it, at the speed
    of str.translate.
    """
    return text.lower().translate(_deletions()).split()


def ngrams(ws: list[str], n: int = N) -> Iterable[str]:
    return (" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1))


@dataclass
class OverlapIndex:
    """Every 13 gram of every evaluation item, mapped to the items that hold it."""

    n: int = N
    grams: dict[str, set[tuple[str, int]]] = field(default_factory=lambda: defaultdict(set))
    sizes: dict[str, int] = field(default_factory=dict)
    short: dict[str, int] = field(default_factory=dict)
    vocabulary: set[str] = field(default_factory=set)

    def add_set(self, name: str, items: list[str]) -> None:
        if name in self.sizes:
            raise ValueError(f"set {name!r} is already in the index")
        self.sizes[name] = len(items)
        self.short[name] = 0
        for i, item in enumerate(items):
            ws = words(item)
            if len(ws) < self.n:
                self.short[name] += 1
                continue
            self.vocabulary.update(ws)
            for g in ngrams(ws, self.n):
                self.grams[g].add((name, i))

    def items_of(self, grams: Iterable[str]) -> set[tuple[str, int]]:
        hits: set[tuple[str, int]] = set()
        for g in grams:
            hits |= self.grams.get(g, set())
        return hits


def matched_grams(documents: Iterable[str], grams: dict[str, Any] | set[str], vocabulary: set[str],
                  n: int = N) -> set[str]:
    """Every gram of `grams` that occurs in any document.

    A gram can match only where n words in a row all belong to the
    evaluation items' vocabulary, so a gram is built and looked up only at
    the end of such a run. The answer is the same as looking up every gram.
    """
    found: set[str] = set()
    for doc in documents:
        ws = words(doc)
        run = 0
        for j, w in enumerate(ws):
            if w in vocabulary:
                run += 1
                if run >= n:
                    g = " ".join(ws[j - n + 1:j + 1])
                    if g in grams:
                        found.add(g)
            else:
                run = 0
    return found


def scan(documents: Iterable[str], index: OverlapIndex) -> set[tuple[str, int]]:
    """Return the (set, item) pairs that share a 13 gram with any document."""
    return index.items_of(matched_grams(documents, index.grams, index.vocabulary, index.n))


def shard_documents(paths: Iterable[Path]) -> Iterator[str]:
    """Decode every document of the given token shards, in order, back to text.

    A shard can end inside a document that the next shard continues. The
    piece at the end of each shard is held back and joined to the start of
    the next shard when that shard does not open with the end of text token.
    """
    import numpy as np
    import tiktoken

    from slm.data.shards import EOT, documents, load_tokens

    enc = tiktoken.get_encoding("gpt2")
    held: list[int] | None = None
    for path in paths:
        tokens = load_tokens(Path(path))
        docs = list(documents(tokens))
        if held is not None:
            if tokens.size and tokens[0] != EOT:
                docs[0] = np.concatenate([np.asarray(held, dtype=np.int64), docs[0]])
            else:
                yield enc.decode(held)
        held = docs.pop().tolist() if docs else held
        for doc in docs:
            yield enc.decode(doc.tolist())
    if held is not None:
        yield enc.decode(held)


def shard_part_documents(paths: list[Path], i: int) -> Iterator[str]:
    """The documents that shard i owns, decoded, so shards can be scanned one at a time in any order.

    Shard i owns every document that starts inside it. When shard i does not
    open with the end of text token, its first piece belongs to the last
    document of shard i-1, which reads it from here. Over all i the result
    is the same as shard_documents over all paths.
    """
    import numpy as np
    import tiktoken

    from slm.data.shards import EOT, documents, load_tokens

    enc = tiktoken.get_encoding("gpt2")
    tokens = load_tokens(Path(paths[i]))
    docs = list(documents(tokens))
    if i > 0 and tokens.size and tokens[0] != EOT:
        docs.pop(0)
    if i + 1 < len(paths) and docs:
        following = load_tokens(Path(paths[i + 1]))
        if following.size and following[0] != EOT:
            ends = np.flatnonzero(following == EOT)
            if ends.size == 0:
                raise ValueError(f"{paths[i + 1]} holds no document start, so a document spans three shards")
            docs[-1] = np.concatenate([np.asarray(docs[-1], dtype=np.int64),
                                       np.asarray(following[:ends[0]], dtype=np.int64)])
    for doc in docs:
        yield enc.decode(doc.tolist())


def _join(*fields: Any) -> str:
    parts: list[str] = []
    for f in fields:
        if isinstance(f, (list, tuple)):
            parts.extend(str(x) for x in f)
        else:
            parts.append(str(f))
    return "\n".join(parts)


def _answer_first(lead: str, choices: list[str], answer: int | None) -> str:
    """The lead followed by its correct choice on the same line, then the other choices.

    A page that copies an item usually writes the question and its answer
    together, so the grams that run from one into the other are kept.
    """
    if answer is None or not 0 <= answer < len(choices):
        return _join(lead, choices)
    rest = [c for k, c in enumerate(choices) if k != answer]
    return _join(f"{lead} {choices[answer]}", rest)


def _index(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _arc(r: dict[str, Any]) -> str:
    labels = list(r["choices"]["label"])
    answer = labels.index(r["answerKey"]) if r["answerKey"] in labels else None
    return _answer_first(r["question"], list(r["choices"]["text"]), answer)


# The text of one evaluation item: every field a scorer shows the model or
# scores, joined by line breaks, with the correct choice right after the
# question. WinoGrande's blank is filled with each option in turn, since the
# scorer reads the sentence that way and a deleted underscore would join the
# words on either side of it into grams no page holds.
ITEM_TEXT: dict[str, Callable[[dict[str, Any]], str]] = {
    "hellaswag": lambda r: _answer_first(r["ctx"], list(r["endings"]), _index(r["label"])),
    "lambada_openai": lambda r: r["text"],
    "piqa": lambda r: _answer_first(r["goal"], [r["sol1"], r["sol2"]], _index(r["label"])),
    "arc_easy": _arc,
    "arc_challenge": _arc,
    "sciq": lambda r: _join(r["support"], _answer_first(
        r["question"], [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]], 0)),
    "mmlu": lambda r: _answer_first(r["question"], list(r["choices"]), _index(r["answer"])),
    "winogrande": lambda r: _join(r["sentence"].replace("_", r["option1"]), r["sentence"].replace("_", r["option2"])),
    "gsm8k_test": lambda r: _join(r["question"], r["answer"]),
    "gsm8k_train": lambda r: _join(r["question"], r["answer"]),
}


def report(index: OverlapIndex, hits: set[tuple[str, int]]) -> dict[str, dict[str, float | int]]:
    per_set: dict[str, set[int]] = defaultdict(set)
    for name, i in hits:
        per_set[name].add(i)
    return {
        name: {
            "items": size,
            "items_shorter_than_n": index.short[name],
            "overlapping": len(per_set[name]),
            "overlapping_fraction": len(per_set[name]) / size if size else 0.0,
        }
        for name, size in index.sizes.items()
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _below_normal_priority() -> None:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(10)


def init_worker(grams: list[str], vocabulary: list[str]) -> None:
    global _GRAMS, _VOCABULARY
    _below_normal_priority()
    _GRAMS, _VOCABULARY = set(grams), set(vocabulary)


def scan_shard(paths: list[str], i: int, expected_sha256: list[str]) -> dict[str, Any]:
    """Scan the documents that shard i owns and return its part record.

    The last document can run into shard i+1, so that shard is checked
    against its recorded hash here as well.
    """
    path = Path(paths[i])
    digest = sha256_file(path)
    if digest != expected_sha256[i]:
        raise RuntimeError(f"{path.name} does not match its recorded hash")
    if i + 1 < len(paths) and sha256_file(Path(paths[i + 1])) != expected_sha256[i + 1]:
        raise RuntimeError(f"{Path(paths[i + 1]).name} does not match its recorded hash")
    counter = {"documents": 0}

    def counted():
        for doc in shard_part_documents([Path(p) for p in paths], i):
            counter["documents"] += 1
            yield doc

    started = time.perf_counter()
    found = matched_grams(counted(), _GRAMS, _VOCABULARY)
    return {"shard": path.name, "bytes": path.stat().st_size, "sha256": digest,
            "documents": counter["documents"], "seconds": round(time.perf_counter() - started, 1),
            "grams": sorted(found)}
