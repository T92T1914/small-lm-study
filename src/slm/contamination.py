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

import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

N = 13


def words(text: str) -> list[str]:
    """Split on whitespace, lowercase, and delete every punctuation and symbol character.

    GPT-3 defined a gram as "a lowercase, whitespace delimited word with no
    punctuation", so punctuation is removed inside a word, not treated as a
    break, and a word made only of punctuation disappears.
    """
    out = []
    for w in text.lower().split():
        w = "".join(c for c in w if unicodedata.category(c)[0] not in "PS")
        if w:
            out.append(w)
    return out


def ngrams(ws: list[str], n: int = N) -> Iterable[str]:
    return (" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1))


@dataclass
class OverlapIndex:
    """Every 13 gram of every evaluation item, mapped to the items that hold it."""

    n: int = N
    grams: dict[str, set[tuple[str, int]]] = field(default_factory=lambda: defaultdict(set))
    sizes: dict[str, int] = field(default_factory=dict)
    short: dict[str, int] = field(default_factory=dict)

    def add_set(self, name: str, items: list[str]) -> None:
        self.sizes[name] = len(items)
        self.short[name] = 0
        for i, item in enumerate(items):
            ws = words(item)
            if len(ws) < self.n:
                self.short[name] += 1
            for g in ngrams(ws, self.n):
                self.grams[g].add((name, i))


def scan(documents: Iterable[str], index: OverlapIndex) -> set[tuple[str, int]]:
    """Return the (set, item) pairs that share a 13 gram with any document."""
    hits: set[tuple[str, int]] = set()
    grams = index.grams
    for doc in documents:
        for g in ngrams(words(doc), index.n):
            found = grams.get(g)
            if found:
                hits |= found
    return hits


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
