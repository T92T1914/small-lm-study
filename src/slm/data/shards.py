"""Read token shards in llm.c's format.

A shard is a header of 256 little endian int32 values, of which the first
three are the magic number 20240520, the version 1 and the token count,
followed by that many GPT-2 token ids as little endian uint16.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

MAGIC = 20240520
VERSION = 1
HEADER_INTS = 256
HEADER_BYTES = HEADER_INTS * 4
EOT = 50256


def read_header(path: Path) -> int:
    """Validate a shard's header and return its token count."""
    header = np.fromfile(path, dtype="<i4", count=HEADER_INTS)
    if len(header) < HEADER_INTS or header[0] != MAGIC or header[1] != VERSION:
        raise ValueError(f"{path} is not an llm.c token shard")
    count = int(header[2])
    expected = HEADER_BYTES + 2 * count
    if Path(path).stat().st_size != expected:
        raise ValueError(f"{path} holds {Path(path).stat().st_size} bytes, header implies {expected}")
    return count


def load_tokens(path: Path) -> np.ndarray:
    """The shard's tokens as a read only uint16 memory map."""
    count = read_header(path)
    return np.memmap(path, dtype="<u2", mode="r", offset=HEADER_BYTES, shape=(count,))


def write_shard(path: Path, tokens: np.ndarray) -> None:
    """Write tokens in the same format, for tests and for small derived shards."""
    tokens = np.asarray(tokens)
    if tokens.size and (tokens.min() < 0 or tokens.max() > 65535):
        raise ValueError("token ids must fit in uint16")
    header = np.zeros(HEADER_INTS, dtype="<i4")
    header[:3] = (MAGIC, VERSION, tokens.size)
    with open(path, "wb") as fh:
        fh.write(header.tobytes())
        fh.write(tokens.astype("<u2").tobytes())


def documents(tokens: np.ndarray) -> Iterator[np.ndarray]:
    """Split a token stream into documents. Each document starts with EOT."""
    starts = np.flatnonzero(tokens == EOT)
    if starts.size == 0 or starts[0] != 0:
        starts = np.concatenate([[0], starts])
    ends = np.append(starts[1:], tokens.size)
    for s, e in zip(starts, ends):
        doc = tokens[s:e]
        yield doc[1:] if doc.size and doc[0] == EOT else doc
