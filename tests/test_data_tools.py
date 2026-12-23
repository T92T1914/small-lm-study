"""Token shards and the 13 gram overlap scan."""

import numpy as np
import pytest

from slm.contamination import OverlapIndex, report, scan, shard_documents, words
from slm.data.shards import EOT, documents, load_tokens, read_header, write_shard

ITEM = (
    "The mitochondria is the membrane bound organelle that produces most of the "
    "chemical energy needed to power the biochemical reactions of the cell"
)


def test_words_lowercase_and_drop_punctuation():
    assert words("Hello, World! It's 3.5 \u2014 really.") == ["hello", "world", "its", "35", "really"]
    assert words("well\u2014known") == ["wellknown"]
    assert words("It costs $5 + tax = 6") == ["it", "costs", "5", "tax", "6"]


def test_scan_flags_a_planted_13_gram_and_not_12():
    index = OverlapIndex()
    index.add_set("bio", ["a short item", ITEM, "another unrelated question about rivers and mountains"])
    ws = ITEM.split()
    thirteen = "Some web page text. " + " ".join(ws[3:16]).upper() + "!!! and more text."
    twelve = "Some web page text. " + " ".join(ws[3:15]) + " and more text."
    assert scan([twelve], index) == set()
    assert scan(["unrelated", thirteen], index) == {("bio", 1)}
    r = report(index, scan([thirteen], index))
    assert r["bio"] == {"items": 3, "items_shorter_than_n": 2, "overlapping": 1, "overlapping_fraction": 1 / 3}


def test_scan_handles_several_sets_sharing_a_gram():
    index = OverlapIndex()
    index.add_set("a", [ITEM])
    index.add_set("b", ["prefix words " + ITEM])
    assert scan([ITEM], index) == {("a", 0), ("b", 0)}


def test_shard_round_trip(tmp_path):
    tokens = np.array([EOT, 10, 11, EOT, 12, EOT, 13, 14, 15], dtype=np.uint16)
    path = tmp_path / "s.bin"
    write_shard(path, tokens)
    assert read_header(path) == 9
    assert load_tokens(path).tolist() == tokens.tolist()
    assert [d.tolist() for d in documents(load_tokens(path))] == [[10, 11], [12], [13, 14, 15]]


def test_shard_with_a_wrong_header_or_size_is_refused(tmp_path):
    path = tmp_path / "s.bin"
    write_shard(path, np.arange(5, dtype=np.uint16))
    with open(path, "ab") as fh:
        fh.write(b"\x00\x00")
    with pytest.raises(ValueError, match="header implies"):
        read_header(path)
    (tmp_path / "t.bin").write_bytes(b"\x00" * 2048)
    with pytest.raises(ValueError, match="not an llm.c token shard"):
        read_header(tmp_path / "t.bin")


def test_write_shard_refuses_ids_beyond_uint16(tmp_path):
    with pytest.raises(ValueError):
        write_shard(tmp_path / "s.bin", np.array([70000]))


def test_scan_reads_documents_out_of_token_shards(tmp_path):
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    item = "the quick brown fox jumps over the lazy dog near the old stone bridge at dawn"
    docs = ["An unrelated page about tides and harbours.", "Notes: The quick, brown fox jumps over the lazy dog near the old stone bridge today."]
    tokens = []
    for d in docs:
        tokens += [EOT] + enc.encode_ordinary(d)
    write_shard(tmp_path / "s.bin", np.array(tokens))
    assert list(shard_documents([tmp_path / "s.bin"])) == docs
    index = OverlapIndex()
    index.add_set("planted", [item])
    assert report(index, scan(shard_documents([tmp_path / "s.bin"]), index))["planted"]["overlapping"] == 1


def test_a_document_split_across_two_shards_is_joined(tmp_path):
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    first, second = enc.encode_ordinary("Alpha beta gamma"), enc.encode_ordinary(" delta epsilon zeta")
    other = enc.encode_ordinary("Another page")
    write_shard(tmp_path / "a.bin", np.array([EOT] + other + [EOT] + first))
    write_shard(tmp_path / "b.bin", np.array(second + [EOT] + other))
    assert list(shard_documents([tmp_path / "a.bin", tmp_path / "b.bin"])) == [
        "Another page", "Alpha beta gamma delta epsilon zeta", "Another page"]
    write_shard(tmp_path / "c.bin", np.array([EOT] + other))
    assert list(shard_documents([tmp_path / "a.bin", tmp_path / "c.bin"])) == [
        "Another page", "Alpha beta gamma", "Another page"]


def test_lock_parsing_waits_only_for_another_jobs_recent_busy_line(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from datetime import datetime
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "download_data", Path(__file__).resolve().parents[1] / "scripts" / "download_data.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "download_data", mod)  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    lock = tmp_path / "heavy.lock"
    now = datetime(2026, 12, 23, 12, 0)
    assert mod.other_job_holds_lock(lock, "me", now) is None
    lock.write_text("busy other 2026-12-23 11:00 a benchmark\nbusy me 2026-12-23 11:30\n", encoding="utf-8")
    assert mod.other_job_holds_lock(lock, "me", now) == "other"
    lock.write_text("busy other 2026-12-23 09:00\n", encoding="utf-8")
    assert mod.other_job_holds_lock(lock, "me", now) is None
    lock.write_text("busy other 2026-12-23 11:00\nfree other 2026-12-23 11:40\n", encoding="utf-8")
    assert mod.other_job_holds_lock(lock, "me", now) is None
