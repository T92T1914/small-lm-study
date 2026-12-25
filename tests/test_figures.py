"""The figures: drawn from results files only, inside their canvas, and matching their receipts."""

from __future__ import annotations

import io
import json
import shutil
from collections import Counter
import zipfile
from pathlib import Path

import pytest

from slm import figures
from slm.protocol import REPO_ROOT

SOURCE = REPO_ROOT / figures.FIGURE_SOURCES["throughput"]


def results() -> dict:
    return figures.load_results(SOURCE)


def font_dir() -> Path | None:
    d = figures.font_dir_from_env()
    if all((d / name).is_file() for name, _style, _sha in figures.FONTS.values()):
        return d
    return None


needs_fonts = pytest.mark.skipif(font_dir() is None, reason="the Inter faces are not fetched. Run "
                                 "`python scripts/draw_figures.py fetch-fonts`")


def test_rows_are_the_results_file_values():
    doc = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = figures.throughput_rows(results())
    assert [r.size for r in rows] == ["S1", "S2", "S3", "S4"]
    for r in rows:
        entry = doc["sizes"][r.size]
        window = entry["short_window_tokens_per_second"]
        assert r.predicted == window["predicted"]
        assert r.measured == window["measured"]
        assert r.low == doc["batch_tokens"] / (entry["step_seconds"] + entry["step_half_width"])
        assert r.high == doc["batch_tokens"] / (entry["step_seconds"] - entry["step_half_width"])
        assert r.low < r.measured < r.high


def test_one_row_against_a_value_worked_by_hand():
    # S1: 524,288 tokens over a mean step of 1.31075 s, with a half width of 0.00457 s
    s1 = figures.throughput_rows(results())[0]
    assert s1.measured == pytest.approx(524_288 / 1.3107484838867187)
    assert round(s1.measured) == 399_991
    assert round(s1.half_width) == 1_394
    assert figures.tokens_label(s1.half_width) == "1,400"


def test_a_measurement_that_is_not_batch_over_step_time_is_refused():
    doc = results()
    doc["sizes"]["S2"]["short_window_tokens_per_second"]["measured"] *= 1.01
    with pytest.raises(ValueError, match="S2"):
        figures.throughput_rows(doc)


def test_labels_round_to_the_hundred_as_the_tables_do():
    assert figures.tokens_label(399_991.3) == "400,000"
    assert figures.tokens_label(245_589.0) == "245,600"
    assert figures.tokens_label(306.2) == "300"


def test_the_title_follows_the_data():
    doc = results()
    assert figures.throughput_text(doc)["title"] == "Every size trained faster than predicted"
    for entry in doc["sizes"].values():
        w = entry["short_window_tokens_per_second"]
        w["predicted"] = w["measured"] * 2
    assert figures.throughput_text(doc)["title"] == "Every size trained slower than predicted"
    doc["sizes"]["S1"]["short_window_tokens_per_second"]["predicted"] = 1.0
    assert figures.throughput_text(doc)["title"] == "Measured against predicted training throughput"


def test_every_committed_receipt_matches_its_files():
    receipts = sorted(figures.FIGURES_DIR.glob("*.receipt.json"))
    assert {p.name.removesuffix(".receipt.json") for p in receipts} == set(figures.FIGURE_SOURCES)
    for path in receipts:
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert figures.receipt_errors(doc) == [], path.name
        stem = path.name.removesuffix(".receipt.json")
        assert sorted(doc["outputs"]) == sorted(
            f"figures/{stem}-{e.name}.{ext}" for e in figures.EDITIONS for ext in ("png", "svg"))
        assert doc["source"]["path"] == figures.FIGURE_SOURCES[stem]


def _copy_tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for rel in [*figures.RENDERER_FILES, figures.FIGURE_SOURCES["throughput"]]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, root / rel)
    shutil.copytree(figures.FIGURES_DIR, root / "figures")
    return root


@pytest.mark.parametrize("change", ["source", "renderer", "output"])
def test_a_changed_source_renderer_or_output_breaks_the_receipt(tmp_path, change):
    root = _copy_tree(tmp_path)
    doc = json.loads((root / "figures" / "throughput.receipt.json").read_text(encoding="utf-8"))
    assert figures.receipt_errors(doc, root) == []
    target = {"source": root / figures.FIGURE_SOURCES["throughput"],
              "renderer": root / "src/slm/figures.py",
              "output": root / "figures/throughput-wide.svg"}[change]
    target.write_bytes(target.read_bytes() + b"\n")
    assert len(figures.receipt_errors(doc, root)) == 1


def test_line_endings_do_not_change_a_text_hash(tmp_path):
    lf, crlf = tmp_path / "lf.txt", tmp_path / "crlf.txt"
    lf.write_bytes(b"a\nb\n")
    crlf.write_bytes(b"a\r\nb\r\n")
    assert figures.sha256_text_file(lf) == figures.sha256_text_file(crlf)


def test_a_missing_or_wrong_font_is_refused(tmp_path):
    errors = figures.font_errors(tmp_path, "abc")
    assert len(errors) == 3 and all("missing" in e for e in errors)
    (tmp_path / "Inter-Regular.ttf").write_bytes(b"not a font")
    assert any("Inter-Regular.ttf has SHA-256" in e for e in figures.font_errors(tmp_path, "abc"))


def test_an_archive_with_another_hash_is_refused(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("extras/ttf/Inter-Regular.ttf", b"not a font")

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    with pytest.raises(ValueError, match="not the pinned"):
        figures.fetch_fonts(tmp_path, opener=lambda url: Response(buffer.getvalue()))
    assert not any(tmp_path.iterdir())


@needs_fonts
def test_the_real_fonts_pass_every_check():
    assert figures.font_errors(font_dir(), "Every size 0123456789,±") == []
    assert figures.font_errors(font_dir(), "\u4e2d")  # a character outside Latin coverage is named


@needs_fonts
@pytest.mark.parametrize("edition", figures.EDITIONS, ids=lambda e: e.name)
def test_each_mark_sits_at_its_results_value(edition):
    doc = results()
    drawing = figures.draw_throughput(doc, edition, font_dir())
    rows = {r.size: r for r in figures.throughput_rows(doc)}
    assert len(drawing.marks) == 2 * len(rows)
    offsets = {c.get_gid(): tuple(c.get_offsets()[0]) for c in drawing.canvas.ax.collections}
    for mark in drawing.marks:
        assert mark["value"] == getattr(rows[mark["size"]], mark["kind"])
        assert mark["x"] == pytest.approx(drawing.scale(mark["value"]))
        assert offsets[f"{mark['size']}-{mark['kind']}"] == pytest.approx((mark["x"], mark["y"]))
    assert drawing.scale(0) < min(m["x"] for m in drawing.marks)
    texts = [t.get_text() for t in drawing.canvas.texts]
    for r in rows.values():
        assert f"measured {figures.tokens_label(r.measured)} ± {figures.tokens_label(r.half_width)}" in texts
        assert f"predicted {figures.tokens_label(r.predicted)}" in texts


@needs_fonts
@pytest.mark.parametrize("name", sorted(figures.FIGURE_SOURCES))
@pytest.mark.parametrize("edition", figures.EDITIONS, ids=lambda e: e.name)
def test_every_label_is_inside_the_canvas_and_apart_from_the_others(edition, name):
    doc = figures.load_results(REPO_ROOT / figures.FIGURE_SOURCES[name])
    drawing = figures.DRAWERS[name](doc, edition, font_dir())
    assert figures.layout_errors(drawing.canvas, edition.margin, figures.FOOTER_SPACE) == []
    assert drawing.canvas.width == edition.width


@needs_fonts
def test_the_layout_check_catches_overlap_and_overflow():
    canvas = figures.Canvas(400, 200, font_dir())
    canvas.text(20, 20, "first", 400, 30, figures.TEXT)
    canvas.text(30, 30, "second", 400, 30, figures.TEXT)
    canvas.text(300, 150, "outside", 400, 30, figures.TEXT)
    errors = figures.layout_errors(canvas)
    assert any("overlaps" in e for e in errors)
    assert any("'outside'" in e and "not inside" in e for e in errors)


@needs_fonts
def test_a_word_too_wide_for_its_line_is_an_error():
    canvas = figures.Canvas(400, 200, font_dir())
    with pytest.raises(ValueError, match="change the layout"):
        canvas.wrap("results/throughput-2026-12-23.json", 600, 33, 200)


@needs_fonts
def test_a_tampered_font_stops_the_drawing(tmp_path):
    for name, _style, _sha in figures.FONTS.values():
        shutil.copyfile(font_dir() / name, tmp_path / name)
    bold = tmp_path / "Inter-Bold.ttf"
    bold.write_bytes(bold.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="Inter-Bold.ttf has SHA-256"):
        figures.draw_throughput(results(), figures.WIDE, tmp_path)


@needs_fonts
def test_drawing_again_gives_the_committed_figures(tmp_path):
    """The SVG must match byte for byte. The PNG must match pixel for pixel, since its
    compressed bytes can depend on the zlib build."""
    from PIL import Image

    for name, rel in figures.FIGURE_SOURCES.items():
        for edition in figures.EDITIONS:
            drawing = figures.DRAWERS[name](figures.load_results(REPO_ROOT / rel), edition, font_dir())
            paths = figures.save(drawing.canvas, tmp_path / f"{name}-{edition.name}")
            committed = figures.FIGURES_DIR / f"{name}-{edition.name}"
            assert paths["svg"].read_bytes() == committed.with_suffix(".svg").read_bytes(), committed.name
            with Image.open(paths["png"]) as new, Image.open(committed.with_suffix(".png")) as old:
                assert new.size == old.size and new.mode == old.mode
                assert new.tobytes() == old.tobytes(), committed.name


CONTAMINATION = REPO_ROOT / figures.FIGURE_SOURCES["contamination"]


def contamination() -> dict:
    return figures.load_results(CONTAMINATION)


def test_bars_are_the_results_file_counts():
    doc = json.loads(CONTAMINATION.read_text(encoding="utf-8"))
    bars = figures.contamination_bars(contamination())
    assert len(bars) == 2 * len(doc["eval_sets"])
    for b in bars:
        entry = doc["corpora"][b.corpus]["sets"][b.eval_set]
        assert (b.overlapping, b.items, b.flagged) == (entry["overlapping"], entry["items"], entry["flagged"])
    sciq_edu = next(b for b in bars if (b.eval_set, b.corpus) == ("sciq", "fineweb-edu"))
    assert figures.overlap_label(sciq_edu) == "90 (9.00%), flagged"  # worked by hand: 90 of 1,000


@pytest.mark.parametrize("field, value", [("overlapping_fraction", 0.5), ("flagged", True)])
def test_a_share_or_flag_that_disagrees_with_the_counts_is_refused(field, value):
    doc = contamination()
    doc["corpora"]["fineweb"]["sets"]["piqa"][field] = value
    with pytest.raises(ValueError, match="piqa in fineweb"):
        figures.contamination_bars(doc)


def test_the_contamination_title_follows_the_flags():
    doc = contamination()
    assert figures.contamination_text(doc)["title"] == "SciQ in FineWeb-Edu is the only set above the 5% flag"
    doc["flag_fraction"] = 0.10
    for corpus in doc["corpora"].values():
        for entry in corpus["sets"].values():
            entry["flagged"] = False
    assert figures.contamination_text(doc)["title"] == "No evaluation set is above the 10% flag"
    doc["flag_fraction"] = 0.02
    for corpus in doc["corpora"].values():
        for entry in corpus["sets"].values():
            entry["flagged"] = entry["overlapping_fraction"] > 0.02
    assert figures.contamination_text(doc)["title"] == "4 pairs of set and corpus are above the 2% flag"


@needs_fonts
@pytest.mark.parametrize("edition", figures.EDITIONS, ids=lambda e: e.name)
def test_each_bar_ends_at_its_share(edition):
    doc = contamination()
    drawing = figures.draw_contamination(doc, edition, font_dir())
    patches = {p.get_gid(): p for p in drawing.canvas.ax.patches if p.get_gid()}
    bars = figures.contamination_bars(doc)
    assert len(drawing.marks) == len(bars)
    for b, mark in zip(bars, drawing.marks):
        assert (mark["eval_set"], mark["corpus"], mark["value"]) == (b.eval_set, b.corpus, b.fraction)
        gid = f"{b.eval_set}-{b.corpus}"
        if b.overlapping == 0:
            assert gid not in patches  # a zero is a label, not a bar
            continue
        p = patches[gid]
        assert p.get_x() + p.get_width() + p.get_linewidth() * figures.DPI / 72 / 2 == pytest.approx(mark["x"])
        assert mark["x"] == pytest.approx(drawing.scale(b.fraction))
    # every label, rebuilt here from the counts alone
    names = {"fineweb": "FineWeb", "fineweb-edu": "FineWeb-Edu"}
    texts = Counter(t.get_text() for t in drawing.canvas.texts)
    expected = Counter()
    for corpus, name in names.items():
        for eval_set, entry in doc["corpora"][corpus]["sets"].items():
            share = 100 * entry["overlapping"] / entry["items"]
            expected[f"{name} {entry['overlapping']:,} ({share:.2f}%)" + (", flagged" if share > 5 else "")] += 1
    assert sum(expected.values()) == 18
    for label, count in expected.items():
        assert texts[label] == count, label
    # bars start at zero, and the ticks and the flag line sit at their values
    zero = drawing.scale(0)
    for p in patches.values():
        assert p.get_x() - p.get_linewidth() * figures.DPI / 72 / 2 == pytest.approx(zero)
    lines = {ln.get_gid(): ln for ln in drawing.canvas.ax.lines if ln.get_gid()}
    assert list(lines["flag"].get_xdata()) == pytest.approx([drawing.scale(doc["flag_fraction"])] * 2)
    for share in (0.0, 0.05, 0.10):
        assert list(lines[f"tick-{share * 100:.0f}%"].get_xdata()) == pytest.approx([drawing.scale(share)] * 2)


def test_the_doc_table_matches_the_results_file():
    """The figure and the table in docs/data/eval-sets.md show the same counts."""
    doc = json.loads(CONTAMINATION.read_text(encoding="utf-8"))
    text = (REPO_ROOT / "docs/data/eval-sets.md").read_text(encoding="utf-8")
    section = text.split("## Contamination scan", 1)[1]
    rows = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[1].replace(",", "").isdigit():
            rows[cells[0]] = cells
    for eval_set, name in figures.SET_NAMES.items():
        cells = rows[name]
        for corpus, column in (("fineweb", 3), ("fineweb-edu", 4)):
            bar = figures.OverlapBar(eval_set, corpus, **{
                k: doc["corpora"][corpus]["sets"][eval_set][k] for k in ("overlapping", "items", "flagged")})
            assert cells[column] == figures.overlap_label(bar), (name, corpus)
        assert cells[1] == f"{doc['corpora']['fineweb']['sets'][eval_set]['items']:,}"


def test_a_flag_that_is_not_a_whole_percent_keeps_its_decimal():
    assert figures.flag_label(0.05) == "5%"
    assert figures.flag_label(0.025) == "2.5%"


@needs_fonts
def test_a_long_path_breaks_after_a_slash_without_a_space():
    canvas = figures.Canvas(400, 200, font_dir())
    lines = canvas.wrap("Drawn from results/contamination-2026-12-23.json.", 600, 33, 864)
    assert lines == ["Drawn from results/", "contamination-2026-12-23.json."]
