"""Figures drawn from committed results files, in the monochrome Obscur style.

Obscur is black with white lettering and gray for whatever is secondary, with
no hue. Series are told apart by mark shape and direct labels, never by a gray
step alone. Every figure is drawn by code from a results file, in a wide and a
narrow edition, each as PNG and as SVG with its text drawn as outlines, and a
receipt records the SHA-256 of the source, the renderer, the fonts and every
output so a test can tell when a committed figure no longer matches its data.
No label may come nearer the sides or the top than the edition's margin, or
nearer the bottom than the space kept below the footer.

The type is Inter 4.1 in three static faces, which are not kept in the
repository. `fetch_fonts` downloads them from the official release and checks
every file against the hashes below. Before it draws anything the renderer
checks each face's hash, its name, its weight and that it covers every
character the figure uses.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "figures"
DEFAULT_FONT_DIR = REPO_ROOT / "data" / "fonts"
RENDERER_FILES = ("src/slm/figures.py", "scripts/draw_figures.py")

# Obscur color tokens. Nothing else is drawn.
CANVAS = "#000000"
TEXT = "#ffffff"
MUTED = "#cccccc"
BORDER = "#999999"
ACCENT = "#ffffff"

INTER_RELEASE_URL = "https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip"
INTER_RELEASE_SHA256 = "9883fdd4a49d4fb66bd8177ba6625ef9a64aa45899767dde3d36aa425756b11e"
INTER_VERSION = "Version 4.001;git-9221beed3"
# weight: (file name, style name, SHA-256 of the file)
FONTS = {
    400: ("Inter-Regular.ttf", "Regular", "40d692fce188e4471e2b3cba937be967878f631ad3ebbbdcd587687c7ebe0c82"),
    600: ("Inter-SemiBold.ttf", "SemiBold", "78a843fade9d4612a5567302fb595b56976eb5fcebf4fea5a5912d638bafcde3"),
    700: ("Inter-Bold.ttf", "Bold", "288316099b1e0a47a4716d159098005eef7c0066921f34e3200393dbdb01947f"),
}

DPI = 100  # sizes are points at 100 dots per inch, so 30 pt is about 42 px
LINE_SPACING = 1.3
LABEL_INSET = 12  # every label stays at least this far inside the canvas
FOOTER_SPACE = 49  # the canvas ends this far below the footer's last line
SVG_HASH_SALT = "small-lm-study"


@dataclass(frozen=True)
class Edition:
    name: str
    width: int
    margin: int
    title_pt: float
    subtitle_pt: float
    body_pt: float
    footer_pt: float
    tick_step: int


WIDE = Edition("wide", 1800, 72, 40, 30, 30, 30, 100_000)
NARROW = Edition("narrow", 960, 48, 40, 33, 33, 33, 200_000)
EDITIONS = (WIDE, NARROW)


def px_to_pt(px: float) -> float:
    return px * 72 / DPI


def pt_to_px(pt: float) -> float:
    return pt * DPI / 72


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text_file(path: Path) -> str:
    """Hash a text file as Git stores it, so a CRLF checkout on Windows hashes the same as Linux."""
    return sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def renderer_sha256(root: Path = REPO_ROOT) -> str:
    """One hash over the renderer's source files, in a fixed order."""
    digest = hashlib.sha256()
    for rel in RENDERER_FILES:
        digest.update(rel.encode() + b"\0")
        digest.update(bytes.fromhex(sha256_text_file(root / rel)))
    return digest.hexdigest()


def font_dir_from_env() -> Path:
    return Path(os.environ.get("SLM_FONT_DIR") or DEFAULT_FONT_DIR)


# Fonts


def fetch_fonts(font_dir: Path, *, url: str = INTER_RELEASE_URL, opener=urllib.request.urlopen) -> list[Path]:
    """Download Inter 4.1, check the archive and each face against the pinned hashes, and keep the three faces."""
    with opener(url) as response:
        archive = response.read()
    if sha256_bytes(archive) != INTER_RELEASE_SHA256:
        raise ValueError(f"{url} has SHA-256 {sha256_bytes(archive)}, not the pinned {INTER_RELEASE_SHA256}")
    font_dir = Path(font_dir)
    font_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        for name, _style, expected in FONTS.values():
            data = zf.read(f"extras/ttf/{name}")
            if sha256_bytes(data) != expected:
                raise ValueError(f"{name} in the archive has SHA-256 {sha256_bytes(data)}, not {expected}")
            path = font_dir / name
            path.write_bytes(data)
            written.append(path)
    return written


def font_errors(font_dir: Path, characters: str) -> list[str]:
    """Everything wrong with the three faces in `font_dir` for drawing `characters`, or an empty list."""
    from fontTools.ttLib import TTFont

    errors = []
    needed = {ord(c) for c in characters if c != " "}
    for weight, (name, style, expected) in FONTS.items():
        path = Path(font_dir) / name
        if not path.is_file():
            errors.append(f"{name} is missing from {font_dir}. Run `python scripts/draw_figures.py fetch-fonts`")
            continue
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"{name} has SHA-256 {actual}, not {expected}")
            continue
        font = TTFont(path)
        names = font["name"]
        family = names.getDebugName(16) or names.getDebugName(1)
        subfamily = names.getDebugName(17) or names.getDebugName(2)
        if family != "Inter" or subfamily != style:
            errors.append(f"{name} names itself {family} {subfamily}, not Inter {style}")
        if names.getDebugName(5) != INTER_VERSION:
            errors.append(f"{name} is {names.getDebugName(5)}, not {INTER_VERSION}")
        if font["OS/2"].usWeightClass != weight:
            errors.append(f"{name} has weight {font['OS/2'].usWeightClass}, not {weight}")
        missing = needed - set(font.getBestCmap())
        if missing:
            errors.append(f"{name} lacks {''.join(sorted(chr(c) for c in missing))!r}")
    return errors


# Layout helpers


@dataclass
class Canvas:
    """A matplotlib figure addressed in pixels, origin at the top left."""

    width: int
    height: int
    font_dir: Path
    fig: Any = None
    ax: Any = None
    texts: list = field(default_factory=list)
    _props: dict = field(default_factory=dict)

    def __post_init__(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(self.width / DPI, self.height / DPI), dpi=DPI, facecolor=CANVAS)
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, self.width)
        self.ax.set_ylim(self.height, 0)
        self.ax.set_axis_off()
        self.ax.set_facecolor(CANVAS)
        self.fig.canvas.draw()  # a renderer for measuring text

    def prop(self, weight: int, pt: float):
        from matplotlib.font_manager import FontProperties

        key = (weight, pt)
        if key not in self._props:
            self._props[key] = FontProperties(fname=str(Path(self.font_dir) / FONTS[weight][0]), size=pt)
        return self._props[key]

    def measure(self, text: str, weight: int, pt: float) -> float:
        """The width of `text` in pixels."""
        renderer = self.fig.canvas.get_renderer()
        width, _height, _descent = renderer.get_text_width_height_descent(text, self.prop(weight, pt), ismath=False)
        return width

    def wrap(self, text: str, weight: int, pt: float, width: float) -> list[str]:
        """Break `text` at spaces so no line is wider than `width`. A word too wide alone is an error."""
        lines: list[str] = []
        for word in text.split(" "):
            if self.measure(word, weight, pt) > width:
                raise ValueError(f"{word!r} does not fit in {width:.0f} px at {pt} pt, so change the layout")
            if lines and self.measure(f"{lines[-1]} {word}", weight, pt) <= width:
                lines[-1] = f"{lines[-1]} {word}"
            else:
                lines.append(word)
        return lines

    def text(self, x: float, y: float, s: str, weight: int, pt: float, color: str, ha: str = "left"):
        """Draw one line with the top of its font box at `y`."""
        t = self.ax.text(x, y, s, fontproperties=self.prop(weight, pt), color=color, ha=ha, va="top")
        self.texts.append(t)
        return t

    def paragraph(self, x: float, y: float, s: str, weight: int, pt: float, color: str, width: float) -> float:
        """Draw wrapped lines and return the y just below the last one."""
        step = pt_to_px(pt) * LINE_SPACING
        for i, line in enumerate(self.wrap(s, weight, pt, width)):
            self.text(x, y + i * step, line, weight, pt, color)
            y_end = y + (i + 1) * step
        return y_end

    def label_boxes(self) -> list[tuple[str, tuple[float, float, float, float]]]:
        """Each drawn text with its box (x0, y0, x1, y1) in pixels, origin at the top left."""
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        boxes = []
        for t in self.texts:
            bb = t.get_window_extent(renderer)
            boxes.append((t.get_text(), (bb.x0, self.height - bb.y1, bb.x1, self.height - bb.y0)))
        return boxes


def layout_errors(canvas: Canvas, inset: float = LABEL_INSET, bottom: float | None = None) -> list[str]:
    """Labels nearer the sides or the top than `inset` px, nearer the bottom than `bottom` px, or overlapping."""
    errors = []
    bottom = inset if bottom is None else bottom
    boxes = canvas.label_boxes()
    for text, (x0, y0, x1, y1) in boxes:
        tol = 0.5  # a box placed exactly on the margin can land a hair outside it in floating point
        if x0 < inset - tol or y0 < inset - tol or x1 > canvas.width - inset + tol or y1 > canvas.height - bottom + tol:
            errors.append(f"{text!r} at ({x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f}) is not inside the canvas")
    for i, (a, (ax0, ay0, ax1, ay1)) in enumerate(boxes):
        for b, (bx0, by0, bx1, by1) in boxes[i + 1:]:
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                errors.append(f"{a!r} overlaps {b!r}")
    return errors


# The throughput figure


@dataclass(frozen=True)
class ThroughputRow:
    size: str
    predicted: float
    measured: float
    low: float  # the 95% interval of the measurement, from the interval of the mean step time
    high: float

    @property
    def half_width(self) -> float:
        return (self.high - self.low) / 2


def throughput_rows(results: dict) -> list[ThroughputRow]:
    """Predicted and measured short window tokens per second for each size, in size order.

    The measurement is the batch over the mean step time, so the 95% interval of
    the mean step time maps to an interval of tokens per second.
    """
    rows = []
    batch = results["batch_tokens"]
    for size in sorted(results["sizes"]):
        entry = results["sizes"][size]
        window = entry["short_window_tokens_per_second"]
        step, hw = entry["step_seconds"], entry["step_half_width"]
        if not math.isclose(batch / step, window["measured"], rel_tol=1e-9):
            raise ValueError(f"{size}: the measured tokens per second is not the batch over the mean step time")
        rows.append(ThroughputRow(size, float(window["predicted"]), float(window["measured"]),
                                  batch / (step + hw), batch / (step - hw)))
    return rows


def tokens_label(value: float) -> str:
    """Tokens per second rounded to the hundred, as the performance model's tables print them."""
    return f"{round(value, -2):,.0f}"


def keep_together(text: str) -> str:
    """Join the words of a name or a date with no break spaces, so a line never splits them."""
    return text.replace(" ", NBSP)


NBSP = "\u00a0"


def throughput_text(results: dict) -> dict[str, str]:
    rows = throughput_rows(results)
    faster = all(r.measured > r.predicted for r in rows)
    slower = all(r.measured < r.predicted for r in rows)
    title = ("Every size trained faster than predicted" if faster
             else "Every size trained slower than predicted" if slower
             else "Measured against predicted training throughput")
    env = results["environment"]
    gpu = env["gpu"].removeprefix("NVIDIA GeForce ")
    date = _long_date(env["recorded_at"][:10])
    return {
        "title": title,
        "subtitle": (f"Training tokens per second on one {keep_together(gpu)}, short window, "
                     f"measured {keep_together(date)}"),
        "axis": "Tokens per second",
        "footer": (f"Drawn from results/{results['_file_name']}. Each measurement is given with the 95% "
                   f"interval of its mean step time. The predictions were committed before the timing. "
                   f"S4 is the {keep_together('GPT-2 124M')} shape."),
    }


def _long_date(iso: str) -> str:
    months = ["January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December"]
    year, month, day = (int(p) for p in iso.split("-"))
    return f"{months[month - 1]} {day}, {year}"


@dataclass
class Drawing:
    canvas: Canvas
    marks: list[dict]  # one per plotted value: size, kind, value, x, y
    scale: Any  # value -> x in pixels
    characters: str


def axis_max(values: list[float], step: int) -> int:
    """The axis end: the first multiple of half a tick step at least 5% above the largest value."""
    half = step // 2
    return int(math.ceil(max(values) * 1.05 / half) * half)


def draw_throughput(results: dict, edition: Edition, font_dir: Path) -> Drawing:
    rows = throughput_rows(results)
    words = throughput_text(results)
    labels = {}
    for r in rows:
        labels[(r.size, "predicted")] = f"predicted {tokens_label(r.predicted)}"
        labels[(r.size, "measured")] = f"measured {tokens_label(r.measured)} ± {tokens_label(r.half_width)}"
    x_end = axis_max([v for r in rows for v in (r.predicted, r.measured)], edition.tick_step)
    ticks = list(range(0, x_end + 1, edition.tick_step))
    characters = "".join(words.values()) + "".join(labels.values()) + "".join(r.size for r in rows) + "".join(
        f"{t:,}" for t in ticks)
    errors = font_errors(font_dir, characters)
    if errors:
        raise ValueError(". ".join(errors))

    m, W = edition.margin, edition.width
    body = edition.body_pt
    line = pt_to_px(body) * LINE_SPACING
    mark_band = 40
    r_pred, r_meas = 11, 13

    def build(height: int) -> tuple[Canvas, list[dict], Any, float]:
        c = Canvas(W, height, font_dir)
        y = c.paragraph(m, m, words["title"], 700, edition.title_pt, TEXT, W - 2 * m)
        y = c.paragraph(m, y + 6, words["subtitle"], 400, edition.subtitle_pt, MUTED, W - 2 * m) + 36
        size_col = max(c.measure(r.size, 600, body) for r in rows) + 32
        x0 = m + size_col
        x1 = W - m - c.measure(f"{x_end:,}", 400, body) / 2
        scale = lambda v: x0 + (x1 - x0) * v / x_end  # noqa: E731

        def place(label: str, x: float, weight: int) -> float:
            """The left edge of a label centered on its mark, shifted to stay between the plot's start and the margin."""
            w = c.measure(label, weight, body)
            return min(max(x - w / 2, x0), W - m - w)

        marks = []
        for r in rows:
            top = y
            band_mid = top + line + 6 + mark_band / 2
            xp, xm = scale(r.predicted), scale(r.measured)
            c.text(place(labels[(r.size, "measured")], xm, 600), top, labels[(r.size, "measured")], 600, body, TEXT)
            c.text(m, band_mid - pt_to_px(body) * 0.62, r.size, 600, body, TEXT)
            # the arrow runs from the prediction to the measurement
            c.ax.annotate("", xy=(xm, band_mid), xytext=(xp, band_mid),
                          arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=px_to_pt(2.5),
                                          shrinkA=px_to_pt(r_pred + 2), shrinkB=px_to_pt(r_meas + 2),
                                          mutation_scale=px_to_pt(28)))
            c.ax.scatter([xp], [band_mid], s=(px_to_pt(2 * r_pred)) ** 2, facecolor=CANVAS,
                         edgecolor=TEXT, linewidths=px_to_pt(2.5), zorder=3, gid=f"{r.size}-predicted")
            c.ax.scatter([xm], [band_mid], s=(px_to_pt(2 * r_meas)) ** 2, facecolor=ACCENT,
                         edgecolor=ACCENT, linewidths=0, zorder=3, gid=f"{r.size}-measured")
            marks.append(dict(size=r.size, kind="predicted", value=r.predicted, x=xp, y=band_mid))
            marks.append(dict(size=r.size, kind="measured", value=r.measured, x=xm, y=band_mid))
            below = band_mid + mark_band / 2 + 6
            c.text(place(labels[(r.size, "predicted")], xp, 400), below, labels[(r.size, "predicted")], 400, body, MUTED)
            y = below + line + 24

        # the axis, from zero, with ticks below it
        axis_y = y + 4
        c.ax.plot([x0, x1], [axis_y, axis_y], color=BORDER, lw=px_to_pt(2), solid_capstyle="butt")
        for t in ticks:
            xt = scale(t)
            c.ax.plot([xt, xt], [axis_y, axis_y + 12], color=BORDER, lw=px_to_pt(2), solid_capstyle="butt")
            c.text(xt, axis_y + 20, f"{t:,}", 400, body, TEXT, "center")
        y = axis_y + 20 + line
        y = c.paragraph(x0, y + 4, words["axis"], 400, body, MUTED, W - m - x0)
        y = c.paragraph(m, y + 36, words["footer"], 600, edition.footer_pt, MUTED, W - 2 * m)
        return c, marks, scale, y

    _, _, _, bottom = build(2000)  # measure once, then draw at the height the content needs
    height = int(math.ceil(bottom + FOOTER_SPACE))
    canvas, marks, scale, _ = build(height)
    return Drawing(canvas, marks, scale, characters)


# Output and receipt


def save(canvas: Canvas, stem: Path) -> dict[str, Path]:
    """Write `<stem>.png` and `<stem>.svg` without timestamps, so the same input gives the same bytes."""
    import matplotlib

    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, svg = stem.with_suffix(".png"), stem.with_suffix(".svg")
    # Saving to a path writes the SVG in text mode, which gives CRLF on Windows, so
    # both formats go through a byte buffer and keep the same bytes on every platform.
    buffer = io.BytesIO()
    canvas.fig.savefig(buffer, format="png", dpi=DPI, facecolor=CANVAS, metadata={"Software": None})
    png.write_bytes(buffer.getvalue())
    buffer = io.BytesIO()
    with matplotlib.rc_context({"svg.fonttype": "path", "svg.hashsalt": SVG_HASH_SALT, "svg.id": stem.name}):
        canvas.fig.savefig(buffer, format="svg", dpi=DPI, facecolor=CANVAS, metadata={"Date": None, "Creator": None})
    svg.write_bytes(buffer.getvalue())
    return {"png": png, "svg": svg}


def receipt(source: Path, outputs: list[Path], root: Path = REPO_ROOT) -> dict:
    import matplotlib
    import PIL

    return {
        "source": {"path": Path(source).relative_to(root).as_posix(), "sha256": sha256_text_file(source)},
        "renderer": {"files": list(RENDERER_FILES), "sha256": renderer_sha256(root),
                     "matplotlib": matplotlib.__version__, "pillow": PIL.__version__},
        "fonts": {FONTS[w][0]: FONTS[w][2] for w in sorted(FONTS)},
        "font_release": {"url": INTER_RELEASE_URL, "sha256": INTER_RELEASE_SHA256},
        "outputs": {Path(p).relative_to(root).as_posix(): sha256_file(p) for p in sorted(outputs)},
    }


def receipt_errors(doc: dict, root: Path = REPO_ROOT) -> list[str]:
    """Where a committed receipt no longer matches its source, the renderer, the fonts or its outputs."""
    errors = []
    source = root / doc["source"]["path"]
    if not source.is_file():
        errors.append(f"{doc['source']['path']} is missing")
    elif sha256_text_file(source) != doc["source"]["sha256"]:
        errors.append(f"{doc['source']['path']} changed since the figure was drawn")
    if doc["renderer"]["files"] != list(RENDERER_FILES) or doc["renderer"]["sha256"] != renderer_sha256(root):
        errors.append("the renderer changed since the figure was drawn")
    if doc["fonts"] != {FONTS[w][0]: FONTS[w][2] for w in sorted(FONTS)}:
        errors.append("the receipt names other fonts than the renderer pins")
    for rel, digest in doc["outputs"].items():
        path = root / rel
        if not path.is_file():
            errors.append(f"{rel} is missing")
        elif sha256_file(path) != digest:
            errors.append(f"{rel} differs from the receipt")
    return errors


def load_results(path: Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    doc["_file_name"] = Path(path).name
    return doc


FIGURE_SOURCES = {"throughput": "results/throughput-2026-12-23.json"}


def draw_all(font_dir: Path, out_dir: Path = FIGURES_DIR, root: Path = REPO_ROOT) -> dict[str, dict]:
    """Draw every figure in both editions, check its layout, and write it with its receipt."""
    receipts = {}
    for name, rel in FIGURE_SOURCES.items():
        source = root / rel
        results = load_results(source)
        outputs = []
        for edition in EDITIONS:
            drawing = draw_throughput(results, edition, font_dir)
            errors = layout_errors(drawing.canvas, edition.margin, FOOTER_SPACE)
            if errors:
                raise ValueError(f"{name} {edition.name}: " + ". ".join(errors))
            outputs += save(drawing.canvas, Path(out_dir) / f"{name}-{edition.name}").values()
        doc = receipt(source, outputs, root)
        (Path(out_dir) / f"{name}.receipt.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        receipts[name] = doc
    return receipts
