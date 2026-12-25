"""Build the project site, one static page made from the README, into _site.

The page holds the README's own text, so every number in its prose is one
that tests/test_readme_numbers.py checks against the committed records. The
title and the README's first sentence open the page. The status table becomes
a list of steps that reads on a phone. The install and test commands stay, the
sections with the commands for data, training and measurements are linked
instead of copied, and the section on how the figures are drawn is left out,
since it is for someone working on the repository. Relative links point at the
file on GitHub at the revision built, and every image is copied beside the page.
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/T92T1914/small-lm-study"
STATIC = ("style.css", "appearance.js")
STATUS = "Status"
STATUS_COLUMNS = ["Step", "Work", "Status"]
# README sections the page links to instead of copying, and the one it leaves out.
LINKED = ("Data", "Training", "Measurements")
LEFT_OUT = LINKED + ("Figures",)
DRAWING = (" It is drawn from the results file by `scripts/draw_figures.py`, "
           "as the section on figures below describes.")
PLACEHOLDERS = ("{{title}}", "{{description}}", "{{lead}}", "{{readme}}")
# Words that point at the README or the repository from inside it, as they read on the page.
REWORDED = (("this README", "the README"), ("This README", "The README"),
            ("this repository", "the repository"), ("This repository", "The repository"))


def markdown() -> MarkdownIt:
    return MarkdownIt("commonmark", {"html": True}).enable("table")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def split_readme(text: str) -> tuple[str, str, list[tuple[str, str]]]:
    """The title, the text before the first section, and each section as (name, body)."""
    first, _, rest = text.partition("\n")
    if not first.startswith("# "):
        raise ValueError("README.md must open with its title")
    parts = re.split(r"^## (.+)\n", rest, flags=re.M)
    intro, sections = parts[0], list(zip(parts[1::2], parts[2::2]))
    return first[2:].strip(), intro.strip(), [(name.strip(), body.strip()) for name, body in sections]


def lead_and_rest(intro: str) -> tuple[str, str]:
    """The first sentence of the README, and the introduction without it."""
    first, _, others = intro.partition("\n\n")
    match = re.match(r"(.+?\.) (?=[A-Z])", first)
    if not match:
        raise ValueError("the README's first paragraph has no first sentence the page can open with")
    lead = match.group(1)
    if "](" in lead or "`" in lead:
        raise ValueError("the README's first sentence must be plain text to open the page")
    rest = first[match.end():]
    return lead, (rest + ("\n\n" + others if others else "")).strip()


def table_rows(table: str, md: MarkdownIt) -> list[list[str]]:
    """The cells of a Markdown table as their raw inline Markdown, header row first."""
    rows: list[list[str]] = []
    row: list[str] | None = None
    for token in md.parse(table):
        if token.type == "tr_open":
            row = []
        elif token.type == "inline" and row is not None:
            row.append(token.content)
        elif token.type == "tr_close" and row is not None:
            rows.append(row)
            row = None
    return rows


def steps(body: str, md: MarkdownIt) -> tuple[str, str]:
    """The status table as a list of steps, and the Markdown that follows the table."""
    lines = body.split("\n")
    end = next((i for i, line in enumerate(lines) if not line.startswith("|")), len(lines))
    if end == 0:
        raise ValueError("the Status section must open with its table")
    rows = table_rows("\n".join(lines[:end]), md)
    if not rows or rows[0] != STATUS_COLUMNS:
        raise ValueError(f"the status table's columns must be {STATUS_COLUMNS}")
    items = []
    for number, (step, work, status) in enumerate(rows[1:], start=1):
        if step != str(number):
            raise ValueError(f"the status table's step {step!r} is out of order")
        items.append(f'<li id="step-{number}">\n<h3>{md.renderInline(work)}</h3>\n'
                     f'<p>{md.renderInline(status)}</p>\n</li>\n')
    return '<ol class="steps" role="list">\n' + "".join(items) + "</ol>\n", "\n".join(lines[end:]).strip()


def pointer() -> str:
    """One paragraph in place of the sections the page links to."""
    links = [f'<a href="README.md#{slug(name)}">{name}</a>' for name in LINKED]
    names = ", ".join(links[:-1]) + " and " + links[-1]
    return ('<section id="commands" aria-labelledby="commands-title">\n'
            '<h2 id="commands-title">Data, training and measurements</h2>\n'
            "<p>The commands that download the data, train every run the protocol defines and "
            f"repeat each committed measurement are in the README, under {names}.</p>\n</section>\n")


def address(attribute: str, target: str, revision: str, figures: set[str]) -> str:
    """Where a link or an image of the README leads from the published page."""
    if target.startswith(("https://", "http://", "mailto:", "#")):
        return target
    if "," in target or " " in target:
        raise ValueError(f"the page handles one address per attribute, not {target!r}")
    if target.startswith("figures/") and "/" not in target.removeprefix("figures/"):
        name = target.removeprefix("figures/")
        figures.add(name)
        return name
    if attribute != "href":
        raise ValueError(f"the page copies only images from figures/, not {target!r}")
    return f"{REPOSITORY}/blob/{revision}/{target}"


def page_body(readme: str, revision: str) -> tuple[str, str, str, set[str]]:
    """The title, the lead and the HTML of the page's main part, with the figures it shows."""
    md = markdown()
    for old, new in REWORDED:
        readme = readme.replace(old, new)
    title, intro, sections = split_readme(readme)
    names = [name for name, _ in sections]
    for name in LEFT_OUT + (STATUS,):
        if name not in names:
            raise ValueError(f"README.md has no section {name!r}, which the page expects")
    lead, rest = lead_and_rest(intro)
    parts = [f'<div class="intro">\n{md.render(rest)}</div>\n']
    pointed = False
    for name, body in sections:
        if name in LEFT_OUT:
            if name in LINKED and not pointed:
                parts.append(pointer())
                pointed = True
            continue
        if name == STATUS:
            if body.count(DRAWING) != 1:
                raise ValueError("the Status section no longer says how the figure is drawn where it did")
            listed, after = steps(body.replace(DRAWING, ""), md)
            content = listed + md.render(after)
        else:
            content = md.render(body)
        parts.append(f'<section id="{slug(name)}" aria-labelledby="{slug(name)}-title">\n'
                     f'<h2 id="{slug(name)}-title">{html.escape(name)}</h2>\n{content}</section>\n')
    figures: set[str] = set()
    main = re.sub(r'(href|src|srcset)="([^"]+)"',
                  lambda m: f'{m[1]}="{address(m[1], m[2], revision, figures)}"', "".join(parts))
    main = main.replace("<pre>", '<pre tabindex="0">')
    return title, md.renderInline(lead), main, figures


def build(output: Path, revision: str, root: Path = ROOT) -> Path:
    """Write the page, its stylesheet, its script and the figures it shows into output."""
    shell = (root / "site" / "index.html").read_text(encoding="utf-8")
    marks = set(re.findall(r"\{\{\w+\}\}", shell))
    if marks != set(PLACEHOLDERS):
        raise ValueError(f"site/index.html must hold exactly the placeholders {PLACEHOLDERS}, not {sorted(marks)}")
    title, lead, main, figures = page_body((root / "README.md").read_text(encoding="utf-8"), revision)
    description = html.escape(html.unescape(re.sub(r"<[^>]+>", "", lead)), quote=True)
    values = {"{{title}}": html.escape(title), "{{description}}": description,
              "{{lead}}": lead, "{{readme}}": main.rstrip("\n")}
    # One pass, so text the README brings in is never read as a placeholder.
    page = re.sub(r"\{\{\w+\}\}", lambda m: values[m[0]], shell)
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(page, encoding="utf-8", newline="\n")
    for name in STATIC:
        shutil.copyfile(root / "site" / name, output / name)
    for name in sorted(figures):
        shutil.copyfile(root / "figures" / name, output / name)
    return output / "index.html"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "_site")
    args = parser.parse_args()
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
    build(args.output, revision)
    print(f"built {args.output} at {revision}")


if __name__ == "__main__":
    main()
