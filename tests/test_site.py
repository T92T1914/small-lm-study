"""The project site is built from the README and follows the rules of the other sites.

The page's title reads `<project> | Trinidy Farris`, and its header names the
project and says in one sentence what it is before the navigation and the
appearance control. Every number on the page is one the README states, and
tests/test_readme_numbers.py checks every number in the README's prose against
the committed records, so the page cannot show a number the README does not.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

from slm.protocol import REPO_ROOT

REVISION = "0123456789abcdef0123456789abcdef01234567"
BLOB = f"https://github.com/T92T1914/small-lm-study/blob/{REVISION}/"
# The Clair and Obscur family roles the stylesheet uses, from tokens.json 0.1.1 of
# clair-obscur-themes at 7a57fe750ff50205a17e1d342106a0d3f2777159.
FAMILY = {
    "obscur": {"canvas": "#090909", "panel": "#151515", "text": "#f4f4f4", "muted": "#bcbcbc",
               "divider": "#494949", "control": "#252525", "accent": "#b3c8d8", "focus": "#c2d7e6",
               "code": "#111111"},
    "clair": {"canvas": "#f8f7f3", "panel": "#fdfcf8", "text": "#242424", "muted": "#595854",
              "divider": "#b8b6ae", "control": "#ecebe6", "accent": "#365f78", "focus": "#315977",
              "code": "#eeece5"},
}


def load_builder():
    spec = importlib.util.spec_from_file_location("build_site", REPO_ROOT / "scripts" / "build_site.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_site"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules["build_site"]
    return module


builder = load_builder()


class Page(HTMLParser):
    """The parts of a built page the tests read."""

    def __init__(self, text: str):
        super().__init__(convert_charrefs=True)
        self.html = text
        self.order: list[str] = []  # landmarks and controls in document order
        self.addresses: list[str] = []
        self.ids: set[str] = set()
        self.visible: list[str] = []
        self.alts: list[str] = []
        self.description = ""
        self.title = ""
        self.h1 = ""
        self.lead = ""
        self.steps: list[str] = []
        self._stack: list[str] = []
        self._capture: str | None = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag not in ("meta", "link", "img", "source", "br"):
            self._stack.append(tag)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for name in ("href", "src", "srcset"):
            if name in attrs and tag != "link":
                self.addresses.append(attrs[name])
        if tag == "link" and attrs.get("rel") == "stylesheet":
            self.addresses.append(attrs["href"])
        if tag == "script" and "src" in attrs:
            self.addresses.append(attrs["src"])
        if tag == "img":
            self.alts.append(attrs.get("alt", ""))
        if tag == "meta" and attrs.get("name") == "description":
            self.description = attrs["content"]
        if tag in ("header", "nav", "main", "footer", "select") or attrs.get("class") == "appearance-control":
            self.order.append(attrs.get("class") or tag)
        if tag == "title":
            self._capture = "title"
        elif tag == "h1":
            self._capture = "h1"
        elif tag == "p" and attrs.get("class") == "lead" and "main" not in self._stack:
            self._capture = "lead"
        elif tag == "h3" and "ol" in self._stack:
            self.steps.append("")
            self._capture = "step"

    def handle_endtag(self, tag):
        if self._stack and self._stack[-1] == tag:
            self._stack.pop()
        if tag in ("title", "h1", "p", "h3"):
            self._capture = None

    def handle_data(self, data):
        if "head" in self._stack and "title" not in self._stack:
            return
        if "script" in self._stack or "style" in self._stack:
            return
        if self._capture == "title":
            self.title += data
            return
        self.visible.append(data)
        if self._capture == "h1":
            self.h1 += data
        elif self._capture == "lead":
            self.lead += data
        elif self._capture == "step":
            self.steps[-1] += data

    @property
    def text(self) -> str:
        return " ".join(" ".join(self.visible).split())


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    output = tmp_path_factory.mktemp("site")
    builder.build(output, REVISION)
    return output


@pytest.fixture(scope="module")
def page(built) -> Page:
    return Page((built / "index.html").read_text(encoding="utf-8"))


def readme() -> str:
    return (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def numbers(text: str) -> list[str]:
    return [m.rstrip(".,") for m in re.findall(r"\d[\d,.]*", text)]


def shell() -> str:
    return (REPO_ROOT / "site" / "index.html").read_text(encoding="utf-8")


def build_with_shell(tmp_path: Path, shell_text: str) -> Page:
    root = copy_root(tmp_path, readme())
    (root / "site" / "index.html").write_text(shell_text, encoding="utf-8")
    return Page(builder.build(tmp_path / "out", REVISION, root=root).read_text(encoding="utf-8"))


# Each check returns what is wrong, so a planted fault can show that it catches it.

def header_problems(page: Page, readme_text: str) -> list[str]:
    title = readme_text.splitlines()[0].removeprefix("# ")
    first_paragraph = readme_text.split("\n\n")[1]
    problems = []
    if page.title != f"{title} | Trinidy Farris":
        problems.append(f"title {page.title!r}")
    if page.h1 != title:
        problems.append(f"heading {page.h1!r}")
    if page.order[:4] != ["site-head", "nav", "appearance-control", "select"]:
        problems.append(f"the header is not first: {page.order}")
    if not (first_paragraph.startswith(page.lead + " ") and page.lead.endswith(".") and ". " not in page.lead):
        problems.append(f"the lead is not the README's first sentence alone: {page.lead!r}")
    if not page.lead.startswith(title + " is "):
        problems.append("the lead does not open on what the project is")
    if page.description != page.lead:
        problems.append("the description differs from the lead")
    return problems


def unsourced_numbers(page: Page, readme_text: str) -> list[str]:
    """Numbers on the page, compared whole, that the README never states."""
    stated = set(numbers(readme_text))
    shown = numbers(page.text) + numbers(" ".join(page.alts)) + numbers(page.description)
    return [n for n in shown if n not in stated]


NOTES = ("draw_figures", "build_site", "_site", "this README", "This README", "this repository",
         "This repository", "drawn from the results file by")


def build_notes(page: Page) -> list[str]:
    return [note for note in NOTES if note in page.text]


def address_problems(page: Page, built: Path) -> list[str]:
    problems = []
    for address in page.addresses:
        if address.startswith("#"):
            ok = address[1:] in page.ids
        elif address.startswith("https://github.com/T92T1914/small-lm-study/blob/"):
            ok = address.startswith(BLOB) and (REPO_ROOT / address.removeprefix(BLOB).split("#")[0]).exists()
        elif address.startswith("https://"):
            ok = True
        else:
            ok = "/" not in address and (built / address).is_file()
        if not ok:
            problems.append(address)
    return problems


def lock_pin(package: str) -> str:
    text = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(package)}==(\S+)", text, re.M)
    assert match, package
    return match.group(1)


def workflow_text() -> str:
    return (REPO_ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")


def workflow_problems(text: str) -> list[str]:
    workflow = yaml.safe_load(text)
    steps = [step.get("run", "") for step in workflow["jobs"]["build"]["steps"]]
    triggers = workflow[True] if True in workflow else workflow["on"]
    deploy = workflow["jobs"]["deploy"]
    checks = {
        "packages at the locked versions":
            f"python -m pip install markdown-it-py=={lock_pin('markdown-it-py')} mdurl=={lock_pin('mdurl')}" in steps,
        "the builder": "python scripts/build_site.py --output _site" in steps,
        "a build on pull requests": "pull_request" in triggers,
        "a build on main": triggers["push"]["branches"] == ["main"],
        "a deploy only from main":
            deploy["if"] == "github.ref == 'refs/heads/main' && github.event_name != 'pull_request'",
        "deploy permissions only": deploy["permissions"] == {"pages": "write", "id-token": "write"},
        "a started deploy is never cancelled": workflow["concurrency"]["cancel-in-progress"] is False,
    }
    return [name for name, ok in checks.items() if not ok]


def stylesheet() -> str:
    return (REPO_ROOT / "site" / "style.css").read_text(encoding="utf-8")


def css_problems(css: str) -> list[str]:
    blocks = {selector: dict(re.findall(r"--(\w+):(#[0-9a-f]{6})", body))
              for selector, body in re.findall(r"(:root[^{]*)\{(color-scheme:\w+;[^}]*)\}", css)}
    expected = {":root": FAMILY["obscur"],
                ':root[data-appearance="clair"],:root[data-appearance="auto"]': FAMILY["clair"],
                ':root[data-appearance="auto"]': FAMILY["obscur"]}
    problems = [selector for selector, roles in expected.items() if blocks.get(selector) != roles]
    if "7a57fe750ff50205a17e1d342106a0d3f2777159" not in css:
        problems.append("the theme revision is not named")
    return problems


def test_title_and_header_follow_the_other_sites(page):
    assert header_problems(page, readme()) == []


HEADER = '  <header class="site-head">\n    <h1>{{title}}</h1>\n    <p class="lead">{{lead}}</p>\n  </header>\n'


def header_after_controls(text: str) -> str:
    """The shell with its header moved below the navigation and the appearance control."""
    return text.replace(HEADER, "").replace('  <main id="main">', HEADER + '  <main id="main">')


@pytest.mark.parametrize("plant", [
    lambda text: text.replace("{{title}} | Trinidy Farris", "{{title}} by Trinidy Farris"),
    header_after_controls,
    lambda text: text.replace('content="{{description}}"', 'content="A study. {{description}}"'),
], ids=["title", "order", "description"])
def test_a_shell_that_breaks_the_header_rule_is_caught(tmp_path, plant):
    planted = plant(shell())
    assert planted != shell()
    assert header_problems(build_with_shell(tmp_path, planted), readme()) != []


@pytest.mark.parametrize("mark", builder.PLACEHOLDERS)
def test_a_shell_without_a_placeholder_fails_the_build(tmp_path, mark):
    with pytest.raises(ValueError):
        build_with_shell(tmp_path, shell().replace(mark, ""))


def test_the_page_keeps_every_section_but_the_ones_it_links_or_leaves_out(page):
    sections = re.findall(r"^## (.+)$", readme(), flags=re.M)
    kept = [builder.slug(name) for name in sections if name not in builder.LEFT_OUT]
    shown = [i for i in re.findall(r'<section id="([^"]+)"', page.html) if i != "commands"]
    assert shown == kept
    for name in builder.LINKED:
        assert f'{BLOB}README.md#{builder.slug(name)}">{name}</a>' in page.html


def test_every_row_of_the_status_table_is_a_step(page):
    status = readme().split("## Status\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in status.splitlines() if re.match(r"^\| \d+ \|", line)]
    works = [re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", row.split(" | ")[1]).replace("`", "") for row in rows]
    assert page.steps == works
    assert [f"step-{n}" in page.ids for n in range(1, len(rows) + 1)] == [True] * len(rows)
    assert '<ol class="steps" role="list">' in page.html


def test_every_number_on_the_page_is_one_the_readme_states(page):
    assert numbers(page.text), "the page shows no number at all, so this test reads the wrong text"
    assert unsourced_numbers(page, readme()) == []


@pytest.mark.parametrize("planted, caught", [
    ("The main run reached a loss of 3.17.", ["3.17"]),
    ("The first sweep run reached 4.86.", ["4.86"]),
    ("The card reached 157 TFLOPS.", ["157"]),
])
def test_a_planted_number_is_caught(page, planted, caught):
    assert unsourced_numbers(Page(page.html.replace("</main>", f"<p>{planted}</p></main>")), readme()) == caught


def shell_numbers(text: str) -> list[str]:
    """Numbers in the words of the shell itself, outside its tags and placeholders."""
    return numbers(re.sub(r"<[^>]+>|\{\{\w+\}\}", " ", text.split("<body>", 1)[1]))


def test_the_shell_and_the_builders_own_words_hold_no_number():
    assert shell_numbers(shell()) == []
    assert numbers(re.sub(r"<[^>]+>", " ", builder.pointer())) == []
    assert shell_numbers(shell().replace("More projects", "More projects since 2026")) == ["2026"]


def test_the_page_holds_no_note_on_how_it_or_its_figures_are_built(page):
    assert "this README" in readme() and "this repository" in readme()
    assert build_notes(page) == []
    planted = Page(page.html.replace("</main>", "<p>A test reads this README.</p></main>"))
    assert build_notes(planted) == ["this README"]


def test_every_address_is_absolute_an_anchor_or_a_built_file(page, built):
    assert page.addresses, "the page holds no address, so this test reads the wrong text"
    assert address_problems(page, built) == []


@pytest.mark.parametrize("change", [
    (f"{BLOB}PROTOCOL.md", "https://github.com/T92T1914/small-lm-study/blob/main/PROTOCOL.md"),
    ('src="throughput-wide.png"', 'src="figures/throughput-wide.png"'),
    ('href="#main"', 'href="#top"'),
])
def test_a_wrong_address_is_caught(page, built, change):
    old, new = change
    assert old in page.html
    assert address_problems(Page(page.html.replace(old, new, 1)), built) != []


def test_the_figures_are_the_committed_files(built):
    shown = sorted(p.name for p in built.glob("*.png"))
    assert shown, "the page shows no figure"
    for name in shown:
        assert (built / name).read_bytes() == (REPO_ROOT / "figures" / name).read_bytes()


def test_the_build_is_reproducible(built, tmp_path):
    builder.build(tmp_path, REVISION)
    for path in built.iterdir():
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name


def copy_root(tmp_path: Path, readme_text: str) -> Path:
    root = tmp_path / "root"
    shutil.copytree(REPO_ROOT / "site", root / "site")
    shutil.copytree(REPO_ROOT / "figures", root / "figures")
    (root / "README.md").write_text(readme_text, encoding="utf-8")
    return root


def test_an_ampersand_in_the_lead_is_escaped_once(tmp_path):
    first = "a set of five measured experiments"
    assert first in readme()
    root = copy_root(tmp_path, readme().replace(first, "a set of five measured experiments & checks", 1))
    page = Page(builder.build(tmp_path / "out", REVISION, root=root).read_text(encoding="utf-8"))
    assert "& checks" in page.lead and page.description == page.lead


def test_text_the_readme_brings_in_is_never_read_as_a_placeholder(tmp_path):
    root = copy_root(tmp_path, readme().replace("## Hardware\n", "## Hardware\n\nThe word {{lead}} stays.\n\n", 1))
    page = builder.build(tmp_path / "out", REVISION, root=root).read_text(encoding="utf-8")
    assert "The word {{lead}} stays." in page


def test_a_shell_with_an_unknown_placeholder_fails_the_build(tmp_path):
    with pytest.raises(ValueError):
        build_with_shell(tmp_path, shell().replace("</footer>", "{{date}}</footer>"))


@pytest.mark.parametrize("change", [
    ("## Training\n", "## Runs\n"),
    (builder.DRAWING, " The figure comes from the results file."),
    ("| Step | Work | Status |", "| Step | Task | Status |"),
    ("| 2 |", "| 3 |"),
    ('srcset="figures/throughput-narrow.png"', 'srcset="docs/throughput-narrow.png"'),
    ('src="figures/throughput-wide.png"', 'src="figures/old/throughput-wide.png"'),
])
def test_a_readme_the_page_cannot_follow_fails_the_build(tmp_path, change):
    old, new = change
    assert old in readme()
    root = copy_root(tmp_path, readme().replace(old, new, 1))
    with pytest.raises(ValueError):
        builder.build(tmp_path / "out", REVISION, root=root)


def test_the_workflow_builds_with_the_locked_packages_and_deploys_only_from_main():
    assert workflow_problems(workflow_text()) == []


@pytest.mark.parametrize("change", [
    ("markdown-it-py==4.4.0", "markdown-it-py==4.3.0"),
    ("if: github.ref == 'refs/heads/main' && github.event_name != 'pull_request'", "if: always()"),
    ("  pull_request:\n", ""),
    ("cancel-in-progress: false", "cancel-in-progress: true"),
])
def test_a_workflow_change_that_breaks_a_rule_is_caught(change):
    old, new = change
    assert old in workflow_text()
    assert workflow_problems(workflow_text().replace(old, new, 1)) != []


def test_the_stylesheet_uses_the_pinned_family_roles():
    assert css_problems(stylesheet()) == []
    drifted = stylesheet().replace("--accent:#b3c8d8", "--accent:#b3c8d9", 1)
    assert css_problems(drifted) == [":root"]
