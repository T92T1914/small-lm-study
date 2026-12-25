"""Draw the study's figures from the committed results files.

    python scripts/draw_figures.py fetch-fonts
    python scripts/draw_figures.py draw

`fetch-fonts` downloads Inter 4.1 from its official release on GitHub and
keeps its three static faces in `data/fonts/`, or in `SLM_FONT_DIR` when that
is set, after checking the archive and each face against the hashes pinned in
`src/slm/figures.py`. `draw` draws every figure in both editions into
`figures/` as PNG and SVG, refuses to write one whose labels leave the canvas
or overlap, and writes a receipt beside each figure with the hashes of its
source, the renderer, the fonts and every output. `check` compares the
committed receipts with the files and exits 1 on any difference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slm import figures  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["fetch-fonts", "draw", "check"])
    parser.add_argument("--font-dir", type=Path, default=None, help="where the Inter faces are kept")
    args = parser.parse_args(argv)
    font_dir = args.font_dir or figures.font_dir_from_env()

    if args.command == "fetch-fonts":
        for path in figures.fetch_fonts(font_dir):
            print(f"kept {path}")
        return 0
    if args.command == "draw":
        for name, doc in figures.draw_all(font_dir).items():
            for rel in doc["outputs"]:
                print(f"{name}: wrote {rel}")
        return 0
    failed = False
    for receipt_path in sorted(figures.FIGURES_DIR.glob("*.receipt.json")):
        errors = figures.receipt_errors(json.loads(receipt_path.read_text(encoding="utf-8")))
        for error in errors:
            print(f"{receipt_path.name}: {error}")
        failed |= bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
