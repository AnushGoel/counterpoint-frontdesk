#!/usr/bin/env python3
"""Render the technical report and system design document to PDF.

    python tools/build_report_pdf.py            # both documents
    python tools/build_report_pdf.py --report   # just the technical report

Requires pandoc with a LaTeX engine (xelatex). On Debian/Ubuntu:

    sudo apt install pandoc texlive-xetex texlive-fonts-recommended

If pandoc is unavailable, the Markdown sources in docs/ are the primary
artefacts and render acceptably in GitHub, VS Code or any Markdown viewer;
the PDF is a convenience for submission, not the source of truth.

A note on layout. APA 7 prescribes double spacing for manuscripts, which would
push this report past forty pages and well beyond the brief's limit. We follow
APA for *citation and reference style*, which is what was asked for, and use
single-spaced technical report layout for the page budget.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"

DOCUMENTS = {
    "report": (DOCS / "technical_report.md", DOCS / "technical_report.pdf", True),
    "design": (DOCS / "system_design.md", DOCS / "system_design.pdf", False),
}

# DejaVu carries the box-drawing and geometric shapes used in the architecture
# diagrams and the interface wireframes; most serif faces do not, and the
# diagrams come out as tofu.
PANDOC_BASE = [
    "--pdf-engine=xelatex",
    "-V", "geometry:margin=1in",
    "-V", "fontsize=11pt",
    "-V", "mainfont=DejaVu Serif",
    "-V", "sansfont=DejaVu Sans",
    "-V", "monofont=DejaVu Sans Mono",
    "-V", "monofontoptions=Scale=0.70",
    "-V", "colorlinks=true",
    "-V", "linkcolor=[HTML]{1A5AA3}",
    "-V", "urlcolor=[HTML]{1A5AA3}",
    "--highlight-style=tango",
]


def build(source: Path, target: Path, with_toc: bool) -> bool:
    if not source.exists():
        print(f"  missing source: {source}", file=sys.stderr)
        return False

    command = ["pandoc", str(source), "-o", str(target), *PANDOC_BASE]
    if with_toc:
        command += ["--toc", "--toc-depth=2"]

    completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
    if completed.returncode != 0:
        print(completed.stderr[-2000:], file=sys.stderr)
        return False

    size_kb = target.stat().st_size / 1024
    pages = page_count(target)
    suffix = f", {pages} pages" if pages else ""
    print(f"  {target.relative_to(REPO_ROOT)}  ({size_kb:.0f} KB{suffix})")
    return True


def page_count(pdf: Path) -> int | None:
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        return len(PdfReader(str(pdf)).pages)
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="only the technical report")
    parser.add_argument("--design", action="store_true", help="only the system design doc")
    args = parser.parse_args()

    if shutil.which("pandoc") is None:
        print(
            "pandoc not found. The Markdown sources in docs/ are the primary\n"
            "artefacts; install pandoc and a LaTeX engine to render PDFs:\n"
            "  sudo apt install pandoc texlive-xetex texlive-fonts-recommended",
            file=sys.stderr,
        )
        return 1

    selected = [k for k in ("report", "design")
                if getattr(args, k) or not (args.report or args.design)]
    print("Rendering:")
    ok = all(build(*DOCUMENTS[key]) for key in selected)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
