"""utils/report_section.py — let an analysis script write its results block straight into the
single merged report REPORT_OPFIN.md, automatically.

Each analysis calls ``update_section(key, body)``; the body (markdown, incl. its own ``#### heading``)
is inserted or replaced in-place between ``<!-- AUTO:key -->`` / ``<!-- /AUTO:key -->`` markers in
REPORT_OPFIN.md (Part II). New blocks are inserted just above the ``<!-- AUTO-RESULTS-SLOT -->``
anchor, so running the scripts in order (analysis_1..12) lays the subsections out in order.
Re-running a script replaces only its own block — the hand-written Part II prose, the descriptive
Part I, and the curated verdict are never touched.

REPORT_OPFIN.md is the single self-contained deliverable; it is bootstrapped by ``make_report.py``
(which also owns the generated Part I / appendix regions). If it doesn't exist yet, run
``make_report.py`` first — ``update_section`` is a no-op on a missing target.

This replaces the old per-script ``aX_results.md`` files and the separate IDENTIFICATION.md.
"""
from __future__ import annotations

import re
from pathlib import Path

from utils import paths

IDENT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "REPORT_OPFIN.md"
SLOT = "<!-- AUTO-RESULTS-SLOT -->"


def update_section(key: str, body: str, path: Path = IDENT) -> None:
    """Insert/replace the AUTO:key block in IDENTIFICATION.md with `body` (markdown)."""
    if not path.exists():
        return
    beg, end = f"<!-- AUTO:{key} -->", f"<!-- /AUTO:{key} -->"
    block = f"{beg}\n{body.strip()}\n{end}"
    text = path.read_text(encoding="utf-8")
    if beg in text and end in text:
        text = re.sub(re.escape(beg) + r".*?" + re.escape(end), lambda _: block, text, flags=re.DOTALL)
    elif SLOT in text:
        text = text.replace(SLOT, f"{block}\n\n{SLOT}")
    else:
        text = text.rstrip() + f"\n\n{block}\n"
    path.write_text(text, encoding="utf-8")
