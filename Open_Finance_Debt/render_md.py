"""render_md.py — render a Markdown file (with LaTeX math) to PDF via headless Chromium.

Author: Pedro Feijo de Moraes

Companion to make_report.py's PDF step, but general-purpose: renders any Markdown file
(e.g. IDENTIFICATION.md) to a same-named PDF next to it. Math ($…$ and $$…$$) is protected
from the Markdown parser and typeset by MathJax v3 in the browser before printing.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/render_md.py ../../Drafts/Open_Fin/Open_Finance_Debt/IDENTIFICATION.md
    python Open_Finance_Debt/render_md.py <path-to.md> [-o out.pdf]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    ensure_module("markdown", __file__)
except Exception:
    pass

CSS = """
body{font-family:'Segoe UI',Arial,sans-serif;font-size:11px;color:#1a1a1a;max-width:900px;margin:0 auto;line-height:1.55;}
h1{font-size:22px;border-bottom:3px solid #005F78;padding-bottom:6px;color:#003845;}
h2{font-size:16px;color:#005F78;border-bottom:1px solid #ccc;padding-bottom:3px;margin-top:24px;}
h3{font-size:13px;color:#003845;}
h4{font-size:12px;color:#005F78;margin-top:14px;}
blockquote{border-left:3px solid #cfe0e6;margin:8px 0;padding:2px 10px;color:#444;}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:10px;}
th,td{border:1px solid #bbb;padding:4px 7px;text-align:left;vertical-align:top;}
th{background:#eef4f6;}
code{background:#f2f2f2;padding:1px 3px;border-radius:3px;font-size:10px;}
a{color:#005F78;}
hr{border:none;border-top:2px solid #cfe0e6;margin:22px 0;}
img{max-width:100%;height:auto;display:block;margin:10px auto;}
mjx-container{overflow-x:auto;overflow-y:hidden;max-width:100%;}
mjx-container[display="true"]{margin:8px 0;}
"""

# MathJax v3 (CDN) — inline $…$ and display $$…$$; signals completion via window.__mjxDone.
MATHJAX = """
<script>
window.MathJax = {
  tex: {inlineMath: [['$','$']], displayMath: [['$$','$$']], processEscapes: true},
  svg: {fontCache: 'global'},
  startup: { pageReady: () => MathJax.startup.defaultPageReady().then(() => { window.__mjxDone = true; }) }
};
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
"""


def _protect_math(text: str):
    """Replace $$…$$ and $…$ spans with inert tokens so Markdown leaves them alone."""
    store: list[str] = []

    def stash(m):
        store.append(m.group(0))
        return f"MJXSPAN{len(store) - 1}MJXEND"

    text = re.sub(r"\$\$.+?\$\$", stash, text, flags=re.DOTALL)     # display first
    text = re.sub(r"(?<!\$)\$(?!\$)[^\$\n]+?\$(?!\$)", stash, text)  # then inline
    return text, store


def _restore_math(html: str, store: list[str]) -> str:
    for i, raw in enumerate(store):
        html = html.replace(f"MJXSPAN{i}MJXEND", raw)
    return html


def build_html(md_text: str, title: str) -> str:
    import markdown as mdlib
    protected, store = _protect_math(md_text)
    body = mdlib.markdown(protected, extensions=["tables", "fenced_code", "sane_lists"])
    body = _restore_math(body, store)
    return (f"<html><head><meta charset='utf-8'><title>{title}</title>{MATHJAX}"
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def render(md_path: Path, pdf_path: Path) -> bool:
    html = build_html(md_path.read_text(encoding="utf-8"), md_path.stem)
    html_path = md_path.with_suffix(".render.html")
    html_path.write_text(html, encoding="utf-8")
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            b = pw.chromium.launch(headless=True)
            page = b.new_context().new_page()
            page.goto(html_path.as_uri(), wait_until="networkidle")
            try:                                        # wait for MathJax typeset to finish
                page.wait_for_function("window.__mjxDone === true", timeout=30000)
            except Exception:
                print("warning: MathJax completion signal not seen; printing anyway", file=sys.stderr)
            page.pdf(path=str(pdf_path), format="A4", print_background=True,
                     margin={"top": "16mm", "bottom": "16mm", "left": "14mm", "right": "14mm"})
            b.close()
        print(f"wrote {pdf_path}")
        return True
    except Exception as exc:
        print(f"PDF render failed: {exc}", file=sys.stderr)
        return False
    finally:
        html_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render a Markdown file (with LaTeX) to PDF.")
    ap.add_argument("md", help="path to the .md file")
    ap.add_argument("-o", "--out", help="output PDF path (default: same name, .pdf)")
    args = ap.parse_args()
    md_path = Path(args.md).resolve()
    if not md_path.exists():
        print(f"not found: {md_path}", file=sys.stderr); raise SystemExit(2)
    pdf_path = Path(args.out).resolve() if args.out else md_path.with_suffix(".pdf")
    ok = render(md_path, pdf_path)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
