"""net_paper_text.py — sentence case for the text of PAPER figures (handoff Part S).

Pedro (2026-11-22): titles, axis labels, legend entries and text tick labels of the
paper figures are capitalized like the start of a sentence; acronyms keep their capitals;
variable-style labels ("consent-mgmt") become words ("Consent management").

`apply(fig, fname)` is called by every figure producer just before `net_paper.prepare`.
It does nothing outside --paper, so report figures are byte-identical. Under --paper it
rewrites, on every axes of the figure: the titles, the axis labels, the legend entries
(axes and figure legends), the tick labels that contain letters, and in-axes text
annotations. Mathematical text ($...$) is never touched. Institution names are protected
as whole phrases (net_names.DISPLAY), as are the proper nouns in PROPER.

Word rule, outside protected spans: a token that is all capitals (two letters or more),
contains a digit, or has a capital after its first letter (PageRank, PicPay) is kept;
a one-letter token is kept; a token in PROPER is printed in its canonical form; every
other word is lower-cased. Then the first letter of the label (after a leading panel
letter such as "(a) ") is capitalized.

Set NET_PAPER_TEXT_LOG to a csv path to append one row per changed label:
figure, element, old, new.
"""
from __future__ import annotations

import csv
import os
import re

import net_names
import net_paper

# Variable-style labels (endpoint semantic categories, API ids, panel keys) -> words.
# Matched on the whole label after stripping; the sentence rule does not apply to them.
VARIABLE: dict[str, str] = {
    "accounts": "Accounts",
    "cards": "Cards",
    "consent-mgmt": "Consent management",
    "credit-detail": "Credit detail",
    "credit-browsing": "Credit browsing",
    "identity": "Identity",
    "investments": "Investments",
    "payments": "Payments",
    "misc": "Other",
    "unknown": "Unknown",
    "k institutions removed (whole node, both directions)":
        "Institutions removed, k (whole node, both directions)",
}

PROPER = {w.lower(): w for w in (
    "Borgatti", "Everett", "Craig", "Peter", "Fagiolo", "Squartini", "Louvain", "Selic",
    "Pix", "Brazil", "Brazilian", "Open", "Finance", "Brasil", "Kaplan", "Meier",
    "Herfindahl", "Hirschman", "Gini", "Poisson", "Pearson", "Spearman", "Mercado",
    "Pago", "Nubank", "June", "July", "May", "April", "March", "January", "February",
    "August", "September", "October", "November", "December", "Monday", "Friday",
    "Wednesday", "Bonferroni", "Wald", "Jaccard",
)}
# "Open Finance" is a proper noun only as a phrase; "open" alone is a word.
PROPER_PHRASES = ["Open Finance", "Open Finance Brasil", "Craig–von Peter",
                  "Craig-von Peter", "Borgatti–Everett", "Borgatti-Everett",
                  "Herfindahl-Hirschman", "Kaplan-Meier", "Kaplan–Meier"]
for _w in ("open", "finance", "brasil"):
    PROPER.pop(_w, None)

_PHRASES = sorted(set(net_names.DISPLAY.values()) | set(PROPER_PHRASES), key=len,
                  reverse=True)
_WORD = re.compile(r"[^\W\d_][\w'’.]*", re.UNICODE)
_MATH = re.compile(r"(\$[^$]*\$)")
_PANEL = re.compile(r"^(\s*\([a-z]\)\s*)")


def _keep(w: str) -> bool:
    core = w.strip(".'’")
    if len(core) <= 1:
        return True
    if any(ch.isdigit() for ch in core):
        return True
    letters = [ch for ch in core if ch.isalpha()]
    if len(letters) >= 2 and all(ch.isupper() for ch in letters):
        return True
    return any(ch.isupper() for ch in core[1:])


def _words(seg: str) -> str:
    def one(m: re.Match) -> str:
        w = m.group(0)
        if _keep(w):
            return w
        stem = w.rstrip(".'’")
        if stem.lower() in PROPER:
            return PROPER[stem.lower()] + w[len(stem):]
        return w.lower()
    return _WORD.sub(one, seg)


def sentence(s: str) -> str:
    """Sentence case for one label (see module docstring)."""
    if not s or not any(ch.isalpha() for ch in s):
        return s
    key = s.strip()
    if key in VARIABLE:
        return s.replace(key, VARIABLE[key])
    out = []
    for part in _MATH.split(s):
        if part.startswith("$") and part.endswith("$") and len(part) > 1:
            out.append(part)
            continue
        # protect phrases with placeholders, case-sensitive (they are already right)
        keep: list[str] = []

        def hold(m: re.Match) -> str:
            keep.append(m.group(0))
            return f"\x00{len(keep) - 1}\x00"
        for ph in _PHRASES:
            part = re.sub(rf"(?<![\w]){re.escape(ph)}(?![\w])", hold, part)
        part = _words(part)
        part = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], part)
        out.append(part)
    res = "".join(out)
    # capitalize the first letter after an optional panel letter and outside math
    m = _PANEL.match(res)
    head, body = (m.group(1), res[m.end():]) if m else ("", res)
    # Capitalize only when the label OPENS with a word: "10th percentile" and "2026Q2"
    # open with a number, and "n=38" or "k = 3" open with a symbol, so they stay as is.
    lead = len(body) - len(body.lstrip(" \"'“‘"))
    first = _WORD.match(body, lead)
    if first and first.start() == lead and not re.match(r"[^\W\d_]\s*=", body[lead:]):
        body = body[:lead] + body[lead].upper() + body[lead + 1:]
    return head + body


def _log(fname: str, element: str, old: str, new: str) -> None:
    path = os.environ.get("NET_PAPER_TEXT_LOG")
    if not path or old == new:
        return
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([fname, element, old, new])


def _set(t, fname: str, element: str) -> None:
    old = t.get_text()
    new = sentence(old)
    if new != old:
        t.set_text(new)
    _log(fname, element, old, new)


def apply(fig, fname: str) -> None:
    """Sentence-case every text element of a paper figure in place (no-op in report)."""
    if not net_paper.is_paper():
        return
    fig.canvas.draw()                     # materialize tick labels from their formatters
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title):
            _set(t, fname, "title")
        _set(ax.xaxis.label, fname, "x label")
        _set(ax.yaxis.label, fname, "y label")
        leg = ax.get_legend()
        if leg is not None:
            _set(leg.get_title(), fname, "legend title")
            for t in leg.get_texts():
                _set(t, fname, "legend")
        for t in ax.texts:
            _set(t, fname, "annotation")
        for axis, name in ((ax.xaxis, "x tick"), (ax.yaxis, "y tick")):
            labels = axis.get_ticklabels()
            texts = [t.get_text() for t in labels]
            if not any(any(ch.isalpha() for ch in s) for s in texts):
                continue
            new = [sentence(s) for s in texts]
            if new != texts:
                axis.set_ticks(axis.get_ticklocs())
                axis.set_ticklabels(new)
                for a, b in zip(texts, new):
                    _log(fname, name, a, b)
    for leg in fig.legends:
        _set(leg.get_title(), fname, "legend title")
        for t in leg.get_texts():
            _set(t, fname, "legend")
