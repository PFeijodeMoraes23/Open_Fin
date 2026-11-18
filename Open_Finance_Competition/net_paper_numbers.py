"""Paper number macros for the Open Finance network paper (handoff H1, 2026-11-17).

`make_network_report.py` calls `register(key, value, kind, source)` at the site that prints
each number, with the same variable the report prints, and under `--numbers` calls
`write(out_dir)`, which writes two files next to V_Main.tex:

* `paper_numbers.md`          one row per id: id | value | kind | source | status
* `paper_numbers_macros.tex`  `\\PNd` definitions read by `\\pn[format]{key}`

The macro preamble and the number formats are copied from the thesis generator
(`Egan_et_al_2025_Rep/make_paper_numbers.py`: TEX_HEADER, tex_formats, _tex_num, num_words),
read only. No key and no file is shared with the thesis. Two additions, both for kinds the
thesis does not have: a count also gets format `0` (= the default), and a date also gets
`long` ("June 26, 2026"), because the paper prints dates in words.

Kinds: `share` (a fraction; `p0`-`p2` give percent), `percent` (already in percent units),
`count` (an integer), `real`, `date` (ISO yyyy-mm-dd), `label` (text, e.g. 2025Q3).
The files carry no timestamp, so a rerun on unchanged panels is byte-identical.
"""
from __future__ import annotations

import math
from pathlib import Path

KINDS = ("share", "percent", "count", "real", "date", "label")
PAPER_NUMBERS: dict[str, dict] = {}
PH = {"transactional-data": "td", "payment-initiation": "pi", "open-data": "od"}

_TEX_SPECIALS = str.maketrans({c: "\\" + c for c in "#$%&_{}"} |
                              {"\\": r"\textbackslash{}", "^": r"\^{}", "~": r"\~{}"})
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
_MONTHS = ("January February March April May June July August September October November "
           "December").split()
# "4" and "p3" are additions to the thesis set (HHI prints 4 decimals; shares near 0)
FLOAT_FORMATS = ("0", "1", "2", "3", "4", "a0", "a1", "a2", "a3", "p0", "p1", "p2", "p3",
                 "w", "w10")


def register(key: str, value, kind: str, source: str, status: str = "final") -> None:
    """Record one paper number. Registering a key twice must give the same value."""
    if kind not in KINDS:
        raise ValueError(f"{key}: unknown kind {kind!r}")
    if kind == "count":
        value = int(value)
    elif kind in ("share", "percent", "real"):
        value = float(value)
    else:
        value = str(value)
    old = PAPER_NUMBERS.get(key)
    if old is not None and old["value"] != value:
        raise ValueError(f"{key} registered twice with different values: "
                         f"{old['value']!r} ({old['source']}) vs {value!r} ({source})")
    PAPER_NUMBERS[key] = {"value": value, "kind": kind, "source": source, "status": status}


# ---- formats, copied from the thesis generator --------------------------------------

def tex_escape(s) -> str:
    return str(s).translate(_TEX_SPECIALS)


def num_words(n: int):
    if not 0 <= n <= 100:
        return None
    if n == 100:
        return "one hundred"
    if n < 20:
        return _ONES[n]
    t, o = divmod(n, 10)
    return _TENS[t] + (f"-{_ONES[o]}" if o else "")


def _fmt_d(x: float, d: int) -> str:
    s = f"{x:,.{d}f}"
    return s[1:] if s.startswith("-") and float(s.replace(",", "")) == 0.0 else s


def _tex_num(s: str) -> str:
    neg = s.startswith("-")
    if not neg and "," not in s:
        return s
    body = (s[1:] if neg else s).replace(",", "{,}")
    return r"\ensuremath{" + ("{-}" if neg else "") + body + "}"


def _half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def _long_date(iso: str) -> str:
    y, m, d = iso[:10].split("-")
    return f"{_MONTHS[int(m) - 1]} {int(d)}, {y}"


def tex_formats(x, kind: str) -> dict:
    """{format: TeX body}; '' is the default (3 decimals, counts as integers)."""
    if kind in ("date", "label"):
        out = {"": tex_escape(x)}
        if kind == "date":
            out["long"] = _long_date(x)
        return out
    if kind == "count":
        out = {"": _tex_num(f"{x:,}"), "0": _tex_num(f"{x:,}")}
        if num_words(abs(x)) is not None:
            out["w"] = num_words(abs(x))
        w10 = num_words(10 * _half_up(abs(x) / 10))
        if w10 is not None:
            out["w10"] = w10
        return out
    out = {"": _tex_num(_fmt_d(x, 3))}
    for f in FLOAT_FORMATS:
        if f in ("w", "w10"):
            n = 10 * _half_up(abs(x) / 10) if f == "w10" else _half_up(abs(x))
            body = num_words(n)
        else:
            k, d = (f[0], int(f[1])) if len(f) == 2 else ("", int(f))
            y = abs(x) if k == "a" else 100.0 * x if k == "p" else x
            body = _tex_num(_fmt_d(y, d))
        if body is not None:
            out[f] = body
    return out


def _pdf_text(x, kind: str) -> str:
    if kind == "count":
        return f"{x:,}"
    if kind in ("date", "label"):
        return tex_escape(x)
    return _fmt_d(x, 3)


TEX_HEADER = r"""% paper_numbers_macros.tex -- GENERATED by Open_Finance_Competition/make_network_report.py --numbers.
% Do not edit. Network panels cut at {asof} (NET_ASOF). Format copied from the thesis file.
% \input this file in the preamble, after xcolor and hyperref.
%
% \pn{{key}}       the number as the tables print it: 3 decimals, counts as integers.
%                  Keys are the ids of paper_numbers.md.
% \pn[d]{{key}}    d = 0, 1, 2, 3, 4 decimals
% \pn[ad]{{key}}   the absolute value at d decimals
% \pn[pd]{{key}}   100 x the value at d decimals, a share as percent
% \pn[w]{{key}}    |value| rounded to an integer, in words (0-100)
% \pn[w10]{{key}}  |value| rounded to tens, in words
% \pn[long]{{key}} a date in words: June 26, 2026
% A negative number carries a math minus in text and in math alike. \pn is robust (safe in
% captions); keep it out of section titles (a bookmark shows the 3-decimal value at best).
% A pending, dropped or missing number and an unknown format print a red ?? with a LaTeX
% warning. \PNshowpendingtrue (after \input) shows the provisional value of a pending number in red.
\providecommand{{\PNwarn}}[1]{{\mbox{{\bfseries\color{{red}}??}}\PackageWarning{{paper-numbers}}{{Missing or pending paper number: #1}}}}
\newif\ifPNshowpending
\providecommand{{\PNpending}}[2]{{\ifPNshowpending{{\color{{red}}#2}}\PackageWarning{{paper-numbers}}{{Provisional value shown for the pending paper number #1}}\else\PNwarn{{#1}}\fi}}
\providecommand{{\PNd}}[3]{{\expandafter\def\csname pn@#1@#2\endcsname{{#3}}}}
\DeclareRobustCommand{{\pn}}[2][]{{\ifcsname pn@#2@#1\endcsname\csname pn@#2@#1\endcsname\else\ifcsname pn@#2@\endcsname\PNwarn{{#2 [#1]: no such format for this number}}\else\PNwarn{{#2}}\fi\fi}}
\providecommand{{\PNpdf}}[1]{{\ifcsname pn@#1@pdf\endcsname\csname pn@#1@pdf\endcsname\else ??\fi}}
\def\PNpdfgobble#1#{{\PNpdf}}
\AtBeginDocument{{\ifdefined\pdfstringdefDisableCommands\pdfstringdefDisableCommands{{\let\pn\PNpdfgobble}}\fi}}
"""


def _write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8", newline="\n")


def write(out_dir: Path, asof: str) -> int:
    """Write paper_numbers_macros.tex and paper_numbers.md into `out_dir`."""
    L = [TEX_HEADER.format(asof=asof)]
    n_pend = 0
    for key in sorted(PAPER_NUMBERS):
        e = PAPER_NUMBERS[key]
        pend = e["status"].startswith("pending")
        n_pend += pend
        tag = tex_escape(f"{key} ({e['status']})")
        for f, body in tex_formats(e["value"], e["kind"]).items():
            if pend:
                body = r"\PNpending{" + tag + "}{" + body + "}"
            L.append(rf"\PNd{{{key}}}{{{f}}}{{{body}}}")
        L.append(rf"\PNd{{{key}}}{{pdf}}{{{'??' if pend else _pdf_text(e['value'], e['kind'])}}}")
    L += ["", f"% {len(PAPER_NUMBERS) - n_pend} values, {n_pend} pending."]
    _write_if_changed(out_dir / "paper_numbers_macros.tex", "\n".join(L) + "\n")

    md = ["# Paper numbers, Open Finance network paper", "",
          f"Generated by `make_network_report.py --numbers` from panels cut at {asof}. "
          "Do not edit.", "",
          "| id | value | kind | source | status |", "|:--|--:|:--|:--|:--|"]
    for key in sorted(PAPER_NUMBERS):
        e = PAPER_NUMBERS[key]
        v = e["value"]
        shown = (f"{v:,}" if e["kind"] == "count" else repr(v) if isinstance(v, float)
                 else v)
        md.append(f"| `{key}` | {shown} | {e['kind']} | {e['source']} | {e['status']} |")
    _write_if_changed(out_dir / "paper_numbers.md", "\n".join(md) + "\n")
    return len(PAPER_NUMBERS)


# ---- figure statistics and the vintage note (handoff H10, P3 and P4) -----------------

# Pooled panels in the paper figures: why "not time-grained" is not a vintage problem.
POOLED_NOTE = {
    "net_edge_survival": "cohort survival pooled over entry cohorts; built by net_3 from "
                         "edges cut at the paper's last week",
    "net_layer_overlap": "all-time edge-set overlap between information types; net_4 run "
                         "of 2026-08-17 on layer edges ending 2026-06-26",
    "net_layer_summary": "layer concentration by quarter and all-time; net_4 run of 2026-08-17",
    "net_layer_dependency_alltime": "all-time dependency by information type; net_4 run of 2026-08-17",
    "net_quality_pair_coverage": "continuity classes over the whole sample; net_1 run on "
                                 "the cut panels",
    "net_gravity_results": "gravity estimates; net_7 run of 2026-08-26 on dyads whose last "
                           "week is 2026-06-26",
    "net_gravity_nodefit": "node-margin fit; net_7 run of 2026-08-26",
    "net_outcome_results": "Appendix C outcome regressions (exploratory). Their outcome "
                           "panels are quarterly balance-sheet data that end in 2025Q4, "
                           "before the network sample ends",
}


def _kind_of(display: str):
    t = display.replace(",", "")
    if t.endswith("%"):
        return float(t[:-1]), "percent"
    try:
        return int(t), "count"
    except ValueError:
        pass
    try:
        return float(t), "real"
    except ValueError:
        return display, "label"


def register_figures(sidecar: Path) -> int:
    """Register every statistic the paper figures took out of an image (net.fig.*)."""
    import json
    if not sidecar.exists():
        return 0
    doc = json.loads(sidecar.read_text(encoding="utf-8"))
    n = 0
    for fname, v in sorted(doc.items()):
        src = f"figure {fname} ({', '.join(sorted(v['panels']))})"
        for key, display in sorted(v.get("numbers", {}).items()):
            value, kind = _kind_of(display)
            register(key, value, kind, src)
            n += 1
    return n


def write_vintage(sidecar: Path, asof: str) -> None:
    """figures/paper/VINTAGE.md: how far each panel behind a paper figure runs."""
    import json
    if not sidecar.exists():
        return
    doc = json.loads(sidecar.read_text(encoding="utf-8"))
    late, pooled = [], {}
    for fname, v in sorted(doc.items()):
        for p, i in sorted(v["panels"].items()):
            lu = i["last_used"]
            if lu == "not time-grained":
                pooled.setdefault(p, []).append(fname)
            elif (len(lu) == 10 and lu > asof) or (len(lu) == 6 and lu > asof[:4] + "Q"
                                                    + str((int(asof[5:7]) - 1) // 3 + 1)):
                late.append((fname, p, lu))
    L = ["# Vintage of the paper figures", "",
         f"Generated by `make_network_report.py --numbers` from `paper_figures.json`. "
         f"Paper sample ends {asof}. Do not edit.", "",
         f"{len(doc)} figures. Every time-grained panel behind them ends at or before "
         f"{asof}." if not late else "Figures with a panel past the paper sample:", ""]
    for fname, p, lu in late:
        L.append(f"- `{fname}`: `{p}` runs to {lu}.")
    L += ["## Pooled panels", "",
          "These panels carry no date column, so the sidecar cannot date them. Each was "
          "built from data that ends at or before the paper sample, except where noted.", ""]
    for p, figs in sorted(pooled.items()):
        why = POOLED_NOTE.get(p, "no note; check the producer run")
        L.append(f"- `{p}` ({', '.join(f.split('_')[0] for f in figs)}): {why}.")
    _write_if_changed(sidecar.parent / "VINTAGE.md", "\n".join(L) + "\n")


# ---- continuity classes on pairs between distinct institutions (handoff R7) ----------

CONT_CLASSES = ("continuous", "intermittent", "oneshot")


def continuity_distinct(pt) -> dict:
    """{phase: {class: (share of pairs, share of all-time raw volume)}} over pairs between
    distinct institutions. `pt` is an of_pair_totals frame (cut to NET_ASOF upstream).

    Same class rule as net_1_quality.pair_coverage: one-shot if active in two weeks or
    fewer; otherwise continuous if active in at least 95 percent of the weeks it spans
    (first to last week, both included), else intermittent. Only the base differs: self
    pairs are dropped from both the pair count and the volume."""
    import numpy as np
    import pandas as pd
    d = pt[pt["transmitter_id"] != pt["receiver_id"]].copy()
    span = (pd.to_datetime(d["last_date"]) - pd.to_datetime(d["first_date"])).dt.days // 7 + 1
    ratio = d["n_weeks"] / span
    d["cls"] = np.where(d["n_weeks"] <= 2, "oneshot",
                        np.where(ratio >= 0.95, "continuous", "intermittent"))
    out = {}
    for ph, g in d.groupby("phase"):
        n, v = len(g), float(g["total_alltime"].sum())
        out[ph] = {c: (float((g["cls"] == c).sum()) / n,
                       float(g.loc[g["cls"] == c, "total_alltime"].sum()) / v)
                   for c in CONT_CLASSES}
        out[ph]["_n"], out[ph]["_vol"] = n, v
    return out
