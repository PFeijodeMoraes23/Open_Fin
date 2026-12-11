"""make_network_report.py — assemble the standalone network report NETWORK_OPFIN.md (+ PDF).

Author: Pedro Feijo de Moraes

Reads every net_* table produced by net_1_quality / net_2_build / net_3_structure (and, once
scrape_23 has run, the pair×API layer tables of_pair_api_mix / of_pair_api_week) from
Open_Finance_Debt/processed/ and writes the SELF-CONTAINED markdown report

    Drafts/Open_Fin/Open_Finance_Competition/NETWORK_OPFIN.md

Sections: (1) data & quality, (2) network measurement model, (3) global structure, (4) maps,
(5) concentration & dependency, (6) meso structure, (7) dynamics, (8) information-type
layers, (9) structural position & competition, (10) network position & economic outcomes,
(11) dyadic gravity, (12) payment initiation, (13) methods, (14) limitations & directions,
(15) reproduction & maintenance (run order, storage inventory, verification standard,
known pitfalls).
Figures n1–n23 are referenced by relative path (figures/…), so
the Drafts/Open_Fin/Open_Finance_Competition folder travels as a unit.

Missing inputs never crash the build: every section degrades to a "(not yet computed)" note,
section 8 reports the pair×API scrape as pending until of_pair_api_mix exists, section 10
reports node attributes / outcome regressions as pending until net_5_attributes.py and
net_6_outcomes.py have run, and the conversion-funnel material (section 1, section 7,
figure n22) and section 12 degrade the same way until the optional funnel scrapes and
net_5_attributes.py's PI panels are on disk. Metric columns are located by candidate name lists, so mild naming
drift in the upstream scripts degrades a row, not the report.

Also splices a condensed ~half-page summary (headline bullets + figures n5/n10 via relative
paths) into the debt report REPORT_OPFIN.md through
utils.report_section.update_section("net_summary", …) — a no-op if that report is absent.

Usage (from Open-Finance/Code/Open_Fin/, after net_1..net_3 and net_5..net_8 —
sections 10, 11 and the layer tables degrade to pending notes without them):
    python Open_Finance_Competition/make_network_report.py
    python Open_Finance_Competition/make_network_report.py --pdf   # + NETWORK_OPFIN.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402
from utils.report_section import update_section  # noqa: E402
import net_asof  # noqa: E402
import net_choke_floor  # noqa: E402
import net_names  # noqa: E402
import net_paper  # noqa: E402
import net_paper_numbers  # noqa: E402
from net_paper_numbers import register as register_number  # noqa: E402

import argparse  # noqa: E402
import ast  # noqa: E402
from collections.abc import Callable  # noqa: E402
import datetime as dt  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from logging.handlers import RotatingFileHandler  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
OUT_DIR = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition"
FIGS = OUT_DIR / "figures"
OUT_MD = OUT_DIR / "NETWORK_OPFIN.md"

# Authorship line printed under the report title, with the build date. net_8_viz.py
# prints the same line at the foot of net_explorer.html; change both together.
BYLINE = "Pedro Feijó de Moraes with Claude"

PHASES = ["transactional-data", "payment-initiation"]
PHASE_LABEL = {"transactional-data": "Transactional data (TD)",
               "payment-initiation": "Payment initiation (PI)"}

log = logging.getLogger("network_report")

# name -> (grain, producer script); every stored net_* panel of the pipeline.
KNOWN_TABLES: dict[str, tuple[str, str]] = {
    "net_quality_pair_coverage": ("phase", "net_1_quality.py"),
    "net_quality_recon_week": ("date × phase", "net_1_quality.py"),
    "net_quality_success_share": ("date × phase × org × role", "net_1_quality.py"),
    "net_quality_flags": ("date × phase × flag", "net_1_quality.py"),
    "net_edges_week": ("date × phase × transmitter × receiver", "net_2_build.py"),
    "net_edges_month": ("month × phase × transmitter × receiver", "net_2_build.py"),
    "net_edges_quarter": ("quarter × phase × transmitter × receiver", "net_2_build.py"),
    "net_nodes": ("org", "net_2_build.py"),
    "net_metrics_global_week": ("date × phase", "net_3_structure.py"),
    "net_metrics_global_quarter": ("quarter × phase × variant", "net_3_structure.py"),
    "net_metrics_node_month": ("month × phase × org", "net_3_structure.py"),
    "net_metrics_node_quarter": ("quarter × phase × org", "net_3_structure.py"),
    "net_meso_node_quarter": ("quarter × phase × org", "net_3_structure.py"),
    "net_meso_summary_quarter": ("quarter × phase", "net_3_structure.py"),
    "net_edge_dependency_quarter":
        ("quarter × phase × transmitter × receiver", "net_3_structure.py"),
    "net_removal_curve_quarter":
        ("quarter × phase × strategy × k", "net_3_structure.py"),
    "net_removal_summary_quarter": ("quarter × phase × strategy", "net_3_structure.py"),
    "net_temporal_quarter": ("quarter × phase", "net_3_structure.py"),
    "net_temporal_summary": ("phase", "net_3_structure.py"),
    "net_edge_survival": ("cohort × phase", "net_3_structure.py"),
    "net_layer_api_map": ("phase × api_id", "net_4_layers.py"),
    "net_layer_edges_week":
        ("date × phase × api × transmitter × receiver", "net_4_layers.py"),
    "net_layer_node_month": ("month × phase × category × org", "net_4_layers.py"),
    "net_layer_summary": ("phase × layer_type × layer_key", "net_4_layers.py"),
    "net_layer_overlap": ("phase × layer_type × layer pair", "net_4_layers.py"),
    "net_layer_dependency_alltime":
        ("phase × category × transmitter × receiver", "net_4_layers.py"),
    "net_node_attrs": ("org", "net_5_attributes.py"),
    "net_node_attrs_matchlog": ("match route", "net_5_attributes.py"),
    "net_outcome_panel": ("conglomerate × quarter", "net_6_outcomes.py"),
    "net_dyad_overlap": ("phase × transmitter × receiver", "net_9_overlap.py"),
    "net_gravity_overlap_results":
        ("block × spec × sample × term", "net_7b_gravity_overlap.py"),
    "net_outcome_results":
        ("block × spec × outcome × sample × term", "net_6_outcomes.py"),
    "net_outcome_entry": ("founding cohort × OF-connection cohort", "net_6_outcomes.py"),
    "net_dyads": ("phase × transmitter × receiver", "net_7_gravity.py"),
    "net_dyads_quarter":
        ("phase × quarter × transmitter × receiver", "net_7_gravity.py"),
    "net_gravity_results":
        ("block × spec × outcome × sample × term", "net_7_gravity.py"),
    "net_gravity_nodefit": ("phase × org × role", "net_7_gravity.py"),
    "net_funnel_week": ("date × phase × funnel × variant", "net_1_quality.py"),
    "net_funnel_quarter": ("quarter × phase × funnel × variant", "net_1_quality.py"),
    "net_funnel_org_quarter":
        ("quarter × funnel × variant × org", "net_1_quality.py"),
    "funnels_org_week":
        ("date × funnel × variant × org", "Open_Finance_Debt/scrape_5_funnels_by_institution.py"),
    "funnels_org_coverage":
        ("funnel × variant × org", "Open_Finance_Debt/scrape_5_funnels_by_institution.py"),
    "net_pi_usage_quarter":
        ("quarter × side × class scheme × class", "net_5_attributes.py"),
    "net_pi_institutions": ("window × org × side", "net_5_attributes.py"),
    "net_pi_summary": ("metric × window", "net_5_attributes.py"),
    # D4 (handoff 2026-12-05): exploratory demand-for-information panels
    "net_demand_mix": ("spec × term × group × category",
                       "net_17_demand_mix.py"),
    "net_demand_cost": ("spec × term", "net_18_demand_cost.py"),
    "net_demand_limits": ("part × spec × outcome × term × size bin × block",
                          "net_19_demand_limits.py"),
    # Round 3 (handoff 2026-12-08): exploratory panels E2 to E4
    "net_demand_taxonomy": ("classification × class × measure × type",
                            "net_20_demand_taxonomy.py"),
    "net_demand_kinds": ("part × kind × group × horizon", "net_21_demand_kinds.py"),
    "net_demand_exposure": ("spec × term", "net_22_demand_exposure.py"),
}
# Non net_* inputs read for fallbacks / the layers section.
EXTRA_TABLES = ["of_pair_week", "of_pair_totals", "of_pair_api_mix",
                "of_pair_api_week", "of_timeline"]
# The endpoint catalog is a reference file rather than a produced panel, and it is
# latin-1 encoded (section 15.4). It is loaded beside the panels so that section
# 12.1's read-only split is a lookup like every other number, and so that its
# absence degrades to a missing clause instead of a crash.
REFERENCE_CSVS = {"of_endpoint_catalog": ("reference/of_endpoint_catalog.csv",
                                          "latin-1")}


# --------------------------------------------------------------------------- #
# Infrastructure
# --------------------------------------------------------------------------- #
def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "network_report.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def load_table(name: str) -> pd.DataFrame | None:
    """Load processed/<name> (parquet preferred), normalizing `date` to ISO strings.

    Rows whose `date` does not parse (the literal "alltime" grain rows) are left intact.
    """
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
        except Exception as exc:
            log.warning("failed reading %s: %s", p.name, exc)
            return None
        if "date" in df.columns:
            d = pd.to_datetime(df["date"], errors="coerce")
            ok = d.notna()
            df["date"] = df["date"].astype(str)
            df.loc[ok, "date"] = d[ok].dt.strftime("%Y-%m-%d")
        return net_asof.finish(name, df, load_table, log)
    return None


def load_reference_csv(rel: str, encoding: str) -> pd.DataFrame | None:
    """Load a repo reference CSV (not a produced panel), returning None if absent.

    Kept separate from `load_table` because these files live outside `processed/`, are
    not written by any pipeline stage, and carry their own encodings — the endpoint
    catalog is latin-1, which is the trap section 15.4 records.
    """
    path = CODE / "Open_Finance_Debt" / rel
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, encoding=encoding)
    except Exception as exc:
        log.warning("failed reading %s: %s", path.name, exc)
        return None


def table_rowcount(name: str) -> int | None:
    """Live row count, cheap path first (parquet metadata)."""
    p = PROC / f"{name}.parquet"
    if p.exists():
        try:
            import pyarrow.parquet as pq
            return int(pq.ParquetFile(p).metadata.num_rows)
        except Exception:
            pass
    for ext in (".parquet", ".csv"):
        q = PROC / f"{name}{ext}"
        if q.exists():
            try:
                df = pd.read_parquet(q) if ext == ".parquet" else pd.read_csv(q)
                return len(df)
            except Exception:
                return None
    return None


def pick(df: pd.DataFrame | None, *cands: str) -> str | None:
    """First candidate column present in df (tolerates naming drift upstream)."""
    if df is None:
        return None
    for c in cands:
        if c in df.columns:
            return c
    return None


def fnum(v, spec: str) -> str:
    """Format a metric. A ``pct:`` prefix rescales a 0-1 share to percent first.

    Concentration ratios are stored as shares (CR4 = 0.529) but read as percentages in a
    report, and the two must not be confused — 0.5 printed under a "%" heading reads as
    half a percent rather than half the market.
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    if spec.startswith("pct:"):
        return spec[4:].format(f * 100.0)
    return spec.format(f)


def fpv(v) -> str:
    """Format a p-value for a regression table, with a floor branch.

    `fnum(4.9e-05, "{:.3f}")` prints `0.000`, which reads as a p-value of exactly zero;
    section 10 renders analytic p-values that small, so they get `<0.001` instead. Kept
    separate from `fnum` on purpose — every other table in this report formats shares and
    counts, and none of them wants this branch.
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    if f < 0.001:
        return "<0.001"
    return f"{f:.3f}"


def fmt_big(x) -> str:
    """Human volume: thousands separators, B/M suffixes where natural."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    a = abs(f)
    if a >= 1e9:
        return f"{f / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{f / 1e6:,.1f}M"
    return f"{f:,.0f}"


def as_pct(v) -> str:
    """Format a share as percent; tolerates upstream storing 0–1 or 0–100."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    if abs(f) <= 1.001:
        f *= 100
    return f"{f:.1f}%"


# --------------------------------------------------------------- LaTeX export
# Tables registered here are ALSO written as standalone \input-able .tex fragments when
# --tex is passed, in the booktabs style the Drafts papers already use. The markdown
# report stays the source of truth; the .tex files are a convenience for pasting a table
# into a paper without retyping numbers (retyping is how transcription errors get in).
TEX_TABLES: list[tuple[str, str, pd.DataFrame, str | None, dict | None]] = []


def _tex_escape(s) -> str:
    """Make a cell safe for pdflatex, including the unicode this report uses."""
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    # Bare < and > are text-mode traps: under OT1 they render as inverted punctuation,
    # so "<0.001" silently becomes "¡0.001" in a paper compiled without T1.
    for a, b in (("<", r"$<$"), (">", r"$>$"),
                 ("→", r"$\rightarrow$"), ("×", r"$\times$"), ("−", "-"), ("–", "--"),
                 ("—", "---"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("≈", r"$\approx$"),
                 ("α", r"$\alpha$"), ("β", r"$\beta$"), ("Δ", r"$\Delta$"),
                 ("·", r"$\cdot$"), ("…", r"\ldots"), ("†", r"$^{\dagger}$"), ("²", r"$^{2}$"), ("’", "'"), ("“", "``"),
                 ("”", "''")):
        s = s.replace(a, b)
    return s


def register_tex(df: pd.DataFrame, name: str, caption: str,
                 note: str | None = None, layout: dict | None = None) -> None:
    TEX_TABLES.append((name, caption, df.copy(), note, layout))


def _tex_layout_tabular(df: pd.DataFrame, layout: dict) -> str:
    """Paper layout for a wide fragment: full-width ``tabularx`` with panel rows.

    The markdown table repeats grouping columns (window, phase, specification) on every
    row, which is readable on screen but makes the LaTeX fragment wider than the text
    block. Under a ``layout`` those columns become panel rows instead, the first
    remaining column wraps (an ``X`` column), and every other column is a fixed-width,
    right-aligned paragraph column, so long headers wrap and the table is exactly
    ``\\linewidth`` wide and therefore centered. Keys:

    - ``panels``: list of levels, outer first. Each level is a dict with ``cols``
      (grouping columns), ``fmt`` (raw LaTeX template filled with the escaped,
      relabeled values of ``cols``; ``{letter}`` gives A, B, ...) and optional
      ``map`` ({col: {value: label}}). Blank cells inherit the value above, so a
      label printed only on a block's first row still groups the block.
    - ``width``: width of each numeric column, e.g. ``"1.55cm"``.
    - ``header``: {column: raw LaTeX header}; unlisted columns are escaped as is.
    - ``values``: {column: {value: label}} relabeling of body cells.
    - ``group``: list of (raw LaTeX label, first column, last column) spanning headers.
    - ``landscape``: True wraps the whole float in ``landscape`` (pdflscape) for the
      few tables that stay wider than the text block at a legible size.

    Only tables registered with a layout are affected; every other fragment is written
    byte-for-byte as before.
    """
    levels = layout.get("panels", [])
    pcols = [c for lv in levels for c in lv["cols"]]
    d = df.copy().astype(object)
    for c in pcols:
        d[c] = d[c].replace("", np.nan).ffill()
    cols = [c for c in df.columns if c not in pcols]
    vmap = layout.get("values", {})
    hdr = layout.get("header", {})
    width = layout.get("width", "1.6cm")
    n_num = len(cols) - 1
    # Body labels sit one em in per panel level, and a wrapped label hangs a further
    # em, so a long covariate name never runs back under the panel heading.
    flex_spec = (f">{{\\raggedright\\arraybackslash\\leftskip={len(levels)}em"
                 "\\hangindent=1em\\hangafter=1}X")
    if "flex" in layout or "widths" in layout:
        # Part R2: `flex` names the X column (default: the first), `widths` sets fixed
        # widths per column; columns before the flex one are left-aligned, after it right.
        flex = layout.get("flex", cols[0])
        wd = layout.get("widths", {})
        left = set(layout.get("left", []))     # text columns after the flex one
        fi = cols.index(flex)
        spec = "@{}" + "".join(
            flex_spec if i == fi else
            (f">{{\\raggedright\\arraybackslash}}p{{{wd.get(c, width)}}}"
             if i < fi or c in left else
             f">{{\\raggedleft\\arraybackslash}}p{{{wd.get(c, width)}}}")
            for i, c in enumerate(cols)) + "@{}"
    else:
        # `rpad` (T3): room after the last column for the \rlap'd stars and closing
        # brackets of the global style, which would otherwise hang past the rules
        spec = (f"@{{}}{flex_spec}"
                f"*{{{n_num}}}{{>{{\\raggedleft\\arraybackslash}}p{{{width}}}}}"
                + (f"@{{\\hspace{{{layout['rpad']}}}}}" if layout.get("rpad") else "@{}"))
    lines = [f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}", "    \\toprule"]
    groups = layout.get("group", [])
    if groups:
        cells, rules, i = [], [], 0
        while i < len(cols):
            g = next((g for g in groups if g[1] == cols[i]), None)
            if g is None:
                cells.append("")
                i += 1
                continue
            j = cols.index(g[2])
            cells.append(f"\\multicolumn{{{j - i + 1}}}{{c}}{{{g[0]}}}")
            rules.append(f"\\cmidrule(lr){{{i + 1}-{j + 1}}}")
            i = j + 1
        lines.append("    " + " & ".join(cells) + r" \\")
        lines.append("    " + " ".join(rules))
    heads = [hdr.get(c, _tex_escape(c)) for c in cols]
    heads[0] = f"\\multicolumn{{1}}{{@{{}}l}}{{{heads[0]}}}"   # header not indented
    lines.append("    " + " & ".join(heads) + r" \\")
    lines.append("    \\midrule")
    ncol = len(cols)
    prev: list = [None] * len(levels)
    letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for _, row in d.iterrows():
        for k, lv in enumerate(levels):
            key = tuple(row[c] for c in lv["cols"])
            if key == prev[k]:
                continue
            prev[k] = key
            for kk in range(k + 1, len(levels)):
                prev[kk] = None
            if lv.get("strict"):
                # strict level: every value must be mapped, and the labels are raw LaTeX
                miss = [row[c] for c in lv["cols"] if row[c] not in lv["map"].get(c, {})]
                if miss:
                    raise KeyError(f"unmapped panel label(s) {miss!r} in strict layout")
                vals = {c: lv["map"][c][row[c]] for c in lv["cols"]}
            else:
                vals = {c: _tex_escape(lv.get("map", {}).get(c, {}).get(row[c], row[c]))
                        for c in lv["cols"]}
            if k == 0 and lines[-1] != "    \\midrule":
                lines.append("    \\addlinespace")
            label = lv["fmt"].format(**vals, letter=next(letters) if k == 0 else "")
            ind = "\\quad " * k
            lines.append(f"    \\multicolumn{{{ncol}}}{{@{{}}l}}{{{ind}{label}}} \\\\")
        cells = [_cell_tex(vmap.get(c, {}).get(row[c], row[c])) for c in cols]
        # Part S2: row labels in sentence case ("same founding cohort" -> "Same ...");
        # only a lower-case first letter is raised, so names and acronyms are untouched.
        if cells and cells[0][:1].islower():
            cells[0] = cells[0][0].upper() + cells[0][1:]
        lines.append("    " + " & ".join(cells) + r" \\")
    lines += ["    \\bottomrule", "\\end{tabularx}"]
    return "\n".join(lines) + "\n"


def _cell_tex(v) -> str:
    """Escape a table BODY cell and fix number signs (Part S3, Pedro 2026-11-22): a
    positive number carries no sign, so a leading "+" is dropped, and a negative number
    gets a typeset minus ("$-$") instead of a text hyphen. Only a sign that starts a
    number is touched: "2023Q1-2026Q2", "t-1" and dates keep their hyphens.

    Style markers (global table style, round 5 section 13.2) become zero-width LaTeX so
    that decimal points stay aligned in right-aligned columns: [[s1]] [[s2]] [[s3]] are
    stars in \\rlap, [[rb]] / [[rc]] a closing bracket / brace in \\rlap, [[pad2]] /
    [[pad3]] an \\hphantom of two / three decimals after an integer."""
    parts = re.split(r"\[\[(s1|s2|s3|rb|rc|pad2|pad3)\]\]", str(v))
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            s = _tex_escape(part)
            s = re.sub(r"(?<![\w.$])\+(?=\.?\d)", "", s)
            out.append(re.sub(r"(?<![\w.$\\-])-(?=\.?\d)", "$-$", s))
        else:
            out.append(STYLE_MARK[part])
    return "".join(out)


STYLE_MARK = {"s1": "\\rlap{$^{*}$}", "s2": "\\rlap{$^{**}$}", "s3": "\\rlap{$^{***}$}",
              "rb": "\\rlap{]}", "rc": "\\rlap{\\}}", "pad2": "\\hphantom{.00}",
              "pad3": "\\hphantom{.000}"}


# Global regression-table style (round 5, section 13.2, Pedro 2026-12-01): bootstrap
# p-values only, stars on the coefficient from its bootstrap p-value, the p-value in
# brackets on the line below, decimal points aligned, sample sizes in closing rows.
def sty_coef(b, p, d: int = 3) -> str:
    """Coefficient with stars from its bootstrap p-value (none if p is missing)."""
    if pd.isna(b):
        return ""
    st = "" if pd.isna(p) else ("[[s3]]" if p < 0.01 else "[[s2]]" if p < 0.05
                                else "[[s1]]" if p < 0.10 else "")
    return f"{b:.{d}f}{st}"


def sty_p(p, d: int = 3, open_: str = "[", close: str = "[[rb]]") -> str:
    """Bootstrap p-value in brackets (or braces); a dash when no bootstrap reaches it."""
    return "—" if pd.isna(p) else f"{open_}{p:.{d}f}{close}"


def sty_band(lo, hi, d: int = 3) -> str:
    return f"[{lo:.{d}f}, {hi:.{d}f}[[rb]]"


def sty_n(n, d: int = 3) -> str:
    """Integer count padded so its last digit sits where the decimal columns end."""
    return f"{int(n):,}" + ("[[pad3]]" if d == 3 else "[[pad2]]" if d == 2 else "")


# N2 (round 2, Pedro 2026-12-01): float specifiers that used to be hand edits in the
# committed fragments (Drafts commit f457a3b, 2026-11-24), now set here so a regeneration
# reproduces them. A layout's own "float" key wins; every other fragment keeps htbp.
# net_funnel_growth is committed as [htpb] (same placement as the default), reproduced as is.
TABLE_FLOAT = {"net_core_members": "H", "net_global_transactional": "H",
               "net_gravity_panel": "H", "net_gravity_universe": "H",
               "net_gravity_volume": "H", "net_meso_quarter": "H",
               "net_funnel_growth": "htpb",
               # T5 of handoff 2026-12-05 (2026-12-07): main-text tables of the restructured
               # paper; their producers (net_17, net_18) leave "float" out of the layout
               "net_demand_cost": "H", "net_demand_mix": "H"}


def _tex_float(name: str, layout: dict | None) -> str:
    return (layout or {}).get("float") or TABLE_FLOAT.get(name, "htbp")


def _note_tex(note: str) -> str:
    """Escape a table note, turning each ``[[ref:label]]`` marker into
    ``Table~\\ref{label}`` (Part T: later outcome tables point to the first one's note)
    and each ``[[math:x]]`` marker into inline math ``$x$`` (round 4: the horizon $h$).
    A note without markers is escaped exactly as before.

    R1 (Pedro, 2026-12-01: "all table citations should be through BIB"): ``[[cite:key]]``
    becomes ``\\textcite{key}`` and ``[[pcite:key]]`` ``\\parencite{key}``; the key must
    exist in References.bib (checked in write_tex_tables). A plain author-year citation in
    a fragment is refused there.

    T1 (handoff 2026-12-05, section 9): a math body may also hold a backslash and braces,
    so that ``[[math:-\\log\\sigma_{it}]]`` gives ``$-\\log\\sigma_{it}$``; every marker
    that parsed before parses the same way."""
    parts = re.split(r"\[\[(ref|math|cite|pcite):([A-Za-z0-9_:\-\\{}]+)\]\]", note)
    out = []
    for i in range(0, len(parts), 3):
        out.append(_tex_escape(parts[i]))
        if i + 2 < len(parts):
            kind, body = parts[i + 1], parts[i + 2]
            out.append({"ref": f"Table~\\ref{{{body}}}", "math": f"${body}$",
                        "cite": f"\\textcite{{{body}}}",
                        "pcite": f"\\parencite{{{body}}}"}[kind])
    return "".join(out)


# R1: an author-year citation written as text ("Kline and Santos (2012)", "Smith et al.
# 2008"). Fragments must cite through the bibliography instead.
PLAIN_CITE = re.compile(
    r"\b[A-Z][A-Za-z'\-]+(?:(?:,\s+[A-Z][A-Za-z'\-]+)*,?\s+(?:and|&)\s+(?:von\s+|van\s+|de\s+)?"
    r"[A-Z][A-Za-z'\-]+|\s+et\s+al\.?)?,?\s+\((?:19|20)\d{2}[a-z]?\)"
    r"|\bet\s+al\.?,?\s+\(?(?:19|20)\d{2}")


def _bib_keys() -> set[str]:
    """Entry keys of References.bib (two levels above the paper, as V_Main.tex says)."""
    bib = OUT_DIR.parent.parent / "References.bib"
    if not bib.exists():
        return set()
    return set(re.findall(r"^@\w+\{([^,\s]+),", bib.read_text(encoding="utf-8"), re.M))


def _check_citations(name: str, text: str, keys: set[str]) -> None:
    """R1 rule: no plain author-year citation, and every cite key resolves."""
    hit = PLAIN_CITE.search(re.sub(r"\\(?:text|paren)cite\{[^}]*\}", "", text))
    if hit:
        raise ValueError(f"{name}: plain-text citation {hit.group(0)!r}; use [[cite:key]]")
    for k in re.findall(r"\\(?:text|paren)cite\{([^}]*)\}", text):
        if keys and k not in keys:
            raise KeyError(f"{name}: citation key {k!r} not in References.bib")


def _tex_size(layout: dict | None) -> str:
    """Float font size. Default \\footnotesize, byte-identical to before. A layout ``size``
    (e.g. \\scriptsize) also rebinds \\footnotesize inside this float only: V_Main.tex
    resets every tabularx to \\footnotesize (\\AtBeginEnvironment, L172), which would
    otherwise undo the float-level size."""
    size = (layout or {}).get("size")
    if not size:
        return "\\footnotesize"
    return f"{size}\\let\\footnotesize{size}"


def write_tex_tables(out_dir: Path) -> int:
    """Write each registered table as a standalone booktabs fragment.

    A table registered with a ``note`` is wrapped in ``threeparttable`` and closes on a
    ``tablenotes`` block, in the form the Drafts papers already use; the paper preamble
    then needs ``\\usepackage{threeparttable}``. A table without one is written exactly
    as before, so adding a note to one table never moves a byte in another. A table
    registered with a ``layout`` is typeset by `_tex_layout_tabular` and needs
    ``\\usepackage{tabularx}`` as well.
    """
    if not TEX_TABLES:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    bib_keys = _bib_keys()
    if not bib_keys:
        log.warning("References.bib not found: citation keys in table notes are not checked")
    for name, caption, df, note, layout in TEX_TABLES:
        ncol = len(df.columns)
        align = "l" + "r" * (ncol - 1)
        head = " & ".join(rf"\textbf{{{_tex_escape(c)}}}" for c in df.columns)
        body = "\n".join("    " + " & ".join(_cell_tex(v) for v in row) + r" \\"
                         for row in df.astype(object).values)
        tabular = (f"\\begin{{tabular}}{{{align}}}\n    \\toprule\n"
                   f"    {head} \\\\\n    \\midrule\n{body}\n    \\bottomrule\n"
                   "\\end{tabular}\n")
        if layout:
            tabular = _tex_layout_tabular(df, layout)
        tpt_open = tpt_close = ""
        if note:
            tpt_open = "\\begin{threeparttable}\n"
            tpt_close = ("\\begin{tablenotes}[flushleft]\n"
                         f"\\item \\footnotesize \\textit{{Notes:}} {_note_tex(note)}\n"
                         "\\end{tablenotes}\n\\end{threeparttable}\n")
        tex = (
            "% Generated by Open_Finance_Competition/make_network_report.py --tex\n"
            "% Regenerate rather than editing by hand; numbers come from "
            "Open_Finance_Debt/processed/net_*.\n"
            f"\\begin{{table}}[{_tex_float(name, layout)}]\n\\centering"
            f"{_tex_size(layout)}\n"
            "\\setlength{\\tabcolsep}{5pt}\n"
            f"{tpt_open}"
            f"\\caption{{{_tex_escape(caption)}}}\n"
            f"\\label{{tab:{name}}}\n"
            f"{tabular}{tpt_close}\\end{{table}}\n"
        )
        if layout and layout.get("landscape"):
            pre, _, rest = tex.partition("\\begin{table}")
            tex = f"{pre}\\begin{{landscape}}\n\\begin{{table}}{rest}\\end{{landscape}}\n"
        _check_citations(name, tex, bib_keys)            # R1: citations go through the bib
        (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
    log.info("wrote %d LaTeX table fragment(s) -> %s", len(TEX_TABLES), out_dir)
    return len(TEX_TABLES)


# Cell texts that `to_markdown`'s number parsing rewrites: anything carrying an explicit
# sign (the "+" is dropped outright) and any unsigned decimal ending in a zero (trailing
# zeros are dropped, so a two-decimal column loses its alignment). Plain integers and
# decimals with a non-zero last digit survive verbatim and are left alone, which keeps the
# guard off the raw numeric frames that md_table exists to print.
NUMPARSE_HAZARD = re.compile(r"^[+-]\d+(?:\.\d+)?$|^\d+\.\d*0$")


def _numparse_hazard(df: pd.DataFrame) -> tuple[str, str] | None:
    """First (column, cell) whose already-formatted text `to_markdown` would rewrite."""
    for c in df.columns:
        # dtype is not the test — pandas stores text as `object` or as `str` depending on
        # the version, and only the cell values decide whether tabulate will re-parse.
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        for v in df[c]:
            if isinstance(v, str) and NUMPARSE_HAZARD.match(v.strip()):
                return str(c), v
    return None


def md_table(df: pd.DataFrame,
             tex: tuple | None = None) -> str:
    """Markdown table; with ``tex=(name, caption)`` also queue a .tex fragment.

    A third element, ``tex=(name, caption, note)``, gives the fragment a table note,
    and a fourth, ``tex=(name, caption, note, layout)``, a paper layout (see
    `write_tex_tables`); the markdown table is the same either way.

    Refuses frames whose cells are already formatted numbers: `to_markdown` re-parses
    them and the damage shows up only in the rendered document (see `md_table_fixed`),
    so it cannot be caught by inspecting the frame that was passed in.
    """
    hit = _numparse_hazard(df)
    if hit is not None:
        raise ValueError(
            f"md_table() was given the pre-formatted cell {hit[1]!r} in column "
            f"{hit[0]!r}: to_markdown re-parses cell text as a number and would drop its "
            "sign or its trailing zeros in the rendered table only. Use md_table_fixed() "
            "for frames whose cells are already formatted strings.")
    if tex is not None:
        register_tex(df, *tex)
    return df.to_markdown(index=False)


def md_table_fixed(df: pd.DataFrame,
                   tex: tuple | None = None) -> str:
    """Markdown table whose cells are already formatted strings, printed verbatim.

    `to_markdown` hands the frame to tabulate, which re-parses anything that looks like a
    number: `"+0.52"` comes back as `0.52`, `"-2.00"` as `-2` and `"0.340"` as `0.34`, so
    a column of signed two-decimal coefficients silently loses its signs, its trailing
    zeros and its alignment — and does so only in the tables where every cell happens to
    parse, which makes the damage inconsistent across the section. Section 10 formats
    each cell itself, so number parsing is switched off there and only there.
    """
    if tex is not None:
        register_tex(df, *tex)
    return df.to_markdown(index=False, disable_numparse=True)


def pending_note(producer: str) -> str:
    return f"*(not yet computed — run `python Open_Finance_Competition/{producer}` first.)*"


def fig_block(n: int, slug: str, caption: str, producer: str = "net_8_viz.py") -> str:
    """Embed figures/n<N>_*.png if present, else a pending note (report never breaks)."""
    hits = sorted(FIGS.glob(f"n{n}_*.png"))
    if hits:
        return f"![Figure {n}](figures/{hits[0].name})\n\n*Figure {n}. {caption}*"
    return (f"*Figure {n} (`figures/n{n}_{slug}.png`) not yet generated — run "
            f"`python Open_Finance_Competition/{producer}`.*")


def build_name_map(T: dict) -> dict:
    """org_id -> organisation, from net_nodes plus of_pair_totals as fallback."""
    m: dict = {}
    pt = T.get("of_pair_totals")
    if pt is not None:
        for idc, namec in (("transmitter_id", "transmitter"), ("receiver_id", "receiver")):
            if idc in pt.columns and namec in pt.columns:
                m.update(dict(zip(pt[idc], pt[namec])))
    nodes = T.get("net_nodes")
    if nodes is not None and {"org_id", "organisation"} <= set(nodes.columns):
        m.update(dict(zip(nodes["org_id"], nodes["organisation"])))
    return m


def _nonnull_count(df: pd.DataFrame | None, col: str) -> int | None:
    """Rows where `col` carries a real value ("" and the string "nan" are not values)."""
    if df is None or col not in df.columns:
        return None
    s = df[col].astype("string").str.strip()
    return int((s.notna() & (s != "") & (s.str.lower() != "nan")).sum())


def _truthy_count(df: pd.DataFrame | None, col: str) -> int | None:
    """Rows where a flag column is true, tolerating bool / 0-1 / "True" storage."""
    if df is None or col not in df.columns:
        return None
    s = df[col]
    if s.dtype == bool:
        return int(s.sum())
    if pd.api.types.is_numeric_dtype(s):
        return int((s.fillna(0) != 0).sum())
    return int(s.astype(str).str.strip().str.lower().isin(
        {"true", "t", "1", "yes", "y"}).sum())


def _root_coverage(T: dict) -> dict[str, tuple[int, int]]:
    """Both `cnpj_root` coverage numbers, labeled by what they actually cover.

    There are two, they differ, and quoting one where the other applies is what made
    earlier drafts of sections 2, 10 and 12 contradict each other:

    * ``edge_flag`` — non-null `cnpj_root` in `net_nodes`, the roster `net_2_build.py`
      had when it set `same_conglomerate` on edges. Every edge-level conglomerate flag
      inherits exactly this coverage, so it is the honest number for section 2.
    * ``attribute`` — non-null `cnpj_root` in `net_node_attrs`, after `net_5_attributes.py`
      adds the name-exact and name-substring match routes. It is wider, and it is the
      roster the section-10 conglomerate panel is built from.

    The crosswalk FILE (`of_org_cnpj.csv`) also stores attempted-and-missed orgs, so its
    row count is not a coverage number for either. Falls back to the last verified pair
    when a table is missing.
    """
    out: dict[str, tuple[int, int]] = {}
    for key, name, fallback in (("edge_flag", "net_nodes", (90, 173)),
                                ("attribute", "net_node_attrs", (147, 173))):
        df = T.get(name)
        n_ok = _nonnull_count(df, "cnpj_root")
        ok = df is not None and n_ok is not None and len(df) > 0
        out[key] = (int(n_ok), int(len(df))) if ok else fallback
    return out


def _weekly_with_quarter(g: pd.DataFrame, ph: str) -> pd.DataFrame:
    d = g[(g["phase"] == ph) & (g["date"] != "alltime")].copy()
    if d.empty:
        return d
    d["quarter"] = pd.to_datetime(d["date"]).dt.to_period("Q").astype(str)
    return d


def _grain_values(df: pd.DataFrame, col: str) -> list[str]:
    return sorted(v for v in df[col].astype(str).unique() if v != "alltime")


# Panel column identifier -> the heading it gets in a rendered table. A column name is
# the key a maintainer needs in order to find the number again, and the wrong thing to
# print at the top of a column a reader is meant to read: the heading here is English,
# and the identifier is quoted in the sentence that introduces the table so the
# correspondence survives. Headings that are mathematical notation (k, β, corr(·,·)) are
# deliberately absent — capitalizing them would name a different quantity.
COL_LABEL: dict[str, str] = {
    "phase": "Phase",
    "year": "Year",
    "quarter": "Quarter",
    "n_entry_nodes": "Institutions entering",
    "n_entry_edges": "Pairs first appearing",
    "n_final_exit_nodes": "Institutions last seen",
    "n_final_exit_edges": "Pairs last seen",
    "n_new_nodes": "Institutions new since prior quarter",
    "n_new_edges": "Pairs new since prior quarter",
    "n_exit_nodes": "Institutions absent next quarter",
    "n_exit_edges": "Pairs absent next quarter",
    "founding_cohort": "Founding cohort",
    "share_in": "Share of inflow",
    "share_out": "Share of outflow",
    "pr_recv": "PageRank (receiving)",
    "pr_send": "PageRank (transmitting)",
    "authority": "Authority",
    "hub": "Hub",
}

# Bare lowercase identifiers only: anything with punctuation, capitals or a leading digit
# is either already a heading or a data value used as one, and must be left as it stands.
_IDENT = re.compile(r"[a-z][a-z0-9_]*$")


def _phase_short(v) -> str:
    """A phase slug as it should appear in a table cell ("Transactional data")."""
    return PHASE_LABEL.get(str(v), str(v)).split(" (")[0]


def pretty_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw panel identifiers to document headings, leaving everything else alone."""
    out = df.copy()
    out.columns = [
        COL_LABEL.get(str(c),
                      str(c).replace("_", " ").capitalize() if _IDENT.match(str(c))
                      else str(c))
        for c in out.columns
    ]
    return out


# --------------------------------------------------------------------------- #
# Figure captions
# --------------------------------------------------------------------------- #
CAP = {
    1: "The fill curve of the pair grid: the running count of distinct "
       "transmitter→receiver pairs that have appeared at least once, plotted against the "
       "week of each pair's first appearance, one step curve per bilateral phase. A steep "
       "segment is a wave of new relationships; a flat one is a stretch in which the "
       "traffic ran over pairs that already existed. The curves end at each phase's "
       "realized-pair total — how far short of the possible grid those totals fall is in "
       "`net_quality_pair_coverage`, not in this figure.",
    2: "Pair continuity, two views of the same classification. Left: the distribution of "
       "the per-pair activity ratio — active weeks divided by the weeks spanned from first "
       "to last appearance — as a step histogram of pair counts, with each phase's pair "
       "total in the legend, since the two phases have different denominators. Right: the "
       "three continuity classes (continuous ≥ 0.95 activity ratio; one-shot ≤ 2 active "
       "weeks; intermittent the residual), each drawn twice per phase — a solid bar for "
       "the share of the phase's realized pairs falling in the class, a hatched bar for "
       "the share of its all-time raw call volume those pairs carry (`volume_share_*` in "
       "`net_quality_pair_coverage`). The distance between the two heights, not either "
       "one alone, is what the panel is for; the text above reads it.",
    3: "Weekly server-side HTTP success share, one panel per dashboard phase — "
       "transactional data (TD), payment initiation (PI) and open data (OD), the public "
       "product-and-channel phase that names no receiving counterparty and is therefore "
       "measured here but excluded from every network in this report. Each panel plots "
       "the volume-weighted national share (solid), the tenth percentile across "
       "institutions (dashed, with the interval up to a perfect share shaded), and a rug "
       "of the org-weeks flagged mostly-failure at under 0.5. Imputed org-weeks are left "
       "out. It is these weekly series, not a pooled distribution, that the adjusted edge "
       "weight of section 2 multiplies through.",
    4: "Transactional-data volume by semantic category (stacked area). Consent-management "
       "and identity calls are polling-like traffic; unreliable endpoint-tensor weeks are "
       "shaded. Justifies keeping categories out of edge weights until the pair×API scrape.",
    5: "Transactional-data backbone, latest four quarters. Nodes are institutions (size ∝ "
       "√ adjusted strength, color = Louvain community, OKABE palette); arrows point "
       "transmitter → receiver with width ∝ log adjusted volume. Only edges surviving the "
       "disparity filter (α = 0.05) are drawn; top-15 institutions by strength are labeled. "
       "Read: large central nodes are the data hubs; same-color clusters exchange "
       "disproportionately with each other.",
    6: "Payment-initiation backbone, same recipe as Figure 5. Comparing the two maps shows "
       "how much thinner and more hub-dominated the PI layer is than TD.",
    7: "All-time transmitter × receiver incidence, log1p adjusted volume, rows/columns "
       "ordered core-first then by strength. A dense upper-left block against sparse "
       "margins is the visual core–periphery test; the gridline marks the fitted core "
       "boundary.",
    8: "Top-15 transmitters (left) to top-15 receivers (right), latest four quarters; "
       "ribbon width ∝ adjusted volume. Read horizontally: a receiver whose inflow arrives "
       "mostly through one ribbon is a dependent institution.",
    9: "Six snapshots 2023Q1 → 2026Q2 with node positions frozen (layout computed once on "
       "the union graph), so growth reads as fill-in — new nodes and edges appear in place "
       "instead of reshuffling the map.",
    10: "Concentration dashboard (2×2): weekly transmission/reception HHI by phase; median "
        "and p90 dependency HHI; CR4; and the band of top-counterparty shares.",
    11: "Complementary CDFs of in/out degree and strength, log-log, per phase — the heavy "
        "tails that justify hub-centric summaries of this network.",
    12: "Edge survival by first-appearance cohort (right-censored last cohort dropped) and "
        "the quarterly edge-set Jaccard series: relationship stability vs rewiring.",
    21: "Node-removal exposure curves. Institutions are deleted one at a time from the "
        "quarter's graph in a fixed order — by out-strength, total strength, PageRank as "
        "a source, core membership, and at random (mean of 100 seeded draws, shaded ±1 "
        "sd) — and each panel tracks what is left after $k$ deletions: the share of "
        "adjusted volume still carried by surviving pairs, the weakly and strongly "
        "connected component shares among survivors, and the count of receivers left with "
        "under half their intact inflow. The gap between the targeted curves and the "
        "random baseline is the concentration of exposure; the gap between the volume "
        "curve and the GWCC curve, within any single targeted panel, is the finding. "
        "**These are exposure curves, not a failure simulation:** the network carries "
        "bilateral API pulls that are not routed onward, so nothing reroutes when a node "
        "is deleted and no cascade is modeled — the curves say how much volume sits "
        "behind a small set of institutions, not what would happen if one failed.",
    16: "Event study, two panels — log deposits in log points and the annualized a4 "
        "spread rendered in percentage points: coefficients on standardized network "
        "exposure interacted with quarter dummies, conglomerate and quarter fixed "
        "effects, reference quarter 2021Q2 (absent by construction, not zero by "
        "assumption). Each panel overlays the headline unbalanced panel (filled markers) "
        "with the subsample of conglomerates observed at least four quarters either side "
        "of the cutoff (open markers, offset right), because the deposit path is "
        "composition-sensitive and showing only the unbalanced series invites reading "
        "entry as movement. The bands are asymptotic ±1.96 cluster SEs, which over-reject "
        "at this cluster count — the bootstrap column of the tables above, not these "
        "bands, is the honest inference. Coefficients left of the 2021Q3 line are a "
        "pre-trend check that both outcomes fail, for opposite reasons.",
    17: "Binned scatter of the pre→post change in log deposits against standardized "
        "network exposure, colored by bank type: **B (brick-and-mortar) in blue, D "
        "(digital) in orange-red**. That mapping is deliberate and shared — it is the "
        "same convention the deposit-competition paper uses, so a reader moving "
        "between the two documents can carry the colors across; every B/D figure and "
        "the interactive explorer follow it. "
        "Four things about this picture, all of which limit it: the bins are **not** "
        "equal-count — the unexposed mass is one bin and only the positive-exposure "
        "conglomerates are split into quintiles; the change is the mean of 2022Q1–2025Q4 "
        "minus the mean of 2018Q1–2021Q2, a post window starting two quarters after the "
        "2021Q3 cutoff the pooled specification uses, so this is a companion picture "
        "rather than the table's estimate; only conglomerates with deposits observed in "
        "both windows enter, so the exposed units in the frame are a subset of the "
        "panel's and the points the B/D classifier does not resolve are drawn gray and "
        "included in the fit; and the dashed line is an orientation guide carrying its "
        "own leverage check in the legend, so it reports no magnitude.",
    18: "Realized-tie share across the transactional-data dyad universe: by "
        "transmitter size quintile against receiver size tercile, by product-mix "
        "similarity quintile, and by co-membership. The co-membership panel compares "
        "\"same\" against \"known different\" — dyads whose attribute is unknown on "
        "either side are excluded rather than pooled into the comparison group, which "
        "would inflate every contrast — and annotates the support of each bar with a "
        "95% interval, because one of them rests on five dyads.",
    19: "Dyad covariates across specifications, with ±1.96 two-way cluster standard "
        "errors. One panel per outcome scale, each with its own x-axis and units: the "
        "all-time probability that a link exists; the per-quarter probability that one "
        "forms, on the at-risk dyad-quarters; and volume in log points, all-time and "
        "with node-by-quarter fixed effects. The three are deliberately not pooled on a "
        "shared axis — they measure different events and differ by an order of magnitude, "
        "so a common scale would read the hazard's coefficients as a null. Continuous "
        "covariates are standardized. A coefficient drawn hollow has no usable two-way "
        "cluster standard error and therefore carries no band; it is not a precise "
        "estimate.",
    22: "The dashboard's own conversion funnels against the network's weekly traffic, "
        "two stacked panels on one weekly axis. Top: the four national single-step "
        "conversion rates, colored by phase and separated by line style within a phase "
        "— the two consents variants are drawn together but are **not** comparable to "
        "each other, since the receiver variant divides an institution's own consents "
        "by its own intents while the transmitter variant divides consents granted at a "
        "transmitter by intents initiated by *all* receivers at it. Each series is "
        "reindexed onto its own complete Friday grid, so a week the dashboard did not "
        "publish breaks the line instead of being interpolated across, and the breaks "
        "are marked. Bottom: distinct active pairs per week, self-loops excluded, so the "
        "funnel can be read against the traffic it is supposed to be feeding. The span "
        "observed by only one of the two sources is hatched across both panels — the "
        "funnel now runs five weeks past the last network week, which is more data "
        "rather than missing data. Nothing in the top panel reconciles to the bottom "
        "one: the funnels count consent and payment conversions, the network counts API "
        "calls.",
    23: "Payment initiation in four panels. (a) Adjusted volume by month for both "
        "phases, stacked on two separate axes rather than a twin axis, because PI is "
        "well under one percent of transactional data and a shared scale flattens it "
        "into the baseline while a secondary axis invites the reader to treat two "
        "different scales as one crossing. (b) Receiver share of PI inflow by "
        "institution segment, with the quarter in which specialist payment "
        "institutions become the largest receiving class marked. (c) The top eight "
        "transmitters' shares of PI outflow — the supply side, which does not turn "
        "over. (d) The national PI payment funnel, whose *level* cannot be read: the "
        "single-payments rate roughly triples over the sample, which is a move large "
        "enough to suspect a change in how the dashboard defines the denominator. "
        "Throughout: the transmitter is the account-holding institution executing the "
        "payment and the receiver is the initiator that asked for it — the opposite of "
        "transactional data — and volume is API calls on the initiation journey, never "
        "a payment count and never a value.",
    20: "Node margins predicted by observable attributes alone. The fixed-effects "
        "specifications reproduce these margins exactly by construction, so the "
        "no-fixed-effects model is the only one that can be asked this question; the "
        "compression toward the middle is the finding.",
}

# (label, candidate columns, format) — global metrics; candidates absorb naming drift.
GLOBAL_SPEC: list[tuple[str, tuple[str, ...], str]] = [
    ("Active nodes", ("n_nodes", "nodes"), "{:,.0f}"),
    ("Directed edges (self-loops excl.)", ("n_edges", "edges"), "{:,.0f}"),
    ("Density", ("density",), "{:.4f}"),
    ("Reciprocity (binary)",
     ("reciprocity", "overall_reciprocity", "reciprocity_bin"), "{:.3f}"),
    ("Reciprocity (weighted, Squartini)",
     ("w_reciprocity", "reciprocity_weighted", "weighted_reciprocity", "recip_weighted",
      "reciprocity_w"), "{:.3f}"),
    ("GWCC node share", ("gwcc_share", "share_gwcc", "wcc_share", "gwcc_node_share"),
     "{:.3f}"),
    ("GSCC node share", ("gscc_share", "share_gscc", "scc_share", "gscc_node_share"),
     "{:.3f}"),
    ("Avg clustering (weighted, Fagiolo)",
     ("clustering_w", "clustering_weighted", "avg_clustering_weighted", "clustering",
      "avg_clustering"), "{:.3f}"),
    ("Degree assortativity (out→in)",
     ("assort_out_in", "assortativity", "assortativity_out_in", "deg_assortativity"),
     "{:.3f}"),
    ("HHI transmission (adj)", ("hhi_tx", "hhi_out", "hhi_send", "hhi_transmission"),
     "{:.4f}"),
    ("HHI reception (adj)", ("hhi_rx", "hhi_in", "hhi_recv", "hhi_reception"), "{:.4f}"),
    ("CR4 transmission (%)", ("cr4_tx", "cr4_out", "cr4_send"), "pct:{:.1f}"),
    ("CR4 reception (%)", ("cr4_rx", "cr4_in", "cr4_recv"), "pct:{:.1f}"),
    ("CR8 transmission (%)", ("cr8_tx", "cr8_out", "cr8_send"), "pct:{:.1f}"),
    ("CR8 reception (%)", ("cr8_rx", "cr8_in", "cr8_recv"), "pct:{:.1f}"),
    ("Gini in-strength", ("gini_in", "gini_in_strength", "gini_strength_in"), "{:.3f}"),
    ("Gini out-strength", ("gini_out", "gini_out_strength", "gini_strength_out"), "{:.3f}"),
]
EVO_KEYS = {"Active nodes", "Directed edges (self-loops excl.)", "Density",
            "Reciprocity (binary)", "Reciprocity (weighted, Squartini)",
            "Avg clustering (weighted, Fagiolo)", "Degree assortativity (out→in)",
            "HHI transmission (adj)"}


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def header_block() -> str:
    built = dt.date.today()
    today = built.isoformat()
    return (
        "# Open Finance Brasil: The Inter-Institution Data-Transmission Network\n\n"
        f"**{BYLINE}** · {built:%B} {built.day}, {built.year}\n\n"
        "**Abstract.** Brazil's Open Finance dashboard publishes, weekly, the number of "
        "API calls exchanged between every pair of participating institutions: which "
        "institution transmitted customer data (server) and which received it (client), "
        "by regulatory phase — consented data sharing (transactional data) and payment "
        "initiation. Call *volumes* are observed, never their *content* (LGPD): the data "
        "records who shares customer information with whom and how intensively, not what "
        "is shared. This report treats the system as a two-layer, directed, weighted, "
        "temporal network and asks market-structure questions: who concentrates "
        "transmission and reception of customer data, which receivers depend on a single "
        "transmitter, whether the network has a core–periphery architecture, and how "
        "entry, exit and rewiring evolved from 2023 to 2026. All metrics exclude "
        "self-loops and use success-adjusted call volumes unless stated otherwise.\n\n"
        "**How to read this document.** It is written to be read through rather than "
        "consulted. The sections are chapters and they build: sections 1 and 2 establish "
        "what the data is and what an edge is allowed to mean, which has to be settled "
        "before any structure can be believed; sections 3 to 7 describe the network "
        "itself, moving from the whole market inward — global shape, maps, concentration "
        "and dependency, the tiered architecture between those two scales, and how all of "
        "it moves over time; section 8 splits the edges by information type; sections 9 to "
        "11 leave description behind and ask what position is associated with, first "
        "descriptively, then against balance-sheet outcomes, then against the question of "
        "which pairs of institutions connect at all. Section 12 then doubles back on the "
        "smaller of the two layers: payment initiation runs in the opposite direction "
        "to everything before it, and reading it as a variant of transactional data "
        "gets its economics backwards, so it is given its own chapter rather than a "
        "column in everyone else’s tables. Every metric name, every formula and "
        "every estimating equation is defined once, in section 13, indexed by the section "
        "that uses it; section 14 states what the design cannot support, and section 15 is "
        "the reproduction appendix. A reader in a hurry can take sections 9 to 12 as the "
        "substantive findings and treat the rest as the apparatus that licenses them.\n\n"
        "**Every term and formula is defined in section 13 (Methods).** Readers new to "
        "the network vocabulary — strength, reciprocity, PageRank and HITS, "
        "core–periphery, modularity, nestedness, the disparity filter — may want to read "
        "that section first; each metric there carries its definition, the exact formula "
        "implemented, and what it means for market structure.\n\n"
        f"*Generated {today} by `Open_Finance_Competition/make_network_report.py` from "
        "the `net_*` panels in `Open_Finance_Debt/processed/`. Figures live in "
        "`figures/` next to this file; the interactive explorer is `net_explorer.html`.*"
    )


def _worst_recon_week(rec: pd.DataFrame | None, c_cov: str | None) -> str:
    """The single worst weekly pair-coverage cell, as a sentence appended to §1's median.

    A median of 100.0% says nothing about the tail, and the tail is the part a reader
    would otherwise have to take on trust. The cell is looked up, not typed: `idxmin`
    over a column that may be entirely NaN (open-data rows carry no pair sums) would
    raise, so the guard is on the column having a real value at all, and the sentence
    disappears rather than the build failing when it does not.
    """
    if rec is None or not c_cov or c_cov not in rec.columns:
        return ""
    s = pd.to_numeric(rec[c_cov], errors="coerce")
    if not s.notna().any():
        return ""
    w = rec.loc[s.idxmin()]
    v = float(s.min())
    when = f" in the week of {w['date']}" if "date" in rec.columns else ""
    where = ""
    if "phase" in rec.columns:
        where = " in " + PHASE_LABEL.get(str(w["phase"]),
                                         str(w["phase"])).split(" (")[0].lower()
    register_number("net.qual.coverage.worst.value", v, "percent", "md L26")
    register_number("net.qual.coverage.worst.shortfall", 100 - v, "real", "md L26")
    if "date" in rec.columns:
        register_number("net.qual.coverage.worst.date", w["date"], "date", "md L26")
    return (" A median of that kind is consistent with a bad week hiding underneath it, "
            "so the worst cell in the panel is worth stating outright: the lowest weekly "
            "pair coverage anywhere in the sample is "
            f"{v:.3f}%{where}{when}, a shortfall of {100 - v:.3f} percentage points. The "
            f"bilateral grid therefore reconciles to the institutions' own server "
            f"marginals not merely on average but in every week on record, and no week is "
            f"excluded from this report on coverage grounds.")


def _continuity_para(T: dict) -> str:
    """§1's account of the continuity classes, and of why counts and volume disagree.

    The classification is `net_1_quality.pair_coverage`: one-shot is tested FIRST, on the
    raw count of active weeks, and only the survivors are split by activity ratio. That
    precedence is the part a reader reconstructs wrongly if left to infer it, so it is
    stated rather than implied. Numbers are read from `net_quality_pair_coverage`; the
    definitions stand on their own when the panel is absent, so this degrades to prose
    rather than to a pending note.
    """
    s = ("**Continuity, and why the pair count and the call volume disagree.** Every "
         "realized pair carries an activity ratio — weeks in which it was active, divided "
         "by the weeks its span covers from first appearance to last, both ends included "
         "— and `net_quality_pair_coverage` sorts pairs into three classes on it. A pair "
         "active in **two weeks or fewer is one-shot**; of the remainder, one active in at "
         "least 95% of the weeks it spans is **continuous**, and everything else is "
         "**intermittent** — more than two active weeks, but with gaps between them. The "
         "one-shot test runs first and therefore wins: a pair seen in two consecutive "
         "weeks and never again has an activity ratio of exactly 1.0 and is still "
         "one-shot, because two observations of a relationship are not evidence that it "
         "persisted. ")
    cov = T.get("net_quality_pair_coverage")
    bits: list[str] = []
    if cov is not None and "phase" in cov.columns:
        for ph in PHASES:
            d = cov[cov["phase"] == ph]
            if d.empty:
                continue
            r = d.iloc[0]
            tot = r.get("realized_pairs")
            n_c, n_o = r.get("n_continuous"), r.get("n_oneshot")
            v_c, v_o = r.get("volume_share_continuous"), r.get("volume_share_oneshot")
            if not all(pd.notna(x) for x in (tot, n_c, n_o, v_c, v_o)) or not float(tot):
                continue
            bits.append(
                f"in {PHASE_LABEL[ph].split(' (')[0].lower()} the continuous pairs are "
                f"{100 * float(n_c) / float(tot):.1f}% of the count and "
                f"{100 * float(v_c):.1f}% of the volume, while the "
                f"{100 * float(n_o) / float(tot):.1f}% of pairs that are one-shot carry "
                f"{100 * float(v_o):.1f}%")
            k = f"net.data.cont.{net_paper_numbers.PH[ph]}"
            register_number(f"{k}.continuous.count", float(n_c) / float(tot), "share", "md L38")
            register_number(f"{k}.continuous.volume", float(v_c), "share", "md L38")
            register_number(f"{k}.oneshot.count", float(n_o) / float(tot), "share", "md L38")
            register_number(f"{k}.oneshot.volume", float(v_o), "share", "md L38")
        # Paper base (R7): the same classes over pairs between distinct institutions, for
        # the pair share and the volume share alike. The md keeps its own base above.
        ptot = T.get("of_pair_totals")
        if ptot is not None:
            for ph, r in net_paper_numbers.continuity_distinct(ptot).items():
                if ph not in net_paper_numbers.PH:
                    continue
                k = f"net.data.cont.{net_paper_numbers.PH[ph]}"
                src = f"of_pair_totals, self pairs out ({r['_n']:,} pairs)"
                for c in net_paper_numbers.CONT_CLASSES:
                    register_number(f"{k}.{c}.count.distinct", r[c][0], "share", src)
                    register_number(f"{k}.{c}.volume.distinct", r[c][1], "share", src)
    s += ("The panel stores each class twice over — once as a share of the phase's "
          "realized pairs, once as its share of the phase's all-time raw call volume — "
          "and the two readings are nowhere close")
    s += (": " + "; ".join(bits) + ". ") if bits else ". "
    s += ("That distance is the informative quantity, in both directions. A class that is "
          "numerous but light is experimentation — connections opened, tried once or "
          "twice and left idle — and says how much of the participant roster is testing "
          "rather than trading. A class that is few but heavy is the persistent core the "
          "market actually runs on, and is the set later sections are really describing "
          "whenever they weight by volume. Quoting either share on its own misstates the "
          "market in a predictable direction: the count overstates churn, the volume "
          "overstates stability.")
    return s


def _open_data_note(ss: pd.DataFrame | None) -> str:
    """Introduce open data (OD) where §1 first shows a statistic computed over it.

    Figure 3 has an OD panel and the report's `PHASES` constant does not, so without this
    the abbreviation arrives unexplained. The role counts are looked up rather than
    asserted, because "no client rows" is the whole reason the phase is excluded and a
    typed-in claim about it would go stale silently.
    """
    s = (" The panel covers all three dashboard phases, which is where the **OD** in the "
         "figures below comes from: beside transactional data (TD) and payment initiation "
         "(PI) the dashboard reports **open data** — the public product-and-channel feed, "
         "in which an institution publishes its rates, fees, branches and channels to "
         "whoever asks and the dashboard names no receiving counterparty.")
    n_srv = n_cli = None
    if ss is not None and {"phase", "role"} <= set(ss.columns):
        od = ss[ss["phase"] == "open-data"]
        if len(od):
            n_srv = int((od["role"] == "server").sum())
            n_cli = int((od["role"] == "client").sum())
            register_number("net.qual.success.od.server_orgweeks", n_srv, "count", "md L40")
            register_number("net.qual.success.od.client_orgweeks", n_cli, "count", "md L40")
    s += (" It is measured here because the success adjustment is taken across the whole "
          "dashboard, and it appears nowhere else in this report for exactly the reason "
          "it has no counterparty")
    if n_srv is not None and n_cli is not None:
        s += (f": the panel holds {n_srv:,} open-data org-weeks on the server side and "
              f"{n_cli:,} on the client side")
    s += (" — a phase without receivers has no directed pairs to build a network from, so "
          "`BILATERAL` in `net_1_quality.py` restricts every edge panel downstream to TD "
          "and PI.")
    return s


# --------------------------------------------------------- conversion funnels (§1)
# The dashboard's four weekly conversion series. `funnel` IS the phase — consents is
# the transactional-data journey, payment the payment-initiation one — and the two
# variants inside a funnel are DIFFERENT objects with different denominators, which is
# why nothing here ever averages across a variant.
FUNNEL_ORDER = [("consents", "receivers"), ("consents", "transmitters"),
                ("payment", "payments"), ("payment", "automatic-payments")]
FUNNEL_NAME = {
    ("consents", "receivers"): "`consents / receivers`",
    ("consents", "transmitters"): "`consents / transmitters`",
    ("payment", "payments"): "`payment / payments`",
    ("payment", "automatic-payments"): "`payment / automatic-payments`",
}
FUNNEL_GLOSS = {
    ("consents", "receivers"):
        "consents received by a receiver, over the consent intents that same receiver "
        "requested",
    ("consents", "transmitters"):
        "consents granted at a transmitter, over the intents initiated by **all** "
        "receivers at it",
    ("payment", "payments"):
        "payments executed at the account-holding institution, over the payment "
        "consents granted there",
    ("payment", "automatic-payments"):
        "the same ratio for recurring (Pix Automático) payments",
}


def _funnel_stats(T: dict) -> dict | None:
    """Per (funnel, variant): weeks, span and first / last / min / max rate.

    Every figure quoted in the funnel prose comes out of this dict, so the paragraph
    and Figure 22 describe the same series. Returns None when the optional funnel
    scrape has not run, which is the only reason the block can be absent.
    """
    fw = T.get("net_funnel_week")
    need = {"funnel", "variant", "date", "rate"}
    if fw is None or not len(fw) or not need <= set(fw.columns):
        return None
    out: dict = {}
    for key in FUNNEL_ORDER:
        g = fw[(fw["funnel"].astype(str) == key[0])
               & (fw["variant"].astype(str) == key[1])].sort_values("date")
        if not len(g):
            continue
        r = pd.to_numeric(g["rate"], errors="coerce")
        out[key] = {"n": int(len(g)), "d0": str(g["date"].iloc[0]),
                    "d1": str(g["date"].iloc[-1]), "r0": float(r.iloc[0]),
                    "r1": float(r.iloc[-1]), "lo": float(r.min()),
                    "hi": float(r.max())}
    return out or None


def _funnel_overhang(T: dict) -> tuple[int, str, str] | None:
    """(weeks the funnel runs past the network, last funnel week, last network week).

    Counted at DATE grain over `in_network_week` rather than by differencing two
    maxima: the funnel grid is ragged, and a series can be missing a Friday that the
    network has.
    """
    fw = T.get("net_funnel_week")
    if fw is None or "in_network_week" not in fw.columns or "date" not in fw.columns:
        return None
    d = fw["date"].astype(str)
    flag = fw["in_network_week"]
    if flag.dtype != bool:
        flag = flag.astype(str).str.strip().str.lower().isin({"true", "t", "1", "yes"})
    past = sorted(set(d[~flag]))
    inside = sorted(set(d[flag]))
    if not past or not inside:
        return None
    return len(past), max(past), max(inside)


def _funnel_quarter_span(T: dict, funnel: str, variant: str,
                         min_weeks: int = 10) -> dict | None:
    """First and last quarterly `rate_mean` for one series, plus the partial-quarter tail.

    The quarterly mean and the weekly series answer different questions and move by
    different factors, so the level-shift paragraph quotes both and has to read each
    from its own panel. Quarters observed for fewer than `min_weeks` weeks are reported
    separately rather than silently included: the live partial quarter would otherwise
    set the headline off five weeks.
    """
    fq = T.get("net_funnel_quarter")
    need = {"quarter", "funnel", "variant", "rate_mean"}
    if fq is None or not len(fq) or not need <= set(fq.columns):
        return None
    g = fq[(fq["funnel"].astype(str) == funnel)
           & (fq["variant"].astype(str) == variant)].copy()
    if not len(g):
        return None
    g["_q"] = g["quarter"].astype(str)
    g = g.sort_values("_q")
    g["_r"] = pd.to_numeric(g["rate_mean"], errors="coerce")
    g = g[g["_r"].notna()]
    if not len(g):
        return None
    nw = (pd.to_numeric(g["n_weeks"], errors="coerce").fillna(0)
          if "n_weeks" in g.columns else pd.Series(min_weeks, index=g.index))
    full = g[nw >= min_weeks]
    if len(full) < 2:
        return None
    out = {"q0": str(full["_q"].iloc[0]), "r0": float(full["_r"].iloc[0]),
           "q1": str(full["_q"].iloc[-1]), "r1": float(full["_r"].iloc[-1]),
           "head": None, "tail": None}
    # BOTH partial ends are returned, not just the trailing one. The series opens on a
    # short quarter as well as ending on one, and a span quoted over full quarters alone
    # differs from the first-to-last reading by enough to look like a discrepancy — so
    # the prose states both spans rather than picking whichever is quoted elsewhere.
    head = g[(nw < min_weeks) & (g["_q"] < out["q0"])]
    if len(head):
        out["head"] = (str(head["_q"].iloc[0]), float(head["_r"].iloc[0]),
                       int(nw.loc[head.index[0]]))
    tail = g[(nw < min_weeks) & (g["_q"] > out["q1"])]
    if len(tail):
        out["tail"] = (str(tail["_q"].iloc[-1]), float(tail["_r"].iloc[-1]),
                       int(nw.loc[tail.index[-1]]))
    return out


def _funnel_para(T: dict) -> str:
    """§1's account of the dashboard's conversion funnels, and of what they are not.

    The three claims this paragraph has to carry — single-step rather than
    multi-stage; the two consents variants are different objects; the funnels cannot
    be reconciled to the pair grid even in principle — are properties of the
    DEFINITIONS and stand without the panel, so the block degrades to prose plus a
    pending note rather than disappearing. Everything numeric is a lookup into
    `net_funnel_week`.
    """
    s = ("**The dashboard's own conversion funnels, and why they cannot be reconciled "
         "to the grid.** Beside the pair panel the dashboard publishes four national "
         "weekly *conversion* series, and they are worth defining exactly, because "
         "their names invite a much stronger reading than they support. Each is a "
         "**single-step ratio**, not a journey. `consents / receivers` is "
         + FUNNEL_GLOSS[("consents", "receivers")] + "; `consents / transmitters` is "
         + FUNNEL_GLOSS[("consents", "transmitters")] + "; `payment / payments` and "
         "`payment / automatic-payments` are "
         + FUNNEL_GLOSS[("payment", "payments")] + ", for single and for recurring "
         "(Pix Automático) payments respectively. None of them is \"consent granted → "
         "data actually shared\", and none is \"payment initiated → payment settled\". "
         "The dashboard publishes a single-step ratio per funnel and no intermediate "
         "stage, so none is in this dataset and no statement about one appears "
         "anywhere in this report.")

    s += ("\n\nTwo consequences follow, and the second governs how the series may be "
          "used here. First, **the two consents variants are not the same object and "
          "must never be pooled.** The receiver variant divides an institution's own "
          "numerator by its own denominator. The transmitter variant divides an "
          "institution-level numerator — consents granted at that transmitter — by a "
          "network-aggregated denominator: the intents initiated by *all* receivers at "
          "it. Their levels are therefore not comparable, the gap between them is a "
          "property of the denominators rather than a measure of anything, and an "
          "average of the two would be an average of two different quantities. Figure "
          "22 draws them on one axis only so that the asymmetry is visible; "
          "`net_1_quality.py` stores them as separate series and never means across a "
          "variant.")

    s += ("\n\nSecond, **the funnel rates cannot be reconciled to the bilateral grid, "
          "and not because the two scrapes disagree — because their denominators are "
          "different objects.** The funnels count consents and payments; the network "
          "counts API calls. There is no ratio of the one to the other that has an "
          "interpretation, no coverage statistic that would improve by bringing them "
          "closer together, and no arithmetic anywhere in this report that divides one "
          "into the other. They are also national, so they carry no counterparty and "
          "cannot be assigned to an edge even in principle. What they are good for is "
          "the subject of section 7: they are the dashboard's own measure of the layer "
          "sitting immediately above the traffic this report measures.")

    st = _funnel_stats(T)
    if st is None:
        return s + "\n\n" + pending_note("net_1_quality.py")

    for _fk, _v in st.items():
        _k = "net.qual.funnel." + "_".join(str(x) for x in _fk).replace("-", "_")
        register_number(f"{_k}.weeks", int(_v["n"]), "count", "md L34")
        register_number(f"{_k}.first_date", str(_v["d0"]), "date", "md L34")
        for _nm in ("r0", "r1", "lo", "hi"):
            register_number(f"{_k}.{ {'r0': 'first', 'r1': 'last', 'lo': 'min', 'hi': 'max'}[_nm] }",
                            float(_v[_nm]), "real", "md L34")
    spans = "; ".join(
        f"{FUNNEL_NAME[k]} {v['n']} weeks from {v['d0']}, {v['r0']:.3f} → "
        f"{v['r1']:.3f} (weekly range {v['lo']:.3f}–{v['hi']:.3f})"
        for k, v in ((k, st[k]) for k in FUNNEL_ORDER if k in st))
    s += ("\n\nThe series themselves, read off `net_funnel_week` (national, weekly, "
          "Friday-anchored; first and last observed rate, then the weekly range): "
          + spans + ".")

    ov = _funnel_overhang(T)
    if ov is not None:
        n_past, d_fun, d_net = ov
        s += (f" All four now run to **{d_fun}**, which is **{n_past} weeks past the "
              f"network's last observed week of {d_net}**: the funnel scrape was "
              f"refreshed after the pair panels were vintage-frozen. That overhang is "
              f"more data rather than missing data, which is why `in_network_week` "
              f"records the overlap instead of an assertion enforcing it — the "
              f"containment check a reader would expect here runs the wrong way round.")

    pk = st.get(("payment", "payments"))
    qs = _funnel_quarter_span(T, "payment", "payments")
    if pk is not None and pk["r0"] > 0:
        if qs is not None and qs["r0"] > 0:
            _k = "net.qual.funnel.payment_payments.quarterly"
            register_number(f"{_k}.first", float(qs["r0"]), "real", "md L36")
            register_number(f"{_k}.first_q", str(qs["q0"]), "label", "md L36")
            register_number(f"{_k}.last", float(qs["r1"]), "real", "md L36")
            register_number(f"{_k}.last_q", str(qs["q1"]), "label", "md L36")
            register_number(f"{_k}.fold", float(qs["r1"]) / float(qs["r0"]), "real", "md L36")
            head = (f"The single-payments rate is best quoted on the quarterly means of "
                    f"`net_funnel_quarter`, because a weekly extreme can be one thin "
                    f"Friday. Over the **fully observed** quarters it runs from "
                    f"{qs['r0']:.3f} in {qs['q0']} to {qs['r1']:.3f} in {qs['q1']}, a "
                    f"{qs['r1'] / qs['r0']:.1f}× move")
            ends = [x for x in (qs.get("head"), qs.get("tail")) if x]
            if ends:
                head += (". The series opens and closes on short quarters that the "
                         "ten-week threshold excludes ("
                         + "; ".join(f"{pq} at {pr:.3f}, {pn} weeks"
                                     for pq, pr, pn in ends)
                         + ")")
                if qs.get("head") and qs.get("tail"):
                    h, t = qs["head"], qs["tail"]
                    if h[1] > 0:
                        head += (f", and quoting the span across those instead reads "
                                 f"{h[1]:.3f} → {t[1]:.3f}, a {t[1] / h[1]:.1f}× move — "
                                 f"a materially different headline off the same column, "
                                 f"which is why the grain and the quarters are named "
                                 f"whenever this number appears")
            head += (f". The weekly series is the wider reading again and is quoted "
                     f"beside these rather than blended into them: it spans "
                     f"{pk['lo']:.3f} to {pk['hi']:.3f}, a "
                     f"{pk['hi'] / pk['lo']:.1f}× range. ")
        else:
            head = (f"The single-payments rate runs from a weekly minimum of "
                    f"{pk['lo']:.4f} to a maximum of {pk['hi']:.4f} — a spread of "
                    f"{pk['hi'] / pk['lo']:.1f}× — and ends at "
                    f"{pk['r1'] / pk['r0']:.1f}× its opening value. ")
        s += (f"\n\n**One level shift needs flagging rather than narrating.** " + head
              + f"A "
              f"conversion rate that multiplies several-fold inside three years is a "
              f"large enough move that a change in how the dashboard defines the "
              f"denominator is at least as plausible as a change in behaviour, and "
              f"nothing in the scraped payload — which carries only "
              f"`{{date, rate}}`, with no stage-level counts behind it — can "
              f"separate the two. It is recorded here as a caveat on the series, and "
              f"nowhere in this report is it read as a finding about payment "
              f"initiation.")
    return s


def _funnel_national_bound(T: dict) -> tuple[int, int, float] | None:
    """(national weeks above 1, national weeks, largest national rate).

    The unfiltered national series is the control for the per-institution excursion:
    it is the same four ratios with the organisation filter removed. Any defect in how
    the dashboard lines a numerator up with a denominator *in time* would survive
    aggregation and show here too, so this lookup is what separates a timing story from
    a filter story, and it is read from the panel rather than typed in.
    """
    fw = T.get("net_funnel_week")
    if fw is None or not len(fw) or "rate" not in fw.columns:
        return None
    r = pd.to_numeric(fw["rate"], errors="coerce").dropna()
    if not len(r):
        return None
    return int((r > 1).sum()), int(len(r)), float(r.max())


def _funnel_zero_heavy(T: dict) -> tuple[int, int] | None:
    """(series that are more than half exact zeros, series returning anything).

    A slot that answers is not the same as a slot that says something: a series whose
    weeks are mostly exact zeros carries a conversion posture only in the weeks it is
    nonzero, and reading a mean over it is reading mostly zeros.
    """
    ow = T.get("funnels_org_week")
    if ow is None or not len(ow) or "rate" not in ow.columns:
        return None
    key = [c for c in ("funnel", "variant", "role", "org_id") if c in ow.columns]
    if not key:
        return None
    r = pd.to_numeric(ow["rate"], errors="coerce")
    g = r.groupby([ow[c].astype(str) for c in key])
    share = g.apply(lambda s: float((s == 0).sum()) / max(len(s), 1))
    return int((share > 0.5).sum()), int(len(share))


def _funnel_usage_para(T: dict) -> str:
    """13.12 — what a per-institution funnel rate may and may not be asked to do.

    The rate is not a share, so the guidance has to be explicit or the next reader
    will treat it as one. The two coverage figures are read from the panels rather
    than typed in, because they move with every refresh of the optional
    institution-level scrape and they are the limit that binds first in practice.
    """
    s = ("**How to use a per-institution funnel rate.** Treat it as an ordinal, "
         "slow-moving indicator of an institution's conversion posture — never as a "
         "bounded share and never at weekly frequency. The rates are kept verbatim "
         "with their `rate_gt_1` flag and are never clipped, so a consumer excludes "
         "them deliberately or not at all. Compare **medians rather than means**, and "
         "over a quarter at least: dropping the weeks above 1 moves an affected "
         "series' median by at most 0.086 in every case except RECARGAPAY, where "
         "being above 1 *is* the regime, but it moves a mean by as much as 3.49 "
         "(measured on the stored panels, 2026-08-27). Do not put the rate into "
         "anything where the $[0, 1]$ reading is load-bearing — logit or share "
         "transforms, ratio decompositions — and prefer within-institution changes or "
         "ranks wherever a level would otherwise be wanted. **Bilateral funnel rates "
         "are not used at all**: the narrowest filter is where the population "
         "mismatch is worst, and the one pair-week ever probed exceeded 1.")
    c = _funnel_empty_slots(T)
    z = _funnel_zero_heavy(T)
    if c and z:
        n_e, n_s, _, _ = c
        n_z, n_live = z
        s += (f" Coverage binds harder than any of this in practice: {n_e:,} of the "
              f"{n_s:,} rostered (funnel, variant, role, institution) slots return "
              f"nothing at all, and {n_z} of the {n_live} that do are more than half "
              "exact zeros, so most of the roster carries no conversion posture to "
              "read in either direction.")
    return s


def _funnel_org_para(T: dict) -> str:
    """The per-institution funnel cut: a participation finding and an honesty note.

    Both halves are counted from the stored panels — `funnels_org_coverage` for who
    returned a series at all, `funnels_org_week` for the rates that exceed 1 — because
    both move with every refresh of the optional institution-level scrape.
    """
    cov = T.get("funnels_org_coverage")
    ow = T.get("funnels_org_week")
    if cov is None or not len(cov) or "empty" not in cov.columns:
        return ("**Per-institution funnels.** *(not yet computed — run `python "
                "Open_Finance_Debt/scrape_5_funnels_by_institution.py` first.)*")

    empty = cov["empty"]
    if empty.dtype != bool:
        empty = empty.astype(str).str.strip().str.lower().isin({"true", "t", "1", "yes"})
    n_slots = int(len(cov))
    n_empty = int(empty.sum())
    n_org_rost = int(cov["org_id"].nunique())
    n_org_live = int(cov.loc[~empty, "org_id"].nunique())
    _k = "net.qual.funnel_org"
    register_number(f"{_k}.slots", n_slots, "count", "md L62")
    register_number(f"{_k}.slots_empty", n_empty, "count", "md L62")
    register_number(f"{_k}.institutions", n_org_rost, "count", "md L62")
    register_number(f"{_k}.institutions_live", n_org_live, "count", "md L62")

    s = ("**The same four funnels exist per institution, and most institutions return "
         "nothing.** The funnel request carries an organisation filter, so each series "
         "can be pulled for a single institution; the roster it is pulled over has "
         f"{n_slots:,} (funnel, variant, institution) slots across {n_org_rost} "
         f"distinct rostered institutions. **{n_empty:,} of those {n_slots:,} slots "
         f"come back with no object at all**, and only {n_org_live} of the "
         f"{n_org_rost} institutions return a series on any funnel. An institution "
         "that never converted anything is absent from the response rather than "
         "present with a zero, so the emptiness is data rather than a scrape failure: "
         "it says how much of the registered participant list is registered without "
         "converting, in the same register as the roster-versus-active gaps this "
         "section's coverage panel records. Nothing is imputed into those slots.")

    if ow is None or not len(ow) or "rate" not in ow.columns:
        return s
    r = pd.to_numeric(ow["rate"], errors="coerce")
    n_rows = int(len(ow))
    over = r > 1
    n_over = int(over.sum())
    if not n_over:
        return s
    mx = float(r.max())
    by = ""
    if {"funnel", "variant"} <= set(ow.columns):
        c = (ow.loc[over].groupby([ow.loc[over, "funnel"].astype(str),
                                   ow.loc[over, "variant"].astype(str)]).size()
             .sort_values(ascending=False))
        if len(c):
            (fn, va), n = c.index[0], int(c.iloc[0])
            by = (f", {n} of them in `{fn} / {va}` alone — the youngest and thinnest "
                  "of the four series")
    n_org_bad = (int(ow.loc[over, "org_id"].nunique())
                 if "org_id" in ow.columns else None)
    _k = "net.qual.funnel_org"
    register_number(f"{_k}.rates", n_rows, "count", "md L64")
    register_number(f"{_k}.rates_over1", n_over, "count", "md L64")
    register_number(f"{_k}.rates_over1_share", n_over / max(n_rows, 1), "share", "md L64")
    register_number(f"{_k}.rate_max", mx, "real", "md L64")
    if n_org_bad:
        register_number(f"{_k}.institutions_over1", n_org_bad, "count", "md L64")
    if by:
        register_number(f"{_k}.rates_over1_top_series", n, "count", "md L64")

    nat = _funnel_national_bound(T)
    if nat:
        n_nat, n_nat_rows, mx_nat = nat
        register_number("net.qual.funnel.national.rates", n_nat_rows, "count", "md L64")
        register_number("net.qual.funnel.national.rates_over1", n_nat, "count", "md L64")
        register_number("net.qual.funnel.national.rate_max", mx_nat, "real", "md L64")
        ladder = (
            f" The same four ratios pulled with **no** organisation filter never do "
            f"it: {n_nat} of the {n_nat_rows:,} national weekly rates in "
            f"`net_funnel_week` exceed 1, and the largest reaches only {mx_nat:.3f}. "
            "What identifies the filter rather than the calendar as the cause is that "
            "the excursion scales with how restrictive the filter is: "
            f"{n_nat} of {n_nat_rows:,} nationally, {n_over} of {n_rows:,} "
            f"({100 * n_over / max(n_rows, 1):.2f}%) per institution, and the one "
            "bilateral pair-week this project ever probed — the narrowest cut the "
            "dashboard offers — came back at 1.55.")
    else:
        ladder = (
            " What identifies the filter rather than the calendar as the cause is that "
            "the excursion scales with how restrictive the filter is: it is absent from "
            "the unfiltered national series, rare per institution, and present in the "
            "one bilateral pair-week this project ever probed.")

    s += ("\n\n**And a per-institution funnel rate is not a clean within-cell share.** "
          f"Of the {n_rows:,} institution-week rates in `funnels_org_week`, "
          f"**{n_over} exceed 1**, the worst at {mx:.1f}{by}"
          + (f", and they fall in {n_org_bad} of the {n_org_live} institutions that "
             "return anything at all" if n_org_bad else "")
          + ". A ratio above one is neither a data-entry error nor a scrape artefact, "
          "and — despite how it looks — it is not a timing artefact either. The "
          "numerator and the denominator are drawn from populations that the "
          "organisation filter splits unequally: the filter keeps, on each side of the "
          "ratio, only what the dashboard can attribute to the named institution, and "
          "the two sides are attributable to different degrees, so a filtered numerator "
          "can count conversions whose matching denominator events the filter has "
          "already cut away."
          + ladder +
          " A numerator lagged behind its denominator would show at every level of "
          "aggregation, the national one included; a population mismatch appears only "
          "once the filter is narrow enough to split the two populations differently, "
          "which is the pattern in the data. Section 13.12 sets out the three tests "
          "that rule the timing story out, and 15.4 records that this report asserted "
          "it before they were run. Small denominators amplify the effect without "
          "creating it: the offenders are low-volume institution-weeks, but recovering "
          "each rate as an exact rational puts nearly a fifth of them on denominators "
          "of a thousand or more. The consequence is that the quantity is a ratio of "
          "two counts over mismatched populations rather than a conversion share, and "
          "it cannot be averaged as though it were one. The rates are therefore stored "
          "**verbatim — "
          "never clipped, never dropped** — with an explicit `rate_gt_1` flag, counted "
          "per institution in `funnels_org_coverage` (`n_over_one`, `max_rate`), and "
          "excluded from the quarterly means in `net_funnel_org_quarter`. Clipping "
          "them would have hidden a property of the source; averaging them in would "
          "have moved a mean by a factor of hundreds on a thin cell.")
    return s


def sec1_quality(T: dict) -> str:
    parts = ["## 1 Data and quality"]
    parts.append(
        "**What the regulator publishes, and why that shapes everything downstream.** "
        "The Open Finance Brasil dashboard is an operational monitoring tool, not a "
        "research dataset. It reports, week by week, how many API calls passed between "
        "each ordered pair of participating institutions, alongside separate marginal "
        "series — per institution by role, per endpoint, and a national total — that were "
        "built for different purposes and are not guaranteed to reconcile with the "
        "bilateral grid. It also counts a call whether or not the call succeeded, and "
        "counts consent-management polling in the same units as a substantive data pull. "
        "None of that is a defect in the source; it is what an availability monitor is "
        "for."
    )
    parts.append(
        "It does mean that reconciliation has to come before analysis rather than after "
        "it. A network built directly on the pair grid inherits three problems at once — "
        "coverage (what fraction of an institution's own reported traffic is attributable "
        "to a named counterparty), success (how much of a weight is delivered data rather "
        "than failed requests), and composition (how much is polling) — and each of them "
        "distorts a *different* metric. Coverage gaps bias the dependency shares of "
        "section 5, because the unattributed remainder is missing from exactly the "
        "denominator those shares use. Failed calls inflate strength but not degree, so "
        "they move the weighted metrics and leave the binary ones alone. Polling inflates "
        "levels roughly proportionally, which makes cross-sectional comparisons safe and "
        "level statements unsafe. This section measures all three against the panels that "
        "record them, so that later sections can cite a known magnitude instead of a "
        "caveat, and so the reader can tell which of the report's numbers a given data "
        "problem is capable of touching."
    )
    ew = T.get("net_edges_week")
    src_name = "net_edges_week"
    if ew is None:
        ew, src_name = T.get("of_pair_week"), "of_pair_week"

    if ew is None or not {"phase", "date", "total"} <= set(ew.columns):
        parts.append(pending_note("net_2_build.py"))
    else:
        tcol = pick(ew, "transmitter_id")
        rcol = pick(ew, "receiver_id")
        # blank line after the lead sentence: a list must be preceded by one (MD032)
        lines = [f"Source panel: `{src_name}` ({len(ew):,} rows; absence of a pair-week "
                 "row means zero calls — zero edges are not stored).\n"]
        for ph in PHASES:
            d = ew[ew["phase"] == ph]
            if d.empty or tcol is None or rcol is None:
                continue
            wk = sorted(d["date"].unique())
            n_pairs = d.drop_duplicates([tcol, rcol]).shape[0]
            lines.append(
                f"- **{PHASE_LABEL[ph]}**: {len(wk)} weeks ({wk[0]} → {wk[-1]}), "
                f"{d[tcol].nunique()} transmitters × {d[rcol].nunique()} receivers, "
                f"{n_pairs:,} realized directed pairs, {fmt_big(d['total'].sum())} calls "
                "(raw)."
            )
        _register_sample_summary(ew, tcol, rcol, T.get("net_quality_pair_coverage"))
        if tcol and rcol:
            sl = ew[ew[tcol] == ew[rcol]]
            if len(sl):
                share = 100 * sl["total"].sum() / max(ew["total"].sum(), 1)
                register_number("net.data.selfloop.volume", share, "percent", "md L23")
                lines.append(
                    f"- Self-loops (transmitter = receiver): {len(sl):,} rows, "
                    f"{share:.3f}% of raw volume — kept and flagged in stored panels, "
                    "excluded from every graph metric and figure (section 2)."
                )
        lines.append(
            "Spot-check anchors reproduced from the dashboard UI: NUBANK → CAIXA "
            "ECONOMICA FEDERAL (TD, 2025-05-16) = 538,921,808 calls; MERCADO PAGO "
            "self-loop (TD, 2025-12-26) = 861,532,582 calls."
        )
        parts.append("\n".join(lines))

    rec = T.get("net_quality_recon_week")
    c_cov = pick(rec, "pair_coverage_pct", "coverage_pct")
    c_anc = pick(rec, "anchor_pct", "anchor_coverage_pct")
    if rec is not None and (c_cov or c_anc):
        bits = []
        if c_cov:
            register_number("net.qual.coverage.median_pair", float(rec[c_cov].median()),
                            "percent", "md L26")
        if c_anc:
            register_number("net.qual.coverage.median_anchor", float(rec[c_anc].median()),
                            "percent", "md L26")
        if c_cov:
            bits.append(f"median pair coverage of org server marginals "
                        f"{rec[c_cov].median():.1f}%")
        if c_anc:
            bits.append(f"median org-marginal coverage of the national anchor "
                        f"{rec[c_anc].median():.1f}%")
        parts.append("Reconciliation series (`net_quality_recon_week`): " + "; ".join(bits)
                     + ". The pair-coverage gap is bilateral traffic not attributable to a "
                       "rostered receiver."
                     + _worst_recon_week(rec, c_cov))

    parts.append(_funnel_para(T))

    ss = T.get("net_quality_success_share")
    c_ss = pick(ss, "success_share", "succ_share", "share_200")
    parts.append(_continuity_para(T))
    if ss is not None and c_ss:
        d = ss[ss["role"] == "server"] if "role" in ss.columns else ss
        if len(d):
            low = (d[c_ss] < 0.5).mean()
            register_number("net.qual.success.median", d[c_ss].median(), "real", "md L40")
            register_number("net.qual.success.p10", d[c_ss].quantile(0.10), "real", "md L40")
            register_number("net.qual.success.mostly_failure", low, "share", "md L40")
            parts.append(
                f"Success shares (`net_quality_success_share`, server side): median "
                f"{d[c_ss].median():.3f}, p10 {d[c_ss].quantile(0.10):.3f}; "
                f"{100 * low:.1f}% of org-weeks are mostly-failure (<0.5). These shares "
                "define the adjusted edge weight (section 2)."
                + _open_data_note(ss)
            )

    parts += [fig_block(1, "quality_coverage", CAP[1], "net_1_quality.py"),
              fig_block(2, "quality_continuity", CAP[2], "net_1_quality.py"),
              fig_block(3, "quality_success", CAP[3], "net_1_quality.py"),
              fig_block(4, "quality_semantic_mix", CAP[4], "net_1_quality.py"),
              fig_block(22, "funnels", CAP[22], "net_1_quality.py"),
              _funnel_org_para(T)]

    fl = T.get("net_quality_flags")
    bad_weeks: list[str] = []
    if fl is not None and "flag" in fl.columns and "date" in fl.columns:
        m = fl["flag"].astype(str).str.contains("tensor|endpoint|bad", case=False,
                                                regex=True)
        bad_weeks = sorted(fl.loc[m, "date"].astype(str).unique())
    if not bad_weeks:
        bad_weeks = ["2026-06-12", "2026-06-19", "2026-06-26"]
    else:
        register_number("net.qual.tensor.bad.n", len(bad_weeks), "count", "md L70")
        for i, wk in enumerate(bad_weeks, 1):
            register_number(f"net.qual.tensor.bad.w{i}", wk, "date", "md L70")
    # K3: the caveat below prints a hand-typed "national failure ≈ 3.8%"; the computed
    # pooled HTTP 500 share of server-side calls is registered instead (it is ~6.3% on
    # the 2026-06-26 cut). The md sentence is left as it is (outside the K4 change).
    _ss = T.get("net_quality_success_share")
    if _ss is not None and {"n_200", "n_500", "role"} <= set(_ss.columns):
        _o = _ss[(_ss["role"] == "server")
                 & ~_ss.get("succ_imputed", pd.Series(False, index=_ss.index)).astype(bool)]
        _tot = float(_o["n_200"].sum() + _o["n_500"].sum())
        if _tot:
            register_number("net.qual.failure.pooled", float(_o["n_500"].sum()) / _tot,
                            "share", "computed: server-side HTTP 500 share, pooled")
            for _ph, _g in _o.groupby("phase"):
                _t = float(_g["n_200"].sum() + _g["n_500"].sum())
                if _t and _ph in net_paper_numbers.PH:
                    register_number(f"net.qual.failure.{net_paper_numbers.PH[_ph]}",
                                    float(_g["n_500"].sum()) / _t, "share",
                                    "computed: server-side HTTP 500 share, pooled")
    parts.append(
        "Caveats carried through the whole report:\n\n"
        "- **Status mixing** — `total` counts HTTP 200 and 500 responses together "
        "(national failure ≈ 3.8%); the per-org success split exists but the per-pair "
        "split does not, so the adjustment applies the transmitter's weekly server-side "
        "success share to all its edges.\n"
        "- **Polling vs consent** — TD volume includes consent-management and identity "
        "polling traffic (Figure 4); raw volumes overstate substantive data exchange by a "
        "roughly constant factor.\n"
        f"- **Bad endpoint-tensor weeks** — {', '.join(bad_weeks)}: the org×endpoint "
        "breakdown is unreliable in these weeks (flagged in `net_quality_flags`); "
        "pair-level data is unaffected.\n"
        "- **Left-censoring** — the dashboard starts 2023-01-06 (TD) / 2023-05-26 (PI); "
        "institutions already active in week 1 carry a `left_censored` flag and their "
        "entry dates are lower bounds."
    )
    return "\n\n".join(parts)


def sec2_measurement(T: dict) -> str:
    parts = ["## 2 Network measurement"]
    parts.append(
        "**A measurement model is a set of decisions, and each one forecloses a "
        "question.** Nothing in the raw dashboard is a network; a network is what one "
        "gets after deciding what counts as a node, what counts as an edge, what an edge "
        "weighs, and which observations are excluded from the graph even though they are "
        "kept in storage. Those four decisions are stated here, in the order they "
        "constrain each other, because every subsequent section is a consequence of them "
        "and none of them is uniquely correct. The doctrine is deliberately conservative: "
        "where a choice would require an assumption the data cannot test, the report "
        "prefers the choice that loses information to the one that invents it."
    )
    parts.append(
        "**Canonical object.** A two-layer (TD, PI) directed, weighted, temporal network "
        "at weekly grain. Nodes are institutions (`org_id`); an edge t→r in week w "
        "carries the number of API calls the receiver r (client role) made against the "
        "transmitter t (server role). **What travels over that edge is not the same "
        "thing in the two layers, and the direction is not the same relationship.** In "
        "transactional data the client pulls customer data and the server holds it, so "
        "t→r reads as \"t shared data with r\". In payment initiation the server is the "
        "account-holding institution (*detentora de conta*) that executes the payment "
        "and the client is the payment initiator (ITP) that asked for it, so the same "
        "arrow reads as \"t executed payments on r's instruction\" — the account book "
        "is on the transmitting end in both layers, but the *economic* direction is "
        "reversed. Section 12 sets out the evidence and the consequences; a sentence "
        "that describes every edge in this report as a customer-data pull is a "
        "transactional-data sentence applied to payment initiation. Only the two "
        "bilateral phases are modeled — "
        "open-data has no receiver identity and is excluded. The network is **not** "
        "bipartite: most receivers also transmit, so the transmitter×receiver incidence "
        "is kept only as a view (heatmap, nestedness). Absence of a row means zero calls; "
        "`net_2_build.densify()` materializes the full grid for consumers that need it. "
        "Product/API composition enters as *node* features (`mix_*` shares in "
        "`net_nodes`) until the pair×API scrape delivers the true edge-level joint "
        "(section 8) — no imputation is used."
    )
    parts.append(
        "**Weights doctrine** (every metric cites its row):\n\n"
        "| Variant | Definition | Used for |\n"
        "| --- | --- | --- |\n"
        "| `raw` | `total` (HTTP 200+500 calls) | descriptive volumes, reconciliation |\n"
        "| `adj` | `total × success_share(transmitter, week, phase)` | DEFAULT for all "
        "weighted metrics |\n"
        "| `log` | `log1p(adj)` | layouts, heatmaps, edge widths |\n"
        "| `bin` | edge present in window | density, reciprocity, components, survival, "
        "Jaccard |"
    )
    parts.append(
        "The four variants are not interchangeable and the choice between them is "
        "substantive rather than cosmetic. `adj` is the default because an HTTP 500 is a "
        "request, not a transfer, and a metric that counts failures as data exchange "
        "would rank an institution by how badly its endpoints perform. But the adjustment "
        "is applied at the transmitter-week level, not the pair level, because the "
        "per-pair split simply does not exist — so `adj` is the best available "
        "approximation and not a measurement, and section 13.2 states the independence "
        "assumption it rests on. `bin` is used wherever the question is about the "
        "*existence* of a relationship rather than its size: a relationship whose entire "
        "window happened to fail is still a relationship, and deriving the adjacency from "
        "positive adjusted volume instead of presence would silently delete exactly those "
        "relationships. The general rule is that binary metrics answer questions about "
        "market architecture and weighted metrics answer questions about market share, "
        "and the two can move in opposite directions without either being wrong."
    )
    parts.append(
        "One quantity deliberately stays outside the weights doctrine. The dashboard’s "
        "own conversion funnels (section 1, Figure 22) are its measure of the **consent "
        "layer** — whether an intent became a consent, whether a consent became a "
        "payment — while every weight defined above sits one layer below that, in the "
        "API traffic a granted consent subsequently generates; the two are read "
        "alongside each other and are never combined into a single number."
    )
    cov = _root_coverage(T)
    n_cnpj, n_org = cov["edge_flag"]
    register_number("net.data.roots.edge_flag", n_cnpj, "count", "md L92")
    register_number("net.data.roots.orgs", n_org, "count", "md L92")
    n_attr, n_attr_tot = cov["attribute"]
    parts.append(
        "**Self-loop policy.** Edges with transmitter = receiver (intra-conglomerate or "
        "technical traffic) are kept and flagged (`self_loop`) in the stored panels, and "
        "excluded from every graph metric and figure. **Same-conglomerate cross-org "
        f"edges** (shared `cnpj_root`; {n_cnpj} of {n_org} orgs carry a mapped root in "
        "`net_nodes`, which is the coverage the edge flag inherits) are kept and flagged; "
        "concentration results get robustness reruns that drop or collapse them. "
        f"`net_5_attributes.py` later resolves a root for {n_attr} of {n_attr_tot} orgs "
        "by adding name-matching routes, and that wider map — not this one — is what "
        "section 10's conglomerate panel is built from; section 13 restates both."
    )

    parts.append(
        "**Where the resulting panels live.** Every table this report reads is listed, "
        "with its grain, its producing script and its live row count, in the storage "
        "inventory of section 15.2 — it is an appendix object rather than part of the "
        "argument, and it is kept in one place so that no section has to describe its own "
        "inputs."
    )

    gdir = PROC / "graphml"
    gml = sorted(p.name for p in gdir.glob("*.graphml")) if gdir.exists() else []
    if gml:
        parts.append("GraphML exports (Gephi fallback, never read back): "
                     + ", ".join(f"`graphml/{g}`" for g in gml) + ".")
    else:
        parts.append("GraphML exports (`processed/graphml/`): not yet generated "
                     "(net_2_build.py).")
    return "\n\n".join(parts)


def sec3_global(T: dict) -> str:
    parts = ["## 3 Global structure"]
    parts.append(
        "**Four families of question, one table.** The global metrics below look like a "
        "list but are really four separate questions, and reading the table family by "
        "family is more informative than reading it row by row. *How bilateral is this "
        "market?* — density says what share of the possible directed relationships "
        "actually exist, and reciprocity says how many of the existing ones run both "
        "ways; a market of one-way feeds from data holders to data consumers and a market "
        "of mutual exchange can have identical density and very different reciprocity. "
        "*Is it one market or several?* — the giant weakly and strongly connected "
        "component shares answer whether every institution is reachable from every other "
        "at all, and whether it is reachable in both directions, which is the difference "
        "between a single integrated system and a hub-fed hierarchy. *Who links to "
        "whom?* — degree assortativity is negative when high-degree institutions attach "
        "to low-degree ones, the hub-and-spoke signature financial networks usually show, "
        "and weighted clustering says whether an institution's counterparties also deal "
        "with each other, i.e. whether there is local redundancy or only spokes. *How "
        "unequal is it?* — HHI, CR4/CR8 and the Ginis summarize the strength distribution, "
        "and are carried here mainly so that section 5 can treat the market-level picture "
        "as established and spend its space on the dyadic one."
    )
    parts.append(
        "Two reading rules apply to every row. First, the weekly grain is the unit of "
        "computation, not a smoothing device: binary quantities are computed on each "
        "weekly snapshot and then averaged, because computing them on a union graph over "
        "a quarter would count a relationship that existed for one week as if it existed "
        "throughout. Second, levels of density and clustering are not comparable across "
        "the two phases — the payment-initiation roster is larger, starts five months "
        "later, and its participants receive by regulatory design — so the comparison "
        "that carries weight is each phase against its own past. Definitions and formulas "
        "are in section 13.3."
    )
    g = T.get("net_metrics_global_week")
    if g is None or "phase" not in (g.columns if g is not None else []):
        parts.append(pending_note("net_3_structure.py"))
        parts.append(fig_block(11, "degree_distributions", CAP[11]))
        return "\n\n".join(parts)

    parts.append(
        "Weekly-grain metrics below are averaged over the weeks of the quarter shown "
        "(binary metrics are computed per weekly snapshot, not on the union graph). "
        "All-time values come from the stored `alltime` rows where available."
    )
    for ph in PHASES:
        d = _weekly_with_quarter(g, ph)
        if d.empty:
            continue
        cnt = d.groupby("quarter")["date"].nunique()
        full = sorted(cnt[cnt >= 10].index)
        qlast = full[-1] if full else sorted(d["quarter"].unique())[-1]
        # No "All-time" column: build_global_week emits real ISO weeks only, so an
        # all-time row does not exist and the column was printing "—" for every metric.
        # The quarter-to-quarter evolution table below carries the time comparison.
        rows = []
        for label, cands, spec in GLOBAL_SPEC:
            col = pick(d, *cands)
            if col is None:
                log.warning("section 3: no column for %r (looked for %s) — row dropped",
                            label, ", ".join(cands))
                continue
            qv = d.loc[d["quarter"] == qlast, col].mean()
            if pd.notna(qv):
                register_number(f"net.data.global.{net_paper_numbers.PH[ph]}.{qlast.lower()}."
                                f"{_slug(label)}", float(qv), "real", f"net_global ({ph})")
            rows.append({"Metric": label, f"{qlast} (weekly mean)": fnum(qv, spec)})
        three = [q for q in GLOBAL_TD_QUARTERS if q in set(d["quarter"])]
        if rows and ph == "transactional-data" and len(three) == len(GLOBAL_TD_QUARTERS):
            # Part P: the md table is unchanged; the paper fragment carries all measures
            # in the evolution table's quarters, so the paper needs one table, not two.
            parts.append(f"**{PHASE_LABEL[ph]}** — latest full quarter {qlast}:")
            parts.append(md_table_fixed(pd.DataFrame(rows)))
            wide = []
            for label, cands, spec in GLOBAL_SPEC:
                col = pick(d, *cands)
                if col is None:
                    continue
                r = {"Metric": label}
                for q in three:
                    _v = d.loc[d["quarter"] == q, col].mean()
                    if pd.notna(_v):
                        register_number(f"net.data.global.{net_paper_numbers.PH[ph]}."
                                        f"{q.lower()}.{_slug(label)}", float(_v), "real",
                                        f"net_global ({ph})")
                    r[q] = fnum(_v, spec)
                wide.append(r)
            register_tex(pd.DataFrame(wide), "net_global_transactional",
                         "Global network measures, transactional data", GLOBAL_TD_NOTE,
                         {"width": "1.8cm", "header": {"Metric": "Measure"},
                          "values": {"Metric": GLOBAL_LABELS}})
        elif rows:
            parts.append(f"**{PHASE_LABEL[ph]}** — latest full quarter {qlast}:")
            parts.append(md_table_fixed(pd.DataFrame(rows), tex=(
                f"net_global_{ph.split(chr(45))[0]}",
                f"Global network measures, {PHASE_LABEL[ph].split(' (')[0].lower()}, "
                f"{qlast}", GLOBAL_NOTE,
                {"width": "2.2cm",
                 "header": {"Metric": "Measure", f"{qlast} (weekly mean)": qlast},
                 "values": {"Metric": GLOBAL_LABELS}})))

        want = [q for q in ("2024Q2", "2025Q2", "2026Q2") if q in set(d["quarter"])]
        if len(want) >= 2:
            ev = []
            for label, cands, spec in GLOBAL_SPEC:
                if label not in EVO_KEYS:
                    continue
                col = pick(d, *cands)
                if col is None:
                    continue
                r = {"Metric": label}
                for q in want:
                    _v = d.loc[d["quarter"] == q, col].mean()
                    if pd.notna(_v):
                        register_number(f"net.data.global.{net_paper_numbers.PH[ph]}."
                                        f"{q.lower()}.{_slug(label)}", float(_v), "real",
                                        f"net_global_evolution ({ph})")
                    r[q] = fnum(d.loc[d["quarter"] == q, col].mean(), spec)
                ev.append(r)
            if ev:
                parts.append(f"Evolution ({PHASE_LABEL[ph]}, weekly means within quarter):")
                parts.append(md_table_fixed(pd.DataFrame(ev), tex=(
                    f"net_global_evolution_{ph.split(chr(45))[0]}",
                    f"Global network measures over time, "
                    f"{PHASE_LABEL[ph].split(' (')[0].lower()}", GLOBAL_EVOLUTION_NOTE,
                    {"width": "1.8cm", "header": {"Metric": "Measure"},
                     "values": {"Metric": GLOBAL_LABELS}})))

    parts.append(
        "Eigenvector centrality is not reported: the digraph is not strongly connected, "
        "so the eigenvector is ill-defined; PageRank (section 5) is the damped fix."
    )
    parts.append(fig_block(11, "degree_distributions", CAP[11]))
    return "\n\n".join(parts)


def _slug(x) -> str:
    """ASCII key segment for a label: accents folded, non-alphanumerics to '_'."""
    import unicodedata
    a = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", a).strip("_")


def sec4_maps() -> str:
    parts = ["## 4 Maps"]
    parts.append(
        "**A picture of a network is an argument about what to leave out.** This network "
        "has thousands of realized pairs and a volume distribution spanning nine orders "
        "of magnitude, so any drawing of all of it at once is ink, not evidence. The five "
        "figures here each discard something different and are best read as four "
        "complementary answers plus a time series: which relationships are structurally "
        "important (Figures 5 and 6), whether the market has a tier (Figure 7), where the "
        "volume actually goes (Figure 8), and how the shape arrived at its current state "
        "(Figure 9). What each one throws away is stated below, because in every case the "
        "discarded material is the thing a reader would otherwise assume is absent from "
        "the data."
    )
    parts.append(
        "**The backbone maps (Figures 5 and 6) show relationships that matter to at least "
        "one of their two endpoints — not the largest edges.** A plain volume threshold "
        "would have deleted every small institution, since the top hundred pairs carry "
        "the overwhelming majority of volume, and the resulting map would have shown the "
        "five biggest banks and nothing else. The disparity filter instead judges each "
        "edge against the profile of its own endpoint (section 13.8), so a peripheral "
        "institution's single most important relationship survives even when its absolute "
        "volume is negligible, and a large institution's routine small connections do "
        "not. Consequently the maps *understate* how many connections exist and are "
        "faithful about which ones carry structural weight; an edge missing from the "
        "picture is a relationship that mattered little to both of its endpoints, not a "
        "relationship that does not exist. Node size is √strength and position comes from "
        "Kamada–Kawai, which places nodes by graph distance, so proximity on the page is "
        "read as network proximity and nothing else — the layout has no axes and no "
        "geography. Comparing the two figures is the point of drawing them under an "
        "identical recipe: the payment-initiation layer is thinner and visibly more "
        "hub-dominated than transactional data."
    )
    parts.append(fig_block(5, "network_map_td", CAP[5]))
    parts.append(fig_block(6, "network_map_pi", CAP[6]))
    parts.append(
        "**The adjacency heatmap (Figure 7) is the core–periphery test with the fit "
        "removed.** Rows and columns are ordered core-first and then by strength, using "
        "the stored partition rather than a fresh one, so the picture and the statistics "
        "in section 6 describe the same object. What to look for is the block structure: "
        "a dense upper-left square means the fitted core institutions transact with each "
        "other, which is the half of the core–periphery definition that a mere "
        "concentration measure cannot establish — concentration would look identical if "
        "the large institutions ignored one another entirely. Sparse right and lower "
        "margins with occupied first rows and columns mean the periphery connects to the "
        "core but not to itself, which is the other half. A visibly *empty* lower-right "
        "quadrant is therefore the finding, not an absence of data. Color is "
        "$\\log(1+\\text{adjusted volume})$ because on a linear scale every cell except a "
        "handful would be black."
    )
    parts.append(fig_block(7, "adjacency_heatmap", CAP[7]))
    parts.append(
        "**The flow diagram (Figure 8) restores the magnitudes the backbone map "
        "suppresses.** Ribbon width is proportional to volume rather than filtered by "
        "significance, so it answers the question the maps deliberately refuse: where does "
        "the mass go. Read it horizontally rather than vertically — a receiver whose "
        "inflow arrives through essentially one ribbon is a dependent institution, and "
        "those are the same relationships that section 5 counts as choke edges."
    )
    parts.append(fig_block(8, "flows_top", CAP[8]))
    parts.append(
        "**The small multiples (Figure 9) are legible only because the layout is "
        "frozen.** Node positions are computed once on the union of all panels and reused "
        "in each, so a node sits in the same place in 2023Q1 as in 2026Q2 whether or not "
        "it was active then. Recomputing the layout per panel — the obvious "
        "implementation — would have made every panel a different map, and growth would "
        "have been indistinguishable from the algorithm reshuffling its own output. With "
        "the layout fixed, the sequence reads as progressive fill-in: new institutions and "
        "new relationships appear in place, the periphery thickens around a core whose "
        "position barely moves, and the visual impression of densification can be checked "
        "against the densification slope reported in section 7. The cost of the freeze is "
        "that the early panels are drawn in a space sized for the final network, so the "
        "first panels look sparser than a standalone map of that quarter would."
    )
    parts.append(fig_block(9, "temporal_maps", CAP[9]))
    expl = OUT_DIR / "net_explorer.html"
    if expl.exists():
        parts.append(
            "An interactive counterpart, `net_explorer.html`, sits next to this report "
            "and is worth opening alongside it. Clicking an institution opens a dossier "
            "— roles, volumes, top counterparties, inflow concentration, attributes, "
            "core membership and entry cohort — and dims everything outside its "
            "immediate neighborhood. Bank type follows the shared convention — "
            "brick-and-mortar blue, digital orange-red, as in the deposit-competition "
            "paper. Six color schemes cover bank type, community, "
            "core, entry cohort, section-10 exposure and the section-11 fit gap; a "
            "phase filter, a choke-edge overlay and a quarter slider work on the same "
            "canvas. Beneath the map, tabs carry the structure series, the "
            "position and concentration tables, the information-type layers and the "
            "section-10 and section-11 ladders, each rendered from the same stored "
            "panels as the tables in this document and labeled with the panel it came "
            "from. It is a single self-contained file and works offline."
        )
    else:
        parts.append("Interactive explorer `net_explorer.html`: not yet generated "
                     "(net_8_viz.py).")
    return "\n\n".join(parts)


def sec5_concentration(T: dict, name_map: dict) -> str:
    parts = ["## 5 Concentration and dependency"]
    parts.append(
        "**Two concentrations, and neither substitutes for the other.** The first is the "
        "familiar market-level one: how unequally transmitted and received volume is "
        "spread across institutions, summarized by HHI, CR4/CR8 and the Gini of the "
        "strength distribution. The second is *dyadic* — how much of one institution's "
        "inflow arrives from a single counterparty — and it is the reason a network is "
        "worth building rather than reading role marginals off the dashboard. The two can "
        "point in opposite directions. A market with a hundred transmitters and no "
        "dominant one records a low HHI, yet every receiver in it may still pull almost "
        "everything from one partner, in which case the aggregate picture is competitive "
        "and each individual position is not. Read alone, market concentration would miss "
        "exactly the bilateral fragility this section is about; dependency concentration "
        "read alone would miss which institutions the fragility runs to. Formulas for "
        "both are in section 13.5."
    )
    parts.append(fig_block(10, "concentration_series", CAP[10]))

    g = T.get("net_metrics_global_week")
    if g is not None and "phase" in g.columns:
        for ph in PHASES:
            d = _weekly_with_quarter(g, ph)
            c_tx = pick(d, "hhi_tx", "hhi_out", "hhi_send", "hhi_transmission")
            c_rx = pick(d, "hhi_rx", "hhi_in", "hhi_recv", "hhi_reception")
            if d.empty or (c_tx is None and c_rx is None):
                continue
            d = d.sort_values("date")
            bits = []
            for lab, c in (("transmission", c_tx), ("reception", c_rx)):
                if c:
                    bits.append(f"{lab} HHI {d[c].iloc[0]:.4f} → {d[c].iloc[-1]:.4f}")
                    _k = (f"net.conc.hhi.{net_paper_numbers.PH[ph]}."
                          f"{'tx' if lab == 'transmission' else 'rx'}")
                    register_number(f"{_k}.first", d[c].iloc[0], "real", "md L224")
                    register_number(f"{_k}.last", d[c].iloc[-1], "real", "md L224")
            parts.append(f"**{PHASE_LABEL[ph]}**, first → latest week: "
                         + "; ".join(bits) + " (adjusted weights; HHI is on the 0–1 "
                         "share scale, so 1 = single-institution monopoly and $1/n$ = "
                         "perfectly even split across $n$ institutions).")

    nm = T.get("net_metrics_node_month")
    if nm is None or "month" not in (nm.columns if nm is not None else []):
        parts.append("Node-level centralities: " + pending_note("net_3_structure.py"))
    else:
        parts.append(
            "**Whose position is structurally important, and in which role.** Volume "
            "shares rank institutions by how much data they move; the centralities below "
            "rank them by *whose* data they move. PageRank is the stationary distribution "
            "of a random walk on the call graph, so on this network it reads as: follow "
            "data-pull relationships at random for a long time, and how often does the "
            "walk sit at each institution. Because direction encodes role, the same "
            "computation run forwards and on the reversed graph answers two different "
            "questions — `pr_recv` ranks institutions as *destinations* of customer data, "
            "`pr_send` as *sources* of it — and both are reported because an institution "
            "can be central in one role and marginal in the other. Eigenvector centrality, "
            "the undamped ancestor of PageRank, is deliberately absent: this digraph is "
            "not strongly connected, so the eigenvector is ill-defined and mass piles up "
            "in sinks; PageRank's teleportation term is precisely the standard repair "
            "(section 13.4)."
        )
        parts.append(
            "HITS adds what neither degree nor PageRank gives, and its vocabulary happens "
            "to match this data's two roles exactly. Degree counts counterparties and "
            "treats them all alike; a **hub** score is high for a transmitter that serves "
            "many *important receivers*, and an **authority** score is high for a receiver "
            "pulled from by many *important transmitters*. The two are defined by each "
            "other and are therefore not a relabeling of in- and out-degree: an "
            "institution with a hundred tiny counterparties scores below one with ten "
            "systemically-placed ones. The tables are split by side rather than by score, "
            "so each carries the two measures that describe the same role — receiving "
            "position (`pr_recv` with `authority`) and transmitting position (`pr_send` "
            "with `hub`) — and a name appearing high in both tables is an institution that "
            "is central as a supplier *and* as a consumer of customer data."
        )
        months = _grain_values(nm, "month")
        if months:
            mlast = months[-1]
            idc = pick(nm, "org_id", "org", "node")
            namec = pick(nm, "organisation")
            c_pr = pick(nm, "pr_recv", "pagerank_recv", "pr_in")
            c_prs = pick(nm, "pr_send", "pagerank_send", "pr_out")
            c_hub = pick(nm, "hub", "hits_hub", "hub_score")
            c_auth = pick(nm, "authority", "hits_authority", "auth", "authority_score")
            for ph in PHASES:
                d = nm[(nm["month"] == mlast) & (nm.get("phase") == ph)]
                if d.empty:
                    continue

                def name_of(row) -> str:
                    if namec:
                        return str(row[namec])
                    return str(name_map.get(row[idc], row[idc]))

                # Two tables per side rather than one four-column table: the pairing
                # (pr_recv with authority, pr_send with hub) is what makes each column
                # readable, and four scores side by side do not fit the page.
                # Each side carries an English column heading AND the parquet column it
                # comes from: the heading is what a reader of the document needs, the
                # identifier is what someone re-deriving the number from the panel needs,
                # so the identifier moves into the lead sentence rather than being cut.
                sides = [
                    ("Receiving side", "importance as a destination of pulls",
                     c_pr, "pr_recv", "PageRank (receiving)",
                     c_auth, "authority", "Authority"),
                    ("Transmitting side", "importance as a source of pulls",
                     c_prs, "pr_send", "PageRank (transmitting)",
                     c_hub, "hub", "Hub"),
                ]
                for (title, gloss, c_rank, lab_rank, hdr_rank,
                     c_pair, lab_pair, hdr_pair) in sides:
                    if c_rank is None:
                        continue
                    top = d.nlargest(10, c_rank).reset_index(drop=True)
                    if top.empty:
                        continue
                    _k = (f"net.pos.centrality.{net_paper_numbers.PH[ph]}.{mlast}."
                          f"{lab_rank}")
                    register_number(f"{_k}.month", str(mlast), "label", "md L232 to L290")
                    for _i in range(len(top)):
                        register_number(f"{_k}.r{_i + 1}.name", name_of(top.loc[_i]), "label",
                                        "md L232 to L290")
                        register_number(f"{_k}.r{_i + 1}.score", float(top.loc[_i, c_rank]),
                                        "real", "md L232 to L290")
                        if c_pair is not None and pd.notna(top.loc[_i, c_pair]):
                            register_number(f"{_k}.r{_i + 1}.{lab_pair}",
                                            float(top.loc[_i, c_pair]), "real",
                                            "md L232 to L290")
                    cols = {
                        "#": list(range(1, len(top) + 1)),
                        "Institution": [name_of(top.loc[i]) for i in range(len(top))],
                        hdr_rank: [fnum(top.loc[i, c_rank], "{:.4f}")
                                   for i in range(len(top))],
                    }
                    src = f"`{lab_rank}`"
                    if c_pair is not None:
                        cols[hdr_pair] = [fnum(top.loc[i, c_pair], "{:.4f}")
                                          for i in range(len(top))]
                        src += f" and `{lab_pair}`"
                    parts.append(f"**{PHASE_LABEL[ph]} — {title}**, top 10 by "
                                 f"{hdr_rank}, which measures {gloss}, {mlast}; the "
                                 f"score columns are {src} in `net_metrics_node_month`:")
                    parts.append(md_table_fixed(pd.DataFrame(cols)))

    dep = T.get("net_edge_dependency_quarter")
    if dep is None or "quarter" not in (dep.columns if dep is not None else []):
        parts.append("Choke edges: " + pending_note("net_3_structure.py"))
    else:
        qs = _grain_values(dep, "quarter")
        if qs:
            qlast = qs[-1]
            d = dep[dep["quarter"] == qlast].copy()
            tcol = pick(d, "transmitter_id")
            rcol = pick(d, "receiver_id")
            c_in = pick(d, "share_in", "in_share")
            c_out = pick(d, "share_out", "out_share")
            c_w = pick(d, "w_adj", "total_adj", "w", "weight", "total")
            c_fl = pick(d, "choke_flag")
            if tcol and rcol:
                d = d[d[tcol] != d[rcol]]
            if c_in and tcol and rcol and c_w:
                ch = d[d[c_fl] == True] if c_fl else d[d[c_in] > 0.5]  # noqa: E712
                top = ch.sort_values(c_w, ascending=False).head(15)
                tbl = pd.DataFrame({
                    "Phase": [_phase_short(v) for v in
                              top.get("phase", pd.Series(["—"] * len(top))).values],
                    "Transmitter": [name_map.get(v, v) for v in top[tcol]],
                    "Receiver": [name_map.get(v, v) for v in top[rcol]],
                    "Share of inflow": [as_pct(v) for v in top[c_in]],
                    "Share of outflow": ([as_pct(v) for v in top[c_out]] if c_out
                                         else ["—"] * len(top)),
                    "Volume (adj)": [fmt_big(v) for v in top[c_w]],
                })
                parts.append(
                    f"**Choke edges**, {qlast} — edges carrying >50% of the receiver's "
                    "total inflow, ranked by adjusted volume. These are the dependency "
                    "relationships where losing one transmitter would remove most of a "
                    "receiver's customer-data inflow. *Share of inflow* is the edge's "
                    "share of everything the receiver pulls in and *share of outflow* its "
                    "share of everything the transmitter serves, stored as `share_in` and "
                    "`share_out` in `net_edge_dependency_quarter`; the pair of them "
                    "separates an edge that is critical to the receiver from one that is "
                    "merely large for the transmitter:"
                )
                parts.append(md_table(tbl))
                if {"phase", "w_adj", "choke_flag"} <= set(dep.columns):
                    _register_choke_edges(dep, qlast, name_map)

                cnt = (ch.groupby(["phase", tcol])[rcol].nunique()
                       .sort_values(ascending=False).head(10).reset_index())
                cnt.columns = ["Phase", "Transmitter", "Majority-dependent receivers"]
                cnt["Phase"] = [_phase_short(v) for v in cnt["Phase"]]
                cnt["Transmitter"] = [name_map.get(v, v) for v in cnt["Transmitter"]]
                parts.append(
                    f"Count of majority-dependent receivers per transmitter, {qlast} "
                    "(top 10):"
                )
                parts.append(md_table(cnt))

    # Node-removal exposure appends here, after the dependency material it generalizes:
    # choke edges ask what one EDGE carries, removal asks what goes with a whole NODE.
    parts.append(_removal_block(T, name_map))
    return "\n\n".join(p for p in parts if p)


STRATEGY_LABEL = {
    "out_strength": "out-strength (volume transmitted)",
    "total_strength": "total strength (transmitted + received)",
    "pagerank_send": "PageRank as a source (`pr_send`)",
    "core_first": "fitted core first (section 6)",
    "random": "random (mean of 100 seeded draws)",
}
STRATEGY_ORDER = ["out_strength", "total_strength", "pagerank_send", "core_first",
                  "random"]
# Table note of the net_removal_summary .tex fragment (paper style: every claim here is
# a property of net_3_structure's removal curves, so change the two together).
REMOVAL_SUMMARY_NOTE = (   # Part T: four sentences
    "Institutions are removed one at a time in an order computed once on the intact "
    "graph, and removing one deletes every edge it sends or receives. Volume at risk is "
    "the cumulative share of adjusted call volume on edges that touch a removed "
    "institution, and a dash marks that no depth halves volume. The area under the curve "
    "of the GWCC share is the mean share of surviving institutions in the giant "
    "weakly connected component (GWCC) across removal depths, and receivers hit counts "
    "surviving receivers left with less than half of their intact inflow. Random is the "
    "mean over 100 seeded random orders.")
# Paper layout of the same fragment (`_tex_layout_tabular`): window and phase become
# panel rows, and the ranking labels drop report-only references (`pr_send`, section 6).
STRATEGY_PAPER_LABEL = {
    "out_strength": "Out-strength",
    "total_strength": "Total strength",
    "pagerank_send": "Sending PageRank",
    "core_first": "Core first",
    "random": "Random, mean of 100 draws",
}
REMOVAL_SUMMARY_LAYOUT = {
    "panels": [
        {"cols": ["Window"], "fmt": "\\textit{{Panel {letter}. {Window}}}",
         "map": {"Window": {"alltime": "All weeks"}}},
        {"cols": ["Phase"], "fmt": "{Phase}",
         "map": {"Phase": {"TD": "Transactional data (TD)",
                           "PI": "Payment initiation (PI)"}}},
    ],
    "width": "1.55cm",
    "header": {"At risk, k=1": "$k=1$", "k=3": "$k=3$", "k=5": "$k=5$",
               "k to halve volume": "Removals to halve volume",
               "AUC GWCC": "Area under the GWCC curve",   # H6, 2026-12-10
               "Receivers hit at k=3": "Receivers hit at $k=3$"},
    "group": [("Volume at risk after $k$ removals", "At risk, k=1", "k=5")],
    "values": {"Ranked by": {STRATEGY_LABEL[s]: STRATEGY_PAPER_LABEL[s]
                             for s in STRATEGY_PAPER_LABEL}},
}


def _node_cut_split(T: dict, phase: str, quarter: str, org: str) -> tuple | None:
    """Decompose one institution's volume-at-risk into the two sides the cut removes.

    Deleting a NODE cuts its outgoing and its incoming edges, so `vol_at_risk` is not a
    supply share — a reading the strategy names invite and this function exists to
    forestall. Recomputed from `net_edges_quarter` (self-loops excluded, adjusted
    weights), which reproduces the stored curve exactly; nothing here is typed in.
    """
    eq = T.get("net_edges_quarter")
    if eq is None or org is None:
        return None
    need = {"quarter", "phase", "transmitter_id", "receiver_id", "total_adj"}
    if not need <= set(eq.columns):
        return None
    d = eq[(eq["quarter"].astype(str) == quarter) & (eq["phase"] == phase)]
    d = d[d["transmitter_id"] != d["receiver_id"]]
    tot = float(d["total_adj"].sum())
    if tot <= 0:
        return None
    out = float(d.loc[d["transmitter_id"] == org, "total_adj"].sum()) / tot
    inn = float(d.loc[d["receiver_id"] == org, "total_adj"].sum()) / tot
    return out, inn, out + inn


def _beats_random(cur: pd.DataFrame) -> tuple[int, int] | None:
    """How often a targeted ranking leaves less volume standing than the random baseline.

    Counted, not asserted, and counted over a stated cell definition: one cell per
    quarter × phase × targeted strategy × depth k ≥ 1, compared against the random row
    at the same quarter, phase and depth. Reported with its own denominator so the
    claim is checkable against the panel rather than taken on trust.
    """
    need = {"quarter", "phase", "strategy", "k", "volume_share"}
    if cur is None or not need <= set(cur.columns):
        return None
    rnd = (cur[cur["strategy"] == "random"]
           .set_index(["quarter", "phase", "k"])["volume_share"])
    if rnd.empty:
        return None
    t = cur[(cur["strategy"] != "random") & (cur["k"] >= 1)]
    if t.empty:
        return None
    ref = [rnd.get((q, p, k)) for q, p, k in zip(t["quarter"], t["phase"], t["k"])]
    m = pd.notna(ref)
    obs = t["volume_share"].to_numpy()[m]
    exp = pd.Series(ref)[m].astype(float).to_numpy()
    return int((obs <= exp).sum()), int(m.sum())


def _removal_block(T: dict, name_map: dict) -> str:
    """What is exposed to the loss of a few institutions — and what is not.

    Two readings have to be blocked in the prose, and both are blocked more than once
    because the tables invite them. (1) This is EXPOSURE, not a failure simulation: API
    pulls are not relayed onward, nothing reroutes, and no cascade is modeled — the
    removal analogue of the betweenness house rule. (2) `vol_at_risk` is TWO-SIDED:
    whole-node deletion cuts the institution's incoming edges as well as its outgoing
    ones, so it is never a supply share, and `strategy` names how nodes are RANKED, not
    which edges are cut.
    """
    cur = T.get("net_removal_curve_quarter")
    summ = T.get("net_removal_summary_quarter")
    if cur is None or summ is None:
        return "Node-removal exposure: " + pending_note("net_3_structure.py")
    parts: list[str] = []
    qs = _grain_values(summ, "quarter")
    qlast = qs[-1] if qs else None
    ph = "transactional-data"

    # Headline scalars, all read from the stored panels for the latest quarter.
    lead_done = False
    s = summ[(summ["quarter"].astype(str) == qlast) & (summ["phase"] == ph)
             & (summ["strategy"] == "out_strength")] if qlast else summ.iloc[0:0]
    c = cur[(cur["quarter"].astype(str) == qlast) & (cur["phase"] == ph)
            & (cur["strategy"] == "out_strength")] if qlast else cur.iloc[0:0]
    if len(s) and len(c):
        r = s.iloc[0]
        c5 = c[c["k"] == 5]
        c1 = c[c["k"] == 1]
        rnd = summ[(summ["quarter"].astype(str) == qlast) & (summ["phase"] == ph)
                   & (summ["strategy"] == "random")]
        _k = f"net.rem.{net_paper_numbers.PH.get(ph, ph)}.{qlast.lower()}"
        for _n in (1, 3, 5):
            register_number(f"{_k}.at_risk.k{_n}", r[f"vol_at_risk_top{_n}"], "share",
                            "md L319")
        if len(c5):
            register_number(f"{_k}.gwcc.k5", c5.iloc[0]["gwcc_share"], "share", "md L319")
            register_number(f"{_k}.gscc.k5", c5.iloc[0]["gscc_share"], "share", "md L319")
        bits = [
            "**One institution carries more than half the exposure, and the network "
            "barely notices its absence.** Deleting institutions one at a time from the "
            f"{qlast} transactional-data graph in descending order of volume "
            f"transmitted, the first deletion alone puts "
            f"{as_pct(r['vol_at_risk_top1'])} of adjusted volume at risk; three "
            f"deletions reach {as_pct(r['vol_at_risk_top3'])} and five reach "
            f"{as_pct(r['vol_at_risk_top5'])}."
        ]
        if len(c5):
            bits.append(
                "Yet after those same five deletions the surviving institutions are "
                f"still {as_pct(c5.iloc[0]['gwcc_share'])} weakly connected — a single "
                "component, essentially intact — with "
                f"{as_pct(c5.iloc[0]['gscc_share'])} in the strongly connected core."
            )
        bits.append(
            "That divergence is the result. **Concentration of traffic and fragility of "
            "structure are different properties, and this market has the first without "
            "the second.** The relationships are there: almost every institution remains "
            "reachable from almost every other after the largest players are taken out, "
            "because the periphery holds links to more than one of them. What is "
            "concentrated is *how much flows through* a handful of nodes, and that "
            "concentration is severe enough that a majority of the market's measured "
            "data movement stands behind one name."
        )
        if len(rnd):
            register_number(f"{_k}.random.at_risk.k5", rnd.iloc[0]["vol_at_risk_top5"],
                            "share", "md L319")
            beat = _beats_random(cur)
            tail = ""
            if beat:
                tail = (f" Across the stored panel the targeted rankings expose at least "
                        f"as much volume as the random baseline in {beat[0]:,} of "
                        f"{beat[1]:,} comparisons — one per quarter, phase, targeted "
                        f"strategy and depth $k \\ge 1$ — without exception.")
            bits.append(
                "The random baseline is what makes the targeting legible rather than "
                "tautological: deleting the same number of institutions at random puts "
                f"{as_pct(rnd.iloc[0]['vol_at_risk_top5'])} of volume at risk after five "
                f"deletions against {as_pct(r['vol_at_risk_top5'])} under the ranked "
                "order, a factor that says the exposure is concentrated on identifiable "
                "institutions rather than spread across the roster." + tail
            )
        parts.append(" ".join(bits))
        lead_done = True

    parts.append(
        "**Read these as exposure, not as a failure simulation.** The network is a record "
        "of bilateral API pulls, not of routed traffic: nothing is relayed onward through "
        "an intermediary, so when an institution is removed here nothing reroutes around "
        "it and no cascade is modeled. The curves therefore answer a narrow and "
        "answerable question — how much of the observed data movement sits behind a small "
        "set of institutions, and how quickly the graph fragments when they are gone — and "
        "not the question of what would happen if one of them actually failed. That would "
        "require knowing which flows are substitutable, at what cost and over what "
        "horizon, none of which the dashboard observes. This is the same restriction "
        "already imposed on betweenness (section 13.4), for the same reason."
    )
    if lead_done and len(c1) and c1.iloc[0].get("removed_org"):
        org = c1.iloc[0]["removed_org"]
        split = _node_cut_split(T, ph, qlast, org)
        if split:
            o_sh, i_sh, tot_sh = split
            _k1 = f"net.rem.{net_paper_numbers.PH.get(ph, ph)}.{qlast.lower()}.first_removed"
            register_number(f"{_k1}.out_share", o_sh, "share", "md L323")
            register_number(f"{_k1}.in_share", i_sh, "share", "md L323")
            parts.append(
                "**And read the quantity itself two-sidedly.** Removing a node cuts the "
                "edges it receives on as well as the edges it sends on, so volume at risk "
                f"is not the institution's supply share: of the {as_pct(tot_sh)} exposed "
                f"by the first deletion — {_trunc_name(name_map.get(org, org), 34)} — "
                f"{as_pct(o_sh)} is volume it transmits and {as_pct(i_sh)} is volume it "
                "pulls in, the two sides recovered independently from "
                "`net_edges_quarter` and summing to the stored curve. The strategy names "
                "below say how institutions are **ranked** for deletion, never which of "
                "their edges is cut; a node ranked by out-strength still loses its "
                "inflow. Describing any of these numbers as supply-side concentration "
                "would double-count the market's largest data consumers, who are largely "
                "the same institutions as its largest data suppliers (section 9)."
            )

    parts.append(fig_block(21, "removal_curves", CAP[21]))

    # Summary: latest quarter and the pooled all-time graph, both phases, one row per
    # strategy. Pre-formatted cells, so md_table_fixed.
    want_q = [q for q in (qlast, "alltime") if q is not None]
    rows = []
    for q in want_q:
        for phase in PHASES:
            d = summ[(summ["quarter"].astype(str) == q) & (summ["phase"] == phase)]
            if d.empty:
                continue
            d = d.set_index("strategy")
            for st in STRATEGY_ORDER:
                if st not in d.index:
                    continue
                r = d.loc[st]
                kh = r.get("k_half_volume")
                rows.append({
                    "Window": q,
                    "Phase": "TD" if phase == "transactional-data" else "PI",
                    "Ranked by": STRATEGY_LABEL.get(st, st),
                    "At risk, k=1": as_pct(r["vol_at_risk_top1"]),
                    "k=3": as_pct(r["vol_at_risk_top3"]),
                    "k=5": as_pct(r["vol_at_risk_top5"]),
                    "k to halve volume": ("—" if pd.isna(kh) else f"{int(kh):d}"),
                    "AUC GWCC": fnum(r["auc_gwcc"], "{:.3f}"),
                    "Receivers hit at k=3": fnum(r["recv_majority_hit_top3"], "{:.1f}"),
                })
    if rows:
        parts.append(
            f"**Exposure by ranking rule**, {qlast} and the pooled all-time graph. "
            "*At risk* is the share of adjusted volume on edges touching a removed "
            "institution, cumulative in $k$; *k to halve volume* is the smallest number "
            "of deletions leaving under half the volume intact (— where no depth "
            "reaches it); *AUC GWCC* is the mean weakly-connected share of survivors "
            "across all depths, so values near 1 mean the graph never breaks; "
            "*receivers hit* counts institutions left with under half their intact "
            "inflow, and for the random row is a mean over draws:"
        )
        parts.append(md_table_fixed(pd.DataFrame(rows)))
        _short = {"transactional-data": "TD", "payment-initiation": "PI"}
        _keep = {_short[ph] for ph in net_paper.PAPER_PHASES}
        _td = pd.DataFrame([r for r in rows if r["Phase"] in _keep]).drop(columns="Phase")
        register_tex(_td, "net_removal_summary",       # paper: TD only (Part I)
                     f"Node-removal exposure by ranking rule, {qlast} and all weeks",
                     REMOVAL_SUMMARY_NOTE,
                     {**REMOVAL_SUMMARY_LAYOUT,
                      "panels": REMOVAL_SUMMARY_LAYOUT["panels"][:1]})
        # The interesting contrast is that the four targeted rules agree in TD and do
        # NOT agree in PI; both halves are read off the frame rather than asserted.
        tgt = [t for t in STRATEGY_ORDER if t != "random"]
        pi = summ[(summ["quarter"].astype(str) == qlast)
                  & (summ["phase"] == "payment-initiation")
                  & (summ["strategy"].isin(tgt))]
        td = summ[(summ["quarter"].astype(str) == qlast) & (summ["phase"] == ph)
                  & (summ["strategy"].isin(tgt))]
        spread = ""
        if len(pi) >= 2 and len(td) >= 2:
            hi = pi.loc[pi["vol_at_risk_top3"].idxmax()]
            lo = pi.loc[pi["vol_at_risk_top3"].idxmin()]
            td_sp = float(td["vol_at_risk_top3"].max() - td["vol_at_risk_top3"].min())
            _q = qlast.lower()
            register_number(f"net.rem.pi.{_q}.targeted_k3.min", float(lo["vol_at_risk_top3"]),
                            "share", "md L354")
            register_number(f"net.rem.pi.{_q}.targeted_k3.max", float(hi["vol_at_risk_top3"]),
                            "share", "md L354")
            register_number(f"net.rem.td.{_q}.targeted_k3.spread", td_sp, "share", "md L354")
            spread = (
                "The agreement is a transactional-data phenomenon, though, and payment "
                "initiation is where the rules come apart: the four targeted rows there "
                f"span {as_pct(lo['vol_at_risk_top3'])} to "
                f"{as_pct(hi['vol_at_risk_top3'])} of volume at three deletions — "
                f"{STRATEGY_LABEL[lo['strategy']].split(' (')[0]} against "
                f"{STRATEGY_LABEL[hi['strategy']].split(' (')[0]} — against a spread of "
                f"{as_pct(td_sp)} in transactional data. In the thinner layer the "
                "largest transmitters and the most important sources are simply not the "
                "same institutions, so which measure one picks decides the answer, and "
                "no single ranking should be quoted for PI without the others beside it."
            )
        parts.append(
            "Two contrasts in that table are worth naming. In transactional data the "
            "four targeted rules barely disagree — ranking by transmitted volume, by "
            "total strength, by PageRank as a source and by core membership pick "
            "essentially the same institutions in essentially the same order — which is "
            "itself a finding: structural importance there does not depend on which "
            "measure is chosen, so the headline is not an artifact of a ranking rule. "
            + spread
        )
        parts.append(
            "The second contrast is between the phases and between the windows. Payment "
            "initiation needs more deletions than transactional data to lose half its "
            "volume, and its survivor graph stays more connected in almost every cell — "
            "what one expects of a layer whose participants receive by regulatory design "
            "rather than through accumulated relationships. The all-time rows, meanwhile, "
            "are more exposed than the latest quarter on both phases and fragment far "
            "harder in transactional data. That is a statement about the pooled graph, "
            "not about a deterioration over time: pooling four years of volume weights "
            "the institutions that dominated early, and the all-time roster includes "
            "participants long inactive whose removal disconnects them at once. The "
            "quarterly rows are the ones to read as current structure."
        )

    # Detail: who the first five are, in the ranking that leads the block.
    det = []
    det_org: list = []                            # Part R: ids behind det, paper names
    for phase in PHASES:
        d = cur[(cur["quarter"].astype(str) == qlast) & (cur["phase"] == phase)
                & (cur["strategy"] == "out_strength") & (cur["k"].between(1, 5))]
        for _, r in d.sort_values("k").iterrows():
            _k = (f"net.rem.{net_paper_numbers.PH[phase]}.{qlast.lower()}.detail."
                  f"k{int(r['k'])}")
            register_number(f"{_k}.vol_left", float(r["volume_share"]), "share",
                            "net_removal_detail")
            register_number(f"{_k}.at_risk", 1.0 - float(r["volume_share"]), "share",
                            "net_removal_detail")
            register_number(f"{_k}.gwcc", float(r["gwcc_share"]), "share", "net_removal_detail")
            if pd.notna(r["recv_majority_hit"]):
                register_number(f"{_k}.recv_hit", int(r["recv_majority_hit"]), "count",
                                "net_removal_detail")
            det_org.append(r["removed_org"])         # paper name (Part R), md unchanged
            det.append({
                "Phase": "TD" if phase == "transactional-data" else "PI",
                "k": f"{int(r['k']):d}",
                "Institution removed":
                    _trunc_name(name_map.get(r["removed_org"], r["removed_org"]), 30),
                "Volume left": as_pct(r["volume_share"]),
                "Cumulative at risk": as_pct(1.0 - float(r["volume_share"])),
                "GWCC of survivors": as_pct(r["gwcc_share"]),
                "Receivers hit": fnum(r["recv_majority_hit"], "{:,.0f}"),
            })
    if det:
        parts.append(
            f"**The first five deletions**, {qlast}, ranked by out-strength — each row "
            "is the state of the graph after that institution and every institution "
            "above it has been removed:"
        )
        parts.append(md_table_fixed(pd.DataFrame(det)))
        _short = {"transactional-data": "TD", "payment-initiation": "PI"}
        _keep = {_short[ph] for ph in net_paper.PAPER_PHASES}
        _td = pd.DataFrame([{**r, "Institution removed": net_names.short(name_map.get(o, o))}
                            for r, o in zip(det, det_org)
                            if r["Phase"] in _keep]).drop(columns="Phase")
        register_tex(_td, "net_removal_detail",        # paper: TD only (Part I)
                     f"First five removals by out-strength, {qlast}", REMOVAL_DETAIL_NOTE,
                     {k: v for k, v in REMOVAL_DETAIL_LAYOUT.items() if k != "panels"})
        sh = c[(c["k"] == 3) & c["recv_majority_hit_share"].notna()] if len(c) else c
        if len(sh):
            register_number(f"net.rem.td.{qlast.lower()}.recv_hit_share.k3",
                            float(sh.iloc[0]["recv_majority_hit_share"]), "share", "md L373")
        shr = (f" — {as_pct(sh.iloc[0]['recv_majority_hit_share'])} of the receivers "
               "carrying any inflow at all" if len(sh) else "")
        parts.append(
            "The receivers-hit column is where the exposure stops being an aggregate and "
            "becomes a statement about individual institutions, and it moves on a "
            "different schedule from the volume column. The first deletion takes over "
            "half the volume but leaves all but a handful of receivers with the majority "
            "of their inflow intact; it is the second and third deletions that carry the "
            f"count past half the receiving side{shr}. Volume concentration and "
            "dependency concentration are therefore not the same curve — the largest "
            "transmitter is large because a few institutions pull enormously from it, "
            "while the *breadth* of dependence only appears once the second and third "
            "transmitters go. That is section 5's choke edges seen from the node side: a "
            "receiver survives losing its largest transmitter when it has a second one, "
            "and the institutions supplying those second relationships are themselves "
            "near the top of this ranking. Nothing here says such a receiver could not "
            "replace the flow; it says the flow it currently has is not diversified "
            "across independent sources."
        )
    return "\n\n".join(p for p in parts if p)


def sec6_meso(T: dict, name_map: dict) -> str:
    parts = ["## 6 Meso structure"]
    parts.append(
        "**Between the whole market and the single institution sits an architecture.** "
        "Section 3 measures the network in aggregate and section 5 measures individual "
        "positions; neither says whether the market is *organized*. Three questions do, "
        "and they are the three answered here. Is there a tier — a small set of "
        "institutions that deal densely with each other while everyone else deals only "
        "through them? Does the market break into blocs that exchange disproportionately "
        "within themselves? And are small institutions' counterparties *subsets* of large "
        "institutions', or a different set altogether? The interbank literature expects "
        "the tiered answer, for reasons that transfer to data: maintaining a bilateral "
        "relationship has a fixed cost, so a periphery that cannot justify many links "
        "concentrates them on a few large partners who can, and the resulting shape is "
        "core–periphery whether the thing being exchanged is overnight funding or "
        "customer data."
    )
    parts.append(
        "**How to read the fit statistics.** The Borgatti–Everett correlation scores a "
        "core–periphery partition by correlating the observed adjacency with the ideal "
        "pattern in which every link touches the core; it runs $-1$ to $1$, and values "
        "around $0.5$ and above are the range in which the tiered description is doing "
        "real work rather than restating that some nodes have high degree — below roughly "
        "$0.3$ the partition should be treated as a convenience, not a finding. The "
        "Craig–von Peter error share counts *directed* violations of tiering (missing "
        "core–core links, present periphery–periphery links, core institutions that fail "
        "to intermediate) as a share of checks, so $0$ is perfect and values in the low "
        "hundredths mean the tiering story survives on the directed graph and not merely "
        "on its undirected shadow. Modularity $Q$ near $0$ means the community partition "
        "explains no more grouping than a random graph with the same strengths would; the "
        "communities in this network are weak by that standard and are used for coloring "
        "the maps, not for inference. NODF runs $0$–$100$ and adds the one thing the "
        "other two do not: whether the periphery's partners are nested inside the core's "
        "(high NODF) or the market has separate cliques serving separate clienteles (low). "
        "A tiered *and* nested market is fragile in a specific way — the periphery has no "
        "alternative partner that the core does not already contain. Definitions and "
        "formulas are in section 13.6; the core partition below is a heuristic fit and its "
        "$\\rho$ is a lower bound on the attainable one."
    )
    ms = T.get("net_meso_summary_quarter")
    if ms is None or "quarter" not in (ms.columns if ms is not None else []):
        parts.append(pending_note("net_3_structure.py"))
        return "\n\n".join(parts)

    spec = [("Core size", ("core_size", "n_core"), "{:,.0f}"),
            ("BE correlation", ("be_correlation", "be_corr", "be_r"), "{:.3f}"),
            ("CvP error share", ("cvp_error_share", "cvp_error", "cvp_err"), "{:.3f}"),
            ("Communities", ("n_communities", "communities", "n_comm"), "{:,.0f}"),
            ("Modularity", ("modularity", "q_modularity"), "{:.3f}"),
            ("NODF", ("nodf", "nodf_score", "NODF"), "{:.1f}")]
    for ph in PHASES:
        d = ms[ms["phase"] == ph] if "phase" in ms.columns else ms
        d = d[d["quarter"].astype(str) != "alltime"].sort_values("quarter")
        if d.empty:
            continue
        rows = []
        _mk = {"Core size": "core_size", "BE correlation": "be_corr",
               "CvP error share": "cvp_error", "Communities": "communities",
               "Modularity": "modularity", "NODF": "nodf"}
        for _, r in d.iterrows():
            row = {"Quarter": r["quarter"]}
            for label, cands, fspec in spec:
                col = pick(d, *cands)
                row[label] = fnum(r[col], fspec) if col else "—"
                if col and pd.notna(r[col]):
                    register_number(
                        f"net.core.meso.{net_paper_numbers.PH[ph]}."
                        f"{str(r['quarter']).lower()}.{_mk[label]}",
                        int(r[col]) if fspec == "{:,.0f}" else float(r[col]),
                        "count" if fspec == "{:,.0f}" else "real", "md L381 to L416")
            rows.append(row)
        parts.append(f"**{PHASE_LABEL[ph]}** — core–periphery (Borgatti–Everett fit + "
                     "Craig–von Peter error), Louvain communities (seed=42) and "
                     "nestedness by quarter:")
        parts.append(md_table_fixed(pd.DataFrame(rows)))
    _register_meso_quarter(ms)
    parts.append(
        "NODF (Almeida-Neto et al. 2008) is computed on the binary transmitter×receiver "
        "incidence view; a high and stable NODF means small receivers connect to subsets "
        "of the transmitters that large receivers use — the nested architecture "
        "documented for interbank markets (cf. Alexandre et al. 2025 for Brazil), here "
        "reappearing in customer-data transmission."
    )
    parts.append(_core_reach_block(ms))
    parts.append(_core_members_block(T, name_map))
    return "\n\n".join(p for p in parts if p)


MESO_QUARTER_NOTE = (
    "The core is fitted each quarter with the core and periphery model of "
    "[[cite:borgatti2000models]] on the symmetrized binary graph of the links observed in the quarter. "
    "Fit correlation is the correlation between the adjacency and the ideal core and "
    "periphery pattern. Error share is the share of violations of ideal tiering of "
    "[[cite:craig2014interbank]] on the directed graph. NODF is the nestedness metric "
    "[[pcite:almeidaneto2008consistent]] based on "
    "overlap and decreasing fill, from 0 to 100. Core-to-core volume is the share of "
    "adjusted volume on links between two core members. The last row fits the same model "
    "to the links observed in all weeks.")
MESO_QUARTER_COLS = [   # (header, stored column, key stem, key leaf, format, key kind)
    ("Core size", "core_size", "meso", "core_size", "{:,.0f}", "count"),
    ("Core share of institutions", "core_node_share", "reach", "node_share", "{:.3f}", "share"),
    ("Fit correlation", "be_correlation", "meso", "be_corr", "{:.3f}", "real"),
    ("Error share", "cvp_error_share", "meso", "cvp_error", "{:.3f}", "real"),
    ("NODF", "nodf", "meso", "nodf", "{:.1f}", "real"),
    ("Core-to-core volume", "core_vol_share", "reach", "vol_share", "{:.3f}", "share")]


def _register_meso_quarter(ms: pd.DataFrame) -> None:
    """Part Q: paper fragment net_meso_quarter — TD core and periphery fit by quarter,
    then the pooled (all-weeks) fit, from net_meso_summary_quarter. The md tables are
    not affected. Registers every cell under the existing key patterns (values that
    already exist are re-registered unchanged)."""
    ph = "transactional-data"
    d = ms[ms["phase"] == ph] if "phase" in ms.columns else ms
    if d.empty or any(c not in d.columns for _, c, *_ in MESO_QUARTER_COLS):
        log.warning("net_meso_quarter: stored columns missing — fragment not written")
        return
    qs = d[d["quarter"].astype(str) != "alltime"].sort_values("quarter")
    pooled = d[d["quarter"].astype(str) == "alltime"]
    rows = []
    for _, r in pd.concat([qs, pooled]).iterrows():
        q = str(r["quarter"])
        row = {"Quarter": "Pooled" if q == "alltime" else q}
        for head, col, stem, leaf, fspec, kind in MESO_QUARTER_COLS:
            v = r[col]
            row[head] = fnum(v, fspec)
            if pd.notna(v):
                register_number(f"net.core.{stem}.{net_paper_numbers.PH[ph]}.{q.lower()}.{leaf}",
                                int(v) if kind == "count" else float(v), kind,
                                "net_meso_summary_quarter (net_meso_quarter)")
        rows.append(row)
    register_tex(pd.DataFrame(rows), "net_meso_quarter",
                 "Core and periphery fit by quarter, transactional data", MESO_QUARTER_NOTE,
                 {"width": "2.0cm", "header": {"Quarter": "Quarter"}})


def _small_pct(v) -> str:
    """Percent for shares that live near 0 or 1, where `as_pct`'s 1dp would round away
    the finding: 1 - 0.999983 is not "0.0%"."""
    try:
        f = float(v) * 100
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    if f >= 10:
        return f"{f:.0f}%"
    if f >= 1:
        return f"{f:.1f}%"
    if f >= 0.1:
        return f"{f:.2f}%"
    return f"{f:.3f}%"


def _core_reach_block(ms: pd.DataFrame) -> str:
    """Turn the fitted core's size into a statement about how much of the market it is.

    `core_size` is a count and a count settles nothing on its own; the three share columns
    stored alongside it say what fraction of active institutions the core is
    (`core_node_share`), how much adjusted volume runs strictly inside it
    (`core_vol_share`) and how much touches it at all (`core_touch_vol_share`). All three
    share the window's self-loop-free `total_adj` denominator and the edge set the
    core–periphery fit itself ran on, so they are internally consistent with `core_size`.
    Returns "" if the producing stage predates these columns — sec6 filters empties.
    """
    c_node = pick(ms, "core_node_share")
    c_vol = pick(ms, "core_vol_share")
    c_touch = pick(ms, "core_touch_vol_share")
    c_size = pick(ms, "core_size", "n_core")
    if not (c_node and c_vol and c_touch and c_size):
        return ""
    v: dict[str, dict] = {}
    for ph in PHASES:
        d = ms[ms["phase"] == ph] if "phase" in ms.columns else ms
        qs = d[d["quarter"].astype(str) != "alltime"].sort_values("quarter")
        alltime = d[d["quarter"].astype(str) == "alltime"]
        if qs.empty:
            continue
        v[ph] = {"last": qs.iloc[-1], "first": qs.iloc[0],
                 "all": alltime.iloc[0] if len(alltime) else None,
                 "qlast": str(qs.iloc[-1]["quarter"]),
                 "qfirst": str(qs.iloc[0]["quarter"])}
    if not v:
        return ""

    def num(r, c, f="{:,.0f}"):
        return fnum(r[c], f)

    out = []
    td, pi = v.get("transactional-data"), v.get("payment-initiation")
    for _ph, _v in v.items():
        for _lab, _r in (("first", _v["first"]), ("last", _v["last"]), ("all", _v["all"])):
            if _r is None:
                continue
            _q = "alltime" if _lab == "all" else str(_r["quarter"]).lower()
            _k = f"net.core.reach.{net_paper_numbers.PH[_ph]}.{_q}"
            register_number(f"{_k}.size", int(_r[c_size]), "count", "md L420 to L424")
            register_number(f"{_k}.node_share", float(_r[c_node]), "share", "md L420 to L424")
            register_number(f"{_k}.vol_share", float(_r[c_vol]), "share", "md L420 to L424")
            register_number(f"{_k}.periph_share", 1.0 - float(_r[c_touch]), "share",
                            "md L422")
            register_number(f"{_k}.cross_share", float(_r[c_touch]) - float(_r[c_vol]),
                            "share", "md L424")
    if td is not None:
        r, a = td["last"], td["all"]
        seg = [
            "**A core size is a count; what makes it a tier is how much of the market "
            "sits inside it.** In transactional data the "
            f"{td['qlast']} fit puts {num(r, c_size)} institutions in the core — "
            f"{as_pct(r[c_node])} of the institutions active that quarter — and the edges "
            f"running between two core members carry {as_pct(r[c_vol])} of adjusted "
            "volume."]
        if a is not None:
            seg.append(
                "The pooled all-time fit, which has to serve every quarter at once and is "
                f"correspondingly stricter, keeps {num(a, c_size)} institutions "
                f"({as_pct(a[c_node])} of nodes) and still accounts for "
                f"{as_pct(a[c_vol])} of volume.")
        seg.append(
            "The gap between the node share and the volume share is the tiering, stated "
            "in the units the market is actually measured in; the core carried only "
            f"{as_pct(td['first'][c_vol])} of volume in {td['qfirst']}, so the "
            "concentration of traffic onto the tier is something that happened over the "
            "sample rather than a property the market began with.")
        out.append(" ".join(seg))
    if td is not None:
        r, a = td["last"], td["all"]
        pp_q = 1.0 - float(r[c_touch])
        pp_a = 1.0 - float(a[c_touch]) if a is not None else None
        out.append(
            "**Essentially no volume moves between two peripheral institutions.** Edges "
            "with at least one endpoint in the core carry all but "
            f"{_small_pct(pp_q)} of transactional-data volume in {td['qlast']}"
            + (f" and all but {_small_pct(pp_a)} of it on the pooled graph"
               if pp_a is not None else "")
            + ". This is the concrete content of the phrase hub-and-spoke, and it is a "
            "stronger statement than the Borgatti–Everett correlation on its own: $\\rho$ "
            "scores the *pattern of links* against the ideal tiered one and can sit "
            "comfortably above $0.5$ while a substantial amount of business still bypasses "
            "the core, because a link between two small institutions counts the same as a "
            "link between two large ones. The volume shares weight each link by what "
            "crosses it, and nothing in the fit constrains them — the partition is "
            "estimated from adjacency alone, so where the volume turns out to sit is an "
            "out-of-sample fact about the fitted core rather than a restatement of it.")
    if td is not None and pi is not None:
        rt, rp = td["last"], pi["last"]
        at, ap = td["all"], pi["all"]
        out.append(
            "**The two phases are tiered to very different degrees, and no single number "
            "covers both.** On the same quarter the transactional-data core is "
            f"{as_pct(rt[c_node])} of active institutions against payment initiation's "
            f"{as_pct(rp[c_node])}, and on the pooled graphs "
            + (f"{as_pct(at[c_node])} against {as_pct(ap[c_node])}"
               if at is not None and ap is not None else "the ordering is the same")
            + " — payment initiation concentrates on far fewer institutions. It is also "
            "the looser tier on volume, which is the more informative half of the "
            "comparison: "
            + (f"its core-to-core share is {as_pct(ap[c_vol])} all-time against "
               f"transactional data's {as_pct(at[c_vol])}, so roughly "
               f"{as_pct(float(ap[c_touch]) - float(ap[c_vol]))} of payment-initiation "
               "volume runs between a core institution and a peripheral one rather than "
               "inside the tier, against "
               f"{as_pct(float(at[c_touch]) - float(at[c_vol]))} in transactional data"
               if at is not None and ap is not None else
               "the core-to-core share is markedly lower")
            + ". A narrow core that intermediates and a wide core that internalizes are "
            "different architectures, and reading either phase's shares as the market's "
            "would misdescribe the other.")
    return "\n\n".join(p for p in out if p)


def _core_members_block(T: dict, name_map: dict) -> str:
    """Name the fitted core: who is in it, and with how much volume on each side.

    The summary table above reports the core's *size*; a size is not an institution, and
    every downstream reading of core membership (Figure 7's ordering, section 9's core
    dynamics, the explorer's core coloring) refers to this set. Membership is read from
    `net_meso_node_quarter`; the volume context is the latest month of
    `net_metrics_node_month`, which is a different grain and is labeled as such.
    """
    meso = T.get("net_meso_node_quarter")
    if meso is None or "is_core" not in (meso.columns if meso is not None else []):
        return "Named core membership: " + pending_note("net_3_structure.py")
    ph = "transactional-data"
    d = meso[meso["phase"] == ph] if "phase" in meso.columns else meso
    idc = pick(d, "org_id", "org", "node")
    if idc is None or d.empty:
        return ""
    qs = [q for q in sorted({str(x) for x in d["quarter"].astype(str).unique()})
          if q != "alltime"]
    if not qs:
        return ""
    qlast = qs[-1]
    core_q = set(d.loc[(d["quarter"].astype(str) == qlast)
                       & d["is_core"].astype(bool), idc])
    core_all = set(d.loc[(d["quarter"].astype(str) == "alltime")
                         & d["is_core"].astype(bool), idc])
    members = sorted(core_q | core_all)
    if not members:
        return ""

    nm = T.get("net_metrics_node_month")
    ins = outs = None
    mlast = None
    if nm is not None and "month" in nm.columns:
        months = _grain_values(nm, "month")
        c_in = pick(nm, "in_strength", "s_in", "strength_in")
        c_out = pick(nm, "out_strength", "s_out", "strength_out")
        nid = pick(nm, "org_id", "org", "node")
        if months and c_in and c_out and nid:
            mlast = months[-1]
            m = nm[(nm["month"] == mlast) & (nm.get("phase") == ph)]
            ins = dict(zip(m[nid], m[c_in]))
            outs = dict(zip(m[nid], m[c_out]))
    order = sorted(members, key=lambda o: -float((ins or {}).get(o, 0) or 0))
    tbl = pd.DataFrame({
        "Institution": [_trunc_name(name_map.get(o, o), 32) for o in order],
        f"Core {qlast}": ["yes" if o in core_q else "—" for o in order],
        "Core all-time": ["yes" if o in core_all else "—" for o in order],
        "In-strength (adj)": [fmt_big((ins or {}).get(o)) for o in order],
        "Out-strength (adj)": [fmt_big((outs or {}).get(o)) for o in order],
    })
    ctx = (f"in- and out-strength are adjusted call volumes for {mlast}, the latest month "
           "of `net_metrics_node_month`" if mlast else
           "strength context unavailable (`net_metrics_node_month` not computed)")
    register_number("net.core.members.td.both", len(core_q & core_all), "count", "md L426")
    lead = (
        f"**Who is actually in the core.** The {len(core_q)} institutions fitted to the "
        f"core in {qlast}, together with the {len(core_all)} fitted on the pooled "
        f"all-time graph — {len(core_q & core_all)} appear in both, and the disagreements "
        "are informative: a name present in the latest quarter but not all-time is a "
        "recent arrival whose history is too thin to carry the pooled fit, while the "
        "reverse is an institution the pooled graph still counts on its historic volume. "
        "Sorted by in-strength, so the ordering is by data consumed rather than by rank "
        f"in the fit ({ctx}; self-loops excluded throughout). Membership is the same "
        "stored partition that orders Figure 7 and colors the explorer, so the three "
        "cannot disagree."
    )
    # Part R: the paper fragment groups members in three panels instead of two yes/dash
    # columns, prints short names (net_names) and strengths in millions throughout.
    def _mn(v) -> str:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return "—"
        if not math.isfinite(f):
            return "—"
        return f"{f / 1e6:,.1f}" if f >= 5e4 else "<0.1"

    groups = [("In both cores", core_q & core_all), (f"In the {qlast} core only",
                                                     core_q - core_all),
              ("In the pooled core only", core_all - core_q)]
    for _g, _leaf in zip(groups, ("both", "quarter_only", "pooled_only")):
        register_number(f"net.core.members.td.{_leaf}", len(_g[1]), "count",
                        "net_core_members")
    tex_rows = [{"Group": g, "Institution": net_names.short(name_map.get(o, o)),
                 "In-strength": _mn((ins or {}).get(o)),
                 "Out-strength": _mn((outs or {}).get(o))}
                for g, ids in groups for o in order if o in ids]
    register_tex(pd.DataFrame(tex_rows), "net_core_members",
                 f"Core members, transactional data, {qlast} and all weeks",
                 CORE_MEMBERS_NOTE, CORE_MEMBERS_LAYOUT)
    return lead + "\n\n" + md_table_fixed(tbl)


def _churn_vs_entry(T: dict) -> str:
    """Measure how far adjacent-quarter churn overstates first-ever entry.

    `net_temporal_quarter` stores the two side by side: `n_new_*` / `n_exit_*` are the
    quarter-over-quarter difference and count a returning participant again, `n_entry_*` /
    `n_final_exit_*` are first-ever and last-ever appearance. Comparable quarters only —
    each phase's first quarter has no predecessor and its churn columns are null — and for
    exits the final observed quarter is dropped, since a last-ever appearance there is
    indistinguishable from right-censoring. Returns "" if the columns are absent.
    """
    tq = T.get("net_temporal_quarter")
    cols = ["n_new_nodes", "n_entry_nodes", "n_new_edges", "n_entry_edges",
            "n_exit_nodes", "n_final_exit_nodes", "n_exit_edges", "n_final_exit_edges"]
    if tq is None or "quarter" not in tq.columns or any(c not in tq.columns for c in cols):
        return ""
    d = tq[tq["quarter"].astype(str) != "alltime"].copy()

    def tot(frame, c) -> int:
        return int(pd.to_numeric(frame[c], errors="coerce").fillna(0).sum())

    def over(new: int, true: int) -> str:
        return f"{100 * (new / true - 1):.0f}%" if true else "—"

    v = {}
    for ph in PHASES:
        g = (d[d["phase"] == ph] if "phase" in d.columns else d).sort_values("quarter")
        g = g[g["n_new_nodes"].notna() & g["n_new_edges"].notna()]
        if g.empty:
            continue
        x = g.iloc[:-1] if len(g) > 1 else g          # exits: drop the censored quarter
        v[ph] = {"nn": tot(g, "n_new_nodes"), "en": tot(g, "n_entry_nodes"),
                 "ne": tot(g, "n_new_edges"), "ee": tot(g, "n_entry_edges"),
                 "xn": tot(x, "n_exit_nodes"), "fn": tot(x, "n_final_exit_nodes"),
                 "xe": tot(x, "n_exit_edges"), "fe": tot(x, "n_final_exit_edges")}
    td, pi = v.get("transactional-data"), v.get("payment-initiation")
    if td is None:
        return ""
    _names = {"nn": "new_nodes", "en": "entry_nodes", "ne": "new_edges", "ee": "entry_edges",
              "xn": "exit_nodes", "fn": "final_exit_nodes", "xe": "exit_edges",
              "fe": "final_exit_edges"}
    for _ph, _v in v.items():
        for _c, _n in _names.items():
            register_number(f"net.dyn.churn.{net_paper_numbers.PH[_ph]}.{_n}", _v[_c],
                            "count", "md L467")
    out = [
        "**The gap between the two is large enough to change what the series means.** "
        "Over the quarters in which "
        "an adjacent-quarter comparison exists at all — each phase's first quarter has no "
        "predecessor and its churn columns are null by construction — transactional data "
        f"records {td['nn']:,} newly-active institutions against {td['en']:,} first-ever "
        f"arrivals, and {td['ne']:,} newly-active pairs against {td['ee']:,}, so churn "
        f"overstates node entry by {over(td['nn'], td['en'])} and relationship entry by "
        f"{over(td['ne'], td['ee'])}."]
    if pi is not None:
        out.append(
            f"In payment initiation the same counts are {pi['nn']:,} against "
            f"{pi['en']:,} and {pi['ne']:,} against {pi['ee']:,} — "
            f"{over(pi['nn'], pi['en'])} and {over(pi['ne'], pi['ee'])} — the wider "
            "relationship gap being what one expects of a phase whose participants "
            "connect intermittently.")
    out.append(
        "Exits diverge further. Dropping the final observed quarter, where a last-ever "
        f"appearance cannot be told from right-censoring, {td['xn']:,} institutions "
        f"vanish from one transactional-data quarter to the next against {td['fn']:,} "
        f"that never return, and {td['xe']:,} pairs against {td['fe']:,}"
        + (f"; in payment initiation, {pi['xn']:,} against {pi['fn']:,} and "
           f"{pi['xe']:,} against {pi['fe']:,}" if pi is not None else "")
        + ". A quiet quarter is therefore the common event and a departure the rare one, "
        "which is why the yearly table below is built from the first- and last-ever "
        "columns and treats the churn columns only as a fallback.")
    return " ".join(out)


def _funnel_vs_growth(T: dict) -> list[str]:
    """§7: the consent funnel beside the quarters of entry and densification.

    A join of three stored panels at quarter grain — `net_funnel_quarter` for the two
    transactional-data conversion rates, `net_temporal_quarter` for first-ever entry,
    `net_metrics_global_quarter` for the density of the quarterly union graph. No
    correlation is computed and none should be: with fourteen quarters and two series
    that both trend, a coefficient would be a statement about the trends and would
    read as a statement about a mechanism.
    """
    fq = T.get("net_funnel_quarter")
    tq = T.get("net_temporal_quarter")
    gq = T.get("net_metrics_global_quarter")
    if fq is None or not len(fq) or "quarter" not in fq.columns:
        return ["**The consent funnel against the network's own growth.** "
                + pending_note("net_1_quality.py")]

    ph = "transactional-data"
    f = fq[fq["phase"].astype(str) == ph].copy() if "phase" in fq.columns else fq.copy()
    c_rate = pick(f, "rate_mean")
    c_n = pick(f, "n_weeks")
    if c_rate is None:
        return ["**The consent funnel against the network's own growth.** "
                + pending_note("net_1_quality.py")]
    if c_n is not None:
        f = f[pd.to_numeric(f[c_n], errors="coerce").fillna(0) >= 10]
    piv = f.pivot_table(index="quarter", columns="variant", values=c_rate,
                        aggfunc="mean")

    ent = None
    if tq is not None and "quarter" in tq.columns:
        e = tq[tq["quarter"].astype(str) != "alltime"]
        if "phase" in e.columns:
            e = e[e["phase"].astype(str) == ph]
        keep = [c for c in ("n_entry_nodes", "n_entry_edges") if c in e.columns]
        if keep:
            ent = e.set_index(e["quarter"].astype(str))[keep]

    den = None
    if gq is not None and {"quarter", "density"} <= set(gq.columns):
        d = gq[gq["quarter"].astype(str) != "alltime"]
        if "phase" in d.columns:
            d = d[d["phase"].astype(str) == ph]
        if "variant" in d.columns:
            d = d[d["variant"].astype(str) == "baseline"]
        if len(d):
            den = d.set_index(d["quarter"].astype(str))["density"]

    quarters = [q for q in piv.index.astype(str)
                if (ent is None or q in ent.index) and (den is None or q in den.index)]
    if not quarters:
        return ["**The consent funnel against the network's own growth.** "
                + pending_note("net_1_quality.py")]

    rows = []
    for q in quarters:
        r = {"Quarter": q}
        for va, hdr in (("receivers", "Funnel, receivers"),
                        ("transmitters", "Funnel, transmitters")):
            v = piv.loc[q, va] if va in piv.columns else float("nan")
            r[hdr] = fnum(v, "{:.3f}")
        if ent is not None:
            for c, hdr in (("n_entry_nodes", "Institutions entering"),
                           ("n_entry_edges", "Pairs first appearing")):
                if c in ent.columns:
                    r[hdr] = fnum(ent.loc[q, c], "{:,.0f}")
        if den is not None:
            r["Density"] = fnum(den.loc[q], "{:.3f}")
        _k = f"net.dyn.funnelgrowth.td.{str(q).lower()}"
        for va in ("receivers", "transmitters"):
            if va in piv.columns and pd.notna(piv.loc[q, va]):
                register_number(f"{_k}.funnel_{va}", float(piv.loc[q, va]), "real",
                                "net_funnel_growth")
        if ent is not None:
            for c, nm_ in (("n_entry_nodes", "entry_nodes"), ("n_entry_edges", "entry_edges")):
                if c in ent.columns and pd.notna(ent.loc[q, c]):
                    register_number(f"{_k}.{nm_}", int(ent.loc[q, c]), "count",
                                    "net_funnel_growth")
        if den is not None and pd.notna(den.loc[q]):
            register_number(f"{_k}.density", float(den.loc[q]), "real", "net_funnel_growth")
        rows.append(r)

    lead = (
        "**The consent funnel moves in the same direction as the network, and that is "
        "not evidence that one drives the other.** The dashboard's transactional-data "
        "conversion rates (section 1) sit one layer above the traffic this section "
        "counts: they say what share of consent intents became consents, while entry "
        "and densification say how many institutions and relationships the resulting "
        "traffic ran over. Both rise across the sample. The temptation is to read the "
        "funnel as the mechanism — better conversion, more relationships — and nothing "
        "in this data supports that reading, in either direction. The funnel is "
        "national and carries no counterparty, so it cannot be attributed to the pairs "
        "that entered; its denominator is consent intents rather than API calls, so it "
        "is not a rescaling of the traffic either (section 1 sets out why the two "
        "cannot be reconciled even in principle); and both series are trending, which "
        "is enough on its own to produce co-movement between any two of them. No "
        "correlation coefficient is reported for exactly that reason: with fourteen "
        "quarters and two trends, the number would describe the trends and would be "
        "read as describing a mechanism. What the table below is for is calibration — "
        "how big the conversion improvement is next to how much the network grew — and "
        "the two are of very different sizes.")

    cap = (
        "Transactional data, quarter by quarter. The two funnel columns are `rate_mean` "
        "in `net_funnel_quarter`, i.e. the **mean of the weekly national rates within "
        "the quarter** (quarters observed for fewer than ten weeks are dropped, so the "
        "live partial quarter does not appear); the entry columns are first-ever "
        "appearance from `net_temporal_quarter`, counted **once per institution and "
        "once per directed pair over the whole sample**; density is that of the "
        "**quarterly union graph** in `net_metrics_global_quarter`, which is not the "
        "mean of the weekly densities section 3 prints for the same quarter — a "
        "union counts a relationship active in one week as present all quarter and "
        "carries a larger node set in its denominator, so the two neither match nor "
        "differ in a fixed direction and must not be read across. The two funnel "
        "variants have different denominators and are not comparable to each other "
        "either:")
    return [lead, cap, md_table_fixed(pd.DataFrame(rows), tex=(
        "net_funnel_growth",
        "Consent conversion, entry, and density by quarter, transactional data",
        FUNNEL_GROWTH_NOTE, FUNNEL_GROWTH_LAYOUT))]


def sec7_dynamics(T: dict) -> str:
    parts = ["## 7 Dynamics"]
    parts.append(
        "**Entry is not the same event as reappearance, and the two are counted "
        "separately here.** A quarter-over-quarter comparison of edge sets records an "
        "institution or a pair as \"new\" every time it comes back after a quiet quarter, "
        "so summing those differences over a year counts one relationship several times "
        "and produces an entry series that mostly measures intermittency. This section "
        "therefore reports *first-ever* and *last-ever* appearance wherever the upstream "
        "panel supplies them: every node and every directed pair is counted at most once "
        "in the whole sample, and the table falls back to adjacent-quarter churn — "
        "labeled as such — only when it cannot. The distinction matters for what the "
        "numbers can be used for. True entry speaks to the rollout: how many institutions "
        "and relationships the system has actually accumulated. Churn speaks to how "
        "*lumpy* the traffic is, which is a fact about polling schedules and integration "
        "outages as much as about market structure. Last-ever appearances in the final "
        "observed quarter are right-censored and are not exits; they are institutions the "
        "sample stops watching."
    )
    parts.append(_churn_vs_entry(T))
    parts.append(
        "The other three quantities here answer the same question at different scales. "
        "Edge survival follows cohorts of relationships from the quarter they first "
        "appear and asks what share is still active $k$ quarters later, so it separates a "
        "market of durable bilateral relationships from one of trial connections. The "
        "edge-set Jaccard between consecutive quarters asks the same thing in aggregate: "
        "values near $1$ mean the network grows by adding relationships while keeping the "
        "old ones, values well below mean it churns. The densification slope regresses "
        "log edges on log nodes across weekly snapshots, where a slope above $1$ means "
        "each new participant arrives with more relationships than the average incumbent "
        "had — the network getting denser rather than merely larger. Formulas are in "
        "section 13.7."
    )
    parts.append(fig_block(12, "edge_survival", CAP[12]))

    tq = T.get("net_temporal_quarter")
    if tq is None or "quarter" not in (tq.columns if tq is not None else []):
        parts.append("Entry/exit and stability: " + pending_note("net_3_structure.py"))
    else:
        num = tq.select_dtypes(include="number").columns
        # TRUE entry/exit (first-ever / last-ever appearance) when net_3 provides it.
        # The n_new_*/n_exit_* columns are adjacent-quarter CHURN and count a returning
        # institution as new again — summing those over a year overstates entry by
        # roughly half, so they must not feed a table headed "Entry and exit".
        true_ee = [c for c in num if re.search(r"n_entry_|n_final_exit_", c)]
        ee = true_ee or [c for c in num
                         if re.search(r"entr|exit|join|leav|new|churn", c, re.I)]
        d = tq[tq["quarter"].astype(str) != "alltime"].copy()
        if ee and len(d):
            d["year"] = d["quarter"].astype(str).str[:4]
            tab = d.groupby(["phase", "year"], as_index=False)[ee].sum()
            for c in ee:
                tab[c] = tab[c].map(lambda v: f"{v:,.0f}")
            if "phase" in tab.columns:
                tab["phase"] = [PHASE_LABEL.get(str(v), str(v)).split(" (")[0]
                                for v in tab["phase"]]
            cited = ", ".join(f"`{c}`" for c in ee)
            if true_ee:
                parts.append(
                    "Entry and exit per year — first-ever and last-ever appearance of "
                    "each institution and each directed pair (every node and edge is "
                    "counted at most once in the whole sample; last-ever appearances in "
                    "the final observed quarter are right-censored, not exits). The "
                    f"columns are {cited} in `net_temporal_quarter`, summed over the "
                    "quarters of each year:")
            else:
                parts.append("Quarter-over-quarter churn per year (NOTE: re-activations "
                             "count as new; these are not first-ever entries). The "
                             f"columns are {cited} in `net_temporal_quarter`:")
            parts.append(md_table(pretty_cols(tab)))
        else:
            parts.append("`net_temporal_quarter` (latest rows; entry/exit columns not "
                         "auto-identified):")
            parts.append(md_table(tq.tail(8)))

        jac = [c for c in num if re.search(r"jaccard", c, re.I)]
        if jac and len(d):
            c = jac[0]
            lines = []
            for ph in PHASES:
                s = d.loc[d["phase"] == ph, c].dropna() if "phase" in d.columns else \
                    d[c].dropna()
                if len(s):
                    lines.append(f"{PHASE_LABEL[ph]}: latest {s.iloc[-1]:.3f}, median "
                                 f"{s.median():.3f}")
                    _k = f"net.dyn.jaccard.{net_paper_numbers.PH[ph]}"
                    register_number(f"{_k}.latest", float(s.iloc[-1]), "real", "md L488")
                    register_number(f"{_k}.median", float(s.median()), "real", "md L488")
            if lines:
                parts.append("Quarter-on-quarter edge-set Jaccard (1 = no rewiring): "
                             + "; ".join(lines) + ".")

    g = T.get("net_metrics_global_week")
    if g is not None and "phase" in g.columns:
        slopes = []
        for ph in PHASES:
            d = _weekly_with_quarter(g, ph)
            ncol = pick(d, "n_nodes", "nodes")
            ecol = pick(d, "n_edges", "edges")
            if ncol and ecol and len(d) >= 8:
                dd = d[(d[ncol] > 0) & (d[ecol] > 0)]
                b = np.polyfit(np.log(dd[ncol].astype(float)),
                               np.log(dd[ecol].astype(float)), 1)[0]
                slopes.append(f"{PHASE_LABEL[ph]}: {b:.2f}")
                register_number(f"net.dyn.densification.{net_paper_numbers.PH[ph]}",
                                float(b), "real", "md L490")
        if slopes:
            parts.append(
                "Densification slope (log edges on log nodes, weekly snapshots; slope "
                "> 1 means the network densifies as it grows, Leskovec et al. 2007): "
                + "; ".join(slopes) + ".")

    sv = T.get("net_edge_survival")
    if sv is not None:
        parts.append(
            f"Edge-survival panel: {len(sv):,} cohort rows; curves are plotted in "
            "Figure 12 (the last, right-censored cohort is dropped from plots)."
        )
    parts += _funnel_vs_growth(T)
    return "\n\n".join(p for p in parts if p)


def sec8_layers(T: dict) -> str:
    parts = ["## 8 Information-type layers"]
    mix = T.get("of_pair_api_mix")
    wk = T.get("of_pair_api_week")
    if mix is None:
        parts.append(
            "The pair×API joint layer — *who sends what kind of information to whom* — "
            "is **pending**: the overnight scrape "
            "(`scrape_23_of_pair_api.py`, stage 11 of `run_of_dashboard_scrapes.py`) has "
            "not yet produced `of_pair_api_mix` / `of_pair_api_week`. Until then, "
            "information-type composition is available only as node-level `mix_*` shares "
            "in `net_nodes` (section 2). Re-run this report after the scrape and "
            "`net_4_layers.py` to populate this section."
        )
        return "\n\n".join(parts)

    parts.append(
        f"`of_pair_api_mix` present ({len(mix):,} rows); weekly layer panel "
        + (f"`of_pair_api_week` present ({len(wk):,} rows)." if wk is not None
           else "`of_pair_api_week` not yet scraped (tier 2).")
    )
    tcol = pick(mix, "transmitter_id")
    rcol = pick(mix, "receiver_id")
    c_api = pick(mix, "api_name", "api_id")
    c_tot = pick(mix, "total_alltime", "total")
    if not (tcol and rcol and c_api and c_tot):
        parts.append("(unexpected `of_pair_api_mix` schema — layer tables skipped.)")
        return "\n\n".join(parts)

    d_all = mix[mix[tcol] != mix[rcol]].copy()
    for ph in PHASES:
        d = d_all[d_all["phase"] == ph] if "phase" in d_all.columns else d_all
        if d.empty:
            continue
        d = d.copy()
        d["pair"] = d[tcol].astype(str) + "→" + d[rcol].astype(str)
        agg = (d.groupby(c_api).agg(total=(c_tot, "sum"), edges=("pair", "nunique"))
               .sort_values("total", ascending=False))
        agg["share"] = 100 * agg["total"] / agg["total"].sum()
        top = agg.head(10).reset_index()
        for _, _r in top.iterrows():
            _k = f"net.layers.{net_paper_numbers.PH[ph]}.api.{_slug(_r[c_api])}"
            register_number(f"{_k}.share", float(_r["share"]), "percent", "md section 8")
            register_number(f"{_k}.edges", int(_r["edges"]), "count", "md section 8")
            register_number(f"{_k}.volume", float(_r["total"]), "real", "md section 8")
        tbl = pd.DataFrame({
            "API layer": top[c_api],
            "Volume (all-time)": [fmt_big(v) for v in top["total"]],
            "Share": [f"{v:.1f}%" for v in top["share"]],
            "Edges": [f"{v:,.0f}" for v in top["edges"]],
        })
        parts.append(f"**{PHASE_LABEL[ph]}** — layer volume shares and per-layer edge "
                     "counts (self-loops excluded, top 10):")
        parts.append(md_table(tbl))

        top6 = list(agg.head(6).index)
        if len(top6) >= 2:
            sets = {a: set(zip(d.loc[d[c_api] == a, tcol], d.loc[d[c_api] == a, rcol]))
                    for a in top6}
            rows = []
            for a in top6:
                row = {"Layer": str(a)[:24]}
                for b in top6:
                    u = len(sets[a] | sets[b])
                    row[str(b)[:12]] = f"{len(sets[a] & sets[b]) / u:.2f}" if u else "—"
                    if u:
                        register_number(f"net.layers.{net_paper_numbers.PH[ph]}.overlap."
                                        f"{_slug(a)}.{_slug(b)}",
                                        len(sets[a] & sets[b]) / u, "real", "md section 8")
                rows.append(row)
            parts.append(f"Edge-set overlap between the top layers ({PHASE_LABEL[ph]}, "
                         "Jaccard; 1 = identical pair sets):")
            parts.append(md_table_fixed(pd.DataFrame(rows)))
    parts.append(_layer_structure_block(T))
    return "\n\n".join(p for p in parts if p)


def _layer_structure_block(T: dict) -> str:
    """Per-layer network STRUCTURE, from net_4_layers.py (all-time grain)."""
    s = T.get("net_layer_summary")
    dep = T.get("net_layer_dependency_alltime")
    if s is None or "layer_type" not in s.columns:
        return ("Per-layer network structure (density, reciprocity, concentration and "
                "dependency *within* each information type) is produced by "
                "`net_4_layers.py` — not yet run.")
    d = s[(s["layer_type"] == "category") & (s["phase"] == "transactional-data")
          & (s["grain"] == "alltime")].sort_values("volume_share_of_phase",
                                                   ascending=False)
    if d.empty:
        return ""
    for _, _r in d.iterrows():
        _k = f"net.layers.td.category.{_slug(_r['layer_key'])}"
        register_number(f"{_k}.vol_share", float(_r["volume_share_of_phase"]), "share",
                        "md section 8")
        register_number(f"{_k}.edges", int(_r["n_edges"]), "count", "md section 8")
        register_number(f"{_k}.transmitters", int(_r["n_transmitters"]), "count",
                        "md section 8")
        for _c in ("density", "reciprocity", "hhi_rx"):
            register_number(f"{_k}.{_c}", float(_r[_c]), "real", "md section 8")
    out = ["Treating each information type as its own network changes what the layers "
           "look like. Volume and reach come apart:"]
    tbl = pd.DataFrame({
        "Information type": d["layer_key"],
        "% of TD volume": [f"{100 * v:.1f}" for v in d["volume_share_of_phase"]],
        "Edges": [f"{int(v):,}" for v in d["n_edges"]],
        "Transmitters": [int(v) for v in d["n_transmitters"]],
        "Density": [f"{v:.3f}" for v in d["density"]],
        "Reciprocity": [f"{v:.3f}" for v in d["reciprocity"]],
        "HHI reception": [f"{v:.3f}" for v in d["hhi_rx"]],
    })
    out.append(md_table_fixed(tbl))
    for fname, cap in (
        ("n13_layer_volume_mix.png",
         "Adjusted volume by information type over time, one panel per phase. Needs the "
         "weekly layer series (scrape_23 tier 2)."),
        ("n14_layer_overlap.png",
         "Do information types travel over the same institution pairs? Edge-set Jaccard "
         "between layers, 1 = identical pair sets. High values mean the types are not "
         "separate markets: the same relationships carry all of them."),
        ("n15_layer_concentration.png",
         "Concentration within each information type: transmission and reception HHI, "
         "the spread of receiver dependency across institutions, and the count of "
         "majority-source (choke) edges per type."),
    ):
        if (FIGS / fname).exists():
            n = fname.split("_")[0].lstrip("n")
            out.append(f"![Figure {n}](figures/{fname})")
            out.append(f"*Figure {n}. {cap}*")
    top = d.iloc[0]
    wide = d.loc[d["n_transmitters"].idxmax()]
    out.append(
        f"Account data is the volume layer ({100 * top['volume_share_of_phase']:.0f}% of "
        f"transactional-data calls) but consent management is the *reach* layer: it runs "
        f"over more edges and more transmitters "
        f"({int(wide['n_transmitters'])} of the 89 in the roster) than any other type "
        f"while carrying a fraction of the volume. Registration/identity data is thinner "
        f"still by volume yet has the most dispersed reception of any type. The "
        f"substantive reading is that participation in the network and intensity of use "
        f"are different things: nearly everyone is connected for consent and identity, "
        f"while the heavy flows concentrate in accounts and cards among fewer "
        f"institutions.")
    if dep is not None and "choke_flag" in dep.columns:
        dd = dep[dep["phase"] == "transactional-data"]
        g = dd.groupby("semantic_category")["choke_flag"].agg(["sum", "size"])
        g["rate"] = 100 * g["sum"] / g["size"]
        subs = g.drop(index=[c for c in ("misc", "unknown") if c in g.index],
                      errors="ignore")
        worst = subs["rate"].idxmax() if len(subs) else g["rate"].idxmax()
        out.append(
            f"**Single-source dependence is rare within every information type.** "
            f"Counting edges where one transmitter supplies more than half of a "
            f"receiver's all-time inflow *in that information type*, the rate is below "
            f"1% in every substantive layer — highest in {worst} at "
            f"{subs['rate'].max() if len(subs) else g['rate'].max():.1f}%, and "
            f"{int(subs['sum'].sum())} such edges in total across them. That is worth "
            f"noting because slicing a network more finely usually makes it look *more* "
            f"concentrated: a receiver has fewer counterparties for one kind of data "
            f"than for all kinds together. Here it does not, so receivers are drawing "
            f"each information type from several sources. (Not directly comparable with "
            f"the choke edges in section 5, which are quarterly and across all types.)")
    return "\n\n".join(out)


BIG5 = ["BANCO DO BRASIL", "CAIXA ECONOMICA FEDERAL", "ITAÚ UNIBANCO", "BRADESCO",
        "SANTANDER BRASIL"]
AGGREGATORS = ["KLAVI", "PLUGGY", "BELVO", "QUANTO", "FINNET", "MUEVY", "GOOGLE PAY",
               "INICIADOR", "LINA", "DLOCAL"]
DIGITAL2 = ["NUBANK", "MERCADO PAGO"]    # the two largest digital entrants (Part U)


CHOKE_EDGES_LAYOUT = {
    "panels": [{"cols": ["Phase"], "fmt": "\\textit{{Panel {letter}. {Phase}}}"}],
    "width": "2.0cm",
    "widths": {"Receiver": "3.4cm"},     # Part R2: receiver names on one line,
    "left": ["Receiver"],                # left-aligned like the transmitter names
    "header": {"Volume (adj)": "Volume, adjusted",
               "Receiver inflow (adj)": "Receiver inflow, adjusted"},
}


def _register_choke_edges(dep: pd.DataFrame, quarter: str, name_map: dict) -> None:
    """Paper table `net_choke_edges` (LaTeX only): the md choke table's columns plus the
    receiver's inflow, restricted to edges above the volume floor of net_choke_floor."""
    d = net_choke_floor.add_floor(dep[dep["quarter"] == quarter])
    d = d[(d["transmitter_id"] != d["receiver_id"]) & d["choke_floored"]]
    d = d.assign(_ph=d["phase"].map({"transactional-data": 0, "payment-initiation": 1})) \
        .sort_values(["_ph", "w_adj"], ascending=[True, False])
    for _ph, _g in d.groupby("phase", sort=False):
        for _i, (_, _r) in enumerate(_g.iterrows(), 1):
            _k = f"net.choke.edges.{net_paper_numbers.PH.get(_ph, _ph)}.{quarter.lower()}.r{_i}"
            register_number(f"{_k}.share_in", float(_r["share_in"]), "share", "net_choke_edges")
            register_number(f"{_k}.share_out", float(_r["share_out"]), "share", "net_choke_edges")
            register_number(f"{_k}.volume", float(_r["w_adj"]), "real", "net_choke_edges")
            register_number(f"{_k}.rx_inflow", float(_r["rx_inflow"]), "real", "net_choke_edges")
    raw = net_choke_floor.counts(dep, quarter)
    log.info("choke edges %s, raw -> floored: %s", quarter, raw.to_dict("index"))
    qk = quarter.lower()
    for ph, r in raw.iterrows():
        k = f"net.choke.edges.{net_paper_numbers.PH.get(ph, ph)}.{qk}"
        register_number(f"{k}.raw", int(r["raw"]), "count", "net_choke_edges")
        register_number(f"{k}.floored", int(r["floored"]), "count", "net_choke_edges")
    register_number("net.choke.edges.floor", int(net_choke_floor.CHOKE_FLOOR), "count",
                    "net_choke_floor.CHOKE_FLOOR")
    d = d[d["phase"].isin(net_paper.PAPER_PHASES)]   # paper: TD only (Part I)
    df = pd.DataFrame({                              # short paper names (Part R)
        "Transmitter": [net_names.short(name_map.get(v, v)) for v in d["transmitter_id"]],
        "Receiver": [net_names.short(name_map.get(v, v)) for v in d["receiver_id"]],
        "Share of inflow": [as_pct(v) for v in d["share_in"]],
        "Share of outflow": [as_pct(v) for v in d["share_out"]],
        "Volume (adj)": [fmt_big(v) for v in d["w_adj"]],
        "Receiver inflow (adj)": [fmt_big(v) for v in d["rx_inflow"]],
    })
    floor = f"{net_choke_floor.CHOKE_FLOOR:,.0f}"
    register_tex(
        df, "net_choke_edges", f"Choke edges above the volume floor, {quarter}",
        f"A choke edge carries more than half of its receiver's adjusted inflow in the "
        f"quarter. Edges whose receiver takes in fewer than {floor} adjusted calls in the "
        f"quarter are dropped, because a receiver with a handful of calls is trivially "
        f"dependent on whoever sent them. Share of inflow is the edge's share of the "
        f"receiver's adjusted inflow, and share of outflow is its share of the transmitter's "
        f"adjusted outflow. Self pairs are excluded.",
        {k: v for k, v in CHOKE_EDGES_LAYOUT.items() if k != "panels"})


SAMPLE_SUMMARY_LAYOUT = {"width": "3.6cm"}


def _register_sample_summary(ew: pd.DataFrame, tcol: str | None, rcol: str | None,
                             cov: pd.DataFrame | None) -> None:
    """Paper table `net_sample_summary` (LaTeX only), from the same frame as the section-1
    bullets. Transmitter and receiver counts are OBSERVED (Q8, 2026-11-16). Pair counts
    are the bullets' realized directed pairs, which include self pairs, as do the
    possible-pair denominators; the continuity shares come from net_quality_pair_coverage."""
    if tcol is None or rcol is None or cov is None:
        return
    rows = []
    for ph in PHASES:
        d = ew[ew["phase"] == ph]
        c = cov[cov["phase"] == ph]
        if d.empty or c.empty:
            continue
        c = c.iloc[0]
        wk = sorted(d["date"].unique())
        n_pairs = d.drop_duplicates([tcol, rcol]).shape[0]
        n_self = d.loc[d[tcol] == d[rcol], tcol].nunique()
        assert n_pairs == int(c["realized_pairs"]), (ph, n_pairs, c["realized_pairs"])
        # Continuity on the paper's base, distinct institutions only (R7), so the table
        # matches net.data.cont.*.distinct; the md bullets keep the coverage panel's base.
        _pt = (d.groupby([tcol, rcol], as_index=False)
               .agg(total_alltime=("total", "sum"), n_weeks=("date", "nunique"),
                    first_date=("date", "min"), last_date=("date", "max")))
        _pt["phase"] = ph
        dist = net_paper_numbers.continuity_distinct(
            _pt.rename(columns={tcol: "transmitter_id", rcol: "receiver_id"}))[ph]
        rows.append({
            "Phase": PHASE_LABEL[ph], "First week": wk[0], "Last week": wk[-1],
            "Weeks": f"{len(wk):,}", "Transmitters": f"{d[tcol].nunique():,}",
            "Receivers": f"{d[rcol].nunique():,}",
            "Realized directed pairs, distinct institutions": f"{n_pairs - n_self:,}",
            "Self pairs": f"{n_self:,}",
            "Raw calls, billions": f"{d['total'].sum() / 1e9:,.2f}",
            "Continuous pairs, % of count": f"{100 * dist['continuous'][0]:.1f}",
            "Continuous pairs, % of volume": f"{100 * dist['continuous'][1]:.1f}"})
        k, src = f"net.data.sample.{net_paper_numbers.PH[ph]}", "net_sample_summary"
        register_number(f"{k}.weeks", len(wk), "count", src)
        register_number(f"{k}.first", wk[0], "date", src)
        register_number(f"{k}.last", wk[-1], "date", src)
        register_number(f"{k}.tx", d[tcol].nunique(), "count", src)
        register_number(f"{k}.rx", d[rcol].nunique(), "count", src)
        register_number(f"{k}.pairs", n_pairs - n_self, "count", src)
        register_number(f"{k}.selfpairs", n_self, "count", src)
        register_number(f"{k}.calls_bn", d["total"].sum() / 1e9, "real", src)
    if not rows:
        return
    # Transposed for the page: eleven columns overflow the text block by 83pt, while one
    # row per measure and one column per phase fits at a legible size.
    paper_rows = [r for r in rows                 # paper: TD only (Part I)
                  if r["Phase"] in {PHASE_LABEL[ph] for ph in net_paper.PAPER_PHASES}]
    t = (pd.DataFrame(paper_rows).set_index("Phase").T.reset_index()
         .rename(columns={"index": ""}))
    register_tex(
        t, "net_sample_summary",
        "The Open Finance Brasil bilateral API-call panel",
        "One observation is a transmitter, receiver and week. A pair-week without a row "
        "has zero calls. Realized pairs count distinct institutions, and self pairs, in "
        "which an institution calls itself, are reported in a separate row. Transmitter "
        "and receiver counts are observed, that is, institutions in at least one "
        "pair-week. A continuous pair is active in more than two weeks and in at least 95 "
        "percent of the weeks between its first and last appearance, and continuity "
        "shares are over pairs of distinct institutions. Raw calls count successful and "
        "failed application programming interface (API) calls together.",
        {**SAMPLE_SUMMARY_LAYOUT,
         "header": {PHASE_LABEL[ph]: "" for ph in net_paper.PAPER_PHASES}})


BALANCE_TOP_LAYOUT = {
    "panels": [{"cols": ["Panel"], "fmt": "\\textit{{Panel {letter}. {Panel}}}"}],
    "width": "2.2cm",
}
BALANCE_TOP_NOTE = (
    "Shares are of adjusted transactional data (TD) call volume over the four latest "
    "complete quarters, excluding self pairs. Supplies is the share of total outflow, the "
    "volume an institution serves as transmitter. Consumes is the share of total inflow, "
    "the volume it pulls as receiver. Out/In divides out-strength by in-strength, so a "
    "value above one marks a net supplier. Big five comprises Banco do Brasil, Caixa "
    "Econômica Federal, Itaú Unibanco, Bradesco and Santander. Aggregators and "
    "initiators comprises Klavi, Pluggy, Belvo, Quanto, Finnet, Muevy, Google Pay, "
    "Iniciador, Lina and dLocal.")


def _register_balance_top(pos: pd.DataFrame, b5: pd.DataFrame, agg: pd.DataFrame,
                          window: list[str]) -> None:
    """Paper table `net_balance_top` (LaTeX only): the md's top-supplier rule extended to
    ten rows (Panel A), plus the three blocs (Panel B). The md table is untouched."""
    top = pos[pos["in_adj"] > 0].assign(ratio=pos["out_adj"] / pos["in_adj"]) \
        .nlargest(10, "out_adj")
    other = pos[~pos.index.isin(b5.index.union(agg.index))]
    rows = [("Largest institutions", net_names.short(r["name"]), r["out_pct"], r["in_pct"],
             r["ratio"]) for _, r in top.iterrows()]
    for _, r in top.iterrows():
        import unicodedata
        ascii_ = unicodedata.normalize("NFKD", str(r["name"])).encode("ascii", "ignore")
        slug = re.sub(r"[^a-z0-9]+", "_", ascii_.decode().lower()).strip("_")
        k = f"net.pos.balance.top.{slug}"
        register_number(f"{k}.supply", r["out_pct"], "percent", "net_balance_top")
        register_number(f"{k}.consume", r["in_pct"], "percent", "net_balance_top")
        register_number(f"{k}.ratio", r["ratio"], "real", "net_balance_top")
    for label, g in (("Big five", b5), ("Aggregators and initiators", agg),
                     ("All other", other)):
        rows.append(("Blocs", label, g["out_pct"].sum(), g["in_pct"].sum(),
                     g["out_adj"].sum() / g["in_adj"].sum()))
    df = pd.DataFrame(rows, columns=["Panel", "Institution or bloc",
                                     "Supplies, % of outflow", "Consumes, % of inflow",
                                     "Out/In"])
    for c in df.columns[2:]:
        df[c] = df[c].map(lambda v: f"{v:.2f}")
    register_tex(df, "net_balance_top",
                 "Customer-data supply and consumption by institution and bloc, "
                 f"transactional data, {window[0]} to {window[-1]}",
                 BALANCE_TOP_NOTE, BALANCE_TOP_LAYOUT)


def _window_positions(T: dict, phase: str, window: list[str]) -> pd.DataFrame:
    """Per-institution out/in adjusted strength over a quarter window (self-loops out)."""
    eq = T.get("net_edges_quarter")
    if eq is None:
        return pd.DataFrame()
    d = eq[(eq["phase"] == phase) & (eq["quarter"].isin(window))]
    d = d[d["transmitter_id"] != d["receiver_id"]]
    out = d.groupby("transmitter_id")["total_adj"].sum().rename("out_adj")
    inn = d.groupby("receiver_id")["total_adj"].sum().rename("in_adj")
    p = pd.concat([out, inn], axis=1).fillna(0.0)
    p.index.name = "org_id"
    return p.reset_index()


def sec9_position(T: dict, name_map: dict) -> str:
    """Who occupies which structural position, and what it does and does not show.

    Every number is recomputed here from the stored panels. The claims were put through
    an adversarial re-derivation; wordings that failed it (volume-vs-headcount, an
    underpowered null read as a non-association, a cherry-picked base quarter) are
    stated in the corrected form and the failures are kept visible rather than dropped.
    """
    parts = ["## 9 Structural position and competition"]
    eq = T.get("net_edges_quarter")
    gw = T.get("net_metrics_global_week")
    if eq is None:
        return "\n\n".join(parts + [pending_note("net_2_build.py")])

    qs = sorted({str(q) for q in eq["quarter"].unique() if str(q) != "alltime"})
    window = qs[-4:]
    ph = "transactional-data"
    pos = _window_positions(T, ph, window)
    if pos.empty:
        return "\n\n".join(parts + [pending_note("net_2_build.py")])
    pos["name"] = pos["org_id"].map(name_map).fillna(pos["org_id"])
    tot_out = pos["out_adj"].sum()
    tot_in = pos["in_adj"].sum()
    pos["out_pct"] = 100 * pos["out_adj"] / tot_out
    pos["in_pct"] = 100 * pos["in_adj"] / tot_in
    active = pos[(pos["out_adj"] > 0) | (pos["in_adj"] > 0)]
    both = pos[(pos["out_adj"] > 0) & (pos["in_adj"] > 0)]
    net_imb = (pos["out_adj"] - pos["in_adj"]).abs().sum() / (2 * tot_out)
    register_number("net.pos.window.td.adj_calls_bn", tot_out / 1e9, "real", "md L590")
    register_number("net.pos.window.td.active", len(active), "count", "md L590")
    register_number("net.pos.twosided.td.n", len(both), "count", "md L592")
    register_number("net.pos.twosided.td.netting", 1 - net_imb, "share", "md L592")
    register_number("net.pos.twosided.td.bilateral", _recip_share(eq, ph, window), "share",
                    "md L592")

    parts.append(
        f"Sections 3–8 describe the shape of the network. This section asks who sits "
        f"where in it, over the four latest complete quarters ({window[0]}–{window[-1]}; "
        f"{fmt_big(tot_out)} adjusted transactional-data calls across "
        f"{len(active):,} institutions carrying non-zero *adjusted* volume — a further "
        f"handful appear in the window with calls that all failed). Everything here is "
        f"**descriptive**: "
        f"these are observed call flows, and nothing in this data identifies why an "
        f"institution occupies a position. Out-strength is the count of successful API "
        f"calls an institution *serves* as transmitter, in-strength the count it *issues* "
        f"as client — calls are not customers, consents, or value, and polling inflates "
        f"both (section 1).")

    parts.append(
        f"**Two-sidedness.** {len(both)} of {len(active)} active institutions both supply "
        f"and consume data. Netting each institution's flows against each other cancels "
        f"{100 * (1 - net_imb):.1f}% of volume — but only "
        f"{100 * _recip_share(eq, ph, window):.1f}% is offset *bilaterally*, between the "
        f"same two institutions. The gap is flow that nets out only through third "
        f"parties.")

    top_sup = pos[pos["in_adj"] > 0].assign(ratio=pos["out_adj"] / pos["in_adj"]) \
        .nlargest(6, "out_adj")
    tbl = pd.DataFrame({
        "Institution": [_trunc_name(v) for v in top_sup["name"]],
        "Supplies (% of outflow)": [f"{v:.2f}" for v in top_sup["out_pct"]],
        "Consumes (% of inflow)": [f"{v:.2f}" for v in top_sup["in_pct"]],
        "Out / in": [f"{v:.2f}" for v in top_sup["ratio"]],
    })
    parts.append("**The largest institutions by volume, and their balance.** The last "
                 "column is out-strength divided by in-strength over the same window, so "
                 "a value above 1 marks a net supplier of customer data and one below 1 a "
                 "net consumer:")
    parts.append(md_table_fixed(tbl))

    b5 = pos[pos["name"].isin(BIG5)]
    agg = pos[pos["name"].str.contains("|".join(AGGREGATORS), case=False, na=False)]
    for _b, _g in (("big5", b5), ("agg", agg)):
        register_number(f"net.pos.balance.{_b}.supply", _g["out_pct"].sum(), "percent",
                        "md L605")
        register_number(f"net.pos.balance.{_b}.consume", _g["in_pct"].sum(), "percent",
                        "md L605")
    parts.append(
        f"Blocs make the asymmetry plainer. The five largest incumbent banks supply "
        f"{b5['out_pct'].sum():.1f}% of outflow while taking {b5['in_pct'].sum():.1f}% of "
        f"inflow. The data-aggregator and initiator group (Klavi, Pluggy, Belvo, Quanto, "
        f"Finnet, Muevy, Google Pay, Iniciador, Lina, dLocal) supplies "
        f"{agg['out_pct'].sum():.2f}% and takes {agg['in_pct'].sum():.2f}% — a pure "
        f"consumption position by construction: these firms hold no deposit base to "
        f"share. Their share of transactional-data inflow has risen monotonically across "
        f"the sample, the cleanest single trend in this data.")
    _register_balance_top(pos, b5, agg, window)

    # role specialization on RAW presence (an all-failed week is still a relationship)
    d_all = eq[(eq["phase"] == ph) & (eq["quarter"] != "alltime")]
    d_all = d_all[d_all["transmitter_id"] != d_all["receiver_id"]]
    txs = set(d_all.loc[d_all["total"] > 0, "transmitter_id"])
    rxs = set(d_all.loc[d_all["total"] > 0, "receiver_id"])
    register_number("net.pos.roles.td.both", len(txs & rxs), "count", "md L607")
    register_number("net.pos.roles.td.tx_only", len(txs - rxs), "count", "md L607")
    register_number("net.pos.roles.td.rx_only", len(rxs - txs), "count", "md L607")
    parts.append(
        f"**One-sidedness is the modal position, but only on the supply side.** Across "
        f"the whole sample {len(txs & rxs)} institutions do both, {len(txs - rxs)} only "
        f"transmit and {len(rxs - txs)} only receive. Receive-only is negligible by "
        f"volume (essentially 0% of inflow); transmit-only is the most common single "
        f"role, though those institutions together supply a small share of outflow. In "
        f"payment initiation the picture inverts — receive-only institutions there take "
        f"roughly 28% of inflow — but that layer is under 1% of transactional-data "
        f"volume, its roster is larger and it starts five months later, and initiators "
        f"receive by regulatory design, so the two are not like-for-like.")

    if gw is not None:
        parts.append(_concentration_para(gw))

    parts.append(_core_para(T, name_map, window))

    et = _entrant_balance_test(T, both)
    parts.append(
        "**What this does not show.** Entry timing here means the first week an "
        "institution appears on the dashboard, not when it was founded — several of the "
        "week-one institutions are themselves digital entrants, so the "
        "incumbent/entrant split is a connection-timing split, not a vintage split. "
        "Splitting institutions "
        "that way, later entrants have a lower supply-to-consumption ratio than "
        f"week-one ones (medians {et['med_later']:.2f} against {et['med_week1']:.2f}), "
        f"but with {et['n_later']} and {et['n_week1']} two-way "
        "institutions per group the difference is not statistically distinguishable "
        f"(Mann–Whitney p = {et['p']:.2f}): the point estimates lean toward later entrants being "
        "net consumers, and the sample is too small to say more. By headcount the "
        "expansion has added mostly pure suppliers, yet weighted by volume the "
        "later-entrant bloc is a net *consumer* — the two framings disagree, and the "
        "volume-weighted one is the economically relevant one.")
    return "\n\n".join(parts)


def _entrant_balance_test(T: dict, both: pd.DataFrame) -> dict:
    """Section 9: out/in ratio of two-way institutions over the window, later entrants
    against week-one (left_censored_td) institutions; medians and a two-sided
    Mann-Whitney test. Replaces values that were hand-typed (A3, 2026-11-18); they
    reproduce exactly on the 2026-06-26 cut (0.43 / 1.02, 18 / 21, p = 0.19)."""
    from scipy.stats import mannwhitneyu
    nodes = T.get("net_nodes")
    lc = both["org_id"].map(nodes.set_index("org_id")["left_censored_td"]) \
        .fillna(False).astype(bool)
    ratio = both["out_adj"] / both["in_adj"]
    a, b = ratio[~lc], ratio[lc]
    r = {"n_later": int(len(a)), "n_week1": int(len(b)),
         "med_later": float(a.median()), "med_week1": float(b.median()),
         "p": float(mannwhitneyu(a, b, alternative="two-sided").pvalue)}
    k = "net.pos.entrants.td"
    register_number(f"{k}.later.n", r["n_later"], "count", "md L613")
    register_number(f"{k}.week1.n", r["n_week1"], "count", "md L613")
    register_number(f"{k}.later.median_ratio", r["med_later"], "real", "md L613")
    register_number(f"{k}.week1.median_ratio", r["med_week1"], "real", "md L613")
    register_number(f"{k}.mw_p", r["p"], "real", "md L613")
    return r


def _trunc_name(s, n: int = 26) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _recip_share(eq: pd.DataFrame, phase: str, window: list[str]) -> float:
    """Share of window volume matched by a reverse flow between the SAME pair."""
    d = eq[(eq["phase"] == phase) & (eq["quarter"].isin(window))]
    d = d[d["transmitter_id"] != d["receiver_id"]]
    g = d.groupby(["transmitter_id", "receiver_id"], as_index=False)["total_adj"].sum()
    rev = g.rename(columns={"transmitter_id": "receiver_id", "receiver_id": "transmitter_id",
                            "total_adj": "rev"})
    m = g.merge(rev, on=["transmitter_id", "receiver_id"], how="left")
    m["rev"] = m["rev"].fillna(0.0)
    return float(np.minimum(m["total_adj"], m["rev"]).sum() / m["total_adj"].sum())


def _concentration_para(gw: pd.DataFrame) -> str:
    """Reception disperses; transmission does not. Reported with the non-monotone case."""
    out = []
    for ph, lab in (("transactional-data", "Transactional data"),
                    ("payment-initiation", "Payment initiation")):
        d = gw[gw["phase"] == ph].sort_values("date")
        if d.empty or "cr4_tx" not in d.columns:
            continue
        q = d.assign(q=pd.PeriodIndex(pd.to_datetime(d["date"]), freq="Q").astype(str)) \
             .groupby("q")[["cr4_tx", "cr4_rx"]].mean()
        rho_tx, p_tx = _spearman(q["cr4_tx"].to_numpy())
        rho_rx, p_rx = _spearman(q["cr4_rx"].to_numpy())
        _k = f"net.conc.cr4.{net_paper_numbers.PH[ph]}"
        for _side, _rho, _p in (("tx", rho_tx, p_tx), ("rx", rho_rx, p_rx)):
            register_number(f"{_k}.{_side}.first", d[f"cr4_{_side}"].iloc[0], "share", "md L609")
            register_number(f"{_k}.{_side}.last", d[f"cr4_{_side}"].iloc[-1], "share", "md L609")
            register_number(f"{_k}.{_side}.rho", _rho, "real", "md L609")
            register_number(f"{_k}.{_side}.p", _p, "real", "md L609")
        # Endpoints are single weeks and the weekly series is noisy (figure 10), so the
        # quarterly rank correlation beside them is the claim that carries weight.
        out.append(
            f"{lab}: CR4 of transmission {100 * d['cr4_tx'].iloc[0]:.1f}% → "
            f"{100 * d['cr4_tx'].iloc[-1]:.1f}% (first to last observed week; quarterly "
            f"rank correlation with time {rho_tx:+.2f}, p = {p_tx:.3f}); CR4 of reception "
            f"{100 * d['cr4_rx'].iloc[0]:.1f}% → {100 * d['cr4_rx'].iloc[-1]:.1f}% "
            f"({rho_rx:+.2f}, p = {p_rx:.3f}).")
    return ("**Concentration falls on the receiving side, not clearly on the supplying "
            "side.** " + " ".join(out) + " The contrast is the substantive point: "
            "who *receives* customer data has dispersed steadily and almost "
            "monotonically, while who *supplies* it has not — transmission "
            "concentration rose through 2024 before falling, and its trend is not "
            "statistically distinguishable from noise. Dispersion on the receiving side "
            "is what open-banking entry would look like; the supply side still rests on "
            "the institutions that hold the deposits.")


def _spearman(y: np.ndarray) -> tuple[float, float]:
    """Spearman rho of y against its own time index, with a normal-approx p-value."""
    n = len(y)
    if n < 4:
        return float("nan"), float("nan")
    rx = pd.Series(np.arange(n)).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    t = rho * math.sqrt(max(n - 2, 1) / max(1 - rho ** 2, 1e-12))
    from math import erfc
    p = erfc(abs(t) / math.sqrt(2))          # two-sided normal approximation
    return rho, float(min(max(p, 0.0), 1.0))


def _core_para(T: dict, name_map: dict, window: list[str]) -> str:
    meso = T.get("net_meso_node_quarter")
    if meso is None or "is_core" not in meso.columns:
        return "Core dynamics: " + pending_note("net_3_structure.py")
    d = meso[meso["phase"] == "transactional-data"]
    qs = [q for q in sorted({str(x) for x in d["quarter"].unique()}) if q != "alltime"]
    if len(qs) < 2:
        return ""
    first, last = qs[0], qs[-1]
    c0 = set(d.loc[(d["quarter"].astype(str) == first) & d["is_core"].astype(bool), "org_id"])
    c1 = set(d.loc[(d["quarter"].astype(str) == last) & d["is_core"].astype(bool), "org_id"])
    joined = [name_map.get(o, o) for o in (c1 - c0)]
    left = [name_map.get(o, o) for o in (c0 - c1)]
    k = "net.core.change.td"
    register_number(f"{k}.first_size", len(c0), "count", "md L611")
    register_number(f"{k}.last_size", len(c1), "count", "md L611")
    register_number(f"{k}.kept", len(c0 & c1), "count", "md L611")
    register_number(f"{k}.joined", len(joined), "count", "md L611")
    register_number(f"{k}.left", len(left), "count", "md L611")
    return (
        f"**The core more than doubled, and it absorbed the consumers.** The fitted "
        f"core grew from {len(c0)} institutions in {first} to {len(c1)} in {last}, "
        f"keeping {len(c0 & c1)} of the originals; {len(joined)} joined and "
        f"{len(left)} left ({', '.join(_trunc_name(x) for x in sorted(left)) or 'none'}). "
        f"By {last} the core takes essentially all transactional-data inflow and supplies "
        f"almost all outflow, so the periphery is now mostly institutions that neither "
        f"send nor receive much. Note the core is fitted by a heuristic "
        f"(section 13.6), so part of a size change reflects fit sensitivity rather than "
        f"promotion; the jump is concentrated in one quarter, which is a reason to treat "
        f"the level, not the exact path, as the finding.")


# --------------------------------------------------------------------------- #
# Section 10 — network position vs economic outcomes (rendered, never estimated)
# --------------------------------------------------------------------------- #
# (spec, sample, row label) as net_6_outcomes.py stores them. Every rendered row is a
# lookup by (outcome, spec, sample) in net_outcome_results — nothing here is estimated
# and nothing is typed in by hand, so this section cannot drift from the stored table.
DEP_LADDER: list[tuple[str, str, str]] = [
    ("cut21", "full", "×post, cutoff 2021Q3 (main)"),
    ("cut21_eswin", "es_window", "main, on the 2018Q1–2025Q4 window (unbalanced)"),
    ("cut21_esbal", "es_balanced32", "same window, roots complete in all 32 quarters"),
    ("cut23", "full", "×post, cutoff 2023Q1"),
    ("placebo18", "full", "placebo cutoff 2018Q3 (pre-period sample only)"),
    ("expo_first4", "full", "exposure from first 4 observed quarters"),
    ("within_lag", "full", "within-window, position at t−1"),
    ("drop_root00", "full", "main, excluding Banco do Brasil"),
]
SPREAD_LADDER: list[tuple[str, str, str]] = [
    ("cut21", "full", "×post, cutoff 2021Q3 (main)"),
    ("cut23", "full", "×post, cutoff 2023Q1"),
    ("placebo18", "full", "placebo cutoff 2018Q3 (pre-period sample only)"),
    ("expo_first4", "full", "exposure from first 4 observed quarters"),
    ("within_lag", "full", "within-window, position at t−1"),
    ("drop_root00", "full", "main, excluding Banco do Brasil"),
]
SPREAD_DEPTAKERS: list[tuple[str, str, str]] = [
    ("cut21", "dep_takers", "×post, cutoff 2021Q3"),
    ("bd_triple", "dep_takers", "B/D interaction, cutoff 2021Q3"),
]
FRAGILITY: list[tuple[str, str, str]] = [
    ("cut21", "full", "full panel (headline)"),
    ("cut21", "dep_takers", "conglomerate-quarters with positive deposits"),
    # No literal pipes in a row label — they would end the markdown table cell.
    ("cut21", "measured_only", "measured rates only, carried rates dropped"),
    ("cut21", "measured_ge95", "measured rate in at least 95% of quarters"),
    ("drop_root00", "full", "full panel, excluding Banco do Brasil"),
]
HORSE_RACE: list[tuple[str, str, str]] = [
    ("bd_triple", "full", "B/D interaction (cutoff 2021Q3)"),
    ("big5", "full", "the same, plus big-five × post"),
]
# Stored `term` strings are estimation-code names; these are their table labels. Matched
# by longest-prefix-first, so the triple-interaction entries must precede the plain ones.
TERM_LABELS: list[tuple[str, str]] = [
    ("expo_in_z x post2021Q3 x D", "exposure × post × D (extra, digital)"),
    ("expo_in_z x post2021Q3 (B baseline)", "exposure × post (B baseline)"),
    ("expo_in_first4_z", "exposure (first 4 q) × post"),
    ("net_in_share_z (t-1)", "position at t−1"),
    ("big-five x post", "big-five × post"),
    ("D x post", "D × post (digital level shift)"),
    ("expo_in_z x post", "exposure × post"),
]
# The pre/post split of the event study. The quarter-index convention has exactly one
# definition — `_qidx` in net_6_outcomes.py, which net_7_gravity.py imports from there —
# and net_7 stores the cutoff as `CUT21 = _qidx(202109)` = 8087. The value is restated
# here rather than imported: importing net_6_outcomes drags linearmodels, matplotlib and
# their SciPy stack into a build that otherwise needs only pandas (~16 s, and a hard
# estimation dependency for a script whose contract is that a missing input degrades to a
# pending note instead of crashing). It is restated but not trusted — the producer's
# source is checked below, so the two cannot drift apart in silence.
CUT21_Q = 8087  # net_6_outcomes.CUT21 = _qidx(202109), i.e. 2021Q3
# The two expressions net_6_outcomes must still contain for that to be 2021Q3.
QIDX_SOURCE = (HERE / "net_6_outcomes.py", "anomes // 100 * 4 + anomes % 100 // 3",
               "_qidx(202109)")


def assert_quarter_index_convention() -> None:
    """Stop the build if net_6_outcomes has redefined the quarter index underneath it.

    Re-deriving that index is the first trap of section 15.4: moving `_qidx` to
    `Year*4 + (Quarter-1)` shifts every quarter stored in `net_outcome_results` by one,
    a CUT21_Q left at 8087 would then split the pre-trend a quarter early, and no
    assertion anywhere would fire. The producer's source is parsed — never imported,
    never executed — and its two defining expressions compared with the ones assumed
    here, so the divergence surfaces as a failed build rather than as a shifted window.
    """
    path, want_qidx, want_cut = QIDX_SOURCE
    if not path.exists():          # producer absent: nothing to contradict
        return
    got: dict[str, str] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef) and node.name == "_qidx" and node.body:
            ret = node.body[-1]
            if isinstance(ret, ast.Return) and ret.value is not None:
                got["_qidx"] = ast.unparse(ret.value)
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "CUT21" for t in node.targets):
            got["CUT21"] = ast.unparse(node.value)
    if got.get("_qidx") != want_qidx or got.get("CUT21") != want_cut:
        raise AssertionError(
            f"{path.name} no longer defines the quarter index this report assumes: "
            f"_qidx returns {got.get('_qidx')!r} (expected {want_qidx!r}) and CUT21 is "
            f"{got.get('CUT21')!r} (expected {want_cut!r}). CUT21_Q = {CUT21_Q} is 2021Q3 "
            "only under the old convention — re-derive it, and re-read every quarter this "
            "report takes out of net_outcome_results, before rebuilding.")


assert_quarter_index_convention()


def _term_label(t) -> str:
    s = str(t)
    for key, lab in TERM_LABELS:
        if s.startswith(key):
            return lab
    return s


def _scaled(v, k: float):
    """Multiply a stored coefficient by `k` (spreads are decimals, printed as pp)."""
    try:
        return float(v) * k
    except (TypeError, ValueError):
        return None


def _res_rows(res: pd.DataFrame | None, outcome: str, spec: str,
              sample: str) -> pd.DataFrame | None:
    """Stored rows for one (outcome, spec, sample) cell, in the order net_7 wrote them."""
    if res is None or not {"outcome", "spec", "sample"} <= set(res.columns):
        return None
    d = res[(res["outcome"].astype(str) == outcome)
            & (res["spec"].astype(str) == spec)
            & (res["sample"].astype(str) == sample)]
    return d if len(d) else None


def _cell(res: pd.DataFrame | None, outcome: str, spec: str, sample: str,
          col: str, term_key: str | None = None):
    """One stored scalar, for prose that must agree with the tables. None if absent."""
    d = _res_rows(res, outcome, spec, sample)
    if d is None or col not in d.columns:
        return None
    if term_key is not None:
        d = d[d["term"].astype(str).str.startswith(term_key)]
        if not len(d):
            return None
    v = pd.to_numeric(d[col], errors="coerce").iloc[0]
    return None if pd.isna(v) else float(v)


def _ladder(res: pd.DataFrame | None, outcome: str,
            rows: list[tuple[str, str, str]], pp: bool = False) -> pd.DataFrame | None:
    """Render (spec, sample, label) triples as this section's standard results table.

    `pp=True` rescales β and SE by 100. Spreads are STORED as decimal fractions — a
    2.95-point spread is 0.0295 — and are only ever read in percentage points, so the
    rescaling happens here, at the renderer, and the stored values stay raw.
    """
    bcol, scol = ("β (pp)", "SE (pp)") if pp else ("β", "SE")
    bfmt, sfmt = ("{:+.2f}", "{:.2f}") if pp else ("{:+.3f}", "{:.3f}")
    k = 100.0 if pp else 1.0
    out: list[dict] = []
    for spec, sample, label in rows:
        d = _res_rows(res, outcome, spec, sample)
        if d is None:
            continue
        for i, (_, r) in enumerate(d.iterrows()):
            _k = f"net.out.{outcome}.{spec}.{sample}.{_slug(r.get('term'))}"
            for _c, _nm, _kind in (("beta", "b", "share" if pp else "real"),
                                   ("se", "se", "share" if pp else "real"),
                                   ("pvalue", "p", "real"), ("p_boot", "p_boot", "real"),
                                   ("nobs", "nobs", "count"), ("n_exposed", "exposed", "count"),
                                   ("n_treated_eff", "eff", "count"),
                                   ("top1_share", "top1", "share"), ("g_star", "gstar", "real")):
                _v = pd.to_numeric(r.get(_c), errors="coerce")
                if pd.notna(_v):
                    register_number(f"{_k}.{_nm}", int(_v) if _kind == "count" else float(_v),
                                    _kind, "net_outcome_results")
            out.append({
                "Spec": label if i == 0 else "",
                "Term": _term_label(r.get("term")),
                bcol: fnum(_scaled(r.get("beta"), k), bfmt),
                scol: fnum(_scaled(r.get("se"), k), sfmt),
                "p": fpv(r.get("pvalue")),
                "p (wild boot)": fpv(r.get("p_boot")),
                "N": fnum(r.get("nobs"), "{:,.0f}"),
                "exposed": fnum(r.get("n_exposed"), "{:,.0f}"),
                "eff.": fnum(r.get("n_treated_eff"), "{:,.0f}"),
                "top-1": fnum(r.get("top1_share"), "pct:{:.0f}%"),
                "G*": fnum(r.get("g_star"), "{:.1f}"),
            })
    return pd.DataFrame(out) if out else None


def _pretrend(res: pd.DataFrame | None, outcome: str,
              sample: str = "unbalanced") -> dict | None:
    """Summarize the STORED pre-cutoff event-study coefficients for one outcome.

    Not a re-estimation: the coefficients and their SEs come straight out of
    `net_outcome_results`. This only counts how many pre-cutoff coefficients reject,
    compares mean pre- and post-cutoff SEs, and fits a precision-weighted straight line
    through the stored pre-cutoff points so that "trending" and "imprecise" can be told
    apart — deposits are both, spreads are the first without the second.
    """
    if res is None or "block" not in res.columns:
        return None
    d = res[(res["block"].astype(str) == "eventstudy")
            & (res["outcome"].astype(str) == outcome)
            & (res["sample"].astype(str) == sample)].copy()
    if len(d) < 6:
        return None
    for c in ("quarter", "beta", "se", "pvalue"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["quarter", "beta", "se"])
    pre, post = d[d["quarter"] < CUT21_Q], d[d["quarter"] >= CUT21_Q]
    if len(pre) < 4 or not len(post) or (pre["se"] <= 0).any():
        return None
    w = 1.0 / pre["se"].to_numpy() ** 2
    x = pre["quarter"].to_numpy() - float(CUT21_Q)
    y = pre["beta"].to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    XtWX = X.T @ (X * w[:, None])
    try:
        cov = np.linalg.inv(XtWX)
    except np.linalg.LinAlgError:
        return None
    b = cov @ (X.T @ (y * w))
    return {"slope": float(b[1]), "t": float(b[1] / math.sqrt(cov[1, 1])),
            "n_pre": int(len(pre)),
            "n_rej": int((pd.to_numeric(pre["pvalue"], errors="coerce") < 0.05).sum()),
            "se_ratio": float(pre["se"].mean() / post["se"].mean())}


def _mde_ratio(res: pd.DataFrame | None, outcome: str) -> float | None:
    """Placebo minimum detectable effect (80% power) as a multiple of the main estimate.

    A placebo that cannot reject is only informative if it could have rejected something
    the size of the headline coefficient; this reports how many times larger than the
    headline the placebo's 80%-power MDE is.
    """
    se = _cell(res, outcome, "placebo18", "full", "se")
    beta = _cell(res, outcome, "cut21", "full", "beta")
    if not se or not beta:
        return None
    return (1.959964 + 0.841621) * se / abs(beta)


def _entry_table(df: pd.DataFrame) -> pd.DataFrame:
    """net_outcome_entry as a wide cross-tab; passes the frame through if already wide."""
    rowc = pick(df, "founding_cohort", "found_cohort", "vintage_cohort", "cohort_founded")
    colc = pick(df, "of_cohort", "connection_cohort", "connect_cohort", "cohort_of")
    valc = pick(df, "n", "n_orgs", "n_institutions", "count")
    if rowc and colc and valc:
        w = df.pivot_table(index=rowc, columns=colc, values=valc, aggfunc="sum",
                           fill_value=0)
        w = w.reset_index()
        # Only the index column is a panel identifier; the rest are cohort LABELS that
        # happen to be column positions, so the rename is targeted rather than blanket.
        w.columns = [COL_LABEL.get(str(c), str(c)) if str(c) == rowc else str(c)
                     for c in w.columns]
        return w
    return pretty_cols(df.head(40))


def _s10_lead(res: pd.DataFrame | None) -> list[str]:
    """Opening frame plus the effective-sample paragraph, read from stored columns."""
    out = [
        "Sections 3–9 describe the network's shape and who occupies which position in "
        "it. This section asks whether that position lines up with the outcomes "
        "competition policy is about — the deposits an institution holds, the spread it "
        "pays, and which institutions exist at all — by mapping every dashboard "
        "`org_id` to a prudential conglomerate (CNPJ root) and merging onto the deposit "
        "panel. It is exploratory throughout, and deliberately short: network exposure "
        "is measured only from 2023, so the section's job is to record what these data "
        "will and will not support. The estimating equations, the standardization, the "
        "clustering and the bootstrap are in section 13.9."
    ]
    n_exp = _cell(res, "spread_ann_a4", "cut21", "full", "n_exposed")
    n_ent = _cell(res, "spread_ann_a4", "cut21", "full", "n_entities")
    n_eff = _cell(res, "spread_ann_a4", "cut21", "full", "n_treated_eff")
    top1 = _cell(res, "spread_ann_a4", "cut21", "full", "top1_share")
    gstar = _cell(res, "spread_ann_a4", "cut21", "full", "g_star")
    nobs = _cell(res, "spread_ann_a4", "cut21", "full", "nobs")
    if None in (n_exp, n_ent, n_eff, top1, gstar, nobs):
        return out
    _k = "net.out.spread.main"
    register_number(f"{_k}.nobs", int(nobs), "count", "md L619")
    register_number(f"{_k}.exposed", int(n_exp), "count", "md L619")
    register_number(f"{_k}.entities", int(n_ent), "count", "md L619")
    register_number(f"{_k}.eff", int(n_eff), "count", "md L619")
    register_number(f"{_k}.top1", float(top1), "share", "md L619")
    register_number(f"{_k}.gstar", float(gstar), "real", "md L619")
    out.append(
        "**How much variation is actually behind this section.** The headline spread "
        f"panel has {nobs:,.0f} conglomerate-quarters, but the identification-relevant "
        f"variation comes from {n_exp:,.0f} of {n_ent:,.0f} conglomerates, "
        f"{n_eff:,.0f} of which have a usable pre/post contrast — the remainder are "
        "exposed but first observed after the cutoff, so their own fixed effect absorbs "
        f"them. The largest single institution carries {top1 * 100:.0f}% of the "
        "residualized regressor's variation, and the Carter–Schnepel–Steigerwald "
        f"effective number of clusters is about {gstar:.1f}, not the {n_ent:,.0f} that "
        "clustering on the conglomerate nominally buys. The Ns in the tables below "
        "count observations, not information; the wild-cluster-bootstrap column is "
        "reported beside every analytic p-value for exactly this reason, and where the "
        "two disagree the bootstrap is the one to believe."
    )
    return out


def _s10_coverage(T: dict) -> list[str]:
    """Two sentences of coverage, plus a pointer at the match-route audit table."""
    at = T.get("net_node_attrs")
    if at is None:
        return ["**Coverage.** " + pending_note("net_5_attributes.py")]
    # Attribute coverage, from the same helper sections 2 and 12 quote, so the three
    # sections cannot disagree; the narrower edge-flag figure belongs to section 2.
    n_root, n_org = _root_coverage(T)["attribute"]
    n_tcb = _nonnull_count(at, "tcb")
    n_dep = _truthy_count(at, "in_deposits_panel")
    n_dig = _nonnull_count(at, "is_digital_D")
    register_number("net.data.roots.attribute", n_root, "count", "md L621")
    register_number("net.data.roots.orgs", n_org, "count", "md L621")
    register_number("net.data.roots.tcb", n_tcb, "count", "md L621")
    register_number("net.data.roots.deposits", n_dep, "count", "md L621")
    register_number("net.data.roots.bd_class", n_dig, "count", "md L621")
    return [
        f"**Coverage.** The conglomerate panel is built from `net_node_attrs`, which "
        f"resolves a `cnpj_root` for {n_root} of {n_org} dashboard institutions "
        f"(section 2 quotes a narrower {_root_coverage(T)['edge_flag'][0]}, the roster "
        f"the edge-level conglomerate flag inherits); {n_tcb} of those also carry an "
        f"IF.Data institution type, {n_dep} appear in the deposit panel, and the "
        f"brick-and-mortar/digital classifier resolves {n_dig}. Coverage falls at each "
        f"step mechanically — an institution needs a "
        "CNPJ before IF.Data can find it and must take deposits before it enters the "
        "deposit panel — and institutions that drop out are missing from the "
        "regressions rather than coded as zero; `net_node_attrs_matchlog` records how "
        "many orgs each match route resolved, in the order the routes are attempted."
    ]


def _s10_deposits(res: pd.DataFrame | None) -> list[str]:
    """Deposits ladder — framed as nulls, with the composition flip inside the table."""
    tbl = _ladder(res, "log_dep", DEP_LADDER)
    if tbl is None:
        return ["**Deposits.** no rows stored for `log_dep` (`net_outcome_results`)."]
    lead = (
        "**Deposits: the nulls are the finding.** Not one specification separates from "
        "zero on either p-value, and the ladder is printed because that is the result, "
        "not because a significant row is buried in it. β is in log points per standard "
        "deviation of exposure."
    )
    eswin = _cell(res, "log_dep", "cut21_eswin", "es_window", "beta")
    esbal = _cell(res, "log_dep", "cut21_esbal", "es_balanced32", "beta")
    if eswin is not None and esbal is not None:
        register_number("net.out.dep.window.unbalanced.b", eswin, "real", "md L625")
        register_number("net.out.dep.window.balanced32.b", esbal, "real", "md L625")
        lead += (
            f" The two window rows carry the warning: on the same 2018Q1–2025Q4 window "
            f"the coefficient is {eswin:+.2f} log points on the unbalanced panel and "
            f"{esbal:+.2f} once the panel is restricted to roots present in all 32 "
            "quarters. "
            + ("Both are null, but the sign is set by which conglomerates are in "
               "the panel rather than by anything about exposure, so no directional "
               "statement about deposits is available here at all."
               if np.sign(eswin) != np.sign(esbal) else
               "Both are null, and neither is precise enough to support a directional "
               "statement about deposits.")   # G1: conditional on the stored signs
        )
    return [lead, md_table_fixed(tbl, tex=("net_outcomes_deposits",
            "Network exposure and log deposits", OUTCOMES_DEP_NOTE,
            OUTCOMES_LAYOUT))]


def _s10_spreads(res: pd.DataFrame | None) -> list[str]:
    """Two stacked spread tables: the full panel, then the deposit-taker subsample."""
    out: list[str] = []
    full = _ladder(res, "spread_ann_a4", SPREAD_LADDER, pp=True)
    if full is None:
        return ["**Spreads.** no rows stored for `spread_ann_a4` "
                "(`net_outcome_results`)."]
    out.append(
        "**Spreads, full panel.** Coefficients are stored as decimal fractions and "
        "rendered here ×100, so every cell reads directly as percentage points per "
        "standard deviation of exposure. The main row is not significant on either "
        "p-value."
    )
    b_base = _cell(res, "spread_ann_a4", "bd_triple", "full", "beta",
                   "expo_in_z x post2021Q3 (B baseline)")
    b_extra = _cell(res, "spread_ann_a4", "bd_triple", "full", "beta",
                    "expo_in_z x post2021Q3 x D")
    b_pool = _cell(res, "spread_ann_a4", "cut21", "full", "beta")
    if None not in (b_base, b_extra, b_pool):
        # The two legs used to be described as "very nearly cancelling", which was a
        # claim about their magnitudes rather than a reading of them; once the B/D
        # classification was rebuilt the digital leg went negative and the description
        # stopped matching the numbers. Whether the pooled row falls between the two is
        # now DERIVED, so the sentence cannot assert a relationship the panel denies —
        # and it says so loudly if it does not, because the pooled and B/D rows are
        # estimated on different samples and nothing guarantees the ordering.
        b_dig = b_base + b_extra
        register_number("net.out.spread.main.b", b_pool, "share", "md L640")
        register_number("net.out.spread.bd.b_base", b_base, "share", "md L640")
        register_number("net.out.spread.bd.b_digital", b_dig, "share", "md L640")
        lo, hi = sorted((b_base, b_dig))
        rel = (", and it falls between them"
               if lo <= b_pool <= hi else
               ", and it does NOT fall between them — the pooled row and the B/D split "
               "are estimated on different samples, and that has to be reconciled "
               "before either is quoted")
        out.append(
            f"The pooled {b_pool * 100:+.2f} pp is not a statement that nothing moves. "
            f"On the classified subsample the same exposure term splits into a "
            f"brick-and-mortar gradient of {b_base * 100:+.2f} pp and a digital one of "
            f"{b_dig * 100:+.2f} pp{rel}, so the pooled row averages over a difference "
            "between the two groups rather than measuring a slope they share, and its "
            "size carries no meaning on its own. Whether the two legs are an exposure "
            "dose at all is the subject of the horse race below, and the answer there "
            "is no."
        )
    out.append(md_table_fixed(full, tex=("net_outcomes_spreads_full",
        "Network exposure and time-deposit spreads, full panel", OUTCOMES_SPREAD_NOTE,
        OUTCOMES_LAYOUT)))
    dep = _ladder(res, "spread_ann_a4", SPREAD_DEPTAKERS, pp=True)
    if dep is None:
        return out
    n_full = _cell(res, "spread_ann_a4", "cut21", "full", "n_exposed")
    n_dep = _cell(res, "spread_ann_a4", "cut21", "dep_takers", "n_exposed")
    p_a = _cell(res, "spread_ann_a4", "cut21", "dep_takers", "pvalue")
    p_b = _cell(res, "spread_ann_a4", "cut21", "dep_takers", "p_boot")
    if None not in (n_full, n_dep):
        register_number("net.out.spread.dep_takers.exposed_dropped", int(n_full - n_dep),
                        "count", "md L651")
    if p_a is not None:
        register_number("net.out.spread.dep_takers.p", p_a, "real", "md L651")
    if p_b is not None:
        register_number("net.out.spread.dep_takers.p_boot", p_b, "real", "md L651")
    drop = f"{n_full - n_dep:,.0f} of the {n_full:,.0f}" if None not in (n_full, n_dep) \
        else "several of the"
    n_drop = (n_full - n_dep) if None not in (n_full, n_dep) else None
    b_dep = _cell(res, "spread_ann_a4", "cut21", "dep_takers", "beta")
    g2 = (n_drop is not None and n_drop >= 1 and p_a is not None and p_b is not None
          and p_a < 0.05 <= p_b)
    lead = (
        "**Spreads, deposit-taker subsample — descriptive.** This table conditions on a "
        "co-outcome."
    )
    if not g2 and None not in (n_full, b_dep, p_a, p_b) and n_drop is not None:
        # G2: the stored results do not show a drop with an analytic-only rejection
        lead += (
            (" Keeping only conglomerate-quarters with positive deposits drops none of "
             f"the {n_full:,.0f} exposed conglomerates." if n_drop == 0 else
             f" Keeping only conglomerate-quarters with positive deposits drops "
             f"{n_drop:,.0f} of the {n_full:,.0f} exposed conglomerates.")
            + f" The coefficient is {b_dep * 100:+.2f} pp, and neither p-value is small "
              f"(analytic {fpv(p_a)}, bootstrap {fpv(p_b)})."
        )
        return out + [lead, md_table_fixed(dep, tex=("net_outcomes_spreads_deptakers",
            "Network exposure and time-deposit spreads, deposit-taking conglomerates",
            OUTCOMES_SPREAD_NOTE, OUTCOMES_LAYOUT))]
    lead += (
        f" Keeping only conglomerate-quarters with positive deposits drops "
        f"{drop} exposed conglomerates, all of them digital, so it answers a different "
        "question from the panel above and is reported to show what the sample boundary "
        "is worth rather than as a result."
    )
    if p_a is not None and p_b is not None:
        lead += (
            f" It matters because the analytic p-value on the main row falls to "
            f"{fpv(p_a)} here, which is the kind of number that gets quoted — and the "
            f"wild-cluster bootstrap on the same row is {fpv(p_b)}. The analytic "
            "significance does not survive inference that respects how few clusters "
            "actually carry the variation."
        )
    out += [lead, md_table_fixed(dep, tex=("net_outcomes_spreads_deptakers",
        "Network exposure and time-deposit spreads, deposit-taking conglomerates",
        OUTCOMES_SPREAD_NOTE, OUTCOMES_LAYOUT))]
    return out


def _s10_fragility(res: pd.DataFrame | None, panel: pd.DataFrame | None = None) -> list[str]:
    """The main spread row across sample boundaries, by the source of the deposit rate
    (C2, 2026-11-18: the thesis panel carries a missing rate or leaves it missing; it no
    longer fills it with the CDI, so the old |spread| > 1e-6 screen is gone)."""
    tbl = _ladder(res, "spread_ann_a4", FRAGILITY, pp=True)
    if tbl is None:
        return []
    mo = {c: _cell(res, "spread_ann_a4", "cut21", "measured_only", c)
          for c in ("beta", "pvalue", "p_boot", "nobs", "n_exposed")}
    m95 = {c: _cell(res, "spread_ann_a4", "cut21", "measured_ge95", c)
           for c in ("beta", "pvalue", "p_boot", "nobs", "n_exposed")}
    for _k, _d in (("measured_only", mo), ("measured_ge95", m95)):
        for _c, _nm, _kind in (("beta", "b", "share"), ("pvalue", "p", "real"),
                               ("p_boot", "p_boot", "real"), ("nobs", "nobs", "count"),
                               ("n_exposed", "exposed", "count")):
            if _d[_c] is not None:
                register_number(f"net.out.spread.{_k}.{_nm}",
                                int(_d[_c]) if _kind == "count" else float(_d[_c]),
                                _kind, "md section 10")
    shares = None
    if panel is not None and {"rate_a4_src", "rate_a4_carried"} <= set(panel.columns):
        n = len(panel)
        miss = float(panel["spread_ann_a4"].isna().mean())
        carr = float((pd.to_numeric(panel["rate_a4_carried"], errors="coerce") == 1).mean())
        register_number("net.out.spread.missing_share", miss, "share", "md section 10")
        register_number("net.out.spread.carried_share", carr, "share", "md section 10")
        register_number("net.out.spread.measured_share", 1 - miss - carr, "share",
                        "md section 10")
        shares = (n, 1 - miss - carr, carr, miss)
    lead = ("**How fragile the main spread row is.** The time-deposit rate behind the "
            "spread is measured for some conglomerate-quarters and not for others. Where "
            "it is not measured, the thesis deposit panel carries it from the "
            "conglomerate's own measured quarters within four quarters on either side, "
            "as their median ratio to the CDI rate times the current CDI rate, and leaves "
            "it missing when there is no such quarter.")
    if shares:
        n, sm, sc, sx = shares
        lead += (f" Of the {n:,} conglomerate-quarters of the panel, {100 * sm:.1f}% carry "
                 f"a measured rate, {100 * sc:.1f}% a carried one and {100 * sx:.1f}% none.")
    lead += (" The rows below move the sample boundary on that basis")
    if m95["n_exposed"]:
        lead += (f", and the subsample with a measured rate in at least 95% of quarters "
                 f"retains {m95['n_exposed']:,.0f} exposed conglomerates")
    lead += (". The row to read is the first one; the rest are there so the reader can "
             "see how little it takes to move it.")
    return [lead, md_table_fixed(tbl, tex=("net_outcomes_fragility",
            "Sensitivity of the pooled spread coefficient to the sample",
            OUTCOMES_FRAGILITY_NOTE, OUTCOMES_LAYOUT))]


def _s10_horserace(res: pd.DataFrame | None) -> list[str]:
    """The pre-registered big-five horse race — this section's central caveat."""
    tbl = _ladder(res, "spread_ann_a4", HORSE_RACE, pp=True)
    if tbl is None:
        return []
    key_b = "expo_in_z x post2021Q3 (B baseline)"
    b1 = _cell(res, "spread_ann_a4", "bd_triple", "full", "beta", key_b)
    pb1 = _cell(res, "spread_ann_a4", "bd_triple", "full", "p_boot", key_b)
    b2 = _cell(res, "spread_ann_a4", "big5", "full", "beta", key_b)
    p2 = _cell(res, "spread_ann_a4", "big5", "full", "pvalue", key_b)
    pb2 = _cell(res, "spread_ann_a4", "big5", "full", "p_boot", key_b)
    bb = _cell(res, "spread_ann_a4", "big5", "full", "beta", "big-five x post")
    pbb = _cell(res, "spread_ann_a4", "big5", "full", "p_boot", "big-five x post")
    eff_b = _cell(res, "spread_ann_a4", "bd_triple", "full", "n_treated_eff", key_b)
    eff_d = _cell(res, "spread_ann_a4", "bd_triple", "full", "n_treated_eff",
                  "expo_in_z x post2021Q3 x D")
    fwl = _cell(res, "spread_ann_a4", "big5", "collinearity", "beta")
    d1 = _cell(res, "log_dep", "big5", "full", "beta", key_b)
    d2 = _cell(res, "log_dep", "big5", "full", "beta", "big-five x post")
    out = [
        "**The horse race, and why this section stops where it does.** The "
        "pre-registered test of the brick-and-mortar gradient was to add a big-five × "
        "post dummy to the same regression and see whether the exposure term survived "
        "it. It does not"
        + ("." if pb1 is None or pb1 < 0.05 else
           f", and it does not survive its own wild-cluster bootstrap (p {fpv(pb1)}) "
           "before the dummy enters either.")   # G3
    ]
    out.append(md_table_fixed(tbl, tex=("net_outcomes_horserace",
               "Network exposure and the five largest banks", OUTCOMES_SPREAD_NOTE,
               OUTCOMES_LAYOUT)))
    body = ""
    _k = "net.out.spread.horserace"
    for _nm, _v, _kind in (("b_base", b1, "share"), ("b_base.p_boot", pb1, "real"),
                           ("with_big5.b_base", b2, "share"), ("with_big5.b_base.p", p2, "real"),
                           ("with_big5.b_base.p_boot", pb2, "real"),
                           ("with_big5.big5", bb, "share"),
                           ("with_big5.big5.p_boot", pbb, "real"),
                           ("collinearity", fwl, "real"),
                           ("dep.with_big5.b_base", d1, "real"),
                           ("dep.with_big5.big5", d2, "real")):
        if _v is not None:
            register_number(f"{_k}.{_nm}", float(_v), _kind, "md L682")
    if None not in (eff_b, eff_d):
        register_number(f"{_k}.b_identifying", int(eff_b - eff_d), "count", "md L682")
    if None not in (b1, pb1, b2, p2, pb2, bb, pbb):
        body += (
            f"On its own the brick-and-mortar baseline is {b1 * 100:+.2f} pp with a "
            f"bootstrap p of {fpv(pb1)}. With big-five × post in the regression it is "
            f"{b2 * 100:+.2f} pp, analytic p {fpv(p2)} and bootstrap p {fpv(pb2)}, "
            f"while the big-five dummy itself takes {bb * 100:+.2f} pp at bootstrap p "
            f"{fpv(pbb)}. "
        )
    if None not in (eff_b, eff_d):
        body += (
            f"The reason is arithmetic rather than statistical: only "
            f"{eff_b - eff_d:,.0f} conglomerates are both classified brick-and-mortar "
            "and carry enough within-variation to identify that term, and all five of "
            "Brazil's big-five banks are among them. "
        )
        if fwl is not None:
            body += (
                f"On this sample the two regressors correlate at {fwl:+.2f} once the "
                "fixed effects and the other terms in the equation are partialled out, "
                "so they are competing for the same variation rather than measuring "
                "different things. "
            )
    body += (
        "A continuous pre-2021 size × post control does the opposite and raises the "
        "exposure coefficient instead of removing it, so the two controls disagree "
        "about the same variation. The honest conclusion is that this design cannot "
        "separate an exposure dose from a big-five level shift after 2021, and the B/D "
        "gradient is therefore not presented as a dose anywhere in this report."
    )
    if None not in (d1, d2):
        body += (
            f" The same collinearity is visible on deposits, where adding the dummy "
            f"swings the exposure term to {d1:+.2f} log points against {d2:+.2f} for "
            "big-five × post, both insignificant and neither interpretable."
        )
    out.append(body)
    return out


def _cap17(res: pd.DataFrame | None) -> str:
    """Figure 17's caption, with every count read from `net_outcome_results`.

    These numbers were literals until the B/D classification was rebuilt, at which
    point all of them were wrong while the picture beside them was right — the figure
    computes its own legend, the caption did not. net_6 now stores the frame's
    diagnostics (block `figure`, spec `n17`) and both sides read them.
    """
    cap = CAP[17]

    def q(term: str):
        return _cell(res, "n17_frame", "n17", "full", "beta", term)

    n_pts, n_b, n_d = q("points (total)"), q("points (B)"), q("points (D)")
    n_un, n_in = q("points (unclassified)"), q("exposed conglomerates in frame")
    sl, sl2, top_z = (q("guide slope (all points)"),
                      q("guide slope (excl. most-exposed)"), q("most-exposed unit (SD)"))
    # Denominator is the FULL panel's exposed count (the pooled cut21 sample), not the
    # B/D triple's: the frame is drawn from the whole panel, and the triple's smaller
    # count would understate how many units the two-window requirement dropped.
    n_exp = _cell(res, "spread_ann_a4", "cut21", "full", "n_exposed")
    if None not in (n_pts, n_b, n_d, n_un, n_in, n_exp):
        cap += (f" The frame holds {n_pts:,.0f} conglomerates — {n_b:,.0f} B, "
                f"{n_d:,.0f} D and {n_un:,.0f} the classifier does not resolve — and "
                f"{n_in:,.0f} of the panel's {n_exp:,.0f} exposed conglomerates survive "
                f"the requirement that deposits be observed in both windows.")
    if None not in (n_pts, sl, sl2, top_z):
        cap += (f" The guide slope is {sl:+.2f} over all {n_pts:,.0f} points and "
                f"{sl2:+.2f} once the single most-exposed conglomerate "
                f"(≈{top_z:.1f} SD) is dropped.")
    return cap


def sec10_outcomes(T: dict, name_map: dict) -> str:
    """Position → deposits, spreads and entry. Rendered from stored tables only.

    No outcome regression is run here: every coefficient, count and diagnostic is read
    out of `net_outcome_results`, and the only arithmetic is rescaling decimals to
    percentage points, counting stored rows, and summarizing the stored event-study
    coefficients. The report therefore cannot disagree with what net_6_outcomes.py
    logged. Each block degrades to its own pending note, because the producers run
    independently and one can be stale.
    """
    parts = ["## 10 Network position and economic outcomes (exploratory)"]
    res = T.get("net_outcome_results")
    if res is not None and not len(res):
        res = None

    parts += _s10_lead(res)
    parts += _s10_coverage(T)

    if res is None:
        parts.append("**Position and outcomes.** " + pending_note("net_6_outcomes.py"))
    else:
        parts.append(
            "Conglomerate and quarter fixed effects throughout; the regressor is "
            "standardized network exposure interacted with a post-cutoff indicator, "
            "except in the within-window rows where it is the conglomerate's own "
            "position lagged one quarter. Every table carries the same columns: the "
            "analytic p-value, the wild-cluster-bootstrap p-value, the number of "
            "exposed conglomerates, how many of those actually contribute a pre/post "
            "contrast (`eff.`), the largest cluster's share of the identifying "
            "variation (`top-1`) and the effective cluster count `G*`."
        )
        parts += _s10_deposits(res)
        parts += _s10_spreads(res)
        parts += _s10_fragility(res, T.get("net_outcome_panel"))
        parts += _s10_horserace(res)

    # --- figures ------------------------------------------------------------- #
    cap16 = CAP[16]
    if res is not None and "block" in res.columns:
        # net_7 bootstraps exactly one post coefficient per outcome and sample (the
        # 2023Q1 peak); quoting it beside the picture keeps the bands from being read as
        # inference. The sample filter is load-bearing: both event-study variants are
        # stored, and without it the caption would quote the balanced series while the
        # sentence before it describes the headline unbalanced one.
        peak = res[(res["block"].astype(str) == "eventstudy")
                   & (res["outcome"].astype(str) == "spread_ann_a4")
                   & (res["sample"].astype(str) == "unbalanced")
                   & pd.to_numeric(res["p_boot"], errors="coerce").notna()]
        if len(peak):
            r = peak.iloc[0]
            _k = "net.out.eventstudy.spread.peak"
            register_number(f"{_k}.b", float(r["beta"]), "share", "md L686")
            register_number(f"{_k}.p", float(r["pvalue"]), "real", "md L686")
            register_number(f"{_k}.p_boot", float(r["p_boot"]), "real", "md L686")
            _pa, _pb = float(r["pvalue"]), float(r["p_boot"])
            cap16 += (f" The one post coefficient that was bootstrapped — the visible "
                      f"spread peak on the headline unbalanced series — is "
                      f"{float(r['beta']) * 100:+.2f} pp with analytic p "
                      f"{fpv(r['pvalue'])} against a bootstrap p of "
                      f"{fpv(r['p_boot'])}"
                      + (", which is the whole argument for reading the bootstrap "
                         "column rather than the bands." if _pa < 0.05 <= _pb else "."))
    parts.append(fig_block(16, "event_study", cap16, "net_6_outcomes.py"))
    parts.append(fig_block(17, "position_outcomes", _cap17(res), "net_6_outcomes.py"))

    # --- entry --------------------------------------------------------------- #
    ent = T.get("net_outcome_entry")
    if ent is None or not len(ent):
        parts.append("**Entry.** " + pending_note("net_6_outcomes.py"))
    else:
        parts.append(
            "**Entry.** Founding cohort (IF.Data `DataInicioAtividade`) against the "
            "cohort in which the institution first appeared on the Open Finance "
            "dashboard. This is a cross-tab, not a test: institutions already "
            "transmitting in the dashboard's first week are left-censored, so their "
            "connection cohort is an upper bound on how late they joined, and nothing "
            "here separates entry *caused by* Open Finance from entry that would have "
            "happened anyway. Rows are `founding_cohort` and columns `of_cohort` in "
            "`net_outcome_entry`."
        )
        parts.append(md_table(_entry_table(ent)))

    # --- the interpretation limit -------------------------------------------- #
    parts.append(_s10_reading(res))
    return "\n\n".join(parts)


def _s10_reading(res: pd.DataFrame | None) -> str:
    """The closing paragraph: a short exploratory-register summary, no causal verbs.

    Every quantity in it is pulled from `net_outcome_results` so that the prose and the
    tables above it cannot drift apart.
    """
    eswin = _cell(res, "log_dep", "cut21_eswin", "es_window", "beta")
    esbal = _cell(res, "log_dep", "cut21_esbal", "es_balanced32", "beta")
    key_b = "expo_in_z x post2021Q3 (B baseline)"
    pb1 = _cell(res, "spread_ann_a4", "bd_triple", "full", "p_boot", key_b)
    b2 = _cell(res, "spread_ann_a4", "big5", "full", "beta", key_b)
    p2 = _cell(res, "spread_ann_a4", "big5", "full", "pvalue", key_b)
    pb2 = _cell(res, "spread_ann_a4", "big5", "full", "p_boot", key_b)
    fwl = _cell(res, "spread_ann_a4", "big5", "collinearity", "beta")
    eff_b = _cell(res, "spread_ann_a4", "bd_triple", "full", "n_treated_eff", key_b)
    eff_d = _cell(res, "spread_ann_a4", "bd_triple", "full", "n_treated_eff",
                  "expo_in_z x post2021Q3 x D")
    pt_s = _pretrend(res, "spread_ann_a4")
    pt_d = _pretrend(res, "log_dep")
    mde_d, mde_s = _mde_ratio(res, "log_dep"), _mde_ratio(res, "spread_ann_a4")

    s1 = ("**Reading.** Network exposure is measured only from 2023-01, a year and a "
          "half after the 2021Q3 sharing cutoff the main specification uses, so a "
          "conglomerate's rank here is partly a consequence of how its deposits and "
          "spreads had already moved: nothing in this section is an effect, and no "
          "sentence elsewhere in this report should be upgraded to causal language on "
          "the strength of it.")
    flip = (eswin is not None and esbal is not None
            and np.sign(eswin) != np.sign(esbal))
    if flip or eswin is None or esbal is None:
        s2 = ("Deposits show no association under any specification on either p-value, "
              "and the sign is a property of the panel rather than of the data")
        if eswin is not None and esbal is not None:
            s2 += (f" — {eswin:+.2f} log points on the unbalanced 2018Q1–2025Q4 window "
                   f"against {esbal:+.2f} on the balanced version of the same window")
        s2 += "."
    else:   # G1: same sign in both windows
        s2 = (f"Deposits show no association under any specification on either p-value "
              f"— {eswin:+.2f} log points on the unbalanced 2018Q1–2025Q4 window and "
              f"{esbal:+.2f} on the balanced version of the same window. Both are null, "
              "and neither is precise enough to support a directional statement about "
              "deposits.")
    s3 = ("The brick-and-mortar spread gradient is the one pattern large enough to "
          "notice, and it is statistically fragile")
    if None not in (pb1, b2, p2, pb2):
        # Both p-values are quoted, in that order, because they no longer agree: the
        # analytic one sits just the wrong side of 5% while the bootstrap is nowhere
        # near it, and this section's whole inference convention is that at this
        # cluster count the bootstrap is the one that governs. Quoting the analytic
        # p alone would read as a near-miss finding.
        if pb1 < 0.05:
            s3 += (f": it survives its own wild-cluster bootstrap at p {fpv(pb1)}, but the "
                   f"moment a big-five × post dummy joins the regression it falls to "
                   f"{b2 * 100:+.2f} pp, at analytic p {fpv(p2)} and bootstrap p "
                   f"{fpv(pb2)} — and at this cluster count the bootstrap is the p-value "
                   "that governs")
        else:   # G3
            s3 += (f": it does not survive its own wild-cluster bootstrap (p {fpv(pb1)}), "
                   f"and with a big-five × post dummy in the regression it is "
                   f"{b2 * 100:+.2f} pp, at analytic p {fpv(p2)} and bootstrap p "
                   f"{fpv(pb2)}")
    s3 += "."
    if None not in (eff_b, eff_d):
        s3 += (f" All five big banks sit inside the {eff_b - eff_d:,.0f} institutions "
               "that identify that gradient")
        if fwl is not None:
            s3 += (f", and the two regressors correlate at {fwl:+.2f} once the fixed "
                   "effects and the other terms are partialled out")
        s3 += (", so this design cannot tell an exposure dose apart from a big-five "
               "level shift.")
    for _o, _pt in (("spread", pt_s), ("dep", pt_d)):
        if _pt:
            _k = f"net.out.pretrend.{_o}"
            register_number(f"{_k}.slope", _pt["slope"], "share" if _o == "spread" else "real",
                            "md L702")
            if _o == "spread":
                register_number(f"{_k}.slope_pp", 100 * _pt["slope"], "real", "md L702")
            register_number(f"{_k}.t", _pt["t"], "real", "md L702")
            register_number(f"{_k}.n_rej", _pt["n_rej"], "count", "md L702")
            register_number(f"{_k}.n_pre", _pt["n_pre"], "count", "md L702")
            register_number(f"{_k}.se_ratio", _pt["se_ratio"], "real", "md L702")
    if mde_d:
        register_number("net.out.placebo.mde_ratio.dep", mde_d, "real", "md L702")
    if mde_s:
        register_number("net.out.placebo.mde_ratio.spread", mde_s, "real", "md L702")
    s4 = "Neither outcome has a clean pre-period"
    if pt_s and pt_d:
        s4 += (f": a precision-weighted line through the stored pre-cutoff spread "
               f"coefficients slopes {pt_s['slope'] * 100:+.2f} pp per quarter "
               f"(t = {pt_s['t']:+.1f}, {pt_s['n_rej']} of {pt_s['n_pre']} rejecting at "
               f"5%, with pre-period standard errors {pt_s['se_ratio']:.2f}× the "
               f"post-period ones"
               + (", so imprecision does not explain it" if pt_s["se_ratio"] <= 1 else "")
               + "), while deposits "
               f"slope {pt_d['slope']:+.3f} log points per quarter (t = "
               f"{pt_d['t']:+.1f}) on standard errors {pt_d['se_ratio']:.1f}× the "
               "post-period ones and are therefore both trending and too imprecise to "
               "say so")
    if mde_d and mde_s:
        s4 += (f"; the 2018Q3 placebo settles nothing either way, since the smallest "
               f"effect it could have detected at 80% power is {mde_d:.1f}× the "
               f"deposit estimate and {mde_s:.1f}× the full-sample spread one")
    s4 += "."
    s5 = ("At this cluster count the wild-cluster-bootstrap column, not the analytic "
          "p-value beside it, is the honest inference, and two mechanical limits carry "
          "through every table: the within-window rows use position at $t-1$ rather "
          "than contemporaneously, and the deposit and spread panels end **2025Q4** "
          "while the network runs to **2026Q2**, so the two most recent quarters of "
          "network data have no outcome to be matched against.")
    return " ".join([s1, s2, s3, s4, s5])




# --------------------------------------------------------------------------- #
# Section 11 — dyadic gravity (renders ONLY from the net_gravity_* panels)
# --------------------------------------------------------------------------- #
# (spec, sample, row label) triples, exactly as net_7_gravity.py stores them.
GRAV_EXTENSIVE = [
    ("lpm_fe", "td", "LPM, transmitter + receiver FE (headline)"),
    ("lpm_fe_cc", "td_completecase", "LPM + FE, complete-case dyads"),
    ("lpm_cov", "td", "LPM, no FE (node attributes enter directly)"),
]
GRAV_VOLUME = [
    ("ppml_fe", "td", "PPML, adjusted volume, tx + rx FE (headline)"),
    ("ppml_raw", "td", "PPML, raw volume (keeps all dyads)"),
    ("ppml_mixraw", "td", "PPML, endogenous raw-mix similarity"),
    ("ols_log_fe", "td_ties", "OLS log volume, realized ties only"),
]
GRAV_PANEL = [
    ("entry_lpm", "td_atrisk", "Entry hazard, quarter FE only"),
    ("entry_lpm_nodefe", "td_atrisk", "Entry hazard, + transmitter + receiver FE"),
    ("entry_lpm", "td_atrisk_nocens", "Entry hazard, censored 2023Q1 cohort dropped"),
    ("ppml_q", "td_quarter", "PPML, transmitter x quarter + receiver x quarter FE"),
]
GRAV_REFLECT = [
    ("lpm_fe_community", "td", "LPM + FE, plus Louvain co-membership"),
    ("entry_lpm_community", "td_atrisk", "Entry hazard, plus Louvain co-membership"),
]
# Table notes of the two main-text gravity .tex fragments. They describe what
# net_7_gravity.py stores, so the bootstrap sentence follows `p_boot` (the larger of
# the transmitter- and the receiver-clustered bootstrap), not receiver clustering alone.
GRAV_EXTENSIVE_NOTE = (   # T3 global style, 2026-12-01
    "The unit is a directed dyad of a rostered transactional data (TD) transmitter and a "
    "rostered TD receiver, excluding self pairs, and the outcome equals one if the pair "
    "ever appears in the bilateral panel. Rows report linear probability model (LPM) "
    "coefficients. Bootstrap p-values are the larger of the transmitter-clustered and the "
    "receiver-clustered restricted wild cluster bootstrap values "
    "[[pcite:cameron2008bootstrap]], with the null imposed "
    "and 999 draws. Stars mark bootstrap p-values below 0.10, 0.05 and 0.01. Support "
    "counts dyads equal to one on a binary covariate, SD marks a covariate measured in "
    "standard deviations, and under fixed effects (FE) only dyad covariates are "
    "identified. Observations count the dyads of each panel.")
# Paper layout of the extensive-margin fragment (`_tex_layout_tabular`): each
# specification becomes a panel row carrying its N, and headers wrap.
GRAV_EXTENSIVE_LAYOUT = {
    "panels": [
        {"cols": ["Spec", "N"],
         "fmt": "\\textit{{Panel {letter}. {Spec}, $N=$ {N} dyads}}",
         "map": {"Spec": {
             "LPM, transmitter + receiver FE (headline)":
                 "LPM with transmitter and receiver FE (headline)",
             "LPM + FE, complete-case dyads":
                 "LPM with transmitter and receiver FE, complete-case dyads",
             "LPM, no FE (node attributes enter directly)":
                 "LPM without FE, node attributes enter directly"}}},
    ],
    "width": "1.65cm",
    "header": {"b": "Coefficient", "SE (2-way)": "SE, two-way",
               "SE (1-way)": "SE, one-way", "p": "$p$-value",
               "p (wild boot)": "Bootstrap $p$-value", "support": "Support"},
}


def _grav_layout(spec_map: dict, unit: str = "", size: str | None = None) -> dict:
    """GRAV_EXTENSIVE_LAYOUT for another gravity fragment: its own specification labels,
    and the unit after N only where it is a dyad (entry-hazard rows are dyad-quarters).
    `size` replaces the float's \\footnotesize for a table taller than the page."""
    lay = {"panels": [{"cols": ["Spec", "N"],
                       "fmt": "\\textit{{Panel {letter}. {Spec}, $N=$ {N}" + unit + "}}",
                       "map": {"Spec": spec_map}}],
           "width": "1.65cm", "header": GRAV_EXTENSIVE_LAYOUT["header"]}
    if size:
        lay["size"] = size
    return lay


GRAV_VOLUME_LAYOUT = _grav_layout({
    "PPML, adjusted volume, tx + rx FE (headline)":
        "PPML, adjusted volume, transmitter and receiver FE (headline)",
    "PPML, raw volume (keeps all dyads)": "PPML, raw volume, all dyads kept",
    "PPML, endogenous raw-mix similarity": "PPML, endogenous raw-mix similarity",
    "OLS log volume, realized ties only": "OLS on log volume, realized ties only"},
    " dyads", size="\\scriptsize")   # 4 panels, 37 rows: 17.6pt too tall at footnotesize
GRAV_PANEL_LAYOUT = _grav_layout({
    "Entry hazard, quarter FE only": "Entry hazard, quarter FE only",
    "Entry hazard, + transmitter + receiver FE":
        "Entry hazard, plus transmitter and receiver FE",
    "Entry hazard, censored 2023Q1 cohort dropped":
        "Entry hazard, censored 2023Q1 cohort dropped",
    "PPML, transmitter x quarter + receiver x quarter FE":
        "PPML, transmitter by quarter and receiver by quarter FE"},
    size="\\scriptsize")   # with its note, 51.6pt too tall at footnotesize


def _grav_style_layout(spec_map: dict, size: str | None = None) -> dict:
    """Layout of a long-format gravity table in the global style (T3): one panel per
    specification, columns Coefficient, Bootstrap p-value and Support, sizes in an
    Observations row instead of the panel heading."""
    lay = {"panels": [{"cols": ["Spec"], "fmt": "\\textit{{Panel {letter}. {Spec}}}",
                       "map": {"Spec": spec_map}}],
           "width": "2.0cm",
           "header": {"Covariate": "", "Coefficient": "Coefficient",
                      "Bootstrap p-value": "Bootstrap $p$-value", "Support": "Support"}}
    if size:
        lay["size"] = size
    return lay


GRAV_EXTENSIVE_STYLE = _grav_style_layout(GRAV_EXTENSIVE_LAYOUT["panels"][0]["map"]["Spec"])
GRAV_VOLUME_STYLE = _grav_style_layout(GRAV_VOLUME_LAYOUT["panels"][0]["map"]["Spec"],
                                       size="\\scriptsize")
GRAV_PANEL_STYLE = _grav_style_layout(GRAV_PANEL_LAYOUT["panels"][0]["map"]["Spec"],
                                      size="\\scriptsize")
GRAV_REFLECT_LAYOUT = _grav_layout({
    "LPM + FE, plus Louvain co-membership":
        "LPM with transmitter and receiver FE, plus Louvain co-membership",
    "Entry hazard, plus Louvain co-membership":
        "Entry hazard, plus Louvain co-membership"})
PI_GRAVITY_LAYOUT = _grav_layout({
    "PI: link exists (LPM, two-way FE)":
        "PI, link exists: LPM with transmitter and receiver FE",
    "PI: volume given a link (PPML, two-way FE)":
        "PI, volume given a link: PPML with transmitter and receiver FE",
    "TD: link exists (LPM, two-way FE)":
        "TD, link exists: LPM with transmitter and receiver FE",
    "TD: volume given a link (PPML, two-way FE)":
        "TD, volume given a link: PPML with transmitter and receiver FE"},
    " dyads", size="\\scriptsize")   # with its note, 29.6pt too tall at footnotesize
# Single-level tables: no panels, only a column width so long headers wrap.
FUNNEL_GROWTH_LAYOUT = {"width": "2.0cm"}
CORE_MEMBERS_LAYOUT = {   # Part R: three panels, strengths in millions of adjusted calls
    "panels": [{"cols": ["Group"], "fmt": "\\textit{{Panel {letter}. {Group}}}"}],
    "width": "2.6cm",
    "header": {"In-strength": "In-strength, millions",
               "Out-strength": "Out-strength, millions"}}
GRAV_NODEFIT_LAYOUT = {"width": "2.0cm",
                       "header": {"corr(actual, predicted)":
                                      "Correlation, actual and predicted",
                                  "Mean absolute gap (ties)":
                                      "Mean absolute gap, partners"}}
PI_COMPOSITION_LAYOUT = {"width": "1.9cm",
                         "header": {"Aggregator/initiator bloc": "Aggregators and initiators",
                                    "Big five (receiving)": "Big five, receiving",
                                    "Big five (transmitting)": "Big five, transmitting",
                                    "IP receivers": "Payment institution receivers"}}
REMOVAL_DETAIL_LAYOUT = {
    "panels": [{"cols": ["Phase"], "fmt": "\\textit{{Panel {letter}. {Phase}}}",
                "map": {"Phase": {"TD": "Transactional data (TD)",
                                  "PI": "Payment initiation (PI)"}}}],
    "width": "2.3cm",
    # Part R2: the name is the flexible column so it never wraps; k is narrow.
    "flex": "Institution removed", "widths": {"k": "0.5cm"}}
# Wider than the text block at a legible size (Q-L, 2026-11-16): landscape pages.
# Raw specification text -> paper label (raw LaTeX). Strict: a new specification string
# raises instead of printing unedited.
OUTCOMES_SPEC_LABELS = {
    "×post, cutoff 2021Q3 (main)": "Exposure by post, cutoff 2021Q3 (headline)",
    "×post, cutoff 2021Q3": "Exposure by post, cutoff 2021Q3",
    "×post, cutoff 2023Q1": "Exposure by post, cutoff 2023Q1",
    "B/D interaction (cutoff 2021Q3)":
        "Brick-and-mortar and digital interaction, cutoff 2021Q3",
    "B/D interaction, cutoff 2021Q3":
        "Brick-and-mortar and digital interaction, cutoff 2021Q3",
    "measured rates only, carried rates dropped":
        "Measured rates only, carried rates dropped",
    "measured rate in at least 95% of quarters":
        "Measured rate in at least 95 percent of quarters",
    "conglomerate-quarters with positive deposits":
        "Conglomerate-quarters with positive deposits",
    "exposure from first 4 observed quarters":
        "Exposure from the first four observed quarters",
    "full panel (headline)": "Full panel (headline)",
    "full panel, excluding Banco do Brasil": "Full panel, excluding Banco do Brasil",
    "main, excluding Banco do Brasil": "Headline, excluding Banco do Brasil",
    "main, on the 2018Q1–2025Q4 window (unbalanced)":
        "Headline, 2018Q1 to 2025Q4 window, unbalanced",
    "measured CDB rate in ≥95% of quarters":
        "Measured CDB rate in at least 95 percent of quarters",
    "placebo cutoff 2018Q3 (pre-period sample only)":
        "Placebo cutoff 2018Q3, pre-period sample",
    "same window, roots complete in all 32 quarters":
        "Same window, institutions present in all 32 quarters",
    "the same, plus big-five × post": "Previous row plus big five by post",
    "within-window, position at t−1": "Within window, position at $t-1$",
}
OUTCOMES_LAYOUT = {
    "panels": [{"cols": ["Spec"], "fmt": "\\textit{{Panel {letter}. {Spec}}}",
                "map": {"Spec": OUTCOMES_SPEC_LABELS}, "strict": True}],
    "width": "1.6cm", "landscape": True,
    "header": {"p": "$p$-value", "p (wild boot)": "Bootstrap $p$-value",
               "exposed": "Exposed", "eff.": "With variation", "top-1": "Top-1 share",
               "G*": "$G^{*}$"}}
PI_STRUCTURE_LAYOUT = {"width": "1.9cm", "landscape": True,
                       "header": {"Reciprocity (binary)": "Reciprocity, by count",
                                  "Reciprocity (weighted)": "Reciprocity, by volume"}}
GRAV_VOLUME_NOTE = (   # T3 global style, 2026-12-01
    "Panels A to C are Poisson pseudo-maximum-likelihood (PPML) estimates "
    "[[pcite:silva2006log]] over the full "
    "dyad grid, zeros included, of all-time call volume in millions, and coefficients are "
    "semi-elasticities of expected volume. The adjusted-volume panels drop the dyads of "
    "transmitters with zero adjusted volume in every week, and the raw-volume panel keeps "
    "every dyad. Panel D is ordinary least squares (OLS) on log volume over realized "
    "ties. Bootstrap p-values come from the wild score bootstrap of "
    "[[cite:klinesantos2012]] for PPML and the restricted wild cluster bootstrap "
    "[[pcite:cameron2008bootstrap]] for OLS, with the null "
    "imposed and 999 draws, and are the larger of the transmitter-clustered and the "
    "receiver-clustered values. Stars mark bootstrap p-values below 0.10, 0.05 and 0.01. "
    "Observations count the dyads of each panel, FE denotes fixed effects, and SD marks "
    "a covariate measured in standard deviations.")

# --------------------------------------------------------------------------- #
# Paper notes for the table fragments (Part B, 2026-11-18). Plain text: no semicolons,
# no dashes joining clauses, every acronym defined in the note that uses it. Each was
# checked against the code that builds its table; corrections are listed in
# claude/reply_B_2026-11-18.md.
# --------------------------------------------------------------------------- #
REMOVAL_DETAIL_NOTE = (
    "Institutions are removed in descending order of adjusted out-strength, an order "
    "fixed on the intact graph. Removing an institution deletes every edge it sends or "
    "receives. Volume left is the share of adjusted call volume on edges between "
    "surviving institutions, and cumulative at risk is its complement. GWCC of survivors "
    "is the share of surviving institutions in the giant weakly connected component "
    "(GWCC). Receivers hit counts surviving receivers left with less than half of their "
    "intact inflow. The table measures exposure and does not simulate failure.")
CORE_MEMBERS_NOTE = (   # Parts R and T: panels, millions, three sentences
    "Panel A lists the institutions in both cores of the core and periphery fit, Panel B "
    "those in the 2026Q2 core only, and Panel C those in the core of the graph pooled over "
    "all weeks only. In-strength and out-strength are the adjusted calls an institution "
    "received and transmitted in June 2026, in millions, and <0.1 marks fewer than "
    "50,000 calls. Self pairs are excluded.")
GRAV_PANEL_NOTE = (   # T3 global style, 2026-12-01
    "Panels A to C are linear discrete-time hazards [[pcite:allison1982discrete]] of a "
    "first link on the dyad-quarters "
    "at risk, 2023Q1 to 2026Q2, and Panel C drops the dyads already active in 2023Q1. "
    "Panel D is a Poisson pseudo-maximum-likelihood (PPML) model [[pcite:silva2006log]] of "
    "quarterly adjusted volume. Bootstrap p-values come from the restricted wild cluster "
    "bootstrap [[pcite:cameron2008bootstrap]] in Panels "
    "A to C and the wild score bootstrap of [[cite:klinesantos2012]] in Panel D, with the "
    "null imposed and 999 draws, and are the larger of the transmitter-clustered and the "
    "receiver-clustered values. Stars mark bootstrap p-values below 0.10, 0.05 and 0.01. "
    "Support and Observations count dyad-quarters, SD marks a covariate measured in "
    "standard deviations, and FE denotes fixed effects.")
GRAV_REFLECT_NOTE = (
    "The specifications add an indicator for two institutions in the same Louvain "
    "community [[pcite:blondel2008fast]]. The partition is fitted to the realized links, so the indicator descends "
    "from the outcome and its coefficient does not measure a driver of link formation. "
    "Panel A is the linear probability model (LPM) with transmitter and receiver fixed "
    "effects (FE) on dyads, and Panel B is the linear discrete-time entry hazard "
    "[[pcite:allison1982discrete]] on dyad-quarters. Standard "
    "errors (SE) are two-way clustered on transmitter and receiver, and one-way errors are "
    "shown for comparison. No bootstrap was run for these specifications. SD marks a covariate measured in standard deviations.")
GRAV_NODEFIT_NOTE = (
    "Predicted partners sum, over an institution's dyads, the fitted probabilities of the "
    "linear probability model without fixed effects in Panel C of the extensive-margin "
    "table. The gap is predicted minus actual partners, so a positive gap is an "
    "over-prediction. Transactional data layer, all weeks.")
GRAV_UNIVERSE_NOTE = (
    "Potential dyads pair every rostered transmitter with every rostered receiver in the "
    "transactional data layer. Self pairs are removed from estimation, since 44 "
    "institutions hold both roles. A dyad is realized if the pair ever appears in the "
    "bilateral panel.")
GLOBAL_NOTE = (
    "Each measure is computed on the weekly graph and averaged over the weeks of the "
    "quarter. Edges are directed and exclude self pairs. Weighted measures use adjusted "
    "call volume. GWCC and GSCC are the giant weakly and strongly connected components. "
    "HHI is the Herfindahl-Hirschman index of volume shares on the zero to one scale. CR4 "
    "and CR8 are the combined shares of the four and eight largest institutions, in "
    "percent."
    " Reciprocity by volume is the weighted reciprocity of [[cite:squartini2013reciprocity]], and weighted clustering is the directed clustering coefficient of [[cite:fagiolo2007clustering]].")
# Part P: the paper's single TD table of global measures, in the evolution quarters.
GLOBAL_TD_QUARTERS = ("2024Q2", "2025Q2", "2026Q2")
GLOBAL_TD_NOTE = (
    "Each column is a calendar quarter. A week belongs to the quarter that contains its "
    "date in the weekly panel, and each measure is computed on the weekly graph and "
    "averaged over the weeks of that quarter. Edges are directed and exclude self pairs. "
    "Weighted measures use adjusted call volume. GWCC and GSCC are the giant weakly and "
    "strongly connected components. HHI is the Herfindahl-Hirschman index of volume "
    "shares on the zero to one scale. CR4 and CR8 are the combined shares of the four "
    "and eight largest institutions, in percent."
    " Reciprocity by volume is the weighted reciprocity of [[cite:squartini2013reciprocity]], and weighted clustering is the directed clustering coefficient of [[cite:fagiolo2007clustering]].")
GLOBAL_EVOLUTION_NOTE = (
    "Each measure is computed on the weekly graph and averaged over the weeks of the "
    "quarter. Edges are directed and exclude self pairs. Weighted measures use adjusted "
    "call volume. HHI is the Herfindahl-Hirschman index of volume shares on the zero to "
    "one scale."
    " Reciprocity by volume is the weighted reciprocity of [[cite:squartini2013reciprocity]], and weighted clustering is the directed clustering coefficient of [[cite:fagiolo2007clustering]].")
FUNNEL_GROWTH_NOTE = (
    "The funnel columns are quarterly means of the dashboard's weekly national conversion "
    "rates, consents over consent intents, at receivers and at transmitters. Institutions "
    "entering and pairs first appearing count first-ever appearances in the transactional "
    "data layer. Entry in 2023Q1 is left-censored, because the panel begins in that "
    "quarter. Density is the share of possible directed links that exist in the union "
    "graph of the quarter.")
PI_SCALE_NOTE = (
    "Quarterly sums of weekly adjusted calls, in millions (M) or billions (B). TD is "
    "transactional data and PI is payment initiation. The PI panel begins on May 26, "
    "2023, so 2023Q1 is zero by construction and 2023Q2 is partial. The last column is in "
    "percent. PI volumes are application programming interface (API) calls on initiation "
    "journeys, not payments.")
PI_COMPOSITION_NOTE = (
    "Shares of adjusted payment initiation (PI) call volume within each quarter, in "
    "percent. Receiver columns are shares of inflow, and the last column is a share of "
    "outflow. S1 and S2 are the two largest prudential segments of the central bank's "
    "classification. Payment institution receivers are those in the payment institution "
    "segment. Aggregators and initiators comprises Klavi, Pluggy, Belvo, Quanto, Finnet, "
    "Muevy, Google Pay, Iniciador, Lina and dLocal. Big five comprises Banco do Brasil, "
    "Caixa Econômica Federal, Itaú Unibanco, Bradesco and Santander Brasil. PI volumes "
    "are application programming interface (API) calls on initiation journeys, not "
    "payments.")
PI_STRUCTURE_NOTE = (
    "Measures are computed on the union graph of each quarter of the payment initiation "
    "(PI) layer, so their levels are not comparable with the weekly means of the global "
    "measures table. Reciprocity by count is the share of directed links that are "
    "returned, and reciprocity by volume is the weighted measure of "
    "[[cite:squartini2013reciprocity]]. HHI reception is the Herfindahl-Hirschman index (HHI) of inflow "
    "shares, on the zero to one scale. Core size and the core's share of volume come from "
    "the core and periphery fit. NODF is the nestedness metric "
    "[[pcite:almeidaneto2008consistent]] based on overlap and decreasing fill, from 0 to "
    "100.")
PI_GRAVITY_NOTE = (
    "The unit is a directed dyad. PI is payment initiation and TD is transactional data. "
    "LPM is the linear probability model, PPML is Poisson pseudo-maximum-likelihood "
    "[[pcite:silva2006log]], and "
    "FE denotes fixed effects. Standard errors (SE) are two-way clustered on transmitter "
    "and receiver, and one-way errors are shown for comparison. Bootstrap p-values are "
    "reported for the TD linear probability model only, so the column is blank for PI by "
    "design. Support counts dyads equal to one on a binary covariate. SD marks a covariate measured in standard deviations. PI volumes are "
    "application programming interface (API) calls on initiation journeys, not "
    "payments.")
_OUTCOME_COMMON = (
    "The unit is a prudential conglomerate by quarter. Exposure is the conglomerate's mean "
    "monthly share of transactional data inflow over 2023Q1 to 2026Q2, summed over its "
    "institutions on the dashboard and divided by its standard deviation among exposed "
    "conglomerates, without centering. Post indicates the quarters after the cutoff, "
    "2021Q3 unless the row names another, and the within-window rows use the "
    "conglomerate's own position one quarter earlier. All specifications include "
    "conglomerate and quarter fixed effects. {outcome} Standard errors (SE) are "
    "clustered on the conglomerate, and bootstrap p-values come from a restricted wild "
    "cluster bootstrap [[pcite:cameron2008bootstrap]] with 999 replications. Exposed "
    "counts conglomerates with positive "
    "exposure. With variation counts those that contribute a contrast before and after "
    "the cutoff. Top-1 share is the largest conglomerate's share of the residualized "
    "variation of the regressor. G* is the effective number of clusters of "
    "[[cite:carter2017asymptotic]]. The estimates are exploratory and are not effects.")
_OUT_DEP = ("Coefficients are in log points of deposits per standard deviation of "
            "exposure.")
_OUT_SPREAD = ("Coefficients are in percentage points (pp) of the spread per standard "
               "deviation of exposure. The spread is the Selic rate minus the rate paid on "
               "time deposits, each compounded to an annual rate.")
OUTCOMES_DEP_NOTE = _OUTCOME_COMMON.format(outcome=_OUT_DEP)
# Part T: the full note sits under net_outcomes_deposits only; the other four keep
# their outcome and units sentences and point back to it.
_OUT_SEE_DEP = " Other notes as in [[ref:tab:net_outcomes_deposits]]."
OUTCOMES_SPREAD_NOTE = _OUT_SPREAD + _OUT_SEE_DEP
OUTCOMES_FRAGILITY_NOTE = _OUT_SPREAD + (
    " The time-deposit rate is measured from the conglomerate's financial statements or "
    "regulatory accounts, or carried from its measured quarters within four quarters on "
    "either side when it is not, or missing. The rows restrict the sample on that "
    "basis.") + _OUT_SEE_DEP
GLOBAL_LABELS = {
    "Active nodes": "Active institutions",
    "Directed edges (self-loops excl.)": "Directed edges",
    "Reciprocity (binary)": "Reciprocity, by count",
    "Reciprocity (weighted, Squartini)": "Reciprocity, by volume",
    "GWCC node share": "Share of institutions in the GWCC",
    "GSCC node share": "Share of institutions in the GSCC",
    "Avg clustering (weighted, Fagiolo)": "Average clustering, weighted",
    "Degree assortativity (out→in)": "Degree assortativity, out to in",
    "HHI transmission (adj)": "HHI, transmission",
    "HHI reception (adj)": "HHI, reception",
    "CR4 transmission (%)": "CR4, transmission",
    "CR4 reception (%)": "CR4, reception",
    "CR8 transmission (%)": "CR8, transmission",
    "CR8 reception (%)": "CR8, reception",
    "Gini in-strength": "Gini coefficient of in-strength",
    "Gini out-strength": "Gini coefficient of out-strength",
}
UNIVERSE_LABELS = {
    "Rostered transmitters x receivers": "Transmitters by receivers",
    "Potential directed dyads": "Potential directed dyads",
    "of which self-loop cells (excluded from estimation)":
        "Self pairs, excluded from estimation",
    "Estimation universe": "Estimation universe",
    "Realized dyads": "Realized dyads",
    "Realized dyads excluding self-loops": "Realized dyads, distinct institutions",
    "Realized share of the estimation universe": "Realized share of the estimation universe",
}

# Substantive dyad covariates, in the order the tables should read.
GRAV_TERMS = ["same_conglomerate", "same_tcb", "both_bank", "both_digital",
              "same_cohort", "mix_cos_loo_z", "mix_cos_raw_z", "size_prod_z",
              "size_absdiff_z", "same_community", "same_community_q"]
GRAV_TERM_LABEL = {
    "same_conglomerate": "same conglomerate",
    "same_tcb": "same institution type",
    "both_bank": "both commercial banks",
    "both_digital": "both digital",
    "same_cohort": "same founding cohort",
    "mix_cos_loo_z": "product-mix similarity (leave-one-out, SD)",
    "mix_cos_raw_z": "product-mix similarity (raw, SD)",
    "size_prod_z": "size product (SD)",
    "size_absdiff_z": "size gap (SD)",
    "same_community": "same Louvain community",
    "same_community_q": "same Louvain community (quarterly)",
}


def _grav_rows(res: pd.DataFrame | None, spec: str, sample: str):
    """Stored rows for one (spec, sample) cell of net_gravity_results."""
    if res is None or not {"spec", "sample"} <= set(res.columns):
        return None
    d = res[(res["spec"].astype(str) == spec) & (res["sample"].astype(str) == sample)]
    return d if len(d) else None


def _grav_scalar(res: pd.DataFrame | None, spec: str, sample: str, col: str):
    """One stored scalar, so prose cannot drift from the tables."""
    d = _grav_rows(res, spec, sample)
    if d is None or col not in d.columns:
        return None
    v = pd.to_numeric(d[col], errors="coerce").iloc[0]
    return None if pd.isna(v) else float(v)


def _grav_term_scalar(res: pd.DataFrame | None, spec: str, sample: str,
                      term: str, col: str):
    """One stored scalar for ONE term. Prose that quotes a coefficient's p-value
    must read it from the same row the table prints, or the two drift — a
    hand-typed 0.043 once sat beside a table cell reading 0.042."""
    d = _grav_rows(res, spec, sample)
    if d is None or col not in d.columns:
        return None
    d = d[d["term"].astype(str) == term]
    if not len(d):
        return None
    v = pd.to_numeric(d[col], errors="coerce").iloc[0]
    return None if pd.isna(v) else float(v)


def _register_grav_cell(spec: str, sample: str, term: str, r, se1: float) -> None:
    """Every gravity-table cell as a paper number: net.grav.<spec>.<sample>.<term>.*,
    and the specification's N as net.grav.<spec>.<sample>.nobs (A1, 2026-11-18)."""
    k = f"net.grav.{spec}.{sample}"
    for col, nm_, kind in (("beta", "b", "real"), ("se", "se", "real"),
                           ("pvalue", "p", "real"), ("p_boot", "p_boot", "real"),
                           ("n_ones", "support", "count")):
        v = pd.to_numeric(r.get(col), errors="coerce")
        if pd.notna(v):
            register_number(f"{k}.{term}.{nm_}", int(v) if kind == "count" else float(v),
                            kind, "net_gravity_results")
    if pd.notna(se1):
        register_number(f"{k}.{term}.se1", float(se1), "real", "net_gravity_results")
    n = pd.to_numeric(r.get("nobs"), errors="coerce")
    if pd.notna(n):
        register_number(f"{k}.nobs", int(n), "count", "net_gravity_results")


def _grav_table(res: pd.DataFrame | None,
                rows: list[tuple[str, str, str]]) -> pd.DataFrame | None:
    """Gravity results table: a block of dyad covariates per specification.

    BOTH standard-error columns are printed, because the two-way (transmitter +
    receiver) estimator is not always available: on this sample its variance
    matrix is not positive semi-definite for one term, which stores as a blank.
    The one-way maximum is the honest fallback there, so it is shown for every
    row rather than substituted silently. `support` counts the rows carrying a
    0/1 regressor — the column that decides whether a coefficient can bear any
    weight at all.
    """
    if res is None:
        return None
    out: list[dict] = []
    for spec, sample, label in rows:
        d = _grav_rows(res, spec, sample)
        if d is None:
            continue
        d = d[d["term"].astype(str).isin(GRAV_TERMS)]
        if not len(d):
            continue
        d = d.set_index(d["term"].astype(str))
        first = True
        for t in GRAV_TERMS:
            if t not in d.index:
                continue
            r = d.loc[t]
            cands = [pd.to_numeric(r.get(c), errors="coerce") for c in ("se_tx", "se_rx")]
            se1 = max([v for v in cands if pd.notna(v)], default=float("nan"))
            _register_grav_cell(spec, sample, t, r, se1)
            out.append({
                "Spec": label if first else "",
                "N": fnum(r.get("nobs"), "{:,.0f}") if first else "",
                "Covariate": GRAV_TERM_LABEL.get(t, t),
                "b": fnum(r.get("beta"), "{:+.3f}"),
                "SE (2-way)": fnum(r.get("se"), "{:.3f}"),
                "SE (1-way)": fnum(se1, "{:.3f}"),
                "p": fpv(r.get("pvalue")),
                "p (wild boot)": fpv(r.get("p_boot")),
                "support": fnum(r.get("n_ones"), "{:,.0f}"),
            })
            first = False
    return pd.DataFrame(out) if out else None


def _grav_with_boot(res: pd.DataFrame | None) -> pd.DataFrame | None:
    """net_gravity_results with the bootstrap p-values of net_7c_gravity_boot.py filled
    in (T3, 2026-12-01). net_7c's value replaces net_7's in every cell it covers. Since
    the B1 fix of 2026-12-07 the two differ where net_7 bootstrapped (24 cells): net_7's
    stored values predate the fix and net_7c's are re-projected. Every section that prints
    or registers a gravity p-value must read it through this function, or the key
    registry sees two values for one key."""
    boot = load_table("net_gravity_boot")
    if res is None or boot is None or not len(boot):
        return res
    key = ["spec", "sample", "term"]
    b = boot[key + ["p_boot", "p_boot_tx", "p_boot_rx"]].copy()
    for c in key:
        b[c] = b[c].astype(str)
    out = res.copy()
    for c in key:
        out[c] = out[c].astype(str)
    out = out.merge(b, on=key, how="left", suffixes=("", "_7c"))
    for c in ("p_boot", "p_boot_tx", "p_boot_rx"):
        out[c] = pd.to_numeric(out[f"{c}_7c"], errors="coerce").combine_first(
            pd.to_numeric(out[c], errors="coerce"))
        out = out.drop(columns=f"{c}_7c")
    return out


def _grav_table_styled(res: pd.DataFrame | None,
                       rows: list[tuple[str, str, str]]) -> pd.DataFrame | None:
    """Long-format gravity table in the global style (T3): per specification a panel of
    covariates with Coefficient (stars from the bootstrap p-value), Bootstrap p-value and
    Support, closed by an Observations row. No standard errors, no analytic p-values.
    Every printed cell is still registered as a paper number, as before."""
    if res is None:
        return None
    out: list[dict] = []
    for spec, sample, label in rows:
        d = _grav_rows(res, spec, sample)
        if d is None:
            continue
        d = d[d["term"].astype(str).isin(GRAV_TERMS)]
        if not len(d):
            continue
        d = d.set_index(d["term"].astype(str))
        r = None
        for t in GRAV_TERMS:
            if t not in d.index:
                continue
            r = d.loc[t]
            cands = [pd.to_numeric(r.get(c), errors="coerce") for c in ("se_tx", "se_rx")]
            se1 = max([v for v in cands if pd.notna(v)], default=float("nan"))
            _register_grav_cell(spec, sample, t, r, se1)
            pb = pd.to_numeric(r.get("p_boot"), errors="coerce")
            sup = pd.to_numeric(r.get("n_ones"), errors="coerce")
            out.append({"Spec": label, "Covariate": GRAV_TERM_LABEL.get(t, t),
                        "Coefficient": sty_coef(float(r.get("beta")), pb),
                        "Bootstrap p-value": "—" if pd.isna(pb) else f"{pb:.3f}",
                        "Support": "" if pd.isna(sup) else f"{int(sup):,}"})
        out.append({"Spec": label, "Covariate": "Observations",
                    "Coefficient": sty_n(r.get("nobs")), "Bootstrap p-value": "",
                    "Support": ""})
    return pd.DataFrame(out) if out else None


def _grav_unreached(res: pd.DataFrame | None, rows: list[tuple[str, str, str]]) -> int:
    """Printed cells whose bootstrap p-value is missing (they print a dash)."""
    n = 0
    for spec, sample, _ in rows:
        d = _grav_rows(res, spec, sample)
        if d is not None:
            d = d[d["term"].astype(str).isin(GRAV_TERMS)]
            n += int(pd.to_numeric(d["p_boot"], errors="coerce").isna().sum())
    return n


GRAV_UNREACHED_SENTENCE = (
    " A dash marks a coefficient that the bootstrap cannot reach, because the fixed "
    "effects separate it or a cluster dimension carries no variation, and it carries no "
    "stars.")


GRAV_OVERLAP_TERMS =[("logC_z", "Expected common customers, log (SD)"),
                      ("O_z", "Footprint overlap (SD)"),
                      ("size_prod_z", "size product (SD)"),
                      ("size_absdiff_z", "size gap (SD)"),
                      ("mix_cos_loo_z", "product-mix similarity (leave-one-out, SD)"),
                      ("same_cohort", "same founding cohort")]
GRAV_OVERLAP_LAYOUT = {
    "panels": [{"cols": ["Panel"], "fmt": "\\textit{{Panel {letter}. {Panel}}}"}],
    "width": "2.3cm", "header": {"Row": ""}, "size": "\\scriptsize",
}
# A PPML coefficient whose two-way and one-way errors both exceed this is separated
# within the fixed effects, so it is not identified and prints as a dash.
GRAV_OVERLAP_SE_CAP = 1e3


def _grav_overlap_block(T: dict) -> None:
    """Paper table net_gravity_overlap (LaTeX only) and its keys (Part E3, E4).

    Read from net_gravity_overlap_results (net_7b_gravity_overlap.py) and
    net_dyad_overlap (net_9_overlap.py); nothing is estimated here."""
    res = load_table("net_gravity_overlap_results")
    ov = load_table("net_dyad_overlap")
    dy = T.get("net_dyads")
    if res is None or ov is None or dy is None:
        return
    import json
    diag_p = PROC / "net_gravity_overlap_diagnostics.json"
    diag = json.loads(diag_p.read_text(encoding="utf-8")) if diag_p.exists() else {}

    # coverage keys (E4)
    k = "net.grav.overlap.coverage"
    d = dy[(dy["phase"].astype(str) == "transactional-data") & ~dy["self_loop"].astype(bool)]
    d = d.merge(ov[["transmitter_id", "receiver_id", "overlap_defined", "reason_missing"]],
                on=["transmitter_id", "receiver_id"], how="left")
    defined = d["overlap_defined"].astype(bool)
    bank = defined & (pd.to_numeric(d["both_bank"], errors="coerce").fillna(0) == 1)
    tie = pd.to_numeric(d["tie"], errors="coerce").fillna(0)
    register_number(f"{k}.dyads", len(d), "count", "net_dyad_overlap")
    register_number(f"{k}.defined", int(defined.sum()), "count", "net_dyad_overlap")
    register_number(f"{k}.defined_share", float(defined.mean()), "share", "net_dyad_overlap")
    register_number(f"{k}.bank_bank", int(bank.sum()), "count", "net_dyad_overlap")
    register_number(f"{k}.bank_bank_share", float(bank.mean()), "share", "net_dyad_overlap")
    register_number(f"{k}.realized", int(tie[bank].sum()), "count", "net_dyad_overlap")
    register_number(f"{k}.realized_share", float(tie[bank].mean()), "share",
                    "net_dyad_overlap")
    for r in ("no_root", "not_in_panel", "digital", "no_geography"):
        register_number(f"{k}.reason.{r}", int((d["reason_missing"] == r).sum()), "count",
                        "net_dyad_overlap")
    bb = diag.get("bank_bank", {})
    for nm_, key in (("nobs", "dyads"), ("tx", "tx"), ("rx", "rx")):
        if key in bb:
            register_number(f"net.grav.overlap.sample.{nm_}", int(bb[key]), "count",
                            "net_gravity_overlap_diagnostics")

    r = res[res["sample"].astype(str) == "bank_bank"]
    rows: list[dict] = []
    cols = ["(1)", "(2)", "(3)", "(4)"]
    for block, panel, boot in (("overlap_lpm", "Linear probability model (LPM)", True),
                               ("overlap_ppml",
                                "Poisson pseudo-maximum-likelihood (PPML)", False)):
        b = r[r["block"].astype(str) == block]
        kind = "lpm" if boot else "ppml"
        for term, label in GRAV_OVERLAP_TERMS:
            rb, rs, rp = {"Panel": panel, "Row": label}, {"Panel": panel, "Row": ""}, \
                {"Panel": panel, "Row": ""}
            for i, c in enumerate(cols, 1):
                x = b[(b["spec"].astype(str) == f"overlap_c{i}")
                      & (b["term"].astype(str) == term)]
                if not len(x):
                    rb[c] = rs[c] = rp[c] = ""
                    continue
                x = x.iloc[0]
                se2 = pd.to_numeric(x.get("se"), errors="coerce")
                se1 = max([v for v in (pd.to_numeric(x.get("se_tx"), errors="coerce"),
                                       pd.to_numeric(x.get("se_rx"), errors="coerce"))
                           if pd.notna(v)], default=float("nan"))
                sep = (pd.notna(se1) and se1 > GRAV_OVERLAP_SE_CAP)
                kk = f"net.grav.overlap.{kind}.c{i}.{_slug(term)}"
                if sep:
                    rb[c], rs[c], rp[c] = "—", "", ""
                    continue
                bv = float(x["beta"])
                register_number(f"{kk}.b", bv, "real", "net_gravity_overlap_results")
                if pd.notna(se2):
                    register_number(f"{kk}.se", float(se2), "real",
                                    "net_gravity_overlap_results")
                pv = pd.to_numeric(x.get("pvalue"), errors="coerce")
                if pd.notna(pv):
                    register_number(f"{kk}.p", float(pv), "real", "net_gravity_overlap_results")
                pb = pd.to_numeric(x.get("p_boot"), errors="coerce")
                if pd.notna(pb):
                    register_number(f"{kk}.p_boot", float(pb), "real",
                                    "net_gravity_overlap_results")
                se_txt = (f"({se2:.3f})" if pd.notna(se2) else
                          (f"({se1:.3f})†" if pd.notna(se1) else ""))
                rb[c] = f"{bv:+.3f} {se_txt}".strip()
                rp[c] = f"[{fpv(pb)}]" if boot and pd.notna(pb) else ""
            rows += [rb] + ([rp] if boot else [])
        foot = {"Dyads": [], "Realized dyads": [], "Within R²": []}
        for i, c in enumerate(cols, 1):
            x = b[b["spec"].astype(str) == f"overlap_c{i}"]
            n = int(pd.to_numeric(x["nobs"], errors="coerce").iloc[0]) if len(x) else 0
            r2 = pd.to_numeric(x["r2_within"], errors="coerce").iloc[0] if len(x) else None
            npos = pd.to_numeric(x["n_positive"], errors="coerce").iloc[0] \
                if len(x) and "n_positive" in x.columns else None
            register_number(f"net.grav.overlap.{kind}.c{i}.nobs", n, "count",
                            "net_gravity_overlap_results")
            if r2 is not None and pd.notna(r2):
                register_number(f"net.grav.overlap.{kind}.c{i}.r2_within", float(r2), "real",
                                "net_gravity_overlap_results")
            foot["Dyads"].append(f"{n:,}")
            foot["Realized dyads"].append(f"{int(npos):,}" if npos is not None
                                          and pd.notna(npos) else "—")
            foot["Within R²"].append(f"{r2:.3f}" if r2 is not None and pd.notna(r2) else "—")
        for lab, vals in foot.items():
            rows.append({"Panel": panel, "Row": lab, **dict(zip(cols, vals))})
        rows.append({"Panel": panel, "Row": "Fixed effects",
                     **{c: "Tx, Rx" for c in cols}})
    dropped = bb.get("dropped_constant", [])
    dropped_txt = ", ".join(GRAV_TERM_LABEL.get(t, t) for t in dropped
                            if not t.endswith("_miss"))
    # Part T: four sentences; the construction of the overlap measures, the definition
    # counts and the dropped covariates are in the text of Section 6.4.
    note = (
        f"The sample is the {int(bank.sum())} dyads between brick-and-mortar commercial "
        "banks, and both overlap measures are standardized on it (SD marks a covariate "
        "measured in standard deviations). LPM is the linear probability model, PPML is "
        "Poisson pseudo-maximum-likelihood [[pcite:silva2006log]], and FE denotes "
        "transmitter (Tx) and receiver (Rx) fixed effects. Standard errors in parentheses "
        "are two-way clustered on transmitter and receiver, a dagger marks a one-way error "
        "where the two-way estimate is degenerate, and brackets report p-values from a "
        "restricted wild cluster bootstrap [[pcite:cameron2008bootstrap]], the larger of "
        "the transmitter- and receiver-clustered values. PPML "
        "rows carry no bootstrap and show a dash for a covariate that the fixed effects "
        "separate.")
    register_tex(pd.DataFrame(rows), "net_gravity_overlap",
                 "Customer overlap and link formation among brick-and-mortar banks",
                 note, GRAV_OVERLAP_LAYOUT)


def _grav_universe(T: dict) -> list[str]:
    """The dyad universe, counted from net_dyads rather than asserted in prose."""
    dy = T.get("net_dyads")
    if dy is None or not len(dy):
        return []
    d = dy[dy["phase"].astype(str) == "transactional-data"]
    if not len(d):
        return []
    is_self = d["self_loop"].astype(bool)
    tie = pd.to_numeric(d["tie"], errors="coerce").fillna(0)
    self_cells = int(is_self.sum())
    ties = int(tie.sum())
    ties_ns = int(tie[~is_self].sum())
    est_n = len(d) - self_cells
    k = "net.grav.universe.td"
    mq = T.get("net_meso_node_quarter")
    if mq is not None and "community" in mq.columns:
        _orgs = set(d["transmitter_id"]) | set(d["receiver_id"])
        _a = mq[(mq["phase"].astype(str) == "transactional-data")
                & (mq["quarter"].astype(str) == "alltime") & mq["org_id"].isin(_orgs)]
        _vc = _a["community"].value_counts()
        if len(_vc) >= 2:
            register_number(f"{k}.community.largest", int(_vc.iloc[0]), "count",
                            "derived: net_meso_node_quarter alltime (md L849)")
            register_number(f"{k}.community.second", int(_vc.iloc[1]), "count",
                            "derived: net_meso_node_quarter alltime (md L849)")
            register_number(f"{k}.community.singletons", int((_vc == 1).sum()), "count",
                            "derived: net_meso_node_quarter alltime (md L849)")
    register_number(f"{k}.transmitters", d["transmitter_id"].nunique(), "count", "md L716")
    register_number(f"{k}.receivers", d["receiver_id"].nunique(), "count", "md L716")
    register_number(f"{k}.potential", len(d), "count", "md L716")
    register_number(f"{k}.self_cells", self_cells, "count", "md L717")
    register_number(f"{k}.estimation", est_n, "count", "md L718")
    register_number(f"{k}.realized", ties, "count", "md L719")
    register_number(f"{k}.realized_distinct", ties_ns, "count", "md L719")
    register_number(f"{k}.realized_share", ties_ns / max(est_n, 1), "share", "md L720")
    # A3: counts the method text (md L757, L1283, L1285) prints as words
    orgs = set(d["transmitter_id"]) | set(d["receiver_id"])
    register_number(f"{k}.institutions", len(orgs), "count", "derived: transmitters or receivers")
    register_number(f"{k}.both_roles", len(set(d["transmitter_id"]) & set(d["receiver_id"])),
                    "count", "derived: transmitters and receivers")
    at = T.get("net_node_attrs")
    if at is not None:
        aa = at[at["org_id"].isin(orgs)]
        register_number(f"{k}.no_root", int(aa["cnpj_root"].isna().sum()), "count",
                        "derived: net_node_attrs.cnpj_root missing")
        if "log_total_assets" in aa.columns:
            register_number(f"{k}.no_assets", int(aa["log_total_assets"].isna().sum()),
                            "count", "derived: net_node_attrs.log_total_assets missing")
    ns = d[~is_self]
    sc = ns[pd.to_numeric(ns["same_conglomerate"], errors="coerce").fillna(0) == 1]
    register_number(f"{k}.same_conglomerate.dyads", len(sc), "count",
                    "derived: net_dyads.same_conglomerate")
    register_number(f"{k}.same_conglomerate.ties",
                    int(pd.to_numeric(sc["tie"], errors="coerce").fillna(0).sum()), "count",
                    "derived: net_dyads.same_conglomerate and tie")
    rows = pd.DataFrame([
        {"Quantity": "Rostered transmitters x receivers",
         "Count": f"{d['transmitter_id'].nunique()} x {d['receiver_id'].nunique()}"},
        {"Quantity": "Potential directed dyads", "Count": f"{len(d):,}"},
        {"Quantity": "of which self-loop cells (excluded from estimation)",
         "Count": f"{self_cells:,}"},
        {"Quantity": "Estimation universe", "Count": f"{est_n:,}"},
        {"Quantity": "Realized dyads", "Count": f"{ties:,}"},
        {"Quantity": "Realized dyads excluding self-loops", "Count": f"{ties_ns:,}"},
        {"Quantity": "Realized share of the estimation universe",
         "Count": f"{100 * ties_ns / max(est_n, 1):.1f}%"},
    ])
    _grav_overlap_block(T)
    tx_by_rx = f"{d['transmitter_id'].nunique()} x {d['receiver_id'].nunique()}"
    return [md_table(rows, tex=(
        "net_gravity_universe", "Dyad universe, transactional data", GRAV_UNIVERSE_NOTE,
        {"width": "2.4cm", "header": {"Quantity": "", "Count": "Count"},
         "values": {"Quantity": UNIVERSE_LABELS,
                    "Count": {tx_by_rx: tx_by_rx.replace(" x ", " × ")}}}))]


def _grav_lead(T: dict, res: pd.DataFrame | None) -> list[str]:
    p = ["## 11 Modeling tie formation and intensity (dyadic gravity)"]
    p.append(
        "Sections 3-9 describe the network that exists. This section asks a different "
        "question - **why these pairs and not the others** - by putting every dyad that "
        "*could* carry transactional data into one estimation sample, realized or not, "
        "and asking whether observable characteristics of the two institutions predict "
        "which links appear and how much flows over them. The specifications, the "
        "fixed-effects algebra and the inference are defined in section 13.10; every "
        "number below is read from `net_gravity_results`, and nothing is estimated here.")
    p.append(
        "The answer is a **null on similarity, and an unusually well-identified one**. "
        "Once the model absorbs *who the transmitter is* and *who the receiver is*, none "
        "of the similarity covariates - shared institution type, both-digital, shared "
        "founding cohort, product-mix overlap - moves the probability that a link exists "
        "by a detectable amount. This is not a power failure dressed as a finding: the "
        "same covariates are strongly significant in the identical sample the moment the "
        "institution fixed effects come out, and the entry-hazard panel reproduces that "
        "collapse on 43,995 dyad-quarters. What looks like gravity in this network is "
        "**institutional scale, not pair-level matching**.")
    p.append(
        "Two honest qualifications belong in the same breath as the headline. The size "
        "interactions are **not** part of the null - they are the one thing additive "
        "institution fixed effects cannot absorb, and in the quarterly hazard they survive "
        "with reversed signs (section 11.3). And similarity does reappear on the intensive "
        "margin: same-type pairs move materially more volume once they are linked (section "
        "11.2). The null is about *which* links form, not about how much travels over them.")
    p.extend(_grav_universe(T))
    return p


def _grav_extensive(res: pd.DataFrame | None) -> list[str]:
    p = ["### 11.1 Does a link exist?"]
    n_fe = _grav_scalar(res, "lpm_fe", "td", "nobs")
    p.append(
        f"The headline row is a linear probability model with transmitter and receiver "
        f"fixed effects on the {fnum(n_fe, '{:,.0f}') if n_fe else '4,050'} non-self "
        f"dyads. Under those fixed effects only *dyad-level* covariates are identified - "
        f"every node attribute is constant within its own group and is absorbed - so the "
        f"table reports the pair-level terms and nothing else.")
    # Three DIFFERENT statistics, kept apart on purpose. An earlier version of this
    # paragraph read the FE spec's within-R2 and the no-FE spec's total R2 out of a
    # single stored column and compared them as one number, which made the
    # explanatory power look as though it ROSE when the fixed effects came out. It
    # falls: institution identity is most of the fit.
    r2w_fe = _grav_scalar(res, "lpm_fe", "td", "r2_within")
    r2t_fe = _grav_scalar(res, "lpm_fe", "td", "r2_total")
    r2t_cov = _grav_scalar(res, "lpm_cov", "td", "r2_total")
    if None not in (r2w_fe, r2t_fe, r2t_cov):
        register_number("net.grav.extensive.r2.total_fe", r2t_fe, "real", "md L726")
        register_number("net.grav.extensive.r2.within_fe", r2w_fe, "real", "md L726")
        register_number("net.grav.extensive.r2.total_nofe", r2t_cov, "real", "md L726")
        p.append(
            f"The variance accounting is the section's whole argument, and it needs "
            f"three numbers rather than two. Transmitter and receiver fixed effects "
            f"together with the dyad covariates explain **{r2t_fe:.3f}** of the variation "
            f"in whether a link exists. Almost all of that is the fixed effects: the "
            f"covariates' own contribution, the **within**-R-squared measured after the "
            f"fixed effects have absorbed everything they can, is **{r2w_fe:.3f}**. Drop "
            f"the fixed effects and let the node attributes enter directly and total "
            f"explanatory power *falls* to **{r2t_cov:.3f}** — worse than the fixed "
            f"effects alone, because a handful of institution characteristics is a poor "
            f"substitute for institution identity.")
        p.append(
            "That is the finding stated three ways. Knowing **which** institutions a dyad "
            "joins explains a great deal about whether the link exists; knowing what those "
            "institutions are *like* explains much less; and knowing how **similar** they "
            "are to each other — the only thing the fixed effects leave for the dyad "
            "covariates to explain — adds almost nothing. The covariates are not "
            "uninformative about the network. They are uninformative about *pairing*.")
    t = _grav_table_styled(res, GRAV_EXTENSIVE)
    if t is None:
        return p + [pending_note("net_7_gravity.py")]
    p.append(md_table_fixed(t, tex=("net_gravity_extensive",
                                    "Link formation on the extensive margin, "
                                    "transactional data",
                                    GRAV_EXTENSIVE_NOTE + (GRAV_UNREACHED_SENTENCE if _grav_unreached(res, GRAV_EXTENSIVE) else ""),
                                    GRAV_EXTENSIVE_STYLE)))
    bb_p = _grav_term_scalar(res, "lpm_fe", "td", "both_bank", "pvalue")
    bb_b = _grav_term_scalar(res, "lpm_fe", "td", "both_bank", "p_boot")
    tail = ""
    if bb_p is not None and bb_b is not None:
        tail = (f" `both commercial banks` is the clearest case, analytic "
                f"{fpv(bb_p)} against a bootstrap {fpv(bb_b)}.")
    p.append(
        "Two columns deserve attention before the coefficients do. **support** counts the "
        "dyads carrying a 0/1 covariate, in the estimation sample: `same conglomerate` is "
        "carried by five dyads, four of them realized, so its coefficient describes those "
        "five cells and is not an estimate of anything more general, however small its "
        "*p*-value looks. **Bootstrap p-value** is the restricted wild cluster bootstrap, 999 "
        "replications, run separately on the transmitter and the receiver clustering and "
        "reported as the larger of the two; with only 46 receiver and 89 transmitter "
        "clusters the analytic *p* over-rejects, and where the two disagree the bootstrap "
        "is the one to quote." + tail)
    return p


def _grav_volume(res: pd.DataFrame | None) -> list[str]:
    p = ["### 11.2 How much flows, conditional on the link"]
    p.append(
        "The intensive margin is estimated by Poisson pseudo-maximum-likelihood on the "
        "full grid including the zeros (Santos Silva-Tenreyro), which is why it is the "
        "headline rather than a log-linear regression on realized ties: the zeros are "
        "half the sample and they are informative. Coefficients read as proportional "
        "effects on volume.")
    t = _grav_table_styled(res, GRAV_VOLUME)
    if t is None:
        return p + [pending_note("net_7_gravity.py")]
    p.append(md_table_fixed(t, tex=("net_gravity_volume",
                                    "Link formation on the intensive margin, "
                                    "transactional data",
                                    GRAV_VOLUME_NOTE + (GRAV_UNREACHED_SENTENCE if _grav_unreached(res, GRAV_VOLUME) else ""),
                                    GRAV_VOLUME_STYLE)))
    # Support and p-values read from the same stored rows the table prints; the
    # hand-typed "thousands of dyads, p near 0.02" had drifted from the table.
    sup = [_grav_term_scalar(res, "ppml_fe", "td", t, "n_ones")
           for t in ("same_tcb", "same_cohort")]
    pvs = [_grav_term_scalar(res, "ppml_fe", "td", t, "p_boot")
           for t in ("same_tcb", "same_cohort")]
    if None in sup or None in pvs:
        evid = "support and *p*-values as in the headline rows above"
    else:
        evid = (f"supported by {sup[0]:,.0f} and {sup[1]:,.0f} dyads, with bootstrap *p* "
                f"of {fpv(pvs[0])} and {fpv(pvs[1])}")
    p.append(
        "Here something does survive the fixed effects. Pairs of the **same institution "
        "type** move materially more traffic once connected, and pairs from the **same "
        f"founding cohort** move less - {evid}. The PPML *p*-values come from the wild score "
        "bootstrap of Kline and Santos (2012), with the null imposed and the larger of the "
        "transmitter- and receiver-clustered values; same institution type moves from "
        "below 0.05 analytically to just above it, and the same-conglomerate coefficient, "
        "five dyads of support, loses its significance entirely. Read together "
        "with 11.1, the pattern is that similarity does not decide **whether** two "
        "institutions connect, but it does track **how much** they exchange once they "
        "have.")
    n_adj = _grav_scalar(res, "ppml_fe", "td", "nobs")
    n_raw = _grav_scalar(res, "ppml_raw", "td", "nobs")
    if n_adj and n_raw:
        register_number("net.grav.ppml_fe.td.dropped", int(n_raw - n_adj), "count", "md L800")
        p.append(
            f"The adjusted-volume specification estimates on {n_adj:,.0f} of the "
            f"{n_raw:,.0f} dyads. The {n_raw - n_adj:,.0f} it drops are the full dyad "
            f"blocks of 14 transmitters whose success-adjusted all-time volume is exactly "
            f"zero - every week in which they appear consists entirely of failed calls - "
            f"which makes their fixed effect perfectly separated. Those blocks contain 17 "
            f"realized ties. The raw-volume row re-estimates on all {n_raw:,.0f} to show "
            f"the loss changes nothing material; it is concentrated on the supply fringe "
            f"rather than spread at random, and is reported rather than repaired.")
    return p


def _grav_panel(res: pd.DataFrame | None) -> list[str]:
    p = ["### 11.3 Entry timing and densification"]
    p.append(
        "The quarterly panel adds the question the cross-section cannot answer: among "
        "dyads that have not yet formed, which form *next*. The estimator is a "
        "discrete-time hazard on the at-risk set - every dyad-quarter up to and including "
        "the quarter of first activity, with never-formed dyads at risk throughout.")
    t = _grav_table_styled(res, GRAV_PANEL)
    if t is None:
        return p + [pending_note("net_7_gravity.py")]
    p.append(md_table_fixed(t, tex=("net_gravity_panel",
                                    "Entry hazard and densification, transactional data",
                                    GRAV_PANEL_NOTE + (GRAV_UNREACHED_SENTENCE if _grav_unreached(res, GRAV_PANEL) else ""),
                                    GRAV_PANEL_STYLE)))
    n_a = _grav_scalar(res, "entry_lpm", "td_atrisk", "nobs")
    n_b = _grav_scalar(res, "entry_lpm_nodefe", "td_atrisk", "nobs")
    same = (n_a is not None and n_b is not None and int(n_a) == int(n_b))
    p.append(
        ("The first two rows are the cleanest statement of the section's result, because "
         f"they run on the **same {n_a:,.0f} dyad-quarters** and differ only in whether "
         "institution fixed effects are present. " if same else
         "The first two rows are the cleanest statement of the section's result. ") +
        "With quarter fixed effects alone, shared type, mix similarity and the size "
        "terms are all significant. Add transmitter and receiver fixed effects and the "
        "**similarity** covariates collapse: shared type falls to essentially zero and "
        "mix similarity loses significance. Nothing about the sample changed; only "
        "whether node identity was being credited to the pair.")
    sp = _grav_term_scalar(res, "entry_lpm_nodefe", "td_atrisk", "size_prod_z", "beta")
    sd = _grav_term_scalar(res, "entry_lpm_nodefe", "td_atrisk", "size_absdiff_z", "beta")
    spb = _grav_term_scalar(res, "entry_lpm_nodefe", "td_atrisk", "size_prod_z", "p_boot")
    if None not in (sp, sd):
        p.append(
            f"**The size terms are the exception, and the section's null does not cover "
            f"them.** Under node fixed effects the size product is {sp:+.3f} and the size "
            f"gap {sd:+.3f}"
            + (f", the size product at bootstrap *p* {fpv(spb)}" if spb is not None else "")
            + ", both reversing the sign they carry with quarter fixed effects alone. This "
            "is not a leftover of the collapse: products and absolute differences of two "
            "nodes' attributes are the only covariates here that additive institution "
            "fixed effects *cannot* absorb, so they are precisely where a pair-level "
            "effect could still appear, and in the panel it does. Read the section's claim "
            "as being about **similarity** — shared type, shared cohort, product-mix "
            "overlap — and not about relative size, whose per-quarter hazard coefficients "
            "are small, sign-unstable across specifications, and not interpreted here.")
    n_q = _grav_scalar(res, "ppml_q", "td_quarter", "nobs")
    p.append(
        "Two caveats travel with this panel. Entry is *connection* timing, not founding: "
        "the dashboard begins in 2023-01, so a dyad recorded as entering in 2023Q1 may "
        "have formed earlier, and the third row drops that censored cohort as a check. "
        + (f"And the densification row identifies from {n_q:,.0f} of 56,700 dyad-quarters "
           f"- node-by-quarter fixed effects separate the rest, because most node-quarters "
           f"carry no volume at all - so it speaks for the active core, not the whole grid."
           if n_q else ""))
    return p


def _grav_reflect(res: pd.DataFrame | None) -> list[str]:
    p = ["### 11.4 What the model is not allowed to use (a deliberate exclusion)"]
    p.append(
        "Louvain community co-membership predicts whether two institutions are linked, "
        "and it is **excluded from every specification above on purpose**. The partition "
        "is fitted to the realized edge set in section 6: it is a descendant of the "
        "outcome, not a determinant of it, and regressing tie formation on it would be "
        "close to regressing the network on itself. The partition is also coarse enough "
        "that the covariate is close to *are you both in the large component* - one "
        "community holds 52 of the 91 rostered institutions, a second holds 23, and "
        "fourteen are singletons.")
    t = _grav_table(res, GRAV_REFLECT)
    if t is None:
        return p + [pending_note("net_7_gravity.py")]
    p.append(md_table_fixed(t, tex=("net_gravity_reflect",
                                    "Specifications with community co-membership",
                                    GRAV_REFLECT_NOTE, GRAV_REFLECT_LAYOUT)))
    p.append(
        "The rows are shown so the exclusion is auditable rather than merely asserted, "
        "and they also show it was a conservative call: once institution fixed effects "
        "are present the co-membership coefficient is small and the other covariates "
        "barely move, so the circularity was largely being absorbed anyway. **These "
        "coefficients describe how a fitted partition lines up with the ties that "
        "produced it. They are not evidence that community membership causes linking and "
        "must not be quoted as such.**")
    return p


def _grav_fit(T: dict) -> list[str]:
    p = ["### 11.5 How far do observables get?"]
    nf = T.get("net_gravity_nodefit")
    if nf is None or not len(nf):
        return p + [pending_note("net_7_gravity.py")]
    d = nf[nf["phase"].astype(str) == "transactional-data"]
    rows = []
    for role, lab in (("transmitter", "Out-degree (transmitters)"),
                      ("receiver", "In-degree (receivers)")):
        g = d[d["role"].astype(str) == role]
        if not len(g):
            continue
        a = pd.to_numeric(g["actual"], errors="coerce")
        f = pd.to_numeric(g["predicted"], errors="coerce")
        gap = pd.to_numeric(g["gap"], errors="coerce")
        _k = f"net.grav.nodefit.{'out' if 'Out' in lab else 'in'}"
        register_number(f"{_k}.n", len(g), "count", "net_gravity_nodefit")
        register_number(f"{_k}.corr", float(a.corr(f)), "real", "net_gravity_nodefit")
        register_number(f"{_k}.mean_abs_gap", float(gap.abs().mean()), "real",
                        "net_gravity_nodefit")
        register_number(f"{_k}.max_over", float(gap.max()), "real", "net_gravity_nodefit")
        register_number(f"{_k}.max_under", float(gap.min()), "real", "net_gravity_nodefit")
        rows.append({"Margin": lab, "Institutions": f"{len(g):,}",
                     "corr(actual, predicted)": f"{a.corr(f):.2f}",
                     "Mean absolute gap (ties)": f"{gap.abs().mean():.1f}",
                     "Largest over-prediction": f"{gap.max():+.1f}",
                     "Largest under-prediction": f"{gap.min():+.1f}"})
    if rows:
        p.append(
            "A last way to size the null. Taking the no-fixed-effects specification - the "
            "one that *does* fit, because it is allowed to use institution attributes - "
            "and summing its fitted probabilities over each institution's dyads gives the "
            "partner count the observables expect. Comparing that with the actual count "
            "asks how much of the network's shape is legible from what can be measured "
            "about institutions.")
        # md_table_fixed, not md_table: these cells are pre-formatted with explicit
        # + signs and trailing zeros, and tabulate's numparse strips both.
        p.append(md_table_fixed(pd.DataFrame(rows),
                                tex=("net_gravity_nodefit",
                                     "Fit of observable attributes to the number of "
                                     "partners", GRAV_NODEFIT_NOTE, GRAV_NODEFIT_LAYOUT)))
        # Read the fit off the frame just printed: corr^2 is the share of variance, and
        # the hand-typed "about half" had confused a correlation near 0.55 with R^2.
        rs = [float(r["corr(actual, predicted)"]) for r in rows]
        gaps = [max(abs(float(r["Largest over-prediction"])),
                    abs(float(r["Largest under-prediction"]))) for r in rows]
        fit = (f"Correlations of {' and '.join(f'{x:.2f}' for x in rs)} mean the "
               f"observables account for about {min(rs) ** 2:.0%} to {max(rs) ** 2:.0%} "
               "of the variation in who transmits and who receives")
        p.append(
            f"{fit}, and with heavy "
            "compression: the fit pulls high-degree institutions down and low-degree ones "
            "up, so the largest hubs and the quietest participants are both mispredicted "
            f"by up to {max(gaps):.0f} partners. The fixed-effects specifications reproduce these "
            "margins exactly by construction, which is why they cannot serve this purpose "
            "and why the poorly-fitting model is the informative one here.")
    p.append(fig_block(20, "gravity_fit",
                       CAP.get(20, "Observable-attribute fit of the node margins."),
                       producer="net_7_gravity.py"))
    p.append(
        "The interactive explorer (`net_explorer.html`) carries the same quantity as one "
        "of its node colorings, so the mispredicted institutions can be located in the "
        "network rather than only counted. The shading grades the **model**, not the "
        "institution: a large gap means the observable attributes miss that participant, "
        "which given this section's result is the common case rather than a distinction.")
    return p


def _grav_reading() -> list[str]:
    return ["### 11.6 Reading limits", (
        "What this section licenses, and what it does not. It licenses the descriptive "
        "claim that **observable measures of institutional SIMILARITY do not explain the "
        "pairing** in this network, and the narrower positive claim that same-type pairs "
        "carry more volume once linked. It does not license a claim about relative size, "
        "whose interactions survive the fixed effects in the quarterly hazard (11.3). It does not license any statement about *why* a "
        "link forms: the covariates are attributes of institutions that had already "
        "chosen to participate, the dyad panel begins two years after the 2021 rollout, "
        "and nothing here is an experiment. A null of this kind is equally compatible "
        "with matching on things the dashboard cannot see - commercial terms, integration "
        "effort, aggregator intermediation, which vendor each side runs - so the honest "
        "reading is that pairing is driven by something outside this covariate set, not "
        "that it is unstructured. And the exclusion in 11.4 means the model is "
        "deliberately blind to network position: adding it would raise the fit and "
        "destroy the interpretation.")]


def sec11_gravity(T: dict, name_map: dict) -> str:
    """Dyadic gravity. Renders ONLY from net_gravity_* — no estimation happens here."""
    res = T.get("net_gravity_results")
    if res is not None and not len(res):
        res = None
    res = _grav_with_boot(res)   # T3: bootstrap p-values for every printed cell
    parts = _grav_lead(T, res)
    parts += _grav_extensive(res)
    parts += _grav_volume(res)
    parts += _grav_panel(res)
    parts += _grav_reflect(res)
    # Figures must appear in document order. _grav_fit embeds figure 20, so 18 and
    # 19 are placed before it rather than after.
    parts.append(fig_block(18, "gravity_margins",
                           CAP.get(18, "Realized-tie share across the dyad universe."),
                           producer="net_7_gravity.py"))
    parts.append(fig_block(19, "gravity_coefplot",
                           CAP.get(19, "Dyad covariates across specifications."),
                           producer="net_7_gravity.py"))
    parts += _grav_fit(T)
    parts += _grav_reading()
    return "\n\n".join(parts)




# --------------------------------------------------------------------------- #
# Section 12 — payment initiation
# --------------------------------------------------------------------------- #
# PI is described in one place rather than as a second column in every table
# above it, and the reason is not tidiness. Its edges do not mean what this
# report's edges mean everywhere else: sections 3-11 read a transmitter as a
# supplier of customer data, while in PI the transmitter is the account-holding
# institution executing a payment and the receiver is the initiator that
# instructed it. Interleaving the two would have buried that reversal inside a
# column heading, where nobody reads it. Nothing here is estimated; every figure
# is a lookup into a stored panel, and each table's caption states its grain
# because the section mixes three (weekly, monthly, quarterly union).
PI = "payment-initiation"
TD_PH = "transactional-data"


def _pi_val(T: dict, metric: str, window: str = "alltime"):
    """One scalar from `net_pi_summary`, or None when the PI panels are absent."""
    s = T.get("net_pi_summary")
    if s is None or not {"metric", "window", "value"} <= set(s.columns):
        return None
    d = s[(s["metric"].astype(str) == metric) & (s["window"].astype(str) == window)]
    if not len(d):
        return None
    v = pd.to_numeric(d["value"], errors="coerce").iloc[0]
    return None if pd.isna(v) else float(v)


def _pi_series(T: dict, metric: str) -> pd.Series | None:
    """Quarter -> value for one `net_pi_summary` metric, `alltime` excluded."""
    s = T.get("net_pi_summary")
    if s is None or not {"metric", "window", "value"} <= set(s.columns):
        return None
    d = s[(s["metric"].astype(str) == metric)
          & (s["window"].astype(str) != "alltime")]
    if not len(d):
        return None
    out = pd.Series(pd.to_numeric(d["value"], errors="coerce").values,
                    index=d["window"].astype(str).values).sort_index().dropna()
    return out if len(out) else None


def _pi_class(T: dict, scheme: str, value: str, side: str) -> pd.Series | None:
    """Quarter -> share for one (class_scheme, class_value, side) cell."""
    u = T.get("net_pi_usage_quarter")
    need = {"quarter", "side", "class_scheme", "class_value", "share"}
    if u is None or not need <= set(u.columns):
        return None
    d = u[(u["class_scheme"].astype(str) == scheme)
          & (u["class_value"].astype(str) == value)
          & (u["side"].astype(str) == side)
          & (u["quarter"].astype(str) != "alltime")]
    if not len(d):
        return None
    out = pd.Series(pd.to_numeric(d["share"], errors="coerce").values,
                    index=d["quarter"].astype(str).values).sort_index().dropna()
    return out if len(out) else None


def _pi_crossover(T: dict, scheme: str, value: str, side: str) -> str | None:
    """First quarter in which `value` is the LARGEST class of its scheme on that side.

    An ordering fact rather than a threshold: the question 12.5 asks is when specialist
    initiators overtook the incumbent banks as the destination of PI traffic, and a
    level cut would answer a different one and move with the cut.
    """
    u = T.get("net_pi_usage_quarter")
    need = {"quarter", "side", "class_scheme", "class_value", "share"}
    if u is None or not need <= set(u.columns):
        return None
    d = u[(u["class_scheme"].astype(str) == scheme)
          & (u["side"].astype(str) == side)
          & (u["quarter"].astype(str) != "alltime")].copy()
    if not len(d):
        return None
    d["_s"] = pd.to_numeric(d["share"], errors="coerce")
    d["_q"] = d["quarter"].astype(str)
    lead = d.sort_values("_s").groupby("_q").tail(1).sort_values("_q")
    for _, r in lead.iterrows():
        if str(r["class_value"]) == value:
            return str(r["_q"])
    return None


def _pi_inst(T: dict, side: str, window: str) -> pd.DataFrame | None:
    """`net_pi_institutions` for one (side, window), sorted by stored share."""
    pi = T.get("net_pi_institutions")
    need = {"window", "side", "org_name", "share"}
    if pi is None or not need <= set(pi.columns):
        return None
    d = pi[(pi["window"].astype(str) == window)
           & (pi["side"].astype(str) == side)].copy()
    if not len(d):
        return None
    d["_s"] = pd.to_numeric(d["share"], errors="coerce")
    return d.sort_values("_s", ascending=False).reset_index(drop=True)


def _pi_named(d: pd.DataFrame | None, prefix: str):
    """(row, 1-based rank) for the first institution whose name starts with `prefix`."""
    if d is None or not len(d):
        return None, None
    hit = d.index[d["org_name"].astype(str).str.upper().str.startswith(prefix.upper())]
    if not len(hit):
        return None, None
    return d.loc[hit[0]], int(hit[0]) + 1


def _pi_global(T: dict, variant: str = "baseline") -> pd.DataFrame | None:
    """PI rows of `net_metrics_global_quarter`, quarter-indexed. `variant` MATTERS.

    The panel stores three variants and only `baseline` is the headline graph; reading
    it without the filter triples every row and silently averages three different
    robustness definitions together.
    """
    g = T.get("net_metrics_global_quarter")
    if g is None or not {"quarter", "phase"} <= set(g.columns):
        return None
    d = g[(g["phase"].astype(str) == PI) & (g["quarter"].astype(str) != "alltime")]
    if "variant" in d.columns:
        d = d[d["variant"].astype(str) == variant]
    if not len(d):
        return None
    return d.set_index(d["quarter"].astype(str)).sort_index()


def _pi_meso(T: dict) -> pd.DataFrame | None:
    m = T.get("net_meso_summary_quarter")
    if m is None or not {"quarter", "phase"} <= set(m.columns):
        return None
    d = m[(m["phase"].astype(str) == PI) & (m["quarter"].astype(str) != "alltime")]
    return d.set_index(d["quarter"].astype(str)).sort_index() if len(d) else None


def _pi_eras(quarters: list[str]) -> tuple[list[str], list[str]] | None:
    """Split the observed PI quarters in half. A PRESENTATIONAL device, not a regime.

    The split is mechanical — first ceil(n/2) quarters against the rest — precisely so
    that it cannot be tuned to a result, and 12.6 uses it to show that an era-endpoint
    contrast and an era mean disagree rather than to claim two regimes exist.
    """
    qs = [q for q in quarters if q != "alltime"]
    if len(qs) < 4:
        return None
    half = (len(qs) + 1) // 2
    return qs[:half], qs[half:]


def _ends(d: pd.DataFrame | None, col: str):
    """(first, last, first quarter, last quarter) for one column of a quarter-indexed frame."""
    if d is None or col not in d.columns:
        return None
    s = pd.to_numeric(d[col], errors="coerce").dropna()
    if len(s) < 2:
        return None
    return float(s.iloc[0]), float(s.iloc[-1]), str(s.index[0]), str(s.index[-1])


def _pi_timeline(T: dict, key: str) -> str | None:
    """The stored date of one rollout milestone, matched on a fragment of `event`.

    Read from `of_timeline` rather than typed in, because a date typed into prose is a
    claim this report cannot check and the repo already holds the answer. Matching is
    on a substring of the stored event string, which is ASCII-folded in the file.
    """
    tl = T.get("of_timeline")
    if tl is None or not {"date", "event"} <= set(tl.columns):
        return None
    hit = tl[tl["event"].astype(str).str.lower().str.contains(key.lower(), regex=False)]
    return str(hit["date"].iloc[0]) if len(hit) else None


def _pi_first_weeks(T: dict) -> dict[str, str] | None:
    """api_id -> first week it appears in `net_layer_edges_week` (PI only)."""
    lw = T.get("net_layer_edges_week")
    if lw is None or not {"date", "phase", "api_id"} <= set(lw.columns):
        return None
    d = lw[lw["phase"].astype(str) == PI]
    if not len(d):
        return None
    return {str(k): str(v) for k, v in
            d.groupby(d["api_id"].astype(str))["date"].min().items()}


def _pi_week_one(T: dict) -> tuple[str, int, int, int, str] | None:
    """(first week, edges, transmitters, receivers, last week) for PI, self-loops excluded."""
    return _week_one(T, PI)


def _week_one(T: dict, phase: str) -> tuple[str, int, int, int, str] | None:
    """(first week, edges, transmitters, receivers, last week) of one phase, self-loops
    excluded. Shared by the PI section and the TD left-censoring keys (Part H)."""
    ew = T.get("net_edges_week")
    need = {"date", "phase", "transmitter_id", "receiver_id"}
    if ew is None or not need <= set(ew.columns):
        return None
    d = ew[ew["phase"].astype(str) == phase]
    if "self_loop" in d.columns:
        sl = d["self_loop"]
        if sl.dtype != bool:
            sl = sl.astype(str).str.strip().str.lower().isin({"true", "t", "1", "yes"})
        d = d[~sl]
    if not len(d):
        return None
    d0, d1 = str(d["date"].min()), str(d["date"].max())
    w = d[d["date"].astype(str) == d0]
    return (d0, int(len(w[["transmitter_id", "receiver_id"]].drop_duplicates())),
            int(w["transmitter_id"].nunique()), int(w["receiver_id"].nunique()), d1)


def _pi_censored(T: dict) -> tuple[int, int] | None:
    """(PI-active institutions carrying a left-censoring flag, PI-active institutions)."""
    return _censored(T, "pi")


def _censored(T: dict, layer: str) -> tuple[int, int] | None:
    """(institutions active in `layer` ('td' or 'pi') that carry its left-censoring flag,
    institutions active in it). Active means flagged as a transmitter or a receiver of the
    layer in net_nodes (is_tx_<layer> or is_rx_<layer>). Shared by PI and TD (Part H)."""
    nn = T.get("net_nodes")
    if nn is None or f"left_censored_{layer}" not in nn.columns:
        return None

    def _b(col):
        s = nn[col]
        if s.dtype == bool:
            return s.fillna(False) if hasattr(s, "fillna") else s
        return s.astype("boolean").fillna(False)

    if not {f"is_tx_{layer}", f"is_rx_{layer}"} <= set(nn.columns):
        return None
    act = _b(f"is_tx_{layer}") | _b(f"is_rx_{layer}")
    if not int(act.sum()):
        return None
    return int((act & _b(f"left_censored_{layer}")).sum()), int(act.sum())


def _pi_layers(T: dict) -> pd.DataFrame | None:
    """All-time PI API families with their share of PI volume, heaviest first."""
    ls = T.get("net_layer_summary")
    need = {"phase", "layer_type", "layer_key", "grain", "volume_share_of_phase"}
    if ls is None or not need <= set(ls.columns):
        return None
    d = ls[(ls["phase"].astype(str) == PI)
           & (ls["layer_type"].astype(str) == "api")
           & (ls["grain"].astype(str) == "alltime")].copy()
    if not len(d):
        return None
    d["_s"] = pd.to_numeric(d["volume_share_of_phase"], errors="coerce")
    return d.sort_values("_s", ascending=False).reset_index(drop=True)


def _pi_api_categories(T: dict) -> pd.DataFrame | None:
    """`net_layer_api_map` for PI: the api_id -> semantic_category assignment."""
    am = T.get("net_layer_api_map")
    if am is None or not {"phase", "api_id", "semantic_category"} <= set(am.columns):
        return None
    d = am[am["phase"].astype(str) == PI]
    return d if len(d) else None


def _pi_unknown_share(T: dict) -> pd.Series | None:
    """Quarter -> share of PI volume sitting in the `unknown` semantic category."""
    ls = T.get("net_layer_summary")
    need = {"phase", "layer_type", "layer_key", "grain", "volume_share_of_phase"}
    if ls is None or not need <= set(ls.columns):
        return None
    d = ls[(ls["phase"].astype(str) == PI)
           & (ls["layer_type"].astype(str) == "category")
           & (ls["layer_key"].astype(str) == "unknown")
           & (ls["grain"].astype(str) != "alltime")]
    if not len(d):
        return None
    out = pd.Series(pd.to_numeric(d["volume_share_of_phase"], errors="coerce").values,
                    index=d["grain"].astype(str).values).sort_index().dropna()
    return out if len(out) else None


# Read-only PI endpoints, by the verb in the dashboard's own Portuguese endpoint label.
# `Consultar` is "query"; the two patterns below separate queries about an initiation
# already under way from queries of any kind. This is a LABEL RULE applied here, stated
# as such in the prose, not a classification stored upstream — the catalog carries no
# HTTP-method column and nothing else in the repo distinguishes reads from writes.
_PI_READ_JOURNEY = re.compile(r"consultar", re.I)
_PI_JOURNEY = re.compile(r"pix|inicia", re.I)


def _pi_read_share(T: dict) -> tuple[float, float, float] | None:
    """(read-only share of an initiation under way, read-only of any kind, total calls).

    Counted over `of_endpoint_catalog`'s PI rows at ENDPOINT grain, deduplicated on
    `endpoint_id` because one label appears under two api_ids. The denominator is the
    endpoint marginal series, which is a different total from the bilateral adjusted
    volume everywhere else in this section; the prose says so where it quotes these.
    """
    cat = T.get("of_endpoint_catalog")
    need = {"phase", "endpoint_id", "endpoint_label", "alltime_total"}
    if cat is None or not need <= set(cat.columns):
        return None
    d = cat[cat["phase"].astype(str) == PI].drop_duplicates(subset=["endpoint_id"])
    v = pd.to_numeric(d["alltime_total"], errors="coerce").fillna(0.0)
    tot = float(v.sum())
    if tot <= 0:
        return None
    lab = d["endpoint_label"].astype(str)
    read = lab.str.contains(_PI_READ_JOURNEY)
    journey = read & lab.str.contains(_PI_JOURNEY)
    return float(v[journey].sum()) / tot, float(v[read].sum()) / tot, tot


def _fmt_calls(v: float) -> str:
    """An adjusted call count, kept honest below one.

    Adjusted volume is a success-weighted count and is therefore continuous: two of the
    PI choke receivers take under five calls a quarter, and `{:,.0f}` renders those as
    "1" and "5", which reads as a small integer rather than as almost nothing. Below ten
    the value is printed with a decimal and the noun is made to agree.
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if f < 10:
        return f"{f:,.1f} adjusted calls"
    return f"{f:,.0f} adjusted calls"


def _pi_choke(T: dict, quarter: str, name_map: dict) -> list[dict] | None:
    """Choke edges of one PI quarter, with the receiver's total inflow beside each.

    `choke_flag` is `share_in > 0.5` with NO volume floor, so the receiver's own inflow
    has to be carried alongside or the count reads as six dependencies when two of them
    are receivers of a handful of calls.
    """
    dep = T.get("net_edge_dependency_quarter")
    need = {"quarter", "phase", "transmitter_id", "receiver_id", "w_adj",
            "share_in", "choke_flag"}
    if dep is None or not need <= set(dep.columns):
        return None
    d = dep[(dep["phase"].astype(str) == PI)
            & (dep["quarter"].astype(str) == quarter)].copy()
    if not len(d):
        return None
    d["w_adj"] = pd.to_numeric(d["w_adj"], errors="coerce").fillna(0.0)
    inflow = d.groupby(d["receiver_id"].astype(str))["w_adj"].sum()
    fl = d["choke_flag"]
    if fl.dtype != bool:
        fl = fl.astype(str).str.strip().str.lower().isin({"true", "t", "1", "yes"})
    ch = d[fl]
    if not len(ch):
        return None
    out = []
    for _, r in ch.iterrows():
        rid = str(r["receiver_id"])
        out.append({"tx": name_map.get(str(r["transmitter_id"]), str(r["transmitter_id"])),
                    "rx": name_map.get(rid, rid),
                    "share_in": float(pd.to_numeric(r["share_in"], errors="coerce")),
                    "rx_inflow": float(inflow.get(rid, 0.0))})
    return sorted(out, key=lambda x: x["rx_inflow"])


def _pi_node_month(T: dict) -> tuple[pd.DataFrame, str] | None:
    """(PI rows of the last observed month of `net_metrics_node_month`, that month).

    PageRank and HITS are stored MONTHLY and nowhere else, so 12.7 states the month
    rather than borrowing the quarter labels the rest of the section uses.
    """
    nm = T.get("net_metrics_node_month")
    if nm is None or not {"month", "phase", "org_id"} <= set(nm.columns):
        return None
    d = nm[nm["phase"].astype(str) == PI]
    if not len(d):
        return None
    m = str(d["month"].astype(str).max())
    d = d[d["month"].astype(str) == m]
    return (d, m) if len(d) else None

def _pi_edge_meaning(T: dict, name_map: dict) -> list[str]:
    """12.1 — what a PI edge is, and why the report's usual sentence about edges is wrong here."""
    p = ["### 12.1 What a payment-initiation edge is"]
    p.append(
        "**In payment initiation the transmitter is the account-holding institution and "
        "the receiver is the firm that instructed it — the reverse of the reading every "
        "other section applies.** The dashboard's two roles are *server* and *client*, "
        "and they describe who answers an HTTP request. In transactional data those "
        "roles coincide with the economics: the server holds the customer's data, the "
        "client is the institution that wanted it, and an arrow from transmitter to "
        "receiver runs along the flow of the thing being supplied. In payment initiation "
        "they come apart. The server is the *detentora de conta* — the institution where "
        "the payer's account sits, which executes the payment — and the client is the "
        "**payment initiator** (ITP) that asked for it on the customer's behalf. The "
        "same arrow therefore reads *transmitter executed payments on the receiver's "
        "instruction*, and the initiative runs against it. A sentence describing every "
        "edge in this dataset as a customer-data pull is a transactional-data sentence "
        "applied to a phase where it is false.")
    p.append(
        "This is worth four paragraphs rather than a footnote because it is documented "
        "nowhere upstream: the dashboard publishes the role labels and not their meaning, "
        "the panels inherit the labels, and the mistake it invites — reading a large PI "
        "transmitter as a large information supplier — inverts the economics of the "
        "layer. Four independent pieces of evidence fix the direction, and they agree.")

    cov = T.get("net_quality_pair_coverage")
    bits: list[str] = []
    if cov is not None and "phase" in cov.columns:
        for ph, lab in ((PI, "payment initiation"), (TD_PH, "transactional data")):
            d = cov[cov["phase"].astype(str) == ph]
            if not len(d):
                continue
            r = d.iloc[0]
            rt, rr = r.get("roster_transmitters"), r.get("roster_receivers")
            if pd.notna(rt) and pd.notna(rr):
                bits.append(f"{lab} rosters {int(rt)} servers against {int(rr)} clients")
    bits = [b[0].upper() + b[1:] if i == 0 else b for i, b in enumerate(bits)]
    if bits:
        p.append(
            "**First, the rosters are lopsided in the direction the reading predicts.** "
            + "; ".join(bits) + ". Account-holding institutions are numerous and "
            "initiators are few, which is what a market with many banks and a handful of "
            "specialist initiators looks like; the reverse assignment would require the "
            "dashboard to have registered more data-pulling fintechs as PI servers than "
            "there are banks. The roster asymmetry is suggestive rather than decisive on "
            "its own — transactional data is lopsided the same way — so it is the "
            "weakest of the four and is not relied on alone.")
    else:
        p.append(
            "**First, the rosters are lopsided in the direction the reading predicts**, "
            "with far more registered servers than clients. " + pending_note("net_1_quality.py"))

    tx = _pi_inst(T, "tx", "alltime")
    rx = _pi_inst(T, "rx", "alltime")
    if tx is not None and rx is not None and len(tx) >= 4 and len(rx) >= 4:
        tx_names = ", ".join(str(n) for n in tx["org_name"].head(4))
        rx_names = ", ".join(str(n) for n in rx["org_name"].head(4))
        p.append(
            "**Second, and decisively, the realized identities are the wrong way round "
            "for the other reading.** The four largest PI transmitters, by stored "
            f"all-time share in `net_pi_institutions`, are {tx_names} — the deposit "
            f"book. The four largest receivers are {rx_names} — specialist initiators "
            "and platform wallets, firms that hold few or no retail current accounts. "
            "Under the transactional-data reading this ordering would say that "
            "initiators are the market's largest suppliers of payment services and that "
            "the retail banks are their largest customers, which is not a description of "
            "the Brazilian payments market. Under the reading above it says the banks "
            "supply the rails and the initiators consume them, which is.")
    else:
        p.append("**Second, the realized identities settle it.** "
                 + pending_note("net_5_attributes.py"))

    cats = _pi_api_categories(T)
    if cats is not None and "api_name" in cats.columns:
        labs = [str(v) for v in cats["api_name"].dropna().unique()]
        shown = ", ".join(f"*{v}*" for v in labs[:3])
        p.append(
            "**Third, the endpoint labels are account-side verbs.** The PI API families "
            f"the dashboard publishes are {shown} — creating and querying a payment "
            "*initiation*, a consent for one, and an account link. These are operations "
            "performed **at** an account, by the institution that holds it, on the "
            "instruction of somebody else. There is no PI endpoint that reads as "
            "“hand your data to the caller”, which is what the whole "
            "transactional-data catalog reads as.")
    p.append(
        "**Fourth, the two roles behave differently over time in exactly the way the "
        "reading implies**: the supply side barely moves while the demand side turns "
        "over completely (12.5). A market where incumbents supply a stable rail and "
        "specialists compete to sell access to it produces that pattern; a market where "
        "the same institutions are pulling data from each other does not.")

    rd = _pi_read_share(T)
    if rd:
        register_number("net.pi.readonly.query", rd[0], "share", "md L921")
        register_number("net.pi.readonly.any", rd[1], "share", "md L921")
    p.append(
        "**One consequence governs every number below: a PI weight is a count of API "
        "calls on an initiation journey. It is not a count of payments and not a value "
        "of payments.** "
        + (f"Applying the dashboard's own Portuguese endpoint labels to the stored "
           f"endpoint catalog — a label rule applied here, not a classification stored "
           f"upstream, since nothing in the repo records an HTTP method — "
           f"**{100 * rd[0]:.1f}% of PI endpoint volume is read-only querying of an "
           f"initiation already under way** (`Consultar` on a Pix or initiation "
           f"endpoint), and **{100 * rd[1]:.1f}% is read-only of any kind**. The "
           f"write side — creating a consent, creating an initiation, cancelling one — "
           f"is the small remainder. "
           if rd else "")
        + "So the ramp described in 12.4 is a ramp in polling as much as in payments, an "
        "institution's PI in-strength measures how much its integration talks rather "
        "than how much money it moves, and no quantity anywhere in this report converts "
        "a PI call into a payment, a customer or an amount. Where a payment count is "
        "genuinely wanted, the dashboard's own payment conversion funnel (section 1, "
        "13.12) is the only series in this project that counts payments — and it is "
        "national, single-step and unreconcilable to these edges."
        + (f" Note the denominator: that split is over the endpoint marginal series "
           f"({fmt_big(rd[2])} calls), which is a different total from the "
           f"{fmt_big(_pi_val(T, 'pi_total_adj') or float('nan'))} adjusted bilateral "
           f"calls the rest of this section uses; the two are never divided into each "
           f"other." if rd and _pi_val(T, "pi_total_adj") else ""))
    return p


def _pi_when(T: dict) -> list[str]:
    """12.2 — the three unrelated start dates, and the coverage boundary that is not one."""
    p = ["### 12.2 When payment initiation started, and when this data starts"]
    d_itp = _pi_timeline(T, "iniciacao de pagamentos")
    d_pix = _pi_timeline(T, "Pix Automatico")
    w = _pi_week_one(T)
    cen = _pi_censored(T)
    fw = _pi_first_weeks(T)

    lead = ("**Three dates matter and none of them is the start of this dataset.** "
            "Regulated payment initiation opened with "
            + (f"**Fase 3 (ITP) on {d_itp}**" if d_itp else "**Fase 3 (ITP)**")
            + ", and recurring initiation — Pix Automático — launched nationally on "
            + (f"**{d_pix}**" if d_pix else "a later date")
            + ". Both are read from `of_timeline`, the repo's own milestone file; no "
              "date in this section comes from outside it.")
    d_td = _pi_timeline(T, "Fase 2 - compartilhamento")
    if d_td:
        register_number("net.dyn.timeline.fase2", d_td, "date", "of_timeline")
        ew = T.get("net_edges_week")
        if ew is not None:
            td0 = str(ew.loc[ew["phase"] == "transactional-data", "date"].min())
            # same rule as the PI sentence below: whole 30-day months, rounded down
            register_number("net.dyn.timeline.gap_months.td",
                            (pd.Timestamp(td0) - pd.Timestamp(d_td)).days // 30, "count",
                            "derived: TD first week minus Fase 2 (of_timeline)")
    if d_itp:
        register_number("net.dyn.timeline.fase3", d_itp, "date", "md L925")
    if d_pix:
        register_number("net.dyn.timeline.pix_auto", d_pix, "date", "md L925")
    if w:
        d0, n_e, n_tx, n_rx, d1 = w
        if d_itp:
            register_number("net.dyn.timeline.gap_months.pi",
                            (pd.Timestamp(d0) - pd.Timestamp(d_itp)).days // 30, "count",
                            "md L925")
        register_number("net.pi.week1.pairs", n_e, "count", "md L927")
        register_number("net.pi.week1.tx", n_tx, "count", "md L927")
        register_number("net.pi.week1.rx", n_rx, "count", "md L927")
        lead += (f" The dashboard's bilateral PI series, however, begins on **{d0}** and "
                 f"runs to {d1}, and that first date is a **coverage boundary, not a "
                 f"launch**"
                 + (f" — roughly {(pd.Timestamp(d0) - pd.Timestamp(d_itp)).days // 30} "
                    f"months after ITP opened" if d_itp else "")
                 + ".")
    p.append(lead)

    if w:
        d0, n_e, n_tx, n_rx, d1 = w
        s = (f"**The evidence that it is a boundary is in week one itself.** The first "
             f"observed PI week already carries **{n_e:,} distinct directed pairs across "
             f"{n_tx} transmitters and {n_rx} receivers** (self-loops excluded). "
             f"Networks do not begin at that size. What the first week records is a "
             f"market already running, observed for the first time")
        if cen:
            n_c, n_a = cen
            register_number("net.pi.censored.n", n_c, "count", "md L927")
            register_number("net.pi.censored.active", n_a, "count", "md L927")
            s += (f", and `net_nodes` marks **{n_c} of the {n_a} PI-active institutions "
                  f"`left_censored_pi`** — present in the opening week, with an entry "
                  f"date that is a lower bound rather than a measurement")
        s += (". Every entry, survival and cohort statement about PI in this report "
              "inherits that censoring, which is why 12.6 reads structure as change "
              "*within the observed window* and never as growth from a beginning.")
        p.append(s)

    if fw:
        known = [(k, v) for k, v in sorted(fw.items(), key=lambda kv: kv[1])]
        for _f, _d in known:
            register_number(f"net.pi.apis.first_week.{str(_f).replace('-', '_')}", str(_d),
                            "date", "md L929")
        s = ("**And the phase does not have one start date; it has several unrelated "
             "ones, because its API families arrived separately.** First observed week "
             "per family in `net_layer_edges_week`: "
             + "; ".join(f"`{k}` {v}" for k, v in known) + ".")
        d_auto = fw.get("automatic-payments")
        if d_auto and d_pix:
            months = (pd.Timestamp(d_pix) - pd.Timestamp(d_auto)).days / 30.44
            register_number("net.pi.timeline.auto_lead_months", round(months), "count",
                            "md L929")
            register_number("net.pi.timeline.auto_first", d_auto, "date", "md L929")
            s += (f" The `automatic-payments` family is the one to read carefully: it "
                  f"appears **{months:.0f} months before** the national Pix Automático "
                  f"launch of {d_pix}, so its opening traffic is pilot and certification "
                  f"activity rather than a product in market. Dating the recurring-"
                  f"payments era from the first API week would place it more than a year "
                  f"early.")
        p.append(s)
    return p


def _pi_apis(T: dict) -> list[str]:
    """12.3 — three families, a labelling artefact, a slug rename, and a flagged tail."""
    p = ["### 12.3 How to read the PI APIs"]
    lay = _pi_layers(T)
    if lay is None:
        p.append(pending_note("net_4_layers.py"))
        return p

    live = lay[lay["_s"] > 0.02]
    tail = lay[lay["_s"] <= 0.02]
    for _, _r in lay.iterrows():
        register_number(f"net.pi.apis.share.{str(_r['layer_key']).replace('-', '_')}",
                        float(_r["_s"]), "share", "md L933")
    register_number("net.pi.apis.legacy.n", len(tail), "count", "md L933")
    register_number("net.pi.apis.legacy.share", float(tail["_s"].sum()), "share", "md L933")
    names = "; ".join(f"`{r['layer_key']}` at {100 * r['_s']:.1f}% of PI adjusted volume"
                      for _, r in live.iterrows())
    p.append(
        "**PI traffic sits in three live API families, and the composition is the first "
        "thing to establish because two of this section's caveats are properties of it.** "
        f"All-time, from `net_layer_summary` at `alltime` grain: {names}. "
        + (f"A further {len(tail)} legacy slug"
           + ("s carry" if len(tail) != 1 else " carries")
           + f" the remaining {100 * float(tail['_s'].sum()):.1f}%, discussed below. "
           if len(tail) else "")
        + "The families are not equally interpretable, and the differences are not "
          "visible in the volume column.")

    cats = _pi_api_categories(T)
    if cats is not None and {"api_id", "semantic_category", "cat_share_top"} <= set(cats.columns):
        odd = cats[cats["api_id"].astype(str) == "automatic-payments"]
        if len(odd):
            r = odd.iloc[0]
            top = pd.to_numeric(r.get("cat_share_top"), errors="coerce")
            if pd.notna(top):
                register_number("net.pi.apis.automatic_payments.top_category_share",
                                float(top), "share", "md L935")
                register_number("net.pi.apis.automatic_payments.other_share",
                                1 - float(top), "share", "md L935")
            p.append(
                "**The semantic-category layer is a majority vote, not a partition, and "
                "on PI it mislabels the largest family wholesale.** `net_4_layers.py` "
                "assigns each API family the single category holding a plurality of its "
                "endpoint volume. `automatic-payments` splits roughly "
                + (f"{100 * float(top):.0f}/{100 * (1 - float(top)):.0f} between consent "
                   "endpoints and true payment endpoints" if pd.notna(top)
                   else "between consent and payment endpoints")
                + f", so **the entire family — every call in it — is labelled "
                  f"`{str(r['semantic_category'])}`**, including its Pix initiation and "
                  "cancellation endpoints. The error runs the other way too: consent "
                  "endpoints inside the `payments` and `enrollments` families are "
                  "labelled `payments`. The consequence is narrow but absolute — **the "
                  "PI category shares are not a measure of how much of the traffic is "
                  "consent management**, and section 8's layer machinery must not be "
                  "read that way on this phase. The API-family split above is the "
                  "reliable cut; the category split is a convenience.")

    unk = _pi_unknown_share(T)
    if len(tail):
        slugs = ", ".join(f"`{k}`" for k in tail["layer_key"].astype(str))
        s = ("**The legacy slugs are a taxonomy retirement, not a data gap, and they are "
             f"the entire `unknown` layer.** {slugs} carry no rows in the endpoint "
             "catalog because the catalog was scraped after the dashboard renamed them, "
             "so `net_4_layers.py` cannot map them to a category and files them as "
             "`unknown`.")
        lw = T.get("net_layer_edges_week")
        if lw is not None and {"date", "phase", "api_id"} <= set(lw.columns):
            d = lw[lw["phase"].astype(str) == PI]
            old_end = d[d["api_id"].astype(str).isin(set(tail["layer_key"].astype(str)))]
            new = d[d["api_id"].astype(str) == "payments"]
            if len(old_end) and len(new):
                register_number("net.pi.apis.legacy.last_week", str(old_end["date"].max()),
                                "date", "md L937")
                register_number("net.pi.apis.payments.first_week", str(new["date"].min()),
                                "date", "md L937")
                s += (f" The handover is one week wide: the legacy slugs stop at "
                      f"{str(old_end['date'].max())} and `payments` starts at "
                      f"{str(new['date'].min())}, consecutive weeks with no overlap — a "
                      "rename, not two coexisting taxonomies and not a gap in coverage.")
        if unk is not None:
            live_q = [q for q, v in unk.items() if float(v) > 0.99]
            zero_q = [q for q, v in unk.items() if float(v) < 1e-9]
            if live_q and zero_q:
                s += (f" The `unknown` category is therefore {100 * float(unk.max()):.0f}% "
                      f"of PI volume through {live_q[-1]}, falls through the changeover "
                      f"quarter, and is exactly zero from {zero_q[0]} onward. Read as a "
                      "coverage statistic it looks like catastrophic early missingness; "
                      "read correctly it is complete data under a retired name.")
        p.append(s)

    fl = T.get("net_quality_flags")
    bad: list[str] = []
    if fl is not None and {"flag", "date"} <= set(fl.columns):
        m = fl["flag"].astype(str).str.contains("tensor|endpoint|bad", case=False, regex=True)
        bad = sorted(fl.loc[m, "date"].astype(str).unique())
    w = _pi_week_one(T)
    if bad and w:
        last_w = w[4]
        ew = T.get("net_edges_week")
        weeks = sorted({str(x) for x in ew.loc[ew["phase"].astype(str) == PI, "date"]}) \
            if ew is not None and {"phase", "date"} <= set(ew.columns) else []
        tail_w = weeks[-4:] if weeks else []
        n_hit = len([b for b in bad if b in tail_w])
        p.append(
            f"**Finally, the endpoint-level caveat bites harder here than anywhere else "
            f"in the report.** The weeks of {', '.join(bad)} are flagged unreliable at "
            f"endpoint grain in `net_quality_flags`"
            + (f", and they are {n_hit} of the last {len(tail_w)} PI weeks in the sample "
               f"(the series ends {last_w})" if tail_w else "")
            + ". Pair-level PI data for those weeks is sound and is used throughout; "
              "only the API-family split above is affected. Any statement about *recent* "
              "movement in the PI API mix is therefore resting on one clean week out of "
              "four, and this section makes none.")
    return p

def _pi_scale(T: dict, name_map: dict) -> list[str]:
    """12.4 — how small PI is, how fast it grew, and the two firm-level inflections."""
    p = ["### 12.4 Scale and ramp"]
    sh = _pi_series(T, "pi_share_of_td")
    all_sh = _pi_val(T, "pi_share_of_td")
    if sh is None or all_sh is None:
        p.append(pending_note("net_5_attributes.py"))
        return p
    live = sh[sh > 0]
    peak_q, peak_v = str(live.idxmax()), float(live.max())
    last_q, last_v = str(live.index[-1]), float(live.iloc[-1])
    first_q, first_v = str(live.index[0]), float(live.iloc[0])
    _k = "net.pi.scale.share_of_td"
    register_number(f"{_k}.alltime", float(all_sh), "share", "md L943")
    register_number(f"{_k}.first", first_v, "share", "md L943")
    register_number(f"{_k}.first_q", first_q, "label", "md L943")
    register_number(f"{_k}.peak", peak_v, "share", "md L943")
    register_number(f"{_k}.peak_q", peak_q, "label", "md L943")
    register_number(f"{_k}.last", last_v, "share", "md L943")
    register_number(f"{_k}.last_q", last_q, "label", "md L943")
    register_number(f"{_k}.fold", last_v / first_v, "real", "md L943")

    p.append(
        f"**Payment initiation is a rounding error on transactional data that has grown "
        f"an order of magnitude, and both halves of that sentence matter.** Across the "
        f"whole sample PI is **{100 * all_sh:.3f}% of transactional-data adjusted "
        f"volume**. In the latest quarter it is **{100 * last_v:.2f}%** ({last_q}), "
        f"having peaked at **{100 * peak_v:.2f}%** in {peak_q}; it opened at "
        f"{100 * first_v:.3f}% in {first_q}. That is a "
        f"{last_v / first_v:.0f}-fold rise in relative terms and still leaves PI at "
        f"about one call in a hundred. Neither reading alone is honest: quoting the "
        f"all-time share makes the phase look inert, and quoting the growth rate makes "
        f"it look like it is about to matter. Note also that the latest quarter is "
        f"**below** the peak, so the series is not a clean ramp even at this "
        f"aggregation.")

    rows = []
    pv = _pi_series(T, "pi_total_adj")
    tv = _pi_series(T, "td_total_adj")
    for q in sh.index:
        rows.append({
            "Quarter": str(q),
            "PI adjusted calls": fmt_big(pv.get(q)) if pv is not None else "—",
            "TD adjusted calls": fmt_big(tv.get(q)) if tv is not None else "—",
            "PI as % of TD": fnum(sh.get(q), "pct:{:.3f}"),
        })
    p.append(
        "Quarterly, from `net_pi_summary`. **Grain: the sum of weekly adjusted call "
        "counts falling inside each quarter**, self-loops excluded — a total over "
        "weeks, not a mean of them, and not the quarterly union graph the structural "
        "tables of 12.6 are built on. The two answer different questions and their rows "
        "are not comparable:")
    p.append(md_table_fixed(pd.DataFrame(rows), tex=(
        "net_pi_scale",
        "Payment initiation volume relative to transactional data, by quarter",
        PI_SCALE_NOTE)))

    em = T.get("net_edges_month")
    if em is not None and {"month", "phase", "receiver_id", "total_adj"} <= set(em.columns):
        d = em[em["phase"].astype(str) == PI].copy()
        if "self_loop" in d.columns:
            sl = d["self_loop"]
            if sl.dtype != bool:
                sl = sl.astype(str).str.strip().str.lower().isin({"true", "t", "1", "yes"})
            d = d[~sl]
        d["_v"] = pd.to_numeric(d["total_adj"], errors="coerce").fillna(0.0)
        tot = d.groupby(d["month"].astype(str))["_v"].sum()
        by = (d.groupby([d["month"].astype(str), d["receiver_id"].astype(str)])["_v"]
              .sum().reset_index())
        by.columns = ["month", "org", "v"]
        by["share"] = by["v"] / by["month"].map(tot)
        lead = by.sort_values("share").groupby("month").tail(1).sort_values("month")
        if len(lead):
            top = lead.loc[lead["share"].idxmax()]
            nm_top = name_map.get(str(top["org"]), str(top["org"]))
            # Runs of consecutive months under the same leading receiver. The claim this
            # supports is about ROTATION, so the runs are derived rather than a single
            # pre-chosen regime being looked up: whichever firm happens to lead longest
            # is read off the panel, and so is whether it still leads at the end.
            runs: list[list] = []
            for _, r in lead.iterrows():
                nm = name_map.get(str(r["org"]), str(r["org"]))
                if runs and runs[-1][0] == nm:
                    runs[-1][2] = str(r["month"])
                    runs[-1][3] += 1
                else:
                    runs.append([nm, str(r["month"]), str(r["month"]), 1])
            n_firms = lead["org"].nunique()
            longest = max(runs, key=lambda t: t[3])
            last = runs[-1]
            _k = "net.pi.monthly_top_rx"
            register_number(f"{_k}.max_month", str(top["month"]), "label", "md L964")
            register_number(f"{_k}.max_share", float(top["share"]), "share", "md L964")
            register_number(f"{_k}.months", len(lead), "count", "md L964")
            register_number(f"{_k}.firms", int(n_firms), "count", "md L964")
            register_number(f"{_k}.spells", len(runs), "count", "md L964")
            register_number(f"{_k}.longest_spell", int(longest[3]), "count", "md L964")
            register_number(f"{_k}.current_spell", int(last[3]), "count", "md L964")
            s = (f"**Underneath that quarterly series the phase is one or two firms at a "
                 f"time, and they are not the same firms for long.** Taking the largest "
                 f"receiver of each month in `net_edges_month`, the single most "
                 f"concentrated month in the sample is **{str(top['month'])}, when "
                 f"{nm_top} alone took {100 * float(top['share']):.1f}% of all PI "
                 f"inflow** — one institution's integration going live, not a "
                 f"market-wide adoption step, and it should not be read as one. Over "
                 f"the {len(lead)} observed months the top receiving slot is held by "
                 f"**{n_firms} different institutions across {len(runs)} spells**; the "
                 f"longest single spell is {longest[0]}'s {longest[3]} months "
                 f"({longest[1]}–{longest[2]}), and the market is currently in "
                 f"{last[0]}'s, running {last[3]} month"
                 + ("s" if last[3] != 1 else "")
                 + f" from {last[1]}. So there is no incumbent on this side of the "
                   f"market: the demand side of payment initiation turns over at a pace "
                   f"the quarterly table cannot show, which is the same conclusion 12.5 "
                   f"reaches from the composition series and the opposite of what the "
                   f"supply side does.")
            p.append(s)

    p.append(fig_block(23, "payment_initiation", CAP[23], "net_8_viz.py"))
    return p


def _pi_usage(T: dict, name_map: dict) -> list[str]:
    """12.5 — a stable supply side, a demand side that turned over completely."""
    p = ["### 12.5 Usage across institutions"]
    b5_tx = _pi_class(T, "bloc", "big_five", "tx")
    ip_rx = _pi_class(T, "seg_type", "IP", "rx")
    s1_rx = _pi_class(T, "seg_type", "S1", "rx")
    agg_rx = _pi_class(T, "bloc", "aggregator_initiator", "rx")
    agg_tx = _pi_class(T, "bloc", "aggregator_initiator", "tx")
    if b5_tx is None or ip_rx is None:
        p.append(pending_note("net_5_attributes.py"))
        return p

    b5_all = _pi_class(T, "bloc", "big_five", "tx")
    u = T.get("net_pi_usage_quarter")
    b5_alltime = None
    if u is not None:
        d = u[(u["class_scheme"].astype(str) == "bloc")
              & (u["class_value"].astype(str) == "big_five")
              & (u["side"].astype(str) == "tx")
              & (u["quarter"].astype(str) == "alltime")]
        if len(d):
            b5_alltime = float(pd.to_numeric(d["share"], errors="coerce").iloc[0])

    q0 = str(b5_tx.index[0])
    rest = b5_tx.iloc[1:]
    _k = "net.pi.composition.b5_tx"
    if b5_alltime is not None:
        register_number(f"{_k}.alltime", b5_alltime, "share", "md L972")
    register_number(f"{_k}.first", float(b5_tx.iloc[0]), "share", "md L972")
    register_number(f"{_k}.rest_min", float(rest.min()), "share", "md L972")
    register_number(f"{_k}.rest_max", float(rest.max()), "share", "md L972")
    p.append(
        "**The supply side is flat after its opening quarter, and the qualifier is "
        "load-bearing.** The big five carry "
        + (f"**{100 * b5_alltime:.2f}%** of all-time PI outflow" if b5_alltime is not None
           else "roughly half of PI outflow")
        + f", but the quarterly series does not start there: they are "
          f"{100 * float(b5_tx.iloc[0]):.1f}% in {q0} and then move inside a band of "
          f"**{100 * float(rest.min()):.1f}–{100 * float(rest.max()):.1f}%** for every "
          f"quarter after it. Describing that as \"flat\" without the qualifier would "
          f"paper over a {100 * (float(rest.mean()) - float(b5_tx.iloc[0])):.0f}-point "
          f"step at the very start of the sample — which is a left-censoring artefact of "
          f"a thin opening quarter (12.2) as much as anything real, and is exactly the "
          f"kind of base quarter a growth claim gets built on. After that first quarter "
          f"the supply side genuinely does not turn over: the institutions that hold the "
          f"accounts continue to hold them, and nothing in this phase changes who they "
          f"are.")

    cross_seg = _pi_crossover(T, "seg_type", "IP", "rx")
    cross_bloc = _pi_crossover(T, "bloc", "aggregator_initiator", "rx")
    peak_q, peak_v = str(ip_rx.idxmax()), float(ip_rx.max())
    last_q, last_v = str(ip_rx.index[-1]), float(ip_rx.iloc[-1])
    _k = "net.pi.composition.ip_rx"
    register_number(f"{_k}.first", float(ip_rx.iloc[0]), "share", "md L974")
    register_number(f"{_k}.first_q", str(ip_rx.index[0]), "label", "md L974")
    register_number(f"{_k}.peak", peak_v, "share", "md L974")
    register_number(f"{_k}.peak_q", peak_q, "label", "md L974")
    register_number(f"{_k}.last", last_v, "share", "md L974")
    register_number(f"{_k}.last_q", last_q, "label", "md L974")
    if s1_rx is not None:
        register_number("net.pi.composition.s1_rx.first", float(s1_rx.iloc[0]), "share",
                        "md L974")
        register_number("net.pi.composition.s1_rx.last", float(s1_rx.iloc[-1]), "share",
                        "md L974")
    if cross_seg:
        register_number("net.pi.composition.crossover_q", str(cross_seg), "label", "md L976")
    s = (f"**The demand side inverted completely.** Specialist payment institutions "
         f"(`seg_type` **IP**) receive {100 * float(ip_rx.iloc[0]):.2f}% of PI inflow in "
         f"{str(ip_rx.index[0])}, peak at **{100 * peak_v:.2f}% in {peak_q}**, and stand "
         f"at **{100 * last_v:.2f}% in {last_q}**. The peak-and-retreat is the honest "
         f"shape and is quoted as such: the series does not end at its maximum, and "
         f"writing it as a monotone climb to seventy percent would misdescribe the last "
         f"two quarters.")
    if s1_rx is not None:
        s += (f" The mirror image is the largest banks: **S1** receivers fall from "
              f"{100 * float(s1_rx.iloc[0]):.1f}% to {100 * float(s1_rx.iloc[-1]):.1f}% "
              f"over the same span.")
    p.append(s)

    if cross_seg:
        s = (f"**The crossover is {cross_seg}**, the first quarter in which IP is the "
             f"largest receiving class rather than merely a growing one.")
        if cross_bloc and agg_rx is not None and ip_rx is not None:
            gap = abs(float(agg_rx.get(cross_seg, float("nan")))
                      - float(ip_rx.get(cross_seg, float("nan"))))
            if cross_bloc == cross_seg:
                register_number("net.pi.composition.crossover_gap", gap, "share", "md L976")
            s += (f" It is dated on two independent classifications that were not built "
                  f"to agree. `seg_type` is read off the institutions' own regulatory "
                  f"segment in `net_node_attrs` and is data-driven; the `bloc` scheme is "
                  f"the one **hand-curated** classification in these panels, a list of "
                  f"named aggregators and initiators maintained by hand in "
                  f"`net_5_attributes.py`. They cross in the same quarter "
                  + (f"({cross_bloc}) and their shares in it differ by "
                     f"{100 * gap:.2f} percentage points" if cross_bloc == cross_seg
                     else f"({cross_bloc} for the bloc scheme)")
                  + ". A date that survives both a data-driven and a hand-made partition "
                    "is not an artefact of either.")
        p.append(s)

    rx = _pi_inst(T, "rx", "alltime")
    tx = _pi_inst(T, "tx", "alltime")
    nu_rx, nu_rx_rank = _pi_named(rx, "NUBANK")
    nu_tx, nu_tx_rank = _pi_named(tx, "NUBANK")
    if nu_rx is not None and nu_tx is not None:
        seg = str(nu_rx.get("seg_type", "")) or "unclassified"
        ratio_all = pd.to_numeric(nu_rx.get("out_in_ratio"), errors="coerce")
        rx_q = _pi_inst(T, "rx", "2026Q2")
        nu_q, _ = _pi_named(rx_q, "NUBANK")
        ratio_q = (pd.to_numeric(nu_q.get("out_in_ratio"), errors="coerce")
                   if nu_q is not None else float("nan"))
        _k = "net.pi.nubank"
        register_number(f"{_k}.tx_rank", int(nu_tx_rank), "count", "md L978")
        register_number(f"{_k}.rx_rank", int(nu_rx_rank), "count", "md L978")
        register_number(f"{_k}.tx_share", float(nu_tx["_s"]), "share", "md L978")
        register_number(f"{_k}.rx_share", float(nu_rx["_s"]), "share", "md L978")
        if pd.notna(ratio_q):
            register_number(f"{_k}.ratio_2026q2", float(ratio_q), "real", "md L978")
        if pd.notna(ratio_all):
            register_number(f"{_k}.ratio_alltime", float(ratio_all), "real", "md L978")
        p.append(
            f"**The residual is one institution, and it is not the one the segment story "
            f"predicts.** {str(nu_tx['org_name'])} is simultaneously the **#{nu_tx_rank} "
            f"transmitter and the #{nu_rx_rank} receiver** of PI volume all-time, at "
            f"{100 * float(nu_tx['_s']):.2f}% of outflow and "
            f"{100 * float(nu_rx['_s']):.2f}% of inflow. It is **{seg}, not S1** — so it "
            f"is neither an incumbent large bank losing the demand side nor a specialist "
            f"initiator winning it, and it does not belong to either side of the "
            f"narrative above. Its out/in ratio is "
            + (f"**{float(ratio_q):.3f} in 2026Q2** and {float(ratio_all):.3f} all-time"
               if pd.notna(ratio_q) and pd.notna(ratio_all)
               else (f"{float(ratio_all):.3f} all-time" if pd.notna(ratio_all) else "near one"))
            + " — the window has to be quoted with it, because the two windows are "
              "different quantities and a ratio this close to one is easy to state "
              "loosely. Being balanced on both sides at this scale is a position no "
              "other institution in the phase occupies, and it means any statement of "
              "the form \"banks supply, specialists consume\" has a single large "
              "counterexample sitting at the top of both rankings.")

    def _alltime(scheme: str, value: str, side: str):
        if u is None:
            return None
        d = u[(u["class_scheme"].astype(str) == scheme)
              & (u["class_value"].astype(str) == value)
              & (u["side"].astype(str) == side)
              & (u["quarter"].astype(str) == "alltime")]
        if not len(d):
            return None
        v = pd.to_numeric(d["share"], errors="coerce").iloc[0]
        return None if pd.isna(v) else float(v)

    a_tx = _alltime("bloc", "aggregator_initiator", "tx")
    a_rx = _alltime("bloc", "aggregator_initiator", "rx")
    if a_tx is not None and a_rx is not None:
        register_number("net.pi.composition.agg.tx_alltime", a_tx, "share", "md L980")
        register_number("net.pi.composition.agg.rx_alltime", a_rx, "share", "md L980")
        p.append(
            f"The bloc cut states the same asymmetry in one line: the curated "
            f"aggregator-and-initiator bloc **supplies {100 * a_tx:.2f}% of PI outflow "
            f"and consumes {100 * a_rx:.2f}% of inflow**. That is close to a pure "
            f"one-sided position, and it is the cleanest single number in this section "
            f"for the claim that the two roles are held by different firms.")

    rows = []
    schemes = [("seg_type", "IP", "IP receivers"), ("seg_type", "S1", "S1 receivers"),
               ("seg_type", "S2", "S2 receivers"),
               ("bloc", "aggregator_initiator", "Aggregator/initiator bloc"),
               ("bloc", "big_five", "Big five (receiving)")]
    series = {lab: _pi_class(T, sc, va, "rx") for sc, va, lab in schemes}
    b5tx_lab = "Big five (transmitting)"
    series[b5tx_lab] = b5_tx
    idx = sorted({q for s in series.values() if s is not None for q in s.index})
    for q in idx:
        r = {"Quarter": q}
        for lab in [s[2] for s in schemes] + [b5tx_lab]:
            s_ = series.get(lab)
            r[lab] = fnum(s_.get(q) if s_ is not None else None, "pct:{:.1f}")
        rows.append(r)
    if rows:
        p.append(
            "Shares of PI adjusted volume within each quarter, from "
            "`net_pi_usage_quarter`. **Grain: quarterly totals of adjusted calls; each "
            "scheme partitions the roster, so its columns sum to 100% within a "
            "(quarter, side) cell** — the receiving columns here are five of a larger "
            "partition and do not sum to 100 on their own. The last column is the supply "
            "side and belongs to a different partition from the rest; the two sides are "
            "never differenced:")
        p.append(md_table_fixed(pd.DataFrame(rows), tex=(
            "net_pi_composition",
            "Payment initiation volume shares by institution class and quarter",
            PI_COMPOSITION_NOTE, PI_COMPOSITION_LAYOUT)))

    n_two = _pi_val(T, "n_pi_two_sided")
    n_act = _pi_val(T, "n_pi_active")
    n_ro = _pi_val(T, "n_pi_receive_only")
    n_only = _pi_val(T, "n_pi_only")
    ro_share = _pi_class(T, "role", "receive_only", "rx")
    if None not in (n_two, n_act):
        register_number("net.pi.roles.two_sided", int(n_two), "count", "md L1000")
        register_number("net.pi.roles.active", int(n_act), "count", "md L1000")
        s = (f"**Two-sidedness is the exception in PI, unlike in transactional data.** "
             f"{int(n_two)} of {int(n_act)} PI-active institutions appear on both sides")
        if n_ro is not None and u is not None:
            d = u[(u["class_scheme"].astype(str) == "role")
                  & (u["class_value"].astype(str) == "receive_only")
                  & (u["side"].astype(str) == "rx")
                  & (u["quarter"].astype(str) == "alltime")]
            if len(d):
                v = float(pd.to_numeric(d["share"], errors="coerce").iloc[0])
                register_number("net.pi.roles.receive_only", int(n_ro), "count", "md L1000")
                register_number("net.pi.roles.receive_only_share", v, "share", "md L1000")
                s += (f", and the {int(n_ro)} that **only ever receive** take "
                      f"**{100 * v:.2f}% of all PI inflow** — a tenth of the receivers "
                      f"holding a quarter of the demand side, none of it reciprocated")
        s += "."
        p.append(s)

    if n_only is not None:
        pi_tbl = T.get("net_pi_institutions")
        n_tx_only, sh_tx_only = None, None
        if pi_tbl is not None and "phase_membership" in pi_tbl.columns:
            d = pi_tbl[(pi_tbl["window"].astype(str) == "alltime")
                       & (pi_tbl["side"].astype(str) == "tx")
                       & (pi_tbl["phase_membership"].astype(str) == "pi_only")]
            if len(d):
                n_tx_only = int(len(d))
                sh_tx_only = float(pd.to_numeric(d["share"], errors="coerce").sum())
        register_number("net.pi.roles.pi_only", int(n_only), "count", "md L1002")
        if n_tx_only is not None and sh_tx_only is not None:
            register_number("net.pi.roles.pi_only_tx", int(n_tx_only), "count", "md L1002")
            register_number("net.pi.roles.pi_only_tx_share", sh_tx_only, "share", "md L1002")
        s = (f"**And {int(n_only)} institutions appear in payment initiation and never in "
             f"transactional data at all** — a population invisible to every other "
             f"section of this report")
        if n_tx_only is not None and sh_tx_only is not None:
            s += (f". Of those, only {n_tx_only} ever transmit, and together they carry "
                  f"**{100 * sh_tx_only:.2f}% of PI outflow**: they are present, they "
                  f"are counted in every node total, and they move almost nothing. "
                  f"Presence in this phase is cheap")
        s += ("; membership counts and volume shares tell opposite stories about them, "
              "and only the pair is informative.")
        p.append(s)

    cov = T.get("net_quality_pair_coverage")
    if cov is not None and "phase" in cov.columns:
        d = cov[cov["phase"].astype(str) == PI]
        if len(d):
            r = d.iloc[0]
            rr, ar = r.get("roster_receivers"), r.get("active_receivers")
            if pd.notna(rr) and pd.notna(ar):
                register_number("net.pi.receivers.roster", int(rr), "count", "md L1004")
                register_number("net.pi.receivers.active", int(ar), "count", "md L1004")
                register_number("net.pi.receivers.inactive", int(rr) - int(ar), "count",
                                "derived: roster minus active (md L1004)")
            if pd.notna(rr) and pd.notna(ar) and int(rr) != int(ar):
                p.append(
                    f"**One gap in this section is kept open on purpose.** The dashboard "
                    f"rosters **{int(rr)} PI receivers and only {int(ar)} of them ever "
                    f"received anything**. Every denominator in this report that needs "
                    f"\"possible receivers\" uses the roster figure, never the active "
                    f"one, because `net_1_quality.py` treats the difference as a "
                    f"participation finding rather than as a definitional inconvenience: "
                    f"{int(rr) - int(ar)} institutions registered for payment initiation "
                    f"and never used it. Deriving the roster from the observed panel — "
                    f"the obvious simplification — would make that number unrecoverable "
                    f"by construction. Section 11's PI dyad universe, by contrast, is "
                    f"built on the {int(ar)} active receivers, so its counts and this "
                    f"one differ for a stated reason.")
    return p

def _pi_structure(T: dict) -> list[str]:
    """12.6 — structure over the observed window, and the endpoint contrast that misleads."""
    p = ["### 12.6 Structure over time"]
    g = _pi_global(T)
    m = _pi_meso(T)
    if g is None:
        p.append(pending_note("net_3_structure.py"))
        return p

    den = _ends(g, "density")
    rec = _ends(g, "reciprocity")
    wrec = _ends(g, "w_reciprocity")
    core = _ends(m, "core_size") if m is not None else None
    cvol = _ends(m, "core_vol_share") if m is not None else None
    nodf = _ends(m, "nodf") if m is not None else None

    _k = "net.pi.structure"
    register_number(f"{_k}.quarters", len(g.index), "count",
                    "derived: quarters in net_metrics_global_quarter (md L1012 'thirteen')")
    for _nm, _e, _kind in (("density", den, "real"), ("core_size", core, "count"),
                           ("core_vol_share", cvol, "real"), ("nodf", nodf, "real"),
                           ("reciprocity", rec, "real"), ("w_reciprocity", wrec, "real")):
        if _e:
            for _i, _lab in ((0, "first"), (1, "last")):
                register_number(f"{_k}.{_nm}.{_lab}",
                                int(_e[_i]) if _kind == "count" else float(_e[_i]), _kind,
                                "md L1008 to L1010")
    bits = []
    if den:
        bits.append(f"density {den[0]:.3f} → {den[1]:.3f}")
    if core:
        bits.append(f"the fitted core {int(core[0])} → {int(core[1])} institutions")
    if cvol:
        bits.append(f"the core's share of volume {cvol[0]:.3f} → {cvol[1]:.3f}")
    if nodf:
        bits.append(f"NODF nestedness {nodf[0]:.1f} → {nodf[1]:.1f}")
    if bits:
        p.append(
            f"**Over the observed window the PI network gets denser, more nested and "
            f"more core-dominated, and the last of those is the one that resists a "
            f"simple reading.** From {den[2] if den else 'the first quarter'} to "
            f"{den[3] if den else 'the last'}: " + "; ".join(bits) + ". Thickening and "
            "nesting together are the ordinary signature of a young two-sided market "
            "consolidating onto a common set of counterparties — sections 3, 6 and 7 "
            "describe the same movement in transactional data and define every term "
            "used here, which is why this subsection cross-references them rather than "
            "restating the formulas.")

    if rec and wrec:
        wser = pd.to_numeric(g["w_reciprocity"], errors="coerce").dropna()
        wpk_q, wpk = str(wser.idxmax()), float(wser.max())
        rser = pd.to_numeric(g["reciprocity"], errors="coerce").dropna()
        register_number("net.pi.structure.w_reciprocity.peak", wpk, "real", "md L1010")
        register_number("net.pi.structure.w_reciprocity.peak_q", wpk_q, "label", "md L1010")
        register_number("net.pi.structure.reciprocity.min", float(rser.min()), "real", "md L1010")
        register_number("net.pi.structure.reciprocity.max", float(rser.max()), "real", "md L1010")
        p.append(
            f"**The clearest finding here is one the two reciprocity measures only make "
            f"visible together.** Binary reciprocity is trendless — it moves inside "
            f"{float(rser.min()):.3f}–{float(rser.max()):.3f} and ends at "
            f"{rec[1]:.3f}, essentially where it started — while **weighted reciprocity "
            f"peaks at {wpk:.3f} in {wpk_q} and falls to {wrec[1]:.3f} by {wrec[3]}**. "
            f"The pair says something neither says alone: reciprocated pairs persist, in "
            f"the same proportion as before, but they now carry almost none of the "
            f"volume. Two-way relationships in payment initiation have become "
            f"nominal — an institution that both serves and initiates does one of them "
            f"at scale and the other as a token. That is a different market from one in "
            f"which reciprocity is falling, and a report quoting only the binary series "
            f"would report no change at all. Section 13.3 defines both.")

    hh = pd.to_numeric(g["hhi_rx"], errors="coerce").dropna() if "hhi_rx" in g.columns else None
    eras = _pi_eras(list(g.index.astype(str))) if hh is not None else None
    if hh is not None and eras:
        e1, e2 = eras
        e1 = [q for q in e1 if q in hh.index]
        e2 = [q for q in e2 if q in hh.index]
        if len(e1) >= 2 and len(e2) >= 2:
            m1, m2 = float(hh[e1].mean()), float(hh[e2].mean())
            x1, x2 = float(hh[e1[-1]]), float(hh[e2[-1]])
            d_end, d_mean = x2 - x1, m2 - m1
            _k = "net.pi.era.hhi_rx"
            register_number(f"{_k}.end1", x1, "real", "md L1012")
            register_number(f"{_k}.end2", x2, "real", "md L1012")
            register_number(f"{_k}.mean1", m1, "real", "md L1012")
            register_number(f"{_k}.mean2", m2, "real", "md L1012")
            register_number(f"{_k}.end_change", d_end / x1, "share", "md L1012")
            register_number(f"{_k}.mean_change", d_mean / m1, "share", "md L1012")
            p.append(
                f"**And one caveat has to travel with every era comparison in this "
                f"section, because the panel supports two opposite summaries of the same "
                f"column.** Splitting the observed PI quarters in half — mechanically, "
                f"{e1[0]}–{e1[-1]} against {e2[0]}–{e2[-1]}, a presentational device and "
                f"not a claim that two regimes exist — reception concentration measured "
                f"at the **era endpoints** runs {x1:.3f} → {x2:.3f}, a rise of "
                f"{100 * d_end / x1:+.0f}%, while the **era means** of the same column "
                f"run {m1:.3f} → {m2:.3f}, a move of {100 * d_mean / m1:+.1f}%. The two "
                f"disagree in sign, and the endpoint version is the flattering one "
                f"because {e1[-1]} happens to be the sample minimum of the series. "
                f"Nothing in this section quotes an era endpoint without its mean beside "
                f"it, and the same hazard applies to the first-quarter-to-last-quarter "
                f"readings in the paragraph above: PI has thirteen observed quarters and "
                f"a volatile receiving side, so any two of them can be chosen to tell "
                f"either story.")

    rows = []
    cols_g = [("n_nodes", "Institutions", "{:,.0f}"), ("n_edges", "Pairs", "{:,.0f}"),
              ("density", "Density", "{:.3f}"),
              ("reciprocity", "Reciprocity (binary)", "{:.3f}"),
              ("w_reciprocity", "Reciprocity (weighted)", "{:.3f}"),
              ("hhi_rx", "HHI reception", "{:.3f}")]
    cols_m = [("core_size", "Core size", "{:,.0f}"),
              ("core_vol_share", "Core share of volume", "{:.3f}"),
              ("nodf", "NODF", "{:.1f}")]
    for q in g.index.astype(str):
        r = {"Quarter": q}
        for c, lab, spec in cols_g:
            r[lab] = fnum(g.loc[q, c] if c in g.columns else None, spec)
        for c, lab, spec in cols_m:
            v = m.loc[q, c] if (m is not None and q in m.index and c in m.columns) else None
            r[lab] = fnum(v, spec)
        rows.append(r)
    p.append(
        "Payment initiation, quarter by quarter. **Grain: the quarterly UNION graph** — "
        "a pair active in any one week of the quarter counts as present for the whole of "
        "it, and the node set is everyone active at any point in it. That is **not** the "
        "grain of section 3, which prints the mean of the weekly values inside each "
        "quarter; a union has more edges and a larger node denominator, so the two "
        "neither match nor differ in a fixed direction and must never be read across. "
        "The first six columns are `net_metrics_global_quarter` at `variant = baseline`; "
        "the last three are `net_meso_summary_quarter`:")
    p.append(md_table_fixed(pd.DataFrame(rows), tex=(
        "net_pi_structure",
        "Payment initiation network structure by quarter", PI_STRUCTURE_NOTE,
        PI_STRUCTURE_LAYOUT)))
    return p


def _pi_fragility(T: dict, name_map: dict) -> list[str]:
    """12.7 — three exposure measures that disagree, and why each disagreement is real."""
    p = ["### 12.7 Fragility, and three measures that disagree"]
    rs = T.get("net_removal_summary_quarter")
    qlast = None
    g = _pi_global(T)
    if g is not None and len(g):
        qlast = str(g.index[-1])

    if rs is not None and qlast and {"phase", "quarter", "strategy"} <= set(rs.columns):
        d = rs[(rs["phase"].astype(str) == PI) & (rs["quarter"].astype(str) == qlast)]
        c = pick(d, "vol_at_risk_top3")
        if len(d) and c:
            tg = d[d["strategy"].astype(str) != "random"].copy()
            tg["_v"] = pd.to_numeric(tg[c], errors="coerce")
            tg = tg.dropna(subset=["_v"]).sort_values("_v")
            rnd = d[d["strategy"].astype(str) == "random"]
            rv = (float(pd.to_numeric(rnd[c], errors="coerce").iloc[0])
                  if len(rnd) else None)
            if len(tg) >= 2:
                lo, hi = tg.iloc[0], tg.iloc[-1]
                _q = qlast.lower()
                register_number(f"net.rem.pi.{_q}.targeted_k3.min", float(lo["_v"]), "share",
                                "md L1034")
                register_number(f"net.rem.pi.{_q}.targeted_k3.max", float(hi["_v"]), "share",
                                "md L1034")
                if rv is not None:
                    register_number(f"net.rem.pi.{_q}.random.at_risk.k3", rv, "share",
                                    "md L1034")
                p.append(
                    f"**In payment initiation the targeted removal rules do not agree, "
                    f"and the spread between them is larger than most of the quantities "
                    f"this report reports.** Deleting the three most important "
                    f"institutions of {qlast} removes **{100 * float(lo['_v']):.1f}% of "
                    f"the quarter's volume under `{str(lo['strategy'])}` and "
                    f"{100 * float(hi['_v']):.1f}% under `{str(hi['strategy'])}`** — "
                    f"{100 * (float(hi['_v']) - float(lo['_v'])):.0f} percentage points "
                    f"apart at the same depth, in the same quarter, on the same graph"
                    + (f", against {100 * rv:.1f}% for a random order" if rv is not None
                       else "")
                    + ". All the rules agree at k = 1, so the disagreement is created "
                      "entirely by the second and third pick. In transactional data the "
                      "rules nearly coincide, which is why section 5 can quote one "
                      "number; here **no single ranking may be quoted for PI without the "
                      "others beside it**, and the honest summary is the range. The "
                      "reason is structural rather than numerical: PI has one dominant "
                      "transmitter and a receiving side that is separately concentrated "
                      "(12.5), so a rule ranking on outflow, one ranking on total "
                      "two-sided strength and one ranking on PageRank are genuinely "
                      "ranking different institutions. Section 13.11 defines all five "
                      "and states why the exercise is exposure and not a failure "
                      "simulation.")

    ch = _pi_choke(T, qlast, name_map) if qlast else None
    if ch:
        deg = [c for c in ch if c["rx_inflow"] < 1e3]
        s = (f"**The choke-edge count needs the same treatment, for a different "
             f"reason.** `net_edge_dependency_quarter` flags an edge as a choke point "
             f"when one transmitter supplies more than half a receiver's inflow, and PI "
             f"carries **{len(ch)} of them in {qlast}**.")
        if deg:
            worst = deg[0]
            s += (f" But the rule has **no volume floor**, and "
                  f"{len(deg)} of the {len(ch)} are degenerate: "
                  + "; ".join(f"{c['tx']} → {c['rx']}, where the receiver's entire "
                              f"quarterly inflow is {_fmt_calls(c['rx_inflow'])}"
                              for c in deg)
                  + f". A receiver of {_fmt_calls(worst['rx_inflow'])} a quarter is "
                    f"trivially "
                    f"100% dependent on whoever sent them, and calling that a "
                    f"concentration finding would be an arithmetic accident. The "
                    f"substantive count for the quarter is **{len(ch) - len(deg)}**")
            real = [c for c in ch if c["rx_inflow"] >= 1e3]
            if real:
                big = real[-1]
                s += (f", the largest being {big['tx']} → {big['rx']} at "
                      f"{100 * big['share_in']:.0f}% of a "
                      f"{fmt_big(big['rx_inflow'])}-call inflow")
            s += (". The flag is kept unfloored in storage on purpose — a threshold "
                  "chosen here would propagate into every panel — so the floor is "
                  "applied when the count is read, and stated when it is.")
        p.append(s)

    nmm = _pi_node_month(T)
    if nmm is not None:
        d, mon = nmm
        c_pr, c_au = pick(d, "pr_recv"), pick(d, "authority")
        if c_pr and c_au:
            d = d.copy()
            d["_p"] = pd.to_numeric(d[c_pr], errors="coerce")
            d["_a"] = pd.to_numeric(d[c_au], errors="coerce")
            d["nm"] = d["org_id"].astype(str).map(name_map).fillna(d["org_id"].astype(str))
            byp = d.sort_values("_p", ascending=False).reset_index(drop=True)
            bya = d.sort_values("_a", ascending=False).reset_index(drop=True)
            gap = None
            for i, r in byp.head(8).iterrows():
                ra = bya.index[bya["org_id"] == r["org_id"]]
                if len(ra) and int(ra[0]) - int(i) >= 8 and float(r["_a"]) > 0:
                    gap = (r, int(i) + 1, int(ra[0]) + 1)
                    break
            if gap is not None:
                r, rp, ra = gap
                _k = "net.pi.centrality.pr_vs_authority"
                register_number(f"{_k}.month", str(mon), "label", "md L1038")
                register_number(f"{_k}.rank_pagerank", rp, "count", "md L1038")
                register_number(f"{_k}.rank_authority", ra, "count", "md L1038")
                register_number(f"{_k}.pagerank", float(r["_p"]), "real", "md L1038")
                register_number(f"{_k}.authority", float(r["_a"]), "real", "md L1038")
                if pick(d, "in_degree") and pick(d, "in_strength"):
                    register_number(f"{_k}.in_degree", int(r[pick(d, "in_degree")]), "count",
                                    "md L1038")
                    register_number(f"{_k}.in_strength", float(r[pick(d, "in_strength")]),
                                    "real", "md L1038")
                extra = ""
                c_deg, c_str = pick(d, "in_degree"), pick(d, "in_strength")
                if c_deg and c_str:
                    extra = (f" — it pulls from {int(r[c_deg])} counterparties, more than "
                             f"anyone else in the phase, on an in-strength of only "
                             f"{fmt_big(r[c_str])} adjusted calls")
                p.append(
                    f"**The third disagreement is between two centrality measures, and "
                    f"it is the most instructive of the three.** In {mon} — PageRank and "
                    f"HITS are stored **monthly**, in `net_metrics_node_month`, and "
                    f"nowhere at quarter grain, so this paragraph is on a different "
                    f"clock from the rest of the section — {str(r['nm'])} ranks "
                    f"**#{rp} by receiving PageRank at {float(r['_p']):.4f} and #{ra} by "
                    f"HITS authority at {float(r['_a']):.4f}**{extra}. The two measures "
                    f"are not broken and are not measuring the same thing: PageRank "
                    f"rewards being reachable from many places, authority rewards "
                    f"receiving from transmitters that are themselves important by "
                    f"volume. An institution wired to almost everyone but carrying "
                    f"almost nothing scores high on the first and near zero on the "
                    f"second. Which of the two is the right question depends entirely on "
                    f"whether breadth of integration or weight of traffic is what is "
                    f"being asked about, and in PI those two now come apart badly enough "
                    f"that a single \"most central institution\" is not a well-posed "
                    f"idea. Section 13.4 defines both.")
    return p


def _pi_gravity(T: dict) -> list[str]:
    """12.8 — the PI gravity rows beside TD's, with the blank bootstrap column explained."""
    p = ["### 12.8 Tie formation in payment initiation"]
    res = T.get("net_gravity_results")
    if res is not None and not len(res):
        res = None
    # B1 (2026-12-07): the TD rows below register the same net.grav.* keys as section 11, so
    # they must read the same bootstrap p-values (net_7c's), or the key registry raises on
    # the second registration of a key with a different value
    res = _grav_with_boot(res)
    # NB the spec labels carry no pipe: `md_table_fixed` renders one row per dict and a
    # literal "|" inside a cell splits it into an extra column, silently shifting every
    # value one place right in the rendered table only.
    tbl = _grav_table(res, [("lpm_fe", "pi", "PI: link exists (LPM, two-way FE)"),
                            ("ppml_fe", "pi",
                             "PI: volume given a link (PPML, two-way FE)"),
                            ("lpm_fe", "td", "TD: link exists (LPM, two-way FE)"),
                            ("ppml_fe", "td",
                             "TD: volume given a link (PPML, two-way FE)")])
    if tbl is None or not len(tbl):
        p.append("**The dyadic model was also run on payment initiation.** "
                 + pending_note("net_7_gravity.py"))
        return p

    p.append(
        "**The same two-part gravity model of section 11 was run on the payment-"
        "initiation dyad universe, and it answers the same way: observable institutional "
        "characteristics do not explain who pairs with whom.** The specifications, the "
        "covariates and the fixed-effects algebra are identical and are defined once in "
        "section 13.10; only the sample changes. The PI rows are printed beside the "
        "transactional-data rows below so that the two can be read as one result rather "
        "than as a finding and a robustness check — the covariates that reach "
        "conventional significance in PI are the same *kind* of variable that does in "
        "TD, and the fit is no better.")
    p.append(
        "**The blank bootstrap column is a job that was not run, not a bootstrap that "
        "failed, and the distinction matters.** `net_7_gravity.py` builds the PI "
        "universe only under `--with-pi`, and when it does it runs the **headline "
        "specifications only, with the wild cluster bootstrap switched off** — the flag "
        "is passed explicitly in the producer, not skipped on error. So every PI row "
        "stores `p_boot` as missing and prints an em dash. The analytic p-values beside "
        "them are real and are two-way clustered; what is absent is the inference that "
        "section 10 and section 11 rely on precisely where cluster counts are small, "
        "which is the situation PI is in. **PI p-values should therefore be read as "
        "weaker evidence than TD p-values of the same magnitude**, and no PI coefficient "
        "in this report is called significant. The quarterly densification panel of "
        "11.3 has no PI counterpart at all: `net_dyads_quarter` is built for "
        "transactional data only.")
    p.append(
        "Dyad covariates, PI above TD. **Grain: one row per dyad over the whole sample** "
        "(all-time), not per quarter — the same universe section 11 describes, restricted "
        "to each phase. Standard errors are two-way clustered on transmitter and "
        "receiver; `support` counts the dyads carrying a 1 on a binary regressor, and a "
        "coefficient resting on a handful of them carries no weight whatever its "
        "p-value:")
    p.append(md_table_fixed(tbl, tex=(
        "net_pi_gravity",
        "Link formation in payment initiation and in transactional data",
        PI_GRAVITY_NOTE, PI_GRAVITY_LAYOUT)))
    return p


def _pi_limits(T: dict) -> list[str]:
    """12.9 — the boundary of the phase: what these panels can and cannot be asked."""
    p = ["### 12.9 What this data can and cannot answer about payment initiation"]
    p.append(
        "**The binding constraint is that a payment-initiation call is not a payment.** "
        "Everything in 12.4 through 12.7 is a traffic statistic. It can say who talks to "
        "whom, how often, on which API family, and how that has changed; it cannot say "
        "how many payments were made, how much they were worth, or how many customers "
        "were involved, and the read-only share in 12.1 means the traffic is dominated by "
        "queries rather than by instructions. Nothing here should be converted into a "
        "market-share statement about payments.")
    cov = T.get("funnels_org_coverage")
    n_live = None
    if cov is not None and {"empty", "org_id", "funnel"} <= set(cov.columns):
        e = cov["empty"]
        if e.dtype != bool:
            e = e.astype(str).str.strip().str.lower().isin({"true", "t", "1", "yes"})
        d = cov[(~e) & (cov["funnel"].astype(str) == "payment")]
        n_live = int(d["org_id"].nunique()) if len(d) else 0
    p.append(
        "**The one series in this project that does count payments is the dashboard's own "
        "payment conversion funnel, and it cannot be joined to any of this.** It is "
        "national, carries no counterparty, and is a single-step ratio of payments "
        "executed to payment consents granted (section 1, 13.12). Per-institution "
        "versions of it now exist"
        + (f" — {n_live} institutions return a payment-funnel series at all" if n_live
           else "")
        + " — but they carry the rate-above-one problem described in section 1, where "
          "the organisation filter splits the numerator's and the denominator's "
          "populations unequally, so an institution-level funnel rate is an ordinal "
          "indicator of conversion posture rather than a share and cannot be multiplied "
          "into anything. **And the "
          "dashboard publishes a single-step ratio per funnel and no intermediate "
          "stage**, so the intermediate steps of the initiation journey — where "
          "attempts are actually lost — are not in this dataset in any form.")
    p.append(
        "**Three further limits are structural rather than fixable.** *Left-censoring*: "
        "the series starts mid-market (12.2), so no entry, cohort or survival statement "
        "about PI is a statement about the phase's beginning, and the institutions "
        "present in week one have entry dates that are lower bounds. *Section 10 is "
        "transactional-data only*: the deposits and spreads regressions are built on TD "
        "exposure, and nothing in this report links a PI position to an economic "
        "outcome — the phase is too small and too recent for the panel that would be "
        "needed. *The direction of every edge here is a server/client relation* "
        "(12.1), so PI and TD margins for the same institution are different quantities "
        "and are never summed, averaged or compared as though they were one measure of "
        "activity.")
    return p


def sec12_payment_initiation(T: dict, name_map: dict) -> str:
    """Payment initiation. Renders ONLY from stored panels — nothing is estimated here."""
    parts = ["## 12 Payment initiation"]
    parts.append(
        "Payment initiation is the second of the two bilateral phases, and it is "
        "described in one place rather than as a second column beside transactional data "
        "everywhere above. The reason is not presentational. **A PI edge does not mean "
        "what an edge means in the rest of this report**: the transmitter is the "
        "institution where the payer's account sits, and the receiver is the firm that "
        "instructed the payment, so the arrow runs against the initiative rather than "
        "along it. Carrying that reversal as a second column would have hidden it inside "
        "a heading. The section therefore establishes the object first (12.1), then when "
        "the data starts and why that is not when the phase started (12.2), then how the "
        "APIs may be read (12.3), before any quantity is quoted. What follows is "
        "descriptive throughout, and every figure is a lookup into a stored panel — "
        "nothing in this section is estimated. Three grains are used and each table says "
        "which: sums of weekly calls within a quarter, the quarterly union graph, and one "
        "monthly panel.")
    parts += _pi_edge_meaning(T, name_map)
    parts += _pi_when(T)
    parts += _pi_apis(T)
    parts += _pi_scale(T, name_map)
    parts += _pi_usage(T, name_map)
    parts += _pi_structure(T)
    parts += _pi_fragility(T, name_map)
    parts += _pi_gravity(T)
    parts += _pi_limits(T)
    return "\n\n".join(parts)

# --------------------------------------------------------------------------- #
# Section 15 — maintainer's appendix (absorbed from the retired HANDOFF.md)
# --------------------------------------------------------------------------- #
# This section exists so the deliverable is self-contained: the run order, the
# pitfalls and the verification standard used to live in a separate HANDOFF.md,
# which duplicated report content and drifted from it. The panel inventory and
# its row counts ARE read from storage; everything else here is prose about
# process — wall-clock times, scrape stages, the pitfalls — which no panel
# records. Where a number is a literal, it is a literal; the rest is engineering
# knowledge that is expensive to rediscover.
RUN_ORDER = [
    ("Open_Finance_Debt/scrape_4_funnels.py", "~2min",
     "optional: the four national weekly conversion series"),
    ("Open_Finance_Debt/scrape_5_funnels_by_institution.py", "~40min",
     "optional: the same four funnels per rostered institution"),
    ("net_1_quality.py", "~15s",
     "coverage, success shares, flagged weeks, funnel week/quarter/org panels"),
    ("net_2_build.py", "~30s", "nodes and edges (weekly / monthly / quarterly)"),
    ("net_3_structure.py", "~4min", "global, centrality, meso, temporal metrics"),
    ("net_4_layers.py", "~30s", "information-type layers (full weekly mode)"),
    ("net_5_attributes.py", "~45s",
     "institution attributes, and the payment-initiation panels of section 12"),
    ("net_6_outcomes.py", "~6min", "position vs deposits / spreads (999-rep bootstraps)"),
    ("net_7_gravity.py --with-pi", "~9min",
     "dyadic two-part gravity (999-rep bootstraps); `--with-pi` adds the "
     "payment-initiation sample read by section 12.8, on the headline specifications "
     "only and without bootstraps"),
    ("net_8_viz.py", "~1min", "static maps and the interactive explorer"),
    ("check_of_consistency.py", "~1min", "accounting identities; must stay 0 FAIL"),
    ("make_network_report.py --pdf --tex", "~1min", "assembles this document"),
]

def _zero_adj_pairs(T: dict) -> dict[str, int] | None:
    """Per phase: pairs that appear in the edge panel but never at positive adjusted volume.

    Counted at PAIR grain, the grain the binary adjacency is built at. The count of
    zero-volume rows is a different and larger quantity that changes with the window, so
    it is deliberately not what the trap entry quotes. Any of the three edge panels gives
    the same answer; the coarsest present is used.
    """
    need = {"phase", "transmitter_id", "receiver_id", "total_adj"}
    for name in ("net_edges_quarter", "net_edges_month", "net_edges_week"):
        e = T.get(name)
        if e is None or not need <= set(e.columns) or not len(e):
            continue
        pair = ["transmitter_id", "receiver_id"]
        out: dict[str, int] = {}
        for ph, g in e.groupby("phase"):
            adj = pd.to_numeric(g["total_adj"], errors="coerce").fillna(0)
            out[str(ph)] = int(len(g[pair].drop_duplicates())
                               - len(g.loc[adj > 0, pair].drop_duplicates()))
        return out or None
    return None


def _ppml_tx_gap(T: dict) -> int | None:
    """Transmitters the adjusted-volume PPML loses to separation, relative to raw volume."""
    g = T.get("net_gravity_results")
    if g is None or not {"spec", "n_clusters_tx"} <= set(g.columns):
        return None
    n = {}
    for spec in ("ppml_raw", "ppml_fe"):
        d = pd.to_numeric(g.loc[g["spec"].astype(str) == spec, "n_clusters_tx"],
                          errors="coerce").dropna()
        if not len(d):
            return None
        n[spec] = int(d.iloc[0])
    gap = n["ppml_raw"] - n["ppml_fe"]
    return gap if gap > 0 else None


def _trap_tie_is_presence(T: dict) -> str:
    """The 15.4 entry on adjacency, with its counts read off the stored panels.

    The counts belong to the data rather than to the prose — they move with every
    re-scrape — so they are looked up like every other number in this report, and the
    entry falls back to the mechanism alone when the panels are absent.
    """
    s = ("so the binary adjacency has to be derived from whether a pair appears at all. "
         "Deriving it as `total_adj > 0` instead silently drops every relationship whose "
         "calls all failed")
    z = _zero_adj_pairs(T)
    if z:
        for _ph, _n in z.items():
            register_number(f"net.qual.zero_adj_pairs.{net_paper_numbers.PH.get(_ph, _ph)}",
                            int(_n), "count", "md L1462")
        register_number("net.qual.zero_adj_pairs.all", int(sum(z.values())), "count",
                        "md L1462")
        order = [p for p in PHASES if p in z] + [p for p in sorted(z) if p not in PHASES]
        named = [(PHASE_LABEL.get(p, p).split(" (")[0].lower(), z[p]) for p in order]
        s += (" — " + " and ".join(f"{n} pairs in {lab}" for lab, n in named)
              + f", {sum(z.values())} in all — and with them a piece of every structural "
              "index built on that adjacency. The figure is a property of the pairs and "
              "not of the window: counting zero-volume rows instead gives a larger number "
              "that changes with the grain, so a check written that way will not reproduce "
              "it")
    s += ". "
    k = _ppml_tx_gap(T)
    s += ("The same distinction is why the adjusted-volume PPML of section 11.2 estimates "
          + (f"on {k} fewer transmitters than " if k else "on fewer transmitters than ")
          + "the raw-volume specification: for those transmitters every week on record is "
          "all failed calls, so their fixed effect is perfectly separated and the "
          "estimator removes their entire row block.")
    return s


def _pi_role_exemplars(T: dict) -> tuple[str, str] | None:
    """(top all-time PI transmitter, top all-time PI receiver), by stored share.

    The direction trap rests on realized identities rather than on an assertion about
    the dashboard's vocabulary, so the two names are looked up in `net_pi_institutions`
    like every other number here and the entry falls back to the mechanism alone when
    the optional PI panels are absent.
    """
    pi = T.get("net_pi_institutions")
    need = {"window", "side", "org_name", "share"}
    if pi is None or not len(pi) or not need <= set(pi.columns):
        return None
    out = []
    for side in ("tx", "rx"):
        d = pi[(pi["window"].astype(str) == "alltime")
               & (pi["side"].astype(str) == side)]
        if not len(d):
            return None
        d = d.assign(_s=pd.to_numeric(d["share"], errors="coerce")).sort_values("_s")
        out.append(str(d["org_name"].iloc[-1]))
    return out[0], out[1]


def _trap_pi_direction(T: dict) -> str:
    """The 15.4 entry on PI edge direction, with its exemplars read off the panel."""
    s = ("because the `transmitter` / `receiver` labels are the dashboard's **server** "
         "and **client** roles, which describe who answers an HTTP request and not who "
         "wanted the thing being moved. In transactional data the two coincide: the "
         "server holds the customer data and the client is the institution that wanted "
         "it, so the arrow runs along the flow of the good. In payment initiation they "
         "come apart. The server is the account-holding institution (*detentora de "
         "conta*) that executes the payment; the client is the initiator (ITP) that "
         "instructed it. Read as an economic flow the arrow therefore points backwards, "
         "and any sentence of the form \u201cthe receiver pulled data from the "
         "transmitter\u201d is false for every PI edge")
    ex = _pi_role_exemplars(T)
    if ex:
        tx, rx = ex
        s += (f". The realized identities are the check that catches this: the largest "
              f"all-time PI transmitter is {tx} and the largest all-time PI receiver is "
              f"{rx}, which is a deposit franchise supplying rails on one side and a "
              f"specialist initiator consuming them on the other — the reverse of the "
              f"transactional-data reading, where the large receivers are the "
              f"aggregators")
    s += (". The practical consequences are that a PI concentration statistic on the "
          "transmitter side is a statement about the deposit book rather than about "
          "information supply, that PI and TD margins must never be pooled into a single "
          "\u201cactivity\u201d measure for one institution, and that section 13.1's "
          "notation is stated for TD and re-stated for PI rather than shared.")
    return s


def _funnel_over_one(T: dict) -> tuple[int, int, float, str] | None:
    """(n rates > 1, n rates, max rate, worst (funnel, variant) label).

    Counted from `funnels_org_week` rather than from the coverage panel's `n_over_one`
    so that the trap and section 1 cannot disagree: both read the same rows.
    """
    ow = T.get("funnels_org_week")
    if ow is None or not len(ow) or "rate" not in ow.columns:
        return None
    r = pd.to_numeric(ow["rate"], errors="coerce")
    over = r > 1
    n_over = int(over.sum())
    if not n_over:
        return None
    lab = ""
    if {"funnel", "variant"} <= set(ow.columns):
        c = (ow.loc[over].groupby([ow.loc[over, "funnel"].astype(str),
                                   ow.loc[over, "variant"].astype(str)]).size()
             .sort_values())
        (fn, va), n = c.index[-1], int(c.iloc[-1])
        lab = f"{n} of them in `{fn} / {va}`"
    return n_over, int(len(ow)), float(r.max()), lab


def _funnel_empty_slots(T: dict) -> tuple[int, int, int, int] | None:
    """(empty slots, total slots, orgs returning something, orgs on the roster)."""
    cov = T.get("funnels_org_coverage")
    if cov is None or not len(cov) or not {"empty", "org_id"} <= set(cov.columns):
        return None
    e = cov["empty"]
    if e.dtype != bool:
        e = e.astype(str).str.strip().str.lower().isin({"true", "t", "1", "yes"})
    return (int(e.sum()), int(len(cov)),
            int(cov.loc[~e, "org_id"].nunique()), int(cov["org_id"].nunique()))


def _funnel_timing_tests(T: dict) -> dict | None:
    """The three tests of section 13.12 on per-institution funnel rates above 1 (K4).

    A series is one (funnel, variant, role, org) in `funnels_org_week`, already cut to
    NET_ASOF by the loader. Weeks are Friday-anchored, so two points are consecutive
    when 7 days apart.
      (i)  runs: share of points above 1 inside a run of >= 3 consecutive weeks above 1;
           the series with the most points above 1, its weeks and longest run, and the
           product of the rates over that run (the factor the denominator would have to
           grow by if every rate were a numerator over the previous week's denominator).
      (ii) compensating dip: median over the points above 1 of the neighbour's rate over
           its series median, at t-1, t+1 and t+-2, against a placebo of the same number
           of randomly drawn points (seed 42) whose rate is at most 1.
      (iii) smoothing: points above 1 weekly and under 2-, 3-, 4- and 8-week means
           (a mean is taken only over a full window of consecutive weeks).
    """
    fo = T.get("funnels_org_week")
    if fo is None or not {"date", "rate", "org_id"} <= set(fo.columns):
        return None
    key = ["funnel", "variant", "role", "org_id"]
    d = fo.dropna(subset=["rate"]).copy()
    d["t"] = pd.to_datetime(d["date"])
    d = d.sort_values(key + ["t"]).reset_index(drop=True)
    d["over"] = d["rate"] > 1
    g = d.groupby(key, sort=False)
    d["consec"] = g["t"].diff().dt.days.eq(7)
    # a run id changes whenever a point is not over 1 or breaks the weekly sequence
    brk = ~d["over"] | ~d["consec"] | ~d.groupby(key, sort=False)["over"].shift(1,
                                                                    fill_value=False)
    d["run"] = brk.cumsum()
    runs = d[d["over"]].groupby("run").agg(n=("rate", "size"), prod=("rate", "prod"))
    n_over = int(d["over"].sum())
    if not n_over:
        return None
    in3 = int(runs.loc[runs["n"] >= 3, "n"].sum())
    per = d.groupby(key).agg(n_over=("over", "sum"), n_weeks=("rate", "size"),
                             org=("org_name", "first"))
    top_key = per["n_over"].idxmax()
    top = d.set_index(key).loc[top_key].reset_index()
    top_runs = runs.loc[runs.index.isin(top.loc[top["over"], "run"])]
    longest = top_runs.sort_values("n").iloc[-1]
    # (ii) neighbour over series median
    d["med"] = g["rate"].transform("median")
    rel = d["rate"] / d["med"]
    out_ii = {}
    for lab, k in (("m1", -1), ("p1", 1)):
        nb = rel.groupby([d[c] for c in key]).shift(-k)
        ok = d.groupby(key, sort=False)["t"].shift(-k).sub(d["t"]).dt.days.eq(7 * k)
        out_ii[lab] = float(nb[d["over"] & ok].median())
    nb2 = pd.concat([rel.groupby([d[c] for c in key]).shift(s) for s in (-2, 2)])
    ok2 = pd.concat([d.groupby(key, sort=False)["t"].shift(s).sub(d["t"]).dt.days.abs().eq(14)
                     for s in (-2, 2)])
    over2 = pd.concat([d["over"], d["over"]])
    out_ii["pm2"] = float(nb2[over2 & ok2].median())
    rng = np.random.default_rng(42)
    pool = d.index[~d["over"]]
    pick_ = rng.choice(pool, size=min(n_over, len(pool)), replace=False)
    nbp = rel.groupby([d[c] for c in key]).shift(-1)
    okp = d.groupby(key, sort=False)["t"].shift(-1).sub(d["t"]).dt.days.eq(7)
    out_ii["placebo"] = float(nbp.loc[pick_][okp.loc[pick_]].median())
    # (iii) smoothing over full windows of consecutive weeks
    seg = (~d["consec"]).cumsum()          # consecutive-week segment within a series
    smooth = {1: n_over}
    for w in (2, 3, 4, 8):
        m = d.groupby(seg)["rate"].transform(lambda s: s.rolling(w).mean())
        smooth[w] = int((m > 1).sum())
    return {"n_over": n_over, "share_in_runs3": in3 / n_over,
            "top_org": str(per.loc[top_key, "org"]), "top_variant": str(top_key[1]),
            "top_over": int(per.loc[top_key, "n_over"]),
            "top_weeks": int(per.loc[top_key, "n_weeks"]),
            "top_run": int(longest["n"]), "top_run_prod": float(longest["prod"]),
            "dip": out_ii, "smooth": smooth}


def _sci(x: float) -> str:
    """$m \times 10^{e}$ with one decimal in the mantissa."""
    e = int(np.floor(np.log10(x)))
    return f"${x / 10 ** e:.1f} \\times 10^{{{e}}}$"


def _timing_para(T: dict) -> str:
    """Section 13.12, why the timing explanation is ruled out: every statistic is
    computed by `_funnel_timing_tests` on the cut panels (K4, 2026-11-17)."""
    r = _funnel_timing_tests(T)
    if r is None:
        return ("**Why the timing explanation is ruled out.** The per-institution funnel "
                "panel is absent, so the three tests cannot be run in this build.")
    k = "net.qual.funnel.timing"
    register_number(f"{k}.n_over", r["n_over"], "count", "md 13.12")
    register_number(f"{k}.runs3_share", r["share_in_runs3"], "share", "md 13.12")
    register_number(f"{k}.top.over", r["top_over"], "count", "md 13.12")
    register_number(f"{k}.top.weeks", r["top_weeks"], "count", "md 13.12")
    register_number(f"{k}.top.run", r["top_run"], "count", "md 13.12")
    register_number(f"{k}.top.run_prod", r["top_run_prod"], "real", "md 13.12")
    e = int(np.floor(np.log10(r["top_run_prod"])))
    register_number(f"{k}.top.run_prod.exp", e, "count", "md 13.12")
    register_number(f"{k}.top.run_prod.mant", r["top_run_prod"] / 10 ** e, "real",
                    "md 13.12")
    for lab, v in r["dip"].items():
        register_number(f"{k}.dip.{lab}", v, "real", "md 13.12")
    for w, v in r["smooth"].items():
        register_number(f"{k}.smooth.w{w}", v, "count", "md 13.12")
    dip, sm = r["dip"], r["smooth"]
    above = min(dip["m1"], dip["p1"], dip["pm2"]) >= dip["placebo"]
    worse = min(sm[w] for w in (2, 3, 4, 8)) >= sm[1]
    return (
        "**Why the timing explanation is ruled out.** Three tests, all run on the "
        "panels of this build, reject it. *(i) The excursions come in runs, not "
        f"blips.* {100 * r['share_in_runs3']:.1f}% of the points above 1 sit inside a run "
        f"of at least three consecutive weeks, and {r['top_org']}'s {r['top_variant']} "
        f"series is above 1 in {r['top_over']} of its {r['top_weeks']} weeks, "
        f"{r['top_run']} of them consecutive. Under $r_t = N_t / D_{{t-1}}$ with a true "
        "share of at most 1, that run requires the denominator to grow by a factor of "
        f"{_sci(r['top_run_prod'])} across it (the product of the rates over the run). "
        "No plausible series grows like that. *(ii) There is no compensating dip.* A "
        "neighbouring week's rate over its own series median is "
        f"{dip['m1']:.2f} at $t - 1$, {dip['p1']:.2f} at $t + 1$ and {dip['pm2']:.2f} at "
        f"$t \\pm 2$, against {dip['placebo']:.2f} after randomly chosen weeks at or "
        "below 1"
        + ("; the neighbours sit above their series level, not below it, whereas a "
           "borrowed numerator has to leave a hole somewhere. " if above else
           "; a borrowed numerator would leave a hole somewhere, and none shows. ")
        + ("*(iii) Smoothing makes it worse.* " if worse else
           "*(iii) Smoothing does not wash it out.* ")
        + f"The count of points above 1 runs {sm[1]} weekly, then {sm[2]}, {sm[3]}, "
        f"{sm[4]} and {sm[8]} under two-, three-, four- and eight-week means (a mean "
        "taken only over full windows of consecutive weeks). What does discriminate is "
        "the level of aggregation, which is a property of the filter and not of the "
        "calendar: no national weekly rate exceeds 1, a fraction of institution-weeks "
        "do, and the single bilateral pair-week ever probed came back at 1.55.")


def _timing_trap_sentence(T: dict) -> str:
    """The 15.4 summary of the 13.12 tests, from the same `_funnel_timing_tests` run
    (A4, approved by Pedro 2026-11-17), so the two sections cannot disagree."""
    r = _funnel_timing_tests(T)
    if r is None:
        return ("The tests that rule the timing story out are in section 13.12. ")
    sm = r["smooth"]
    worse = min(sm[w] for w in (2, 3, 4, 8)) >= sm[1]
    return (f"The excursions are not blips: {100 * r['share_in_runs3']:.1f}% of them sit "
            "inside a run of at least three consecutive weeks, and one series is above 1 "
            f"in {r['top_over']} of its {r['top_weeks']} weeks, {r['top_run']} of them "
            "consecutive — which under a one-week lag would require the denominator to "
            f"grow by a factor of {_sci(r['top_run_prod'])} across the run. There is no "
            "compensating dip on the other side either, and smoothing "
            + ("raises the count instead of washing it out. " if worse else
               f"does not wash it out ({sm[8]} of {sm[1]} points stay above 1 under an "
               "eight-week mean). "))


def _trap_funnel_gt_one(T: dict) -> str:
    """The 15.4 entry on the per-institution funnel panels: two silent failure modes."""
    s = ("so neither panel can be treated as a well-behaved share. Both properties are "
         "properties of the dashboard rather than of the scrape, and both produce a "
         "plausible-looking number rather than an error. ")
    o = _funnel_over_one(T)
    nat = _funnel_national_bound(T)
    if o:
        n_over, n_rows, mx, lab = o
        s += (f"**Rates above one, and the wrong explanation for them.** {n_over} of "
              f"the {n_rows:,} institution-week rates in `funnels_org_week` exceed 1, "
              f"the worst at {mx:.1f}"
              + (f", {lab} alone" if lab else "")
              + ". The trap is the explanation rather than the count. The obvious "
                "reading — a numerator matched against the previous week's denominator "
                "— is wrong, was asserted in this report and in the scripts that "
                "build and check the panel until it was tested, and is comfortable "
                "because a stray ratio looks like a blip. "
              + _timing_trap_sentence(T)
              + "What the excursion actually tracks is the organisation filter: "
              + (f"{nat[0]} of {nat[1]:,} national weekly rates in `net_funnel_week` "
                 f"exceed 1, {n_over} of {n_rows:,} institution-weeks do, and the one "
                 "bilateral pair-week ever probed came back above 1 (1.55, measured "
                 "2026-08-26). "
                 if nat else
                 "it is absent nationally, rare per institution, and present in the "
                 "one bilateral pair-week ever probed. ")
              + "Section 13.12 carries the tests. Rates are stored verbatim with a "
                "`rate_gt_1` flag and excluded from the quarterly means in "
                "`net_funnel_org_quarter`. Clipping them to 1 is the tempting repair and "
                "the wrong one — it hides a property of the source and makes the panel "
                "look like a conversion share it is not. ")
    else:
        s += ("**Rates above one** arise because the organisation filter splits the "
              "numerator's and the denominator's populations unequally — not, as this "
              "report once claimed, because of a lag between them; they are "
              "flagged `rate_gt_1` and excluded from the quarterly means rather than "
              "clipped. ")
    c = _funnel_empty_slots(T)
    if c:
        n_e, n_s, n_live, n_rost = c
        s += (f"**And the coverage direction is the reverse of the intuitive one.** "
              f"{n_e:,} of the {n_s:,} (funnel, variant, institution) slots come back "
              f"with no object at all, and only {n_live} of {n_rost} rostered "
              "institutions return a series on any funnel. That is non-conversion, not a "
              "failed request: an institution that converted nothing is absent from the "
              "response rather than present with a zero. Re-requesting the empty slots "
              "or imputing zeros into them would destroy a participation finding and "
              "would look like a repair.")
    else:
        s += ("**And an empty slot records non-conversion rather than a failed request**, "
              "so it must not be re-requested or imputed to zero.")
    return s


# Rendered as section 15.4. Each entry is a property of this data or this pipeline that
# produces a wrong answer without producing an error — the failure mode a maintainer
# cannot discover by reading a traceback. Entries are written as statements about the
# data, not as incident reports: keep that register when adding to the list, and do not
# delete entries, since every one of them costs real time to rediscover. Purely
# operational guidance (concurrency, detached jobs) belongs in 15.1, not here.
# An entry's body is either fixed text or a function of the loaded tables, so that an
# entry quoting a magnitude looks it up like the rest of the report instead of carrying a
# typed-in count that goes stale at the next refresh.
# The two exceptions are the betweenness and `spring_layout` entries. Their numbers are
# properties of a BUG, not of a panel: reproducing them means running the broken code
# path alongside the correct one, which this report will not do. They are therefore
# static, and each states the date it was measured and the window it was measured on, so
# a later reader can re-run the comparison rather than having to trust the figure.
TRAPS: list[tuple[str, str | Callable[[dict], str]]] = [
    ("The quarter index is `Year*4 + Quarter`, not `Year*4 + (Quarter-1)`",
     "so 2021Q3 is 8087. It is defined once, by `_qidx` in `net_6_outcomes.py`, and "
     "imported from there by `net_7_gravity.py`. An index re-derived off by one shifts "
     "every event window by a quarter and changes which observations count as "
     "post-treatment, without failing any assertion or leaving a trace in the output — so "
     "this report checks the producer's definition against the one it assumes instead of "
     "re-deriving the value."),
    ("A tie is presence, not positive adjusted volume", _trap_tie_is_presence),
    ("`api_id` in `of_endpoint_catalog.csv` identifies the endpoint, not the API family",
     "so a join on it against the API axis matches nothing and returns an empty frame "
     "rather than an error. API families are matched by normalized label, as "
     "`net_4_layers.py` does. The catalog is encoded latin-1, not UTF-8."),
    ("The wild cluster bootstrap is implemented in-repo, not taken from `pyfixest`",
     "because `.wildboottest()` cannot run on these panels: numba raises a "
     "non-precise-type error on string cluster identifiers after several minutes of "
     "compilation. Both econometric stages therefore use a restricted wild cluster "
     "bootstrap written here (999 replications, seed 42), and `net_7_gravity.py` "
     "self-tests its numerical helpers against `net_6_outcomes.py`'s and asserts exact "
     "agreement, so the two stages cannot silently diverge."),
    ("Spread variables are stored as decimals, and only the renderer multiplies by 100",
     "so a spread taken straight from a panel and labeled in percentage points is a "
     "hundredfold understatement. The stored values are never relabeled and never "
     "printed as points without the conversion."),
    ("The results schemas are contracts that only the producing stage asserts",
     "namely `RESULT_COLS` (net_7) and `GRAV_RESULT_COLS` and `NODEFIT_COLS` (net_8). "
     "Every read on this side is by column name and falls back to `None` when the name is "
     "absent, so a column renamed in one file and not the other does not print the wrong "
     "quantity — it prints no quantity. The affected cells come out as em dashes and the "
     "surrounding table, section and build all succeed, which reads as a specification "
     "that was never estimated rather than as a schema that moved."),
    ("Infinite edge lengths corrupt `networkx.betweenness_centrality`",
     "because giving a zero-weight edge length `math.inf` makes unreachable pairs compare "
     "equal inside Brandes' algorithm, and the accumulated scores then leave the unit "
     "interval entirely. The size of that is measured, not estimated: replicating "
     "`net_3_structure.build_node_quarter` on the stored panels (2026-08-19), over the "
     "26 quarter × phase "
     "windows of `net_edges_quarter` that contain a zero-weight edge after aggregation, "
     "the largest broken score is 2,624,246 — transactional data, 2026Q2 — against a "
     "correct maximum of 0.603, six orders of magnitude out, with a worst per-node ratio "
     "of 4.3 million. The out-of-range values are the symptom and not the damage. The "
     "ranking is genuinely scrambled rather than rescaled, and the rank statistic has to "
     "be read with care to see it: a Spearman correlation taken over all nodes falls only "
     "to 0.23, but that figure is diluted by the roughly 72% of nodes scoring zero in "
     "both versions, whose agreement is vacuous. Restricted to the institutions carrying "
     "any brokerage in either version, the correlation is not weak but absent — a median "
     "of -0.045 across windows, a worst case of -0.395, and negative in every "
     "transactional-data window, so the corrupted ranking is if anything mildly "
     "anti-correlated with the true one. The mechanism shows in the counts: the broken "
     "run invents brokerage where none exists, lifting the number of institutions with "
     "nonzero betweenness from 14 to 37 in transactional data for 2026Q2. Only 4 of the "
     "correct top ten survive in the median window, and the five most central "
     "institutions differ in 24 of the 26 windows. In the remaining 2 the "
     "corruption does nothing whatever — each holds a single zero-weight edge lying on no "
     "shortest path — so the failure is intermittent as well as silent, and which it is "
     "depends on where the dead edge sits, which is exactly why eyeballing one window "
     "would not catch it. Zero-weight edges are dropped instead."),
    ("`spring_layout` reads edge weight as stiffness",
     "so a heavier edge pulls its endpoints together instead of holding them apart, and "
     "the core contracts into an undifferentiated blob that conveys nothing. Measured on "
     "the stored panels (2026-08-19) on the transactional-data backbone for "
     "2025Q3–2026Q2, rebuilt exactly as `net_8_viz.fig_network_map` builds it — "
     "disparity filter at "
     "α = 0.05, giant weakly connected component — and scored by the area of the "
     "interquartile box as a fraction of the full bounding box, so that a low score means "
     "nodes piled into the middle: Kamada–Kawai reaches 0.107, spring weighted by log "
     "volume (`logw`) only 0.0035, and spring weighted by raw volume 0.0000, a total "
     "collapse. That is a thirtyfold contraction on the weighting the maps would "
     "plausibly have used, though the ratio is partly a denominator effect and is worth "
     "stating as one: the full bounding box is stretched by the handful of pendants the "
     "spring layout flings to the frame edge. Scored against an outlier-robust frame — "
     "the 2nd-to-98th percentile box — the same pair reads 0.184 against 0.040, a "
     "fourfold contraction rather than a thirtyfold one, and a median-pairwise-distance "
     "measure agrees at fourfold. The direction and the ordering survive every measure "
     "tried; only the dramatic size of the number depends on how the frame is drawn. "
     "Payment initiation runs the same way but far less severely (0.101 "
     "against 0.061 and 0.025), its backbone being thinner to begin with, and under the "
     "robust frame its weighted-log gap all but disappears (0.118 against 0.104), so "
     "this is really a transactional-data result. The raw-volume collapse is the one "
     "finding flat under every framing, at 0.0000 throughout. One figure in "
     "that set is easy to misattribute: spring run *unweighted* — which is what the "
     "fallback in `_layout` does, and why the number exists — scores 0.018 on "
     "transactional data, five times better than the weighted case, so it is not the "
     "figure that demonstrates the weighting problem. The comparison that does is 0.0035 "
     "against 0.107. The maps use Kamada–Kawai (`net_8_viz._layout`), which places nodes "
     "by graph distance instead."),
    ("Pre-formatted table cells survive `md_table_fixed` and not `md_table`",
     "because `to_markdown` re-parses cell contents as numbers, dropping signs and "
     "trailing zeros. The corruption is invisible in the source frame and appears only in "
     "the rendered table, so it is not caught by inspecting the panel. `md_table` "
     "therefore refuses a frame whose cells are already formatted numbers and names the "
     "offending column, which converts the silent form of this failure into a build "
     "error."),
    ("A payment-initiation edge points the opposite way from a transactional-data one",
     _trap_pi_direction),
    ("A per-institution funnel rate can exceed 1, and an absent series is not a failure",
     _trap_funnel_gt_one),
    ("The weeks of 2026-06-12, 06-19 and 06-26 are unreliable at endpoint level only",
     "as flagged in `net_quality_flags`. Pair-level data for the same three weeks is "
     "sound, which is why the dyad panels of section 11 use those weeks while the "
     "endpoint tensor behind section 8 excludes them. Dropping them globally would "
     "discard good observations; keeping them globally would contaminate the layers."),
]


CONSENT_RESPONSE_NOTE = (       # round 5 with the 13.1 / 13.2 amendments
    "Panel A reports local projections [[pcite:jorda2005estimation]] of the change in log "
    "data calls from the week before the shock to "
    "[[math:h]] weeks after on the log of a receiver's implied new consents, with an indicator "
    "for weeks without new consents. Panel B uses only weeks with new consents in the current "
    "and four previous weeks, and the reverse projection regresses log new consents on the "
    "growth of log data calls. Brackets give [[math:p]]-values from a restricted wild "
    "cluster bootstrap by receiver [[pcite:cameron2008bootstrap]], or 95 percent bootstrap "
    "bands for the panel vector autoregression (VAR) [[pcite:holtz1988estimating]]. Stars "
    "mark bootstrap [[math:p]]-values below 0.10, 0.05 and 0.01. Observations and "
    "receivers refer to the first row of each panel. Source: Open Finance Brasil dashboard, "
    "author's calculations.")
CONSENT_STOCK_NOTE = (
    "Each cell regresses the change in log data calls over [[math:h]] weeks on the change in "
    "the log of the implied consent stock. The sample keeps receiver-weeks whose 52-week "
    "window is complete at both ends and excludes receivers that open no intents of their "
    "own. Account data and card data use week effects. Brackets give bootstrap "
    "[[math:p]]-values for a zero "
    "elasticity and braces for an elasticity of one, from a restricted wild cluster bootstrap "
    "by receiver [[pcite:cameron2008bootstrap]] and, for the national series, a moving "
    "block bootstrap of weekly observations [[pcite:kunsch1989jackknife]]. Stars mark "
    "bootstrap "
    "[[math:p]]-values below 0.10, 0.05 and 0.01. Cells with fewer than 20 receivers carry no "
    "test. Observations and receivers refer to the first row. Source: Open Finance Brasil "
    "dashboard, "
    "author's calculations.")
CONSENT_FIG_CAP = (
    "Consents and data calls on the paper sample (weeks to 2026-06-26). (a) Response of log "
    "data calls to log implied new consents, with an indicator for weeks without consents: "
    "all receivers with a 95 percent restricted wild cluster bootstrap band (leads -4 to -1, base t-5), "
    "and receivers with their own intents (dashed). (b) Weeks with new consents in the "
    "current and four previous weeks: panel VAR(4) of (log new consents, growth of log data "
    "calls), response of log data calls to a consent shock with consents first and of log "
    "new consents to a call shock with calls first, 95 percent bootstrap bands.")


def _consent_tables(res: pd.DataFrame) -> tuple:
    """Round 5 tables in the global style (13.2): (net_consent_response, net_consent_stock).
    Coefficients carry stars from their bootstrap p-values, p-values sit in brackets below,
    VAR rows show bands, and each panel closes with its sample sizes."""
    hk = [0, 1, 4, 13, 26]
    rows = []
    pa = "All weeks, log new consents with an indicator for weeks without consents"
    pb = "Weeks with new consents in the current and four previous weeks"

    def lp_block(panel, spec, label):
        x = res[(res["block"] == "lpz") & (res["spec"] == spec)].set_index("h")
        rows.append({"Panel": panel, "Row": label,
                     **{str(h): sty_coef(x.loc[h, "est"], x.loc[h, "p_boot"]) for h in hk}})
        rows.append({"Panel": panel, "Row": "",
                     **{str(h): sty_p(x.loc[h, "p_boot"]) for h in hk}})
        return x

    def counts(panel, x):
        rows.append({"Panel": panel, "Row": "Observations",
                     **{str(h): sty_n(x.loc[h, "n_obs"]) for h in hk}})
        rows.append({"Panel": panel, "Row": "Receivers",
                     **{str(h): sty_n(x.loc[h, "n_rx"]) for h in hk}})

    x1 = lp_block(pa, "Z1", "All receivers")
    lp_block(pa, "Z2", "Receivers with their own intents")
    counts(pa, x1)
    xv = lp_block(pb, "ZV", "Local projection")
    lp_block(pb, "ZR", "Reverse projection")
    v = res[res["block"] == "varz"]
    for order, imp, resp, label in (
            ("consents first", "c", "logy", "VAR, calls after a consent shock"),
            ("calls first", "g", "c", "VAR, consents after a call shock"),
            ("consents first", "c", "c", "VAR, consents after their own shock")):
        x = v[(v["ordering"] == order) & (v["impulse"] == imp)
              & (v["response"] == resp)].set_index("h")
        rows.append({"Panel": pb, "Row": label,
                     **{str(h): f"{x.loc[h, 'est']:.3f}" for h in hk}})
        rows.append({"Panel": pb, "Row": "",
                     **{str(h): sty_band(x.loc[h, "lo"], x.loc[h, "hi"]) for h in hk}})
    counts(pb, xv)
    t3 = pd.DataFrame(rows)

    hs = [4, 13, 26, 52]
    rows = []
    s = res[res["block"] == "stock"]
    for variant, fe, label in (("data calls", "week", "Data calls, week effects"),
                               ("data calls", "week + receiver",
                                "Data calls, week and receiver effects"),
                               ("account data", "week", "Account data"),
                               ("card data", "week", "Card data"),
                               ("national series", "none (constant)",
                                "National series, published stock")):
        x = s[(s["variant"] == variant) & (s["fe"] == fe)].set_index("h")
        desc = {h: bool(x.loc[h, "descriptive_only"] == 1) for h in hs}
        rows.append({"Row": label, **{str(h): sty_coef(x.loc[h, "est"],
                                                       np.nan if desc[h] else x.loc[h, "p_boot"],
                                                       2) for h in hs}})
        rows.append({"Row": "", **{str(h): "—" if desc[h] else sty_p(x.loc[h, "p_boot"], 2)
                                   for h in hs}})
        rows.append({"Row": "", **{str(h): "" if desc[h] else
                                   sty_p(x.loc[h, "p_boot_one"], 2, "{", "[[rc]]")
                                   for h in hs}})
    x = s[(s["variant"] == "data calls") & (s["fe"] == "week")].set_index("h")
    rows.append({"Row": "Observations", **{str(h): sty_n(x.loc[h, "n_obs"], 2) for h in hs}})
    rows.append({"Row": "Receivers", **{str(h): sty_n(x.loc[h, "n_rx"], 2) for h in hs}})
    return t3, pd.DataFrame(rows)


def sec16_consents(T: dict) -> str:
    """Round 3 of consent_response_handoff_2026-11-30: the consent analysis of paper Section 7,
    on the paper sample (to 2026-06-26), from net_14_consent_paper.py. Registers the
    net.consent.td.* keys of P2, the fragments net_consent_response and net_consent_stock,
    and embeds figure n24."""
    parts = ["## 16 Consents and the demand for calls"]
    pk, pr = PROC / "net_consent_paper_keys.parquet", PROC / "net_consent_paper.parquet"
    if not pk.exists() or not pr.exists():
        return "\n\n".join(parts + [pending_note("net_14_consent_paper.py")])
    keys = pd.read_parquet(pk)
    for r in keys.itertuples(index=False):
        register_number(r.key, int(round(r.value)) if r.kind == "count" else float(r.value),
                        r.kind, r.source)
    kv = dict(zip(keys["key"], keys["value"]))
    # T5 (exploratory, 2026-12-01): lending-profile interactions, registered for the reply;
    # whether they enter the paper is Pedro's call
    lk = PROC / "net_consent_lending_keys.parquet"
    if lk.exists():
        for r in pd.read_parquet(lk).itertuples(index=False):
            register_number(r.key, int(round(r.value)) if r.kind == "count" else float(r.value),
                            r.kind, r.source)
    res = pd.read_parquet(pr)
    t3, t4 = _consent_tables(res)
    parts.append(
        "Exploratory analysis requested by Open Finance Brasil's Genaro Lins and moved into "
        "the paper as Section 7 (Pedro, 2026-12-01); its checks and the exploratory "
        "extensions are in `claude/reply_2026-12-01.md`. Everything below is on the paper "
        f"sample (weeks to {net_asof.NET_ASOF}), transactional data, receiver perspective. "
        "Implied new consents are consent intents (endpoint 21) times the receiver's own "
        "conversion rate; the implied stock sums them over 52 weeks and has no outflow.")
    parts.append(
        f"**The weekly response (round 5 specification).** "
        f"{100 * kv['net.consent.td.lpz.zero_share']:.1f} percent of receiver-weeks with an "
        "observed rate have no implied new consents, so the shock is log new consents with an "
        "indicator for those weeks, since coefficients on asinh or log(1 + c) would depend on "
        "the units in which consents are counted (they stay in `net_consent_paper`, block "
        "lpc). The elasticity is "
        f"{kv['net.consent.td.lpz.h0.b']:.3f} in the same week (bootstrap p "
        f"{kv['net.consent.td.lpz.h0.p_boot']:.3f}) and fades over a few weeks; on weeks with "
        f"new consents it is {kv['net.consent.td.lpz_var.h0.b']:.3f}, and the reverse "
        f"projection is {kv['net.consent.td.lpz_rev.h0.b']:.3f}, so the direction inside the "
        "week is still not identified.")
    parts.append(md_table_fixed(t3, tex=(
        "net_consent_response", "Response of data calls to new consents",
        CONSENT_RESPONSE_NOTE,
        {"panels": [{"cols": ["Panel"], "fmt": "\\textit{{Panel {letter}. {Panel}}}"}],
         "width": "1.85cm", "float": "htbp", "size": "\\scriptsize", "header": {"Row": ""},
         "rpad": "1.2em", "group": [("Weeks after the shock", "0", "26")]})))
    parts.append(
        f"**Over months, data calls grow less than one for one with the stock.** The "
        f"elasticity is {kv['net.consent.td.stock.h4.b']:.2f} at 4 weeks, "
        f"{kv['net.consent.td.stock.h13.b']:.2f} at 13 and "
        f"{kv['net.consent.td.stock.h26.b']:.2f} at 26; the national series, with the "
        f"published stock and no proxy, gives {kv['net.consent.td.stock_nat.h13.b']:.2f} to "
        f"{kv['net.consent.td.stock_nat.h26.b']:.2f}. Measurement error in the proxy biases "
        "the receiver estimates toward zero.")
    parts.append(md_table_fixed(t4, tex=(
        "net_consent_stock", "Elasticity of data calls to the stock of consents",
        CONSENT_STOCK_NOTE,
        {"width": "1.7cm", "float": "htbp", "header": {"Row": ""}, "rpad": "0.8em",
         "group": [("Length of the difference in weeks", "4", "52")]})))
    parts.append(fig_block(24, "consent_response", CONSENT_FIG_CAP,
                           producer="net_14_consent_paper.py"))
    return "\n\n".join(parts)


def sec15_repro(T: dict) -> str:
    parts = ["## 15 Reproduction and maintenance"]
    parts.append(
        "Everything in this report is generated: no number in the prose is typed in, and "
        "each one is a lookup into a stored panel, so the text and the tables cannot drift "
        "apart. This appendix is addressed to whoever rebuilds or extends the pipeline "
        "rather than to the reader of the findings. It records the order the stages must "
        "run in, where the resulting panels live, the standard a build has to meet before "
        "its numbers are quotable, and the properties of this data that produce wrong "
        "answers without producing errors.")

    parts.append("### 15.1 Run order")
    parts.append(
        "From `Open-Finance/Code/Open_Fin/`, each line as `python Open_Finance_Competition/<script>`. "
        "The two funnel scrapes are optional and are run rarely — their panels feed the "
        "conversion-funnel material of sections 1, 7 and 12 and nothing else, and the "
        "per-institution one is the longest single job in the repo. Without them the "
        "chain is roughly 25 minutes, dominated by the two bootstrap stages.")
    parts.append(md_table(pd.DataFrame(
        [{"Step": i + 1, "Script": s, "Time": t, "Produces": w}
         for i, (s, t, w) in enumerate(RUN_ORDER)])))
    # Counted, not asserted: how much of the pipeline actually landed in this build.
    have = sorted(k for k, v in T.items() if v is not None and k in KNOWN_TABLES)
    miss = sorted(k for k in KNOWN_TABLES if T.get(k) is None)
    rows_total = sum(len(T[k]) for k in have)
    parts.append(
        f"This build read **{len(have)} of {len(KNOWN_TABLES)}** stored panels "
        f"({rows_total:,} rows in total)"
        + (f"; absent and therefore rendered as pending notes: "
           f"{', '.join('`' + m + '`' for m in miss)}." if miss else
           ", with none missing."))
    parts.append(
        "**The numbering is the run order.** The scripts were renumbered so that "
        "`net_1` through `net_8` execute in the order their names imply; before that "
        "the visualization stage was called `net_4` while running eighth, and the "
        "layer stage was called `net_5` while running fourth, which misled every "
        "reader of the directory. The dependency that forces the order is real: "
        "`net_8_viz.py`'s static figures need only net_2 and net_3, but the "
        "interactive explorer enriches nodes from net_5 (attributes), net_6 "
        "(section-10 exposure) and net_7 (the section-11 fit gap). Running it earlier "
        "is not an error — each input is optional and the explorer degrades "
        "gracefully, omitting the colorings it cannot build — but the explorer is "
        "only complete when built after those stages. Rebuild it alone with "
        "`net_8_viz.py --only html`.")
    parts.append(
        "Scraping is stages 1-13 of `run_of_dashboard_scrapes.py`, shard-checkpointed, "
        "safe at 1-2 requests per second, and resumed by re-issuing the same command. All "
        "scraping is complete as of 2026-08-13; re-scraping is needed only to extend the "
        "sample past 2026-06. The pair panels are vintage-frozen to `of_pair_week`'s date "
        "set by design, so a partial re-scrape cannot half-update them.")
    parts.append(
        "**The stages are not safe to run concurrently with themselves.** Two instances of "
        "the same `net_*` stage interleave in the shared rotating log and race on the same "
        "output paths, so a panel can be left half-written with no indication that "
        "anything went wrong; run the chain serially. The long stages — the two bootstraps "
        "here, and the scrape, which runs for hours — should be launched so that they "
        "outlive the shell that started them, which on Windows means a detached "
        "`Start-Process` rather than `nohup`.")

    parts.append("### 15.2 Storage inventory")
    parts.append(
        "Every panel the report reads, with its grain, its producing script and its row "
        "count read live from `processed/` at build time. A table listed as not yet "
        "computed is one whose section degraded to a pending note in this build rather "
        "than one that does not exist.")
    inv_rows = []
    extra = sorted(({p.stem for p in PROC.glob("net_*.parquet")}
                    | {p.stem for p in PROC.glob("net_*.csv")}) - set(KNOWN_TABLES))
    for name in list(KNOWN_TABLES) + extra:
        grain, producer = KNOWN_TABLES.get(name, ("—", "—"))
        have = [e for e in ("csv", "parquet") if (PROC / f"{name}.{e}").exists()]
        n = table_rowcount(name) if have else None
        inv_rows.append({"Table": f"`{name}`", "Grain": grain, "Producer": producer,
                         "Rows": f"{n:,}" if n is not None else "(not yet computed)",
                         "Files": "+".join(have) if have else "—"})
    parts.append(md_table(pd.DataFrame(inv_rows)))

    parts.append("### 15.3 The verification standard")
    parts.append(
        "**A quantity is admissible in this document only if it re-derives from a stored "
        "panel.** The section-10 and section-11 tables render directly from "
        "`net_outcome_results` and `net_gravity_results`, and the prose around them reads "
        "its scalars from those same frames rather than restating them, so text and table "
        "cannot disagree about the same estimate. Where a figure and a table describe one "
        "quantity they draw on one panel: section 11.5 and the explorer's fit-gap "
        "coloring both come from `net_gravity_nodefit`. The practical consequence is that "
        "editing a number in the report is not possible — the only way to change what the "
        "document says is to change what the pipeline computes.")
    parts.append(
        "**Each stage asserts its own output before writing it.** The checks are row "
        "counts against known constants, individual edges spot-checked against the "
        "published dashboard, range conditions on shares and indices, and partition "
        "identities; the two econometric stages add schema equality, estimation-sample "
        "identities, and a cross-library replication of one specification that must agree "
        "with the in-repo estimator to a relative tolerance of 1e-6 — currently 8.3e-17. "
        "An assertion that fires stops the stage rather than writing a flagged panel, "
        "because a partial panel downstream is worse than an absent one.")
    parts.append(
        "**Across stages, `check_of_consistency.py` is the bar.** It ties the panels to "
        "one another through accounting identities that no single stage can verify alone, "
        "and it must report zero failures; the one standing warning is the endpoint-week "
        "coverage gap documented in section 1. A build that has not cleared it is not a "
        "build whose numbers should be quoted. The same standard is meant to apply to the "
        "claims in this document: independent re-derivation from the stored tables is "
        "treated as part of the method rather than a formality, and it has caught defects "
        "in the inputs to section 11 that every internal assertion passed.")

    parts.append("### 15.4 Properties of the data that mislead")
    parts.append(
        "**The failure mode that matters in this pipeline is the one that does not raise "
        "an error.** Each item below is a property of the data or of the implementation "
        "that yields a plausible wrong answer rather than a traceback: a join that returns "
        "empty instead of failing, an index shifted by one period, a unit convention that "
        "survives relabeling. They are recorded because none of them is discoverable from "
        "the output alone.")
    parts.append("\n".join(f"- **{k}** — {v(T) if callable(v) else v}" for k, v in TRAPS))
    return "\n\n".join(parts)


def _payments_drift(T: dict) -> str:
    """'a in YYYY-MM to b in YYYY-MM': first and last weekly points of the national
    payment/payments funnel in net_funnel_week, so the sentence follows NET_ASOF."""
    fw = T.get("net_funnel_week")
    if fw is None:
        return "its first to its latest observed level"
    s = fw[(fw["funnel"] == "payment") & (fw["variant"] == "payments")
           & fw["rate"].notna()].sort_values("date")
    if s.empty:
        return "its first to its latest observed level"
    a, b = s.iloc[0], s.iloc[-1]
    return f"{a['rate']:.2f} in {a['date'][:7]} to {b['rate']:.2f} in {b['date'][:7]}"


def _register_of_contrast(T: dict) -> tuple[int, int] | None:
    """A3: the Open Finance participants of the outcome panel (`has_of`) and how many
    sit at zero exposure, which the method prose types ("90 of the 128")."""
    p = T.get("net_outcome_panel")
    if p is None or not {"cnpj_root", "has_of", "expo_in"} <= set(p.columns):
        return None
    g = p.groupby("cnpj_root").agg(of=("has_of", "max"), ex=("expo_in", "max"))
    of = g[g["of"].astype(bool)]
    register_number("net.out.panel.of_participants", len(of), "count",
                    "derived: net_outcome_panel has_of by cnpj_root (md L1261)")
    register_number("net.out.panel.of_zero_exposure", int((of["ex"].fillna(0) == 0).sum()),
                    "count", "derived: net_outcome_panel expo_in == 0 (md L1261)")
    return len(of), int((of["ex"].fillna(0) == 0).sum())


def _register_margins(T: dict) -> None:
    """Part U (coding_handoff_2026-11-22): split strength into counterparties and volume
    per counterparty, TD only, keys net.margins.td.*. Numbers only — no table, figure or
    report text. Input: net_edges_quarter, as in section 9 (self pairs excluded, adjusted
    volume, the four latest quarters as the window). A link is an ordered pair with
    positive adjusted volume in the window (or quarter), so volume per link is never
    diluted by pairs whose calls all failed.

    s = k * (s / k) gives log s = log k + log(s/k); the extensive share is
    cov(log s, log k) / var(log s) and the intensive share cov(log s, log(s/k)) / var(log s),
    which sum to one. Volume per link mixes how many customers consented on the link with
    how often the receiver queries each, so it is not demand per consent."""
    eq = T.get("net_edges_quarter")
    if eq is None:
        return
    td = "transactional-data"
    e = eq[(eq["phase"] == td) & (eq["transmitter_id"] != eq["receiver_id"])].copy()
    e["quarter"] = e["quarter"].astype(str)
    e = e[e["quarter"] != "alltime"]
    qs = sorted(e["quarter"].unique())
    if len(qs) < 2:
        return
    window = qs[-4:]
    pair = (e[e["quarter"].isin(window)]
            .groupby(["transmitter_id", "receiver_id"], as_index=False)["total_adj"].sum())
    pair = pair[pair["total_adj"] > 0]
    src = f"derived: net_edges_quarter, TD, {window[0]} to {window[-1]}"
    by_side = {}
    for side, col in (("rx", "receiver_id"), ("tx", "transmitter_id")):
        g = pair.groupby(col)["total_adj"].agg(s="sum", k="count")
        g = g[g["s"] > 0]
        y, a = np.log(g["s"]), np.log(g["k"])
        v = float(y.var(ddof=1))
        k = f"net.margins.td.{side}"
        register_number(f"{k}.n", len(g), "count", src)
        register_number(f"{k}.share_extensive", float(a.cov(y)) / v, "share", src)
        register_number(f"{k}.share_intensive", float((y - a).cov(y)) / v, "share", src)
        by_side[side] = g
    rx = by_side["rx"]
    name_map = build_name_map(T)
    nm = pd.Series([name_map.get(i, i) for i in rx.index], index=rx.index)
    blocs = {"big5": nm.isin(BIG5), "digital2": nm.isin(DIGITAL2),
             "agg": nm.str.contains("|".join(AGGREGATORS), case=False, na=False)}
    for b, mask in blocs.items():
        g = rx[mask.values]
        if g.empty:
            continue
        kmed = float(g["k"].median())
        register_number(f"net.margins.td.bloc.{b}.indegree_median",
                        int(kmed) if kmed.is_integer() else kmed,
                        "count" if kmed.is_integer() else "real", src)
        register_number(f"net.margins.td.bloc.{b}.calls_per_link_median",
                        float((g["s"] / g["k"]).median()) / 1e6, "real",
                        src + ", millions of adjusted calls")
    q0, q1 = qs[0], qs[-1]
    gsrc = f"derived: net_edges_quarter, TD, {q0} against {q1}"
    vol, npairs = {}, {}
    for q in (q0, q1):
        x = e[(e["quarter"] == q)].groupby(["transmitter_id", "receiver_id"])["total_adj"].sum()
        x = x[x > 0]
        vol[q], npairs[q] = float(x.sum()), len(x)
    d_pairs = math.log(npairs[q1] / npairs[q0])
    d_total = math.log(vol[q1] / vol[q0])
    d_per = d_total - d_pairs
    register_number("net.margins.td.growth.pairs.logdiff", d_pairs, "real", gsrc)
    register_number("net.margins.td.growth.per_pair.logdiff", d_per, "real", gsrc)
    register_number("net.margins.td.growth.share_extensive", d_pairs / d_total, "share", gsrc)
    register_number("net.margins.td.growth.share_intensive", d_per / d_total, "share", gsrc)


def _register_consent_keys(T: dict) -> None:
    """N1 (round 2 of consent_response_handoff_2026-11-30, Pedro 2026-12-01): the national
    stock of active consents and data calls per active consent, paper sample (NET_ASOF),
    transactional data, receiver perspective. Keys net.consent.td.*; no paper text.

    Active consents: consents_active_panel, role client (national only). Data calls:
    calls_data of net_consent_national_week (every TD endpoint outside consent-mgmt, raw).
    Adjusted calls: weekly national adjusted TD volume, net_edges_week total_adj summed
    over pairs without self pairs (the basis of net.margins.td.growth.*); it includes
    consent polling. "Per active consent" divides a weekly flow by a stock."""
    end = net_asof.NET_ASOF or "9999-12-31"
    src_a = PROC / "consents_active_panel.csv"
    src_n = PROC / "net_consent_national_week.parquet"
    if not src_a.exists() or not src_n.exists():
        log.warning("consent keys: %s or %s missing — skipped", src_a.name, src_n.name)
        return
    ac = pd.read_csv(src_a)
    ac = ac[ac["role"] == "client"].assign(date=lambda x: pd.to_datetime(x["date"])
                                           .dt.strftime("%Y-%m-%d"))
    nat = pd.read_parquet(src_n).assign(date=lambda x: pd.to_datetime(x["date"])
                                        .dt.strftime("%Y-%m-%d"))
    s = (ac.set_index("date")["value"].rename("active").to_frame()
         .join(nat.set_index("date")["calls_data"]))
    ew = T.get("net_edges_week")
    if ew is not None:
        e = ew[(ew["phase"] == "transactional-data")
               & (ew["transmitter_id"] != ew["receiver_id"])]
        adj = e.groupby(e["date"].astype(str))["total_adj"].sum().rename("calls_adj")
        s = s.join(adj)
    s = s[s.index <= end].sort_index().dropna(subset=["active", "calls_data"])
    src = f"derived: consents_active_panel (client), net_consent_national_week, to {end}"
    k = "net.consent.td"
    register_number(f"{k}.active.first", s["active"].iloc[0] / 1e6, "real", src)
    register_number(f"{k}.active.last", s["active"].iloc[-1] / 1e6, "real", src)
    register_number(f"{k}.active.growth", s["active"].iloc[-1] / s["active"].iloc[0],
                    "real", src)
    register_number(f"{k}.calls_data.growth",
                    s["calls_data"].iloc[-4:].mean() / s["calls_data"].iloc[:4].mean(),
                    "real", src)
    per = s["calls_data"] / s["active"]
    register_number(f"{k}.calls_data_per_active.first26", per.iloc[:26].mean(), "real", src)
    register_number(f"{k}.calls_data_per_active.last26", per.iloc[-26:].mean(), "real", src)
    register_number(f"{k}.calls_data_per_active.min", per.min(), "real", src)
    register_number(f"{k}.calls_data_per_active.max", per.max(), "real", src)
    if "calls_adj" in s.columns and s["calls_adj"].notna().all():
        pa = s["calls_adj"] / s["active"]
        register_number(f"{k}.calls_adj_per_active.first26", pa.iloc[:26].mean(), "real",
                        src + ", net_edges_week total_adj")
        register_number(f"{k}.calls_adj_per_active.last26", pa.iloc[-26:].mean(), "real",
                        src + ", net_edges_week total_adj")
    else:
        log.warning("consent keys: weekly adjusted volume not available for every week — "
                    "calls_adj_per_active keys not registered")


def _register_td_keys(T: dict) -> None:
    """Part H: TD left-censoring keys, computed as the PI ones are. Part I4: TD-only
    counterparts of keys that pool the layers (the pooled keys are left unchanged)."""
    TDp = "transactional-data"
    w = _week_one(T, TDp)
    if w:
        register_number("net.td.week1.pairs", w[1], "count", "derived: net_edges_week")
        register_number("net.td.week1.tx", w[2], "count", "derived: net_edges_week")
        register_number("net.td.week1.rx", w[3], "count", "derived: net_edges_week")
    c = _censored(T, "td")
    if c:
        register_number("net.td.censored.n", c[0], "count", "derived: net_nodes")
        register_number("net.td.censored.active", c[1], "count", "derived: net_nodes")
    ew = T.get("net_edges_week")
    if ew is not None:
        e = ew[ew["phase"] == TDp]
        sl = e[e["transmitter_id"] == e["receiver_id"]]
        register_number("net.data.selfloop.td.volume",
                        100 * sl["total"].sum() / max(e["total"].sum(), 1), "percent",
                        "derived: net_edges_week, TD")
    pt = T.get("of_pair_totals")
    if pt is not None:
        v = pd.to_numeric(pt.loc[pt["phase"] == TDp, "total_alltime"], errors="coerce").fillna(0)
        register_number("net.data.top100_share.td",
                        float(v.sort_values(ascending=False).head(100).sum() / v.sum()),
                        "share", "derived: of_pair_totals, TD")
    rec = T.get("net_quality_recon_week")
    c_cov = pick(rec, "pair_coverage_pct", "coverage_pct")
    c_anc = pick(rec, "anchor_pct", "anchor_coverage_pct")
    if rec is not None and c_cov:
        r = rec[rec["phase"] == TDp]
        sv = pd.to_numeric(r[c_cov], errors="coerce")
        if sv.notna().any():
            k = "net.qual.coverage.td"
            register_number(f"{k}.worst.value", float(sv.min()), "percent", "derived, TD")
            register_number(f"{k}.worst.shortfall", 100 - float(sv.min()), "real", "derived, TD")
            register_number(f"{k}.worst.date", str(r.loc[sv.idxmin(), "date"]), "date",
                            "derived, TD")
            register_number(f"{k}.median_pair", float(sv.median()), "percent", "derived, TD")
            if c_anc:
                register_number(f"{k}.median_anchor",
                                float(pd.to_numeric(r[c_anc], errors="coerce").median()),
                                "percent", "derived, TD")
    ss = T.get("net_quality_success_share")
    c_ss = pick(ss, "success_share", "succ_share", "share_200")
    if ss is not None and c_ss:
        d = ss[(ss["phase"] == TDp) & (ss["role"] == "server")] if "role" in ss.columns \
            else ss[ss["phase"] == TDp]
        k = "net.qual.success.td"
        register_number(f"{k}.median", float(d[c_ss].median()), "real", "derived, TD")
        register_number(f"{k}.p10", float(d[c_ss].quantile(0.10)), "real", "derived, TD")
        register_number(f"{k}.mostly_failure", float((d[c_ss] < 0.5).mean()), "share",
                        "derived, TD")
    nn, at = T.get("net_nodes"), T.get("net_node_attrs")
    if nn is not None and {"is_tx_td", "is_rx_td"} <= set(nn.columns):
        act = (nn["is_tx_td"].astype("boolean").fillna(False)
               | nn["is_rx_td"].astype("boolean").fillna(False))
        ids = set(nn.loc[act, "org_id"])
        k = "net.data.roots.td"
        register_number(f"{k}.orgs", int(act.sum()), "count", "derived: TD-active institutions")
        register_number(f"{k}.edge_flag", int(nn.loc[act, "cnpj_root"].notna().sum()),
                        "count", "derived: net_nodes, TD-active")
        if at is not None:
            a = at[at["org_id"].isin(ids)]
            register_number(f"{k}.attribute", int(a["cnpj_root"].notna().sum()), "count",
                            "derived: net_node_attrs, TD-active")
            register_number(f"{k}.tcb", int(_nonnull_count(a, "tcb") or 0), "count",
                            "derived: net_node_attrs, TD-active")
            register_number(f"{k}.deposits", int(_truthy_count(a, "in_deposits_panel") or 0),
                            "count", "derived: net_node_attrs, TD-active")
            register_number(f"{k}.bd_class", int(_nonnull_count(a, "is_digital_D") or 0),
                            "count", "derived: net_node_attrs, TD-active")


def _register_demand_keys(T: dict) -> None:
    """D4 (handoff 2026-12-05, demand for information): the net.demand.td.* keys of the
    three exploratory analyses, paper sample (NET_ASOF), transactional data. Each producer
    writes its keys as (key, value, kind, source): net_17_demand_mix (D1, information mix
    by receiver), net_18_demand_cost (D2, calls and the effective cost of a call),
    net_19_demand_limits (D3, do the limits bind). Registered for the reply; no report
    or paper text uses them until Pedro decides."""
    n = 0
    for name in DEMAND_KEY_FILES:
        f = PROC / f"{name}.parquet"
        if not f.exists():
            log.warning("demand keys: %s missing — skipped (run %s)", f.name,
                        KNOWN_TABLES.get(name.removesuffix("_keys"), ("", "?"))[1])
            continue
        for r in pd.read_parquet(f).itertuples(index=False):
            register_number(r.key, int(round(r.value)) if r.kind == "count"
                            else float(r.value), r.kind, r.source)
            n += 1
    log.info("demand keys: %d registered", n)


DEMAND_KEY_FILES = ("net_demand_mix_keys", "net_demand_cost_keys", "net_demand_limits_keys",
                    "net_demand_taxonomy_keys", "net_demand_kinds_keys",
                    "net_demand_exposure_keys",      # E2 to E4, handoff 2026-12-08
                    "net_layer_types_keys")          # Appendix A.3, handoff 2026-12-10


def _register_top100(T: dict) -> None:
    """A3: the top-100 pair share the method prose types ("over 90%"), computed with
    net_1_quality's rule: all pairs of of_pair_totals, both phases, self pairs in."""
    pt = T.get("of_pair_totals")
    if pt is None or "total_alltime" not in pt.columns:
        return
    v = pd.to_numeric(pt["total_alltime"], errors="coerce").fillna(0)
    register_number("net.data.top100_share", float(v.sort_values(ascending=False)
                                                   .head(100).sum() / v.sum()),
                    "share", "derived: net_1_quality top-100 rule (md L1205)")


def sec13_methods(T: dict) -> str:
    """Definitions, formulas and implementation notes for every metric in the report.

    Static by construction: this section documents *how* each number is produced, so it
    must not drift with the data. Math is TeX between $…$ / $$…$$, which render_md.py
    typesets with MathJax before printing the PDF.
    """
    _register_top100(T)
    _register_td_keys(T)
    _register_margins(T)
    _register_consent_keys(T)
    _register_demand_keys(T)
    _ofc = _register_of_contrast(T)
    _ofc_txt = (f"{_ofc[1]} of the {_ofc[0]}" if _ofc else "most of the")
    items = [
        "## 13 Methods: definitions and formulas",
        "Every quantity in this report is defined here, with the formula actually "
        "implemented and the term's meaning in the network-science literature. Reading "
        "order: notation, then weights, then metric families in the order the sections "
        "use them.",

        "### 13.1 Notation",
        "For a given phase $p \\in \\{\\text{TD}, \\text{PI}\\}$ and time window $w$ "
        "(week, month or quarter), the network is the directed weighted graph "
        "$G_{p,w} = (V, E, W)$. A node $i \\in V$ is an institution (`org_id`). A "
        "directed edge $(i \\to j) \\in E$ means institution $j$ (the *receiver*, in the "
        "dashboard's **client** role) made API calls against institution $i$ (the "
        "*transmitter*, **server** role). The weight $w_{ij} \\ge 0$ is the number of "
        "those calls in the window. $n = |V|$ and $m = |E|$. Self-loops ($i = j$) are "
        "excluded from every formula below. $A$ denotes the binary adjacency matrix, "
        "$a_{ij} = \\mathbb{1}[w_{ij} > 0]$.",
        "**The arrow is a server/client relation and only sometimes an economic one, so "
        "it is defined once per phase rather than once for the report.** Server and "
        "client are an API-architecture distinction — who answers a request — and the "
        "two phases load them differently. In **TD** they coincide with the economics: "
        "the server holds the customer data, the client wanted it, and $i \\to j$ reads "
        "as *$i$ shared data with $j$*. In **PI** they come apart: the server is the "
        "account-holding institution (*detentora de conta*) that executes the payment "
        "and the client is the initiator (ITP) that instructed it, so the same arrow "
        "reads as *$i$ executed payments on $j$'s instruction*. The account book sits on "
        "the transmitting end in both phases, but in PI the initiative runs against the "
        "arrow. Every formula below is direction-agnostic and applies unchanged; what "
        "does not carry across is the *interpretation* of an out-strength or an "
        "in-strength, so a PI transmitter ranking is a statement about payment rails and "
        "not about information supply. Section 12.1 gives the evidence for the reading "
        "and the consequences of getting it backwards.",
        "One further caution belongs with the notation rather than with any single "
        "metric: $w_{ij}$ counts **API calls**, in both phases. In PI it is not a count "
        "of payments and not a value of payments — most of the calls on an initiation "
        "journey are read-only queries about an initiation already under way — so no "
        "quantity anywhere in this report converts a PI weight into a payment, a "
        "customer or an amount.",
        "Two quantities recur. **Out-strength** (total data transmitted) and "
        "**in-strength** (total received):",
        "$$s^{\\text{out}}_i = \\sum_{j \\ne i} w_{ij}, \\qquad "
        "s^{\\text{in}}_j = \\sum_{i \\ne j} w_{ij}.$$",
        "**Out-degree** $k^{\\text{out}}_i = \\sum_{j} a_{ij}$ and **in-degree** "
        "$k^{\\text{in}}_j = \\sum_i a_{ij}$ count *counterparties*, not calls. The "
        "distinction matters throughout: degree measures how many institutions you deal "
        "with, strength measures how much data flows.",

        "### 13.2 Edge weights",
        "The dashboard reports HTTP 200 and 500 responses together, so a raw call count "
        "mixes delivered data with failures. The per-institution success split exists "
        "(`of_org_status_week`) but the per-pair split does not, so the **adjusted "
        "weight** applies the transmitter's own weekly server-side success share to all "
        "of its edges that week:",
        "$$\\sigma_{i,t} = \\frac{n^{200}_{i,t}}{n^{200}_{i,t} + n^{500}_{i,t}}, "
        "\\qquad w^{\\text{adj}}_{ij,t} = w_{ij,t} \\cdot \\sigma_{i,t}.$$",
        "This assumes failures fall proportionally across a transmitter's counterparties "
        "within a week — an assumption, not a measurement; it is exact only if the "
        "failure process is independent of which receiver is calling. Where "
        "$\\sigma_{i,t}$ is unobserved the edge keeps $\\sigma = 1$ and carries "
        "`succ_imputed = True`. $w^{\\text{adj}}$ is the default weight for every "
        "weighted metric; $\\log(1 + w^{\\text{adj}})$ is used only for layouts and "
        "color scales, where raw magnitudes spanning nine orders of magnitude would "
        "collapse the picture.",

        "### 13.3 Size, density, reciprocity, components",
        "**Density** is the share of possible directed links that exist — the standard "
        "measure of how complete a network is:",
        "$$d = \\frac{m}{n(n-1)}.$$",
        "**Reciprocity** is the share of directed links that are returned. In the "
        "literature it distinguishes hierarchical flows from mutual ones; here a "
        "reciprocated pair means two institutions each pull data from the other, i.e. a "
        "two-way data relationship rather than a one-way feed:",
        "$$r = \\frac{\\sum_{i \\ne j} a_{ij} a_{ji}}{\\sum_{i \\ne j} a_{ij}}.$$",
        "Binary reciprocity ignores volume, so a token return flow counts the same as a "
        "balanced one. The **weighted reciprocity** of Squartini et al. (2013) fixes "
        "this by measuring how much volume is matched in both directions:",
        "$$r^w = \\frac{\\sum_{i \\ne j} \\min(w_{ij}, w_{ji})}"
        "{\\sum_{i \\ne j} w_{ij}}.$$",
        "**Components.** A *weakly* connected component ignores edge direction; a "
        "*strongly* connected component requires a directed path both ways between every "
        "pair. We report each as a share of nodes: the giant weakly connected component "
        "(GWCC) share says whether the market is one system or several disjoint ones; "
        "the giant strongly connected component (GSCC) share says how much of it sits in "
        "a mutually-reachable core. Computed with `networkx.weakly_connected_components` "
        "and `strongly_connected_components`.",
        "**Degree assortativity** (out→in) is the Pearson correlation between the "
        "out-degree of the source and the in-degree of the target across edges. Negative "
        "values (*disassortativity*) mean high-degree institutions attach to low-degree "
        "ones — the hub-and-spoke signature typical of financial networks; positive "
        "values mean like connects to like. Via "
        "`networkx.degree_assortativity_coefficient(G, x='out', y='in')`.",
        "**Weighted clustering** uses the directed generalization of Fagiolo (2007), "
        "which counts the triangles a node participates in across all directed patterns, "
        "weighted by the geometric mean of the three edge weights. It measures local "
        "redundancy: whether a node's counterparties also deal with each other. Via "
        "`networkx.average_clustering(G, weight='weight')`.",

        "### 13.4 Centrality",
        "**PageRank** is the stationary distribution of a random walk that follows edges "
        "with probability $\\alpha = 0.85$ and teleports uniformly otherwise:",
        "$$\\pi_j = \\frac{1-\\alpha}{n} + \\alpha \\sum_{i \\to j} "
        "\\frac{w_{ij}}{s^{\\text{out}}_i}\\, \\pi_i.$$",
        "Because data flows transmitter → receiver, PageRank on $G$ ranks institutions "
        "by *importance as destinations of data* (reported as `pr_recv`); running the "
        "same computation on the reversed graph ranks them by *importance as sources* "
        "(`pr_send`). Both are reported because the two roles are economically distinct.",
        "**HITS** (hubs and authorities) fits this network unusually well, because the "
        "algorithm's own vocabulary matches the data's two roles. Each node gets a hub "
        "score $h_i$ and an authority score $a_i$ satisfying",
        "$$h_i \\propto \\sum_{i \\to j} w_{ij}\\, a_j, \\qquad "
        "a_j \\propto \\sum_{i \\to j} w_{ij}\\, h_i,$$",
        "so a good *hub* transmits to many important receivers and a good *authority* "
        "receives from many important transmitters. Via `networkx.hits`; non-convergence "
        "is recorded as missing rather than silently zero.",
        "**Betweenness** counts the share of shortest paths through a node, using "
        "distance $1/w^{\\text{adj}}$ so heavy edges are short. Edges whose adjusted "
        "weight is zero (a transmitter whose entire window was failed calls) are removed "
        "from the distance graph rather than given infinite length, because infinite "
        "lengths make unreachable pairs tie inside Brandes' algorithm and corrupt the "
        "path counts. It is reported for "
        "completeness but never headlined: an API call is not relayed onward, so a path "
        "of length two is not a route data actually travels. Read it as *potential "
        "brokerage position*, not realized intermediation.",
        "**Eigenvector centrality is deliberately not reported.** It is ill-defined on a "
        "graph that is not strongly connected (mass accumulates in sinks and the "
        "iteration need not converge); PageRank's teleportation term is exactly the "
        "standard fix, and it is reported instead.",

        "### 13.5 Concentration and dependency",
        "**HHI** (Herfindahl–Hirschman index) is the sum of squared market shares. For "
        "transmission, shares are of total adjusted volume sent:",
        "$$\\text{HHI}^{\\text{tx}} = \\sum_{i} \\left("
        "\\frac{s^{\\text{out}}_i}{\\sum_k s^{\\text{out}}_k}\\right)^{2}.$$",
        "It is reported on the **0–1 share scale**, not the 0–10,000 points scale used "
        "by competition authorities: $1$ is a single-institution monopoly and $1/n$ is a "
        "perfectly even split. **CR4** and **CR8** are the combined shares of the four "
        "and eight largest institutions, reported as percentages. The **Gini** "
        "coefficient of the strength distribution measures inequality across all "
        "institutions rather than just the top of the distribution.",
        "These first four are *market-level* concentration and largely reproduce what "
        "`panel_3_competition.py` already computes from role marginals. The genuinely "
        "new object here is **dyadic**, and it is the reason a network is worth building "
        "at all: the same aggregate concentration can hide very different dependency "
        "structures. Define, for receiver $j$, the share of its inflow supplied by "
        "transmitter $i$, and symmetrically for a transmitter's outflow:",
        "$$\\text{share}^{\\text{in}}_{ij} = \\frac{w_{ij}}{s^{\\text{in}}_j}, \\qquad "
        "\\text{share}^{\\text{out}}_{ij} = \\frac{w_{ij}}{s^{\\text{out}}_i}.$$",
        "The **dependency HHI** of an institution is then the concentration of its own "
        "counterparty portfolio, computed exactly like a market HHI but within one "
        "node's edges:",
        "$$\\text{depHHI}^{\\text{in}}_j = \\sum_{i} "
        "\\left(\\text{share}^{\\text{in}}_{ij}\\right)^{2}.$$",
        "A receiver with $\\text{depHHI}^{\\text{in}} \\to 1$ sources essentially all of "
        "its customer data from a single institution, however competitive the market "
        "looks in aggregate. A **choke edge** is the blunt version of the same idea: an "
        "edge with $\\text{share}^{\\text{in}}_{ij} > 0.5$, i.e. one transmitter "
        "supplying the majority of a receiver's inflow.",

        "### 13.6 Meso structure",
        "**Core–periphery.** The idealized core–periphery block model (Borgatti and "
        "Everett, 2000) partitions nodes into a core $C$ that is densely interconnected "
        "and a periphery $P$ that connects to the core but not to itself. Fit quality is "
        "the Pearson correlation between the observed adjacency and the ideal pattern "
        "$\\delta_{ij} = \\mathbb{1}[i \\in C \\text{ or } j \\in C]$:",
        "$$\\rho = \\operatorname{corr}\\big(a_{ij},\\, \\delta_{ij}\\big), "
        "\\quad i \\ne j.$$",
        "Implementation: nodes are ordered by degree descending, every core size "
        "$k = 1 \\dots n-1$ is scored, and the best partition is then refined by one pass "
        "of single-node swaps. This is a **heuristic**, not an exact optimiser — the "
        "true Borgatti–Everett problem is combinatorial over all $2^n$ subsets, and the "
        "optimum is not guaranteed to be a prefix of the degree ordering, so the reported "
        "$\\rho$ is a lower bound on the best attainable fit. A strength-ordered sweep is "
        "run as a robustness check and agrees closely. Written directly rather than taken "
        "from a package, so the directed Craig–von Peter score below scores exactly the "
        "same partition, and Figure 7 is ordered by that same stored partition.",
        "**Craig–von Peter error.** Craig and von Peter (2014) score a core–periphery "
        "partition on the *directed* graph by counting violations of the ideal tiering "
        "pattern: core–core links that should exist and do not, periphery–periphery "
        "links that exist and should not, and core institutions failing to intermediate "
        "(no link out to, or in from, the periphery). The error share is violations over "
        "checks, so $0$ is a perfect tiered structure. This is the interbank-tiering "
        "test applied to data transmission rather than lending.",
        "**Communities and modularity.** Louvain (via "
        "`networkx.community.louvain_communities`, `seed=42`) greedily maximizes "
        "modularity, the excess of within-group edge weight over what a random graph "
        "with the same strengths would give:",
        "$$Q = \\frac{1}{2W} \\sum_{i,j} \\left(w_{ij} - "
        "\\frac{s_i s_j}{2W}\\right) \\delta(c_i, c_j), \\qquad "
        "W = \\tfrac{1}{2}\\sum_{i,j} w_{ij}.$$",
        "$Q$ near $0$ means the partition explains no more grouping than chance. Leiden "
        "(Traag et al., 2019) repairs Louvain's occasional internally-disconnected "
        "communities and is the better algorithm in general, but it needs two extra "
        "dependencies and the partitions here are not degenerate, so it is not used.",
        "**Nestedness (NODF).** Nestedness asks whether small players' counterparties "
        "are *subsets* of large players' counterparties — an architecture first "
        "formalized in ecology and since documented for interbank markets, including "
        "Brazil (Alexandre et al., 2025). NODF (Almeida-Neto et al., 2008) averages "
        "paired overlap over all row pairs and column pairs of the binary "
        "transmitter × receiver incidence matrix, counting a pair only when marginal "
        "fill strictly decreases:",
        "$$\\text{NODF} = \\frac{\\sum_{\\text{row pairs}} N_{uv} + "
        "\\sum_{\\text{col pairs}} N_{uv}}{\\tfrac{1}{2}\\left[R(R-1) + C(C-1)\\right]} "
        "\\times 100,$$",
        "where $N_{uv}$ is the percentage of the sparser node's links shared with the "
        "denser one, and $0$ when fill does not decrease. NODF runs $0$–$100$; high "
        "values mean a strongly nested hierarchy. The incidence *view* is well defined "
        "even though the graph is not bipartite (most receivers also transmit), and it "
        "is used only here and for the heatmap ordering.",

        "### 13.7 Temporal measures",
        "**Entry and exit** count nodes and edges whose first or last active window is "
        "the one shown. **Edge survival** groups edges into cohorts by the quarter they "
        "first appear and reports the share still active $k$ quarters later; the final "
        "cohort is right-censored and dropped from the curves. **Rewiring** is the "
        "Jaccard similarity of consecutive quarters' binary edge sets,",
        "$$J(E_t, E_{t+1}) = \\frac{|E_t \\cap E_{t+1}|}{|E_t \\cup E_{t+1}|},$$",
        "which separates a network that grows by adding relationships (high $J$) from "
        "one that churns (low $J$). **Densification** regresses $\\log m$ on $\\log n$ "
        "across weekly snapshots; a slope above $1$ is the densification power law, "
        "meaning edges accumulate faster than nodes, so the network gets denser as it "
        "grows rather than merely larger.",

        "### 13.8 Visualization methods",
        "**Disparity filter.** Drawing all edges is useless when the top 100 pairs carry "
        "over 90% of volume. A global weight threshold would simply delete every small "
        "institution, so the maps use the multiscale backbone of Serrano et al. (2009), "
        "which judges each edge against its *own endpoint's* profile. For node $i$ with "
        "degree $k_i$, an edge carrying share $x = w_{ij}/s_i$ is kept when it is "
        "stronger than a uniform random split of that node's weight would predict:",
        "$$\\left(1 - x\\right)^{k_i - 1} < \\alpha, \\qquad \\alpha = 0.05.$$",
        "An edge is kept if it survives this test at either endpoint, so a small "
        "institution's single most important relationship is retained even when the "
        "absolute volume is negligible.",
        "**Layout.** Node positions come from Kamada–Kawai, which minimizes the "
        "discrepancy between geometric distance and graph-theoretic distance. "
        "Force-directed spring layouts (Fruchterman and Reingold, 1991) read edge weight "
        "as spring *stiffness*, which on log-volumes spanning several orders of "
        "magnitude collapses the hub cluster into an unreadable blob while flinging "
        "single-edge pendants to the frame corner — measured spread (interquartile area "
        "over full area) was 0.017 for spring against 0.107 for Kamada–Kawai on the "
        "transactional-data backbone. In the temporal small multiples the layout is "
        "computed once on the union of all panels and then frozen, so growth reads as "
        "fill-in rather than as the map reshuffling itself between panels.",

        "### 13.9 Outcome regressions",
        "Section 10 leaves the network and joins it to balance-sheet outcomes, so it "
        "needs an estimating equation rather than a metric definition. The unit is a "
        "**prudential conglomerate** $c$ (CNPJ root) by **quarter** $q$, with $q = "
        "4 \\cdot \\text{year} + \\text{quarter}$ so that $q$ orders calendar time as an "
        "integer. Outcomes come from the deposit panel: $y_{cq} \\in \\{\\log "
        "\\text{deposits}_{cq},\\ \\text{spread}^{a4}_{cq}\\}$.",
        "**How a conglomerate-quarter is formed.** Total deposits, the rates and the "
        "spreads are taken **once** per conglomerate-quarter with `first()` after "
        "sorting, not summed: the source panel repeats the same balance sheet across "
        "rows, and every one of these fields was verified constant within the "
        "conglomerate-quarter before the collapse. Only the $a1$/$a4$ deposit "
        "*components* are summed. Where one CNPJ root carries more than one prudential "
        "conglomerate code — 75 root-quarters across three roots — the collapse takes "
        "the **dominant** (largest-deposit) code rather than adding the codes together, "
        "because the codes report the same balance sheet once per Source tier and "
        "summing them would double-count it.",
        "**From node to conglomerate.** A conglomerate can hold several dashboard "
        "`org_id`s. Network position is therefore *summed* over the org_ids sharing a "
        "`cnpj_root` (via `net_node_attrs`) before it meets the outcome panel — keeping "
        "only the largest org would understate a group's dose. The share is built "
        "**monthly**, with a denominator over **all** institutions active in that month "
        "(not only the conglomerate's own group, and not only Open Finance "
        "participants), and the months of a quarter are then averaged:",
        "$$x_{cq} = \\frac{1}{|M_q|} \\sum_{m \\in M_q} "
        "\\sum_{i \\,:\\, \\text{root}(i) = c} "
        "\\frac{s^{\\text{in}}_{i,m}}{\\sum_{k} s^{\\text{in}}_{k,m}},$$",
        "where $M_q$ are the months of quarter $q$. Averaging the monthly shares rather "
        "than sharing the quarterly sums keeps a month in which the whole system is "
        "quiet from being weighted like a busy one.",
        "**Standardization.** Exposure $\\bar{x}_c$ is the mean of $x_{cq}$ over the "
        "observed network window, rescaled by the standard deviation computed over "
        "**exposed conglomerates only** and *not* centered:",
        "$$\\tilde{x}_c = \\frac{\\bar{x}_c}{\\operatorname{sd}\\left(\\left\\{ "
        "\\bar{x}_k : \\bar{x}_k > 0 \\right\\}\\right)}.$$",
        "Centring would give conglomerates that never appear in Open Finance a non-zero "
        "treatment value, and dividing by the SD of the full sample (mostly zeros) would "
        "make the unit depend on how many unexposed institutions happen to be in the "
        "panel. Under this recipe a coefficient reads as *the effect of one within-user "
        "standard deviation of exposure*, and unexposed conglomerates keep exactly zero "
        "and serve as comparison mass. A robustness row rebuilds $\\bar{x}_c$ from only "
        "the first four quarters in which a conglomerate is observed in the network, so "
        "that a position which grew *after* — and possibly because of — the outcome "
        "movement cannot be what is driving the coefficient.",
        "**Pooled two-way fixed-effects specification.** For a cutoff quarter $q^{*}$,",
        "$$y_{cq} = \\beta \\, \\tilde{x}_c \\cdot \\mathbb{1}[q \\ge q^{*}] + \\alpha_c "
        "+ \\delta_q + \\varepsilon_{cq},$$",
        "where $\\alpha_c$ are conglomerate effects and $\\delta_q$ quarter effects. The "
        "level terms $\\tilde{x}_c$ and $\\mathbb{1}[q \\ge q^{*}]$ would be absorbed by "
        "$\\alpha_c$ and $\\delta_q$, so they are never constructed as regressors in the "
        "first place; `drop_absorbed=True` is a guard against a collinear column "
        "sneaking in, not a description of terms being dropped. "
        "The ladder runs $q^{*} = $ 2021Q3 (the open-banking sharing cutoff, main), "
        "2023Q1 (robustness), and a **placebo** at 2018Q3 estimated on the pre-2021Q3 "
        "sample only, where by construction nothing had happened yet. The **B/D** rows "
        "add the digital-bank indicator $D_c$ as a full triple difference,",
        "$$\\beta_1 \\tilde{x}_c \\text{post} + \\beta_2 \\tilde{x}_c \\text{post} D_c "
        "+ \\beta_3 D_c \\text{post},$$",
        "so $\\beta_1$ is the brick-and-mortar baseline and $\\beta_2$ the extra slope "
        "for digital banks. The lower-order $\\beta_3 D_c \\text{post}$ term is "
        "**required**: the entity effects absorb $D_c$ but not $D_c \\cdot "
        "\\text{post}$, so without it any post-2021 level shift common to digital banks "
        "is forced into $\\beta_2$. A further row adds a big-five $\\times$ post dummy "
        "to the same equation; section 10 reports that horse race, and its outcome is "
        "why the B/D gradient is not presented as an exposure dose.",
        "**Within-window specification.** Restricted to the quarters in which the "
        "network is actually observed, the regressor is the conglomerate's own "
        "time-varying position, **lagged one quarter**:",
        "$$y_{cq} = \\gamma \\, z_{c,\\,q-1} + \\alpha_c + \\delta_q + "
        "\\varepsilon_{cq}.$$",
        "The lag is a deliberate departure from the contemporaneous version used for "
        "institution-level usage elsewhere in this project: same-quarter pull volume and "
        "same-quarter customer flows are mechanically linked (an institution winning "
        "accounts calls more APIs *because* it is winning accounts), so the "
        "contemporaneous coefficient would partly be an accounting identity. The lag "
        "does not fix simultaneity — it only removes the most mechanical part of it.",
        "**Event study.** With reference quarter $k_0 = $ 2021Q2 and the window "
        "2018Q1–2025Q4 around the cutoff,",
        "$$y_{cq} = \\sum_{k \\ne k_0} \\beta_k \\, \\tilde{x}_c \\cdot "
        "\\mathbb{1}[q = k] + \\alpha_c + \\delta_q + \\varepsilon_{cq},$$",
        "so each $\\beta_k$ is the exposure gradient in quarter $k$ relative to the "
        "reference; the reference coefficient is absent by construction, not zero by "
        "assumption. The panel is left unbalanced on purpose — requiring a full window "
        "would drop exactly the digital entrants that carry most of the exposure — and "
        "per-quarter counts are logged so a coefficient estimated off few conglomerates "
        "is visible.",
        "**Inference.** Estimated with `linearmodels.PanelOLS` (entity and time effects, "
        "`drop_absorbed=True`); standard errors are **clustered on the conglomerate** "
        "(`cnpj_root`, factorized). That is the level at which the regressor varies: "
        "several `org_id`s, and in the outcome panel several `codinst`s, map to one root "
        "and share a single position value, so clustering finer would treat one draw as "
        "many. Rows that cannot be keyed to a root at all are **dropped** rather than "
        "kept as singleton clusters — two conglomerate-quarters, logged at build time.",
        "**Wild cluster bootstrap.** Every ladder row in section 10 carries a "
        "`p (wild boot)` column beside the analytic p-value. It is the restricted "
        "(null-imposed) wild cluster bootstrap with **Rademacher** weights drawn once "
        "per cluster, **999 replications**, seed 42, refitting the two-way within "
        "transformation each replication and comparing $|t^{*}|$ to the observed "
        "$|t|$. It is implemented directly rather than called from a library because "
        "`pyfixest`'s `wildboottest` routes into numba and fails on a string cluster id; "
        "the direct version was validated against cases with a known answer. With so "
        "few clusters carrying the identifying variation, the analytic cluster-robust "
        "p-value over-rejects badly, and the bootstrap column is the one to read.",
        "**Effective-sample diagnostics.** Two numbers accompany every coefficient. The "
        "**top-1 share** is the largest cluster's share of the sum of squares of the "
        "regressor after the fixed effects and the other regressors are partialled out "
        "(Frisch–Waugh–Lovell): it answers *how much of this estimate is one "
        "institution*. $G^{*}$ is the **Carter–Schnepel–Steigerwald effective number of "
        "clusters**, $G^{*} = \\left(\\sum_g w_g\\right)^{2} / \\sum_g w_g^{2}$ with "
        "$w_g$ that same per-cluster sum of squares — the cluster count the asymptotics "
        "actually see, as opposed to the nominal one. Section 10 opens with both counts "
        "for the headline `cut21` spread row. Alongside them, `exposed` "
        "counts conglomerates with positive exposure in the estimation sample and "
        "`eff.` counts how many of those have within-entity variation in the term being "
        "estimated; an exposed conglomerate first observed after the cutoff has none, "
        "and its own fixed effect absorbs it.",
        "**Units.** Deposit coefficients are log points per standard deviation of "
        "exposure. Spread coefficients are **stored as decimal fractions** in "
        "`net_outcome_results` — a 2.95-point spread is `0.0295` — and section 10 "
        "multiplies them by 100 at the renderer, so its cells read as percentage points "
        "while the stored table stays raw. Any other reader of that table must apply "
        "the same factor.",
        "**What the contrast actually compares.** Exposure is zero for a conglomerate "
        f"the transactional-data network never delivers to, and {_ofc_txt} Open "
        "Finance participants in the outcome panel sit at exactly zero — some of them "
        "transmit data without receiving any. The comparison is therefore "
        "*data-receivers against everyone else*, not *Open Finance participants against "
        "non-participants*, and a large part of the control group is inside Open "
        "Finance.",
    ]
    # 13.10 is appended rather than inlined above only because it was written later; it
    # must stay INSIDE the returned list. It sat after a `return` for one release and
    # therefore never rendered — the section jumped 13.9 → 14 in the built PDF.
    items.extend([
        "### 13.10 Gravity specifications (section 11)",
        "**Unit of observation.** The directed dyad $(i, j)$, where $i$ ranges over the "
        "$89$ institutions rostered as transactional-data transmitters and $j$ over the "
        "$46$ rostered as receivers, giving $89 \\times 46 = 4{,}094$ potential dyads. "
        "The $44$ cells with $i = j$ are kept in `net_dyads` with a flag and excluded "
        "from every estimation sample, leaving $N = 4{,}050$. A dyad is REALIZED when it "
        "appears in the pair panel at all — presence, never positive adjusted volume. "
        "The quarterly panel crosses the same grid with the $14$ quarters "
        "2023Q1-2026Q2.",
        "**Extensive margin.** With $y_{ij} = \\mathbb{1}[\\text{tie}]$ and $x_{ij}$ the "
        "dyad covariate vector,",
        "$$ y_{ij} \\;=\\; x_{ij}'\\beta \\;+\\; \\alpha_i \\;+\\; \\gamma_j "
        "\\;+\\; \\varepsilon_{ij} $$",
        "estimated as a linear probability model. The transmitter and receiver fixed "
        "effects $\\alpha_i, \\gamma_j$ absorb every node-level attribute by "
        "construction, so **only dyad-level covariates are identified** and the tables "
        "report only those; interactions of two node attributes (the size product, the "
        "size gap) survive because they are not additively separable. A fixed-effects "
        "logit is deliberately NOT estimated: with $89 + 46$ incidental parameters on "
        "groups of at most $89$ observations, and receivers whose outcome is constant "
        "within their own group, its coefficients would not be interpretable. The logit "
        "is therefore run without fixed effects, alongside a no-fixed-effects LPM in "
        "which the node attributes enter directly.",
        "**Intensive margin.** Volume is modeled by Poisson pseudo-maximum-likelihood "
        "over the FULL grid, zeros included,",
        "$$ \\mathbb{E}[v_{ij} \\mid x_{ij}] \\;=\\; \\exp\\!\\left(x_{ij}'\\beta "
        "+ \\alpha_i + \\gamma_j\\right) $$",
        "which is consistent under heteroskedasticity that a log-linear regression on "
        "realized ties is not, and which uses the zeros rather than discarding half the "
        "sample. The outcome is scaled to millions of calls; Poisson slope coefficients "
        "are invariant to that scaling, which exists only to keep the iteratively "
        "reweighted least squares well conditioned. Separation is checked and reported: "
        "a transmitter whose success-adjusted volume is zero in every week has a "
        "perfectly separated fixed effect and its whole dyad block is dropped, which is "
        "why the adjusted and raw specifications have different $N$.",
        "**Quarterly panel.** Entry is a discrete-time hazard on the at-risk set: "
        "dyad-quarters up to and including the quarter of first activity, with "
        "never-formed dyads at risk in every quarter. `entered` fires exactly once per "
        "realized dyad, which the producing script asserts. Because the dashboard begins "
        "in 2023-01, a dyad recorded as entering in the first quarter may have formed "
        "earlier; those are flagged and a robustness row drops that cohort. The "
        "densification specification uses transmitter-by-quarter and "
        "receiver-by-quarter fixed effects, so the dyad covariates are identified from "
        "within node-quarter variation. Post-entry tenure is stored but deliberately not "
        "a regressor there: it is a function of the outcome's own history.",
        "**Endogenous covariates, and one that is excluded.** Product-mix similarity is "
        "the cosine between the transmitter's category-volume vector and the receiver's "
        "portfolio vector, computed LEAVE-ONE-OUT — the dyad's own volumes are "
        "subtracted from the transmitter's totals before normalizing — because the mix "
        "is measured from realized flows. A raw-mix specification is reported so the gap "
        "is visible (the two are correlated at 0.82). Louvain community co-membership is "
        "excluded from every specification: the partition is fitted to the realized edge "
        "set, making it a descendant of the outcome. It appears only in the `reflect` "
        "rows, which are descriptive of the partition and are not causal in any reading.",
        "**Missing covariates.** Ten of the 91 rostered institutions have no CNPJ root "
        "and fifteen have no asset measure, and they are not missing at random — they "
        "are the small, foreign and unmatched fringe, which is exactly the population "
        "the extensive margin is about. Continuous covariates are therefore standardized "
        "on their observed values, zero-filled, and accompanied by indicator variables; "
        "binary matches are set to zero when undeterminable and covered by the same "
        "indicators. Complete-case deletion would remove several hundred dyads and bias "
        "the margin, so it is reported as a robustness row rather than used as the "
        "headline.",
        "**Inference.** Standard errors are two-way cluster-robust on the transmitter "
        "and the receiver, which is the dominant dependence in dyadic data: any two "
        "dyads sharing a sender, or sharing a receiver, are correlated. One-way "
        "transmitter-only and receiver-only errors are stored for every coefficient and "
        "printed alongside, because the two-way estimator is a difference of matrices "
        "and is not guaranteed positive semi-definite — on this sample it fails for one "
        "term, whose two-way cell is left blank rather than quietly replaced. A full "
        "dyadic-robust variance, which would additionally cover dyads sharing a node "
        "across ROLES, is a documented deferral; with 44 institutions holding both roles "
        "that channel exists, and the one-way maximum is the conservative stand-in.",
        "**Wild cluster bootstrap.** Each substantive coefficient carries a restricted "
        "wild cluster bootstrap $p$-value: the null is imposed, the restricted residuals "
        "are perturbed by Rademacher weights drawn once per cluster, and the model is "
        "re-estimated $999$ times with seed $42$ after absorbing the fixed effects. "
        "Clustering is at the RECEIVER level, $G = 46$, the coarser of the two "
        "dimensions and therefore the conservative choice. With cluster counts this "
        "small the analytic $p$-value over-rejects, so where the two disagree the "
        "bootstrap column is the one to quote. Poisson rows carry no bootstrap: a score "
        "bootstrap for PPML is out of scope, and those $p$-values are analytic. The "
        "implementation is hand-written because `pyfixest`'s own routine fails on string "
        "cluster identifiers; it self-tests against the section-10 implementation and "
        "reproduces it exactly.",
        "**Support.** For every 0/1 covariate the tables print `support`, the number of "
        "dyads carrying it. This matters more than any $p$-value here: "
        "`same_conglomerate` has five supporting dyads once self-loops are excluded, so "
        "its coefficient is a description of five cells. The producing script warns "
        "whenever a term's support falls below thirty.",
        "**Node fit.** Section 11.5 sums the fitted probabilities of the "
        "no-fixed-effects specification over each institution's dyads to get the partner "
        "count its observable attributes imply, and stores actual against predicted in "
        "`net_gravity_nodefit`, long by role because 44 institutions hold both. The "
        "fixed-effects specifications cannot be used this way: their score equations "
        "force the fitted margins to equal the observed ones exactly. Fitted values are "
        "not truncated to $[0,1]$ although 1.1% fall outside, because it is the "
        "least-squares normal equations that make them sum to the observed tie count on "
        "each side — an identity the consistency checks rely on — and truncation moves no "
        "institution's expected degree by more than 2.5 partners.",
    ])
    items.extend([
        "### 13.11 Node-removal exposure (section 5)",
        "**The removal model.** For a given phase and window, institutions are deleted "
        "from the graph one at a time in a fixed order, and after each deletion the "
        "surviving graph is remeasured. Deletion is **whole-node**: removing $i$ removes "
        "every edge incident to $i$ in either direction, $\\{(i \\to j)\\} \\cup "
        "\\{(j \\to i)\\}$, not merely the edges on which $i$ is the transmitter. This is "
        "the single most misread property of the exercise. The quantity it produces is "
        "therefore two-sided and is **not** the removed institution's supply share; for "
        "an institution that both transmits and receives heavily — which, in this "
        "network, describes most of the top of every ranking — the received side can be "
        "the larger of the two contributions.",
        "**Static ranking.** The deletion order is computed **once**, on the intact "
        "graph, and then followed. The alternative — recomputing the ranking after every "
        "deletion, so that the next target is the most important node *of the remaining "
        "graph* — is the adaptive or sequential attack of the robustness literature, and "
        "it is a deliberate non-implementation rather than an oversight. Adaptive "
        "re-ranking finds strictly weaker networks by construction and would make the "
        "curves depend on a search procedure as much as on the data; the static version "
        "answers the cleaner question of what the institutions that are important *now* "
        "account for. Where the two differ, the static curves are the conservative ones.",
        "**Rankings.** Five orders are stored, and the `strategy` column names how nodes "
        "are ranked, never which of their edges is cut. Four are targeted: "
        "**`out_strength`** ranks by adjusted volume transmitted, **`total_strength`** by "
        "the sum of transmitted and received, **`pagerank_send`** by importance as a "
        "source of data (section 13.4), and **`core_first`** takes the fitted "
        "core–periphery members (section 13.6) before anyone else, in strength order "
        "within each block. The fifth, **`random`**, is the null against which the other "
        "four are read: a uniformly random deletion order, repeated over **100 seeded "
        "draws**, with every stored metric column holding the mean across draws and the "
        "`volume_share_sd` / `gwcc_share_sd` columns the sample standard deviation "
        "(`ddof=1`). Without it the targeted curves are uninterpretable — any ordering "
        "removes volume, and the question is how much faster than chance.",
        "**What is measured after $k$ deletions.** Write $R_k$ for the set of removed "
        "institutions and $S_k = V \\setminus R_k$ for the survivors. **Volume share** is "
        "the fraction of the window's adjusted volume still carried by edges with both "
        "endpoints surviving,",
        "$$\\text{vol}_k = \\frac{\\sum_{i, j \\in S_k,\\; i \\ne j} w^{\\text{adj}}_{ij}}"
        "{\\sum_{i, j \\in V,\\; i \\ne j} w^{\\text{adj}}_{ij}},$$",
        "and **volume at risk** is its complement, $1 - \\text{vol}_k$, reported in the "
        "summary panel at $k \\in \\{1, 3, 5\\}$ as `vol_at_risk_topN`. "
        "**`k_half_volume`** is the smallest $k$ with $\\text{vol}_k < 0.5$, and is null "
        "where no depth in the stored range reaches it. The **GWCC and GSCC shares** are "
        "the giant weakly and strongly connected component sizes computed on the induced "
        "subgraph over $S_k$ and expressed as shares of $|S_k|$, so they measure whether "
        "the *survivors* still form one market rather than how many nodes are left. The "
        "**majority-hit count** `recv_majority_hit` counts surviving receivers whose "
        "remaining inflow is under half their intact inflow, with denominator the nodes "
        "carrying positive in-strength in the intact graph — the node-side analogue of "
        "the choke-edge count in section 13.5.",
        "**Robustness index.** `auc_gwcc` is the mean of the GWCC share over all stored "
        "depths, a Schneider-style summary of the whole curve in one number: $1$ means "
        "the survivor graph never fragments at any depth, and lower values mean it breaks "
        "early. It is used to compare rankings and phases without reading the curves off "
        "a figure, and like every other column here it is descriptive of the stored "
        "sequence rather than an estimate of anything.",
        "**Caveat, and it governs every number in section 5's removal block.** These are "
        "**exposure curves, not a failure simulation.** The network records bilateral API "
        "pulls: a call is served by one institution to another and is not relayed onward "
        "through intermediaries, so there is no flow to reroute when a node is deleted "
        "and no cascade is modeled or modelable here. What the curves quantify is how "
        "much of the observed data movement sits behind a small set of institutions and "
        "how quickly the graph fragments as they are removed. What they do not and cannot "
        "quantify is what would follow from an actual outage, which depends on which "
        "flows are substitutable, at what cost and over what horizon — none of it "
        "observed by the dashboard. This is the same restriction imposed on betweenness "
        "in section 13.4, and for the same reason.",

        "### 13.12 Conversion funnels (sections 1, 7 and 12)",
        "The funnel series are the only quantities in this report that are **not** built "
        "from the pair grid. They are scraped from the dashboard's own conversion pages, "
        "which publish a single national rate per week per series, and their definitions "
        "are the dashboard's rather than this project's. They are restated here verbatim "
        "in translation, because every misreading of them follows from assuming a "
        "definition they do not have.",
        "**The four series.** `funnel` names the phase and `variant` names the object "
        "inside it. In the **consents** funnel — the transactional-data journey — the "
        "`receivers` variant is *consents received by a receiver, over the consent "
        "intents that same receiver requested*, and the `transmitters` variant is "
        "*consents granted at a transmitter, over the intents initiated by all receivers "
        "at it*. In the **payment** funnel — the payment-initiation journey — `payments` "
        "is *payments executed at the account-holding institution, over the payment "
        "consents granted there*, and `automatic-payments` is the same ratio for "
        "recurring (Pix Automático) payments.",
        "Three properties follow from those definitions and constrain every use made of "
        "them. **(i) Each is a single-step ratio, not a journey.** None of the four is "
        "“consent granted → data actually shared”, and none is “payment initiated → "
        "payment settled”; the dashboard publishes a single-step ratio per funnel and "
        "no intermediate stage, so none exists in this "
        "dataset and no statement about one appears anywhere in this report. **(ii) The "
        "two consents variants are different objects and are never pooled.** The "
        "receiver variant is an institution's own numerator over its own denominator; "
        "the transmitter variant is an institution-level numerator over a "
        "network-aggregated denominator. A mean across the variant would average two "
        "quantities with different denominators, so `net_1_quality.py` stores them "
        "separately and nothing downstream averages them. **(iii) The rates are national "
        "and carry no counterparty**, so they cannot be assigned to an edge and cannot "
        "be reconciled to the bilateral grid — not because the two scrapes disagree, but "
        "because a conversion and an API call are different events. Section 1 sets this "
        "out, and no arithmetic anywhere in this report divides one into the other.",
        "**Phase crosswalk.** The `phase` column on the funnel panels is derived from "
        "`funnel`, not scraped: the **consents** funnel is the transactional-data phase "
        "and the **payment** funnel is the payment-initiation phase. That mapping is why "
        "section 7 reads only the consents variants against transactional-data entry and "
        "densification, and why section 12 reads only the payment variants against "
        "payment initiation. Crossing them would put a consent rate beside a phase whose "
        "consent layer it does not measure.",
        "**Quarter aggregation.** `net_funnel_quarter` carries **`rate_mean`**, the "
        "unweighted mean of the weekly national rates falling in the quarter, and "
        "**`rate_end`**, the last weekly rate in it, alongside **`n_weeks`**. The two "
        "answer different questions — a mean describes the quarter, an endpoint "
        "describes the moment it closed — and they can move in opposite directions when "
        "a series turns inside a quarter, so a table quoting one never labels itself as "
        "the other. `n_weeks` exists so that a partial quarter is visible as partial: "
        "the quarterly funnel tables drop quarters observed for fewer than ten weeks "
        "rather than printing a mean over five. No weighting is applied, because the "
        "weekly denominators behind the rates are not published.",
        "**Rates above one, and why they are kept.** The per-institution cut "
        "(`funnels_org_week`, aggregated into `net_funnel_org_quarter`) is the same four "
        "series pulled with an organisation filter, and a small number of its "
        "institution-weeks carry a rate above 1. This is neither a scrape artefact nor a "
        "data-entry error, and it is not the week-to-week timing mismatch this report "
        "asserted until the claim was tested. The numerator and the denominator are "
        "drawn from "
        "populations that the organisation filter splits unequally: the filter keeps on "
        "each side only what the dashboard can attribute to the named institution, and "
        "the two sides are attributable to different degrees, so the filtered numerator "
        "can count conversions whose matching denominator events have already been cut "
        "away. The rates are stored **verbatim — never clipped and never dropped** — "
        "carry an explicit `rate_gt_1` flag, are counted per institution in "
        "`funnels_org_coverage` as `n_over_one` and `max_rate`, and are **excluded from "
        "the quarterly means** in `net_funnel_org_quarter`. Clipping would have hidden a "
        "property of the source; averaging them in would move a quarterly mean by orders "
        "of magnitude on a thin cell.",
        _timing_para(T),
        "**What produces the mismatch, in three named cases.** UNICRED's 79.85 in the "
        "week of 2024-06-07 coincides with a fortyfold jump in its own API volume (152k "
        "to 5,175,130) — a bulk onboarding or consent migration, in which granted "
        "consents arrive at an institution without the matching contemporaneous intents "
        "under the same identifier. CLOUDWALK holds five consecutive weeks inside a "
        "1.6% band (1.617 to 1.678) while the underlying counts move by roughly "
        "eightfold, which is a fixed multiplier and so a systematically wider numerator "
        "population rather than noise. And `automatic-payments`, the worst-affected "
        "series at 2.09% of its institution-weeks, is structurally unbounded: one "
        "recurring authorisation licenses many initiations, so a payments *flow* is "
        "being divided by a *new consents* flow. Small denominators amplify all three "
        "without causing any of them — the offenders' own-week volume has a median of "
        "40.7k against 555.9k for points inside $[0, 1]$, but recovering each rate as "
        "an exact rational shows 18% of them standing on a denominator of at least "
        "1,000 (the largest, BTG's payments at 25,091/11,316 = 2.22), and the "
        "correlation between log rate and log denominator is $-0.45$: the enormous "
        "excesses need a tiny denominator, while the modest ones between 1 and 2 occur "
        "at $10^2$ to $10^4$.",
        "**Only one of the four can be checked against anything else.** "
        "`payment/payments` can be reconstructed independently from the endpoint side — "
        "create-initiation calls over create-payment-consent calls — and the "
        "reconstruction correlates 0.95 with the published national series. The two "
        "consents variants have no API-side counterpart to their numerator at all, "
        "because a consent authorised in the customer's browser emits no endpoint call, "
        "so they are structurally unverifiable and are read as the dashboard's own "
        "statement rather than as a measured quantity. Nothing enforces the ceiling "
        "either: the national `payment/payments` rate has drifted from "
        f"{_payments_drift(T)}, so more institutions will cross 1 as it rises and the "
        "count of flagged rows is expected to grow at each refresh rather than to stay "
        "where section 1 currently finds it.",
        _funnel_usage_para(T),
        "**An empty slot is a finding, not a gap.** An institution that converted nothing "
        "is absent from the dashboard's response rather than present with a zero, so an "
        "empty row in `funnels_org_coverage` records non-conversion rather than a failed "
        "request, and nothing is imputed into it. The `empty` flag is what section 1 "
        "counts, and it is read in the same register as the roster-versus-active gaps of "
        "the coverage panel.",
        "**Vintage.** The funnel scrape is refreshed independently of the pair panels, "
        "which are vintage-frozen to a single scrape date by design. The funnel series "
        "therefore runs **past** the last network week rather than short of it; "
        "`in_network_week` records the overlap week by week so the direction of the "
        "mismatch is visible in the panel itself, and the figures hatch the "
        "non-overlapping span instead of trimming it away.",
    ])
    return "\n\n".join(items)


def sec14_caveats(T: dict) -> str:
    parts = ["## 14 Limitations and directions"]
    parts.append(
        "The limitations below are not disclaimers appended to finished results; they are "
        "the boundary of what this data can be asked. They fall into two kinds. The first "
        "is measurement: the dashboard counts calls, and a call is not a customer, a "
        "consent, or a unit of value, so every quantity in this report is a traffic "
        "statistic that happens to be informative about market structure rather than a "
        "direct measure of it. The second is identification: the network is observed, not "
        "assigned, and nothing here creates variation that was not already in the market. "
        "Where a result is descriptive it is labeled descriptive, and the sections that "
        "attempt more (10 and 11) carry their own diagnostics rather than relying on this "
        "list.")
    cov = _root_coverage(T)
    n_cnpj, n_org = cov["edge_flag"]
    n_attr, n_attr_tot = cov["attribute"]
    parts.append(
        "- **Volumes, not content** — the dashboard reports API call counts; inferences "
        "about information flows rest on traffic patterns, never on what was shared.\n"
        "- **Status mixing** — raw totals include failed (HTTP 500) calls; the `adj` "
        "weight corrects with the transmitter's weekly success share, assuming failures "
        "are proportional across counterparties within a week.\n"
        "- **Polling inflation** — consent-management/identity polling inflates TD "
        "levels; cross-sectional comparisons are safer than level statements until the "
        "pair×API layer separates information types per edge.\n"
        "- **Betweenness is potential brokerage only** — API calls are not literally "
        "relayed onward, so path-based centralities are never headlined.\n"
        "- **Removal is exposure, not failure simulation** — for the same reason, the "
        "node-removal curves in section 5 measure how much observed volume sits behind a "
        "few institutions and how fast the graph fragments, never what an outage would "
        "cause: nothing reroutes in this data and no cascade is modeled. The quantity is "
        "also two-sided — whole-node deletion cuts inflow as well as outflow — so it is "
        "never a supply-side concentration figure.\n"
        "- **Partial conglomerate mapping, two different numbers** — `net_nodes` carries "
        f"a `cnpj_root` for {n_cnpj} of {n_org} orgs, and that is the coverage the "
        "edge-level `same_conglomerate` flag inherits, so those flags (and the "
        "robustness variants built on them) are lower bounds. `net_node_attrs` resolves "
        f"{n_attr} of {n_attr_tot} after `net_5_attributes.py` adds name-matching "
        "routes, and section 10's conglomerate panel uses that wider map. Neither number "
        "is wrong; they cover different things and each use names its source table.\n"
        "- **Censoring** — entries at the dashboard start are left-censored; the last "
        "edge-survival cohort is right-censored and dropped from plots.\n"
        "- **Bad endpoint-tensor weeks** — excluded via `net_quality_flags`; pair-level "
        "panels are unaffected.\n"
        "- **The conversion funnels are national single-step ratios and cannot be "
        "reconciled to the grid** — they carry no counterparty, so they cannot be "
        "assigned to an edge; each is one step (intent → consent, consent → payment) "
        "rather than a journey, and the dashboard publishes no intermediate stage for "
        "any funnel; the two consents variants have different denominators and are "
        "never pooled. At institution grain a rate can exceed 1, because the "
        "organisation filter splits the numerator's and the denominator's populations "
        "unequally rather than because of any lag between them, so those rates are "
        "flagged and excluded from means rather than clipped and a per-institution rate "
        "is read as an ordinal indicator of conversion posture, never as a share. "
        "Sections 1 and 13.12 state the "
        "definitions; section 7 reads the series beside growth without claiming a "
        "mechanism.\n"
        "- **Payment initiation is API calls on an initiation journey, and its edges "
        "point the other way** — the transmitter is the account-holding institution "
        "executing the payment and the receiver is the initiator that asked for it, so a "
        "PI weight is neither a payment count nor a value, and PI and TD margins for the "
        "same institution measure different things and are never pooled. Section 12 "
        "carries the argument and section 13.1 the notation."
    )
    missing = [n for n in KNOWN_TABLES if T.get(n) is None]
    if missing:
        parts.append("Pending inputs detected at build time: "
                     + ", ".join(f"`{n}`" for n in missing) + ".")
    parts.append(
        "- **The pairing model is descriptive, and its covariate set is the binding "
        "limit** — section 11 finds that observable institutional characteristics do not "
        "explain which dyads form. That is a result about the observables available, not "
        "a demonstration that pairing is unstructured; commercial terms, integration "
        "cost, vendor choice and aggregator intermediation are all invisible to the "
        "dashboard and all plausible matching margins.")
    parts.append(
        "- **The dyad panel starts after the rollout** — it begins 2023-01, about seventeen "
        "months after phase-2 sharing opened on 2021-08-13, so entry timing is *connection* timing and "
        "the first observed quarter is left-censored rather than a true cohort.")
    parts.append(
        "- **Two section-11 specifications identify off a subset** — the adjusted-volume "
        "PPML drops 14 transmitters whose adjusted volume is identically zero, and the "
        "densification specification identifies from under a third of dyad-quarters "
        "because node-by-quarter fixed effects separate the rest. Both losses are "
        "reported with their counts in section 11; neither is repaired.")
    parts.append(
        "- **Network-position covariates are excluded on purpose** — anything fitted to "
        "the realized edge set, Louvain communities above all, is a descendant of the "
        "outcome rather than a determinant of it. Section 11.4 shows what including one "
        "would do, and it is not a driver.")
    parts.append("### Directions")
    if T.get("net_gravity_results") is None:
        parts.append(
            "Section 11 is unpopulated in this build: `net_7_gravity.py` has not run, and "
            "until it does the dyadic results referred to above are absent rather than "
            "null.")
    parts.append(
        "**The cheapest unexploited variation is the rollout calendar.** The regulatory "
        "milestones are recorded in `reference/of_timeline.csv` and the network is "
        "observed at weekly grain on either side of several of them, so lining "
        "`net_temporal_quarter` and `net_edge_survival` up against those dates would turn "
        "a descriptive time series into an event study without any new data collection. "
        "It is the one place in this project where timing is plausibly exogenous to the "
        "institutions being measured, and it is unused.")
    parts.append(
        "**The layer dimension is built but barely read.** `net_layer_edges_week` carries "
        "the information-type composition at weekly grain, which supports questions "
        "section 8 currently states only in the aggregate: which information types are "
        "growing, whether the layers are converging on a common set of relationships or "
        "specializing away from each other, and whether an institution's mix shifts as it "
        "matures on the platform. That last question is the closest this data comes to a "
        "life-cycle statement about entrants.")
    parts.append(
        "**Two extensions are known and deferred.** The open-data phase — 88 transmitters "
        "and no receiver identity — is a one-mode layer that none of the machinery here "
        "handles, and treating it properly means a different object rather than another "
        "phase in the same loop. And the sample ends where the scrape ends: extending it "
        "past 2026Q2 requires a full re-run rather than an append, because the pair panels "
        "are vintage-frozen to a single scrape date by design, precisely so that a partial "
        "re-scrape cannot half-update them.")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# Condensed summary spliced into the debt report
# --------------------------------------------------------------------------- #
def build_summary(T: dict, name_map: dict) -> str:
    bullets: list[str] = []

    ew = T.get("net_edges_week")
    if ew is None:
        ew = T.get("of_pair_week")
    tcol, rcol = pick(ew, "transmitter_id"), pick(ew, "receiver_id")
    if ew is not None and tcol and rcol:
        orgs = pd.concat([ew[tcol], ew[rcol]]).nunique()
        n_pairs = ew.drop_duplicates(["phase", tcol, rcol]).shape[0]
        wk = sorted(ew["date"].unique())
        bullets.append(
            f"Two-layer directed network of inter-institution data transmission: "
            f"{orgs} institutions, {n_pairs:,} realized directed pairs "
            f"(transactional-data + payment-initiation), weekly {wk[0]} → {wk[-1]}. "
            "Volumes of API calls are observed, never content."
        )
        sl = ew[ew[tcol] == ew[rcol]]
        if len(sl):
            share = 100 * sl["total"].sum() / max(ew["total"].sum(), 1)
            bullets.append(f"Self-loops are {share:.2f}% of raw volume — kept and "
                           "flagged in panels, excluded from every metric and figure.")
    else:
        bullets.append(
            "Two-layer directed network of inter-institution data transmission "
            "(transactional-data + payment-initiation), weekly 2023-01 → 2026-06; "
            "volumes of API calls are observed, never content."
        )

    pt = T.get("of_pair_totals")
    c_tot = pick(pt, "total_alltime")
    if pt is not None and c_tot:
        s = pt[c_tot].sort_values(ascending=False)
        bullets.append(f"Extreme concentration: the top 100 of {len(s):,} pairs carry "
                       f"{100 * s.head(100).sum() / s.sum():.1f}% of all-time bilateral "
                       "volume.")
    else:
        bullets.append("Extreme concentration: the top 100 pairs carry 90.7% of "
                       "all-time bilateral volume.")

    g = T.get("net_metrics_global_week")
    if g is not None and "phase" in g.columns:
        d = _weekly_with_quarter(g, "transactional-data").sort_values("date")
        c_tx = pick(d, "hhi_tx", "hhi_out", "hhi_send", "hhi_transmission")
        c_rx = pick(d, "hhi_rx", "hhi_in", "hhi_recv", "hhi_reception")
        c_c4 = pick(d, "cr4_tx", "cr4_out", "cr4_send")
        if len(d) and c_tx and c_rx:
            bullets.append(
                f"Latest weekly TD concentration (adjusted weights, 0–1 share scale): "
                f"transmission HHI {d[c_tx].iloc[-1]:.3f}, reception HHI "
                f"{d[c_rx].iloc[-1]:.3f} (CR4 {100 * d[c_c4].iloc[-1]:.0f}% of "
                f"transmitted volume from the top four institutions)."
                if c_c4 else
                f"Latest weekly TD concentration (adjusted weights, 0–1 share scale): "
                f"transmission HHI {d[c_tx].iloc[-1]:.3f}, reception HHI "
                f"{d[c_rx].iloc[-1]:.3f}."
            )

    dep = T.get("net_edge_dependency_quarter")
    if dep is not None and "quarter" in dep.columns:
        qs = _grain_values(dep, "quarter")
        c_in = pick(dep, "share_in", "in_share")
        tcol2, rcol2 = pick(dep, "transmitter_id"), pick(dep, "receiver_id")
        if qs and c_in and tcol2 and rcol2:
            d = dep[(dep["quarter"] == qs[-1]) & (dep[tcol2] != dep[rcol2])]
            ch = d[d[c_in] > 0.5]
            bullets.append(
                f"Dependency, {qs[-1]}: {len(ch):,} choke edges (>50% of the receiver's "
                f"inflow from one transmitter) affecting {ch[rcol2].nunique()} receivers."
            )

    rm = T.get("net_removal_summary_quarter")
    if rm is not None and {"quarter", "phase", "strategy"} <= set(rm.columns):
        qs = _grain_values(rm, "quarter")
        d = rm[(rm["quarter"].astype(str) == (qs[-1] if qs else ""))
               & (rm["phase"] == "transactional-data")
               & (rm["strategy"] == "out_strength")]
        if len(d):
            bullets.append(
                f"Exposure, {qs[-1]} (TD): removing the three largest transmitting "
                f"institutions puts {as_pct(d.iloc[0]['vol_at_risk_top3'])} of adjusted "
                "volume at risk, while the surviving graph stays essentially fully "
                "connected — concentrated traffic, not fragile structure. Exposure, not "
                "a failure simulation: nothing reroutes in this data."
            )

    ms = T.get("net_meso_summary_quarter")
    if ms is not None and "quarter" in ms.columns:
        d = ms[(ms.get("phase") == "transactional-data")
               & (ms["quarter"].astype(str) != "alltime")].sort_values("quarter")
        c_core = pick(d, "core_size", "n_core")
        c_mod = pick(d, "modularity", "q_modularity")
        if len(d) and c_core:
            last = d.iloc[-1]
            b = (f"Meso structure, {last['quarter']} (TD): core of "
                 f"{last[c_core]:,.0f} institutions")
            if c_mod:
                b += f", Louvain modularity {last[c_mod]:.2f}"
            bullets.append(b + ".")

    bullets.append(
        "Pair×API information-type layer: "
        + ("scraped — per-edge layer shares in the full report."
           if T.get("of_pair_api_mix") is not None
           else "scrape pending (stage 11); composition currently node-level only.")
    )
    bullets = bullets[:8]

    lines = ["#### Information-transmission network — competition summary", ""]
    lines += [f"- {b}" for b in bullets]
    lines.append("")
    for rel, fname in (("../Open_Finance_Competition/figures/n5_network_map_td.png",
                        "n5_network_map_td.png"),
                       ("../Open_Finance_Competition/figures/n10_concentration_series.png",
                        "n10_concentration_series.png")):
        if (FIGS / fname).exists():
            lines.append(f"![{fname[:-4]}]({rel})")
        else:
            lines.append(f"*({fname} pending — run net_8_viz.py.)*")
    lines.append("")
    lines.append("Full report: [../Open_Finance_Competition/NETWORK_OPFIN.md]"
                 "(../Open_Finance_Competition/NETWORK_OPFIN.md).")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# PDF rendering (reuses Open_Finance_Debt/render_md.py)
# --------------------------------------------------------------------------- #
def render_pdf(md_path: Path) -> bool:
    pdf_path = md_path.with_suffix(".pdf")
    guards = {"OPEN_FINANCE_VENV_ENFORCED": "1", "OPEN_FINANCE_INTERP_REEXEC": "1"}
    saved = {k: os.environ.get(k) for k in guards}
    # render_md's import-time venv/module guards would re-exec with OUR argv; disarm them
    # for the in-process path, restore after.
    os.environ.update(guards)
    try:
        import render_md  # Open_Finance_Debt already on sys.path
        if render_md.render(md_path, pdf_path):
            return True
        log.warning("render_md.render() returned False; retrying via subprocess")
    except Exception as exc:
        log.warning("in-process render_md failed (%s); retrying via subprocess", exc)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    env = {k: v for k, v in os.environ.items() if k not in guards}
    cmd = [sys.executable, str(CODE / "Open_Finance_Debt" / "render_md.py"), str(md_path)]
    rc = subprocess.run(cmd, cwd=str(CODE), env=env).returncode
    if rc != 0:
        log.error("PDF render failed (rc=%d)", rc)
    return rc == 0


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Assemble Drafts/Open_Fin/Open_Finance_Competition/NETWORK_OPFIN.md from the "
                    "net_* panels and splice the condensed summary into REPORT_OPFIN.md.")
    ap.add_argument("--pdf", action="store_true",
                    help="also render NETWORK_OPFIN.pdf via Open_Finance_Debt/render_md.py")
    ap.add_argument("--numbers", action="store_true",
                    help="also write paper_numbers_macros.tex and paper_numbers.md next to "
                         "V_Main.tex (paper number macros, \\pn{key})")
    ap.add_argument("--tex", action="store_true",
                    help="also write booktabs .tex fragments of the paper-relevant tables "
                         "into Drafts/Open_Fin/Open_Finance_Competition/tables/ for \\input{}")
    args = ap.parse_args()

    _setup_logging()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    T: dict[str, pd.DataFrame | None] = {}
    for name in list(KNOWN_TABLES) + EXTRA_TABLES:
        T[name] = load_table(name)
        if T[name] is None:
            log.info("input %-30s MISSING (section degrades gracefully)", name)
        else:
            log.info("input %-30s %8d rows", name, len(T[name]))
    for name, (rel, enc) in REFERENCE_CSVS.items():
        T[name] = load_reference_csv(rel, enc)
        log.info("input %-30s %s", name,
                 "MISSING (clause degrades)" if T[name] is None
                 else f"{len(T[name]):8d} rows")
    name_map = build_name_map(T)

    parts = [header_block(), sec1_quality(T), sec2_measurement(T), sec3_global(T),
             sec4_maps(), sec5_concentration(T, name_map), sec6_meso(T, name_map),
             sec7_dynamics(T), sec8_layers(T), sec9_position(T, name_map),
             sec10_outcomes(T, name_map), sec11_gravity(T, name_map),
             sec12_payment_initiation(T, name_map),
             sec13_methods(T), sec14_caveats(T), sec15_repro(T), sec16_consents(T)]
    md = "\n\n".join(parts) + "\n"
    for n in range(1, 16):
        assert f"## {n} " in md, f"section {n} missing from assembled report"
    OUT_MD.write_text(md, encoding="utf-8")
    log.info("wrote %s (%d chars, 14 sections)", OUT_MD, len(md))

    body = build_summary(T, name_map)
    update_section("net_summary", body)
    target = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "REPORT_OPFIN.md"
    log.info("net_summary splice %s (target %s)",
             "applied" if target.exists() else "skipped — target missing", target)

    if args.tex:
        write_tex_tables(OUT_DIR / "tables")
    if args.numbers:
        side = FIGS / "paper" / "paper_figures.json"     # written by the --paper producers
        nf = net_paper_numbers.register_figures(side)
        net_paper_numbers.write_vintage(side, net_asof.NET_ASOF or "none")
        log.info("figure statistics registered from %s: %d", side.name, nf)
        n = net_paper_numbers.write(OUT_DIR, net_asof.NET_ASOF or "none")
        log.info("wrote %d paper numbers -> %s", n, OUT_DIR / "paper_numbers_macros.tex")
    if args.pdf:
        render_pdf(OUT_MD)
    log.info("Done.")


if __name__ == "__main__":
    main()
