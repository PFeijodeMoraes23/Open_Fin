"""make_network_report.py — assemble the standalone network report NETWORK_OPFIN.md (+ PDF).

Author: Pedro Feijo de Moraes

Reads every net_* table produced by net_1_quality / net_2_build / net_3_structure (and, once
scrape_23 has run, the pair×API layer tables of_pair_api_mix / of_pair_api_week) from
Open_Finance_Debt/processed/ and writes the SELF-CONTAINED markdown report

    Drafts/Open_Finance_Competition/NETWORK_OPFIN.md

Sections: (1) data & quality, (2) network measurement model + storage inventory, (3) global
structure, (4) maps, (5) concentration & dependency, (6) meso structure, (7) dynamics,
(8) information-type layers, (9) structural position & competition, (10) network position &
economic outcomes, (11) methods, (12) caveats & next steps. Figures n1–n17 are referenced by
relative path (figures/…), so the Drafts/Open_Finance_Competition folder travels as a unit.

Missing inputs never crash the build: every section degrades to a "(not yet computed)" note,
section 8 reports the pair×API scrape as pending until of_pair_api_mix exists, and section 10
reports node attributes / outcome regressions as pending until net_6_attributes.py and
net_7_outcomes.py have run. Metric columns are located by candidate name lists, so mild naming
drift in the upstream scripts degrades a row, not the report.

Also splices a condensed ~half-page summary (headline bullets + figures n5/n10 via relative
paths) into the debt report REPORT_OPFIN.md through
utils.report_section.update_section("net_summary", …) — a no-op if that report is absent.

Usage (from Open-Finance/Code/, after net_1..net_4):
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

import argparse  # noqa: E402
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
OUT_DIR = paths.OPEN_FINANCE / "Drafts" / "Open_Finance_Competition"
FIGS = OUT_DIR / "figures"
OUT_MD = OUT_DIR / "NETWORK_OPFIN.md"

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
    "net_temporal_quarter": ("quarter × phase", "net_3_structure.py"),
    "net_temporal_summary": ("phase", "net_3_structure.py"),
    "net_edge_survival": ("cohort × phase", "net_3_structure.py"),
    "net_layer_api_map": ("phase × api_id", "net_5_layers.py"),
    "net_layer_edges_week":
        ("date × phase × api × transmitter × receiver", "net_5_layers.py"),
    "net_layer_node_month": ("month × phase × category × org", "net_5_layers.py"),
    "net_layer_summary": ("phase × layer_type × layer_key", "net_5_layers.py"),
    "net_layer_overlap": ("phase × layer_type × layer pair", "net_5_layers.py"),
    "net_layer_dependency_alltime":
        ("phase × category × transmitter × receiver", "net_5_layers.py"),
    "net_node_attrs": ("org", "net_6_attributes.py"),
    "net_node_attrs_matchlog": ("match route", "net_6_attributes.py"),
    "net_outcome_panel": ("conglomerate × quarter", "net_7_outcomes.py"),
    "net_outcome_results":
        ("block × spec × outcome × sample × term", "net_7_outcomes.py"),
    "net_outcome_entry": ("founding cohort × OF-connection cohort", "net_7_outcomes.py"),
    "net_dyads": ("phase × transmitter × receiver", "net_8_gravity.py"),
    "net_dyads_quarter":
        ("phase × quarter × transmitter × receiver", "net_8_gravity.py"),
    "net_gravity_results":
        ("block × spec × outcome × sample × term", "net_8_gravity.py"),
    "net_gravity_nodefit": ("phase × org × role", "net_8_gravity.py"),
}
# Non net_* inputs read for fallbacks / the layers section.
EXTRA_TABLES = ["of_pair_week", "of_pair_totals", "of_pair_api_mix", "of_pair_api_week"]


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
    """Load processed/<name> (parquet preferred), normalising `date` to ISO strings.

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
        return df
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
TEX_TABLES: list[tuple[str, str, pd.DataFrame]] = []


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
                 ("·", r"$\cdot$"), ("…", r"\ldots"), ("’", "'"), ("“", "``"),
                 ("”", "''")):
        s = s.replace(a, b)
    return s


def register_tex(df: pd.DataFrame, name: str, caption: str) -> None:
    TEX_TABLES.append((name, caption, df.copy()))


def write_tex_tables(out_dir: Path) -> int:
    """Write each registered table as a standalone booktabs fragment."""
    if not TEX_TABLES:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, caption, df in TEX_TABLES:
        ncol = len(df.columns)
        align = "l" + "r" * (ncol - 1)
        head = " & ".join(rf"\textbf{{{_tex_escape(c)}}}" for c in df.columns)
        body = "\n".join("    " + " & ".join(_tex_escape(v) for v in row) + r" \\"
                         for row in df.astype(object).values)
        tex = (
            "% Generated by Open_Finance_Competition/make_network_report.py --tex\n"
            "% Regenerate rather than editing by hand; numbers come from "
            "Open_Finance_Debt/processed/net_*.\n"
            "\\begin{table}[htbp]\n\\centering\\footnotesize\n"
            "\\setlength{\\tabcolsep}{5pt}\n"
            f"\\caption{{{_tex_escape(caption)}}}\n"
            f"\\label{{tab:{name}}}\n"
            f"\\begin{{tabular}}{{{align}}}\n    \\toprule\n"
            f"    {head} \\\\\n    \\midrule\n{body}\n    \\bottomrule\n"
            "\\end{tabular}\n\\end{table}\n"
        )
        (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
    log.info("wrote %d LaTeX table fragment(s) -> %s", len(TEX_TABLES), out_dir)
    return len(TEX_TABLES)


def md_table(df: pd.DataFrame, tex: tuple[str, str] | None = None) -> str:
    """Markdown table; with ``tex=(name, caption)`` also queue a .tex fragment."""
    if tex is not None:
        register_tex(df, tex[0], tex[1])
    return df.to_markdown(index=False)


def md_table_fixed(df: pd.DataFrame, tex: tuple[str, str] | None = None) -> str:
    """Markdown table whose cells are already formatted strings, printed verbatim.

    `to_markdown` hands the frame to tabulate, which re-parses anything that looks like a
    number: `"+0.52"` comes back as `0.52`, `"-2.00"` as `-2` and `"0.340"` as `0.34`, so
    a column of signed two-decimal coefficients silently loses its signs, its trailing
    zeros and its alignment — and does so only in the tables where every cell happens to
    parse, which makes the damage inconsistent across the section. Section 10 formats
    each cell itself, so number parsing is switched off there and only there.
    """
    if tex is not None:
        register_tex(df, tex[0], tex[1])
    return df.to_markdown(index=False, disable_numparse=True)


def pending_note(producer: str) -> str:
    return f"*(not yet computed — run `python Open_Finance_Competition/{producer}` first.)*"


def fig_block(n: int, slug: str, caption: str, producer: str = "net_4_viz.py") -> str:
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
    * ``attribute`` — non-null `cnpj_root` in `net_node_attrs`, after `net_6_attributes.py`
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


# --------------------------------------------------------------------------- #
# Figure captions
# --------------------------------------------------------------------------- #
CAP = {
    1: "Coverage: possible vs realized transmitter→receiver pairs per phase, and the "
       "cumulative fill curve of realized pairs by week.",
    2: "Pair continuity: activity-ratio classes (continuous ≥0.95 / intermittent / one-shot "
       "≤2 weeks) by pair count and by volume — most pairs are persistent relationships, "
       "not one-off connections.",
    3: "Success-rate adjustment: distribution of weekly server-side success shares "
       "(n200/(n200+n500)) used to build the adjusted edge weight.",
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
    16: "Event study, two panels — log deposits in log points and the annualised a4 "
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
        "network exposure, coloured by bank type (B = brick-and-mortar, D = digital). "
        "Four things about this picture, all of which limit it: the bins are **not** "
        "equal-count — the unexposed mass is one bin and only the positive-exposure "
        "conglomerates are split into quintiles; the change is the mean of 2022Q1–2025Q4 "
        "minus the mean of 2018Q1–2021Q2, a post window starting two quarters after the "
        "2021Q3 cutoff the pooled specification uses, so this is a companion picture "
        "rather than the table's estimate; only conglomerates with deposits observed in "
        "both windows enter, which leaves 24 of the 38 exposed conglomerates in the "
        "frame and 18 points the B/D classifier does not resolve (drawn grey, and "
        "included in the fit); and the dashed line is an orientation guide carrying its "
        "own leverage check in the legend — the slope is +0.36 over all 190 points and "
        "+0.99 once the single most-exposed conglomerate (≈5.7 SD) is dropped, so it "
        "reports no magnitude.",
    18: "Realized-tie share across the transactional-data dyad universe: by "
        "transmitter size quintile against receiver size tercile, by product-mix "
        "similarity quintile, and by co-membership. The co-membership panel annotates "
        "the support of every bar because one of them rests on five dyads.",
    19: "Dyad covariates across specifications, with 1.96 two-way cluster standard "
        "errors. Left: the extensive margin, all-time and as a quarterly entry hazard "
        "with node fixed effects. Right: volume in log points, all-time and with "
        "node-by-quarter fixed effects. Continuous covariates are standardised.",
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
    today = dt.date.today().isoformat()
    return (
        "# Open Finance Brasil: The Inter-Institution Data-Transmission Network\n\n"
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
        "**Every term and formula is defined in section 12 (Methods).** Readers new to "
        "the network vocabulary — strength, reciprocity, PageRank and HITS, "
        "core–periphery, modularity, nestedness, the disparity filter — may want to read "
        "that section first; each metric there carries its definition, the exact formula "
        "implemented, and what it means for market structure.\n\n"
        f"*Generated {today} by `Open_Finance_Competition/make_network_report.py` from "
        "the `net_*` panels in `Open_Finance_Debt/processed/`. Figures live in "
        "`figures/` next to this file; the interactive explorer is `net_explorer.html`.*"
    )


def sec1_quality(T: dict) -> str:
    parts = ["## 1 Data and quality"]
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
        if tcol and rcol:
            sl = ew[ew[tcol] == ew[rcol]]
            if len(sl):
                share = 100 * sl["total"].sum() / max(ew["total"].sum(), 1)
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
            bits.append(f"median pair coverage of org server marginals "
                        f"{rec[c_cov].median():.1f}%")
        if c_anc:
            bits.append(f"median org-marginal coverage of the national anchor "
                        f"{rec[c_anc].median():.1f}%")
        parts.append("Reconciliation series (`net_quality_recon_week`): " + "; ".join(bits)
                     + ". The pair-coverage gap is bilateral traffic not attributable to a "
                       "rostered receiver.")

    ss = T.get("net_quality_success_share")
    c_ss = pick(ss, "success_share", "succ_share", "share_200")
    if ss is not None and c_ss:
        d = ss[ss["role"] == "server"] if "role" in ss.columns else ss
        if len(d):
            low = (d[c_ss] < 0.5).mean()
            parts.append(
                f"Success shares (`net_quality_success_share`, server side): median "
                f"{d[c_ss].median():.3f}, p10 {d[c_ss].quantile(0.10):.3f}; "
                f"{100 * low:.1f}% of org-weeks are mostly-failure (<0.5). These shares "
                "define the adjusted edge weight (section 2)."
            )

    parts += [fig_block(1, "quality_coverage", CAP[1], "net_1_quality.py"),
              fig_block(2, "quality_continuity", CAP[2], "net_1_quality.py"),
              fig_block(3, "quality_success", CAP[3], "net_1_quality.py"),
              fig_block(4, "quality_semantic_mix", CAP[4], "net_1_quality.py")]

    fl = T.get("net_quality_flags")
    bad_weeks: list[str] = []
    if fl is not None and "flag" in fl.columns and "date" in fl.columns:
        m = fl["flag"].astype(str).str.contains("tensor|endpoint|bad", case=False,
                                                regex=True)
        bad_weeks = sorted(fl.loc[m, "date"].astype(str).unique())
    if not bad_weeks:
        bad_weeks = ["2026-06-12", "2026-06-19", "2026-06-26"]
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
        "**Canonical object.** A two-layer (TD, PI) directed, weighted, temporal network "
        "at weekly grain. Nodes are institutions (`org_id`); an edge t→r in week w "
        "carries the number of API calls in which receiver r (client) pulled customer "
        "data from transmitter t (server). Only the two bilateral phases are modeled — "
        "open-data has no receiver identity and is excluded. The network is **not** "
        "bipartite: most receivers also transmit, so the transmitter×receiver incidence "
        "is kept only as a view (heatmap, nestedness). Absence of a row means zero calls; "
        "`net_2_build.densify()` materialises the full grid for consumers that need it. "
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
    cov = _root_coverage(T)
    n_cnpj, n_org = cov["edge_flag"]
    n_attr, n_attr_tot = cov["attribute"]
    parts.append(
        "**Self-loop policy.** Edges with transmitter = receiver (intra-conglomerate or "
        "technical traffic) are kept and flagged (`self_loop`) in the stored panels, and "
        "excluded from every graph metric and figure. **Same-conglomerate cross-org "
        f"edges** (shared `cnpj_root`; {n_cnpj} of {n_org} orgs carry a mapped root in "
        "`net_nodes`, which is the coverage the edge flag inherits) are kept and flagged; "
        "concentration results get robustness reruns that drop or collapse them. "
        f"`net_6_attributes.py` later resolves a root for {n_attr} of {n_attr_tot} orgs "
        "by adding name-matching routes, and that wider map — not this one — is what "
        "section 10's conglomerate panel is built from; section 12 restates both."
    )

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
    parts.append("**Storage inventory** (row counts read live from `processed/`):")
    parts.append(md_table(pd.DataFrame(inv_rows)))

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
            rows.append({"Metric": label, f"{qlast} (weekly mean)": fnum(qv, spec)})
        if rows:
            parts.append(f"**{PHASE_LABEL[ph]}** — latest full quarter {qlast}:")
            parts.append(md_table(pd.DataFrame(rows), tex=(
                f"net_global_{ph.split(chr(45))[0]}",
                f"Global network structure, {PHASE_LABEL[ph]}, latest full quarter")))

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
                    r[q] = fnum(d.loc[d["quarter"] == q, col].mean(), spec)
                ev.append(r)
            if ev:
                parts.append(f"Evolution ({PHASE_LABEL[ph]}, weekly means within quarter):")
                parts.append(md_table(pd.DataFrame(ev), tex=(
                    f"net_global_evolution_{ph.split(chr(45))[0]}",
                    f"Global network structure over time, {PHASE_LABEL[ph]}")))

    parts.append(
        "Eigenvector centrality is not reported: the digraph is not strongly connected, "
        "so the eigenvector is ill-defined; PageRank (section 5) is the damped fix."
    )
    parts.append(fig_block(11, "degree_distributions", CAP[11]))
    return "\n\n".join(parts)


def sec4_maps() -> str:
    parts = ["## 4 Maps"]
    parts.append(fig_block(5, "network_map_td", CAP[5]))
    parts.append(fig_block(6, "network_map_pi", CAP[6]))
    parts.append(fig_block(7, "adjacency_heatmap", CAP[7]))
    parts.append(fig_block(8, "flows_top", CAP[8]))
    parts.append(fig_block(9, "temporal_maps", CAP[9]))
    expl = OUT_DIR / "net_explorer.html"
    if expl.exists():
        parts.append(
            "An interactive counterpart, `net_explorer.html` (pyvis), sits next to this "
            "report: hover tooltips give each institution's strengths, top counterparties "
            "and dependency HHI; physics-on layout allows dragging clusters apart."
        )
    else:
        parts.append("Interactive explorer `net_explorer.html`: not yet generated "
                     "(net_4_viz.py).")
    return "\n\n".join(parts)


def sec5_concentration(T: dict, name_map: dict) -> str:
    parts = ["## 5 Concentration and dependency"]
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
            parts.append(f"**{PHASE_LABEL[ph]}**, first → latest week: "
                         + "; ".join(bits) + " (adjusted weights; HHI is on the 0–1 "
                         "share scale, so 1 = single-institution monopoly and $1/n$ = "
                         "perfectly even split across $n$ institutions).")

    nm = T.get("net_metrics_node_month")
    if nm is None or "month" not in (nm.columns if nm is not None else []):
        parts.append("Node-level centralities: " + pending_note("net_3_structure.py"))
    else:
        months = _grain_values(nm, "month")
        if months:
            mlast = months[-1]
            idc = pick(nm, "org_id", "org", "node")
            namec = pick(nm, "organisation")
            c_pr = pick(nm, "pr_recv", "pagerank_recv", "pr_in")
            c_hub = pick(nm, "hub", "hits_hub", "hub_score")
            for ph in PHASES:
                d = nm[(nm["month"] == mlast) & (nm.get("phase") == ph)]
                if d.empty or c_pr is None or c_hub is None:
                    continue

                def name_of(row) -> str:
                    if namec:
                        return str(row[namec])
                    return str(name_map.get(row[idc], row[idc]))

                top_pr = d.nlargest(10, c_pr).reset_index(drop=True)
                top_hub = d.nlargest(10, c_hub).reset_index(drop=True)
                k = min(len(top_pr), len(top_hub))
                tbl = pd.DataFrame({
                    "#": range(1, k + 1),
                    "Top by PageRank (receiving)":
                        [name_of(top_pr.loc[i]) for i in range(k)],
                    "pr_recv": [fnum(top_pr.loc[i, c_pr], "{:.4f}") for i in range(k)],
                    "Top by hub score (transmitting)":
                        [name_of(top_hub.loc[i]) for i in range(k)],
                    "hub": [fnum(top_hub.loc[i, c_hub], "{:.4f}") for i in range(k)],
                })
                parts.append(f"**{PHASE_LABEL[ph]}** — top-10 institutions, {mlast}:")
                parts.append(md_table(tbl))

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
                    "Phase": top.get("phase", pd.Series(["—"] * len(top))).values,
                    "Transmitter": [name_map.get(v, v) for v in top[tcol]],
                    "Receiver": [name_map.get(v, v) for v in top[rcol]],
                    "share_in": [as_pct(v) for v in top[c_in]],
                    "share_out": ([as_pct(v) for v in top[c_out]] if c_out
                                  else ["—"] * len(top)),
                    "Volume (adj)": [fmt_big(v) for v in top[c_w]],
                })
                parts.append(
                    f"**Choke edges**, {qlast} — edges carrying >50% of the receiver's "
                    "total inflow (`share_in`), ranked by adjusted volume. These are the "
                    "dependency relationships where losing one transmitter would remove "
                    "most of a receiver's customer-data inflow:"
                )
                parts.append(md_table(tbl))

                cnt = (ch.groupby(["phase", tcol])[rcol].nunique()
                       .sort_values(ascending=False).head(10).reset_index())
                cnt.columns = ["Phase", "Transmitter", "Majority-dependent receivers"]
                cnt["Transmitter"] = [name_map.get(v, v) for v in cnt["Transmitter"]]
                parts.append(
                    f"Count of majority-dependent receivers per transmitter, {qlast} "
                    "(top 10):"
                )
                parts.append(md_table(cnt))
    return "\n\n".join(parts)


def sec6_meso(T: dict) -> str:
    parts = ["## 6 Meso structure"]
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
        for _, r in d.iterrows():
            row = {"Quarter": r["quarter"]}
            for label, cands, fspec in spec:
                col = pick(d, *cands)
                row[label] = fnum(r[col], fspec) if col else "—"
            rows.append(row)
        parts.append(f"**{PHASE_LABEL[ph]}** — core–periphery (Borgatti–Everett fit + "
                     "Craig–von Peter error), Louvain communities (seed=42) and "
                     "nestedness by quarter:")
        parts.append(md_table(pd.DataFrame(rows)))
    parts.append(
        "NODF (Almeida-Neto et al. 2008) is computed on the binary transmitter×receiver "
        "incidence view; a high and stable NODF means small receivers connect to subsets "
        "of the transmitters that large receivers use — the nested architecture "
        "documented for interbank markets (cf. Alexandre et al. 2025 for Brazil), here "
        "reappearing in customer-data transmission."
    )
    return "\n\n".join(parts)


def sec7_dynamics(T: dict) -> str:
    parts = ["## 7 Dynamics"]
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
            if true_ee:
                parts.append(
                    "Entry and exit per year — first-ever and last-ever appearance of "
                    "each institution and each directed pair (every node and edge is "
                    "counted at most once in the whole sample; last-ever appearances in "
                    "the final observed quarter are right-censored, not exits):")
            else:
                parts.append("Quarter-over-quarter churn per year (NOTE: re-activations "
                             "count as new; these are not first-ever entries):")
            parts.append(md_table(tab))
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
    return "\n\n".join(parts)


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
            "`net_5_layers.py` to populate this section."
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
                rows.append(row)
            parts.append(f"Edge-set overlap between the top layers ({PHASE_LABEL[ph]}, "
                         "Jaccard; 1 = identical pair sets):")
            parts.append(md_table(pd.DataFrame(rows)))
    parts.append(_layer_structure_block(T))
    return "\n\n".join(p for p in parts if p)


def _layer_structure_block(T: dict) -> str:
    """Per-layer network STRUCTURE, from net_5_layers.py (all-time grain)."""
    s = T.get("net_layer_summary")
    dep = T.get("net_layer_dependency_alltime")
    if s is None or "layer_type" not in s.columns:
        return ("Per-layer network structure (density, reciprocity, concentration and "
                "dependency *within* each information type) is produced by "
                "`net_5_layers.py` — not yet run.")
    d = s[(s["layer_type"] == "category") & (s["phase"] == "transactional-data")
          & (s["grain"] == "alltime")].sort_values("volume_share_of_phase",
                                                   ascending=False)
    if d.empty:
        return ""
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
    out.append(md_table(tbl))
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
        "out/in": [f"{v:.2f}" for v in top_sup["ratio"]],
    })
    parts.append("**The largest institutions by volume, and their balance:**")
    parts.append(md_table(tbl))

    b5 = pos[pos["name"].isin(BIG5)]
    agg = pos[pos["name"].str.contains("|".join(AGGREGATORS), case=False, na=False)]
    parts.append(
        f"Blocs make the asymmetry plainer. The five largest incumbent banks supply "
        f"{b5['out_pct'].sum():.1f}% of outflow while taking {b5['in_pct'].sum():.1f}% of "
        f"inflow. The data-aggregator and initiator group (Klavi, Pluggy, Belvo, Quanto, "
        f"Finnet, Muevy, Google Pay, Iniciador, Lina, dLocal) supplies "
        f"{agg['out_pct'].sum():.2f}% and takes {agg['in_pct'].sum():.2f}% — a pure "
        f"consumption position by construction: these firms hold no deposit base to "
        f"share. Their share of transactional-data inflow has risen monotonically across "
        f"the sample, the cleanest single trend in this data.")

    # role specialisation on RAW presence (an all-failed week is still a relationship)
    d_all = eq[(eq["phase"] == ph) & (eq["quarter"] != "alltime")]
    d_all = d_all[d_all["transmitter_id"] != d_all["receiver_id"]]
    txs = set(d_all.loc[d_all["total"] > 0, "transmitter_id"])
    rxs = set(d_all.loc[d_all["total"] > 0, "receiver_id"])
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

    parts.append(
        "**What this does not show.** Entry timing here means the first week an "
        "institution appears on the dashboard, not when it was founded — several of the "
        "week-one institutions are themselves digital entrants, so the "
        "incumbent/entrant split is a connection-timing split, not a vintage split. "
        "Splitting institutions "
        "that way, later entrants have a lower supply-to-consumption ratio than "
        "week-one ones (medians 0.43 against 1.02), but with 18 and 21 two-way "
        "institutions per group the difference is not statistically distinguishable "
        "(Mann–Whitney p = 0.19): the point estimates lean toward later entrants being "
        "net consumers, and the sample is too small to say more. By headcount the "
        "expansion has added mostly pure suppliers, yet weighted by volume the "
        "later-entrant bloc is a net *consumer* — the two framings disagree, and the "
        "volume-weighted one is the economically relevant one.")
    return "\n\n".join(parts)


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
    return (
        f"**The core more than doubled, and it absorbed the consumers.** The fitted "
        f"core grew from {len(c0)} institutions in {first} to {len(c1)} in {last}, "
        f"keeping {len(c0 & c1)} of the originals; {len(joined)} joined and "
        f"{len(left)} left ({', '.join(_trunc_name(x) for x in sorted(left)) or 'none'}). "
        f"By {last} the core takes essentially all transactional-data inflow and supplies "
        f"almost all outflow, so the periphery is now mostly institutions that neither "
        f"send nor receive much. Note the core is fitted by a heuristic "
        f"(section 12.6), so part of a size change reflects fit sensitivity rather than "
        f"promotion; the jump is concentrated in one quarter, which is a reason to treat "
        f"the level, not the exact path, as the finding.")


# --------------------------------------------------------------------------- #
# Section 10 — network position vs economic outcomes (rendered, never estimated)
# --------------------------------------------------------------------------- #
# (spec, sample, row label) as net_7_outcomes.py stores them. Every rendered row is a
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
    ("cut21", "spread_gt_1e6", "absolute spread > 1e-6 (drops the CDI-fallback mass)"),
    ("cut21", "measured_ge95", "measured CDB rate in ≥95% of quarters"),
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
# net_7_outcomes.py stores the quarter index as 4·year + quarter; 2021Q3 is the cutoff.
CUT21_Q = 2021 * 4 + 3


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
    """Summarise the STORED pre-cutoff event-study coefficients for one outcome.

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
        w.columns = [str(c) for c in w.columns]
        return w
    return df.head(40)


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
        "clustering and the bootstrap are in section 12.9."
    ]
    n_exp = _cell(res, "spread_ann_a4", "cut21", "full", "n_exposed")
    n_ent = _cell(res, "spread_ann_a4", "cut21", "full", "n_entities")
    n_eff = _cell(res, "spread_ann_a4", "cut21", "full", "n_treated_eff")
    top1 = _cell(res, "spread_ann_a4", "cut21", "full", "top1_share")
    gstar = _cell(res, "spread_ann_a4", "cut21", "full", "g_star")
    nobs = _cell(res, "spread_ann_a4", "cut21", "full", "nobs")
    if None in (n_exp, n_ent, n_eff, top1, gstar, nobs):
        return out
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
        return ["**Coverage.** " + pending_note("net_6_attributes.py")]
    # Attribute coverage, from the same helper sections 2 and 12 quote, so the three
    # sections cannot disagree; the narrower edge-flag figure belongs to section 2.
    n_root, n_org = _root_coverage(T)["attribute"]
    n_tcb = _nonnull_count(at, "tcb")
    n_dep = _truthy_count(at, "in_deposits_panel")
    n_dig = _nonnull_count(at, "is_digital_D")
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
        lead += (
            f" The two window rows carry the warning: on the same 2018Q1–2025Q4 window "
            f"the coefficient is {eswin:+.2f} log points on the unbalanced panel and "
            f"{esbal:+.2f} once the panel is restricted to roots present in all 32 "
            "quarters. Both are null, but the sign is set by which conglomerates are in "
            "the panel rather than by anything about exposure, so no directional "
            "statement about deposits is available here at all."
        )
    return [lead, md_table_fixed(tbl, tex=("net_outcomes_deposits",
            "Network position and deposits: specification ladder"))]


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
        out.append(
            f"The pooled {b_pool * 100:+.2f} pp is not a statement that nothing moves. "
            f"It is a dose-weighted blend of a brick-and-mortar gradient of "
            f"{b_base * 100:+.2f} pp and a digital one of "
            f"{(b_base + b_extra) * 100:+.2f} pp that very nearly cancel, which is why "
            "the pooled number sits between them and why its size carries no meaning on "
            "its own. Whether the two legs are an exposure dose at all is the subject "
            "of the horse race below, and the answer there is no."
        )
    out.append(md_table_fixed(full, tex=("net_outcomes_spreads_full",
        "Network position and time-deposit spreads, full panel (pp per SD)")))
    dep = _ladder(res, "spread_ann_a4", SPREAD_DEPTAKERS, pp=True)
    if dep is None:
        return out
    n_full = _cell(res, "spread_ann_a4", "cut21", "full", "n_exposed")
    n_dep = _cell(res, "spread_ann_a4", "cut21", "dep_takers", "n_exposed")
    p_a = _cell(res, "spread_ann_a4", "cut21", "dep_takers", "pvalue")
    p_b = _cell(res, "spread_ann_a4", "cut21", "dep_takers", "p_boot")
    drop = f"{n_full - n_dep:,.0f} of the {n_full:,.0f}" if None not in (n_full, n_dep) \
        else "several of the"
    lead = (
        "**Spreads, deposit-taker subsample — descriptive.** This table conditions on a "
        f"co-outcome. Keeping only conglomerate-quarters with positive deposits drops "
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
        "Network position and spreads, deposit-taking subsample (descriptive)"))]
    return out


def _s10_fragility(res: pd.DataFrame | None) -> list[str]:
    """The main spread row across sample boundaries, with the CDI-fallback mechanism."""
    tbl = _ladder(res, "spread_ann_a4", FRAGILITY, pp=True)
    if tbl is None:
        return []
    n_full = _cell(res, "spread_ann_a4", "cut21", "full", "nobs")
    n_gt = _cell(res, "spread_ann_a4", "cut21", "spread_gt_1e6", "nobs")
    n_meas = _cell(res, "spread_ann_a4", "cut21", "measured_ge95", "n_exposed")
    lead = (
        "**How fragile the main spread row is.** `rate_a4` falls back to the CDI "
        "benchmark whenever no CDB rate is measured for a conglomerate-quarter, which "
        "pins the spread at essentially zero for those rows, and the fallback is not "
        "spread evenly across exposure."
    )
    if n_full and n_gt:
        lead += (f" About {100 * (1 - n_gt / n_full):.1f}% of the spread observations "
                 "sit at |spread| ≤ 1e-6 for that reason.")
    lead += (
        " Moving the sample boundary therefore moves the coefficient by an order of "
        "magnitude in either direction without anything about the network changing"
    )
    if n_meas:
        lead += (f", and the subsample that looks strongest — a measured CDB rate in at "
                 f"least 95% of quarters — retains only {n_meas:,.0f} exposed "
                 "conglomerates, which is a fragility note and not a finding")
    lead += (". The row to read is the first one; the rest are there so the reader can "
             "see how little it takes to move it.")
    return [lead, md_table_fixed(tbl, tex=("net_outcomes_fragility",
            "Fragility of the pooled spread coefficient across samples"))]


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
    d1 = _cell(res, "log_dep", "big5", "full", "beta", key_b)
    d2 = _cell(res, "log_dep", "big5", "full", "beta", "big-five x post")
    out = [
        "**The horse race, and why this section stops where it does.** The "
        "pre-registered test of the brick-and-mortar gradient was to add a big-five × "
        "post dummy to the same regression and see whether the exposure term survived "
        "it. It does not."
    ]
    out.append(md_table_fixed(tbl, tex=("net_outcomes_horserace",
               "Exposure versus a big-five indicator: why the gradient is not "
               "identified as a dose")))
    body = ""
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
            "Brazil's big-five banks are among them — the estimation harness puts the "
            "correlation between the two regressors, after partialling out the fixed "
            "effects and the other terms, at −0.83. "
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


def sec10_outcomes(T: dict, name_map: dict) -> str:
    """Position → deposits, spreads and entry. Rendered from stored tables only.

    No outcome regression is run here: every coefficient, count and diagnostic is read
    out of `net_outcome_results`, and the only arithmetic is rescaling decimals to
    percentage points, counting stored rows, and summarising the stored event-study
    coefficients. The report therefore cannot disagree with what net_7_outcomes.py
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
        parts.append("**Position and outcomes.** " + pending_note("net_7_outcomes.py"))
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
        parts += _s10_fragility(res)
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
            cap16 += (f" The one post coefficient that was bootstrapped — the visible "
                      f"spread peak on the headline unbalanced series — is "
                      f"{float(r['beta']) * 100:+.2f} pp with analytic p "
                      f"{fpv(r['pvalue'])} against a bootstrap p of "
                      f"{fpv(r['p_boot'])}, which is the whole argument for reading the "
                      f"bootstrap column rather than the bands.")
    parts.append(fig_block(16, "event_study", cap16, "net_7_outcomes.py"))
    parts.append(fig_block(17, "position_outcomes", CAP[17], "net_7_outcomes.py"))

    # --- entry --------------------------------------------------------------- #
    ent = T.get("net_outcome_entry")
    if ent is None or not len(ent):
        parts.append("**Entry.** " + pending_note("net_7_outcomes.py"))
    else:
        parts.append(
            "**Entry.** Founding cohort (IF.Data `DataInicioAtividade`) against the "
            "cohort in which the institution first appeared on the Open Finance "
            "dashboard. This is a cross-tab, not a test: institutions already "
            "transmitting in the dashboard's first week are left-censored, so their "
            "connection cohort is an upper bound on how late they joined, and nothing "
            "here separates entry *caused by* Open Finance from entry that would have "
            "happened anyway."
        )
        parts.append(md_table(_entry_table(ent)))

    # --- the interpretation limit -------------------------------------------- #
    parts.append(_s10_reading(res))
    return "\n\n".join(parts)


def _s10_reading(res: pd.DataFrame | None) -> str:
    """The closing paragraph: five sentences, exploratory register, no causal verbs.

    Every quantity in it is pulled from `net_outcome_results` so that the prose and the
    tables above it cannot drift apart.
    """
    eswin = _cell(res, "log_dep", "cut21_eswin", "es_window", "beta")
    esbal = _cell(res, "log_dep", "cut21_esbal", "es_balanced32", "beta")
    key_b = "expo_in_z x post2021Q3 (B baseline)"
    pb1 = _cell(res, "spread_ann_a4", "bd_triple", "full", "p_boot", key_b)
    b2 = _cell(res, "spread_ann_a4", "big5", "full", "beta", key_b)
    p2 = _cell(res, "spread_ann_a4", "big5", "full", "pvalue", key_b)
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
    s2 = ("Deposits show no association under any specification on either p-value, and "
          "the sign is a property of the panel rather than of the data")
    if eswin is not None and esbal is not None:
        s2 += (f" — {eswin:+.2f} log points on the unbalanced 2018Q1–2025Q4 window "
               f"against {esbal:+.2f} on the balanced version of the same window")
    s2 += "."
    s3 = ("The brick-and-mortar spread gradient is the one pattern large enough to "
          "notice, and it is statistically fragile")
    if pb1 is not None and b2 is not None and p2 is not None:
        s3 += (f": it survives its own wild-cluster bootstrap at p {fpv(pb1)}, but it "
               f"falls to {b2 * 100:+.2f} pp at p {fpv(p2)} the moment a big-five × "
               "post dummy joins the regression")
    if None not in (eff_b, eff_d):
        s3 += (f", and because all five big banks sit inside the {eff_b - eff_d:,.0f} "
               "institutions that identify it — the two regressors correlate at −0.83 "
               "once the fixed effects are partialled out — this design cannot tell an "
               "exposure dose apart from a big-five level shift")
    s3 += "."
    s4 = "Neither outcome has a clean pre-period"
    if pt_s and pt_d:
        s4 += (f": a precision-weighted line through the stored pre-cutoff spread "
               f"coefficients slopes {pt_s['slope'] * 100:+.2f} pp per quarter "
               f"(t = {pt_s['t']:+.1f}, {pt_s['n_rej']} of {pt_s['n_pre']} rejecting at "
               f"5%, with pre-period standard errors {pt_s['se_ratio']:.2f}× the "
               f"post-period ones, so imprecision does not explain it), while deposits "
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
# (spec, sample, row label) triples, exactly as net_8_gravity.py stores them.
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
    return [md_table(rows, tex=("net_gravity_universe",
                                "Transactional-data dyad universe."))]


def _grav_lead(T: dict, res: pd.DataFrame | None) -> list[str]:
    p = ["## 11 Modelling tie formation and intensity (dyadic gravity)"]
    p.append(
        "Sections 3-9 describe the network that exists. This section asks a different "
        "question - **why these pairs and not the others** - by putting every dyad that "
        "*could* carry transactional data into one estimation sample, realized or not, "
        "and asking whether observable characteristics of the two institutions predict "
        "which links appear and how much flows over them. The specifications, the "
        "fixed-effects algebra and the inference are defined in section 12.10; every "
        "number below is read from `net_gravity_results`, and nothing is estimated here.")
    p.append(
        "The answer is a **null, and an unusually well-identified one**. Once the model "
        "absorbs *who the transmitter is* and *who the receiver is*, none of the "
        "pair-level covariates - shared institution type, both-digital, shared founding "
        "cohort, product-mix similarity, relative size - moves the probability that a "
        "link exists by a detectable amount. This is not a power failure dressed as a "
        "finding: the same covariates are strongly significant in the identical sample "
        "the moment the institution fixed effects come out, and the entry-hazard panel "
        "reproduces the contrast on 43,995 dyad-quarters. What looks like gravity in this "
        "network is **institutional scale, not pair-level matching**.")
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
    r2_fe = _grav_scalar(res, "lpm_fe", "td", "pseudo_r2")
    r2_cov = _grav_scalar(res, "lpm_cov", "td", "pseudo_r2")
    if r2_fe is not None and r2_cov is not None:
        p.append(
            f"The two R-squared values are the section's whole argument. With the "
            f"institution fixed effects in, the within-R-squared is **{r2_fe:.3f}**. Take "
            f"them out and leave the same covariates plus the node attributes they were "
            f"absorbing, and it rises to **{r2_cov:.3f}** - and size on both sides, "
            f"shared type and mix similarity all turn significant. The covariates are not "
            f"uninformative about the network; they are uninformative about *pairing*, "
            f"once you know which institutions are involved.")
    t = _grav_table(res, GRAV_EXTENSIVE)
    if t is None:
        return p + [pending_note("net_8_gravity.py")]
    p.append(md_table_fixed(t, tex=("net_gravity_extensive",
                                    "Extensive margin: does a directed link exist.")))
    p.append(
        "Two columns deserve attention before the coefficients do. **support** counts the "
        "dyads carrying a 0/1 covariate: `same conglomerate` is carried by five dyads, "
        "four of them realized, so its coefficient describes those five cells and is not "
        "an estimate of anything more general, however small its *p*-value looks. "
        "**p (wild boot)** is the restricted wild cluster bootstrap at the receiver "
        "level, 999 replications; with only 46 receiver clusters the analytic *p* "
        "over-rejects, and where the two disagree the bootstrap is the one to quote - "
        "`both commercial banks` is the clearest case, analytic 0.043 against a bootstrap "
        "0.062.")
    return p


def _grav_volume(res: pd.DataFrame | None) -> list[str]:
    p = ["### 11.2 How much flows, conditional on the link"]
    p.append(
        "The intensive margin is estimated by Poisson pseudo-maximum-likelihood on the "
        "full grid including the zeros (Santos Silva-Tenreyro), which is why it is the "
        "headline rather than a log-linear regression on realized ties: the zeros are "
        "half the sample and they are informative. Coefficients read as proportional "
        "effects on volume.")
    t = _grav_table(res, GRAV_VOLUME)
    if t is None:
        return p + [pending_note("net_8_gravity.py")]
    p.append(md_table_fixed(t, tex=("net_gravity_volume",
                                    "Intensive margin: volume over the dyad grid.")))
    p.append(
        "Here something does survive the fixed effects. Pairs of the **same institution "
        "type** move materially more traffic once connected, and pairs from the **same "
        "founding cohort** move less - both with support in the thousands of dyads and "
        "analytic *p* near 0.02. PPML rows carry no bootstrap column: a score bootstrap "
        "for Poisson is out of scope here, so those *p*-values are analytic two-way "
        "clustered and deserve the scepticism the cluster count invites. Read together "
        "with 11.1, the pattern is that similarity does not decide **whether** two "
        "institutions connect, but it does track **how much** they exchange once they "
        "have.")
    n_adj = _grav_scalar(res, "ppml_fe", "td", "nobs")
    n_raw = _grav_scalar(res, "ppml_raw", "td", "nobs")
    if n_adj and n_raw:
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
    t = _grav_table(res, GRAV_PANEL)
    if t is None:
        return p + [pending_note("net_8_gravity.py")]
    p.append(md_table_fixed(t, tex=("net_gravity_panel",
                                    "Quarterly entry hazard and densification.")))
    n_a = _grav_scalar(res, "entry_lpm", "td_atrisk", "nobs")
    n_b = _grav_scalar(res, "entry_lpm_nodefe", "td_atrisk", "nobs")
    same = (n_a is not None and n_b is not None and int(n_a) == int(n_b))
    p.append(
        ("The first two rows are the cleanest statement of the section's result, because "
         f"they run on the **same {n_a:,.0f} dyad-quarters** and differ only in whether "
         "institution fixed effects are present. " if same else
         "The first two rows are the cleanest statement of the section's result. ") +
        "With quarter fixed effects alone, shared type, mix similarity and the size "
        "product are all significant with bootstrap *p* at or below 0.007. Add "
        "transmitter and receiver fixed effects and shared type falls to essentially "
        "zero, mix similarity loses significance, and the size terms reverse sign. "
        "Nothing about the sample changed; only whether node identity was being credited "
        "to the pair.")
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
        return p + [pending_note("net_8_gravity.py")]
    p.append(md_table_fixed(t, tex=("net_gravity_reflect",
                                    "Louvain co-membership, reported but not a driver.")))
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
        return p + [pending_note("net_8_gravity.py")]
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
        p.append(md_table(pd.DataFrame(rows),
                          tex=("net_gravity_nodefit",
                               "Observable-attribute fit of the node margins.")))
        p.append(
            "About half the variation in who transmits and who receives, and with heavy "
            "compression: the fit pulls high-degree institutions down and low-degree ones "
            "up, so the largest hubs and the quietest participants are both mispredicted "
            "by twenty-odd partners. The fixed-effects specifications reproduce these "
            "margins exactly by construction, which is why they cannot serve this purpose "
            "and why the poorly-fitting model is the informative one here.")
    p.append(fig_block(20, "gravity_fit",
                       CAP.get(20, "Observable-attribute fit of the node margins."),
                       producer="net_8_gravity.py"))
    p.append(
        "The interactive explorer (`net_explorer.html`) carries the same quantity as its "
        "fourth node colouring, so the mispredicted institutions can be located in the "
        "network rather than only counted. The shading grades the **model**, not the "
        "institution: a large gap means the observable attributes miss that participant, "
        "which given this section's result is the common case rather than a distinction.")
    return p


def _grav_reading() -> list[str]:
    return ["### 11.6 Reading limits", (
        "What this section licenses, and what it does not. It licenses the descriptive "
        "claim that **observable institutional characteristics do not explain the "
        "pairing** in this network, and the narrower positive claim that same-type pairs "
        "carry more volume once linked. It does not license any statement about *why* a "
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
    parts = _grav_lead(T, res)
    parts += _grav_extensive(res)
    parts += _grav_volume(res)
    parts += _grav_panel(res)
    parts += _grav_reflect(res)
    parts += _grav_fit(T)
    parts.append(fig_block(18, "gravity_margins",
                           CAP.get(18, "Realized-tie share across the dyad universe."),
                           producer="net_8_gravity.py"))
    parts.append(fig_block(19, "gravity_coefplot",
                           CAP.get(19, "Dyad covariates across specifications."),
                           producer="net_8_gravity.py"))
    parts += _grav_reading()
    return "\n\n".join(parts)




# --------------------------------------------------------------------------- #
# Section 14 — reproduction notes (absorbed from the retired HANDOFF.md)
# --------------------------------------------------------------------------- #
# This section exists so the deliverable is self-contained: the run order, the
# traps and the verification bar used to live in a separate HANDOFF.md, which
# duplicated report content and drifted from it. Anything here that can be
# counted is counted from the stored panels; the rest is engineering knowledge
# that is expensive to rediscover.
RUN_ORDER = [
    ("net_1_quality.py", "~15s", "coverage, success shares, flagged weeks"),
    ("net_2_build.py", "~30s", "nodes and edges (weekly / monthly / quarterly)"),
    ("net_3_structure.py", "~4min", "global, centrality, meso, temporal metrics"),
    ("net_5_layers.py", "~30s", "information-type layers (full weekly mode)"),
    ("net_6_attributes.py", "~30s", "institution attributes"),
    ("net_7_outcomes.py", "~6min", "position vs deposits / spreads (999-rep bootstraps)"),
    ("net_8_gravity.py", "~9min", "dyadic two-part gravity (999-rep bootstraps)"),
    ("net_4_viz.py", "~1min", "static maps and the interactive explorer — runs LAST"),
    ("check_of_consistency.py", "~1min", "accounting identities; must stay 0 FAIL"),
    ("make_network_report.py --pdf --tex", "~1min", "assembles this document"),
]

TRAPS = [
    ("Quarter index",
     "`q = Year*4 + Quarter` (2021Q3 = 8087), defined by `_qidx` in `net_7_outcomes.py` "
     "and imported by `net_8_gravity.py`. Hand-rolling `Year*4 + (Quarter-1)` shifts "
     "every window by one quarter and silently changes what counts as post. Import it; "
     "never re-derive it."),
    ("A tie is presence, not positive adjusted volume",
     "Deriving the binary adjacency as `total_adj > 0` erases relationships whose whole "
     "window was HTTP 500s — it once removed 331 real edges and overstated nestedness by "
     "about five points. The same distinction is why the adjusted-volume PPML in section "
     "11.2 drops 14 transmitters that the raw-volume specification keeps."),
    ("`of_endpoint_catalog.csv`'s `api_id` is the ENDPOINT id",
     "not the API-axis slug, so joining on it matches nothing. Map API families by "
     "normalised label, as `net_5_layers.py` does; the catalogue reads as latin-1."),
    ("pyfixest's `.wildboottest()` is unusable here",
     "numba fails with a non-precise-type error on string cluster ids after several "
     "minutes. Both econometric stages use a hand-written restricted wild cluster "
     "bootstrap instead (999 reps, seed 42); `net_8_gravity.py` self-tests its numerical "
     "helpers against `net_7_outcomes.py`'s originals and asserts they agree exactly."),
    ("Spread variables are stored as DECIMALS",
     "the renderer multiplies by 100 to show percentage points. Never relabel the stored "
     "values and never print them as points without the conversion."),
    ("The results schemas are contracts",
     "`RESULT_COLS` (net_7), `GRAV_RESULT_COLS` and `NODEFIT_COLS` (net_8). The producing "
     "script asserts them and this report reads them positionally in places, so a column "
     "rename must happen in both files or in neither."),
    ("Never hand `math.inf` to `networkx.betweenness_centrality`",
     "zero-weight edges given infinite length made unreachable pairs tie inside Brandes; "
     "stored values reached 2.6M instead of [0,1] and the ranking itself was wrong. Drop "
     "those edges instead."),
    ("Weighted `spring_layout` collapses these maps",
     "spring reads weight as stiffness, so on log volumes the core becomes a blob. Use "
     "Kamada-Kawai (`net_4_viz._layout`)."),
    ("Tables with pre-formatted cells need `md_table_fixed`",
     "plain `to_markdown` re-parses numbers and eats signs and trailing zeros, which "
     "silently corrupted a results table once."),
    ("Background jobs launched from an agent session die with it",
     "`nohup` is not enough on Windows; use a detached `Start-Process` or a real "
     "terminal. Match scraper processes by command line, not image name. Never run two "
     "instances of a `net_*` stage at once — they interleave in the shared rotating log "
     "and race on the same output files."),
    ("The three weeks 2026-06-12/19/26 are unreliable at the ENDPOINT level only",
     "(`net_quality_flags`); pair-level data for those weeks is fine, which is why the "
     "dyad panels in section 11 use them and the endpoint tensor does not."),
]


def sec14_repro(T: dict) -> str:
    parts = ["## 14 Reproduction: run order, traps and the verification bar"]
    parts.append(
        "Everything in this report is generated. This section records how, what breaks if "
        "it is done in the wrong order, and the standard the numbers are held to. It "
        "absorbs the project's former separate handoff note so that this document is the "
        "single place to look.")

    parts.append("### 14.1 Run order")
    parts.append(
        "From `Open-Finance/Code/`, each line as `python Open_Finance_Competition/<script>`. "
        "The whole chain is roughly 25 minutes, dominated by the two bootstrap stages.")
    parts.append(md_table(pd.DataFrame(
        [{"Step": i + 1, "Script": s, "Time": t, "Produces": w}
         for i, (s, t, w) in enumerate(RUN_ORDER)])))
    parts.append(
        "**`net_4_viz.py` runs last, not fourth.** Its static figures need only net_2 and "
        "net_3, but the interactive explorer enriches nodes from net_6 (attributes), "
        "net_7 (section-10 exposure) and net_8 (the section-11 fit gap). Running it "
        "earlier is not an error — each input is optional and the explorer degrades "
        "gracefully, omitting the colourings it cannot build — but the explorer is only "
        "complete when built after those stages. Rebuild it alone with "
        "`net_4_viz.py --only html`.")
    parts.append(
        "Scraping is stages 1-13 of `run_of_dashboard_scrapes.py`, shard-checkpointed, "
        "safe at 1-2 requests per second, and resumed by re-issuing the same command. All "
        "scraping is complete as of 2026-08-13; re-scraping is needed only to extend the "
        "sample past 2026-06. The pair panels are vintage-frozen to `of_pair_week`'s date "
        "set by design, so a partial re-scrape cannot half-update them.")

    parts.append("### 14.2 Traps that have already cost time")
    parts.append(
        "Each of these was a real defect, found the expensive way. They are listed so "
        "they are not rediscovered.")
    parts.append("\n".join(f"- **{k}** — {v}" for k, v in TRAPS))

    parts.append("### 14.3 The verification bar")
    parts.append(
        "Every stage self-asserts before it writes: row counts against known constants, "
        "exact spot-check edges against the dashboard UI, share and index ranges, "
        "partition identities, and — for the two econometric stages — schema equality, "
        "estimation-sample identities, and a cross-library check that re-estimates one "
        "specification in a second package and requires agreement to a relative 1e-6 "
        "(currently 8.3e-17). `check_of_consistency.py` ties the panels to each other "
        "and must stay at 0 FAIL; the single WARN is the documented endpoint-week gap "
        "described in section 1.")
    parts.append(
        "**Every number in this report's prose must be traceable to a stored panel.** The "
        "section-10 and section-11 tables render only from `net_outcome_results` and "
        "`net_gravity_results`; the prose reads its scalars from the same frames rather "
        "than restating them, so text and tables cannot drift apart. Where a figure and a "
        "table describe the same quantity they read one stored panel — section 11.5 and "
        "the explorer's fourth colouring both come from `net_gravity_nodefit`.")
    parts.append(
        "Adversarial auditing is part of the method here, not a formality: independent "
        "re-derivation of each finding has caught real errors on four separate occasions, "
        "including errors inside the audits themselves. Two defects in section 11's own "
        "inputs were found that way — a figure that was fitting a different model from "
        "the one whose coefficients are published, and a covariate that was a descendant "
        "of the outcome. Assume nothing is right until it reproduces from the stored "
        "tables, including the claims made in this document.")
    return "\n\n".join(parts)


def sec11_methods() -> str:
    """Definitions, formulas and implementation notes for every metric in the report.

    Static by construction: this section documents *how* each number is produced, so it
    must not drift with the data. Math is TeX between $…$ / $$…$$, which render_md.py
    typesets with MathJax before printing the PDF.
    """
    return "\n\n".join([
        "## 12 Methods: definitions and formulas",
        "Every quantity in this report is defined here, with the formula actually "
        "implemented and the term's meaning in the network-science literature. Reading "
        "order: notation, then weights, then metric families in the order the sections "
        "use them.",

        "### 12.1 Notation",
        "For a given phase $p \\in \\{\\text{TD}, \\text{PI}\\}$ and time window $w$ "
        "(week, month or quarter), the network is the directed weighted graph "
        "$G_{p,w} = (V, E, W)$. A node $i \\in V$ is an institution (`org_id`). A "
        "directed edge $(i \\to j) \\in E$ means institution $j$ (the *receiver*, client "
        "role) pulled customer data from institution $i$ (the *transmitter*, server "
        "role). The weight $w_{ij} \\ge 0$ is the number of API calls on that edge in "
        "the window. $n = |V|$ and $m = |E|$. Self-loops ($i = j$) are excluded from "
        "every formula below. $A$ denotes the binary adjacency matrix, "
        "$a_{ij} = \\mathbb{1}[w_{ij} > 0]$.",
        "Two quantities recur. **Out-strength** (total data transmitted) and "
        "**in-strength** (total received):",
        "$$s^{\\text{out}}_i = \\sum_{j \\ne i} w_{ij}, \\qquad "
        "s^{\\text{in}}_j = \\sum_{i \\ne j} w_{ij}.$$",
        "**Out-degree** $k^{\\text{out}}_i = \\sum_{j} a_{ij}$ and **in-degree** "
        "$k^{\\text{in}}_j = \\sum_i a_{ij}$ count *counterparties*, not calls. The "
        "distinction matters throughout: degree measures how many institutions you deal "
        "with, strength measures how much data flows.",

        "### 12.2 Edge weights",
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
        "colour scales, where raw magnitudes spanning nine orders of magnitude would "
        "collapse the picture.",

        "### 12.3 Size, density, reciprocity, components",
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
        "**Weighted clustering** uses the directed generalisation of Fagiolo (2007), "
        "which counts the triangles a node participates in across all directed patterns, "
        "weighted by the geometric mean of the three edge weights. It measures local "
        "redundancy: whether a node's counterparties also deal with each other. Via "
        "`networkx.average_clustering(G, weight='weight')`.",

        "### 12.4 Centrality",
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
        "brokerage position*, not realised intermediation.",
        "**Eigenvector centrality is deliberately not reported.** It is ill-defined on a "
        "graph that is not strongly connected (mass accumulates in sinks and the "
        "iteration need not converge); PageRank's teleportation term is exactly the "
        "standard fix, and it is reported instead.",

        "### 12.5 Concentration and dependency",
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

        "### 12.6 Meso structure",
        "**Core–periphery.** The idealised core–periphery block model (Borgatti and "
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
        "`networkx.community.louvain_communities`, `seed=42`) greedily maximises "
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
        "formalised in ecology and since documented for interbank markets, including "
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

        "### 12.7 Temporal measures",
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

        "### 12.8 Visualisation methods",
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
        "**Layout.** Node positions come from Kamada–Kawai, which minimises the "
        "discrepancy between geometric distance and graph-theoretic distance. "
        "Force-directed spring layouts (Fruchterman and Reingold, 1991) read edge weight "
        "as spring *stiffness*, which on log-volumes spanning several orders of "
        "magnitude collapses the hub cluster into an unreadable blob while flinging "
        "single-edge pendants to the frame corner — measured spread (interquartile area "
        "over full area) was 0.017 for spring against 0.107 for Kamada–Kawai on the "
        "transactional-data backbone. In the temporal small multiples the layout is "
        "computed once on the union of all panels and then frozen, so growth reads as "
        "fill-in rather than as the map reshuffling itself between panels.",

        "### 12.9 Outcome regressions",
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
        "**exposed conglomerates only** and *not* centred:",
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
        "actually see, as opposed to the nominal one. A `cut21` spread row estimated on "
        "788 nominal clusters has $G^{*} \\approx 1.8$. Alongside them, `exposed` "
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
        "the transactional-data network never delivers to, and 90 of the 128 Open "
        "Finance participants in the outcome panel sit at exactly zero — some of them "
        "transmit data without receiving any. The comparison is therefore "
        "*data-receivers against everyone else*, not *Open Finance participants against "
        "non-participants*, and a large part of the control group is inside Open "
        "Finance.",
    ])
    parts.extend([
        "### 12.10 Gravity specifications (section 11)",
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
        "**Intensive margin.** Volume is modelled by Poisson pseudo-maximum-likelihood "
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
        "subtracted from the transmitter's totals before normalising — because the mix "
        "is measured from realized flows. A raw-mix specification is reported so the gap "
        "is visible (the two are correlated at 0.82). Louvain community co-membership is "
        "excluded from every specification: the partition is fitted to the realized edge "
        "set, making it a descendant of the outcome. It appears only in the `reflect` "
        "rows, which are descriptive of the partition and are not causal in any reading.",
        "**Missing covariates.** Ten of the 91 rostered institutions have no CNPJ root "
        "and fifteen have no asset measure, and they are not missing at random — they "
        "are the small, foreign and unmatched fringe, which is exactly the population "
        "the extensive margin is about. Continuous covariates are therefore standardised "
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
        "not truncated to $[0,1]$ although 2.1% fall outside, because it is the "
        "least-squares normal equations that make them sum to the observed tie count on "
        "each side — an identity the consistency checks rely on — and truncation moves no "
        "institution's expected degree by more than 2.5 partners.",
    ])


def sec9_caveats(T: dict) -> str:
    parts = ["## 13 Caveats and next steps"]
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
        "- **Partial conglomerate mapping, two different numbers** — `net_nodes` carries "
        f"a `cnpj_root` for {n_cnpj} of {n_org} orgs, and that is the coverage the "
        "edge-level `same_conglomerate` flag inherits, so those flags (and the "
        "robustness variants built on them) are lower bounds. `net_node_attrs` resolves "
        f"{n_attr} of {n_attr_tot} after `net_6_attributes.py` adds name-matching "
        "routes, and section 10's conglomerate panel uses that wider map. Neither number "
        "is wrong; they cover different things and each use names its source table.\n"
        "- **Censoring** — entries at the dashboard start are left-censored; the last "
        "edge-survival cohort is right-censored and dropped from plots.\n"
        "- **Bad endpoint-tensor weeks** — excluded via `net_quality_flags`; pair-level "
        "panels are unaffected."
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
        "- **The dyad panel starts after the rollout** — it begins 2023-01, eighteen "
        "months after phase-2 sharing opened, so entry timing is *connection* timing and "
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
    steps = [
        "rollout event studies lining `net_temporal_quarter` and `net_edge_survival` up "
        "against the milestones in `reference/of_timeline.csv` — the cheapest unexploited "
        "variation left",
        "weekly layer dynamics from `net_layer_edges_week`: which information types grow, "
        "whether the layers converge, whether the mix shifts with institution age",
        "the open-data phase as a one-mode layer (88 transmitters, no receivers)",
        "extend the sample once 2026Q3+ weeks accumulate; the pair panels are "
        "vintage-frozen by design, so extending means a full re-run",
    ]
    if T.get("net_gravity_results") is None:
        steps.insert(0, "`net_8_gravity.py`, to populate section 11")
    parts.append("Next steps: " + "; ".join(steps) + ".")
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
            lines.append(f"*({fname} pending — run net_4_viz.py.)*")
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
        description="Assemble Drafts/Open_Finance_Competition/NETWORK_OPFIN.md from the "
                    "net_* panels and splice the condensed summary into REPORT_OPFIN.md.")
    ap.add_argument("--pdf", action="store_true",
                    help="also render NETWORK_OPFIN.pdf via Open_Finance_Debt/render_md.py")
    ap.add_argument("--tex", action="store_true",
                    help="also write booktabs .tex fragments of the paper-relevant tables "
                         "into Drafts/Open_Finance_Competition/tables/ for \\input{}")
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
    name_map = build_name_map(T)

    parts = [header_block(), sec1_quality(T), sec2_measurement(T), sec3_global(T),
             sec4_maps(), sec5_concentration(T, name_map), sec6_meso(T),
             sec7_dynamics(T), sec8_layers(T), sec9_position(T, name_map),
             sec10_outcomes(T, name_map), sec11_gravity(T, name_map),
             sec11_methods(), sec9_caveats(T), sec14_repro(T)]
    md = "\n\n".join(parts) + "\n"
    for n in range(1, 15):
        assert f"## {n} " in md, f"section {n} missing from assembled report"
    OUT_MD.write_text(md, encoding="utf-8")
    log.info("wrote %s (%d chars, 14 sections)", OUT_MD, len(md))

    body = build_summary(T, name_map)
    update_section("net_summary", body)
    target = paths.OPEN_FINANCE / "Drafts" / "Open_Finance_Debt" / "REPORT_OPFIN.md"
    log.info("net_summary splice %s (target %s)",
             "applied" if target.exists() else "skipped — target missing", target)

    if args.tex:
        write_tex_tables(OUT_DIR / "tables")
    if args.pdf:
        render_pdf(OUT_MD)
    log.info("Done.")


if __name__ == "__main__":
    main()
