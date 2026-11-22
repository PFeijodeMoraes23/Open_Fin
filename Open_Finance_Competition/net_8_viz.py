"""net_8_viz.py — static network figures (n5-n12) + interactive pyvis explorer.

Author: Pedro Feijo de Moraes

Consumes the canonical network panels written by net_2_build.py and the metric
tables written by net_3_structure.py; produces the visual layer of the
information-transmission network analysis:

    figures/n5_network_map_td.png        TD latest-4-quarter disparity-backbone map
    figures/n6_network_map_pi.png        PI, same recipe
    figures/n7_adjacency_heatmap.png     TD all-time incidence, core-first ordering
    figures/n8_flows_top.png             top-15 x top-15 flow ribbons (TD, latest 4Q)
    figures/n9_temporal_maps.png         6 frozen-layout TD backbone snapshots
    figures/n10_concentration_series.png HHI / dependency HHI / CR4 / top-share band
    figures/n11_degree_distributions.png degree + strength CCDFs per phase
    figures/n12_edge_survival.png        cohort survival + quarterly Jaccard
    figures/n21_removal_curves.png       node-removal exposure curves, latest quarter
    figures/n23_payment_initiation.png   PI ramp, receiver flip, supply, funnel
    ../net_explorer.html                 interactive two-phase explorer (pyvis, offline)

The explorer optionally enriches nodes from later stages — attributes (net_6),
section-10 exposure (net_7) and the gravity fit gap (net_8). Each is loaded only if
present, so this script still runs standalone at its place in the pipeline; but to
embed all of them the explorer must be rebuilt AFTER those stages, which is why the
documented run order puts net_8_viz.py last. Re-running it costs about a minute.

Design notes:
  * Backbone = disparity filter (Serrano et al. 2009), alpha=0.05: an edge is kept
    if it survives the out-side test at the transmitter OR the in-side test at the
    receiver, p = (1 - w/s_i)^(k_i - 1) < alpha; degree-1 endpoints keep their edge.
    A global threshold would erase the multiscale hubs (top-100 pairs = 90.7% of
    volume); the disparity filter preserves locally significant spokes.
  * Memberships (map colors, heatmap ordering) are recomputed HERE — Louvain
    (seed=42) and a Borgatti-Everett discrete core fit on the exact window graph
    being drawn — self-contained, no dependency on net_3 quarterly labels. The
    backbone is a display filter only; communities/cores come from the full
    window graph.
  * Self-loops (transmitter_id == receiver_id) are excluded from every graph,
    metric and figure.
  * Weights doctrine: adj = success-adjusted volume (default metric weight);
    log = log1p(adj) for layouts, widths, heatmap shading; bin for presence.
  * Every stochastic call gets seed=42.

Usage (from Open-Finance/Code/Open_Fin/, after net_2_build.py and net_3_structure.py):
    python Open_Finance_Competition/net_8_viz.py
    python Open_Finance_Competition/net_8_viz.py --only n5 n6 html
"""
from __future__ import annotations

import argparse
import logging
import datetime as _dt
import math
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402
import net_names  # noqa: E402
import net_paper  # noqa: E402
import net_paper_text  # noqa: E402
from net_paper import txt  # noqa: E402

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402
import matplotlib        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.dates as mdates        # noqa: E402
import matplotlib.patheffects as pe      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize   # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import Bbox    # noqa: E402
import networkx as nx    # noqa: E402
from pyvis.network import Network  # noqa: E402

PROC = paths.PROCESSED
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"
HTML_DIR = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition"

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
GRAY = "#999999"
# ---- bank type: a cross-paper contract, NOT an Okabe-Ito choice -------------
# B (brick-and-mortar / incumbent) and D (digital) are colored EXACTLY as the
# sibling Deposit Competition paper colors them: Egan_et_al_2025_Rep/desc_2.py
# defines B_COLOR = "#1565C0" / D_COLOR = "#E64A19", and the same pair is used in
# its analysis_3_additional_figures.py, analysis_2_account_vs_volume_figure.py,
# diag_entry_dynamics.py and diag_phi_mc_recovery.py. A reader holding both papers
# must never see blue mean "incumbent" in one and "digital" in the other, so these
# two hexes are deliberately NOT taken from the OKABE list the rest of this file
# uses — do not "fix" them back to it. net_6_outcomes.py imports this dict (and
# BD_NAME) rather than repeating the mapping; the explorer's choke-edge highlight
# was moved off #D55E00 because D's #E64A19 made the two indistinguishable.
BD_COLOR = {"B": "#1565C0", "D": "#E64A19"}
BD_NAME = {"B": "brick-and-mortar", "D": "digital"}
PHASES = ["transactional-data", "payment-initiation"]
PHASE_SHORT = {"transactional-data": "TD", "payment-initiation": "PI"}
PHASE_WORDS = {"transactional-data": "Transactional data",
               "payment-initiation": "Payment initiation"}
# Panels behind each figure, for the paper sidecar (net_paper.prepare).
FIG_PANELS = {
    "n5_network_map_td.png": ("net_edges_quarter", "net_meso_node_quarter"),
    "n6_network_map_pi.png": ("net_edges_quarter",),
    "n7_adjacency_heatmap.png": ("net_edges_week", "net_meso_node_quarter"),
    "n8_flows_top.png": ("net_edges_quarter",),
    "n9_temporal_maps.png": ("net_edges_quarter", "net_meso_node_quarter"),
    "n10_concentration_series.png": ("net_metrics_global_week", "net_metrics_node_month"),
    "n11_degree_distributions.png": ("net_edges_quarter",),
    "n12_edge_survival.png": ("net_edge_survival", "net_temporal_quarter"),
    "n21_removal_curves.png": ("net_removal_curve_quarter",),
    "n23_payment_initiation.png": ("net_edges_month", "net_edges_quarter",
                                   "net_pi_usage_quarter", "net_funnel_week"),
}
PHASE_COLOR = {"transactional-data": OKABE[0], "payment-initiation": OKABE[1]}
ALPHA_DEFAULT = 0.05
N9_QUARTERS = ["2023Q1", "2023Q3", "2024Q2", "2025Q1", "2025Q3", "2026Q2"]

# ---- node-removal curves (n21 and the Node removal tab) --------------------
# Display order, label and color for the removal strategies. `random` is the
# benchmark and wears the neutral gray the rest of the file reserves for
# "no information"; the four targeted rankings get Okabe-Ito hues.
REMOVAL_STRATS = (
    ("out_strength", "By out-strength", OKABE[0]),
    ("total_strength", "By total strength", OKABE[3]),
    ("pagerank_send", "By transmitting PageRank", OKABE[2]),
    ("core_first", "Core first", OKABE[4]),
    ("random", "Random (mean of 100 draws)", GRAY),
)
REMOVAL_STRAT_LABEL = {k: lab for k, lab, _ in REMOVAL_STRATS}
# The heading over the order-of-removal table. It is a complete title fragment
# rather than a strategy label, because the table used to build its heading by
# splicing REMOVAL_STRAT_LABEL["out_strength"] into the middle of a sentence
# ("Order of removal, by out-strength — ..."), which left a label in the label tier
# doing duty as a clause and made it impossible to capitalise with the rest.
REMOVAL_ORDER_KEY = "out_strength"
REMOVAL_ORDER_TITLE = "Order of removal, ranked by out-strength"
# The two rules that govern every sentence written about these curves. They lead
# the figure and the tab rather than sitting in a footnote, for the same reason
# the betweenness caveat does: the natural reading of an attack curve is a
# cascade, and this network cannot produce one.
REMOVAL_CAVEAT = (
    "Exposure, not rerouting: an Open Finance call is a bilateral pull answered by "
    "the institution holding the data, so nothing re-routes when a node is removed "
    "and there is no cascade. These curves say how much observed volume would stop "
    "being served, and how the graph fragments — not what the traffic would do "
    "instead."
)
REMOVAL_TWO_SIDED = (
    "Volume at risk is two-sided: deleting an institution cuts its inbound AND its "
    "outbound edges, so it is not a supply share. The strategy names how nodes are "
    "RANKED for removal, never which edges are cut."
)

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 12})

log = logging.getLogger("net_8_viz")

# input parquet -> script that produces it (for the missing-input guard)
INPUTS = {
    "net_edges_week": "net_2_build.py",
    "net_edges_month": "net_2_build.py",
    "net_edges_quarter": "net_2_build.py",
    "net_nodes": "net_2_build.py",
    "net_metrics_global_week": "net_3_structure.py",
    "net_metrics_node_month": "net_3_structure.py",
    "net_edge_survival": "net_3_structure.py",
    "net_temporal_quarter": "net_3_structure.py",
}


# --------------------------------------------------------------------------- infra
def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_8_viz.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _guard_inputs() -> None:
    missing = [(n, s) for n, s in INPUTS.items() if not (PROC / f"{n}.parquet").exists()]
    if missing:
        for name, script in missing:
            log.error("missing input %s — run `python Open_Finance_Competition/%s` first",
                      PROC / f"{name}.parquet", script)
        raise SystemExit(2)


def _read(name: str) -> pd.DataFrame:
    df = pd.read_parquet(PROC / f"{name}.parquet")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    log.info("read %s: %d rows", name, len(df))
    return df


def _pick(df: pd.DataFrame, candidates: list[str], table: str) -> str:
    """First present column among candidates; exit 2 with a clear message otherwise."""
    for c in candidates:
        if c in df.columns:
            return c
    log.error("%s has none of the expected columns %s (found: %s) — check net_3_structure.py",
              table, candidates, list(df.columns))
    raise SystemExit(2)


def _save(fig, fname: str) -> None:
    net_paper_text.apply(fig, fname)                     # Part S: paper only
    out = net_paper.prepare(fig, FIG, fname, FIG_PANELS.get(fname, ()))  # FIG/fname unless --paper
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info("figure written: %s", out)


def _trunc(s: str, n: int = 18) -> str:
    s = str(s)
    if net_paper.is_paper():    # paper names are short already; never an ellipsis (Part R)
        return s
    return s if len(s) <= n else s[: n - 1] + "…"


def _human(x: float) -> str:
    for unit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= unit:
            return f"{x / unit:.1f}{suffix}"
    return f"{x:.0f}"


def _no_self(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["transmitter_id"] != df["receiver_id"]]


def _complete_quarters(date_strs: pd.Series) -> list[str]:
    """Quarters whose last ISO-week Friday is covered by the data."""
    d = pd.to_datetime(pd.Series(sorted(set(date_strs.dropna()))))
    dmax = d.max()
    out = []
    for q in sorted(set(pd.PeriodIndex(d, freq="Q"))):
        qend = q.end_time.normalize()
        last_friday = qend - pd.Timedelta(days=(qend.weekday() - 4) % 7)
        if dmax >= last_friday:
            out.append(str(q))
    return out


# --------------------------------------------------------------- graph machinery
def build_graph(edges: pd.DataFrame) -> nx.DiGraph:
    """DiGraph from an edge frame (already windowed); weight=summed total_adj.

    Self-loops are dropped here so no caller can forget. Edge attrs: w, logw.
    """
    g = _no_self(edges).groupby(["transmitter_id", "receiver_id"], as_index=False)[
        "total_adj"].sum()
    g = g[g["total_adj"] > 0]
    G = nx.DiGraph()
    for t, r, w in g.itertuples(index=False):
        G.add_edge(t, r, w=float(w), logw=float(np.log1p(w)))
    return G


def disparity_backbone(G: nx.DiGraph, alpha: float = ALPHA_DEFAULT,
                       weight: str = "w") -> nx.DiGraph:
    """Serrano et al. (2009) multiscale backbone for a directed weighted graph.

    Keep edge (u, v) if it passes the out-side test at u OR the in-side test at v:
    p = (1 - w/s)^(k - 1) < alpha, with s and k the strength/degree on that side.
    Degree-1 endpoints keep their single edge automatically.
    """
    keep: set[tuple] = set()
    for u in G:
        out = [(v, d[weight]) for _, v, d in G.out_edges(u, data=True)]
        k = len(out)
        if k == 0:
            continue
        if k == 1:
            keep.add((u, out[0][0]))
            continue
        s = sum(w for _, w in out)
        for v, w in out:
            if (1.0 - w / s) ** (k - 1) < alpha:
                keep.add((u, v))
    for v in G:
        inc = [(u, d[weight]) for u, _, d in G.in_edges(v, data=True)]
        k = len(inc)
        if k == 0:
            continue
        if k == 1:
            keep.add((inc[0][0], v))
            continue
        s = sum(w for _, w in inc)
        for u, w in inc:
            if (1.0 - w / s) ** (k - 1) < alpha:
                keep.add((u, v))
    return G.edge_subgraph(keep).copy()


def louvain_color_map(G: nx.DiGraph) -> dict:
    """node -> hex color from Louvain communities (seed=42, weight=adj).

    Communities are ranked by total strength so OKABE[0] is always the heaviest
    community; communities beyond the 7 OKABE hues collapse to gray.
    """
    if G.number_of_edges() == 0:
        return {v: GRAY for v in G}
    comms = nx.community.louvain_communities(G, weight="w", seed=42)
    strength = dict(G.degree(weight="w"))
    comms = sorted(comms, key=lambda c: -sum(strength.get(v, 0.0) for v in c))
    color_of: dict = {}
    for i, comm in enumerate(comms):
        col = OKABE[i] if i < len(OKABE) else GRAY
        for v in comm:
            color_of[v] = col
    return color_of


CORE_COLOR, PERIPHERY_COLOR = OKABE[3], GRAY


def paper_core(meso: pd.DataFrame | None) -> set | None:
    """The pooled (all-time) TD core of net_3's core-periphery fit — the partition of
    Table net_core_members — or None when the stored panel is missing. Paper maps color
    nodes by it instead of by Louvain community (Part M2: the communities are weak and
    enter no result, so the paper does not display them)."""
    if meso is None or not {"quarter", "phase", "org_id", "is_core"} <= set(meso.columns):
        return None
    sel = meso[(meso["quarter"].astype(str) == "alltime")
               & (meso["phase"] == "transactional-data")]
    return set(sel.loc[sel["is_core"].astype(bool), "org_id"]) if len(sel) else None


def core_legend(ax, core_shown: int, periphery_shown: int, loc: str = "lower left") -> None:
    """Two-entry legend for the core/periphery coloring of the paper maps."""
    h = [plt.Line2D([], [], marker="o", ls="", ms=7, mfc=c, mec="white")
         for c in (CORE_COLOR, PERIPHERY_COLOR)]
    ax.legend(h, [f"Core ({core_shown})", f"Periphery ({periphery_shown})"],
              loc=loc, fontsize=8, frameon=True, framealpha=0.9)


def borgatti_everett_core(G: nx.DiGraph) -> tuple[set, float]:
    """Discrete Borgatti-Everett (2000) core-periphery fit on the binary digraph.

    Degree-ordered prefix sweep maximizing Pearson correlation between the
    off-diagonal adjacency and the ideal pattern delta_ij = 1{i in core or
    j in core}, followed by one swap-refinement pass. Returns (core_set, r).
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n < 3:
        return set(nodes), float("nan")
    A = (nx.to_numpy_array(G, nodelist=nodes, weight=None) > 0).astype(float)
    np.fill_diagonal(A, 0.0)
    mask = ~np.eye(n, dtype=bool)
    a = A[mask]
    a_c = a - a.mean()
    a_norm = float(np.sqrt((a_c ** 2).sum()))

    def _corr(m: np.ndarray) -> float:
        d = np.maximum.outer(m, m)[mask]
        d_c = d - d.mean()
        d_norm = float(np.sqrt((d_c ** 2).sum()))
        if d_norm == 0.0 or a_norm == 0.0:
            return -1.0
        return float((a_c * d_c).sum() / (a_norm * d_norm))

    deg = A.sum(axis=0) + A.sum(axis=1)
    order = np.argsort(-deg, kind="stable")
    best_r, best_m = -1.0, np.zeros(n)
    m = np.zeros(n)
    for c in range(1, n):
        m[order[c - 1]] = 1.0
        r = _corr(m)
        if r > best_r:
            best_r, best_m = r, m.copy()
    m = best_m
    for i in order:  # one swap-refinement pass
        m[i] = 1.0 - m[i]
        r = _corr(m)
        if r > best_r:
            best_r = r
        else:
            m[i] = 1.0 - m[i]
    core = {nodes[i] for i in range(n) if m[i] == 1.0}
    return core, best_r


def _place_labels(fig, ax, pos: dict, order: list, labels: dict,
                  sizes: dict | None = None, fontsize: float = 7.0) -> int:
    """Draw node labels greedily, skipping candidate offsets that would collide.

    The hubs sit on top of each other in the middle of the layout, so a fixed offset
    overplots names ("MERCADO PAGO" written through "BANCO INTER") and buries markers
    under text. Labels are placed in strength order — the biggest node gets its preferred
    slot — and each takes the first of sixteen ring positions whose rendered bounding box
    misses every marker and every label already placed. If all sixteen collide the label
    is dropped rather than written over something else.
    """
    fig.canvas.draw()                      # positions/extents need a renderer
    renderer = fig.canvas.get_renderer()
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    sx = max(float(np.ptp(xs)), 1e-9)
    sy = max(float(np.ptp(ys)), 1e-9)
    # markers are obstacles: node_size is in points^2, so radius_px = sqrt(s)/2 * dpi/72
    blocked: list = []
    if sizes:
        px_per_pt = fig.dpi / 72.0
        for v, s in sizes.items():
            if v not in pos:
                continue
            cx, cy = ax.transData.transform(pos[v])
            r = 0.5 * math.sqrt(max(float(s), 1.0)) * px_per_pt
            blocked.append(Bbox.from_extents(cx - r, cy - r, cx + r, cy + r))
    cands = []
    for ring in (0.026, 0.055, 0.100):
        cands += [(0.0, ring, "center", "bottom", ring), (0.0, -ring, "center", "top", ring),
                  (ring, 0.35 * ring, "left", "center", ring),
                  (-ring, 0.35 * ring, "right", "center", ring),
                  (0.75 * ring, 0.75 * ring, "left", "bottom", ring),
                  (-0.75 * ring, 0.75 * ring, "right", "bottom", ring),
                  (0.75 * ring, -0.75 * ring, "left", "top", ring),
                  (-0.75 * ring, -0.75 * ring, "right", "top", ring)]
    n_drop = 0
    for v in order:
        if v not in pos:
            continue
        x0, y0 = pos[v]
        for dx, dy, ha, va, ring in cands:
            tx, ty = x0 + dx * sx, y0 + dy * sy
            t = ax.text(tx, ty, labels[v], fontsize=fontsize, ha=ha, va=va, zorder=6)
            t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
            bb = t.get_window_extent(renderer=renderer).expanded(1.03, 1.20)
            if not any(bb.overlaps(b) for b in blocked):
                blocked.append(bb)
                if ring > 0.06:   # far slot: a leader line keeps the name attributable
                    ax.plot([x0, tx], [y0, ty], color="#999999", lw=0.5, zorder=5)
                break
            t.remove()
        else:
            n_drop += 1
    if n_drop:
        log.info("label placement: %d of %d labels dropped (no free slot)",
                 n_drop, len(order))
    return n_drop


def _layout(H: nx.DiGraph) -> dict:
    """Node positions for a backbone graph.

    Kamada-Kawai on the undirected topology, not weighted spring. spring_layout reads
    edge weight as spring STRENGTH, so the heavy core (log-volumes differ by orders of
    magnitude) collapses to a blob while single-edge pendants are flung to the frame
    corner. Measured on the transactional-data backbone of 2025Q3-2026Q2, as
    IQR-box area over full bounding-box area: 0.0035 for spring weighted by log
    volume against 0.107 for Kamada-Kawai, and spring weighted by raw volume
    collapses outright to 0.000. The fallback below passes no `weight=`, so it runs
    unweighted (0.018) and is safer than the pathology this note describes; it is
    reached only if KK fails, which needs scipy and a connected graph.
    """
    U = H.to_undirected()
    try:
        if nx.number_connected_components(U) == 1:
            return nx.kamada_kawai_layout(U)
    except Exception as exc:                       # pragma: no cover - defensive
        log.warning("kamada_kawai failed (%s); falling back to spring", exc)
    return nx.spring_layout(H, seed=42, k=2.6 / math.sqrt(max(H.number_of_nodes(), 1)),
                            iterations=400)


# ------------------------------------------------------------------- n5 / n6 maps
def fig_network_map(qe: pd.DataFrame, names: dict, phase: str, window: list[str],
                    fname: str, alpha: float, meso: pd.DataFrame | None = None) -> None:
    win = qe[(qe["phase"] == phase) & (qe["quarter"].isin(window))]
    G = build_graph(win)
    if G.number_of_edges() == 0:
        log.warning("%s: empty window graph, skipping %s", phase, fname)
        return
    B = disparity_backbone(G, alpha=alpha)
    # spring_layout pushes disconnected components to opposite corners, which squeezes
    # the giant component into an unreadable blob. Draw the giant component only and say
    # in the caption what was dropped (always a handful of isolated dyads here).
    comps = sorted(nx.weakly_connected_components(B), key=len, reverse=True)
    dropped_n = sum(len(c) for c in comps[1:])
    dropped_c = len(comps) - 1
    if dropped_c:
        B = B.subgraph(comps[0]).copy()
        log.info("%s map: kept giant component (%d nodes), dropped %d node(s) in %d "
                 "detached component(s)", phase, B.number_of_nodes(), dropped_n, dropped_c)
    n = B.number_of_nodes()
    pos = _layout(B)
    strength = dict(G.degree(weight="w"))          # full window graph, not backbone
    nodelist = list(B.nodes())
    # Paper TD map: core/periphery of the stored pooled fit (Part M2); report: Louvain.
    core = paper_core(meso) if net_paper.is_paper() and phase == "transactional-data" \
        else None
    if core is not None:
        color_of = {v: CORE_COLOR if v in core else PERIPHERY_COLOR for v in nodelist}
        n_core = sum(v in core for v in nodelist)
        log.info("%s paper map: %d core / %d periphery nodes drawn", fname, n_core,
                 len(nodelist) - n_core)
        net_paper.number(fname, f"net.fig.{fname.split('_')[0]}.core_nodes", f"{n_core:,}")
    else:
        color_of = louvain_color_map(G)            # membership on the window graph
    root = np.sqrt([strength.get(v, 0.0) for v in nodelist])
    sizes = np.maximum(20.0, 600.0 * root / max(root.max(), 1e-12))
    node_colors = [color_of.get(v, GRAY) for v in nodelist]

    edges = list(B.edges(data=True))
    ws = np.array([d["w"] for _, _, d in edges])
    lws = np.log1p(ws)
    lo, hi = lws.min(), lws.max()
    widths = 0.3 + 2.2 * (lws - lo) / max(hi - lo, 1e-12)
    p90 = np.percentile(ws, 90) if len(ws) >= 10 else np.inf
    base = [i for i, (_, _, d) in enumerate(edges) if d["w"] <= p90]
    top = [i for i, (_, _, d) in enumerate(edges) if d["w"] > p90]

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.grid(False)
    nx.draw_networkx_edges(
        B, pos, ax=ax, edgelist=[edges[i][:2] for i in base],
        width=[widths[i] for i in base], edge_color="#777777", alpha=0.25, arrows=False)
    if top:
        nx.draw_networkx_edges(
            B, pos, ax=ax, edgelist=[edges[i][:2] for i in top],
            width=[widths[i] for i in top], edge_color="#555555", alpha=0.35,
            arrows=True, arrowstyle="-|>", arrowsize=7,
            nodelist=nodelist, node_size=sizes)
    nx.draw_networkx_nodes(B, pos, ax=ax, nodelist=nodelist, node_size=sizes,
                           node_color=node_colors, edgecolors="white", linewidths=0.4)
    # Labels are offset off their marker and de-overlapped (see _place_labels); drawn in
    # strength order so the hubs a reader looks for first are the ones that get named.
    top15 = sorted(nodelist, key=lambda v: -strength.get(v, 0.0))[:15]
    n_unlabeled = _place_labels(fig, ax, pos, top15,
                                {v: _trunc(names.get(v, str(v)), 22) for v in top15},
                                sizes=dict(zip(nodelist, sizes)))
    ax.set_title(txt(f"{PHASE_SHORT[phase]} information-transmission backbone, "
                     f"{window[0]}–{window[-1]}\n"
                     f"Disparity filter α={alpha:g}: {B.number_of_edges()} of "
                     f"{G.number_of_edges()} edges, {n} of {G.number_of_nodes()} nodes",
                     f"{PHASE_WORDS[phase]}, backbone of the information network"))
    k = f"net.fig.{fname.split('_')[0]}"
    net_paper.number(fname, f"{k}.backbone_edges", f"{B.number_of_edges():,}")
    net_paper.number(fname, f"{k}.edges", f"{G.number_of_edges():,}")
    net_paper.number(fname, f"{k}.backbone_nodes", f"{n:,}")
    net_paper.number(fname, f"{k}.nodes", f"{G.number_of_nodes():,}")
    net_paper.number(fname, f"{k}.alpha", f"{alpha:g}")
    note = ("Node = org (size ∝ √strength over the window, color = Louvain community, "
            "seed 42); edge width ∝ log adjusted volume,\narrowheads on the top decile "
            "of edges; self-loops excluded.\n"
            f"Labeled: the {len(top15)} orgs with the largest strength"
            + (f" ({n_unlabeled} left unlabeled for want of space)"
               if n_unlabeled else "") + ".")
    if dropped_c:
        note += (f"\nGiant component shown; {dropped_n} node(s) in {dropped_c} detached "
                 f"component(s) omitted.")
    if not net_paper.is_paper():   # the paper states the encoding in the caption
        ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=7, color="#555555",
                va="bottom")
    if core is not None:
        core_legend(ax, n_core, len(nodelist) - n_core)
    ax.set_axis_off()
    _save(fig, fname)


# ------------------------------------------------------------------ n7 heatmap
def fig_adjacency_heatmap(ew: pd.DataFrame, names: dict, meso: pd.DataFrame | None = None,
                          meso_sum: pd.DataFrame | None = None) -> None:
    td = _no_self(ew[ew["phase"] == "transactional-data"])
    agg = td.groupby(["transmitter_id", "receiver_id"], as_index=False)["total_adj"].sum()
    G = nx.DiGraph()
    for t, r, w in agg.itertuples(index=False):
        if w > 0:
            G.add_edge(t, r, w=float(w))

    # Use the SAME core the report tabulates (net_3's stored all-time partition), so the
    # red split lines here and the core_size in section 6 cannot disagree. Recomputing it
    # locally is only a fallback for running this script before net_3.
    core, r_be = None, float("nan")
    if meso is not None and {"quarter", "phase", "org_id", "is_core"} <= set(meso.columns):
        sel = meso[(meso["quarter"].astype(str) == "alltime")
                   & (meso["phase"] == "transactional-data")]
        if len(sel):
            core = set(sel.loc[sel["is_core"].astype(bool), "org_id"])
            if meso_sum is not None and "be_correlation" in meso_sum.columns:
                s = meso_sum[(meso_sum["quarter"].astype(str) == "alltime")
                             & (meso_sum["phase"] == "transactional-data")]
                if len(s):
                    r_be = float(s["be_correlation"].iloc[0])
            log.info("n7: using stored all-time TD core from net_meso_node_quarter: "
                     "%d nodes, r=%.3f", len(core), r_be)
    if core is None:
        core, r_be = borgatti_everett_core(G)
        log.warning("n7: net_meso_node_quarter unavailable — recomputed core locally "
                    "(%d nodes, r=%.3f); run net_3_structure.py for the stored one",
                    len(core), r_be)

    out_s = agg.groupby("transmitter_id")["total_adj"].sum()
    in_s = agg.groupby("receiver_id")["total_adj"].sum()

    def _order(ids: pd.Index, s: pd.Series) -> list:
        ids = list(ids)
        core_ids = sorted([i for i in ids if i in core], key=lambda i: -s[i])
        peri_ids = sorted([i for i in ids if i not in core], key=lambda i: -s[i])
        return core_ids + peri_ids

    rows = _order(out_s.index, out_s)
    cols = _order(in_s.index, in_s)
    n_core_r = sum(1 for i in rows if i in core)
    n_core_c = sum(1 for j in cols if j in core)

    piv = agg.pivot_table(index="transmitter_id", columns="receiver_id",
                          values="total_adj", fill_value=0.0)
    M = np.log1p(piv.reindex(index=rows, columns=cols, fill_value=0.0).to_numpy())

    top_r = set(out_s.sort_values(ascending=False).head(30).index)
    top_c = set(in_s.sort_values(ascending=False).head(30).index)
    ylabels = [_trunc(names.get(i, str(i)), 24) if i in top_r else "" for i in rows]
    xlabels = [_trunc(names.get(j, str(j)), 24) if j in top_c else "" for j in cols]

    fig, ax = plt.subplots(figsize=(9, 12))
    ax.grid(False)
    im = ax.imshow(M, cmap="Blues", aspect="auto", interpolation="nearest")
    if 0 < n_core_r < len(rows):
        ax.axhline(n_core_r - 0.5, color="red", lw=0.9)
    if 0 < n_core_c < len(cols):
        ax.axvline(n_core_c - 0.5, color="red", lw=0.9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(ylabels, fontsize=4.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(xlabels, fontsize=4.5, rotation=90)
    ax.set_xlabel(txt("Receivers (core first, then descending strength)",
                      "Receivers, core first, then by volume"))
    ax.set_ylabel(txt("Transmitters (core first, then descending strength)",
                      "Transmitters, core first, then by volume"))
    ax.set_title(txt("TD all-time adjacency, log1p(adjusted calls)\n"
                     f"Borgatti–Everett core = {len(core)} orgs (r = {r_be:.2f}); "
                     "red lines mark the core/periphery split",
                     "Transactional data, all-time adjacency matrix"))
    net_paper.number("n7_adjacency_heatmap.png", "net.fig.n7.core_size", f"{len(core)}")
    net_paper.number("n7_adjacency_heatmap.png", "net.fig.n7.core_fit", f"{r_be:.2f}")
    fig.colorbar(im, ax=ax, shrink=0.5,
                 label=txt("log1p(adjusted calls, all-time)", "Adjusted calls, log scale"))
    _save(fig, "n7_adjacency_heatmap.png")


# --------------------------------------------------------------------- n8 flows
def _bezier_ribbon(y0a: float, y0b: float, y1a: float, y1b: float,
                   x0: float, x1: float, npts: int = 80):
    """Polygon points for a ribbon between vertical spans [y0b,y0a] and [y1b,y1a]."""
    t = np.linspace(0.0, 1.0, npts)
    cx0, cx1 = x0 + 0.4 * (x1 - x0), x1 - 0.4 * (x1 - x0)
    x = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * cx0 \
        + 3 * (1 - t) * t ** 2 * cx1 + t ** 3 * x1

    def curve(ya: float, yb: float) -> np.ndarray:
        return (1 - t) ** 3 * ya + 3 * (1 - t) ** 2 * t * ya \
            + 3 * (1 - t) * t ** 2 * yb + t ** 3 * yb

    top = curve(y0a, y1a)
    bot = curve(y0b, y1b)
    return np.concatenate([x, x[::-1]]), np.concatenate([top, bot[::-1]])


# Part N: 11 hues for the two-sided institutions of the paper's n8 — Okabe-Ito without
# its yellow (too faint at ribbon alpha 0.5), plus Paul Tol "muted" hues chosen to stay
# apart from it. One-sided institutions are drawn in ONE_SIDED_GRAY.
N8_HUES = [OKABE[0], OKABE[1], OKABE[2], OKABE[3], OKABE[4], OKABE[5],
           "#882255", "#999933", "#332288", "#44AA99", "#AA4499"]
ONE_SIDED_GRAY = "#B0B0B0"
N8_PAPER_RULE = "two_sided"     # "two_sided": every two-sided institution its own hue;
                                # "top7": the 7 largest two-sided get OKABE, rest gray


def _n8_paper_colors(tx_order: list, rx_order: list, tx_sum, rx_sum) -> dict:
    """institution -> color for the paper's n8. Two-sided institutions, ranked by their
    volume on both sides together, take hues in order; the rest are gray."""
    vol = {}
    for ids, sums in ((tx_order, tx_sum), (rx_order, rx_sum)):
        for v, s in zip(ids, sums):
            vol[v] = vol.get(v, 0.0) + float(s)
    both = sorted(set(tx_order) & set(rx_order), key=lambda v: -vol[v])
    hues = N8_HUES if N8_PAPER_RULE == "two_sided" else OKABE
    col = {v: ONE_SIDED_GRAY for v in vol}
    for k, v in enumerate(both):
        col[v] = hues[k] if k < len(hues) else ONE_SIDED_GRAY
    log.info("n8 paper colors (%s): %d two-sided, %d colored, %d gray", N8_PAPER_RULE,
             len(both), min(len(both), len(hues)), len(col) - min(len(both), len(hues)))
    return col


def fig_flows_top(qe: pd.DataFrame, names: dict, window: list[str]) -> None:
    phase = "transactional-data"  # headline phase; PI is an order of magnitude smaller
    win = _no_self(qe[(qe["phase"] == phase) & (qe["quarter"].isin(window))])
    pair = win.groupby(["transmitter_id", "receiver_id"], as_index=False)["total_adj"].sum()
    top_tx = pair.groupby("transmitter_id")["total_adj"].sum().nlargest(15).index.tolist()
    top_rx = pair.groupby("receiver_id")["total_adj"].sum().nlargest(15).index.tolist()
    sub = pair[pair["transmitter_id"].isin(top_tx) & pair["receiver_id"].isin(top_rx)]
    F = sub.pivot_table(index="transmitter_id", columns="receiver_id",
                        values="total_adj", fill_value=0.0)
    F = F.reindex(index=top_tx, columns=top_rx, fill_value=0.0)
    tx_order = F.sum(axis=1).sort_values(ascending=False).index.tolist()
    rx_order = F.sum(axis=0).sort_values(ascending=False).index.tolist()
    F = F.loc[tx_order, rx_order]
    total = float(F.to_numpy().sum())
    if total <= 0:
        log.warning("n8: empty top-15 x top-15 flow matrix, skipping")
        return

    span, gap = 0.84, 0.14 / 14.0
    xl_bar, xr_bar, bar_w = 0.02, 0.945, 0.035
    xl, xr = xl_bar + bar_w, xr_bar  # ribbon anchor x
    thr = 0.004 * total

    # bar tops (stacked from y=0.99 downward)
    def _tops(sums: np.ndarray) -> np.ndarray:
        h = span * sums / total
        tops = np.empty(len(h))
        y = 0.99
        for i, hi in enumerate(h):
            tops[i] = y
            y -= hi + gap
        return tops

    tx_sum = F.sum(axis=1).to_numpy()
    rx_sum = F.sum(axis=0).to_numpy()
    tx_top, rx_top = _tops(tx_sum), _tops(rx_sum)

    # Colors. Report: transmitter bars by rank (OKABE cycled), receivers dark gray.
    # Paper (Part N): one color per INSTITUTION, so an institution on both sides has the
    # same color left and right; see _n8_paper_colors for the rule.
    if net_paper.is_paper():
        inst_col = _n8_paper_colors(tx_order, rx_order, tx_sum, rx_sum)
        tx_col = [inst_col[t] for t in tx_order]
        rx_col = [inst_col[r] for r in rx_order]
    else:
        tx_col = [OKABE[i % len(OKABE)] for i in range(len(tx_order))]
        rx_col = ["#555555"] * len(rx_order)

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.grid(False)
    # ribbons: slot offsets are cumulative flows in display order on both sides
    Fv = F.to_numpy()
    left_cursor = tx_top.copy()
    right_cursor = rx_top.copy()
    for i in range(len(tx_order)):
        for j in range(len(rx_order)):
            f = Fv[i, j]
            if f <= 0:
                continue
            fh = span * f / total
            y0a, y0b = left_cursor[i], left_cursor[i] - fh
            y1a, y1b = right_cursor[j], right_cursor[j] - fh
            left_cursor[i] -= fh
            right_cursor[j] -= fh
            if f < thr:
                continue  # slot consumed, ribbon not drawn (declutter)
            px, py = _bezier_ribbon(y0a, y0b, y1a, y1b, xl, xr)
            ax.fill(px, py, color=tx_col[i], alpha=0.5, lw=0)   # ribbon = transmitter
    # bars + labels
    for i, t in enumerate(tx_order):
        h = span * tx_sum[i] / total
        ax.add_patch(Rectangle((xl_bar, tx_top[i] - h), bar_w, h,
                               color=tx_col[i], lw=0))
        ax.text(xl_bar - 0.008, tx_top[i] - h / 2,
                f"{_trunc(names.get(t, str(t)))} ({_human(tx_sum[i])})",
                ha="right", va="center", fontsize=7)
    for j, r in enumerate(rx_order):
        h = span * rx_sum[j] / total
        ax.add_patch(Rectangle((xr_bar, rx_top[j] - h), bar_w, h,
                               color=rx_col[j], lw=0))
        ax.text(xr_bar + bar_w + 0.008, rx_top[j] - h / 2,
                f"{_trunc(names.get(r, str(r)))} ({_human(rx_sum[j])})",
                ha="left", va="center", fontsize=7)
    ax.text(xl_bar, 1.005, "Transmitters", fontsize=9, ha="left")
    ax.text(xr_bar + bar_w, 1.005, "Receivers", fontsize=9, ha="right")
    ax.set_xlim(-0.30, 1.30)
    ax.set_ylim(0.0, 1.04)
    ax.set_axis_off()
    ax.set_title(txt(f"Top-15 transmitters → top-15 receivers, adjusted volume, "
                     f"{window[0]}–{window[-1]} ({PHASE_SHORT[phase]})\n"
                     f"Ribbons below {thr / total:.1%} of the total are omitted",
                     f"{PHASE_WORDS[phase]}, fifteen largest transmitters to fifteen "
                     "largest receivers"))
    net_paper.number("n8_flows_top.png", "net.fig.n8.ribbon_floor", f"{thr / total:.1%}")
    _save(fig, "n8_flows_top.png")


# ---------------------------------------------------------------- n9 temporal maps
def fig_temporal_maps(qe: pd.DataFrame, names: dict, alpha: float,
                      meso: pd.DataFrame | None = None) -> None:
    phase = "transactional-data"
    backbones: dict[str, nx.DiGraph] = {}
    strengths: dict[str, dict] = {}
    for q in N9_QUARTERS:
        win = qe[(qe["phase"] == phase) & (qe["quarter"] == q)]
        G = build_graph(win)
        if G.number_of_edges() == 0:
            log.warning("n9: no %s edges in %s", phase, q)
            backbones[q] = nx.DiGraph()
            strengths[q] = {}
            continue
        backbones[q] = disparity_backbone(G, alpha=alpha)
        strengths[q] = dict(G.degree(weight="w"))

    # union of the six backbones: layout computed once, positions frozen
    U = nx.DiGraph()
    for B in backbones.values():
        for u, v, d in B.edges(data=True):
            if U.has_edge(u, v):
                U[u][v]["w"] += d["w"]
            else:
                U.add_edge(u, v, w=d["w"])
    for u, v, d in U.edges(data=True):
        d["logw"] = float(np.log1p(d["w"]))
    nU = U.number_of_nodes()
    if nU == 0:
        log.warning("n9: union graph empty, skipping")
        return
    pos = _layout(U)
    # Paper: core/periphery of the stored pooled fit (Part M2); report: Louvain on U.
    core = paper_core(meso) if net_paper.is_paper() else None
    if core is not None:
        color_of = {v: CORE_COLOR if v in core else PERIPHERY_COLOR for v in U}
    else:
        color_of = louvain_color_map(U)  # one partition -> colors comparable across panels

    smax = max((max(s.values()) for s in strengths.values() if s), default=1.0)
    lwmax = max((np.log1p(d["w"]) for _, _, d in U.edges(data=True)), default=1.0)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5))
    for ax, q in zip(axes.flat, N9_QUARTERS):
        ax.grid(False)
        B = backbones[q]
        s = strengths[q]
        nodelist = list(B.nodes())
        if nodelist:
            root = np.sqrt([s.get(v, 0.0) for v in nodelist])
            sizes = np.maximum(6.0, 130.0 * root / math.sqrt(smax))
            widths = [0.25 + 1.5 * np.log1p(d["w"]) / lwmax
                      for _, _, d in B.edges(data=True)]
            nx.draw_networkx_edges(B, pos, ax=ax, width=widths, edge_color="#888888",
                                   alpha=0.2, arrows=False)
            nx.draw_networkx_nodes(B, pos, ax=ax, nodelist=nodelist, node_size=sizes,
                                   node_color=[color_of.get(v, GRAY) for v in nodelist],
                                   edgecolors="white", linewidths=0.3)
        ax.set_title(txt(f"{q} — {B.number_of_nodes()} nodes / "
                         f"{B.number_of_edges()} edges", f"{q}"), fontsize=10)
        net_paper.number("n9_temporal_maps.png", f"net.fig.n9.nodes.{q.lower()}",
                         f"{B.number_of_nodes():,}")
        net_paper.number("n9_temporal_maps.png", f"net.fig.n9.edges.{q.lower()}",
                         f"{B.number_of_edges():,}")
        if core is not None:
            n_core = sum(v in core for v in nodelist)
            log.info("n9 paper %s: %d core / %d periphery nodes drawn", q, n_core,
                     len(nodelist) - n_core)
            net_paper.number("n9_temporal_maps.png", f"net.fig.n9.core_nodes.{q.lower()}",
                             f"{n_core:,}")
            core_legend(ax, n_core, len(nodelist) - n_core, loc="lower right")
        ax.set_axis_off()
    fig.suptitle(f"TD disparity backbones (α={alpha:g}) by quarter, frozen union layout "
                 "(seed 42) — growth reads as fill-in", y=1.0, fontsize=13)
    # Panels carry no axes, so the encoding has to be stated somewhere: without this the
    # reader cannot tell what the two node colors or the node sizes mean.
    n_comm = len(set(color_of.values()))
    fig.text(0.5, -0.005,
             "Same node position in every panel. Node color = one of the "
             f"{n_comm} Louvain communities of the union backbone, ranked by community "
             "strength (blue heaviest, then orange);\nnode size ∝ √(adjusted-call "
             "strength) on a scale shared by all panels; edge width ∝ log volume. "
             "Self-loops are excluded, and a node is absent from a panel when it has "
             "no backbone edge in that quarter.",
             ha="center", va="top", fontsize=8.5, color="#555555", linespacing=1.5)
    _save(fig, "n9_temporal_maps.png")


# --------------------------------------------------------- n10 concentration series
def fig_concentration(gw: pd.DataFrame, nm: pd.DataFrame) -> None:
    gw = gw[gw["date"] != "alltime"].copy()
    nm = nm[nm["month"] != "alltime"].copy()
    hhi_tx = _pick(gw, ["hhi_tx", "hhi_out", "hhi_transmission"], "net_metrics_global_week")
    hhi_rx = _pick(gw, ["hhi_rx", "hhi_in", "hhi_reception"], "net_metrics_global_week")
    cr4_tx = _pick(gw, ["cr4_tx", "cr4_out"], "net_metrics_global_week")
    cr4_rx = _pick(gw, ["cr4_rx", "cr4_in"], "net_metrics_global_week")
    dep_in = _pick(nm, ["dep_hhi_in"], "net_metrics_node_month")
    top_in = _pick(nm, ["top_in_share"], "net_metrics_node_month")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    phs = net_paper.phases(PHASES)          # TD only under --paper (Part I)
    (ax_a, ax_b), (ax_c, ax_d) = axes

    for phase in phs:
        sub = gw[gw["phase"] == phase].sort_values("date")
        x = pd.to_datetime(sub["date"])
        c = PHASE_COLOR[phase]
        ax_a.plot(x, sub[hhi_tx], color=c, lw=1.2,
                  label=f"{PHASE_SHORT[phase]} transmission")
        ax_a.plot(x, sub[hhi_rx], color=c, lw=1.2, ls="--",
                  label=f"{PHASE_SHORT[phase]} reception")
    ax_a.set_title("(a) weekly HHI of volume shares")
    ax_a.set_ylabel("HHI (0–1)")
    ax_a.legend(fontsize=7)

    for phase in phs:
        sub = nm[(nm["phase"] == phase)].dropna(subset=[dep_in])
        if sub.empty:
            continue
        g = sub.groupby("month")[dep_in].agg(
            median="median", p90=lambda s: s.quantile(0.9)).reset_index()
        x = pd.to_datetime(g["month"])
        c = PHASE_COLOR[phase]
        ax_b.plot(x, g["median"], color=c, lw=1.2, label=f"{PHASE_SHORT[phase]} median")
        ax_b.plot(x, g["p90"], color=c, lw=1.2, ls="--",
                  label=txt(f"{PHASE_SHORT[phase]} p90",
                            f"{PHASE_SHORT[phase]} 90th percentile"))
    ax_b.set_title("(b) receiver dependency HHI across transmitters, monthly")
    ax_b.set_ylabel("Dependency HHI (0–1)")
    ax_b.legend(fontsize=7)

    td = gw[gw["phase"] == "transactional-data"].sort_values("date")
    x = pd.to_datetime(td["date"])
    ax_c.plot(x, td[cr4_tx], color=OKABE[0], lw=1.2,
              label=txt("CR4 transmission", "Four largest, transmission"))
    ax_c.plot(x, td[cr4_rx], color=OKABE[0], lw=1.2, ls="--",
              label=txt("CR4 reception", "Four largest, reception"))
    ax_c.set_title(txt("(c) weekly CR4, TD", "(c) Four-institution share, TD, weekly"))
    ax_c.set_ylabel("Share of volume")
    ax_c.legend(fontsize=7)

    tdm = nm[(nm["phase"] == "transactional-data")].dropna(subset=[top_in])
    if not tdm.empty:
        g = tdm.groupby("month")[top_in].quantile([0.25, 0.5, 0.75]).unstack()
        xm = pd.to_datetime(g.index)
        ax_d.fill_between(xm, g[0.25], g[0.75], color=OKABE[0], alpha=0.25,
                          lw=0, label=txt("p25–p75", "25th to 75th percentile"))
        ax_d.plot(xm, g[0.5], color=OKABE[0], lw=1.4, label="Median")
    ax_d.set_title("(d) top-counterparty share of receiver inflow, TD monthly")
    ax_d.set_ylabel("Top transmitter share")
    ax_d.legend(fontsize=7)

    for ax in axes.flat:
        ax.tick_params(axis="x", labelsize=7)
    _save(fig, "n10_concentration_series.png")


# ------------------------------------------------------ n11 degree distributions
def _ccdf(ax, vals: list[float], color: str, label: str) -> None:
    v = np.sort(np.asarray([x for x in vals if x > 0], dtype=float))
    if len(v) == 0:
        return
    y = np.arange(len(v), 0, -1) / len(v)
    ax.loglog(v, y, drawstyle="steps-post", color=color, lw=1.4, label=label)


def fig_degree_distributions(qe: pd.DataFrame, window: list[str]) -> None:
    phs = net_paper.phases(PHASES)          # TD only under --paper (Part I)
    fig, axes = plt.subplots(len(phs), 2, figsize=(11, 4.25 * len(phs)), squeeze=False)
    for row, phase in enumerate(phs):
        win = qe[(qe["phase"] == phase) & (qe["quarter"].isin(window))]
        G = build_graph(win)
        ax_deg, ax_str = axes[row]
        _ccdf(ax_deg, [d for _, d in G.in_degree()], OKABE[0], "In-degree")
        _ccdf(ax_deg, [d for _, d in G.out_degree()], OKABE[3], "Out-degree")
        ax_deg.set_title(f"{PHASE_SHORT[phase]} degree CCDF, {window[0]}–{window[-1]}")
        ax_deg.set_xlabel("Degree (distinct counterparties)")
        ax_deg.set_ylabel(txt("P(X ≥ x), share of orgs", "Share of institutions at or above"))
        ax_deg.legend(fontsize=8)
        _ccdf(ax_str, [s for _, s in G.in_degree(weight="w")], OKABE[0], "In-strength")
        _ccdf(ax_str, [s for _, s in G.out_degree(weight="w")], OKABE[3], "Out-strength")
        ax_str.set_title(f"{PHASE_SHORT[phase]} strength CCDF, {window[0]}–{window[-1]}")
        ax_str.set_xlabel("Strength (adjusted calls over the window)")
        ax_str.set_ylabel(txt("P(X ≥ x), share of orgs", "Share of institutions at or above"))
        ax_str.legend(fontsize=8)
    fig.suptitle("Complementary CDFs over organizations, self-loops excluded "
                 "(both axes log)", y=1.0, fontsize=12)
    _save(fig, "n11_degree_distributions.png")


# ------------------------------------------------------------- n12 edge survival
def fig_edge_survival(es: pd.DataFrame, tq: pd.DataFrame) -> None:
    cohort_c = _pick(es, ["cohort", "cohort_quarter", "first_quarter", "entry_quarter"],
                     "net_edge_survival")
    # survival_share = running intersection (an edge that goes dark once is dead, so the
    # curve is monotone); active_share = period prevalence (an edge can come back, so it
    # is not). They answer different questions and differ by ~10pp here, so plot the
    # survival curve as the headline and the prevalence curve as a dotted companion.
    surv_c = None
    for c in ["survival_share", "survival", "surviving_share", "share_alive",
              "alive_share", "share_surviving", "retention"]:
        if c in es.columns:
            surv_c = c
            break
    act_c = next((c for c in ["active_share", "prevalence_share"] if c in es.columns),
                 None)
    es = es.copy()
    if surv_c is None:
        for num, den in [("n_alive", "n_cohort"), ("n_alive", "cohort_size"),
                         ("n_surviving", "n_cohort"), ("n_surviving", "cohort_size")]:
            if num in es.columns and den in es.columns:
                es["_survival"] = es[num] / es[den]
                surv_c = "_survival"
                break
    if surv_c is None:
        log.error("net_edge_survival lacks a survival-share column (found: %s) — "
                  "check net_3_structure.py", list(es.columns))
        raise SystemExit(2)
    age_c = None
    for c in ["k", "age", "age_quarters", "age_q", "quarters_since_entry", "horizon"]:
        if c in es.columns:
            age_c = c
            break
    if age_c is None and "quarter" in es.columns:
        es["_age"] = es.groupby(["phase", cohort_c])["quarter"].rank(method="dense") - 1
        age_c = "_age"
    if age_c is None:
        log.error("net_edge_survival lacks an age column (found: %s) — "
                  "check net_3_structure.py", list(es.columns))
        raise SystemExit(2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    td = es[es["phase"] == "transactional-data"]
    cohorts = sorted(td[cohort_c].astype(str).unique())
    if len(cohorts) > 1:
        cohorts = cohorts[:-1]  # last cohort right-censored: dropped from plots
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=0, vmax=max(len(cohorts) - 1, 1))
    for i, coh in enumerate(cohorts):
        sub = td[td[cohort_c].astype(str) == coh].sort_values(age_c)
        ax1.plot(sub[age_c], sub[surv_c], color=cmap(norm(i)), lw=1.3)
    # One pooled pair on top instead of a second dotted line per cohort: 12 more curves
    # would be spaghetti, and the survival-vs-prevalence gap is the only thing the second
    # series is there to show. Pooled = Σ n_alive / Σ n_at_risk over the plotted cohorts.
    pooled = None
    if act_c is not None and {"n_at_risk", "n_alive", "n_active"} <= set(td.columns):
        # Pool on a BALANCED sub-panel: same cohorts at every horizon. Pooling over
        # whoever is still observed makes the aggregate rise at long horizons (only the
        # sturdy 2023Q1 cohort survives to k=13), which would read as edges resurrecting.
        # Horizon K chosen to maximize cohorts x K.
        kmax = td.groupby(td[cohort_c].astype(str))[age_c].max()
        kmax = kmax[kmax.index.isin(cohorts)]
        K = max(range(1, int(kmax.max()) + 1), key=lambda k: k * int((kmax >= k).sum()))
        keep = kmax[kmax >= K].index
        p = (td[td[cohort_c].astype(str).isin(keep) & (td[age_c] <= K)]
             .groupby(age_c, as_index=False)[["n_at_risk", "n_alive", "n_active"]].sum())
        ax1.plot(p[age_c], p["n_alive"] / p["n_at_risk"], color="#222222", lw=2.2,
                 zorder=5, label=txt(f"Pooled survival, {len(keep)} cohorts balanced to "
                                     f"k={K}: active every quarter since entry",
                                     "Pooled survival, balanced cohorts: active every "
                                     "quarter since entry"))
        net_paper.number("n12_edge_survival.png", "net.fig.n12.balanced_cohorts",
                         f"{len(keep)}")
        net_paper.number("n12_edge_survival.png", "net.fig.n12.balanced_k", f"{K}")
        ax1.plot(p[age_c], p["n_active"] / p["n_at_risk"], color="#222222", lw=1.6,
                 ls=":", zorder=5,
                 label="Pooled prevalence, same cohorts: active in that quarter "
                       "(re-entry allowed)")
        pooled = p
    sm = ScalarMappable(norm=norm, cmap=cmap)
    mid = len(cohorts) // 2
    ticks = [0, mid, len(cohorts) - 1]
    cbar = fig.colorbar(sm, ax=ax1, ticks=ticks)
    cbar.ax.set_yticklabels([cohorts[0], cohorts[mid], cohorts[-1]])
    cbar.set_label("Entry cohort")
    if pooled is not None:
        h, lab = ax1.get_legend_handles_labels()
        h.append(Line2D([], [], color=cmap(norm(len(cohorts) // 2)), lw=1.3))
        lab.append("One cohort (color = entry quarter)")
        ax1.legend(h, lab, fontsize=7, loc="lower left")
    ax1.set_title("TD edge survival by first-appearance cohort\n"
                  "(last cohort dropped: right-censored)")
    ax1.set_xlabel("Quarters since first appearance")
    ax1.set_ylabel("Share of the cohort's edges still present")
    ax1.set_ylim(0, 1.02)

    tq = tq[tq["quarter"] != "alltime"].copy()
    jac_c = _pick(tq, ["jaccard_prev", "edge_jaccard_prev", "jaccard_edges_prev",
                       "jaccard"], "net_temporal_quarter")
    for phase in net_paper.phases(PHASES):   # TD only under --paper (Part I)
        sub = tq[tq["phase"] == phase].dropna(subset=[jac_c]).sort_values("quarter")
        if sub.empty:
            continue
        x = pd.PeriodIndex(sub["quarter"], freq="Q").to_timestamp()
        ax2.plot(x, sub[jac_c], color=PHASE_COLOR[phase], lw=1.4, marker="o",
                 ms=3, label=PHASE_SHORT[phase])
    ax2.set_title("Quarter-on-quarter edge-set Jaccard similarity")
    ax2.set_xlabel("Quarter")
    ax2.set_ylabel(txt("|E_t ∩ E_{t-1}| / |E_t ∪ E_{t-1}|", "Jaccard similarity"))
    ax2.set_ylim(0, 1.02)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for t in ax2.get_xticklabels():          # default locator ran the labels together
        t.set_rotation(30)
        t.set_ha("right")
    ax2.legend(fontsize=8)
    _save(fig, "n12_edge_survival.png")


# ------------------------------------------------------------ n21 removal curves
def _removal_quarter(rc: pd.DataFrame) -> str | None:
    """The latest real quarter in the removal panel ('alltime' is not a quarter)."""
    qs = sorted(q for q in rc["quarter"].astype(str).unique() if q != "alltime")
    return qs[-1] if qs else None


def fig_removal_curves(rc: pd.DataFrame) -> None:
    """Volume and connectivity as institutions are deleted, latest full quarter.

    Rows are the two phases, columns are the two things a deletion can cost: the
    share of the quarter's adjusted volume still carried by surviving pairs, and
    the share of nodes left in the largest weakly connected component. The random
    benchmark is the mean of 100 draws with a +/-1 sd band, so the gap between a
    targeted curve and the band IS the concentration result: if removal order did
    not matter the colored lines would sit inside the gray.

    Nothing here is a cascade — see REMOVAL_CAVEAT, which is printed on the figure.
    """
    q = _removal_quarter(rc)
    if q is None:
        log.warning("n21: removal panel has no dated quarter — figure skipped")
        return
    d = rc[rc["quarter"].astype(str) == q]
    phs = net_paper.phases(PHASES)          # TD only under --paper (Part I)
    fig, axes = plt.subplots(len(phs), 2, figsize=(12.5, 4.25 * len(phs)), sharex=True,
                             squeeze=False)
    panels = (("volume_share", "Share of the quarter's adjusted volume still served"),
              ("gwcc_share", "Share of nodes in the largest weak component"))
    for row, phase in enumerate(phs):
        dp = d[d["phase"] == phase]
        for col, (metric, ylab) in enumerate(panels):
            ax = axes[row][col]
            for strat, lab, colr in REMOVAL_STRATS:
                s = dp[dp["strategy"] == strat].sort_values("k")
                if s.empty:
                    continue
                if strat == "random":
                    sd = s[f"{metric}_sd"]
                    if sd.notna().any():
                        # Clipped to [0, 1]: both metrics are shares, and near k=1
                        # the draws are skewed enough that mean + sd exceeds one.
                        ax.fill_between(s["k"],
                                        np.clip(s[metric] - sd, 0.0, 1.0),
                                        np.clip(s[metric] + sd, 0.0, 1.0),
                                        color=colr, alpha=0.25, lw=0,
                                        label="Random ±1 sd (clipped)")
                    ax.plot(s["k"], s[metric], color=colr, lw=1.8, ls="--", label=lab)
                else:
                    ax.plot(s["k"], s[metric], color=colr, lw=1.5, marker="o", ms=2.5,
                            label=lab)
            ax.set_ylim(-0.02, 1.04)
            ax.set_ylabel(ylab, fontsize=8)
            ax.set_title(f"({'abcd'[row * 2 + col]}) {PHASE_SHORT[phase]} — "
                         f"{'volume at risk' if col == 0 else 'fragmentation'}, {q}")
            if row == len(phs) - 1:
                ax.set_xlabel("k institutions removed (whole node, both directions)")
            if row == 0 and col == 0:
                ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Node removal: exposure, not rerouting\n"
                 + _wrap_text(REMOVAL_CAVEAT + " " + REMOVAL_TWO_SIDED, 118),
                 fontsize=9, y=1.005, ha="center")
    _save(fig, "n21_removal_curves.png")


def _wrap_text(s: str, width: int) -> str:
    """Hard-wrap a caveat for a suptitle; matplotlib will not wrap it itself."""
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines)


# ------------------------------------------------------ n23 payment initiation
PI_CAVEAT = (
    "Payment initiation runs the OPPOSITE way to transactional data: the "
    "transmitter is the account-holding institution executing the payment and the "
    "receiver is the initiator (ITP) that asked for it. Volume is adjusted API "
    "calls on the initiation journey — mostly read-only polling of an initiation "
    "already under way — and is never a payment count or a value. The series "
    "starts where the dashboard's coverage of the phase starts, not at a launch."
)
_PI_MONTH = re.compile(r"^\d{4}-\d{2}$")


def _pi_month_volume(em: pd.DataFrame, phase: str) -> pd.DataFrame:
    """Monthly adjusted volume for one phase, self-loops excluded, in millions."""
    d = _no_self(em[em["phase"] == phase])
    d = d[d["month"].astype(str).str.match(_PI_MONTH)]
    g = d.groupby(d["month"].astype(str), as_index=False)["total_adj"].sum()
    g["x"] = pd.PeriodIndex(g["month"], freq="M").to_timestamp()
    g["m"] = g["total_adj"] / 1e6
    return g.sort_values("x")


def _pi_date_axis(ax) -> None:
    """The date-axis idiom fig_edge_survival uses; _date_axis lives in net_1."""
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for t in ax.get_xticklabels():
        t.set_rotation(30)
        t.set_ha("right")


def fig_pi(em: pd.DataFrame, qe: pd.DataFrame, us: pd.DataFrame,
           fw: pd.DataFrame | None, names: dict) -> None:
    """Four views of the phase every other figure in this file crowds out.

    Panel (a) is two stacked axes rather than one twin-axis chart on purpose. PI is
    well under one percent of TD, so a shared axis flattens it to the baseline and
    a secondary axis invites the reader to read two different scales as if they
    were one line crossing another. Nothing else in this file uses a twin axis.
    """
    # A flat 4x2 grid, not a nested one: the (a) slot is two half-height rows and
    # every other panel spans two, which reads as 2x2 while staying a plain
    # gridspec that tight_layout can solve.
    fig = plt.figure(figsize=(13.5, 9.5))
    # No explicit hspace/wspace: tight_layout refuses to solve a gridspec that
    # already carries them, and _save always calls it.
    gs = fig.add_gridspec(4, 2)
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)
    ax_b = fig.add_subplot(gs[0:2, 1])
    ax_c = fig.add_subplot(gs[2:4, 0])
    ax_d = fig.add_subplot(gs[2:4, 1])

    # (a) the two phases, one above the other, each on its own scale
    pim = _pi_month_volume(em, "payment-initiation")
    tdm = _pi_month_volume(em, "transactional-data")
    ax_a1.plot(pim["x"], pim["m"], color=PHASE_COLOR["payment-initiation"], lw=1.4)
    ax_a1.set_ylabel("PI, millions")
    ax_a1.set_title("(a) adjusted volume by month — PI above, TD below, "
                    "separate scales", fontsize=9.5)
    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a2.plot(tdm["x"], tdm["m"], color=PHASE_COLOR["transactional-data"], lw=1.4)
    ax_a2.set_ylabel("TD, millions")
    ax_a2.set_title("transactional data, the same months and the same units",
                    fontsize=8, loc="left", color="#555555", pad=3)
    ax_a2.set_xlim(min(pim["x"].min(), tdm["x"].min()),
                   max(pim["x"].max(), tdm["x"].max()))
    _pi_date_axis(ax_a2)

    # (b) the flip: who receives the traffic
    u = us.copy()
    for c in ("quarter", "side", "class_scheme", "class_value"):
        u[c] = u[c].astype(str)
    rx = u[(u["side"] == "rx") & (u["class_scheme"] == "seg_type")
           & (u["quarter"] != "alltime")]
    piv = (rx.pivot_table(index="quarter", columns="class_value", values="share",
                          aggfunc="sum").fillna(0.0).sort_index())
    if len(piv):
        xq = pd.PeriodIndex(piv.index, freq="Q").to_timestamp()
        ip = piv.get("IP", pd.Series(0.0, index=piv.index))
        s1 = piv.get("S1", pd.Series(0.0, index=piv.index))
        oth = (1.0 - ip - s1).clip(lower=0.0)
        for ser, col, lab in ((ip, OKABE[1], "Initiators (IP)"),
                              (s1, OKABE[0], "S1 banks"),
                              (oth, OKABE[2], "Other (S2–S5, unmapped)")):
            ax_b.plot(xq, ser.to_numpy(), color=col, lw=1.5, marker="o", ms=2.6,
                      label=lab)
        cross = next((q for q, a, b, c in zip(piv.index, ip, s1, oth)
                      if a > b and a > c), None)
        if cross is not None:
            xc = pd.Period(cross, freq="Q").to_timestamp()
            ax_b.axvline(xc, color=GRAY, lw=1.0, ls=":")
            ax_b.annotate(f"initiators become\nthe largest class, {cross}",
                          xy=(xc, 0.5), xytext=(4, 0), textcoords="offset points",
                          fontsize=7, color="#555555", va="center")
    ax_b.set_title("(b) receiver share of PI inflow, by segment", fontsize=9.5)
    ax_b.set_ylabel("Share of the quarter's inflow")
    ax_b.set_ylim(0, 1.14)
    ax_b.legend(fontsize=7, loc="upper center", ncol=3, framealpha=0.92,
                borderpad=0.4, columnspacing=1.1, handlelength=1.6)
    _pi_date_axis(ax_b)

    # (c) the supplying side, over time
    pq = _no_self(qe[qe["phase"] == "payment-initiation"]).copy()
    pq["quarter"] = pq["quarter"].astype(str)
    tot = pq.groupby("quarter")["total_adj"].sum()
    byo = (pq.groupby(["quarter", "transmitter_id"], as_index=False)["total_adj"].sum())
    byo["share"] = byo["total_adj"] / byo["quarter"].map(tot)
    order = (byo.groupby("transmitter_id")["total_adj"].sum()
             .sort_values(ascending=False).head(8).index.tolist())
    qsorted = sorted(tot.index)
    xq = pd.PeriodIndex(qsorted, freq="Q").to_timestamp()
    palette = OKABE + [GRAY]
    for i, oid in enumerate(order):
        s = byo[byo["transmitter_id"] == oid].set_index("quarter")["share"]
        ax_c.plot(xq, [s.get(q, np.nan) for q in qsorted], lw=1.4,
                  color=palette[i % len(palette)],
                  label=_trunc(names.get(oid, str(oid)), 20))
    ax_c.set_title("(c) top-8 transmitters' share of PI outflow", fontsize=9.5)
    ax_c.set_ylabel("Share of the quarter's outflow")
    ax_c.legend(fontsize=6.5, ncol=2, loc="upper right")
    _pi_date_axis(ax_c)

    # (d) the payment funnel, and why its level cannot be read
    sub = ""
    if fw is not None and len(fw):
        f = fw[fw["funnel"].astype(str) == "payment"].copy()
        f["x"] = pd.to_datetime(f["date"])
        for va, ls, lab in (("payments", "-", "Single payments"),
                            ("automatic-payments", "--", "Automatic payments")):
            g = f[f["variant"].astype(str) == va].sort_values("x")
            if not len(g):
                continue
            ax_d.plot(g["x"], g["rate"], color=PHASE_COLOR["payment-initiation"],
                      lw=1.3, ls=ls, label=lab)
        pay = f[f["variant"].astype(str) == "payments"].sort_values("x")
        if len(pay):
            for nm_, v_ in (("first", pay["rate"].iloc[0]), ("last", pay["rate"].iloc[-1]),
                            ("min", pay["rate"].min()), ("max", pay["rate"].max())):
                net_paper.number("n23_payment_initiation.png",
                                 f"net.fig.n23.payments_rate.{nm_}", f"{v_:.3f}")
            sub = (f"single-payments rate {pay['rate'].iloc[0]:.3f} → "
                   f"{pay['rate'].iloc[-1]:.3f} (weekly range "
                   f"{pay['rate'].min():.3f}–{pay['rate'].max():.3f}): a move that "
                   f"large is more likely a dashboard redefinition of the "
                   f"denominator than a change in behaviour")
        ax_d.legend(fontsize=7, loc="upper left")
    ax_d.set_title(txt("(d) national PI payment funnel\n" + _wrap_text(sub, 62),
                       "(d) National payment initiation funnel"), fontsize=9.5)
    ax_d.set_ylabel("Completed / started")
    ax_d.set_ylim(0, 1.02)
    _pi_date_axis(ax_d)

    fig.suptitle("Payment initiation: the small, reversed half of the network\n"
                 + _wrap_text(PI_CAVEAT, 120), fontsize=9, y=1.01, ha="center")
    _save(fig, "n23_payment_initiation.png")


# ------------------------------------------------------------- interactive HTML
def _top_counterparties(G: nx.DiGraph, v, names: dict, direction: str, k: int = 3) -> str:
    if direction == "in":
        edges = [(u, d["w"]) for u, _, d in G.in_edges(v, data=True)]
    else:
        edges = [(u, d["w"]) for _, u, d in G.out_edges(v, data=True)]
    tot = sum(w for _, w in edges)
    if not edges or tot <= 0:
        return "—"
    edges.sort(key=lambda t: -t[1])
    return ", ".join(f"{_trunc(names.get(u, str(u)), 20)} {100 * w / tot:.0f}%"
                     for u, w in edges[:k])


def load_node_context() -> tuple[pd.DataFrame, dict, dict]:
    """Institution attributes (net_6) + exposure (net_7) + model fit (net_8).

    All three are optional: the explorer predates them and must still build if any
    is missing. Two of them carry the same warning label.

    Exposure is carried as SHARE OF IDENTIFYING VARIATION, never as a result —
    section 10 concludes this design cannot read it as an effect, and an interactive
    tool must not imply otherwise.

    The net_8 fit gap is `predicted - actual` degree from the COVARIATES-ONLY
    gravity model, and it is a statement about the model, not about the
    institution: net_8's finding is that observable attributes barely predict which
    links form, so the gap measures how far the observables miss, and a large gap
    is not a property of the bank. Only the fit gap is carried, never a predicted
    tie for any specific pair — the model has no such predictive content to offer.
    """
    attrs = pd.DataFrame()
    p = PROC / "net_node_attrs.parquet"
    if p.exists():
        attrs = pd.read_parquet(p)
        log.info("explorer: node attributes for %d orgs (%d with bank type)",
                 len(attrs), int(attrs["is_digital_D"].notna().sum())
                 if "is_digital_D" in attrs.columns else 0)
    expo: dict[str, float] = {}
    q = PROC / "net_outcome_panel.parquet"
    if q.exists() and not attrs.empty and "cnpj_root" in attrs.columns:
        pan = pd.read_parquet(q)
        if {"cnpj_root", "expo_in_z"} <= set(pan.columns):
            by_root = pan.groupby("cnpj_root")["expo_in_z"].max()
            key = attrs["lider_root"].fillna(attrs["cnpj_root"]) \
                if "lider_root" in attrs.columns else attrs["cnpj_root"]
            for org, k in zip(attrs["org_id"], key):
                v = by_root.get(k)
                if v is not None and np.isfinite(v) and v > 0:
                    expo[str(org)] = float(v)
            log.info("explorer: exposure attached to %d orgs", len(expo))

    # net_8 node fit. Stored long by role (an institution can be both a
    # transmitter and a receiver), summed here because a node carries one color;
    # the per-role split is kept for the hover text.
    fit: dict[str, dict] = {}
    r = PROC / "net_gravity_nodefit.parquet"
    if r.exists():
        nf = pd.read_parquet(r)
        need = {"phase", "org_id", "role", "actual", "predicted", "gap"}
        if need <= set(nf.columns):
            nf = nf[nf["phase"] == "transactional-data"]
            for org, grp in nf.groupby(nf["org_id"].astype(str)):
                per_role = {str(row.role): (float(row.actual), float(row.predicted))
                            for row in grp.itertuples(index=False)}
                fit[org] = {
                    "actual": float(grp["actual"].sum()),
                    "predicted": float(grp["predicted"].sum()),
                    "gap": float(grp["gap"].sum()),
                    "roles": per_role,
                }
            log.info("explorer: net_8 fit gap attached to %d orgs (gap %+.1f to %+.1f "
                     "ties)", len(fit),
                     min((v["gap"] for v in fit.values()), default=0.0),
                     max((v["gap"] for v in fit.values()), default=0.0))
        else:
            log.warning("explorer: net_gravity_nodefit lacks %s — fit coloring skipped",
                        sorted(need - set(nf.columns)))
    else:
        log.info("explorer: no net_gravity_nodefit (run net_7_gravity.py) — the fit "
                 "coloring is omitted from the HTML")
    return attrs, expo, fit


# --------------------------------------------------------------------------- #
# Interactive explorer: chrome, state engine and licensing strings
# --------------------------------------------------------------------------- #
# The generated HTML is assembled from pyvis's skeleton plus the three constants
# below and the helpers that follow. Everything a reader sees that is not the
# force-directed canvas itself lives here, which is why the licensing sentences
# are constants rather than inline literals: each one appears in exactly one place
# and is reused by the hover card, the legend and the side panel, so the three can
# never drift apart.
# Every note is a COMPLETE, self-punctuated sentence. They used to be clauses
# spliced in after an em dash ("... not an estimated effect — section 10 ..."),
# which meant the same fragment had to read correctly in a legend, in a caption and
# in a dossier caveat at once, and left every call site owning the trailing period.
# Standalone sentences travel; fragments do not.
# Authorship line printed at the foot of the explorer, with the build date.
# make_network_report.py prints the same line under the report title; change both
# together.
EXPLORER_BYLINE = "Pedro Feijó de Moraes with Claude"

EXPLORER_NOTES = {
    "expo": ("This is a property of the sample, not an estimated effect: section 10 "
             "concludes that this design cannot read exposure as an effect."),
    "fit": ("This is a property of the model, not of the institution. Section 11 "
            "finds that observable attributes barely predict which links form, so a "
            "large gap is the common case rather than a distinction."),
    "fit_scope": ("The gravity model is all-time and transactional-data only, while "
                  "this canvas is a {window} disparity backbone of BOTH phases. A "
                  "node can therefore carry a fit gap without having any "
                  "transactional-data edge in the picture, and vice versa."),
    "comm": ("Louvain communities are a topological grouping, not an institutional "
             "one (seed 42)."),
    "core": ("This is a heuristic Borgatti-Everett fit on this window's graph. Read "
             "the level, not the exact membership."),
    "cohort": ("First appearance in the dashboard is CONNECTION timing, not "
               "founding. The earliest cohort is left-censored, because the panel "
               "itself starts then."),
}

# Design tokens plus component rules. Chrome is neutral gray throughout; the
# Okabe-Ito palette is reserved for data (nodes, edges, legends) so that no
# interface furniture ever wears a color a reader might decode.
EXPLORER_CSS = """
:root{
  --bg:#ffffff; --surface:#fafafa; --surface-2:#f2f2f4; --surface-3:#e9e9ee;
  --border:#e4e4e8; --border-2:#d2d2d8;
  --ink:#1b1b20; --ink-2:#55555e; --ink-3:#8b8b94;
  --radius:8px; --radius-s:5px;
  --font:system-ui,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --shadow:0 1px 2px rgba(20,20,25,.06),0 3px 10px rgba(20,20,25,.05);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{
  background:var(--bg); color:var(--ink); font:14px/1.45 var(--font);
  padding:0 18px 28px;
  display:grid; gap:12px;
  grid-template-columns:minmax(0,1fr) 348px;
  grid-template-areas:"head head" "bar bar" "map panel" "find find" "foot foot";
}
@media (max-width:1180px){
  body{grid-template-columns:minmax(0,1fr);
       grid-template-areas:"head" "bar" "map" "panel" "find" "foot"}
}
/* pyvis emits .card > #mynetwork and a #loadingBar as direct body children. */
.card{grid-area:map; border:0!important; background:none!important; margin:0!important}
#loadingBar{grid-area:map}
#ofhead{grid-area:head} #oftoolbar{grid-area:bar} #ofpanel{grid-area:panel}
#ofcredit{grid-area:foot}

/* ---- header ---- */
#ofhead{padding:14px 0 2px; border-bottom:1px solid var(--border); margin-bottom:2px}
#ofhead h1{margin:0 0 5px; font-size:19px; font-weight:600; letter-spacing:-.01em}
#ofhead p{margin:0; font-size:12.5px; line-height:1.5; color:var(--ink-2); max-width:118ch}
#ofmeta{margin-top:7px; display:flex; flex-wrap:wrap; gap:6px}
#ofmeta span{font:11px var(--mono); color:var(--ink-2); background:var(--surface-2);
  border:1px solid var(--border); border-radius:99px; padding:2px 9px}

/* ---- toolbar ---- */
#oftoolbar{display:flex; flex-wrap:wrap; align-items:center; gap:8px 10px;
  padding:9px 11px; background:var(--surface); border:1px solid var(--border);
  border-radius:var(--radius)}
#oftoolbar .oflab{font-size:11px; text-transform:uppercase; letter-spacing:.06em;
  color:var(--ink-3); font-weight:600}
.ofseg{display:inline-flex; border:1px solid var(--border-2); border-radius:var(--radius-s);
  overflow:hidden; background:#fff}
.ofseg button{font:12px var(--font); color:var(--ink-2); background:#fff; border:0;
  border-right:1px solid var(--border); padding:5px 10px; cursor:pointer}
.ofseg button:last-child{border-right:0}
.ofseg button:hover{background:var(--surface-2); color:var(--ink)}
.ofseg button[aria-pressed="true"]{background:var(--surface-3); color:var(--ink);
  font-weight:600; box-shadow:inset 0 -2px 0 var(--ink-2)}
#oftoolbar .ofbtn{font:12px var(--font); color:var(--ink-2); background:#fff;
  border:1px solid var(--border-2); border-radius:var(--radius-s); padding:5px 10px;
  cursor:pointer}
#oftoolbar .ofbtn:hover{background:var(--surface-2); color:var(--ink)}
#oftoolbar .ofbtn[aria-pressed="true"]{background:var(--ink); color:#fff;
  border-color:var(--ink)}
#ofsearchwrap{position:relative}
#ofsearch{font:12.5px var(--font); color:var(--ink); background:#fff;
  border:1px solid var(--border-2); border-radius:var(--radius-s);
  padding:5px 9px; width:230px}
#ofsearch:focus{outline:2px solid var(--ink-3); outline-offset:-1px}
#ofsug{position:absolute; z-index:30; top:calc(100% + 3px); left:0; width:288px;
  max-height:264px; overflow:auto; background:#fff; border:1px solid var(--border-2);
  border-radius:var(--radius-s); box-shadow:var(--shadow); display:none}
#ofsug div{padding:6px 9px; font-size:12.5px; cursor:pointer;
  border-bottom:1px solid var(--surface-2)}
#ofsug div:last-child{border-bottom:0}
#ofsug div:hover,#ofsug div.on{background:var(--surface-2)}
#ofqwrap{display:inline-flex; align-items:center; gap:7px}
#ofq{width:132px; accent-color:var(--ink-2)}
#ofqlab{font:11.5px var(--mono); color:var(--ink-2); min-width:52px}
#oflegend{flex:1 1 100%; font-size:12px; color:var(--ink-2); padding-top:2px;
  display:flex; flex-wrap:wrap; align-items:center; gap:2px 4px}
.sw{display:inline-block; width:12px; height:12px; border-radius:3px;
  border:1px solid rgba(20,20,25,.16); margin:0 4px 0 10px; vertical-align:-2px}
.sw:first-child{margin-left:0}
#ofnote{flex:1 1 100%; font-size:11.5px; line-height:1.5; color:var(--ink-3);
  border-top:1px dashed var(--border); padding-top:7px; margin-top:1px}

/* ---- canvas ---- */
#mynetwork{float:none!important; width:100%!important;
  height:clamp(520px,calc(100vh - 330px),820px)!important;
  border:1px solid var(--border)!important; border-radius:var(--radius);
  background:#fff!important}

/* ---- side panel ---- */
#ofpanel{background:var(--surface); border:1px solid var(--border);
  border-radius:var(--radius); padding:13px 14px; overflow:auto;
  max-height:clamp(520px,calc(100vh - 330px),820px)}
#ofpanel h2{margin:0 0 3px; font-size:14.5px; font-weight:600; line-height:1.3}
#ofpanel .ofsub{font-size:11.5px; color:var(--ink-3); margin:0 0 11px}
#ofpanel .ofrow{display:flex; gap:9px; justify-content:space-between;
  padding:5px 0; border-bottom:1px solid var(--border); font-size:12.5px}
#ofpanel .ofrow:last-child{border-bottom:0}
#ofpanel .ofrow b{font-weight:600; color:var(--ink-2); flex:0 0 40%; font-size:11.5px;
  text-transform:uppercase; letter-spacing:.03em}
#ofpanel .ofrow span{text-align:right; font-variant-numeric:tabular-nums}
#ofpanel .ofsec{font-size:11px; text-transform:uppercase; letter-spacing:.06em;
  color:var(--ink-3); font-weight:600; margin:14px 0 3px;
  padding-top:9px; border-top:1px solid var(--border-2)}
#ofpanel .ofcav{font-size:11.5px; line-height:1.5; color:var(--ink-3); margin:5px 0 0}
#ofpanel .ofempty{font-size:12.5px; color:var(--ink-3); line-height:1.55}
#ofpanel ul{margin:5px 0 0; padding-left:17px; font-size:12.5px}
#ofpanel li{margin:2px 0}
#ofpanel code{font:11.5px var(--mono); background:var(--surface-3);
  border-radius:3px; padding:1px 4px}

/* ---- tooltip ---- */
div.vis-tooltip{white-space:pre-line!important; font:12.5px/1.45 var(--font)!important;
  color:var(--ink)!important; background:#fff!important;
  border:1px solid var(--border-2)!important; border-radius:var(--radius-s)!important;
  box-shadow:var(--shadow)!important; padding:8px 10px!important;
  max-width:330px!important}

/* ---- pyvis loading widget, restyled from its default blue orb ---- */
#loadingBar{background:rgba(255,255,255,.92)!important}
div.outerBorder{all:unset!important; position:absolute!important; inset:0!important;
  display:grid!important; place-items:center!important}
#border{display:none!important}
#bar{background:var(--ink-2)!important; width:0; height:3px!important;
  border-radius:2px!important; max-width:240px}
#text{position:static!important; width:auto!important; margin-top:9px;
  font:12px var(--font)!important; color:var(--ink-2)!important}

/* ---- authorship and date, the last row of the page ---- */
#ofcredit{padding-top:10px; border-top:1px solid var(--border);
  font-size:11.5px; color:var(--ink-2)}
"""

# The runtime. One state object, one writer: `ofRefresh` recomputes every node and
# edge style from scratch on every change, as a pure function of OFSTATE plus the
# immutable build-time facts in OFDATA. It never reads pyvis's `allNodes` /
# `nodeColors` snapshots, which are taken once at draw time and would silently
# revert the active color scheme the moment anything restored from them. That is
# also why selection, scheme, phase filter and the choke overlay can be combined
# in any order without interfering.
EXPLORER_JS = r"""
var OFSTATE = {scheme:"bd", sel:null, phase:"both", choke:false, physics:true, q:-1};
var OFDIM = "rgba(206,206,214,0.30)";
var OFDIMFONT = "rgba(120,120,130,0.35)";

function ofNode(id){ return (OFDATA.nodes && OFDATA.nodes[id]) || null; }
function ofFmtN(x, d){
  if (x === null || x === undefined || !isFinite(x)) return "—";
  return Number(x).toLocaleString(undefined,
    {minimumFractionDigits:d||0, maximumFractionDigits:d||0});
}
function ofHuman(x){
  if (x === null || x === undefined || !isFinite(x)) return "—";
  var a = Math.abs(x);
  if (a >= 1e9) return (x/1e9).toFixed(2) + "B";
  if (a >= 1e6) return (x/1e6).toFixed(1) + "M";
  if (a >= 1e3) return (x/1e3).toFixed(0) + "k";
  return String(Math.round(x));
}
function ofSigned(x, d){
  if (x === null || x === undefined || !isFinite(x)) return "—";
  return (x >= 0 ? "+" : "") + Number(x).toFixed(d === undefined ? 1 : d);
}

/* ---------------------------------------------------------------- refresh ---- */
function ofRefresh(){
  if (typeof nodes === "undefined" || typeof edges === "undefined") return;
  var scheme = OFC[OFSTATE.scheme] || {};
  var sel = OFSTATE.sel;
  var near = null;
  if (sel && typeof network !== "undefined"){
    near = {};
    near[sel] = 1;
    var nb = network.getConnectedNodes(sel);
    for (var i = 0; i < nb.length; i++) near[nb[i]] = 1;
  }
  var nUpd = [];
  for (var k = 0; k < OFDATA.order.length; k++){
    var id = OFDATA.order[k];
    var lit = !near || near[id];
    var col = scheme[id] || "#999999";
    var bw = 1, bcol = "rgba(20,20,25,0.22)";
    if (sel === id){ bw = 3; bcol = "#1b1b20"; }
    // The fit-gap scheme carries its sign in the node border as well as the hue,
    // so the over/under distinction survives color-vision deficiency instead of
    // resting on a diverging ramp alone.
    if (OFSTATE.scheme === "fit" && lit){
      var f = ofNode(id) && ofNode(id).fit;
      if (f && isFinite(f.lead)){
        if (f.lead > 0){ bw = Math.max(bw, 2); bcol = "#1b1b20"; }
        else if (f.lead < 0){ bw = Math.max(bw, 2); bcol = "#ffffff"; }
      }
    }
    nUpd.push({id:id,
               color:{background: lit ? col : OFDIM,
                      border: lit ? bcol : "rgba(206,206,214,0.30)"},
               borderWidth: bw,
               font:{color: lit ? "#222222" : OFDIMFONT}});
  }
  nodes.update(nUpd);

  var eUpd = [];
  var all = edges.get();
  for (var j = 0; j < all.length; j++){
    var e = all[j], d = e.ofd || {};
    var shown = (OFSTATE.phase === "both") || (OFSTATE.phase === d.p);
    // The slider asks "was this relationship active in that quarter", read off the
    // per-edge bitmask. -1 means every quarter, i.e. the backbone as drawn.
    if (shown && OFSTATE.q >= 0)
      shown = !!(d.q && (d.q & (1 << OFSTATE.q)));
    var touches = !sel || (e.from === sel || e.to === sel);
    var base = d.rgba || "rgba(120,120,130,0.35)";
    var col = base, w = d.w0 || 1;
    // Choke highlight. NOT the Okabe orange it used to be (#D55E00): once bank
    // type D took the Deposit Competition hue #E64A19, a choke edge and a digital
    // node were near-identical — CIEDE2000 dE 8.5 for normal vision and 0.5 under
    // deuteranopia (Vienot 1999 simulation) — so the overlay read as "digital".
    // #AD1457 keeps the alert reading and stays >= 13 dE from EVERY node color in
    // EVERY scheme, for normal vision and both red-green dichromacies, and lifts
    // the line's contrast on white from 3.9:1 to 7.0:1.
    if (OFSTATE.choke && d.ck){ col = "#AD1457"; w = (d.w0 || 1) + 1.6; }
    if (sel && !touches) col = col.replace(/rgba\(([^)]+),[^,)]+\)/, "rgba($1,0.05)");
    eUpd.push({id:e.id, hidden:!shown, color:{color:col}, width:w});
  }
  edges.update(eUpd);
  ofLegend();
}

/* ---------------------------------------------------------------- controls ---- */
function ofSetScheme(k){
  if (!OFC[k]) return;
  OFSTATE.scheme = k;
  var box = document.getElementById("ofscheme");
  if (box){
    var bs = box.getElementsByTagName("button");
    for (var i = 0; i < bs.length; i++)
      bs[i].setAttribute("aria-pressed", String(bs[i].dataset.k === k));
  }
  ofRefresh();
}
function ofSetPhase(p){
  OFSTATE.phase = p;
  var box = document.getElementById("ofphase");
  if (box){
    var bs = box.getElementsByTagName("button");
    for (var i = 0; i < bs.length; i++)
      bs[i].setAttribute("aria-pressed", String(bs[i].dataset.p === p));
  }
  ofRefresh();
}
function ofSetQuarter(v){
  OFSTATE.q = parseInt(v, 10);
  var lab = document.getElementById("ofqlab");
  var qs = (OFDATA.meta && OFDATA.meta.quarters) || [];
  if (lab) lab.textContent = OFSTATE.q < 0 ? "All"
    : (qs[OFSTATE.q] || String(OFSTATE.q));
  // Freeze the layout on first scrub: nodes must not migrate while edges appear
  // and disappear, or the reader reads motion as change in the data.
  if (OFSTATE.q >= 0 && OFSTATE.physics){
    if (typeof network !== "undefined"){
      network.storePositions();
      network.setOptions({physics:{enabled:false}});
    }
    OFSTATE.physics = false;
    var pb = document.getElementById("ofphys");
    if (pb){ pb.textContent = "Resume layout"; pb.setAttribute("aria-pressed", "true"); }
  }
  ofRefresh();
}
function ofToggleChoke(){
  OFSTATE.choke = !OFSTATE.choke;
  var b = document.getElementById("ofchoke");
  if (b) b.setAttribute("aria-pressed", String(OFSTATE.choke));
  ofRefresh();
}
function ofTogglePhysics(){
  OFSTATE.physics = !OFSTATE.physics;
  if (typeof network !== "undefined")
    network.setOptions({physics:{enabled:OFSTATE.physics}});
  var b = document.getElementById("ofphys");
  if (b){
    b.textContent = OFSTATE.physics ? "Pause layout" : "Resume layout";
    b.setAttribute("aria-pressed", String(!OFSTATE.physics));
  }
}
function ofFit(){ if (typeof network !== "undefined") network.fit({animation:true}); }
function ofReset(){
  OFSTATE.sel = null; OFSTATE.choke = false; OFSTATE.phase = "both";
  OFSTATE.q = -1;
  var qi = document.getElementById("ofq");
  if (qi) qi.value = "-1";
  var ql = document.getElementById("ofqlab");
  if (ql) ql.textContent = "All";
  if (typeof network !== "undefined") network.unselectAll();
  var b = document.getElementById("ofchoke");
  if (b) b.setAttribute("aria-pressed", "false");
  ofSetPhase("both"); ofSetScheme("bd"); ofDossier(null); ofFit();
}
function ofLegend(){
  var el = document.getElementById("oflegend");
  if (el) el.innerHTML = OFLEG[OFSTATE.scheme] || "";
}

/* ---------------------------------------------------------------- dossier ---- */
function ofRow(parent, label, value){
  var r = document.createElement("div"); r.className = "ofrow";
  var b = document.createElement("b"); b.textContent = label;
  var s = document.createElement("span"); s.textContent = value;
  r.appendChild(b); r.appendChild(s); parent.appendChild(r);
  return r;
}
function ofSecTitle(parent, text){
  var d = document.createElement("div"); d.className = "ofsec";
  d.textContent = text; parent.appendChild(d); return d;
}
function ofCaveat(parent, text){
  var d = document.createElement("p"); d.className = "ofcav";
  d.textContent = text; parent.appendChild(d); return d;
}
/* Centrality scores are shares of a total that sums to one across a few dozen
   institutions, so four places is the smallest width that still separates the
   tail; a missing score prints as an em dash rather than as zero. */
function ofCent(v){
  return (v === null || v === undefined) ? "—" : Number(v).toFixed(4);
}
function ofDossier(id){
  var p = document.getElementById("ofpanel");
  if (!p) return;
  while (p.firstChild) p.removeChild(p.firstChild);
  var n = id ? ofNode(id) : null;
  if (!n){
    var h = document.createElement("h2"); h.textContent = "No institution selected";
    p.appendChild(h);
    var sub = document.createElement("p"); sub.className = "ofsub";
    sub.textContent = OFDATA.meta.n_nodes + " institutions drawn, "
      + OFDATA.meta.n_edges + " backbone edges, " + OFDATA.meta.window;
    p.appendChild(sub);
    var e = document.createElement("p"); e.className = "ofempty";
    e.textContent = "Click a node on the canvas — or search above — to see its "
      + "roles, volumes, counterparties and the attribute layers behind the "
      + "color schemes. Selecting a node also dims everything outside its "
      + "immediate neighborhood.";
    p.appendChild(e);
    return;
  }
  var h2 = document.createElement("h2"); h2.textContent = n.name; p.appendChild(h2);
  var sb = document.createElement("p"); sb.className = "ofsub";
  sb.textContent = (n.ident && n.ident.length) ? n.ident.join(" · ")
    : "Attributes unmatched";
  p.appendChild(sb);

  ofSecTitle(p, "Position in the drawn window");
  ofRow(p, "Roles", n.roles || "—");
  ofRow(p, "Out (adj calls)", ofHuman(n.out));
  ofRow(p, "In (adj calls)", ofHuman(n.inn));
  ofRow(p, "Inflow HHI", n.dep === null ? "n/a" : Number(n.dep).toFixed(3));
  if (n.top_in && n.top_in.length){
    ofSecTitle(p, "Top inbound");
    var ul = document.createElement("ul");
    for (var i = 0; i < n.top_in.length; i++){
      var li = document.createElement("li");
      li.textContent = n.top_in[i][0] + " — " + n.top_in[i][1] + "%";
      ul.appendChild(li);
    }
    p.appendChild(ul);
  }
  if (n.top_out && n.top_out.length){
    ofSecTitle(p, "Top outbound");
    var ul2 = document.createElement("ul");
    for (var j = 0; j < n.top_out.length; j++){
      var li2 = document.createElement("li");
      li2.textContent = n.top_out[j][0] + " — " + n.top_out[j][1] + "%";
      ul2.appendChild(li2);
    }
    p.appendChild(ul2);
  }
  if (n.extra && n.extra.length){
    ofSecTitle(p, "Institution attributes");
    for (var q = 0; q < n.extra.length; q++)
      ofRow(p, n.extra[q][0], n.extra[q][1]);
  }
  ofSecTitle(p, "Structural position");
  ofRow(p, "Community", (n.comm === null || n.comm === undefined) ? "—"
        : ("#" + (n.comm + 1) + " of " + (OFDATA.meta.n_comms || "?")));
  ofRow(p, "Core (this window)", n.core === null ? "—" : (n.core ? "Core" : "Periphery"));
  ofRow(p, "First seen", n.first || "—");
  if (n.kcore){
    // A different statement from the row above it: that core is a two-block fit on
    // the drawn window, this is the deepest k-core the node survives in its phase's
    // own quarterly graph, so the two can disagree.
    var kc = [];
    if (n.kcore.td !== undefined) kc.push("TD " + n.kcore.td);
    if (n.kcore.pi !== undefined) kc.push("PI " + n.kcore.pi);
    if (kc.length) ofRow(p, "k-core shell"
      + (OFDATA.meta.kcore_quarter ? " (" + OFDATA.meta.kcore_quarter + ")" : ""),
      kc.join(" · "));
  }
  if (n.risk){
    /* Single-node removal, computed from the same edge panel the removal stage ran
       on. This is exposure, not rerouting, and it is not a step on the cumulative
       attack curve in the Node removal tab — each figure deletes this node alone from
       the intact graph. */
    var rlab = {td:"Transactional data", pi:"Payment initiation"};
    ofSecTitle(p, "If removed"
      + (OFDATA.meta.risk_quarter ? " — " + OFDATA.meta.risk_quarter : ""));
    ["td", "pi"].forEach(function(rp){
      var r = n.risk[rp];
      if (!r) return;
      ofRow(p, rlab[rp], ofPct(r.tot) + " of volume at risk ("
            + ofPct(r.out) + " it transmits + " + ofPct(r["in"]) + " it pulls)");
    });
    ofCaveat(p, "Volume that would stop being served, not volume that would move: "
      + "calls are bilateral pulls, so nothing reroutes and there is no cascade. "
      + "Whole-node deletion cuts both directions, which is why the two halves are "
      + "shown and why this is not a supply share.");
    ofCaveat(p, "Each figure deletes this institution alone from the intact graph, "
      + "so it is not a step on the cumulative curve in the Node removal tab and "
      + "these numbers do not add up across institutions.");
  }
  if (n.cent){
    /* PageRank and HITS from the node panel's latest month, paired by side of the
       graph: recv with authority, send with hub. The hover teaser stays at four
       lines — detail lives here. */
    var clab = {td:"transactional data", pi:"payment initiation"};
    var cm = OFDATA.meta.cent_month ? (", " + OFDATA.meta.cent_month) : "";
    var order = ["td", "pi"], shown = 0;
    for (var ci = 0; ci < order.length; ci++){
      var c = n.cent[order[ci]];
      if (!c) continue;
      shown++;
      ofSecTitle(p, "Centrality — " + clab[order[ci]] + cm);
      ofRow(p, "PageRank (recv / send)",
            ofCent(c.pr_recv) + " / " + ofCent(c.pr_send));
      ofRow(p, "HITS (hub / authority)",
            ofCent(c.hub) + " / " + ofCent(c.authority));
    }
    if (shown) ofCaveat(p, "Position in a PULL network, not brokerage: a hub "
      + "serves many important receivers, an authority pulls from many important "
      + "transmitters, so authority pairs with receiving PageRank and hub with "
      + "transmitting PageRank.");
    if (shown) ofCaveat(p, "Scores are for the phase's whole monthly graph, not "
      + "the drawn backbone, so a node can rank high here on relationships this "
      + "canvas does not draw.");
  }
  if (n.betw){
    var bd = document.createElement("details"); bd.className = "oftv";
    var bs = document.createElement("summary");
    bs.textContent = "Betweenness (potential brokerage only)";
    bd.appendChild(bs);
    var wrap = document.createElement("div");
    for (var ph in n.betw){
      var rr = document.createElement("div"); rr.className = "ofrow";
      var bb = document.createElement("b");
      bb.textContent = ph === "td" ? "Transactional data" : "Payment initiation";
      var ss = document.createElement("span");
      ss.textContent = Number(n.betw[ph]).toFixed(4);
      rr.appendChild(bb); rr.appendChild(ss); wrap.appendChild(rr);
    }
    var cv = document.createElement("p"); cv.className = "ofcav";
    cv.textContent = "Sits on many shortest paths in the drawn graph. Calls are "
      + "answered by the data holder, not relayed onward, so this describes "
      + "topology and not intermediation.";
    wrap.appendChild(cv); bd.appendChild(wrap); p.appendChild(bd);
  }
  if (n.cens) ofCaveat(p, "First seen in the panel's opening quarter, so this is a "
    + "censoring boundary rather than an observed start.");
  if (n.expo){
    ofSecTitle(p, "Section 10 exposure");
    ofRow(p, "In-share exposure", Number(n.expo.z).toFixed(2) + " SD");
    ofCaveat(p, "One of " + n.expo.n + " conglomerates carrying section 10's "
      + "identifying variation. " + OFDATA.notes.expo);
  }
  if (n.fit){
    ofSecTitle(p, "Section 11 gravity fit");
    if (n.fit.tx) ofRow(p, "As transmitter",
      ofFmtN(n.fit.tx[0]) + " actual against " + Number(n.fit.tx[1]).toFixed(1)
      + " expected");
    if (n.fit.rx) ofRow(p, "As receiver",
      ofFmtN(n.fit.rx[0]) + " actual against " + Number(n.fit.rx[1]).toFixed(1)
      + " expected");
    ofRow(p, "Largest gap", ofSigned(n.fit.lead) + " ties (" + n.fit.lead_role + ")");
    ofCaveat(p, "The color shows the LARGER of the two margins, carrying its sign. "
      + "The two are never added, because a node mispredicted in opposite "
      + "directions on its two roles would then look on-target. " + OFDATA.notes.fit);
    ofCaveat(p, "Scope: " + OFDATA.notes.fit_scope);
  }
}

/* ---------------------------------------------------------------- search ---- */
var OFSUGI = -1;
function ofSearch(){
  var q = (document.getElementById("ofsearch").value || "").trim().toLowerCase();
  var box = document.getElementById("ofsug");
  while (box.firstChild) box.removeChild(box.firstChild);
  OFSUGI = -1;
  if (q.length < 2){ box.style.display = "none"; return; }
  var hits = [];
  for (var i = 0; i < OFDATA.order.length && hits.length < 24; i++){
    var id = OFDATA.order[i], n = ofNode(id);
    if (n && n.name.toLowerCase().indexOf(q) >= 0) hits.push([id, n.name]);
  }
  if (!hits.length){ box.style.display = "none"; return; }
  for (var h = 0; h < hits.length; h++){
    var d = document.createElement("div");
    d.textContent = hits[h][1];
    d.dataset.id = hits[h][0];
    d.onclick = (function(nid){ return function(){ ofGoto(nid); }; })(hits[h][0]);
    box.appendChild(d);
  }
  box.style.display = "block";
}
function ofSugMove(step){
  var box = document.getElementById("ofsug");
  var items = box.getElementsByTagName("div");
  if (!items.length) return;
  if (OFSUGI >= 0 && items[OFSUGI]) items[OFSUGI].className = "";
  OFSUGI = Math.max(0, Math.min(items.length - 1, OFSUGI + step));
  items[OFSUGI].className = "on";
  items[OFSUGI].scrollIntoView({block:"nearest"});
}
function ofSugPick(){
  var box = document.getElementById("ofsug");
  var items = box.getElementsByTagName("div");
  var it = (OFSUGI >= 0 && items[OFSUGI]) ? items[OFSUGI] : items[0];
  if (it) ofGoto(it.dataset.id);
}
function ofGoto(id){
  document.getElementById("ofsug").style.display = "none";
  document.getElementById("ofsearch").value = "";
  OFSTATE.sel = id;
  if (typeof network !== "undefined"){
    network.selectNodes([id]);
    network.focus(id, {scale:1.15, animation:{duration:420, easingFunction:"easeInOutQuad"}});
  }
  ofDossier(id); ofRefresh();
}

/* ---------------------------------------------------------------- wiring ---- */
function ofInit(){
  if (typeof network === "undefined") return;
  network.on("selectNode", function(p){
    OFSTATE.sel = p.nodes && p.nodes.length ? p.nodes[0] : null;
    ofDossier(OFSTATE.sel); ofRefresh();
  });
  network.on("deselectNode", function(){
    OFSTATE.sel = null; ofDossier(null); ofRefresh();
  });
  network.once("stabilizationIterationsDone", function(){ ofRefresh(); });
  var s = document.getElementById("ofsearch");
  s.addEventListener("input", ofSearch);
  s.addEventListener("keydown", function(ev){
    if (ev.key === "ArrowDown"){ ofSugMove(1); ev.preventDefault(); }
    else if (ev.key === "ArrowUp"){ ofSugMove(-1); ev.preventDefault(); }
    else if (ev.key === "Enter"){ ofSugPick(); ev.preventDefault(); }
    else if (ev.key === "Escape"){
      document.getElementById("ofsug").style.display = "none"; s.blur();
    }
  });
  document.addEventListener("keydown", function(ev){
    if (ev.key === "/" && document.activeElement !== s){ s.focus(); ev.preventDefault(); }
    else if (ev.key === "Escape"){
      OFSTATE.sel = null;
      if (typeof network !== "undefined") network.unselectAll();
      ofDossier(null); ofRefresh();
    }
  });
  var t = document.getElementById("text");
  if (t && t.textContent && t.textContent.indexOf("Stabilizing") < 0)
    t.textContent = "Stabilizing layout — " + t.textContent;
  ofDossier(null);
  ofRefresh();
  if (typeof ofBuildTabs === "function") ofBuildTabs();
}
if (document.readyState === "loading")
  document.addEventListener("DOMContentLoaded", ofInit);
else ofInit();
"""


# Exposure admission threshold. The old filter was `v > 0`, which let values as
# small as 1e-9 SD into the panel: sixteen drawn nodes printed "0.00 SD" while the
# hover called them carriers of section 10's identifying variation and the ramp
# painted them the color the legend defines as "not in the panel". A node now
# qualifies only if its exposure survives the two decimals the interface prints.
EXPO_MIN_SD = 0.005
# Fit-gap ramp. Blue-to-vermillion is the most separable diverging pair available
# under the common color-vision deficiencies; the pair used before
# (bluish-green/reddish-purple) was among the worst, and once interpolated toward a
# neutral midpoint its sign was unreadable for a third of the drawn nodes. These
# are also the bank-type hues, which is acceptable because only one scheme is ever
# displayed and the legends differ — and because `ofRefresh` encodes the SIGN
# redundantly in the node border, so hue is not the only channel carrying it.
FIT_UNDER, FIT_OVER = (0, 114, 178), (213, 94, 0)
FIT_MID = (244, 244, 246)
# "No data" must not be confusable with "near zero". The previous pair differed by
# a CIE76 delta-E of 2.4 — indistinguishable on a white canvas — so two of the four
# legend keys said different things in the same color.
FIT_NODATA = "#b9b9c0"


def _rgb_css(t: tuple[int, int, int]) -> str:
    return f"rgb({t[0]},{t[1]},{t[2]})"


def _louvain_index(G: nx.DiGraph) -> dict:
    """node -> community index, ranked heaviest-first (same order as the colors).

    `louvain_color_map` returns node -> hex color, which is what the canvas needs
    and exactly the wrong thing for a dossier row: printing it showed readers
    "#009E73" where they expected a community. Communities are ranked by total
    strength here on the same rule the color map uses, so index 0 is the heaviest
    and the number a reader sees agrees with the color they are looking at.
    """
    if G.number_of_edges() == 0:
        return {}
    comms = nx.community.louvain_communities(G, weight="w", seed=42)
    strength = dict(G.degree(weight="w"))
    comms = sorted(comms, key=lambda c: -sum(strength.get(v, 0.0) for v in c))
    out = {}
    for i, comm in enumerate(comms):
        for v in comm:
            out[v] = i
    return out


def _betweenness_map() -> dict | None:
    """org -> betweenness in the latest quarter, per phase.

    Section 13 licenses this as POTENTIAL brokerage only and forbids headlining it:
    an API call is not literally relayed onward, so a high score says a node sits on
    many shortest paths, not that anything passed through it. It is therefore
    carried, but every surface that shows it keeps it collapsed and captioned.
    """
    nq = _load_opt("net_metrics_node_quarter")
    if nq is None or "betweenness" not in nq.columns or not len(nq):
        return None
    q = sorted(nq["quarter"].astype(str).unique())[-1]
    d = nq[nq["quarter"].astype(str) == q]
    out: dict = {"quarter": q, "by_org": {}, "tables": {},
                 "src": "net_metrics_node_quarter"}
    for phase, key in PHASE_KEY.items():
        dp = d[d["phase"] == phase]
        if not len(dp):
            continue
        for r in dp.itertuples(index=False):
            v = pd.to_numeric(r.betweenness, errors="coerce")
            if v is not None and np.isfinite(v) and v > 0:
                out["by_org"].setdefault(str(r.org_id), {})[key] = round(float(v), 5)
        out["tables"][key] = [[str(r.org_id), round(float(r.betweenness), 5)]
                              for r in dp.nlargest(10, "betweenness").itertuples(index=False)
                              if np.isfinite(pd.to_numeric(r.betweenness, errors="coerce") or np.nan)]
    return out


def _first_seen_map() -> dict:
    """org_id -> {label, censored}: first appearance anywhere in the dashboard.

    This is CONNECTION timing, not founding: the panel begins 2023-01, so any
    institution whose first activity falls in the opening month is censored by the
    data rather than observed starting. `net_nodes.left_censored_*` already carries
    that judgement per phase, so it is reused rather than recomputed.
    """
    out: dict[str, dict] = {}
    p = PROC / "net_nodes.parquet"
    if not p.exists():
        log.info("explorer: no net_nodes panel — entry-cohort scheme omitted")
        return out
    nd = pd.read_parquet(p)
    fw = [c for c in nd.columns if c.startswith("first_week_")]
    if not fw:
        return out
    cens_cols = [c for c in nd.columns if c.startswith("left_censored_")]
    for r in nd.itertuples(index=False):
        vals = [getattr(r, c) for c in fw]
        vals = [str(v)[:10] for v in vals if v is not None and str(v) not in ("", "nan", "None")]
        if not vals:
            continue
        cens = any(bool(getattr(r, c, False)) for c in cens_cols)
        out[str(r.org_id)] = {"label": min(vals), "censored": int(cens)}
    log.info("explorer: first-seen dates for %d orgs (%d left-censored)",
             len(out), sum(v["censored"] for v in out.values()))
    return out


def _choke_pairs() -> set:
    """(transmitter, receiver, phase) whose receiver draws >50% of inflow from it.

    The latest quarter only, and across all information types — which is what
    `choke_flag` means in net_3's dependency panel. It is deliberately not
    comparable with the per-layer dependence in section 8, and the interface says so.
    """
    p = PROC / "net_edge_dependency_quarter.parquet"
    if not p.exists():
        log.info("explorer: no dependency panel — choke overlay will be empty")
        return set()
    dep = pd.read_parquet(p)
    if "choke_flag" not in dep.columns or not len(dep):
        return set()
    q = sorted(dep["quarter"].astype(str).unique())[-1]
    d = dep[(dep["quarter"].astype(str) == q) & (dep["choke_flag"].astype(bool))]
    out = {(str(r.transmitter_id), str(r.receiver_id), str(r.phase))
           for r in d.itertuples(index=False)}
    log.info("explorer: %d choke edges in %s", len(out), q)
    return out


def _at_risk_map(qe: pd.DataFrame, quarter: str) -> dict:
    """org -> per-phase {out, in, tot}: volume at risk if THIS node alone is removed.

    The exact single-node case of the removal curves' k=1 step, computed for every
    institution rather than only the thirty the attack reaches: whole-node deletion
    takes the node's out-strength and its in-strength together, so the share is
    (out + in) / total with self-loops excluded on both sides. It reproduces
    `vol_at_risk_top1` for the top-ranked node exactly, which is the check that the
    two surfaces are measuring the same thing.

    It is NOT a step on the cumulative curve: each number here deletes one node from
    the INTACT graph, so they do not add up across institutions.
    """
    out: dict[str, dict] = {}
    for phase, key in PHASE_KEY.items():
        d = _no_self(qe[(qe["quarter"].astype(str) == quarter) & (qe["phase"] == phase)])
        tot = float(d["total_adj"].sum())
        if tot <= 0:
            continue
        o = d.groupby("transmitter_id")["total_adj"].sum() / tot
        i = d.groupby("receiver_id")["total_adj"].sum() / tot
        for org in set(o.index) | set(i.index):
            ov, iv = float(o.get(org, 0.0)), float(i.get(org, 0.0))
            out.setdefault(str(org), {})[key] = {
                "out": _jr(ov, 4), "in": _jr(iv, 4), "tot": _jr(ov + iv, 4)}
    log.info("explorer: single-removal volume at risk for %d orgs (%s)", len(out), quarter)
    return {"quarter": quarter, "by_org": out}


def _kcore_map() -> dict:
    """org -> per-phase k-core shell index, latest quarter of the meso panel.

    A different statement from the Borgatti-Everett core the dossier already shows:
    that one is a two-block fit on the drawn window, this is the deepest k-core the
    node survives in its phase's own quarterly graph. Both are kept because they
    disagree in informative ways, and each row says which is which.
    """
    mn = _load_opt("net_meso_node_quarter")
    if mn is None or "k_core" not in mn.columns or not len(mn):
        return {}
    qs = sorted(q for q in mn["quarter"].astype(str).unique() if q != "alltime")
    if not qs:
        return {}
    d = mn[mn["quarter"].astype(str) == qs[-1]]
    out: dict[str, dict] = {}
    for phase, key in PHASE_KEY.items():
        for r in d[d["phase"] == phase].itertuples(index=False):
            if pd.notna(r.k_core):
                out.setdefault(str(r.org_id), {})[key] = int(r.k_core)
    return {"quarter": qs[-1], "by_org": out}


def _node_record(v, names: dict, A: dict, expo: dict, fit: dict, Gall, full: dict,
                 window: list[str], comm_of: dict, core_set: set,
                 first_seen: dict, in_s: dict, out_s: dict,
                 betw: dict | None = None, cent: dict | None = None,
                 risk: dict | None = None, kcore: dict | None = None) -> dict:
    """Everything the interface knows about one institution, as data.

    The hover card and the side panel are two renderings of THIS dict, so they
    cannot state different things about the same node. The hover gets four lines;
    the panel gets all of it.
    """
    a = A.get(v, {})
    bd = a.get("is_digital_D")
    bd = str(bd) if bd in ("B", "D") else None
    ident = []
    if a.get("segmento_tb"):
        ident.append(str(a["segmento_tb"]))
    if a.get("tcb"):
        ident.append(f"TCB {a['tcb']}")
    if bd:
        ident.append("Digital" if bd == "D" else "Brick-and-mortar")

    extra: list[tuple[str, str]] = []
    if a.get("sr"):
        extra.append(("Prudential segment", str(a["sr"])))
    la = pd.to_numeric(a.get("log_total_assets"), errors="coerce")
    if la is not None and np.isfinite(la if la is not None else np.nan):
        extra.append(("Log total assets", f"{float(la):.1f}"))
    for flag, lab in (("is_coop", "Cooperative"), ("has_ip", "Payment institution"),
                      ("is_state_owned", "State-owned")):
        if a.get(flag) is True:
            extra.append((lab, "Yes"))
    if a.get("situacao") and str(a["situacao"]) != "A":
        extra.append(("IF.Data situacao", str(a["situacao"])))
    if a.get("data_inicio_atividade"):
        extra.append(("Founded", str(a["data_inicio_atividade"])))

    roles = []
    for phase in PHASES:
        G = full[phase]
        r = []
        if v in G and G.out_degree(v) > 0:
            r.append("tx")
        if v in G and G.in_degree(v) > 0:
            r.append("rx")
        roles.append(f"{PHASE_SHORT[phase]}: {'+'.join(r) if r else '—'}")
    inflow = [d["w"] for _, _, d in Gall.in_edges(v, data=True)] if v in Gall else []
    tot_in = sum(inflow)
    dep = (float(sum((w / tot_in) ** 2 for w in inflow)) if tot_in > 0 else None)

    def _tops(direction: str) -> list[list]:
        if v not in Gall:
            return []
        it = (Gall.in_edges(v, data=True) if direction == "in"
              else Gall.out_edges(v, data=True))
        pairs = [((u if direction == "in" else w2), d["w"])
                 for u, w2, d in it]
        tot = sum(p[1] for p in pairs)
        if tot <= 0:
            return []
        pairs.sort(key=lambda t: -t[1])
        return [[_trunc(names.get(u, str(u)), 28), round(100 * w / tot)]
                for u, w in pairs[:3]]

    rec = {
        "name": names.get(v, str(v)),
        "ident": ident,
        "extra": extra,
        "roles": " | ".join(roles),
        "out": float(out_s.get(v, 0.0)),
        "inn": float(in_s.get(v, 0.0)),
        "dep": dep,
        "top_in": _tops("in"),
        "top_out": _tops("out"),
        "comm": comm_of.get(v),
        "betw": (betw or {}).get("by_org", {}).get(str(v)),
        # Node-level PageRank/HITS for the latest month of the node panel. The map
        # is read once in make_explorer and passed in; this function is called for
        # every drawn node, so reading the panel here would re-read one file a few
        # hundred times.
        "cent": (cent or {}).get("by_org", {}).get(str(v)),
        # Single-node removal exposure and k-core shell: both maps are built once in
        # make_explorer, for the same reason `cent` is.
        "risk": (risk or {}).get("by_org", {}).get(str(v)),
        "kcore": (kcore or {}).get("by_org", {}).get(str(v)),
        "core": (1 if v in core_set else 0) if core_set else None,
        "first": first_seen.get(str(v), {}).get("label"),
        "cens": int(first_seen.get(str(v), {}).get("censored", 0)),
        "expo": None,
        "fit": None,
    }
    e = expo.get(str(v))
    if e is not None and e >= EXPO_MIN_SD:
        rec["expo"] = {"z": round(float(e), 3), "n": len(expo)}
    f = fit.get(str(v))
    if f:
        roles_f = f.get("roles", {})
        tx = roles_f.get("transmitter")
        rx = roles_f.get("receiver")
        # Color by the LARGER of the two margins, keeping its sign. Adding them
        # let a node badly mispredicted in opposite directions on its two roles
        # read as on-target — the opposite of what figure n20 shows by keeping the
        # margins as separate points.
        cands = []
        if tx:
            cands.append((float(tx[1]) - float(tx[0]), "as transmitter"))
        if rx:
            cands.append((float(rx[1]) - float(rx[0]), "as receiver"))
        lead, lead_role = (max(cands, key=lambda t: abs(t[0])) if cands
                           else (float(f.get("gap", 0.0)), "combined"))
        rec["fit"] = {
            "tx": [float(tx[0]), float(tx[1])] if tx else None,
            "rx": [float(rx[0]), float(rx[1])] if rx else None,
            "lead": round(float(lead), 2),
            "lead_role": lead_role,
            "td_drawn": int(bool(v in full[PHASES[0]])),
        }
    return rec


def _title_from_record(rec: dict) -> str:
    """The hover teaser: identity and size only, with a pointer to the panel.

    The full record used to be flattened into a nine-line tooltip, which meant the
    same facts were formatted in two places and the card covered a quarter of the
    canvas. The panel is now the place for detail.
    """
    lines = [rec["name"]]
    if rec["ident"]:
        lines.append(" · ".join(rec["ident"]))
    lines.append(f"Out {_human(rec['out'])}   In {_human(rec['inn'])}"
                 f"   ({rec['roles']})")
    lines.append("Click for the full dossier")
    return "\n".join(lines)


def _fit_colour_scheme(drawn_nodes, fit: dict, full: dict) -> tuple[dict, float, int]:
    """Fit-gap colors, plus the scale limit and how many nodes set it.

    The limit is taken over drawn nodes that are IN THE MODEL'S UNIVERSE, i.e.
    that actually carry a transactional-data edge in the drawn window. The
    gravity numbers are all-time and transactional-data only while the canvas is a
    last-four-quarters backbone of both phases, so without that restriction the
    scale could be — and was — normalized by a payment-initiation-only transmitter
    with no transactional-data presence anywhere in the picture.
    """
    td_graph = full["transactional-data"]
    lead = {}
    for v in drawn_nodes:
        f = fit.get(str(v))
        if not f:
            continue
        roles_f = f.get("roles", {})
        cands = []
        for key in ("transmitter", "receiver"):
            if roles_f.get(key):
                act, pred = roles_f[key]
                cands.append(float(pred) - float(act))
        if cands:
            lead[str(v)] = max(cands, key=abs)
    in_universe = [g for v, g in lead.items() if v in {str(x) for x in td_graph}]
    lim = max((abs(g) for g in in_universe), default=0.0)
    if lim <= 0:
        lim = max((abs(g) for g in lead.values()), default=0.0)

    def _diverge(x: float) -> str:
        if lim <= 0:
            return _rgb_css(FIT_MID)
        t = max(-1.0, min(1.0, x / lim))
        end = FIT_UNDER if t < 0 else FIT_OVER
        a = abs(t)
        return _rgb_css(tuple(int(m + (e - m) * a) for m, e in zip(FIT_MID, end)))

    cols = {str(v): (_diverge(lead[str(v)]) if str(v) in lead else FIT_NODATA)
            for v in drawn_nodes}
    return cols, lim, len(in_universe)


# --------------------------------------------------------------------------- #
# Findings payload — every number the tabs display, read from a stored panel
# --------------------------------------------------------------------------- #
# No figure in this file types a number. Each block carries the name of the panel
# it came from, and the About tab renders those names as a provenance table, so a
# reader can trace anything on screen back to a file on disk. A block whose panel
# is absent is omitted entirely and its tab says which script produces it.
PHASE_KEY = {"transactional-data": "td", "payment-initiation": "pi"}
# Two series, two fixed hues, assigned by entity and never by rank. Validated:
# adjacent CVD separation dE 29.2 (protanopia) / 30.9 (tritanopia), normal-vision
# 36.2 — comfortably above the 8-point floor. The orange sits below 3:1 contrast
# against white, which obliges visible labels or a table view; every chart here
# ships both a legend and a `<details>` table, which is that relief.
SERIES_COL = {"td": "#0072B2", "pi": "#E69F00"}

# The node-level importance columns, in the order they are displayed, with the
# caption each one carries. Ordering is the whole point: pr_recv and authority are
# the receiving side, pr_send and hub the transmitting side, and interleaving them
# any other way invites the reader to pair a PageRank with the HITS score of the
# OPPOSITE side. Used by both the Concentration tab and the node dossier, so the
# two surfaces name and explain these scores identically.
CENTRAL_BLOCKS = (
    ("pr_recv", "Receiving importance (PageRank)",
     "Traffic arriving here, weighted by how important its sources are. The "
     "receiving side of the graph."),
    ("authority", "Authority score (pulling from important transmitters)",
     "HITS authority: high when an institution pulls from many institutions that "
     "are themselves important transmitters. Edges run transmitter → receiver, so "
     "this is the receiving side and belongs beside receiving PageRank, not "
     "beside the hub score."),
    ("pr_send", "Transmitting importance (PageRank)",
     "Traffic leaving here, weighted by how important its destinations are. The "
     "transmitting side of the graph."),
    ("hub", "Hub score (serving important receivers)",
     "HITS hub: high when an institution serves many institutions that are "
     "themselves important receivers. The transmitting side, and the mirror of "
     "the authority score above."),
)


def _jr(x, nd: int = 4):
    """Round for transport; None for anything not finite."""
    v = pd.to_numeric(x, errors="coerce")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(f) else round(f, nd)


def _load_opt(name: str):
    """Load a processed panel if present; None (with a log line) if not."""
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    log.info("explorer: optional panel %s absent — its tab will say so", name)
    return None


def _series_payload() -> dict | None:
    """Quarterly structure series, per phase, for the Overview tab."""
    gq = _load_opt("net_metrics_global_quarter")
    if gq is None or not len(gq):
        return None
    if "variant" in gq.columns:
        # The panel stores several weighting variants; the binary one is what the
        # report's structure tables quote.
        pick = "binary" if (gq["variant"].astype(str) == "binary").any() else \
            sorted(gq["variant"].astype(str).unique())[0]
        gq = gq[gq["variant"].astype(str) == pick]
    quarters = sorted(gq["quarter"].astype(str).unique())
    fields = [("density", "Density", 4), ("reciprocity", "Reciprocity", 4),
              ("hhi_tx", "Transmission HHI", 4), ("hhi_rx", "Reception HHI", 4),
              ("cr4_tx", "CR4 transmission", 4), ("cr4_rx", "CR4 reception", 4),
              ("n_nodes", "Active institutions", 0), ("n_edges", "Directed edges", 0)]
    out: dict = {"q": quarters, "series": {}, "labels": {}, "phases": {},
                 "src": "net_metrics_global_quarter"}
    for col, lab, nd in fields:
        if col not in gq.columns:
            continue
        out["labels"][col] = lab
        out["series"][col] = {}
        for phase, key in PHASE_KEY.items():
            d = gq[gq["phase"] == phase].set_index(gq.loc[gq["phase"] == phase,
                                                          "quarter"].astype(str))
            if not len(d):
                continue
            out["series"][col][key] = [_jr(d[col].get(q), nd) for q in quarters]
    out["phases"] = {k: v for k, v in SERIES_COL.items()}

    tq = _load_opt("net_temporal_quarter")
    if tq is not None and "jaccard_prev" in tq.columns:
        out["labels"]["jaccard_prev"] = "Edge-set Jaccard against the previous quarter"
        out["series"]["jaccard_prev"] = {}
        for phase, key in PHASE_KEY.items():
            d = tq[tq["phase"] == phase].set_index(tq.loc[tq["phase"] == phase,
                                                          "quarter"].astype(str))
            out["series"]["jaccard_prev"][key] = [_jr(d["jaccard_prev"].get(q), 4)
                                                  for q in quarters]
        out["src"] += ",net_temporal_quarter"

    ms = _load_opt("net_meso_summary_quarter")
    if ms is not None:
        for col, lab, nd in (("core_size", "Fitted core size", 0),
                             ("modularity", "Modularity", 4),
                             ("nodf", "Nestedness (NODF)", 2)):
            if col not in ms.columns:
                continue
            out["labels"][col] = lab
            out["series"][col] = {}
            for phase, key in PHASE_KEY.items():
                d = ms[ms["phase"] == phase].set_index(
                    ms.loc[ms["phase"] == phase, "quarter"].astype(str))
                out["series"][col][key] = [_jr(d[col].get(q), nd) for q in quarters]
        out["src"] += ",net_meso_summary_quarter"
    return out


def _central_payload(names: dict) -> dict | None:
    """Top-10 receiving/transmitting importance, latest month, per phase.

    PageRank and HITS only. Betweenness is deliberately NOT surfaced here:
    section 13 licenses it as potential brokerage only and forbids headlining it,
    and a top-10 table on the front of a tab is a headline.

    The blocks are ordered so the two sides of the graph read as pairs. Edges run
    transmitter -> receiver, so HITS splits along the same seam the PageRanks do:
    an AUTHORITY is a receiver that pulls from many important transmitters, which
    puts it beside pr_recv on the receiving side; a HUB is a transmitter that
    serves many important receivers, which puts it beside pr_send on the
    transmitting side. Order is therefore pr_recv, authority, pr_send, hub, and
    the JS renders `blocks` in insertion order, so this tuple IS the layout.
    """
    nm = _load_opt("net_metrics_node_month")
    if nm is None or not len(nm):
        return None
    month = sorted(nm["month"].astype(str).unique())[-1]
    d = nm[nm["month"].astype(str) == month]
    out: dict = {"month": month, "src": "net_metrics_node_month", "tables": {}}
    for phase, key in PHASE_KEY.items():
        dp = d[d["phase"] == phase]
        if not len(dp):
            continue
        blocks = {}
        for col, lab, note in CENTRAL_BLOCKS:
            if col not in dp.columns:
                continue
            top = dp.nlargest(10, col)
            blocks[col] = {
                "label": lab, "note": note,
                "rows": [[_trunc(names.get(r.org_id, str(r.org_id)), 34),
                          _jr(getattr(r, col), 4)]
                         for r in top.itertuples(index=False)]}
        if blocks:
            out["tables"][key] = blocks
    return out or None


def _centrality_map() -> dict:
    """org -> per-phase {pr_recv, pr_send, hub, authority} in the latest month.

    Read ONCE and handed to `_node_record`, which is called for every drawn node:
    re-reading the panel per node would load the same file a couple of hundred
    times to answer the same question. Same panel, same month and same columns as
    `_central_payload`, so the dossier and the Concentration tab cannot disagree.
    """
    nm = _load_opt("net_metrics_node_month")
    if nm is None or not len(nm):
        return {}
    cols = [c for c, _, _ in CENTRAL_BLOCKS if c in nm.columns]
    if not cols:
        return {}
    month = sorted(nm["month"].astype(str).unique())[-1]
    d = nm[nm["month"].astype(str) == month]
    by_org: dict[str, dict] = {}
    for phase, key in PHASE_KEY.items():
        dp = d[d["phase"] == phase]
        for r in dp.itertuples(index=False):
            # `or 0.0` collapses the negative zero a rounded 1e-9 HITS score would
            # otherwise ship; None survives it because the dossier prints a dash.
            vals = {c: (v or 0.0) if (v := _jr(getattr(r, c), 5)) is not None
                    else None for c in cols}
            if all(v is None for v in vals.values()):
                continue
            by_org.setdefault(str(r.org_id), {})[key] = vals
    log.info("explorer: centrality scores for %d orgs (%s)", len(by_org), month)
    return {"month": month, "by_org": by_org, "src": "net_metrics_node_month"}


def _layers_payload() -> dict | None:
    """Information-type layer shares and their pairwise edge overlap."""
    ls = _load_opt("net_layer_summary")
    lo = _load_opt("net_layer_overlap")
    if ls is None or not len(ls):
        return None
    out: dict = {"src": "net_layer_summary", "bars": {}, "overlap": {}}
    cat = ls[ls["layer_type"].astype(str).str.contains("categ|semantic", case=False,
                                                       na=False)] \
        if "layer_type" in ls.columns else ls
    if not len(cat):
        cat = ls
    # The panel holds one row per layer PER GRAIN — an all-time row plus one per
    # quarter. Without pinning the grain every layer appeared once per quarter, so
    # the chart showed "accounts" eight times with eight different shares.
    if "grain" in cat.columns:
        grains = set(cat["grain"].astype(str))
        pick = "alltime" if "alltime" in grains else sorted(grains)[-1]
        cat = cat[cat["grain"].astype(str) == pick]
        log.info("explorer: layer shares from the %s grain (%d rows)", pick, len(cat))
    for phase, key in PHASE_KEY.items():
        dp = cat[cat["phase"] == phase]
        if not len(dp) or "volume_share_of_phase" not in dp.columns:
            continue
        dp = dp.nlargest(min(8, len(dp)), "volume_share_of_phase")
        out["bars"][key] = [
            [str(r.layer_key), _jr(r.volume_share_of_phase, 4),
             int(getattr(r, "n_transmitters", 0) or 0),
             int(getattr(r, "n_edges", 0) or 0)]
            for r in dp.itertuples(index=False)]
    if lo is not None and len(lo):
        out["src"] += ",net_layer_overlap"
        for phase, key in PHASE_KEY.items():
            dp = lo[(lo["phase"] == phase)]
            if "layer_type" in dp.columns:
                dp = dp[dp["layer_type"].astype(str).str.contains("categ|semantic",
                                                                 case=False, na=False)]
            if "grain" in dp.columns and len(dp):
                gr = set(dp["grain"].astype(str))
                dp = dp[dp["grain"].astype(str) ==
                        ("alltime" if "alltime" in gr else sorted(gr)[-1])]
            if not len(dp):
                continue
            keys = sorted(set(dp["layer_a"].astype(str)) | set(dp["layer_b"].astype(str)))
            if len(keys) > 7:
                keys = keys[:7]
            grid = [[None] * len(keys) for _ in keys]
            idx = {k: i for i, k in enumerate(keys)}
            for r in dp.itertuples(index=False):
                a, b = str(r.layer_a), str(r.layer_b)
                if a in idx and b in idx:
                    v = _jr(r.jaccard_edges, 3)
                    grid[idx[a]][idx[b]] = v
                    grid[idx[b]][idx[a]] = v
            for i in range(len(keys)):
                grid[i][i] = 1.0
            out["overlap"][key] = {"keys": keys, "grid": grid}
    return out


def _choke_payload(names: dict) -> dict | None:
    """Receivers drawing more than half their inflow from one source."""
    dep = _load_opt("net_edge_dependency_quarter")
    if dep is None or "choke_flag" not in dep.columns or not len(dep):
        return None
    q = sorted(dep["quarter"].astype(str).unique())[-1]
    d = dep[(dep["quarter"].astype(str) == q) & (dep["choke_flag"].astype(bool))]
    rows = []
    for r in d.sort_values("share_in", ascending=False).itertuples(index=False):
        rows.append([_trunc(names.get(r.transmitter_id, str(r.transmitter_id)), 30),
                     _trunc(names.get(r.receiver_id, str(r.receiver_id)), 30),
                     PHASE_SHORT.get(str(r.phase), str(r.phase)),
                     _jr(r.share_in, 3), _jr(r.w_adj, 0)])
    return {"quarter": q, "rows": rows, "src": "net_edge_dependency_quarter"}


def _two_sided_split(qe: pd.DataFrame, quarter: str, phase: str, org: str) -> dict | None:
    """Split one institution's volume at risk into what it sends and what it pulls.

    The summary panel's `vol_at_risk_top1` is a WHOLE-NODE deletion: both sides of
    the institution go with it. Readers will otherwise take it for a supply share,
    so the two halves are computed here from the same edge panel the removal stage
    ran on, rather than asserted. Self-loops are excluded on both sides, which is
    why the halves add exactly to the panel's figure.
    """
    d = _no_self(qe[(qe["quarter"].astype(str) == quarter) & (qe["phase"] == phase)])
    tot = float(d["total_adj"].sum())
    if tot <= 0:
        return None
    out = float(d.loc[d["transmitter_id"] == org, "total_adj"].sum()) / tot
    inn = float(d.loc[d["receiver_id"] == org, "total_adj"].sum()) / tot
    return {"out": _jr(out, 4), "in": _jr(inn, 4), "tot": _jr(out + inn, 4)}


def _removal_payload(names: dict, qe: pd.DataFrame | None = None) -> dict | None:
    """Node-removal curves and summary for the latest full quarter, per phase.

    Ships the k axis once and every strategy's curve against it, plus the random
    benchmark's ±1 sd band, the order the targeted attack actually removed
    institutions in, and the summary row per strategy. The interpretation rules
    travel WITH the numbers — `caveat` and `two_sided` are rendered above the
    charts, not appended under them.
    """
    rc = _load_opt("net_removal_curve_quarter")
    if rc is None or not len(rc):
        return None
    q = _removal_quarter(rc)
    if q is None:
        return None
    rs = _load_opt("net_removal_summary_quarter")
    d = rc[rc["quarter"].astype(str) == q]
    ks = sorted(int(k) for k in d["k"].unique())
    out: dict = {
        "quarter": q, "k": [str(k) for k in ks],
        "labels": {k: lab for k, lab, _ in REMOVAL_STRATS},
        "colors": {k: c for k, _, c in REMOVAL_STRATS},
        "order_title": REMOVAL_ORDER_TITLE,
        "curves": {}, "band": {}, "removed": {}, "summary": {}, "split": {},
        "caveat": REMOVAL_CAVEAT, "two_sided": REMOVAL_TWO_SIDED,
        "src": "net_removal_curve_quarter",
    }
    for phase, key in PHASE_KEY.items():
        dp = d[d["phase"] == phase]
        if not len(dp):
            continue
        cur: dict = {"volume_share": {}, "gwcc_share": {}}
        for strat, _lab, _c in REMOVAL_STRATS:
            s = dp[dp["strategy"] == strat].set_index(
                dp.loc[dp["strategy"] == strat, "k"].astype(int))
            if not len(s):
                continue
            for metric in ("volume_share", "gwcc_share"):
                cur[metric][strat] = [_jr(s[metric].get(k), 4) for k in ks]
            if strat == "random":
                band = {}
                for metric in ("volume_share", "gwcc_share"):
                    sd = s.get(f"{metric}_sd")
                    if sd is None or not sd.notna().any():
                        continue
                    # Both metrics are shares, so the symmetric ±1 sd band is
                    # clipped to [0, 1] rather than drawn through impossible
                    # values — near k=1 the draws are skewed enough that mean+sd
                    # exceeds one. The note under the chart says it is clipped.
                    band[metric] = [
                        [_jr(max(0.0, (s[metric].get(k) or 0) - (sd.get(k) or 0)), 4),
                         _jr(min(1.0, (s[metric].get(k) or 0) + (sd.get(k) or 0)), 4)]
                        for k in ks]
                if band:
                    out["band"][key] = band
        out["curves"][key] = cur
        # The order the out-strength attack removed institutions in. `volume_share`
        # is what SURVIVES after that step, so the at-risk column is cumulative and
        # only the first row is a single-institution number — the caption says so.
        att = dp[(dp["strategy"] == REMOVAL_ORDER_KEY) & (dp["k"] > 0)].sort_values("k")
        out["removed"][key] = [
            [int(r.k), _trunc(names.get(str(r.removed_org), str(r.removed_org)), 30),
             _jr(1.0 - float(r.volume_share), 4), _jr(r.volume_share, 4),
             None if pd.isna(r.recv_majority_hit) else int(r.recv_majority_hit),
             _jr(r.recv_majority_hit_share, 3)]
            for r in att.head(10).itertuples(index=False)]
        top1 = att.head(1)
        if qe is not None and len(top1):
            sp = _two_sided_split(qe, q, phase, str(top1.iloc[0]["removed_org"]))
            if sp:
                sp["name"] = _trunc(names.get(str(top1.iloc[0]["removed_org"]),
                                              str(top1.iloc[0]["removed_org"])), 30)
                out["split"][key] = sp
        if rs is not None and len(rs):
            sp2 = rs[(rs["quarter"].astype(str) == q) & (rs["phase"] == phase)]
            rows = []
            for strat, lab, _c in REMOVAL_STRATS:
                r = sp2[sp2["strategy"] == strat]
                if not len(r):
                    continue
                r = r.iloc[0]
                kh = r["k_half_volume"]
                rows.append([lab, _jr(r["vol_at_risk_top1"], 4),
                             _jr(r["vol_at_risk_top3"], 4),
                             _jr(r["vol_at_risk_top5"], 4),
                             None if pd.isna(kh) else int(kh),
                             _jr(r["auc_gwcc"], 4),
                             _jr(r["recv_majority_hit_top3"], 2)])
            if rows:
                out["summary"][key] = rows
    if not out["curves"]:
        return None
    if rs is not None and len(rs):
        out["src"] += ",net_removal_summary_quarter"
    log.info("explorer: removal curves for %s (%d k-steps, %d phases)",
             q, len(ks), len(out["curves"]))
    return out


# --------------------------------------------------------------------------- #
# Era comparison — 2023-2024 against 2025-2026
# --------------------------------------------------------------------------- #
# A calendar split, and nothing more: no stage of this pipeline marks a policy date
# at the boundary, so a difference between the two eras describes two windows and
# never identifies a cause. The eras are DERIVED, never listed: the two phases do
# not open together — transactional data starts in 2023Q1, payment initiation in
# 2023Q2 — so a hardcoded "2023Q1-2024Q4" would silently promise a payment-initiation
# quarter that does not exist. Every block reports the quarters its own panel
# actually carries for that phase.
ERA_CUT = "2025Q1"
ERA_KEYS = ("A", "B")
_ERA_QRE = re.compile(r"^\d{4}Q[1-4]$")

# (column, label, decimals) for each era table. The labels are the table's own, so
# a reader never has to know a stored column name to read a row.
ERA_GLOBAL_FIELDS = (
    ("n_nodes", "Active institutions", 0),
    ("n_edges", "Directed edges", 0),
    ("density", "Density", 4),
    ("reciprocity", "Reciprocity", 4),
    ("gscc_share", "Share of nodes in the largest strong component", 4),
    ("hhi_tx", "Transmission HHI", 4),
    ("hhi_rx", "Reception HHI", 4),
    ("cr4_tx", "CR4 transmission", 4),
    ("cr4_rx", "CR4 reception", 4),
    ("gini_out", "Gini of transmitted volume", 4),
    ("gini_in", "Gini of received volume", 4),
)
# The mini-series exists to show whether an era-end snapshot is representative of
# its era, so it carries the four measures the tables headline and no more; the
# Overview tab is where the full set of quarterly series lives.
ERA_SERIES_FIELDS = (
    ("n_nodes", "Active institutions", 0),
    ("density", "Density", 3),
    ("hhi_rx", "Reception HHI", 3),
    ("cr4_rx", "CR4 reception", 3),
)
ERA_MESO_FIELDS = (
    ("core_size", "Fitted core size", 0),
    ("core_node_share", "Core share of institutions", 4),
    ("core_vol_share", "Core share of volume", 4),
    ("core_touch_vol_share", "Volume touching the core", 4),
    ("be_correlation", "Borgatti-Everett correlation", 4),
    ("modularity", "Modularity", 4),
    ("nodf", "Nestedness (NODF)", 2),
)
ERA_REMOVAL_FIELDS = (
    ("vol_at_risk_top1", "Volume at risk, largest institution", 4),
    ("vol_at_risk_top3", "Volume at risk, largest three", 4),
    ("vol_at_risk_top5", "Volume at risk, largest five", 4),
    ("k_half_volume", "Institutions removed to halve volume", 0),
)
ERA_DEP_FIELDS = (
    ("n_receivers", "Receivers active in the quarter", 0),
    ("n_majority", "Receivers over half-dependent on one transmitter", 0),
    ("share_receivers", "Share of receivers so dependent", 3),
    ("share_volume", "Share of the phase's volume on those edges", 4),
)
ERA_TEMPORAL_FIELDS = (
    ("n_entry_nodes", "Institutions appearing for the first time", 0),
    ("n_entry_edges", "Relationships appearing for the first time", 0),
    ("n_final_exit_nodes", "Institutions seen for the last time", 0),
    ("n_final_exit_edges", "Relationships seen for the last time", 0),
)
ERA_TOP_FIELDS = (("pr_recv", "Receiving importance (PageRank)"),
                  ("pr_send", "Transmitting importance (PageRank)"))


def _era_of(q) -> str | None:
    """'A' up to 2024Q4, 'B' from 2025Q1; None for a grain that is not a quarter."""
    q = str(q)
    if not _ERA_QRE.match(q):
        return None                     # 'alltime' and any other non-quarter grain
    return "A" if q < ERA_CUT else "B"


def _era_split(df: pd.DataFrame | None, col: str = "quarter") -> pd.DataFrame | None:
    """Drop non-quarter grains, attach each row's era, and sort by quarter."""
    if df is None or not len(df) or col not in df.columns:
        return None
    d = df.copy()
    d[col] = d[col].astype(str)
    d["_era"] = d[col].map(_era_of)
    d = d[d["_era"].notna()].sort_values(col)
    return d if len(d) else None


def _era_windows(d: pd.DataFrame, col: str = "quarter") -> dict | None:
    """{'A': ('2023Q2', '2024Q4'), 'B': (...)} for the quarters THIS frame carries.

    None when either era is empty: a phase observed on only one side of the cut has
    nothing to compare, and printing one column beside a blank one would read as a
    collapse to zero rather than as an absence.
    """
    out = {}
    for e in ERA_KEYS:
        qs = sorted(d.loc[d["_era"] == e, col].astype(str).unique())
        if not qs:
            return None
        out[e] = (qs[0], qs[-1])
    return out


def _era_num(x):
    """float, or None for anything missing or not finite."""
    v = pd.to_numeric(x, errors="coerce")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _era_fmt(v, nd: int) -> str:
    if v is None:
        return "—"
    return f"{v:,.0f}" if nd == 0 else f"{v:.{nd}f}"


def _era_delta(a, b, nd: int) -> str:
    """Signed change, with no signed zero: a change that rounds away is not a fall."""
    if a is None or b is None:
        return "—"
    d = b - a
    if round(d, nd) == 0:
        return f"{0:,.0f}" if nd == 0 else f"{0:.{nd}f}"
    return f"{d:+,.0f}" if nd == 0 else f"{d:+.{nd}f}"


def _era_table(d: pd.DataFrame, fields, col: str = "quarter") -> dict:
    """Per phase: the era-end value, the era mean and the change, one row per field.

    Both the endpoint and the mean are shipped, because an endpoint on its own
    invites a reader to take one quarter for an era. The endpoint is read at the
    era's last quarter even when that quarter is missing the field, so the value
    under the printed heading is always that quarter's: a dash means the panel has
    no number there, never a number borrowed from an earlier quarter.
    """
    out: dict = {}
    for phase, key in PHASE_KEY.items():
        dp = d[d["phase"] == phase]
        if not len(dp):
            continue
        wins = _era_windows(dp, col)
        if wins is None:
            log.info("eras: %s is absent from one of the two eras — block skipped",
                     phase)
            continue
        rows = []
        for c, lab, nd in fields:
            if c not in dp.columns:
                continue
            end, mean = {}, {}
            for e in ERA_KEYS:
                s = pd.to_numeric(dp.loc[dp["_era"] == e, c], errors="coerce")
                end[e] = _era_num(s.iloc[-1]) if len(s) else None
                mean[e] = _era_num(s.mean()) if len(s) else None
            rows.append([lab, _era_fmt(end["A"], nd), _era_fmt(mean["A"], nd),
                         _era_fmt(end["B"], nd), _era_fmt(mean["B"], nd),
                         _era_delta(end["A"], end["B"], nd)])
        if rows:
            out[key] = {"rows": rows,
                        "windows": {e: f"{wins[e][0]}–{wins[e][1]}" for e in ERA_KEYS},
                        "ends": {e: wins[e][1] for e in ERA_KEYS}}
    return out


def _era_series(d: pd.DataFrame, fields, col: str = "quarter") -> dict:
    """The quarterly path behind the era tables, on one x axis shared by both phases.

    A phase with no row in a quarter ships None there rather than a zero, which is
    what draws payment initiation as starting a quarter later than transactional
    data instead of as having collapsed in 2023Q1.
    """
    quarters = sorted(d[col].astype(str).unique())
    out: dict = {"q": quarters, "labels": {}, "nd": {}, "series": {}}
    for c, lab, nd in fields:
        if c not in d.columns:
            continue
        out["labels"][c] = lab
        out["nd"][c] = nd
        out["series"][c] = {}
        for phase, key in PHASE_KEY.items():
            dp = d[d["phase"] == phase]
            if not len(dp):
                continue
            s = dp.set_index(dp[col].astype(str))[c]
            out["series"][c][key] = [_jr(s.get(q), max(nd, 1)) for q in quarters]
    return out


def _era_dependency_frame(dep: pd.DataFrame) -> pd.DataFrame:
    """Per quarter and phase: how concentrated receivers' inflows are.

    `choke_flag` is net_3's own test — a receiver drawing more than half its inflow
    from one transmitter, across all information types — so this counts RECEIVERS
    rather than edges. The volume sitting on those edges is reported beside the
    count, because a rising count on shrinking volume is a different story from a
    rising count on rising volume.
    """
    rows = []
    dep = dep.assign(_flag=dep["choke_flag"].astype(bool),
                     _w=pd.to_numeric(dep["w_adj"], errors="coerce").fillna(0.0))
    for (phase, q), d in dep.groupby(["phase", "quarter"], sort=True):
        n_recv = int(d["receiver_id"].nunique())
        n_maj = int(d.loc[d["_flag"], "receiver_id"].nunique())
        vol = float(d["_w"].sum())
        rows.append({"phase": phase, "quarter": str(q), "n_receivers": n_recv,
                     "n_majority": n_maj,
                     "share_receivers": (n_maj / n_recv) if n_recv else np.nan,
                     "share_volume": (float(d.loc[d["_flag"], "_w"].sum()) / vol)
                     if vol > 0 else np.nan})
    return pd.DataFrame(rows)


def _era_top(nm: pd.DataFrame, names: dict) -> dict:
    """Top ten by receiving and by transmitting PageRank at each era's LAST month.

    The month bound is derived from ERA_CUT rather than typed, so the quarterly and
    the monthly grain cannot drift apart: era A ends at the last month before the
    cut quarter starts, which is why payment initiation's era A is read at the same
    month as transactional data's even though its panel begins four months later.
    """
    cut_month = pd.Period(ERA_CUT, freq="Q").start_time.strftime("%Y-%m")
    out: dict = {}
    for phase, key in PHASE_KEY.items():
        dp = nm[nm["phase"] == phase]
        if not len(dp):
            continue
        months = sorted(dp["month"].astype(str).unique())
        a = [m for m in months if m < cut_month]
        b = [m for m in months if m >= cut_month]
        if not a or not b:
            continue
        block: dict = {"months": {"A": a[-1], "B": b[-1]}, "tables": {}}
        for c, lab in ERA_TOP_FIELDS:
            if c not in dp.columns:
                continue
            side = {}
            for e, m in (("A", a[-1]), ("B", b[-1])):
                dm = dp[dp["month"].astype(str) == m]
                side[e] = [[_trunc(names.get(r.org_id, str(r.org_id)), 30),
                            _jr(getattr(r, c), 4)]
                           for r in dm.nlargest(10, c).itertuples(index=False)]
            rows = []
            for i in range(max(len(side["A"]), len(side["B"]))):
                ra = side["A"][i] if i < len(side["A"]) else [None, None]
                rb = side["B"][i] if i < len(side["B"]) else [None, None]
                rows.append([i + 1, ra[0], ra[1], rb[0], rb[1]])
            if rows:
                block["tables"][c] = {"label": lab, "rows": rows}
        if block["tables"]:
            out[key] = block
    return out


def _era_temporal(tq: pd.DataFrame) -> dict:
    """First-ever and last-ever appearances, summed over each era.

    net_3 emits two notions of turnover; the true entry/exit pair is the one used
    here, so nothing is counted twice when an institution goes quiet and returns.
    Era A's opening quarter counts every institution then present as an entry — the
    panel starts there — and the caption says so, rather than letting a reader take
    a censoring boundary for a wave of arrivals.
    """
    d = _era_split(tq)
    if d is None:
        return {}
    out: dict = {}
    for phase, key in PHASE_KEY.items():
        dp = d[d["phase"] == phase]
        if not len(dp):
            continue
        wins = _era_windows(dp)
        if wins is None:
            continue
        rows = []
        for c, lab, nd in ERA_TEMPORAL_FIELDS:
            if c not in dp.columns:
                continue
            tot = {e: _era_num(pd.to_numeric(dp.loc[dp["_era"] == e, c],
                                             errors="coerce").sum())
                   for e in ERA_KEYS}
            rows.append([lab, _era_fmt(tot["A"], nd), _era_fmt(tot["B"], nd),
                         _era_delta(tot["A"], tot["B"], nd)])
        if rows:
            out[key] = {"rows": rows,
                        "windows": {e: f"{wins[e][0]}–{wins[e][1]}" for e in ERA_KEYS},
                        "opened": wins["A"][0]}
    return out


def _era_layers(ls: pd.DataFrame) -> dict:
    """Information-type mix per era, and an honest account of what moved underneath.

    The layer sets are NOT the same in the two eras: a category that is only labeled
    from some quarter onward moves volume out of whatever bucket held it before, so
    an era-over-era share is partly a statement about the mapping. The per-phase note
    names the categories on each side, so a reader can tell a share that moved
    because traffic moved from a share that moved because a label arrived.
    """
    if "grain" not in ls.columns or "total_adj" not in ls.columns:
        return {}
    cat = ls[ls["layer_type"].astype(str).str.contains("categ|semantic", case=False,
                                                       na=False)] \
        if "layer_type" in ls.columns else ls
    if not len(cat):
        cat = ls
    d = _era_split(cat, "grain")
    if d is None:
        return {}
    out: dict = {}
    for phase, key in PHASE_KEY.items():
        dp = d[d["phase"] == phase]
        if not len(dp):
            continue
        wins = _era_windows(dp, "grain")
        if wins is None:
            continue
        bars, keys = {}, {}
        for e in ERA_KEYS:
            de = dp[dp["_era"] == e]
            g = pd.to_numeric(de["total_adj"], errors="coerce").groupby(
                de["layer_key"].astype(str)).sum().sort_values(ascending=False)
            tot = float(g.sum())
            keys[e] = sorted(g.index)
            bars[e] = ([[str(k), _jr(float(v) / tot, 4), _human(float(v))]
                        for k, v in g.head(8).items()] if tot > 0 else [])
        only_a = [k for k in keys["A"] if k not in keys["B"]]
        only_b = [k for k in keys["B"] if k not in keys["A"]]
        note = ("Each chart is a share of its own era's adjusted volume, so the two "
                "sum to 100% separately and are not a split of one total. Era A "
                f"carries {len(keys['A'])} information "
                f"{'type' if len(keys['A']) == 1 else 'types'} and era B carries "
                f"{len(keys['B'])}.")
        if only_a or only_b:
            parts = []
            if only_a:
                parts.append(f"{', '.join(only_a)} appears only in era A")
            if only_b:
                parts.append(f"{', '.join(only_b)} appears only in era B")
            note += (" The two sets differ: " + " and ".join(parts)
                     + ". A share that moves between the eras can therefore reflect "
                       "a category being labeled rather than traffic changing hands, "
                       "so the two columns are not like-for-like.")
        else:
            note += (" Both eras carry the same categories, so the shares are "
                     "comparable.")
        out[key] = {"bars": bars,
                    "windows": {e: f"{wins[e][0]}–{wins[e][1]}" for e in ERA_KEYS},
                    "note": note}
    return out


def _eras_payload(names: dict) -> dict | None:
    """Everything comparable between 2023-2024 and 2025-2026, per phase and era.

    Sliced out of the same stored panels the other tabs read, never re-estimated:
    nothing in this block is a model and nothing in it is an effect. Each sub-block
    degrades on its own — a missing panel drops that block and leaves the rest of the
    tab standing — which is the contract `_removal_payload` and `_layers_payload`
    already keep.
    """
    gq = _load_opt("net_metrics_global_quarter")
    if gq is None or not len(gq):
        return None
    variant = None
    if "variant" in gq.columns:
        # The baseline weighting is the one the report's structure tables quote; the
        # collapsed and ex-conglomerate variants answer a different question.
        vs = set(gq["variant"].astype(str))
        variant = "baseline" if "baseline" in vs else sorted(vs)[0]
        gq = gq[gq["variant"].astype(str) == variant]
    g = _era_split(gq)
    if g is None:
        return None
    structure = _era_table(g, ERA_GLOBAL_FIELDS)
    if not structure:
        log.info("eras: no phase spans both eras in net_metrics_global_quarter — "
                 "the Eras tab is omitted")
        return None
    out: dict = {"cut": ERA_CUT, "variant": variant,
                 "src": "net_metrics_global_quarter",
                 "structure": structure,
                 "series": _era_series(g, ERA_SERIES_FIELDS)}

    ms = _era_split(_load_opt("net_meso_summary_quarter"))
    if ms is not None:
        meso = _era_table(ms, ERA_MESO_FIELDS)
        if meso:
            out["meso"] = meso
            out["src"] += ",net_meso_summary_quarter"

    rs = _load_opt("net_removal_summary_quarter")
    if rs is not None and "strategy" in rs.columns:
        # One strategy, named in the caption. The out-strength attack is the ranking
        # the Node removal tab already walks through, and stacking strategies into
        # one table would invite a reader to compare rows answering different
        # questions.
        rsd = _era_split(rs[rs["strategy"].astype(str) == "out_strength"])
        if rsd is not None:
            removal = _era_table(rsd, ERA_REMOVAL_FIELDS)
            if removal:
                out["removal"] = removal
                out["src"] += ",net_removal_summary_quarter"

    dep = _load_opt("net_edge_dependency_quarter")
    if dep is not None and "choke_flag" in dep.columns and len(dep):
        dd = _era_split(_era_dependency_frame(dep))
        if dd is not None:
            dtab = _era_table(dd, ERA_DEP_FIELDS)
            if dtab:
                out["dependency"] = dtab
                out["src"] += ",net_edge_dependency_quarter"

    nm = _load_opt("net_metrics_node_month")
    if nm is not None and len(nm):
        top = _era_top(nm, names)
        if top:
            out["top"] = top
            out["src"] += ",net_metrics_node_month"

    tq = _load_opt("net_temporal_quarter")
    if tq is not None and len(tq):
        temporal = _era_temporal(tq)
        if temporal:
            out["temporal"] = temporal
            out["src"] += ",net_temporal_quarter"

    ls = _load_opt("net_layer_summary")
    if ls is not None and len(ls):
        layers = _era_layers(ls)
        if layers:
            out["layers"] = layers
            out["src"] += ",net_layer_summary"

    log.info("eras: cut at %s, blocks %s, structure windows %s", ERA_CUT,
             ",".join(k for k in out if k not in ("cut", "variant", "src")),
             {k: v["windows"] for k, v in structure.items()})
    return out


def _ladder_payload(panel: str, spec_col: str = "spec") -> dict | None:
    """A results panel shipped whole, columnar, with its column names.

    Columns are transported by NAME and read by name in the browser. The stored
    schemas are declared contracts that other code reads positionally, so nothing
    here renames or reorders them.
    """
    res = _load_opt(panel)
    if res is None or not len(res):
        return None
    cols = list(res.columns)
    rows = []
    for r in res.itertuples(index=False):
        row = []
        for c in cols:
            v = getattr(r, c)
            if isinstance(v, (int, float, np.integer, np.floating)):
                row.append(_jr(v, 6))
            else:
                row.append(None if v is None or (isinstance(v, float) and not
                                                 np.isfinite(v)) else str(v))
        rows.append(row)
    return {"cols": cols, "rows": rows, "src": panel}


def _out_cell(res: pd.DataFrame | None, outcome: str, spec: str, sample: str,
              col: str) -> float | None:
    """One stored scalar out of `net_outcome_results`, or None if it is not there.

    The explorer's prose has the same obligation the report's does: a number in a
    sentence must be a lookup, so that a rebuild moves the sentence instead of
    silently falsifying it.
    """
    if res is None or col not in res.columns:
        return None
    d = res[(res["outcome"].astype(str) == outcome)
            & (res["spec"].astype(str) == spec)
            & (res["sample"].astype(str) == sample)]
    if not len(d):
        return None
    v = pd.to_numeric(d[col], errors="coerce").dropna()
    return float(v.iloc[0]) if len(v) else None


def _edge_qmask(qe: pd.DataFrame, backbone: dict, quarters_all: list) -> dict:
    """Per-edge bitmask of the quarters in which that relationship was active.

    Presence, not positive adjusted volume: a quarter counts when `total > 0`, so a
    window in which every call failed still registers the relationship as active.
    Deriving activity from `total_adj` would erase exactly those edges — the trap
    section 14 records.

    The mask is attached to the edges of the CURRENT backbone, which is fitted on
    the last four quarters. Earlier positions therefore show when those same
    relationships were live, not what that quarter's backbone would have been; the
    slider caption says so.
    """
    out: dict[tuple, int] = {}
    if qe is None or not len(quarters_all):
        return out
    qidx = {q: i for i, q in enumerate(quarters_all)}
    live = qe[pd.to_numeric(qe["total"], errors="coerce").fillna(0) > 0] \
        if "total" in qe.columns else qe
    want = set()
    for phase, G in backbone.items():
        for u, v in G.edges():
            want.add((str(u), str(v), phase))
    for r in live.itertuples(index=False):
        key = (str(r.transmitter_id), str(r.receiver_id), str(r.phase))
        if key not in want:
            continue
        i = qidx.get(str(r.quarter))
        if i is not None:
            out[key] = out.get(key, 0) | (1 << i)
    return out


# Brazil's five largest banks and the aggregator/initiator bloc, as the report
# defines them. Kept in sync with make_network_report.py by hand — if that list
# changes, change it here too; the two are compared in review, not by code.
def _ANCHORED(key: str, text: str) -> bool:
    """True when `key` occurs in `text` at a word start (not mid-word)."""
    return re.search(r"(?:^|[^A-Z])" + re.escape(key), text) is not None


EXPLORER_BIG5 = ("BANCO DO BRASIL", "CAIXA", "BRADESCO", "ITA", "SANTANDER")
EXPLORER_AGG = ("KLAVI", "PLUGGY", "BELVO", "QUANTO", "FINNET", "MUEVY",
                "GOOGLE PAY", "INICIADOR", "LINA", "DLOCAL")


def _bloc_of(name: str) -> str | None:
    """Bloc label for an institution name, matched at WORD STARTS.

    Anchored, not raw containment. EXPLORER_BIG5 carries the 3-character key "ITA"
    so it catches both "ITAU" and "ITAU" with its accent, and a bare `in` test then
    also matches the "ITA" sitting inside "AME DIGITAL", filing a payment
    institution under the big five. That name happens to carry ~0% of volume, so no
    published figure was wrong, but the next such name would be silently wrong too.
    The same anchor rule endpoint matching uses.
    """
    up = str(name).upper()
    if any(_ANCHORED(k, up) for k in EXPLORER_BIG5):
        return "Big five"
    if any(_ANCHORED(k, up) for k in EXPLORER_AGG):
        return "Aggregators / initiators"
    return None


def _sec9_payload(Gall, names: dict, full: dict, window: list[str]) -> dict | None:
    """Two-sidedness and bloc balance in the drawn window.

    Recomputed here from the same graph the canvas draws, rather than copied from
    the report's prose, so the two cannot disagree about a shared window.
    """
    if Gall is None or not Gall.number_of_edges():
        return None
    out_s = dict(Gall.out_degree(weight="w"))
    in_s = dict(Gall.in_degree(weight="w"))
    tot = float(sum(out_s.values()))
    if tot <= 0:
        return None
    nodes = [v for v in Gall.nodes()
             if out_s.get(v, 0.0) > 0 or in_s.get(v, 0.0) > 0]
    both = [v for v in nodes if out_s.get(v, 0.0) > 0 and in_s.get(v, 0.0) > 0]
    # How much flow cancels at the institution level: an institution that both
    # supplies and consumes nets out against itself before anything crosses it.
    gross = sum(out_s.get(v, 0.0) + in_s.get(v, 0.0) for v in nodes)
    netted = sum(abs(out_s.get(v, 0.0) - in_s.get(v, 0.0)) for v in nodes)
    cancel = 1.0 - (netted / gross) if gross > 0 else float("nan")
    # And bilaterally, between the same two institutions.
    bil_off = 0.0
    seen = set()
    for u, v in Gall.edges():
        if (v, u) in seen or (u, v) in seen:
            continue
        seen.add((u, v))
        a = Gall[u][v]["w"]
        b = Gall[v][u]["w"] if Gall.has_edge(v, u) else 0.0
        bil_off += 2 * min(a, b)
    bilateral = bil_off / (2 * tot) if tot > 0 else float("nan")

    tiles = [
        ["Institutions active", f"{len(nodes)}",
         f"of {Gall.number_of_nodes()} in the window graph"],
        ["Both supply and consume", f"{len(both)}",
         f"{100 * len(both) / max(len(nodes), 1):.0f}% of active institutions"],
        ["Flow canceling at the institution", f"{100 * cancel:.1f}%",
         "Supply and consumption offsetting inside the same institution."],
        ["Offsetting bilaterally", f"{100 * bilateral:.1f}%",
         "Between the same two institutions; the gap nets out through third "
         "parties."],
    ]
    blocs = []
    for bloc in ("Big five", "Aggregators / initiators"):
        sup = sum(out_s.get(v, 0.0) for v in nodes
                  if _bloc_of(names.get(v, str(v))) == bloc)
        con = sum(in_s.get(v, 0.0) for v in nodes
                  if _bloc_of(names.get(v, str(v))) == bloc)
        if sup <= 0 and con <= 0:
            continue
        blocs.append([bloc, f"{100 * sup / tot:.2f}%", f"{100 * con / tot:.2f}%",
                      f"{sup / con:.2f}" if con > 0 else "—"])
    ranked = sorted(nodes, key=lambda v: -(out_s.get(v, 0.0) + in_s.get(v, 0.0)))[:8]
    top = []
    for v in ranked:
        sup, con = out_s.get(v, 0.0), in_s.get(v, 0.0)
        top.append([_trunc(names.get(v, str(v)), 34),
                    f"{100 * sup / tot:.2f}%", f"{100 * con / tot:.2f}%",
                    f"{sup / con:.2f}" if con > 0 else "—"])
    return {
        "tiles": tiles, "blocs": blocs, "top": top,
        "note": ("Who supplies customer data and who consumes it, over "
                 f"{window[0]}–{window[-1]}. These are observed call flows: nothing "
                 "here identifies why an institution occupies a position, and calls "
                 "are not customers, consents or value."),
        "src": "net_edges_quarter (recomputed on the drawn window)",
    }


# --------------------------------------------------------- conversion funnels
# `funnel` IS the phase (net_1_quality.FUNNEL_PHASE): the consents funnel is the
# transactional-data journey and the payment funnel the payment-initiation one.
# Keying a funnel panel by td/pi therefore lets ofSeries and SERIES_COL work
# verbatim, with the phase colors already correct and no new palette invented.
FUNNEL_ORDER = (("consents", "receivers"), ("consents", "transmitters"),
                ("payment", "payments"), ("payment", "automatic-payments"))
FUNNEL_TITLE = {
    ("consents", "receivers"):
        "Consent funnel — receivers (own intents → own consents)",
    ("consents", "transmitters"):
        "Consent funnel — transmitters (intents from every receiver at it)",
    ("payment", "payments"): "Payment funnel — single payments",
    ("payment", "automatic-payments"): "Payment funnel — automatic payments",
}
FUNNEL_CAPTION = (
    "Four national conversion rates published by the dashboard. Read them as "
    "country-wide aggregates and nothing else: each line is one national numerator "
    "over one national denominator, so no institution drawn on the canvas above "
    "has this rate, and an institution-level version of it is a different panel "
    "(net_funnel_org_quarter). The two consent variants are DIFFERENT objects and "
    "are never pooled — the receiver variant divides a receiver's own consents by "
    "its own intents, while the transmitter variant divides consents granted at a "
    "transmitter by intents initiated by ALL receivers at it, so its denominator is "
    "network-aggregated. The shaded ribbon is the minimum-to-maximum weekly rate "
    "inside each quarter, not an uncertainty interval. Nothing on the canvas — no "
    "edge, node, volume or score anywhere else on this page — is derived from these "
    "series; they sit here as context for the phases, not as an input to them."
)


def _funnel_panels(order) -> tuple[list, str] | None:
    """Quarterly funnel rates as ofLine-ready panels, keyed td/pi.

    One panel per (funnel, variant), because the variants inside a funnel have
    different denominators and a mean over them would be arithmetic on two
    different objects. The band is the within-quarter weekly min-max, read from
    the weekly panel; where the weekly panel is absent the panels ship without it.
    """
    fq = _load_opt("net_funnel_quarter")
    if fq is None or not len(fq):
        return None
    fw = _load_opt("net_funnel_week")
    spread: dict = {}
    weekly: dict = {}
    if fw is not None and len(fw):
        w = fw.copy()
        w["funnel"] = w["funnel"].astype(str)
        w["variant"] = w["variant"].astype(str)
        w["quarter"] = pd.PeriodIndex(pd.to_datetime(w["date"]), freq="Q").astype(str)
        for k, g in w.groupby(["funnel", "variant"]):
            spread[k] = g.groupby("quarter")["rate"].agg(["min", "max"])
            weekly[k] = g
    panels = []
    for fn, va in order:
        d = fq[(fq["funnel"].astype(str) == fn)
               & (fq["variant"].astype(str) == va)].sort_values("quarter")
        if not len(d):
            continue
        key = PHASE_KEY.get(str(d["phase"].iloc[0]))
        if key is None:
            continue
        qs = [str(q) for q in d["quarter"]]
        rate = [_jr(v, 4) for v in d["rate_mean"]]
        mm = spread.get((fn, va))
        band = None
        if mm is not None:
            band = [[_jr(mm["min"].get(q), 4), _jr(mm["max"].get(q), 4)]
                    if q in mm.index else None for q in qs]
        weeks = [int(v) for v in d["n_weeks"]]
        part = [f"{q} covers {n} of 13 weeks" for q, n in zip(qs, weeks) if n < 13]
        g = weekly.get((fn, va))
        panels.append({
            "title": FUNNEL_TITLE[(fn, va)], "key": key, "x": qs,
            "series": {key: rate}, "band": band,
            "first": rate[0], "last": rate[-1],
            "wstart": str(g["date"].min()) if g is not None else None,
            "wmin": _jr(g["rate"].min(), 4) if g is not None else None,
            "wmax": _jr(g["rate"].max(), 4) if g is not None else None,
            "note": ("Quarterly mean of the weekly rate. "
                     + ("Partial quarters: " + "; ".join(part) + "."
                        if part else "Every quarter here is a full 13 weeks.")),
        })
    if not panels:
        return None
    return panels, "net_funnel_quarter" + (",net_funnel_week" if spread else "")


def _funnels_payload() -> dict | None:
    """All four national funnels, for the block inside the Overview tab."""
    got = _funnel_panels(FUNNEL_ORDER)
    if not got:
        return None
    panels, src = got
    return {"panels": panels, "src": src, "caption": FUNNEL_CAPTION}


# ------------------------------------------------------------ payment initiation
# Colors are assigned by ENTITY, never by rank: IP keeps the phase's own orange
# because the initiators are what payment initiation is about, S1 keeps the blue
# the rest of the page gives transactional data's incumbents, and the residual
# takes the green. Re-sorting the chart must never move a color.
PI_SEG = (("IP", "Payment institutions (IP)", OKABE[1]),
          ("S1", "S1 — the largest banks", OKABE[0]),
          ("other", "Every other segment (S2–S5, unmapped)", OKABE[2]))
PI_BLOC_LABEL = {"big_five": "Big five",
                 "aggregator_initiator": "Aggregators / initiators",
                 "other": "Everyone else"}
PI_ROLE_LABEL = {"two_sided": "Two-sided", "transmit_only": "Transmit-only",
                 "receive_only": "Receive-only"}


def _pi_polling() -> dict | None:
    """How much of payment initiation is read-only status polling.

    Read off the endpoint tensor rather than typed into the caveat. `role` carries
    a client and a server copy of the same week that are identical by construction,
    so exactly one of them is kept; counting both would double every total and
    leave the share unchanged, which is the kind of error a share hides.
    """
    ep = _load_opt("of_endpoint_week")
    if ep is None or not len(ep) or "endpoint" not in ep.columns:
        return None
    d = ep[ep["phase"].astype(str) == "payment-initiation"].copy()
    if "role" in d.columns and len(d):
        d = d[d["role"].astype(str) == sorted(d["role"].astype(str).unique())[0]]
    if not len(d):
        return None
    lab = d["endpoint"].astype(str)
    tot = float(pd.to_numeric(d["total"], errors="coerce").fillna(0).sum())
    if tot <= 0:
        return None
    # "Consultar" is the dashboard's own word for a read-only GET. The narrower
    # set adds the requirement that the thing being read is an initiation or its
    # payment transactions — i.e. polling something already under way, rather than
    # reading a consent record.
    q = lab.str.contains("Consultar", case=False, na=False)
    core = q & lab.str.contains("inicia|transa", case=False, regex=True, na=False)
    return {"total": _jr(tot, 0), "start": str(d["date"].min()),
            "query_share": _jr(float(d.loc[q, "total"].sum()) / tot, 4),
            "poll_share": _jr(float(d.loc[core, "total"].sum()) / tot, 4),
            "n_endpoints": int(lab.nunique()),
            "n_poll": int(lab[core].nunique())}


def _pi_payload(names: dict) -> dict | None:
    """Everything the Payment initiation tab shows, from the stored PI panels.

    Shares that the tab prints as percentages are shipped ALREADY multiplied by
    100, because the chart kit's y-axis formatter is a fixed-decimal one: a series
    running from 0.0009 to 0.013 renders as five identical "0.00" ticks otherwise.
    Volumes are shipped in millions for the same reason — a tick reading
    "954,317,800" does not fit in a 46px gutter.
    """
    us = _load_opt("net_pi_usage_quarter")
    inst = _load_opt("net_pi_institutions")
    summ = _load_opt("net_pi_summary")
    if any((x is None or not len(x)) for x in (us, inst, summ)):
        return None

    sm: dict = {}
    for r in summ.itertuples(index=False):
        v = pd.to_numeric(r.value, errors="coerce")
        if pd.notna(v):
            sm[(str(r.metric), str(r.window))] = float(v)

    us = us.copy()
    for c in ("quarter", "side", "class_scheme", "class_value"):
        us[c] = us[c].astype(str)
    qs = sorted(q for q in us["quarter"].unique() if q != "alltime")
    if not qs:
        return None

    def share(side: str, scheme: str, value: str, quarter: str):
        d = us[(us["side"] == side) & (us["class_scheme"] == scheme)
               & (us["class_value"] == value) & (us["quarter"] == quarter)]
        v = pd.to_numeric(d["share"], errors="coerce").dropna()
        return float(v.iloc[0]) if len(v) else None

    # ---- ramp: how big the phase is, and how big relative to transactional data
    ramp_q = [q for q in qs if (sm.get(("pi_total_adj", q)) or 0) > 0]
    ramp = {
        "x": ramp_q,
        "vol": {"pi": [_jr((sm.get(("pi_total_adj", q)) or 0) / 1e6, 2)
                       for q in ramp_q]},
        "share": {"pi": [_jr(100 * sm[("pi_share_of_td", q)], 4)
                         if ("pi_share_of_td", q) in sm else None for q in ramp_q]},
    }

    # ---- the flip: who receives payment-initiation traffic
    rx = us[(us["side"] == "rx") & (us["class_scheme"] == "seg_type")]
    piv = (rx.pivot_table(index="quarter", columns="class_value", values="share",
                          aggfunc="sum").fillna(0.0))
    fq = [q for q in qs if q in piv.index]
    ip = [float(piv.loc[q].get("IP", 0.0)) for q in fq]
    s1 = [float(piv.loc[q].get("S1", 0.0)) for q in fq]
    oth = [max(0.0, 1.0 - a - b) for a, b in zip(ip, s1)]
    cols = {"IP": ip, "S1": s1, "other": oth}
    # First quarter in which the initiators are the largest receiving class — a
    # crossing, computed, never a date typed into the prose.
    cross = next((q for q, a, b, c in zip(fq, ip, s1, oth) if a > b and a > c), None)
    pk = max(range(len(ip)), key=lambda i: ip[i]) if ip else None
    flip = {
        "x": fq,
        "series": [[k, lab, col, [_jr(100 * v, 3) for v in cols[k]]]
                   for k, lab, col in PI_SEG],
        "cross": cross,
        "peak_q": fq[pk] if pk is not None else None,
        "peak": _jr(100 * ip[pk], 2) if pk is not None else None,
        "last_q": fq[-1] if fq else None,
        "last": _jr(100 * ip[-1], 2) if ip else None,
        "alltime": _jr(100 * float(piv.loc["alltime"].get("IP", 0.0)), 2)
                   if "alltime" in piv.index else None,
    }

    # ---- supply against demand
    big5 = [share("tx", "bloc", "big_five", q) for q in qs]
    post = [v for v in big5[1:] if v is not None]
    bloc_rows = []
    for b in ("big_five", "aggregator_initiator", "other"):
        o, i = share("tx", "bloc", b, "alltime"), share("rx", "bloc", b, "alltime")
        bloc_rows.append([PI_BLOC_LABEL[b], _jr(100 * o, 3) if o is not None else None,
                          _jr(100 * i, 3) if i is not None else None,
                          _jr(o / i, 4) if (o and i) else None])
    supply = {
        "x": qs,
        "big5": {"pi": [_jr(100 * v, 2) if v is not None else None for v in big5]},
        "alltime": _jr(100 * (share("tx", "bloc", "big_five", "alltime") or 0), 2),
        "open_q": qs[0], "open": _jr(100 * (big5[0] or 0), 2),
        "post_lo": _jr(100 * min(post), 1) if post else None,
        "post_hi": _jr(100 * max(post), 1) if post else None,
        "agg_out": bloc_rows[1][1], "agg_in": bloc_rows[1][2],
        "blocs": bloc_rows,
    }

    # ---- institutions on each side, in the panel's latest window
    inst = inst.copy()
    for c in ("window", "org_id", "org_name", "side", "is_digital_D", "seg_type",
              "phase_membership"):
        inst[c] = inst[c].astype(str)
    wins = sorted(w for w in inst["window"].unique() if w != "alltime")
    win = wins[-1] if wins else "alltime"
    at_ratio = {str(r.org_id): float(r.out_in_ratio)
                for r in inst[inst["window"] == "alltime"].itertuples(index=False)
                if pd.notna(r.out_in_ratio)}

    def top(side: str, k: int = 10) -> list:
        d = (inst[(inst["side"] == side) & (inst["window"] == win)]
             .sort_values("share", ascending=False).head(k))
        out = []
        for rank, r in enumerate(d.itertuples(index=False), start=1):
            bd = r.is_digital_D if r.is_digital_D in BD_COLOR else None
            seg = r.seg_type if r.seg_type not in ("nan", "<NA>", "None", "") else None
            out.append({
                "oid": str(r.org_id), "rank": rank,
                "name": _trunc(r.org_name, 34), "seg": seg,
                "share": _jr(100 * float(r.share), 3),
                "vol": _jr(float(r.total_adj) / 1e6, 2),
                "cp": int(r.n_counterparties),
                "bd": bd, "bdname": BD_NAME.get(bd), "bdcol": BD_COLOR.get(bd),
                "ratio": _jr(r.out_in_ratio, 3),
                "at_ratio": _jr(at_ratio.get(str(r.org_id)), 3),
                "pi_only": bool(r.phase_membership == "pi_only"),
            })
        return out

    tx_top, rx_top = top("tx"), top("rx")
    ix = {r["oid"]: r for r in tx_top}
    both = [[r["name"], r["seg"] or "—", ix[r["oid"]]["rank"], r["rank"],
             ix[r["oid"]]["ratio"], r["at_ratio"]]
            for r in rx_top if r["oid"] in ix]

    # ---- two-sidedness
    roles = []
    for k, lab in PI_ROLE_LABEL.items():
        roles.append([lab, int(sm.get(("n_pi_" + k, "alltime"), 0)) or None,
                      _jr(100 * (share("tx", "role", k, "alltime") or 0), 2),
                      _jr(100 * (share("rx", "role", k, "alltime") or 0), 2)])
    only = inst[(inst["window"] == "alltime") & (inst["side"] == "tx")
                & (inst["phase_membership"] == "pi_only")]
    overlap = [
        ["Institutions ever active in payment initiation",
         int(sm.get(("n_pi_active", "alltime"), 0)) or None],
        ["…of them present in transactional data too",
         int(sm.get(("n_both", "alltime"), 0)) or None],
        ["…of them payment-initiation only",
         int(sm.get(("n_pi_only", "alltime"), 0)) or None],
        ["Institutions in transactional data only",
         int(sm.get(("n_td_only", "alltime"), 0)) or None],
        ["Institutions anywhere in the network",
         int(sm.get(("n_nodes_total", "alltime"), 0)) or None],
    ]
    two_sided = {
        "roles": roles, "overlap": overlap,
        "n_two": int(sm.get(("n_pi_two_sided", "alltime"), 0)) or None,
        "n_active": int(sm.get(("n_pi_active", "alltime"), 0)) or None,
        "n_recv_only": int(sm.get(("n_pi_receive_only", "alltime"), 0)) or None,
        "recv_only_in": _jr(100 * (share("rx", "role", "receive_only", "alltime") or 0), 2),
        "n_pi_only": int(sm.get(("n_pi_only", "alltime"), 0)) or None,
        "pi_only_tx": int(only["org_id"].nunique()) or None,
        "pi_only_out": _jr(100 * float(pd.to_numeric(only["share"],
                                                     errors="coerce").sum()), 3),
    }

    src = "net_pi_usage_quarter,net_pi_institutions,net_pi_summary"
    got = _funnel_panels(FUNNEL_ORDER[2:])
    funnel = None
    if got:
        funnel, fsrc = got
        src += "," + fsrc
    poll = _pi_polling()
    if poll:
        src += ",of_endpoint_week"

    return {
        "src": src, "window": win, "quarters": qs,
        "first_quarter": ramp_q[0] if ramp_q else qs[0], "last_quarter": qs[-1],
        "share_alltime": _jr(100 * (sm.get(("pi_share_of_td", "alltime")) or 0), 4),
        "share_last": _jr(100 * (sm.get(("pi_share_of_td", qs[-1])) or 0), 4),
        "vol_alltime": _jr((sm.get(("pi_total_adj", "alltime")) or 0) / 1e6, 1),
        "start_week": (poll or {}).get("start")
                      or ((funnel or [{}])[0].get("wstart") if funnel else None),
        "ramp": ramp, "flip": flip, "supply": supply,
        "tx_top": tx_top, "rx_top": rx_top, "both": both,
        "two_sided": two_sided, "funnel": funnel, "polling": poll,
    }


# (spec, sample, table title, footnote) — mirrors the ladders section 11 prints.
GRAV_LADDERS = [
    ("lpm_fe", "td", "Does a link exist — LPM with transmitter and receiver FE",
     "The headline. Under node fixed effects only pair-level covariates are "
     "identified; support counts the dyads carrying a 0/1 covariate, and "
     "same-conglomerate rests on five of them."),
    ("lpm_cov", "td", "Does a link exist — no fixed effects",
     "The same covariates plus the node attributes the fixed effects were "
     "absorbing. These turn significant, which is the point: the covariates are "
     "informative about the network and uninformative about pairing."),
    ("ppml_fe", "td", "Volume — PPML over the full grid, with tx and rx FE",
     "Coefficients are proportional effects on adjusted volume. A blank two-way "
     "standard error means the estimator failed on that term and the one-way "
     "column carries the inference."),
    ("entry_lpm_nodefe", "td_atrisk",
     "Entry hazard — quarterly, with tx, rx and quarter FE",
     "The panel analogue of the headline, on the at-risk dyad-quarters. The "
     "similarity covariates collapse here; the two size interactions do not, and "
     "the section's null does not cover them."),
    ("lpm_fe_community", "td",
     "Reflection — the headline plus Louvain co-membership",
     "Shown so the exclusion is auditable. The partition is fitted to these very "
     "ties, so this describes how it lines up with the edges that produced it. It "
     "is not evidence that community membership causes linking."),
]
OUT_LADDERS = [
    ("cut21", "full", "Deposits — exposure x post-2021Q3", None, 1),
    ("cut21", "dep_takers", "Spreads — deposit-takers only",
     "Spread coefficients are stored as decimals and shown here in percentage "
     "points, the same conversion the report applies at its renderer.", 100),
    ("big5", "full", "Horse race — exposure against big-five status",
     "The test that decides whether the brick-and-mortar gradient can be read as "
     "an exposure dose. It cannot.", 100),
]
GRAV_TERM_LABELS = {
    "same_conglomerate": "Same conglomerate", "same_tcb": "Same institution type",
    "both_bank": "Both commercial banks", "both_digital": "Both digital",
    "same_cohort": "Same founding cohort",
    "mix_cos_loo_z": "Product-mix similarity (SD)",
    "size_prod_z": "Size product (SD)", "size_absdiff_z": "Size gap (SD)",
    "same_community": "Same Louvain community",
}
# Headwords stay lowercase, in the way a dictionary's do; the definitions are
# complete sentences, because they are also spoken by the tabs and the dossier.
EXPLORER_GLOSSARY = {
    "adjusted call": "A dashboard API call weighted by the transmitter's weekly "
                     "server-side success share, so that failed traffic is "
                     "discounted.",
    "disparity backbone": "The edges that survive a local significance test at the "
                          "transmitter or at the receiver. It is a display filter, "
                          "so a node's drawn degree is not its degree.",
    "HHI": "The Herfindahl index of shares, from 0 to 1; higher is more "
           "concentrated.",
    "CR4": "The combined share of the four largest, from 0 to 1.",
    "Jaccard": "The overlap of two sets: shared elements over total distinct "
               "elements.",
    "core (Borgatti-Everett)": "A heuristic partition into a densely connected core "
                               "and a sparse periphery. Read the level, not the "
                               "exact membership.",
    "NODF": "Nestedness: whether sparse participants' partners are subsets of "
            "denser participants' partners.",
    "choke edge": "A receiver drawing more than half its inflow from a single "
                  "transmitter in the quarter.",
    "wild cluster bootstrap": "A resampling p-value that does not trust the "
                              "asymptotics of a small number of clusters. Where it "
                              "disagrees with the analytic p, believe it.",
    "volume at risk": "The share of a quarter's adjusted volume that would stop "
                      "being served if named institutions were removed. It is "
                      "two-sided: deletion takes the institution's inbound and "
                      "outbound edges together, so it is not a supply share, and "
                      "nothing reroutes into the gap.",
    "attack curve": "Volume or connectivity plotted against the number of "
                    "institutions deleted, under a ranking fixed on the intact "
                    "graph. It measures exposure and fragmentation, never a "
                    "cascade: an Open Finance call is a bilateral pull, so there is "
                    "no load to shed onto a substitute.",
    "hub score (HITS)": "High for a transmitter that serves many important "
                        "receivers. It is the transmitting side of the graph, and "
                        "the companion of transmitting PageRank.",
    "authority score (HITS)": "High for a receiver that pulls from many important "
                              "transmitters. It is the receiving side of the graph, "
                              "and the companion of receiving PageRank.",
    "betweenness": "How often a node sits on shortest paths. It is potential "
                   "brokerage only: an Open Finance call is answered by the "
                   "institution holding the data and is never relayed onward, so "
                   "this is topology rather than intermediation.",
    "support": "How many rows carry a 0/1 covariate in the estimation sample. It is "
               "the column that decides whether a coefficient can bear any weight.",
    "era A": "Every quarter up to and including 2024Q4. Transactional data covers "
             "2023Q1 to 2024Q4 and payment initiation covers 2023Q2 to 2024Q4, "
             "because the two phases do not open together.",
    "era B": "Every quarter from 2025Q1 onward, which both phases cover in full.",
    "era-end snapshot": "The value in the last quarter of an era, shown beside the "
                        "era mean so that a reader can see whether that one quarter "
                        "is representative of the window behind it.",
    "conversion funnel": "A national weekly rate published by the Open Finance "
                         "dashboard: journeys completed over journeys started. It "
                         "is one country-wide numerator over one country-wide "
                         "denominator, so it is nobody's own rate, and the funnel "
                         "IS the phase — consents is the transactional-data "
                         "journey, payment the payment-initiation one.",
    "consent funnel variant": "Two different objects that must never be pooled or "
                              "averaged. The receiver variant divides a receiver's "
                              "own consents by its own intents; the transmitter "
                              "variant divides consents granted at a transmitter by "
                              "intents initiated by ALL receivers at it, so its "
                              "denominator is network-aggregated.",
    "ITP": "Iniciador de transação de pagamento, the payment initiator. In payment "
           "initiation the ITP is the RECEIVER of the edge: it asks, and the "
           "account-holding institution executes. This is the reverse of "
           "transactional data, where the receiver is the one pulling customer "
           "data.",
    "detentora de conta": "The account-holding institution in a payment "
                          "initiation. It is the TRANSMITTER of the edge, because "
                          "it is the side that acts on the account and answers the "
                          "call. It is not the side that receives money.",
    "polling": "Repeated read-only calls against a resource that already exists — "
               "the status of a payment under way, or a consent record. Polling is "
               "counted in the same units as a substantive call, so it inflates "
               "volume relative to the amount of business actually done, and it "
               "does so more in payment initiation than anywhere else on this page.",
}

# Findings-section styling. Chrome only: no rule here sets a data color — those
# arrive from the payload so the same hue always means the same phase.
EXPLORER_TABS_CSS = """
#offind{grid-area:find; margin-top:4px}
#oftabs{display:flex; flex-wrap:wrap; gap:2px; border-bottom:1px solid var(--border-2);
  margin-bottom:14px}
#oftabs button{font:12.5px var(--font); color:var(--ink-2); background:none;
  border:0; border-bottom:2px solid transparent; padding:8px 12px; cursor:pointer}
#oftabs button:hover{color:var(--ink); background:var(--surface)}
#oftabs button[aria-pressed="true"]{color:var(--ink); font-weight:600;
  border-bottom-color:var(--ink)}
.ofintro{font-size:13px; line-height:1.55; color:var(--ink-2); max-width:104ch;
  margin:0 0 14px}
.ofgrid{display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(370px,1fr))}
.ofcard{background:var(--surface); border:1px solid var(--border);
  border-radius:var(--radius); padding:12px 13px 10px; min-width:0}
.ofcardt{font-size:12.5px; font-weight:600; color:var(--ink); margin-bottom:6px}
.ofsvg{display:block; width:100%; height:auto; overflow:visible}
.oflg{display:flex; flex-wrap:wrap; align-items:center; gap:4px 3px; margin-bottom:4px}
.oflgk{display:inline-block; width:14px; height:3px; border-radius:2px; margin-right:4px}
.oflg span{font-size:11.5px; color:var(--ink-2); margin-right:10px}
.oftick{font:10.5px var(--font); fill:var(--ink-3)}
.ofend{font:11px var(--font); fill:var(--ink-2)}
.ofaxt{font:10.5px var(--font); fill:var(--ink-3)}
.ofcatlab{font:11px var(--font); fill:var(--ink-2)}
.ofvallab{font:11px var(--font); fill:var(--ink-2); font-variant-numeric:tabular-nums}
.ofcellv{font:10.5px var(--font); fill:var(--ink-2); font-variant-numeric:tabular-nums}
.ofcellv.on{fill:#fff}
.ofcap{font-size:11.5px; line-height:1.5; color:var(--ink-3); margin:8px 0 0;
  max-width:96ch}
/* A heading INSIDE a tab body. #ofpanel .ofsec is the dossier's and is scoped to
   the dossier, so a tab that reused it would render an unstyled line. */
.ofsech{font-size:12px; text-transform:uppercase; letter-spacing:.06em;
  color:var(--ink-2); font-weight:600; margin:20px 0 7px}
.ofsech:first-child{margin-top:0}
.ofsrc{font:11px var(--mono); color:var(--ink-3); margin:10px 0 18px}
.ofpend{font-size:12.5px; line-height:1.55; color:var(--ink-2);
  background:var(--surface); border:1px dashed var(--border-2);
  border-radius:var(--radius); padding:12px 13px}
.ofempty{font-size:12px; color:var(--ink-3); padding:14px 0}
.oftiles{display:grid; gap:12px; grid-template-columns:repeat(auto-fit,minmax(184px,1fr));
  margin-bottom:16px}
.oftile{background:var(--surface); border:1px solid var(--border);
  border-radius:var(--radius); padding:11px 12px}
.oftl{font-size:11px; text-transform:uppercase; letter-spacing:.05em;
  color:var(--ink-3); font-weight:600; margin-bottom:3px}
/* Proportional figures on a standalone value: tabular-nums makes 121 look loose. */
.oftv{font-size:24px; font-weight:600; color:var(--ink); line-height:1.15}
.oftd{font-size:11.5px; color:var(--ink-3); margin-top:3px; line-height:1.4}
table.ofdt,details.oftv table{border-collapse:collapse; width:100%; margin-top:6px}
table.ofdt th,details.oftv th{font-size:11px; text-transform:uppercase;
  letter-spacing:.04em; color:var(--ink-3); text-align:left; font-weight:600;
  padding:5px 8px; border-bottom:1px solid var(--border-2)}
table.ofdt td,details.oftv td{font-size:12.5px; padding:5px 8px;
  border-bottom:1px solid var(--border)}
table.ofdt td.ofnum,details.oftv td.ofnum{text-align:right;
  font-variant-numeric:tabular-nums}
table.ofdt tbody tr:hover,details.oftv tbody tr:hover{background:var(--surface-2)}
details.oftv{margin-top:9px}
details.oftv summary{font-size:11.5px; color:var(--ink-3); cursor:pointer;
  padding:3px 0}
details.oftv summary:hover{color:var(--ink-2)}
.ofsm{display:flex; flex-wrap:wrap; gap:16px}
/* A square plot must not stretch: its viewBox units are also its type size. */
.ofsvg.ofsq{max-width:300px; margin:0 auto}
.ofsvg.ofheat{max-width:430px}
.ofsvg.ofwide{max-width:660px}
.ofsmp{flex:1 1 240px; min-width:0}
.ofsmt{font-size:11.5px; color:var(--ink-2); font-weight:600; margin-bottom:2px}
#oftip{position:fixed; z-index:60; display:none; pointer-events:none;
  background:#fff; border:1px solid var(--border-2); border-radius:var(--radius-s);
  box-shadow:var(--shadow); padding:8px 10px; font:12.5px var(--font);
  max-width:280px}
#oftip .oftipt{font-size:11px; text-transform:uppercase; letter-spacing:.05em;
  color:var(--ink-3); font-weight:600; margin-bottom:5px}
#oftip .oftipr{display:flex; align-items:baseline; gap:6px; margin:2px 0}
#oftip .oftipk{display:inline-block; width:12px; height:3px; border-radius:2px;
  flex:0 0 12px}
#oftip .oftipr b{font-weight:600; color:var(--ink);
  font-variant-numeric:tabular-nums}
#oftip .oftipr span{color:var(--ink-2); font-size:11.5px}
"""

# The findings layer: a small SVG chart kit and the tab router. No charting library
# is loaded — vis-network is the only dependency this page has, and it stays that
# way. Every chart follows the same rules: 2px lines, solid hairline gridlines one
# step off the surface, markers with a surface ring, a legend whenever there are two
# series, direct end labels, a crosshair that snaps to the nearest x and shows ONE
# tooltip listing every series, and a `<details>` table underneath so no value is
# reachable only by hovering. Series names arrive from stored panels and are written
# with textContent, never innerHTML.
EXPLORER_TABS_JS = r"""
var OFTAB = "overview";
var OFSVG = "http://www.w3.org/2000/svg";
var INK = "#1b1b20", INK2 = "#55555e", INK3 = "#8b8b94";
var GRID = "#ececef", SURF = "#ffffff";

function ofEl(tag, attrs, parent){
  var e = document.createElementNS(OFSVG, tag);
  if (attrs) for (var k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function ofDiv(cls, parent, text){
  var d = document.createElement("div");
  if (cls) d.className = cls;
  if (text !== undefined) d.textContent = text;
  if (parent) parent.appendChild(d);
  return d;
}
function ofNiceTicks(lo, hi, n){
  if (!isFinite(lo) || !isFinite(hi)) return [0, 1];
  if (lo === hi){ lo = lo - 1; hi = hi + 1; }
  var raw = (hi - lo) / (n || 4);
  var mag = Math.pow(10, Math.floor(Math.log10(Math.abs(raw) || 1)));
  var norm = raw / mag, step;
  if (norm <= 1) step = mag; else if (norm <= 2) step = 2*mag;
  else if (norm <= 2.5) step = 2.5*mag; else if (norm <= 5) step = 5*mag;
  else step = 10*mag;
  var out = [], t = Math.ceil(lo/step)*step;
  for (; t <= hi + step*1e-9; t += step) out.push(Math.abs(t) < 1e-12 ? 0 : t);
  return out.length >= 2 ? out : [lo, hi];
}
function ofTickFmt(v, nd){
  if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString();
  return Number(v).toFixed(nd === undefined ? 2 : nd);
}

/* ------------------------------------------------------------------ tooltip -- */
var OFTIP = null;
function ofTipEl(){
  if (!OFTIP){
    OFTIP = document.createElement("div");
    OFTIP.id = "oftip";
    document.body.appendChild(OFTIP);
  }
  return OFTIP;
}
function ofTipShow(x, y, title, rows){
  var t = ofTipEl();
  while (t.firstChild) t.removeChild(t.firstChild);
  ofDiv("oftipt", t, title);
  for (var i = 0; i < rows.length; i++){
    var r = document.createElement("div"); r.className = "oftipr";
    var key = document.createElement("i");
    key.className = "oftipk"; key.style.background = rows[i][2] || INK3;
    var val = document.createElement("b"); val.textContent = rows[i][1];
    var nm = document.createElement("span"); nm.textContent = rows[i][0];
    r.appendChild(key); r.appendChild(val); r.appendChild(nm);
    t.appendChild(r);
  }
  t.style.display = "block";
  var w = t.offsetWidth, h = t.offsetHeight;
  t.style.left = Math.min(window.innerWidth - w - 10, x + 14) + "px";
  t.style.top  = Math.max(8, y - h - 12) + "px";
}
function ofTipHide(){ if (OFTIP) OFTIP.style.display = "none"; }

/* --------------------------------------------------------------- table view -- */
function ofTableView(parent, head, rows, caption){
  var d = document.createElement("details"); d.className = "oftv";
  var s = document.createElement("summary"); s.textContent = "Table view";
  d.appendChild(s);
  var t = document.createElement("table");
  var thead = document.createElement("thead"), tr = document.createElement("tr");
  for (var i = 0; i < head.length; i++){
    var th = document.createElement("th"); th.textContent = head[i]; tr.appendChild(th);
  }
  thead.appendChild(tr); t.appendChild(thead);
  var tb = document.createElement("tbody");
  for (var r = 0; r < rows.length; r++){
    var trr = document.createElement("tr");
    for (var c = 0; c < rows[r].length; c++){
      var td = document.createElement("td");
      var v = rows[r][c];
      td.textContent = (v === null || v === undefined) ? "—" : String(v);
      if (c > 0) td.className = "ofnum";
      trr.appendChild(td);
    }
    tb.appendChild(trr);
  }
  t.appendChild(tb); d.appendChild(t);
  if (caption){ var cp = document.createElement("p"); cp.className = "ofcap";
                cp.textContent = caption; d.appendChild(cp); }
  parent.appendChild(d);
  return d;
}

/* -------------------------------------------------------------------- line --- */
function ofLine(parent, cfg){
  // cfg: {title, x:[labels], series:[{k,name,color,y:[]}], nd, note,
  //       band:{y:[[lo,hi]...], color, name}, xname}
  // `band` is an optional uncertainty ribbon drawn BEHIND the lines — used by the
  // removal curves for the random benchmark's ±1 sd. `xname` names the x column in
  // the table view; it defaults to "quarter" because every other caller is a
  // quarterly series.
  var card = ofDiv("ofcard", parent);
  ofDiv("ofcardt", card, cfg.title);
  var live = cfg.series.filter(function(s){
    return s.y.some(function(v){ return v !== null && isFinite(v); }); });
  if (!live.length){ ofDiv("ofempty", card, "No data in this panel"); return card; }
  if (live.length >= 2){
    var lg = ofDiv("oflg", card);
    live.forEach(function(s){
      var i = document.createElement("i"); i.className = "oflgk";
      i.style.background = s.color;
      var sp = document.createElement("span"); sp.textContent = s.name;
      lg.appendChild(i); lg.appendChild(sp);
    });
  }
  var W = 660, H = 208, m = {t:10, r:16, b:30, l:46};
  var pw = W - m.l - m.r, ph = H - m.t - m.b;
  var svg = ofEl("svg", {viewBox:"0 0 " + W + " " + H, class:"ofsvg",
                         preserveAspectRatio:"xMidYMid meet"}, card);
  var vals = [];
  live.forEach(function(s){ s.y.forEach(function(v){
    if (v !== null && isFinite(v)) vals.push(v); }); });
  var band = (cfg.band && cfg.band.y) ? cfg.band : null;
  if (band) band.y.forEach(function(p){
    if (!p) return;
    if (p[0] !== null && isFinite(p[0])) vals.push(p[0]);
    if (p[1] !== null && isFinite(p[1])) vals.push(p[1]); });
  var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
  if (lo > 0 && lo / hi > 0.4) lo = 0;              // include zero when it is near
  var ticks = ofNiceTicks(lo, hi, 4);
  var ylo = Math.min(lo, ticks[0]), yhi = Math.max(hi, ticks[ticks.length-1]);
  var X = function(i){ return m.l + (cfg.x.length < 2 ? pw/2
                       : pw * i / (cfg.x.length - 1)); };
  var Y = function(v){ return m.t + ph - ph * (v - ylo) / ((yhi - ylo) || 1); };
  ticks.forEach(function(tv){
    ofEl("line", {x1:m.l, x2:m.l+pw, y1:Y(tv), y2:Y(tv), stroke:GRID,
                  "stroke-width":1}, svg);
    var tx = ofEl("text", {x:m.l-7, y:Y(tv)+3.5, "text-anchor":"end",
                           class:"oftick"}, svg);
    tx.textContent = ofTickFmt(tv, cfg.nd);
  });
  var every = Math.max(1, Math.ceil(cfg.x.length / 7));
  cfg.x.forEach(function(lab, i){
    if (i % every && i !== cfg.x.length - 1) return;
    var tx = ofEl("text", {x:X(i), y:H-10, "text-anchor":"middle", class:"oftick"}, svg);
    tx.textContent = lab;
  });
  if (band){
    // One closed path: the upper edge left-to-right, the lower edge back. Drawn
    // before the lines so a curve inside the ribbon stays readable.
    var up = [], dn = [];
    band.y.forEach(function(p, i){
      if (!p || p[0] === null || p[1] === null || !isFinite(p[0]) || !isFinite(p[1]))
        return;
      up.push([X(i), Y(p[1])]); dn.push([X(i), Y(p[0])]);
    });
    if (up.length > 1){
      var seg = up.concat(dn.reverse()).map(function(p, i){
        return (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1); }).join(" ");
      ofEl("path", {d:seg + " Z", fill:band.color || INK3, "fill-opacity":0.18,
                    stroke:"none"}, svg);
    }
  }
  live.forEach(function(s){
    var pts = [];
    s.y.forEach(function(v, i){
      if (v !== null && isFinite(v)) pts.push([X(i), Y(v)]); });
    if (!pts.length) return;
    var dstr = pts.map(function(p, i){
      return (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1); }).join(" ");
    ofEl("path", {d:dstr, fill:"none", stroke:s.color, "stroke-width":2,
                  "stroke-linejoin":"round", "stroke-linecap":"round"}, svg);
    var last = pts[pts.length-1];
    ofEl("circle", {cx:last[0], cy:last[1], r:4.5, fill:s.color,
                    stroke:SURF, "stroke-width":2}, svg);
  });
  // Crosshair: the reader aims at a quarter, never at a 2px line, and one tooltip
  // reports every series at that x.
  var cross = ofEl("line", {x1:0, x2:0, y1:m.t, y2:m.t+ph, stroke:INK3,
                            "stroke-width":1, opacity:0, "pointer-events":"none"}, svg);
  var hit = ofEl("rect", {x:m.l, y:m.t, width:pw, height:ph, fill:"transparent"}, svg);
  hit.addEventListener("pointermove", function(ev){
    var box = svg.getBoundingClientRect();
    var px = (ev.clientX - box.left) / box.width * W;
    var i = Math.round((px - m.l) / (pw / Math.max(1, cfg.x.length - 1)));
    i = Math.max(0, Math.min(cfg.x.length - 1, i));
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i));
    cross.setAttribute("opacity", 0.5);
    var rows = live.map(function(s){
      var v = s.y[i];
      return [s.name, (v === null || !isFinite(v)) ? "—" : ofTickFmt(v, cfg.nd), s.color];
    });
    ofTipShow(ev.clientX, ev.clientY, cfg.x[i], rows);
  });
  hit.addEventListener("pointerleave", function(){
    cross.setAttribute("opacity", 0); ofTipHide(); });
  if (cfg.note) ofDiv("ofcap", card, cfg.note);
  ofTableView(card, [cfg.xname || "Quarter"].concat(live.map(function(s){ return s.name; })),
              cfg.x.map(function(lab, i){
                return [lab].concat(live.map(function(s){
                  var v = s.y[i];
                  return (v === null || !isFinite(v)) ? null : ofTickFmt(v, cfg.nd); }));
              }));
  return card;
}

/* -------------------------------------------------------------------- bars --- */
function ofBars(parent, cfg){
  // cfg: {title, rows:[[label, value, extraLabel]], fmt, color, note}
  var card = ofDiv("ofcard", parent);
  ofDiv("ofcardt", card, cfg.title);
  if (!cfg.rows.length){ ofDiv("ofempty", card, "No data in this panel"); return card; }
  var W = 660, rowH = 26, m = {t:6, r:130, b:6, l:158};
  var H = m.t + m.b + rowH * cfg.rows.length;
  var pw = W - m.l - m.r;
  var svg = ofEl("svg", {viewBox:"0 0 " + W + " " + H, class:"ofsvg ofwide",
                         preserveAspectRatio:"xMidYMid meet"}, card);
  var hi = Math.max.apply(null, cfg.rows.map(function(r){ return r[1] || 0; }));
  cfg.rows.forEach(function(r, i){
    var y = m.t + i * rowH;
    var w = Math.max(1, pw * (r[1] || 0) / (hi || 1));
    var lb = ofEl("text", {x:m.l-9, y:y+rowH/2+3.5, "text-anchor":"end",
                           class:"ofcatlab"}, svg);
    lb.textContent = r[0];
    // 4px rounded data-end, square at the baseline; 2px of the 26px band is air.
    var h = Math.min(18, rowH - 8);
    ofEl("path", {d:"M" + m.l + " " + (y + (rowH-h)/2) +
                     " h" + Math.max(0, w-4) + " a4 4 0 0 1 4 4 v" + (h-8) +
                     " a4 4 0 0 1 -4 4 h-" + Math.max(0, w-4) + " z",
                  fill:cfg.color || SERIES_TD, class:"ofbar"}, svg);
    var vt = ofEl("text", {x:m.l+w+8, y:y+rowH/2+3.5, class:"ofvallab"}, svg);
    vt.textContent = cfg.fmt ? cfg.fmt(r[1]) : String(r[1]);
    var hitr = ofEl("rect", {x:0, y:y, width:W, height:rowH, fill:"transparent"}, svg);
    hitr.addEventListener("pointermove", function(ev){
      ofTipShow(ev.clientX, ev.clientY, r[0],
        [[cfg.valueName || "Value", cfg.fmt ? cfg.fmt(r[1]) : String(r[1]),
          cfg.color || SERIES_TD]].concat(r[2] ? [[r[2][0], r[2][1], INK3]] : []));
    });
    hitr.addEventListener("pointerleave", ofTipHide);
  });
  if (cfg.note) ofDiv("ofcap", card, cfg.note);
  ofTableView(card, [cfg.catName || "Category", cfg.valueName || "Value"],
              cfg.rows.map(function(r){
                return [r[0], cfg.fmt ? cfg.fmt(r[1]) : r[1]]; }));
  return card;
}

/* -------------------------------------------------------------------- heat --- */
function ofHeat(parent, cfg){
  // cfg: {title, keys, grid, note}
  var card = ofDiv("ofcard", parent);
  ofDiv("ofcardt", card, cfg.title);
  var n = cfg.keys.length;
  if (!n){ ofDiv("ofempty", card, "No data in this panel"); return card; }
  var cell = 46, m = {t:8, l:132, r:8, b:74};
  var W = m.l + cell*n + m.r, H = m.t + cell*n + m.b;
  var svg = ofEl("svg", {viewBox:"0 0 " + W + " " + H, class:"ofsvg ofheat",
                         preserveAspectRatio:"xMidYMid meet"}, card);
  for (var i = 0; i < n; i++){
    var rl = ofEl("text", {x:m.l-8, y:m.t+i*cell+cell/2+3.5, "text-anchor":"end",
                           class:"ofcatlab"}, svg);
    rl.textContent = cfg.keys[i];
    var cl = ofEl("text", {x:m.l+i*cell+cell/2, y:m.t+cell*n+16,
                           "text-anchor":"end", class:"ofcatlab",
                           transform:"rotate(-40 " + (m.l+i*cell+cell/2) + " " +
                                     (m.t+cell*n+16) + ")"}, svg);
    cl.textContent = cfg.keys[i];
  }
  for (var r = 0; r < n; r++){
    for (var c = 0; c < n; c++){
      var v = cfg.grid[r][c];
      var t = (v === null || !isFinite(v)) ? 0 : Math.max(0, Math.min(1, v));
      // Sequential: one hue, light to dark. 2px surface gap does the separating.
      var col = (v === null) ? "#f4f4f6"
        : "rgb(" + Math.round(240 - 200*t) + "," + Math.round(244 - 130*t) + "," +
          Math.round(248 - 70*t) + ")";
      ofEl("rect", {x:m.l+c*cell+1, y:m.t+r*cell+1, width:cell-2, height:cell-2,
                    rx:3, fill:col}, svg);
      if (v !== null && isFinite(v)){
        var tv = ofEl("text", {x:m.l+c*cell+cell/2, y:m.t+r*cell+cell/2+3.5,
                               "text-anchor":"middle",
                               class: t > 0.55 ? "ofcellv on" : "ofcellv"}, svg);
        tv.textContent = v.toFixed(2);
      }
      (function(rr, cc, vv){
        var hitc = ofEl("rect", {x:m.l+cc*cell, y:m.t+rr*cell, width:cell,
                                 height:cell, fill:"transparent"}, svg);
        hitc.addEventListener("pointermove", function(ev){
          ofTipShow(ev.clientX, ev.clientY, cfg.keys[rr] + " ↔ " + cfg.keys[cc],
            [["Shared edges (Jaccard)",
              (vv === null || !isFinite(vv)) ? "—" : vv.toFixed(3), "#0072B2"]]);
        });
        hitc.addEventListener("pointerleave", ofTipHide);
      })(r, c, v);
    }
  }
  if (cfg.note) ofDiv("ofcap", card, cfg.note);
  var head = [""].concat(cfg.keys);
  ofTableView(card, head, cfg.keys.map(function(k, r){
    return [k].concat(cfg.grid[r].map(function(v){
      return (v === null || !isFinite(v)) ? null : v.toFixed(3); })); }));
  return card;
}

/* ------------------------------------------------------------------ scatter -- */
function ofScatter(parent, cfg){
  // cfg: {title, panels:[{name, pts:[[x,y,label]]}], xlab, ylab, note}
  var card = ofDiv("ofcard", parent);
  ofDiv("ofcardt", card, cfg.title);
  var wrap = ofDiv("ofsm", card);
  cfg.panels.forEach(function(pn){
    var sub = ofDiv("ofsmp", wrap);
    ofDiv("ofsmt", sub, pn.name);
    var S = 262, m = {t:10, r:12, b:34, l:44};
    var pw = S - m.l - m.r, ph = S - m.t - m.b;
    var svg = ofEl("svg", {viewBox:"0 0 " + S + " " + S, class:"ofsvg ofsq",
                           preserveAspectRatio:"xMidYMid meet"}, sub);
    var all = [];
    pn.pts.forEach(function(p){ all.push(p[0]); all.push(p[1]); });
    var hi = Math.max.apply(null, all) * 1.06 || 1;
    var X = function(v){ return m.l + pw * v / hi; };
    var Y = function(v){ return m.t + ph - ph * v / hi; };
    ofNiceTicks(0, hi, 4).forEach(function(tv){
      ofEl("line", {x1:m.l, x2:m.l+pw, y1:Y(tv), y2:Y(tv), stroke:GRID,
                    "stroke-width":1}, svg);
      var tx = ofEl("text", {x:m.l-6, y:Y(tv)+3.5, "text-anchor":"end",
                             class:"oftick"}, svg);
      tx.textContent = ofTickFmt(tv, 0);
      var tx2 = ofEl("text", {x:X(tv), y:S-19, "text-anchor":"middle",
                              class:"oftick"}, svg);
      tx2.textContent = ofTickFmt(tv, 0);
    });
    // 45-degree reference: where the observables would be exactly right.
    ofEl("line", {x1:X(0), y1:Y(0), x2:X(hi), y2:Y(hi), stroke:INK3,
                  "stroke-width":1}, svg);
    pn.pts.forEach(function(p){
      ofEl("circle", {cx:X(p[0]), cy:Y(p[1]), r:4.5, fill:"#0072B2",
                      "fill-opacity":0.75, stroke:SURF, "stroke-width":2}, svg);
      // The hit area is 24px, not the 9px dot: a pinpoint target is unusable.
      var h = ofEl("circle", {cx:X(p[0]), cy:Y(p[1]), r:12, fill:"transparent"}, svg);
      h.addEventListener("pointermove", function(ev){
        ofTipShow(ev.clientX, ev.clientY, p[2],
          [["Actual", String(p[0]), "#0072B2"],
           ["Expected", Number(p[1]).toFixed(1), INK3]]);
      });
      h.addEventListener("pointerleave", ofTipHide);
    });
    var xl = ofEl("text", {x:m.l+pw/2, y:S-4, "text-anchor":"middle",
                           class:"ofaxt"}, svg);
    xl.textContent = cfg.xlab;
    var yl = ofEl("text", {x:11, y:m.t+ph/2, "text-anchor":"middle",
                           class:"ofaxt",
                           transform:"rotate(-90 11 " + (m.t+ph/2) + ")"}, svg);
    yl.textContent = cfg.ylab || "";
  });
  if (cfg.note) ofDiv("ofcap", card, cfg.note);
  var rows = [];
  cfg.panels.forEach(function(pn){ pn.pts.forEach(function(p){
    rows.push([pn.name, p[2], p[0], Number(p[1]).toFixed(1),
               (p[1]-p[0] >= 0 ? "+" : "") + (p[1]-p[0]).toFixed(1)]); }); });
  ofTableView(card, ["Margin", "Institution", "Actual", "Expected", "Gap"], rows);
  return card;
}

/* ------------------------------------------------------------------- tables -- */
function ofPlainTable(parent, title, head, rows, note){
  var card = ofDiv("ofcard", parent);
  ofDiv("ofcardt", card, title);
  if (!rows.length){ ofDiv("ofempty", card, "No rows"); return card; }
  var t = document.createElement("table"); t.className = "ofdt";
  var thead = document.createElement("thead"), tr = document.createElement("tr");
  head.forEach(function(h){ var th = document.createElement("th");
                            th.textContent = h; tr.appendChild(th); });
  thead.appendChild(tr); t.appendChild(thead);
  var tb = document.createElement("tbody");
  rows.forEach(function(r){
    var trr = document.createElement("tr");
    r.forEach(function(v, c){
      var td = document.createElement("td");
      td.textContent = (v === null || v === undefined) ? "—" : String(v);
      if (c > 0) td.className = "ofnum";
      trr.appendChild(td);
    });
    tb.appendChild(trr);
  });
  t.appendChild(tb); card.appendChild(t);
  if (note) ofDiv("ofcap", card, note);
  return card;
}
"""

# The tab bodies. Each one renders from a single OFDATA block, states the panel it
# came from, and — when that block is absent — says which script produces it instead
# of rendering an empty frame.
EXPLORER_TABS2_JS = r"""
var SERIES_TD = "#0072B2", SERIES_PI = "#E69F00";

function ofSrc(parent, src){
  var d = ofDiv("ofsrc", parent);
  d.textContent = "Source: " + src;
  return d;
}
function ofPending(parent, what, script){
  var d = ofDiv("ofpend", parent);
  d.textContent = what + " is not in this build — run "
    + script + " and rebuild the explorer with net_8_viz.py --only html.";
  return d;
}
function ofSeries(block, key, name){
  var s = [];
  if (block[key] && block[key].td)
    s.push({k:"td", name:"Transactional data", color:SERIES_TD, y:block[key].td});
  if (block[key] && block[key].pi)
    s.push({k:"pi", name:"Payment initiation", color:SERIES_PI, y:block[key].pi});
  return s;
}

/* ----------------------------------------------------------------- overview -- */
function ofTabOverview(host){
  var S = OFDATA.series;
  if (!S){ ofPending(host, "The quarterly structure series",
                     "net_3_structure.py"); return; }
  var intro = ofDiv("ofintro", host);
  intro.textContent = "How the network's shape has moved, quarter by quarter, for "
    + "each phase. Every panel is a count or a share computed on that quarter's "
    + "graph; none of it is an estimate, and nothing here identifies why a series "
    + "moves.";
  var grid = ofDiv("ofgrid", host);
  var want = [["n_nodes", 0], ["n_edges", 0], ["density", 3], ["reciprocity", 3],
              ["hhi_rx", 3], ["hhi_tx", 3], ["cr4_rx", 3], ["cr4_tx", 3],
              ["jaccard_prev", 3], ["core_size", 0], ["modularity", 3], ["nodf", 1]];
  want.forEach(function(w){
    var key = w[0];
    if (!S.series[key]) return;
    ofLine(grid, {title:S.labels[key] || key, x:S.q,
                  series:ofSeries(S.series, key), nd:w[1]});
  });
  // The dashboard's own conversion funnels, keyed by phase because the funnel IS
  // the phase. One caption above the row rather than the same three caveats
  // repeated under four cards — the Eras tab's precedent.
  var F = OFDATA.funnels;
  if (F && F.panels && F.panels.length){
    ofDiv("ofsech", host, "The dashboard's conversion funnels");
    ofDiv("ofcap", host, F.caption);
    var fgrid = ofDiv("ofgrid", host);
    F.panels.forEach(function(p){
      ofLine(fgrid, {title:p.title, x:p.x, series:ofSeries(p, "series"), nd:3,
                     band:p.band ? {y:p.band,
                                    color:p.key === "td" ? SERIES_TD : SERIES_PI}
                                 : null,
                     note:p.note});
    });
  }
  ofSrc(host, S.src + (F ? ", " + F.src : ""));
}

/* ----------------------------------------------------------------- position -- */
function ofTabPosition(host){
  var P = OFDATA.sec9;
  if (!P){ ofPending(host, "The structural-position snapshot",
                     "net_2_build.py and net_3_structure.py"); return; }
  var intro = ofDiv("ofintro", host);
  intro.textContent = P.note;
  var tiles = ofDiv("oftiles", host);
  P.tiles.forEach(function(t){
    var c = ofDiv("oftile", tiles);
    ofDiv("oftl", c, t[0]);
    ofDiv("oftv", c, t[1]);
    if (t[2]) ofDiv("oftd", c, t[2]);
  });
  if (P.blocs && P.blocs.length)
    ofPlainTable(host, "Supply against consumption, by bloc",
      ["Bloc", "Share of outflow", "Share of inflow", "Out / in"], P.blocs,
      "Shares of adjusted call volume in the drawn window. A bloc that supplies "
      + "more than it consumes has a ratio above one.");
  if (P.top && P.top.length)
    ofPlainTable(host, "Largest institutions by two-sided position",
      ["Institution", "Supplies", "Consumes", "Out / in"], P.top,
      "Percent of the phase's adjusted volume in the drawn window.");
  ofSrc(host, P.src);
}

/* ------------------------------------------------------------ concentration -- */
function ofTabConcentration(host){
  var C = OFDATA.central, K = OFDATA.choke, S = OFDATA.series;
  var intro = ofDiv("ofintro", host);
  intro.textContent = "Who matters, and who depends on whom. Importance scores are "
    + "PageRank and HITS on the monthly graph, and they come in pairs: edges run "
    + "transmitter → receiver, so receiving PageRank and the authority score both "
    + "describe the pulling side, while transmitting PageRank and the hub score "
    + "both describe the serving side. Betweenness sits at the bottom of this tab "
    + "and stays collapsed: the report licenses it as potential brokerage only, so "
    + "it is there to look up rather than presented as a ranking to act on. All of "
    + "these measure position in a PULL network, not "
    + "brokerage: a call is answered by the institution holding the data.";
  if (S && S.series && S.series.hhi_rx){
    var g = ofDiv("ofgrid", host);
    ["hhi_rx", "cr4_rx", "hhi_tx", "cr4_tx"].forEach(function(k){
      if (S.series[k]) ofLine(g, {title:S.labels[k] || k, x:S.q,
                                  series:ofSeries(S.series, k), nd:3});
    });
  }
  if (C && C.tables){
    var lab = {td:"transactional data", pi:"payment initiation"};
    ["td", "pi"].forEach(function(ph){
      var blocks = C.tables[ph];
      if (!blocks) return;
      for (var col in blocks){
        ofPlainTable(host, blocks[col].label + " — " + lab[ph] + ", " + C.month,
                     ["Institution", "Score"], blocks[col].rows,
                     blocks[col].note || null);
      }
    });
    ofSrc(host, C.src);
  } else {
    ofPending(host, "Node-level importance scores", "net_3_structure.py");
  }
  // Betweenness is carried but never presented as a ranking a reader should act
  // on: it stays collapsed, sits last, and the caveat is above the numbers rather
  // than under them. Section 13 licenses it as potential brokerage only, because an
  // API call is not relayed onward the way a payment or a packet is.
  var B = OFDATA.betw;
  if (B && B.tables){
    var card = ofDiv("ofcard", host);
    ofDiv("ofcardt", card, "Betweenness — potential brokerage only");
    ofDiv("ofcap", card,
      "A high score means an institution sits on many shortest paths in the drawn "
      + "graph. It does NOT mean data passed through it: an Open Finance call is "
      + "answered by the institution holding the data, not relayed onward, so "
      + "betweenness here is a statement about the topology and not about "
      + "intermediation. The report declines to headline it and so does this panel — "
      + "it is collapsed for that reason, not to save space.");
    var det = document.createElement("details"); det.className = "oftv";
    var sm = document.createElement("summary");
    sm.textContent = "Show betweenness rankings (" + B.quarter + ")";
    det.appendChild(sm);
    var lab2 = {td:"transactional data", pi:"payment initiation"};
    ["td", "pi"].forEach(function(ph){
      if (!B.tables[ph] || !B.tables[ph].length) return;
      var h4 = document.createElement("div"); h4.className = "ofsmt";
      h4.textContent = lab2[ph]; det.appendChild(h4);
      var t = document.createElement("table"); t.className = "ofdt";
      var th = document.createElement("thead"), tr = document.createElement("tr");
      ["Institution", "Betweenness"].forEach(function(x){
        var c = document.createElement("th"); c.textContent = x; tr.appendChild(c); });
      th.appendChild(tr); t.appendChild(th);
      var tb = document.createElement("tbody");
      B.tables[ph].forEach(function(r){
        var trr = document.createElement("tr");
        var a = document.createElement("td"); a.textContent = r[0];
        var b2 = document.createElement("td"); b2.className = "ofnum";
        b2.textContent = Number(r[1]).toFixed(4);
        trr.appendChild(a); trr.appendChild(b2); tb.appendChild(trr);
      });
      t.appendChild(tb); det.appendChild(t);
    });
    card.appendChild(det);
    ofSrc(host, B.src);
  }
  if (K){
    ofPlainTable(host, "Choke edges, " + K.quarter,
      ["Transmitter", "Receiver", "Phase", "Share of receiver inflow", "Adj calls"],
      K.rows.map(function(r){
        return [r[0], r[1], r[2], (r[3]*100).toFixed(1) + "%",
                Number(r[4]).toLocaleString()]; }),
      "A receiver drawing more than half its inflow from one transmitter, in the "
      + "latest quarter and across all information types. It is not comparable "
      + "with the per-layer dependence in section 8, which slices the same volume "
      + "finer. Toggle “Choke edges” in the toolbar to see these on the canvas.");
    ofSrc(host, K.src);
  }
}

/* ------------------------------------------------------------ node removal -- */
/* Shares here run from a whole network to almost nothing, so they are shown as
   percentages rather than through ofFmtP — that formatter's "<0.001" is a
   p-value convention and these are not p-values. */
function ofPct(v){
  if (v === null || v === undefined || !isFinite(v)) return "—";
  return (v * 100).toFixed(1) + "%";
}
function ofTabRemoval(host){
  var R = OFDATA.removal;
  if (!R){ ofPending(host, "The node-removal curves", "net_3_structure.py"); return; }
  // Caveat FIRST, twice over: the natural reading of an attack curve is a cascade,
  // and this network cannot produce one. Same house rule as betweenness.
  ofDiv("ofintro", host, R.caveat);
  ofDiv("ofintro", host, R.two_sided);
  var lab = {td:"transactional data", pi:"payment initiation"};
  var strats = [];
  for (var s in R.labels) strats.push(s);      // insertion order = display order
  var metrics = [
    ["volume_share", "Volume still served as institutions are removed", 2,
     "Share of the quarter's adjusted volume still carried by surviving pairs "
     + "after k whole-node deletions. The gray ribbon is ±1 sd across the 100 "
     + "random draws, clipped at 1 because a share cannot exceed it: a colored "
     + "line far below the ribbon means removal ORDER matters, which is the "
     + "concentration result. Nothing reroutes into the gap."],
    ["gwcc_share", "Largest weak component as institutions are removed", 2,
     "Share of the surviving nodes still in one weakly connected component. "
     + "Connectivity outlives volume by a wide margin here — the graph stays "
     + "joined up long after the traffic on it has gone — because volume is "
     + "concentrated on a few pairs and adjacency is not."]
  ];
  ["td", "pi"].forEach(function(ph){
    var C = R.curves[ph];
    if (!C) return;
    metrics.forEach(function(m){
      var series = [];
      strats.forEach(function(st){
        if (C[m[0]] && C[m[0]][st])
          series.push({k:st, name:R.labels[st], color:R.colors[st], y:C[m[0]][st]});
      });
      if (!series.length) return;
      var band = (R.band[ph] && R.band[ph][m[0]])
        ? {y:R.band[ph][m[0]], color:R.colors.random} : null;
      ofLine(host, {title:m[1] + " — " + lab[ph] + ", " + R.quarter, x:R.k,
                    series:series, nd:m[2], xname:"k removed", band:band,
                    note:m[3]});
    });
    var sp = R.split[ph];
    if (sp)
      ofPlainTable(host, "What the first deletion costs — " + lab[ph] + ", " + R.quarter,
        ["Institution", "It transmits", "It pulls", "Total at risk"],
        [[sp.name, ofPct(sp.out), ofPct(sp["in"]), ofPct(sp.tot)]],
        "The two halves of a single whole-node deletion, computed from the same "
        + "edge panel. They add to the headline figure, which is why that figure "
        + "must not be quoted as a supply share.");
    if (R.removed[ph] && R.removed[ph].length)
      ofPlainTable(host, R.order_title + " — " + lab[ph] + ", " + R.quarter,
        ["k", "Institution", "Cumulative volume at risk", "Volume still served",
         "Receivers below half their inflow", "Share of receivers"],
        R.removed[ph].map(function(r){
          return [r[0], r[1], ofPct(r[2]), ofPct(r[3]), r[4], ofPct(r[5])]; }),
        "The ranking is computed ONCE on the intact graph and then applied "
        + "cumulatively, so only the first row is a single-institution number; "
        + "every later row is what that institution adds given everything above "
        + "it. The last two columns count surviving receivers whose remaining "
        + "inflow has fallen under half of what it was intact.");
    if (R.summary[ph] && R.summary[ph].length)
      ofPlainTable(host, "Removal summary — " + lab[ph] + ", " + R.quarter,
        ["Strategy", "At risk, top 1", "At risk, top 3", "At risk, top 5",
         "k to halve volume", "Mean component share", "Receivers below half, k=3"],
        R.summary[ph].map(function(r){
          return [r[0], ofPct(r[1]), ofPct(r[2]), ofPct(r[3]),
                  r[4] === null ? "Not within k≤30" : r[4], Number(r[5]).toFixed(3),
                  r[6]]; }),
        "The first three columns are volume at risk — two-sided, see above. "
        + "“k to halve volume” is the first k at which less than half the volume "
        + "is still served. The component column is the mean weak-component share "
        + "over the whole curve, so a higher number means the graph held together.");
  });
  ofSrc(host, R.src);
}

/* ------------------------------------------------------------------- layers -- */
function ofTabLayers(host){
  var L = OFDATA.layers;
  if (!L){ ofPending(host, "The information-type layers", "net_4_layers.py"); return; }
  var intro = ofDiv("ofintro", host);
  intro.textContent = "What kind of data moves, and whether the types travel over "
    + "the same relationships. Volume shares are of the phase's adjusted calls; "
    + "consent and identity polling inflate call counts relative to the amount of "
    + "customer data actually described, so participation and intensity are "
    + "different things here.";
  var lab = {td:"transactional data", pi:"payment initiation"};
  ["td", "pi"].forEach(function(ph){
    if (L.bars && L.bars[ph])
      ofBars(host, {title:"Volume share by information type — " + lab[ph],
                    rows:L.bars[ph].map(function(r){
                      return [r[0], r[1], ["transmitters", String(r[2])]]; }),
                    fmt:function(v){ return (v*100).toFixed(1) + "%"; },
                    color:ph === "td" ? SERIES_TD : SERIES_PI,
                    catName:"Information type", valueName:"Volume share"});
    if (L.overlap && L.overlap[ph])
      ofHeat(host, {title:"Edge-set overlap between types — " + lab[ph],
                    keys:L.overlap[ph].keys, grid:L.overlap[ph].grid,
                    note:"Jaccard overlap of the edge sets: 1.00 means the two "
                       + "types travel over exactly the same pairs."});
  });
  ofSrc(host, L.src);
}

/* ----------------------------------------------------------------- ladders --- */
function ofCol(block, name){ return block.cols.indexOf(name); }
function ofGet(block, row, name){
  var i = ofCol(block, name);
  return i < 0 ? null : row[i];
}
function ofFmtP(v){
  if (v === null || v === undefined || !isFinite(v)) return "—";
  return v < 0.001 ? "<0.001" : Number(v).toFixed(3);
}
function ofFmtB(v, k){
  if (v === null || v === undefined || !isFinite(v)) return "—";
  return ((v*(k||1) >= 0) ? "+" : "") + Number(v*(k||1)).toFixed(3);
}
function ofLadder(host, block, spec, sample, title, terms, labels, scale, note){
  var rows = [];
  for (var i = 0; i < block.rows.length; i++){
    var r = block.rows[i];
    if (String(ofGet(block, r, "spec")) !== spec) continue;
    if (String(ofGet(block, r, "sample")) !== sample) continue;
    var term = String(ofGet(block, r, "term"));
    if (terms && terms.indexOf(term) < 0) continue;
    var se = ofGet(block, r, "se");
    var seTx = ofGet(block, r, "se_tx"), seRx = ofGet(block, r, "se_rx");
    var one = [seTx, seRx].filter(function(v){ return v !== null && isFinite(v); });
    rows.push([
      (labels && labels[term]) || term,
      ofFmtB(ofGet(block, r, "beta"), scale),
      (se === null || !isFinite(se)) ? "—" : Number(se*(scale||1)).toFixed(3),
      one.length ? Number(Math.max.apply(null, one)*(scale||1)).toFixed(3) : "—",
      ofFmtP(ofGet(block, r, "pvalue")),
      ofFmtP(ofGet(block, r, "p_boot")),
      (function(){ var n = ofGet(block, r, "n_ones");
                   return (n === null || !isFinite(n)) ? "—"
                     : Number(n).toLocaleString(); })()
    ]);
  }
  if (!rows.length) return null;
  return ofPlainTable(host, title,
    ["Covariate", "b", "SE (2-way)", "SE (1-way)", "p", "p (wild boot)", "Support"],
    rows, note);
}

function ofTabGravity(host){
  var G = OFDATA.gravity;
  if (!G){ ofPending(host, "The dyadic gravity results", "net_7_gravity.py"); return; }
  var intro = ofDiv("ofintro", host);
  intro.textContent = G.intro;
  G.ladders.forEach(function(L){
    ofLadder(host, G, L[0], L[1], L[2], G.terms, G.labels, 1, L[3]);
  });
  if (G.nodefit && G.nodefit.length){
    var byRole = {transmitter:[], receiver:[]};
    G.nodefit.forEach(function(r){
      if (byRole[r[1]]) byRole[r[1]].push([r[2], r[3], r[0]]); });
    var panels = [];
    if (byRole.transmitter.length)
      panels.push({name:"Out-degree (transmitters)", pts:byRole.transmitter});
    if (byRole.receiver.length)
      panels.push({name:"In-degree (receivers)", pts:byRole.receiver});
    if (panels.length)
      ofScatter(host, {title:"How far the observable attributes get",
        panels:panels, xlab:"Actual partners", ylab:"Expected by the model",
        note:"Each point is an institution: actual partner count against the count "
           + "the covariates-only model expects. The diagonal is where the model "
           + "would be exactly right. The fixed-effects specifications reproduce "
           + "these margins exactly by construction, which is why the "
           + "poorly-fitting model is the informative one. This grades the model, "
           + "not the institution."});
  }
  ofSrc(host, G.src);
}

function ofTabOutcomes(host){
  var O = OFDATA.outcomes;
  if (!O){ ofPending(host, "The deposit and spread regressions",
                     "net_6_outcomes.py"); return; }
  var intro = ofDiv("ofintro", host);
  intro.textContent = O.intro;
  O.ladders.forEach(function(L){
    ofLadder(host, O, L[0], L[1], L[2], null, O.labels, L[4] || 1, L[3]);
  });
  ofSrc(host, O.src);
}

/* ------------------------------------------------------------------- about --- */
function ofTabAbout(host){
  var intro = ofDiv("ofintro", host);
  intro.textContent = "Where every number on this page comes from. Each block is "
    + "read from a stored panel at build time; nothing is typed into the page by "
    + "hand, and nothing is computed in the browser.";
  var rows = [];
  var P = OFDATA.provenance || {};
  for (var k in P) rows.push([k, P[k][0], P[k][1]]);
  ofPlainTable(host, "Provenance", ["Shown here", "Stored panel", "Produced by"],
               rows);
  var g = OFDATA.glossary || {};
  var grows = [];
  for (var t in g) grows.push([t, g[t]]);
  if (grows.length) ofPlainTable(host, "What the terms mean", ["Term", "Definition"],
                                 grows);
  var meta = OFDATA.meta;
  ofPlainTable(host, "This build",
    ["Property", "Value"],
    [["Window", meta.window], ["Disparity alpha", String(meta.alpha)],
     ["Institutions drawn", String(meta.n_nodes)],
     ["Backbone edges", String(meta.n_edges)], ["Built", meta.built]]);
}

/* --------------------------------------------------------------------- eras -- */
/* One tab, two calendar windows, everything the stored panels can answer twice.
   The canvas, OFSTATE and the other tabs are untouched by anything in here: this
   is a reader of OFDATA.eras and nothing else. */
var OFERAPH = {td:"transactional data", pi:"payment initiation"};

function ofEraTables(host, block, stem, note){
  if (!block) return;
  ["td", "pi"].forEach(function(ph){
    var b = block[ph];
    if (!b || !b.rows || !b.rows.length) return;
    ofPlainTable(host, stem + " — " + OFERAPH[ph] + ", " + b.windows.A
                 + " against " + b.windows.B,
      ["Measure", "Era A end, " + b.ends.A, "Era A mean",
       "Era B end, " + b.ends.B, "Era B mean", "Change at the era end"],
      b.rows, note);
  });
}

function ofTabEras(host){
  var E = OFDATA.eras;
  if (!E){ ofPending(host, "The era comparison", "net_3_structure.py"); return; }
  ofDiv("ofintro", host, "Two calendar eras, side by side. Era A is every quarter "
    + "up to and including 2024Q4, and era B is " + E.cut + " onward. The boundary "
    + "is a date and nothing more: no stage of this pipeline marks a policy change "
    + "there, so a difference between the two columns describes two windows and "
    + "does not identify a cause. The two phases do not open together either — "
    + "transactional data starts in 2023Q1 and payment initiation in 2023Q2 — so "
    + "every block below prints the quarters it actually covers for that phase "
    + "rather than a shared label.");
  ofDiv("ofintro", host, "What this tab cannot split. The Gravity §11 and Outcomes "
    + "§10 estimates are fitted once on the whole sample and have no era version, "
    + "so those two tabs are unchanged by anything here. The edge-set overlap "
    + "heatmap in Layers §8 is all-time only, because net_layer_overlap carries no "
    + "grain column to slice. The canvas above still draws the recent window, and "
    + "opening this tab does not change what it shows.");

  if (E.series && E.series.q && E.series.q.length){
    // One caption above the row rather than the same sentence under four cards.
    ofDiv("ofcap", host, "The quarterly path behind the tables below. Everything "
      + "left of " + E.cut + " is era A. A gap at the start of the "
      + "payment-initiation line is the phase not yet existing, not a fall to zero.");
    var grid = ofDiv("ofgrid", host);
    for (var k in E.series.series){
      ofLine(grid, {title:E.series.labels[k] || k, x:E.series.q,
                    series:ofSeries(E.series.series, k), nd:E.series.nd[k]});
    }
  }

  ofEraTables(host, E.structure, "Structure",
    "Counts and shares computed on each quarter's own graph. The era mean sits "
    + "beside the era-end value so a reader can see whether that last quarter is "
    + "representative of the era behind it.");
  ofEraTables(host, E.meso, "Core and periphery",
    "A Borgatti-Everett fit and a Louvain partition, refitted every quarter. Read "
    + "the level rather than the exact membership, and remember that a core "
    + "fitted on a larger graph is not the same set of institutions.");
  ofEraTables(host, E.removal, "Exposure to node removal",
    "Institutions ranked by out-strength on the intact graph and deleted whole, so "
    + "each figure cuts the institution's inbound and outbound edges together and "
    + "is not a supply share. Nothing reroutes into the gap; these are shares that "
    + "would stop being served, never a cascade.");
  ofEraTables(host, E.dependency, "Receivers dependent on one transmitter",
    "A receiver counts when it draws more than half its inflow from a single "
    + "transmitter in that quarter, across all information types. The volume row "
    + "is there because a rising count on shrinking volume is a different story "
    + "from a rising count on rising volume.");

  if (E.top){
    ["td", "pi"].forEach(function(ph){
      var b = E.top[ph];
      if (!b) return;
      for (var c in b.tables){
        var t = b.tables[c];
        ofPlainTable(host, t.label + " — " + OFERAPH[ph] + ", " + b.months.A
                     + " against " + b.months.B,
          ["Rank", "Era A institution", "Score", "Era B institution", "Score"],
          t.rows,
          "The last month of each era, ranked independently, so the two columns "
          + "are two separate top tens rather than one list moving. Scores are "
          + "PageRank on that month's whole graph, not on the drawn backbone.");
      }
    });
  }

  if (E.temporal){
    ["td", "pi"].forEach(function(ph){
      var b = E.temporal[ph];
      if (!b || !b.rows.length) return;
      ofPlainTable(host, "Entry and exit — " + OFERAPH[ph] + ", " + b.windows.A
                   + " against " + b.windows.B,
        ["Count over the era", "Era A, " + b.windows.A, "Era B, " + b.windows.B,
         "Change"], b.rows,
        "First-ever and last-ever appearances, so nothing is counted twice when an "
        + "institution goes quiet and returns. Era A is inflated at its opening "
        + "quarter, " + b.opened + ", where every institution then present counts "
        + "as an arrival because the panel itself starts there; a last-ever "
        + "appearance in the final observed quarter is right-censored and is not "
        + "counted as an exit.");
    });
  }

  if (E.layers){
    ["td", "pi"].forEach(function(ph){
      var b = E.layers[ph];
      if (!b) return;
      var g = ofDiv("ofgrid", host);
      ["A", "B"].forEach(function(e){
        var rows = b.bars[e] || [];
        if (!rows.length) return;
        ofBars(g, {title:"Information-type mix, era " + e + " — " + OFERAPH[ph]
                     + ", " + b.windows[e],
                   rows:rows.map(function(r){
                     return [r[0], r[1], ["Adjusted calls", r[2]]]; }),
                   fmt:function(v){ return (v*100).toFixed(1) + "%"; },
                   color:ph === "td" ? SERIES_TD : SERIES_PI,
                   catName:"Information type",
                   valueName:"Share of the era's volume",
                   note:b.note});
      });
    });
  }
  ofSrc(host, E.src);
}

/* ------------------------------------------------------- payment initiation -- */
/* The whole tab is a reader of OFDATA.pi plus the `pi` rows of OFDATA.gravity.
   Nothing here touches the canvas, OFSTATE or any other block. */
function ofPctN(v, nd){
  if (v === null || v === undefined || !isFinite(v)) return "—";
  return Number(v).toFixed(nd === undefined ? 1 : nd) + "%";
}
/* Paint the bank-type swatch into a table ofPlainTable has already built. The
   swatch is decoration on top of a written type column, never the only carrier of
   the distinction — the tables stay readable in grayscale and to a screen reader. */
function ofBDPaint(card, rows){
  var tb = card.getElementsByTagName("tbody")[0];
  if (!tb) return;
  for (var i = 0; i < tb.rows.length && i < rows.length; i++){
    var col = rows[i].bdcol;
    if (!col) continue;
    var td = tb.rows[i].cells[0];
    var sw = document.createElement("i");
    sw.className = "oflgk";
    sw.style.background = col; sw.style.width = "9px"; sw.style.height = "9px";
    sw.style.borderRadius = "50%"; sw.style.marginRight = "6px";
    td.insertBefore(sw, td.firstChild);
  }
}
function ofPITable(host, title, rows, sideWord, note){
  var card = ofPlainTable(host, title,
    ["Institution", "Type", "Segment", "Share of " + sideWord,
     "Adjusted calls (m)", "Counterparties", "Out / in"],
    rows.map(function(r){
      return [r.name, r.bdname || "—", r.seg || "—", ofPctN(r.share, 3),
              ofFmtN(r.vol, 1), r.cp,
              (r.ratio === null || r.ratio === undefined) ? "—"
                : Number(r.ratio).toFixed(3)];
    }), note);
  ofBDPaint(card, rows);
  return card;
}

function ofTabPI(host){
  var P = OFDATA.pi;
  if (!P){ ofPending(host, "The payment-initiation panels", "net_5_attributes.py");
           return; }

  // Caveats FIRST, three of them, because every natural reading of this tab is
  // wrong: the arrow points the other way, the unit is not a payment, and the
  // start date is a scrape boundary.
  ofDiv("ofintro", host, "Read the direction before anything else. Payment "
    + "initiation runs the OPPOSITE way to transactional data. The transmitter is "
    + "the account-holding institution — the detentora de conta — that acts on its "
    + "own customer's account and answers the call. The receiver is the initiator, "
    + "the ITP, that asked for it. Edges point transmitter → receiver everywhere on "
    + "this page, so on this tab “inflow” is what an initiator pulls and “outflow” "
    + "is what a bank serves. Neither is money, and neither side is the payee.");

  var u = "Volume is adjusted API calls on the initiation journey and nothing "
        + "else: never a count of payments, never a value, never a customer, and "
        + "not comparable to a Pix statistic.";
  if (P.polling)
    u += " " + ofPctN(P.polling.poll_share * 100, 1) + " of payment-initiation "
       + "endpoint calls are read-only queries of an initiation already under way "
       + "or of its payment transactions, and " + ofPctN(P.polling.query_share * 100, 1)
       + " are read-only queries of any kind. A rise in these series is therefore as "
       + "much a change in polling behaviour as a change in payments made, and it "
       + "cannot be told apart from one here.";
  ofDiv("ofintro", host, u);

  ofDiv("ofintro", host, "The phase is first observed in " + P.first_quarter
    + (P.start_week ? ", with the earliest weekly observation on " + P.start_week : "")
    + ". That is where the dashboard's coverage of payment initiation begins, not "
    + "where payment initiation launched: no stage of this pipeline observes a "
    + "launch, and the series before that date is absent rather than zero. The "
    + "phase is also small — " + ofPctN(P.share_alltime, 3) + " of transactional "
    + "data's adjusted volume over the whole sample, " + ofPctN(P.share_last, 2)
    + " in " + P.last_quarter + ". Everything below magnifies a corner of the "
    + "network that carries under one call in a hundred.");

  /* ---- ramp ---- */
  ofDiv("ofsech", host, "How big it has become");
  var g1 = ofDiv("ofgrid", host);
  ofLine(g1, {title:"Payment-initiation volume, millions of adjusted calls",
              x:P.ramp.x, series:ofSeries(P.ramp, "vol"), nd:0,
              note:"Success-adjusted API calls per quarter, in millions. The level "
                 + "is a call count on the initiation journey; see the polling "
                 + "caveat above before reading growth as more payments."});
  ofLine(g1, {title:"Payment initiation as a percent of transactional-data volume",
              x:P.ramp.x, series:ofSeries(P.ramp, "share"), nd:2,
              note:"Both phases measured in the same adjusted-call units, so this "
                 + "is a ratio of two call counts and not a ratio of two "
                 + "businesses. It has risen by an order of magnitude and is still "
                 + "close to one percent."});

  /* ---- the flip ---- */
  ofDiv("ofsech", host, "The flip on the receiving side");
  var fs = P.flip.series.map(function(s){
    return {k:s[0], name:s[1], color:s[2], y:s[3]}; });
  var fnote = "Share of each quarter's payment-initiation inflow — what initiators "
            + "pull — by the receiver's regulatory segment. ";
  if (P.flip.cross)
    fnote += "The specialist payment institutions become the largest receiving "
           + "class in " + P.flip.cross + ", overtaking both S1 and everything else "
           + "combined. ";
  if (P.flip.peak_q)
    fnote += "Their share peaks at " + ofPctN(P.flip.peak, 2) + " in " + P.flip.peak_q
           + " and is " + ofPctN(P.flip.last, 2) + " in " + P.flip.last_q + ": the "
           + "latest quarter is a retreat from the peak, not a new high, and the "
           + "series is not monotone. ";
  fnote += "The residual class is a residual, not a group with a common story: it "
         + "pools S2 through S5 and the institutions no segment could be matched to.";
  ofLine(host, {title:"Who receives payment-initiation traffic, by segment (%)",
                x:P.flip.x, series:fs, nd:1, note:fnote});

  /* ---- supply vs demand ---- */
  ofDiv("ofsech", host, "Who supplies it, who consumes it");
  ofLine(host, {title:"Big-five share of payment-initiation outflow (%)",
                x:P.supply.x, series:ofSeries(P.supply, "big5"), nd:1,
                note:"The five largest banks' share of what is served. It is "
                   + ofPctN(P.supply.open, 1) + " in the opening quarter "
                   + P.supply.open_q + " — when the phase is a handful of "
                   + "institutions and a single quarter's mix decides it — and then "
                   + "sits between " + ofPctN(P.supply.post_lo, 1) + " and "
                   + ofPctN(P.supply.post_hi, 1) + " for every quarter after, "
                   + ofPctN(P.supply.alltime, 2) + " all-time. Flat after the "
                   + "opening quarter is the finding; the opening quarter is not "
                   + "the start of a trend."});
  ofPlainTable(host, "Supply against consumption, by bloc — all-time",
    ["Bloc", "Share of outflow", "Share of inflow", "Out / in"],
    P.supply.blocs.map(function(r){
      return [r[0], ofPctN(r[1], 2), ofPctN(r[2], 2),
              (r[3] === null || r[3] === undefined) ? "—"
                : Number(r[3]).toFixed(4)]; }),
    "The two sides of payment initiation are held by different firms. The "
    + "aggregator and initiator bloc supplies " + ofPctN(P.supply.agg_out, 2)
    + " of outflow and consumes " + ofPctN(P.supply.agg_in, 1) + " of inflow — it is "
    + "almost purely a consumer of the phase — while the big five are the mirror "
    + "image. The bloc lists are the one hand-curated classification on this page "
    + "and are matched at word starts, so a name is filed by its own first word and "
    + "not by a fragment inside another.");

  /* ---- institutions ---- */
  ofDiv("ofsech", host, "The institutions on each side, " + P.window);
  var lg = ofDiv("oflg", host);
  ["B", "D"].forEach(function(k){
    var any = P.tx_top.concat(P.rx_top).filter(function(r){ return r.bd === k; })[0];
    if (!any) return;
    var i = document.createElement("i"); i.className = "oflgk";
    i.style.background = any.bdcol; i.style.width = "9px"; i.style.height = "9px";
    i.style.borderRadius = "50%";
    var sp = document.createElement("span"); sp.textContent = any.bdname;
    lg.appendChild(i); lg.appendChild(sp);
  });
  ofPITable(host, "Largest transmitters — the accounts being paid from, " + P.window,
    P.tx_top, "outflow",
    "Ranked on this window's share of payment-initiation outflow. “Out / in” is the "
    + "institution's outflow over its inflow in the same window: far above one means "
    + "it serves initiations and barely initiates, and a blank means it has no "
    + "inflow to divide by. Segment is the regulatory prudential segment, S1 the "
    + "largest banks and IP a payment institution.");
  ofPITable(host, "Largest receivers — the initiators, " + P.window,
    P.rx_top, "inflow",
    "Ranked on this window's share of payment-initiation inflow. An initiator with "
    + "no accounts of its own has no outflow, so its “out / in” is at or near zero "
    + "or blank; that is what a pure ITP looks like in this table.");
  if (P.both && P.both.length)
    ofPlainTable(host, "In both top tens, " + P.window,
      ["Institution", "Segment", "Rank as transmitter", "Rank as receiver",
       "Out / in, " + P.window, "Out / in, all-time"],
      P.both.map(function(r){
        return [r[0], r[1], r[2], r[3],
                (r[4] === null || r[4] === undefined) ? "—" : Number(r[4]).toFixed(3),
                (r[5] === null || r[5] === undefined) ? "—" : Number(r[5]).toFixed(3)];
      }),
      "Appearing in both top tens is not the same as being balanced, and the out / "
      + "in column is what separates them: a bank can be a large receiver in "
      + "absolute terms and still send fifteen times what it pulls. Only a ratio "
      + "near one marks a firm that is a payer's bank and an initiator at the same "
      + "scale. Read the segment column rather than assuming — the institution at "
      + "the top of the transmitter list is not an S1, and its all-time ratio is "
      + "the closest to one in this table.");

  /* ---- two-sidedness ---- */
  ofDiv("ofsech", host, "How few institutions do both");
  ofPlainTable(host, "Payment-initiation roles, all-time",
    ["Role", "Institutions", "Share of outflow", "Share of inflow"],
    P.two_sided.roles.map(function(r){
      return [r[0], r[1] === null ? "—" : Number(r[1]).toLocaleString(),
              ofPctN(r[2], 2), ofPctN(r[3], 2)]; }),
    "Only " + P.two_sided.n_two + " of the " + P.two_sided.n_active
    + " institutions ever active in payment initiation appear on both sides of an "
    + "edge. The " + P.two_sided.n_recv_only + " that only ever receive take "
    + ofPctN(P.two_sided.recv_only_in, 1) + " of all inflow, which is the "
    + "concentration of the initiator side stated as a count. A role is assigned "
    + "over the whole sample, so an institution that transmitted once years ago is "
    + "two-sided here.");
  ofPlainTable(host, "Overlap with transactional data, all-time",
    ["Node set", "Institutions"],
    P.two_sided.overlap.map(function(r){
      return [r[0], r[1] === null ? "—" : Number(r[1]).toLocaleString()]; }),
    "The " + P.two_sided.n_pi_only + " payment-initiation-only institutions are the "
    + "phase's own population — firms that never appear in transactional data at "
    + "all. They are numerous and small: the " + P.two_sided.pi_only_tx
    + " of them that transmit carry " + ofPctN(P.two_sided.pi_only_out, 2)
    + " of outflow between them. A count of participants and a share of volume are "
    + "different facts about this phase, and they point opposite ways.");

  /* ---- the payment funnel ---- */
  if (P.funnel && P.funnel.length){
    ofDiv("ofsech", host, "The payment funnel");
    var pf = P.funnel[0];
    var mult = (pf && pf.first) ? (pf.last / pf.first) : null;
    ofDiv("ofcap", host, "The dashboard's national payment funnels — completed "
      + "journeys over journeys started, country-wide, not per institution. Treat "
      + "the LEVEL as uninterpretable. "
      + (pf ? "The single-payments rate goes from " + Number(pf.first).toFixed(3)
              + " in " + pf.x[0] + " to " + Number(pf.last).toFixed(3) + " in "
              + pf.x[pf.x.length - 1]
              + (mult ? " — a factor of " + mult.toFixed(1) : "")
              + (pf.wmin !== null && pf.wmin !== undefined
                 ? ", with weekly values spanning " + Number(pf.wmin).toFixed(3)
                   + " to " + Number(pf.wmax).toFixed(3) : "")
              + ". " : "")
      + "A conversion rate that moves that far over three years is more likely a "
      + "change in what the dashboard counts as a started journey than a change in "
      + "how often people finish a payment. Nothing in this pipeline can date such "
      + "a redefinition, so the series is shown as a coverage diagnostic and no "
      + "claim about behaviour is made from it. Nothing else on this page is "
      + "derived from it.");
    var fg = ofDiv("ofgrid", host);
    P.funnel.forEach(function(p){
      ofLine(fg, {title:p.title, x:p.x, series:ofSeries(p, "series"), nd:3,
                  band:p.band ? {y:p.band, color:SERIES_PI} : null, note:p.note});
    });
  }

  /* ---- gravity ---- */
  var G = OFDATA.gravity;
  if (G){
    ofDiv("ofsech", host, "Which pairs form, in payment initiation");
    ofDiv("ofcap", host, "The same dyadic specifications section 11 runs on "
      + "transactional data, refitted on the payment-initiation sample. Only the "
      + "two headline specifications were run for this phase, so the wild-bootstrap "
      + "column is blank throughout — that is a job not run, not a bootstrap that "
      + "failed, and it means these p-values have no small-cluster correction "
      + "behind them. Read them as descriptive, and read the support column first.");
    var lad1 = ofLadder(host, G, "lpm_fe", "pi",
      "Does a link exist — LPM with transmitter and receiver FE",
      G.terms, G.labels, 1,
      "Under node fixed effects only pair-level covariates are identified. "
      + "Same-institution-type is the one term that separates from zero here, and "
      + "it is the term most likely to be picking up who is allowed to do what "
      + "rather than who chooses whom.");
    var lad2 = ofLadder(host, G, "ppml_fe", "pi",
      "Volume — PPML over the full grid, with tx and rx FE",
      G.terms, G.labels, 1,
      "Coefficients are proportional effects on adjusted volume, on a phase whose "
      + "volume is mostly polling. A blank two-way standard error means the "
      + "estimator failed on that term and the one-way column carries the "
      + "inference.");
    if (!lad1 && !lad2)
      ofDiv("ofcap", host, "net_gravity_results carries no rows for the "
        + "payment-initiation sample in this build.");
  }
  ofSrc(host, P.src + (G ? ", " + G.src : ""));
}

/* ------------------------------------------------------------------ router --- */
var OFTABS = [
  ["overview", "Overview", ofTabOverview],
  ["eras", "Eras", ofTabEras],
  ["pi", "Payment initiation", ofTabPI],
  ["position", "Position §9", ofTabPosition],
  ["conc", "Concentration §5", ofTabConcentration],
  ["removal", "Node removal", ofTabRemoval],
  ["layers", "Layers §8", ofTabLayers],
  ["outcomes", "Outcomes §10", ofTabOutcomes],
  ["gravity", "Gravity §11", ofTabGravity],
  ["about", "About", ofTabAbout]
];
function ofShowTab(key){
  OFTAB = key;
  var bar = document.getElementById("oftabs");
  if (bar){
    var bs = bar.getElementsByTagName("button");
    for (var i = 0; i < bs.length; i++)
      bs[i].setAttribute("aria-pressed", String(bs[i].dataset.t === key));
  }
  var host = document.getElementById("oftabbody");
  while (host.firstChild) host.removeChild(host.firstChild);
  for (var j = 0; j < OFTABS.length; j++)
    if (OFTABS[j][0] === key){ OFTABS[j][2](host); return; }
}
function ofBuildTabs(){
  var bar = document.getElementById("oftabs");
  if (!bar) return;
  OFTABS.forEach(function(t){
    var b = document.createElement("button");
    b.dataset.t = t[0]; b.textContent = t[1];
    b.setAttribute("aria-pressed", String(t[0] === OFTAB));
    b.onclick = function(){ ofShowTab(t[0]); };
    bar.appendChild(b);
  });
  ofShowTab(OFTAB);
}
"""


def _assemble_html(net, *, payload: dict, schemes: dict, legends: dict,
                   header_html: str, toolbar_html: str, footer_html: str) -> str:
    """Turn pyvis's skeleton into the finished page, and assert it came out right.

    pyvis emits a document with no doctype (so browsers use quirks mode, which
    breaks the CSS grid this layout needs), about nine kilobytes of utility
    JavaScript that nothing binds, and an empty `<h1>` placeholder that sits
    BEFORE `</head>` — so injecting the header there put a `<div>` inside the head
    and relied on the browser's error recovery. All three are repaired here, and
    the post-conditions are asserted rather than hoped for.
    """
    import json as _json
    html = net.generate_html(notebook=False)

    html = html.replace("<html>", '<!DOCTYPE html>\n<html lang="en">', 1)
    # Drop the unbound utility block. It is dead weight, and it is the only code
    # that reads pyvis's draw-time `nodeColors` / `allNodes` snapshots — reading
    # them would revert whichever color scheme the viewer had chosen.
    html = re.sub(r"<script[^>]*>\s*function neighbourhoodHighlight.*?</script>",
                  "", html, count=1, flags=re.S)
    # The header no longer uses the placeholder; remove both copies of it.
    html = re.sub(r"<center>\s*<h1>\s*</h1>\s*</center>", "", html)

    html = html.replace(
        "</head>",
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Open Finance transmission network — interactive explorer</title>"
        f"<style>{EXPLORER_CSS}{EXPLORER_TABS_CSS}</style></head>", 1)

    body = (header_html + toolbar_html
            + '<aside id="ofpanel"></aside>'
            + '<section id="offind"><div id="oftabs"></div>'
              '<div id="oftabbody"></div></section>'
            + "<script>\n"
            + f"const OFDATA = {_json.dumps(payload, separators=(',', ':'))};\n"
            + f"const OFC = {_json.dumps(schemes, separators=(',', ':'))};\n"
            + f"const OFLEG = {_json.dumps(legends, separators=(',', ':'))};\n"
            + "</script>\n<script>" + EXPLORER_JS + "</script>"
            + "<script>" + EXPLORER_TABS_JS + "</script>"
            + "<script>" + EXPLORER_TABS2_JS + "</script>")
    html = html.replace("<body>", "<body>" + body, 1)
    # The authorship line goes last in the document, after pyvis's own canvas and
    # draw script, so it is the bottom of the page in source order as well as on screen.
    html = html.replace("</body>", footer_html + "\n</body>", 1)

    # cdn_resources="in_line" inlines vis-network but the template still emits
    # Bootstrap CDN tags; drop them so the file renders identically with no network.
    html = re.sub(r'\s*<(link|script)[^>]*cdn\.jsdelivr\.net[^>]*>(\s*</script>)?',
                  "", html)

    ext = re.findall(r'<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["\']https?://[^"\']+',
                     html)
    assert not ext, f"explorer references external hosts: {ext[:3]}"
    assert html.startswith("<!DOCTYPE html>"), "doctype missing — page would be quirks mode"
    assert html.count("<title>") == 1, "expected exactly one <title>"
    assert "neighbourhoodHighlight" not in html, "dead pyvis utility JS survived"
    assert html.count("const OFDATA") == 1, "OFDATA must appear exactly once"
    assert html.count('<footer id="ofcredit">') == 1, "authorship footer missing or doubled"
    assert re.search(r"<center>\s*<h1>", html) is None, "empty h1 placeholder survived"
    return html


def make_explorer(qe: pd.DataFrame, names: dict, window: list[str], alpha: float) -> None:
    full: dict[str, nx.DiGraph] = {}
    backbone: dict[str, nx.DiGraph] = {}
    for phase in PHASES:
        win = qe[(qe["phase"] == phase) & (qe["quarter"].isin(window))]
        G = build_graph(win)
        full[phase] = G
        backbone[phase] = disparity_backbone(G, alpha=alpha) \
            if G.number_of_edges() else nx.DiGraph()

    # combined two-phase window graph: strengths, tooltips, communities
    Gall = nx.DiGraph()
    for G in full.values():
        for u, v, d in G.edges(data=True):
            if Gall.has_edge(u, v):
                Gall[u][v]["w"] += d["w"]
            else:
                Gall.add_edge(u, v, w=d["w"])
    color_of = louvain_color_map(Gall)
    in_s = dict(Gall.in_degree(weight="w"))
    out_s = dict(Gall.out_degree(weight="w"))

    attrs, expo, fit = load_node_context()
    A = attrs.set_index("org_id").to_dict("index") if not attrs.empty else {}
    # Bank type is the economically meaningful split the static maps cannot show
    # (n5 colors by Louvain community, which is topological, not institutional). The
    # hues are the module-level BD_COLOR — one definition, shared with net_7 and with
    # the Deposit Competition paper — and are deliberately not redefined here.
    emax = max(expo.values()) if expo else 0.0

    drawn_nodes = set(backbone["transactional-data"]) | set(backbone["payment-initiation"])
    if not drawn_nodes:
        log.warning("explorer: no backbone nodes, skipping HTML")
        return
    smax = max(in_s.get(v, 0.0) + out_s.get(v, 0.0) for v in drawn_nodes)
    first_seen = _first_seen_map()
    choke_pairs = _choke_pairs()
    comm_ix = _louvain_index(Gall)
    betw = _betweenness_map()
    # One read of net_metrics_node_month for the whole node loop below.
    cent = _centrality_map()
    kcore = _kcore_map()
    # Single-node removal exposure, in the same quarter the Node removal tab reports.
    rcq = _load_opt("net_removal_curve_quarter")
    risk = (_at_risk_map(qe, _removal_quarter(rcq))
            if rcq is not None and len(rcq) and _removal_quarter(rcq) else {})
    # The core fit feeds the node dossiers as well as its own color scheme, so it
    # is computed once here rather than after the node loop.
    core_set: set = set()
    core_r = float("nan")
    try:
        core_set, core_r = borgatti_everett_core(Gall)   # returns (core_set, r)
        core_set = set(core_set)
        log.info("explorer: core fit %d of %d nodes (Borgatti-Everett r = %.3f)",
                 len(core_set), Gall.number_of_nodes(), core_r)
    except Exception as exc:                       # a heuristic fit may not converge
        log.warning("explorer: core fit unavailable (%s) — scheme omitted", exc)

    net = Network(height="900px", width="100%", directed=True,
                  cdn_resources="in_line", bgcolor="#ffffff", font_color="#222222")
    net.barnes_hut(gravity=-12000, central_gravity=0.3, spring_length=150,
                   spring_strength=0.01, damping=0.4, overlap=0)
    records: dict[str, dict] = {}

    for v in sorted(drawn_nodes, key=str):
        s = in_s.get(v, 0.0) + out_s.get(v, 0.0)
        size = max(8.0, 45.0 * math.sqrt(s) / math.sqrt(max(smax, 1e-12)))
        rec = _node_record(v, names, A, expo, fit, Gall, full, window,
                           comm_ix, core_set, first_seen, in_s, out_s, betw, cent,
                           risk, kcore)
        records[str(v)] = rec
        bd = A.get(v, {}).get("is_digital_D")
        bd = str(bd) if bd in ("B", "D") else None
        net.add_node(str(v), label=_trunc(rec["name"], 20),
                     title=_title_from_record(rec), size=size,
                     color=(BD_COLOR.get(bd) or GRAY), shape="dot")

    # Quarter-by-quarter activity for the drawn relationships, as a bitmask per
    # edge. This replaces embedding a per-quarter edge list: the layout is fitted to
    # the last four quarters, so drawing some earlier quarter's own backbone in it
    # would be a picture of one thing arranged by another. The slider instead shows
    # WHEN these relationships were live, and the caption says exactly that.
    quarters_all = sorted(qe["quarter"].astype(str).unique())
    qmask = _edge_qmask(qe, backbone, quarters_all)
    log.info("explorer: quarter masks for %d of %d drawn edges over %d quarters",
             len(qmask), sum(backbone[p].number_of_edges() for p in PHASES),
             len(quarters_all))

    all_lw = [np.log1p(d["w"]) for phase in PHASES
              for _, _, d in backbone[phase].edges(data=True)]
    lo, hi = (min(all_lw), max(all_lw)) if all_lw else (0.0, 1.0)
    edge_rgba = {"transactional-data": "rgba(0,114,178,0.35)",
                 "payment-initiation": "rgba(230,159,0,0.45)"}
    # Every edge carries its phase, base width, color and choke status as DATA
    # (`ofd`), not only inside a color string. The runtime filters and recolours
    # from those fields; before this, phase existed only in an rgba value and in
    # the tooltip text, so nothing about an edge could be queried or filtered.
    n_choke = 0
    for phase in PHASES:
        for k, (u, v, d) in enumerate(backbone[phase].edges(data=True)):
            width = 1.0 + 7.0 * (np.log1p(d["w"]) - lo) / max(hi - lo, 1e-12)
            title = (f"{names.get(u, str(u))} → {names.get(v, str(v))}\n"
                     f"{phase}: {_human(d['w'])} adjusted calls")
            ck = int((str(u), str(v), phase) in choke_pairs)
            n_choke += ck
            net.add_edge(str(u), str(v), width=float(width),
                         color=edge_rgba[phase], title=title,
                         id=f"e{PHASE_SHORT[phase]}{k}",
                         ofd={"p": phase, "w0": float(width),
                              "rgba": edge_rgba[phase], "ck": ck,
                              "q": qmask.get((str(u), str(v), phase), 0)})
    log.info("explorer: %d of the drawn edges are choke edges", n_choke)

    # ---- color schemes -----------------------------------------------------
    # Bank type is the default because it is the split the paper is about;
    # community and core are topological; exposure marks where section 10's
    # identifying variation sits; the fit gap shows where section 11's
    # covariates-only model misses. Every scheme beyond the first two is present
    # only when its upstream stage has run.
    sw = '<span class="sw" style="background:%s"></span>'
    schemes: dict[str, dict] = {}
    legends: dict[str, str] = {}

    cols_bd = {str(v): (BD_COLOR.get(str(A.get(v, {}).get("is_digital_D"))) or GRAY)
               for v in drawn_nodes}
    n_bd = sum(1 for v in drawn_nodes
               if str(A.get(v, {}).get("is_digital_D")) in ("B", "D"))
    schemes["bd"] = cols_bd
    legends["bd"] = (f'{sw % BD_COLOR["B"]}B ({BD_NAME["B"]})'
                     f'{sw % BD_COLOR["D"]}D ({BD_NAME["D"]})'
                     f'{sw % GRAY}Unclassified '
                     f'({len(drawn_nodes) - n_bd} of {len(drawn_nodes)})')

    schemes["comm"] = {str(v): color_of.get(v, GRAY) for v in drawn_nodes}
    legends["comm"] = f'<span>{EXPLORER_NOTES["comm"]}</span>'

    # Core/periphery: the same Borgatti-Everett fit the static maps use.
    if core_set:
        n_core = sum(1 for v in drawn_nodes if v in core_set)
        schemes["core"] = {str(v): ("#1b1b20" if v in core_set else "#d7d7dd")
                           for v in drawn_nodes}
        legends["core"] = (f'{sw % "#1b1b20"}Core ({n_core}){sw % "#d7d7dd"}Periphery '
                           f'({len(drawn_nodes) - n_core})'
                           f'<span>&nbsp;&nbsp;{EXPLORER_NOTES["core"]}</span>')

    # Entry cohort: year of first appearance anywhere in the dashboard.
    COHORT_COL = {"2023": "#0072B2", "2024": "#56B4E9",
                  "2025": "#009E73", "2026": "#F0E442"}
    if first_seen:
        cols_coh, seen_years = {}, {}
        for v in drawn_nodes:
            fs = first_seen.get(str(v))
            yr = fs["label"][:4] if fs and fs.get("label") else None
            cols_coh[str(v)] = COHORT_COL.get(yr, GRAY)
            if yr:
                seen_years[yr] = seen_years.get(yr, 0) + 1
        if seen_years:
            schemes["cohort"] = cols_coh
            keys = "".join(f'{sw % COHORT_COL[y]}{y} ({seen_years[y]})'
                           for y in sorted(seen_years) if y in COHORT_COL)
            legends["cohort"] = (f'{keys}<span>&nbsp;&nbsp;'
                                 f'{EXPLORER_NOTES["cohort"]}</span>')

    if expo:
        emax_eff = max(expo.values())

        def _heat(x: float) -> str:
            t = 0.0 if emax_eff <= 0 else min(max(x / emax_eff, 0.0), 1.0)
            return f"rgb({int(240 - 200 * t)},{int(240 - 210 * t)},{int(245 - 60 * t)})"

        n_expo = sum(1 for v in drawn_nodes if str(v) in expo)
        schemes["expo"] = {str(v): (_heat(expo[str(v)]) if str(v) in expo else FIT_NODATA)
                           for v in drawn_nodes}
        legends["expo"] = (
            f'{sw % _heat(emax_eff)}Larger share{sw % _heat(0)}Smaller'
            f'{sw % FIT_NODATA}Not in the deposit panel'
            f'<span>&nbsp;&nbsp;Share of the identifying variation behind section '
            f'10; {n_expo} of {len(drawn_nodes)} drawn nodes qualify at '
            f'{EXPO_MIN_SD:g} SD or more. {EXPLORER_NOTES["expo"]}</span>')

    if fit:
        cols_fit, fit_lim, n_univ = _fit_colour_scheme(drawn_nodes, fit, full)
        n_fit = sum(1 for v in drawn_nodes if str(v) in fit)
        if fit_lim > 0:
            schemes["fit"] = cols_fit
            legends["fit"] = (
                f'{sw % _rgb_css(FIT_UNDER)}Under-predicted'
                f'{sw % _rgb_css(FIT_MID)}Near zero'
                f'{sw % _rgb_css(FIT_OVER)}Over-predicted'
                f'{sw % FIT_NODATA}Not in the model'
                f'<span>&nbsp;&nbsp;Expected minus actual partner count, '
                f'±{fit_lim:.0f} ties, taken from the larger of a node\'s two role '
                f'margins and never from their sum. The sign is repeated in the '
                f'node border, so it survives color-vision deficiency. {n_fit} of '
                f'{len(drawn_nodes)} drawn nodes have a fit, and the scale is set '
                f'by the {n_univ} that also carry a transactional-data edge here. '
                f'This grades the MODEL, not the institution.</span>')

    # ---- header and toolbar -------------------------------------------------
    today = _dt.date.today()
    built = today.isoformat()
    footer_html = (f'<footer id="ofcredit">{EXPLORER_BYLINE} &#183; '
                   f'{today:%B} {today.day}, {today.year}</footer>')
    header_html = (
        '<header id="ofhead">'
        f'<h1>Open Finance information-transmission network — '
        f'{window[0]}–{window[-1]}</h1>'
        '<p>Disparity-filter backbone of both bilateral phases. Node size is '
        '&#8733; &#8730;(in+out adjusted calls), and node color starts as bank type '
        'and changes with the scheme buttons below. Edge color is the phase — '
        '<b style="color:#0072B2">blue edges = transactional data</b>, '
        '<b style="color:#E69F00">orange edges = payment initiation</b> — width is &#8733; log '
        'volume, and the arrow points transmitter &#8594; receiver. Click a node to '
        'open its dossier and dim everything outside its immediate neighborhood; '
        'press Esc or click the background to clear. Self-loops are excluded.</p>'
        f'<div id="ofmeta"><span>{len(drawn_nodes)} institutions</span>'
        f'<span>{sum(backbone[p].number_of_edges() for p in PHASES)} backbone edges</span>'
        f'<span>&#945; = {alpha:g}</span><span>built {built}</span></div>'
        '</header>')

    scheme_labels = {"bd": "Bank type", "comm": "Community", "core": "Core",
                     "cohort": "Entry cohort", "expo": "§10 exposure",
                     "fit": "§11 fit gap"}
    btns = "".join(
        f'<button data-k="{k}" aria-pressed="{"true" if k == "bd" else "false"}" '
        f'onclick="ofSetScheme(\'{k}\')">{scheme_labels.get(k, k)}</button>'
        for k in schemes)
    phase_btns = "".join(
        f'<button data-p="{p}" aria-pressed="{"true" if p == "both" else "false"}" '
        f'onclick="ofSetPhase(\'{p}\')">{lab}</button>'
        for p, lab in (("both", "Both"), ("transactional-data", "TD"),
                       ("payment-initiation", "PI")))
    toolbar_html = (
        '<nav id="oftoolbar">'
        '<span id="ofsearchwrap">'
        '<input id="ofsearch" type="search" placeholder="Find an institution&#8230;  ( / )" '
        'autocomplete="off" spellcheck="false"><div id="ofsug"></div></span>'
        f'<span class="oflab">Color</span><span class="ofseg" id="ofscheme">{btns}</span>'
        f'<span class="oflab">Phase</span><span class="ofseg" id="ofphase">{phase_btns}</span>'
        '<button class="ofbtn" id="ofchoke" aria-pressed="false" '
        'onclick="ofToggleChoke()">Choke edges</button>'
        '<button class="ofbtn" id="ofphys" aria-pressed="false" '
        'onclick="ofTogglePhysics()">Pause layout</button>'
        '<button class="ofbtn" onclick="ofFit()">Fit</button>'
        '<button class="ofbtn" onclick="ofReset()">Reset</button>'
        f'<label id="ofqwrap"><span class="oflab">Quarter</span>'
        f'<input id="ofq" type="range" min="-1" max="{len(quarters_all) - 1}" '
        f'value="-1" step="1" oninput="ofSetQuarter(this.value)">'
        f'<span id="ofqlab">All</span></label>'
        '<div id="oflegend"></div>'
        '<div id="ofnote">Volumes are success-adjusted API call counts, never customers, '
        'consents or value. The backbone is a display filter: edges that fail the '
        'disparity test are not drawn, so a node\'s visible degree is not its degree. '
        'Choke edges are receivers that draw more than half their inflow from one '
        'source in the latest quarter, across all information types. The quarter '
        'slider shows when these same relationships were active; the layout stays '
        'fitted to the window above, so it is not that quarter&#8217;s backbone.</div>'
        '</nav>')

    # ---- findings payload ---------------------------------------------------
    # Each block is read from a stored panel and carries that panel's name; a block
    # whose panel is absent is left out and its tab says which script makes it.
    payload = {
        "meta": {"window": f"{window[0]}–{window[-1]}", "alpha": alpha,
                 "built": built, "n_nodes": len(drawn_nodes),
                 "n_edges": sum(backbone[p].number_of_edges() for p in PHASES),
                 "quarters": quarters_all,
                 "cent_month": cent.get("month") if cent else None,
                 "risk_quarter": risk.get("quarter") if risk else None,
                 "kcore_quarter": kcore.get("quarter") if kcore else None,
                 "n_comms": (max(comm_ix.values()) + 1) if comm_ix else 0},
        "order": [str(v) for v in sorted(drawn_nodes, key=str)],
        "nodes": records,
        "notes": EXPLORER_NOTES | {
            "fit_scope": EXPLORER_NOTES["fit_scope"].format(
                window=f"{window[0]}–{window[-1]}")},
        "glossary": EXPLORER_GLOSSARY,
    }
    for key, block in (("series", _series_payload()),
                       ("central", _central_payload(names)),
                       ("layers", _layers_payload()),
                       ("choke", _choke_payload(names)),
                       ("removal", _removal_payload(names, qe)),
                       ("sec9", _sec9_payload(Gall, names, full, window)),
                       ("eras", _eras_payload(names)),
                       ("funnels", _funnels_payload()),
                       ("pi", _pi_payload(names))):
        if block:
            payload[key] = block

    if betw and betw.get("tables"):
        # Names resolved at build time so the browser never joins ids to labels.
        payload["betw"] = {
            "quarter": betw["quarter"], "src": betw["src"],
            "tables": {k: [[_trunc(names.get(o, o), 34), v] for o, v in rows]
                       for k, rows in betw["tables"].items()},
        }

    grav = _ladder_payload("net_gravity_results")
    if grav:
        nf = _load_opt("net_gravity_nodefit")
        rows = []
        if nf is not None and len(nf):
            td = nf[nf["phase"].astype(str) == "transactional-data"]
            for r in td.itertuples(index=False):
                rows.append([_trunc(names.get(str(r.org_id), str(r.org_id)), 30),
                             str(r.role), _jr(r.actual, 0), _jr(r.predicted, 2)])
        grav.update({
            "ladders": [[a, b, c, d] for a, b, c, d in GRAV_LADDERS],
            "terms": list(GRAV_TERM_LABELS), "labels": GRAV_TERM_LABELS,
            "nodefit": rows,
            "src": grav["src"] + (",net_gravity_nodefit" if rows else ""),
            "intro": ("Why these pairs and not the others. Every dyad that could "
                      "carry transactional data is in the estimation sample, "
                      "realized or not. The result is a null on similarity: once "
                      "the model absorbs which institutions are involved, "
                      "pair-level resemblance does not predict which links exist. "
                      "Support is the column to read first — a coefficient carried "
                      "by five dyads is an anecdote whatever its p-value. Where the "
                      "analytic and bootstrap p disagree, believe the bootstrap; a "
                      "blank two-way standard error means that estimator failed on "
                      "the term and the one-way column carries the inference."),
        })
        payload["gravity"] = grav

    outc = _ladder_payload("net_outcome_results")
    if outc:
        # The sample-ceiling sentence carried these three numbers as literals, so a
        # rebuild of the panel left it asserting a count the tables beside it
        # contradicted. They are read off the stored headline spread row instead.
        ores = _load_opt("net_outcome_results")
        n_exp = _out_cell(ores, "spread_ann_a4", "cut21", "full", "n_exposed")
        top1 = _out_cell(ores, "spread_ann_a4", "cut21", "full", "top1_share")
        gstar = _out_cell(ores, "spread_ann_a4", "cut21", "full", "g_star")
        ceiling = "The sample ceiling is the binding limit."
        if None not in (n_exp, top1, gstar):
            ceiling = (f"The sample ceiling is the binding limit: {n_exp:,.0f} "
                       f"conglomerates carry exposure, one of them holds {top1:.0%} of "
                       f"the identifying variation, and the effective number of "
                       f"clusters is {gstar:.1f}.")
        outc.update({
            "ladders": [[a, b, c, d, k] for a, b, c, d, k in OUT_LADDERS],
            "labels": {}, "intro": (
                "Exploratory, and framed that way in the report. Network position "
                "is measured only from 2023 onward — after the 2021 rollout — so "
                "nothing here identifies an effect. " + ceiling + " Analytic p-values "
                "over-reject badly at that cluster count, so the wild-bootstrap "
                "column is the honest one. Spread coefficients are stored as "
                "decimals and shown here in percentage points."),
        })
        payload["outcomes"] = outc

    payload["provenance"] = {
        "Network canvas and node dossiers": ["net_edges_quarter", "net_2_build.py"],
        "Institution attributes": ["net_node_attrs", "net_5_attributes.py"],
        "Community and core schemes": ["computed on the drawn window", "net_8_viz.py"],
        "Entry cohort": ["net_nodes", "net_2_build.py"],
        "Structure series": ["net_metrics_global_quarter, net_temporal_quarter, "
                             "net_meso_summary_quarter", "net_3_structure.py"],
        "Importance scores": ["net_metrics_node_month", "net_3_structure.py"],
        "Choke edges": ["net_edge_dependency_quarter", "net_3_structure.py"],
        "Node-removal curves": ["net_removal_curve_quarter, "
                                "net_removal_summary_quarter", "net_3_structure.py"],
        "Information-type layers": ["net_layer_summary, net_layer_overlap",
                                    "net_4_layers.py"],
        "Era comparison": ["net_metrics_global_quarter, net_meso_summary_quarter, "
                           "net_removal_summary_quarter, net_edge_dependency_quarter, "
                           "net_metrics_node_month, net_temporal_quarter, "
                           "net_layer_summary",
                           "net_3_structure.py and net_4_layers.py"],
        "Section 10 exposure and ladders": ["net_outcome_panel, net_outcome_results",
                                            "net_6_outcomes.py"],
        "Section 11 ladders and node fit": ["net_gravity_results, "
                                            "net_gravity_nodefit", "net_7_gravity.py"],
        "Conversion funnels": ["net_funnel_quarter", "net_1_quality.py"],
        "Conversion funnels, weekly spread": ["net_funnel_week", "net_1_quality.py"],
        "Payment initiation": ["net_pi_usage_quarter, net_pi_institutions, "
                               "net_pi_summary", "net_5_attributes.py"],
        "Payment-initiation polling share": ["of_endpoint_week",
                                             "scrape_22_of_endpoint_tensor.py"],
    }
    html = _assemble_html(net, payload=payload, schemes=schemes, legends=legends,
                          header_html=header_html, toolbar_html=toolbar_html,
                          footer_html=footer_html)
    out = HTML_DIR / "net_explorer.html"
    out.write_text(html, encoding="utf-8")
    log.info("explorer written: %s (%d nodes, %d edges, %d color schemes, %.0f KB)",
             out, len(drawn_nodes),
             sum(backbone[p].number_of_edges() for p in PHASES), len(schemes),
             len(html) / 1024)


# ------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(
        description="network figures n5-n12, n21, n23 + pyvis explorer")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT,
                    help="disparity-filter significance level (default 0.05)")
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["n5", "n6", "n7", "n8", "n9", "n10", "n11", "n12",
                             "n21", "n23", "html"],
                    help="produce only the listed outputs (default: all)")
    ap.add_argument("--paper", action="store_true",
                    help="draw the paper variants into figures/paper/ (net_paper.py); "
                         "no explorer")
    args = ap.parse_args()
    net_paper.set_paper(args.paper, "net_8_viz.py")
    todo = set(args.only) if args.only else \
        {"n5", "n6", "n7", "n8", "n9", "n10", "n11", "n12", "n21", "n23", "html"}

    _setup_logging()
    _guard_inputs()
    FIG.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)

    ew = net_paper.cut(_read("net_edges_week"), "net_edges_week")
    em = net_paper.cut(_read("net_edges_month"), "net_edges_month")   # monthly grain: n23 only
    qe = _read("net_edges_quarter")
    qe = net_paper.cut(qe[qe["quarter"] != "alltime"], "net_edges_quarter")
    nodes = _read("net_nodes")
    gw = net_paper.cut(_read("net_metrics_global_week"), "net_metrics_global_week")
    nm = net_paper.cut(_read("net_metrics_node_month"), "net_metrics_node_month")
    # survival is pooled over cohorts: it cannot be cut, only recorded
    es = net_paper.seen(_read("net_edge_survival"), "net_edge_survival")
    tq = net_paper.cut(_read("net_temporal_quarter"), "net_temporal_quarter")
    names = dict(zip(nodes["org_id"], nodes["organisation"]))
    if args.paper:                              # short display names (Part R)
        names = {k: net_names.short(v) for k, v in names.items()}
    meso = meso_sum = None                      # optional: n7 orders by the stored core
    for nm_, tgt in (("net_meso_node_quarter", "meso"),
                     ("net_meso_summary_quarter", "meso_sum")):
        p = PROC / f"{nm_}.parquet"
        if p.exists():
            if tgt == "meso":
                meso = pd.read_parquet(p)
            else:
                meso_sum = pd.read_parquet(p)

    if meso is not None:
        meso = net_paper.cut(meso, "net_meso_node_quarter")
    elif args.paper:
        net_paper.seen(pd.DataFrame({"quarter": []}), "net_meso_node_quarter")
    if args.paper:
        todo.discard("html")
    window = _complete_quarters(ew["date"])[-4:]
    log.info("latest 4 complete quarters: %s", window)
    if window != ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]:
        log.warning("window differs from the planned 2025Q3..2026Q2 — data changed?")

    if "n5" in todo:
        fig_network_map(qe, names, "transactional-data", window,
                        "n5_network_map_td.png", args.alpha, meso)
    if "n6" in todo:
        fig_network_map(qe, names, "payment-initiation", window,
                        "n6_network_map_pi.png", args.alpha)
    if "n7" in todo:
        fig_adjacency_heatmap(ew, names, meso, meso_sum)
    if "n8" in todo:
        fig_flows_top(qe, names, window)
    if "n9" in todo:
        fig_temporal_maps(qe, names, args.alpha, meso)
    if "n10" in todo:
        fig_concentration(gw, nm)
    if "n11" in todo:
        fig_degree_distributions(qe, window)
    if "n12" in todo:
        fig_edge_survival(es, tq)
    if "n21" in todo:
        # Optional stage output: net_3_structure.py writes it, but this script still
        # runs standalone against an older processed/ directory.
        rc = _load_opt("net_removal_curve_quarter")
        if rc is None or not len(rc):
            log.warning("n21 skipped: no net_removal_curve_quarter — run "
                        "net_3_structure.py")
        else:
            fig_removal_curves(net_paper.cut(rc, "net_removal_curve_quarter"))
    if "n23" in todo:
        # Optional stage outputs: net_5_attributes.py writes the PI panels and
        # net_1_quality.py the funnels, and both are opt-in for this script.
        us = _load_opt("net_pi_usage_quarter")
        if us is None or not len(us):
            log.warning("n23 skipped: no net_pi_usage_quarter — run "
                        "net_5_attributes.py")
        else:
            fw = _load_opt("net_funnel_week")
            net_paper.seen(fw if fw is not None else pd.DataFrame({"date": []}),
                           "net_funnel_week")
            fig_pi(em, qe, net_paper.cut(us, "net_pi_usage_quarter"), fw, names)
    if "html" in todo:
        make_explorer(qe, names, window, args.alpha)
    log.info("done: %d outputs requested", len(todo))


if __name__ == "__main__":
    main()
