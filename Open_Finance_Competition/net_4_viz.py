"""net_4_viz.py — static network figures (n5-n12) + interactive pyvis explorer.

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
    ../net_explorer.html                 interactive two-phase explorer (pyvis, offline)

The explorer optionally enriches nodes from later stages — attributes (net_6),
section-10 exposure (net_7) and the gravity fit gap (net_8). Each is loaded only if
present, so this script still runs standalone at its place in the pipeline; but to
embed all of them the explorer must be rebuilt AFTER those stages, which is why the
documented run order puts net_4_viz.py last. Re-running it costs about a minute.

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

Usage (from Open-Finance/Code/, after net_2_build.py and net_3_structure.py):
    python Open_Finance_Competition/net_4_viz.py
    python Open_Finance_Competition/net_4_viz.py --only n5 n6 html
"""
from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402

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
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Finance_Competition" / "figures"
HTML_DIR = paths.OPEN_FINANCE / "Drafts" / "Open_Finance_Competition"

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
GRAY = "#999999"
PHASES = ["transactional-data", "payment-initiation"]
PHASE_SHORT = {"transactional-data": "TD", "payment-initiation": "PI"}
PHASE_COLOR = {"transactional-data": OKABE[0], "payment-initiation": OKABE[1]}
ALPHA_DEFAULT = 0.05
N9_QUARTERS = ["2023Q1", "2023Q3", "2024Q2", "2025Q1", "2025Q3", "2026Q2"]

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 12})

log = logging.getLogger("net_4_viz")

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
    fh = RotatingFileHandler(paths.LOGS / "net_4_viz.log", maxBytes=5_000_000,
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
    fig.tight_layout()
    out = FIG / fname
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info("figure written: %s", out)


def _trunc(s: str, n: int = 18) -> str:
    s = str(s)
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
    corner — measured IQR-area/full-area 0.017 vs 0.107 for KK on this graph. Falls back
    to spring only if KK fails (needs scipy and a connected graph).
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
                    fname: str, alpha: float) -> None:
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
    color_of = louvain_color_map(G)                # membership on the window graph
    nodelist = list(B.nodes())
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
    n_unlabelled = _place_labels(fig, ax, pos, top15,
                                 {v: _trunc(names.get(v, str(v)), 22) for v in top15},
                                 sizes=dict(zip(nodelist, sizes)))
    ax.set_title(f"{PHASE_SHORT[phase]} information-transmission backbone, "
                 f"{window[0]}–{window[-1]}\n"
                 f"disparity filter α={alpha:g}: {B.number_of_edges()} of "
                 f"{G.number_of_edges()} edges, {n} of {G.number_of_nodes()} nodes")
    note = ("node = org (size ∝ √strength over the window, colour = Louvain community, "
            "seed 42);\nedge width ∝ log adjusted volume, arrowheads on the top decile "
            "of edges; self-loops excluded\n"
            f"labelled: the {len(top15)} orgs with the largest strength"
            + (f" ({n_unlabelled} left unlabelled for want of space)"
               if n_unlabelled else ""))
    if dropped_c:
        note += (f"\ngiant component shown; {dropped_n} node(s) in {dropped_c} detached "
                 f"component(s) omitted")
    ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=7, color="#555555",
            va="bottom")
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
    ax.set_xlabel("receivers (core first, then strength desc)")
    ax.set_ylabel("transmitters (core first, then strength desc)")
    ax.set_title("TD all-time adjacency, log1p(adjusted calls)\n"
                 f"Borgatti–Everett core = {len(core)} orgs (r = {r_be:.2f}); "
                 "red lines = core/periphery split")
    fig.colorbar(im, ax=ax, shrink=0.5, label="log1p(adjusted calls, all-time)")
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
            ax.fill(px, py, color=OKABE[i % len(OKABE)], alpha=0.5, lw=0)
    # bars + labels
    for i, t in enumerate(tx_order):
        h = span * tx_sum[i] / total
        ax.add_patch(Rectangle((xl_bar, tx_top[i] - h), bar_w, h,
                               color=OKABE[i % len(OKABE)], lw=0))
        ax.text(xl_bar - 0.008, tx_top[i] - h / 2,
                f"{_trunc(names.get(t, str(t)))} ({_human(tx_sum[i])})",
                ha="right", va="center", fontsize=7)
    for j, r in enumerate(rx_order):
        h = span * rx_sum[j] / total
        ax.add_patch(Rectangle((xr_bar, rx_top[j] - h), bar_w, h,
                               color="#555555", lw=0))
        ax.text(xr_bar + bar_w + 0.008, rx_top[j] - h / 2,
                f"{_trunc(names.get(r, str(r)))} ({_human(rx_sum[j])})",
                ha="left", va="center", fontsize=7)
    ax.text(xl_bar, 1.005, "transmitters", fontsize=9, ha="left")
    ax.text(xr_bar + bar_w, 1.005, "receivers", fontsize=9, ha="right")
    ax.set_xlim(-0.30, 1.30)
    ax.set_ylim(0.0, 1.04)
    ax.set_axis_off()
    ax.set_title(f"Top-15 transmitters → top-15 receivers, adjusted volume, "
                 f"{window[0]}–{window[-1]} ({PHASE_SHORT[phase]})\n"
                 f"ribbons below {thr / total:.1%} of total omitted")
    _save(fig, "n8_flows_top.png")


# ---------------------------------------------------------------- n9 temporal maps
def fig_temporal_maps(qe: pd.DataFrame, names: dict, alpha: float) -> None:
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
        ax.set_title(f"{q} — {B.number_of_nodes()} nodes / "
                     f"{B.number_of_edges()} edges", fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f"TD disparity backbones (α={alpha:g}) by quarter, frozen union layout "
                 "(seed 42) — growth reads as fill-in", y=1.0, fontsize=13)
    # Panels carry no axes, so the encoding has to be stated somewhere: without this the
    # reader cannot tell what the two node colours or the node sizes mean.
    n_comm = len(set(color_of.values()))
    fig.text(0.5, -0.005,
             "Same node position in every panel. Node colour = one of the "
             f"{n_comm} Louvain communities of the union backbone, ranked by community "
             "strength (blue heaviest, then orange);\nnode size ∝ √(adjusted-call "
             "strength) on a scale shared by all panels; edge width ∝ log volume. "
             "Self-loops excluded; a node is absent from a panel if it has no "
             "backbone edge that quarter.",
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
    (ax_a, ax_b), (ax_c, ax_d) = axes

    for phase in PHASES:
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

    for phase in PHASES:
        sub = nm[(nm["phase"] == phase)].dropna(subset=[dep_in])
        if sub.empty:
            continue
        g = sub.groupby("month")[dep_in].agg(
            median="median", p90=lambda s: s.quantile(0.9)).reset_index()
        x = pd.to_datetime(g["month"])
        c = PHASE_COLOR[phase]
        ax_b.plot(x, g["median"], color=c, lw=1.2, label=f"{PHASE_SHORT[phase]} median")
        ax_b.plot(x, g["p90"], color=c, lw=1.2, ls="--", label=f"{PHASE_SHORT[phase]} p90")
    ax_b.set_title("(b) receiver dependency HHI across transmitters, monthly")
    ax_b.set_ylabel("dependency HHI (0–1)")
    ax_b.legend(fontsize=7)

    td = gw[gw["phase"] == "transactional-data"].sort_values("date")
    x = pd.to_datetime(td["date"])
    ax_c.plot(x, td[cr4_tx], color=OKABE[0], lw=1.2, label="CR4 transmission")
    ax_c.plot(x, td[cr4_rx], color=OKABE[0], lw=1.2, ls="--", label="CR4 reception")
    ax_c.set_title("(c) weekly CR4, TD")
    ax_c.set_ylabel("share of volume")
    ax_c.legend(fontsize=7)

    tdm = nm[(nm["phase"] == "transactional-data")].dropna(subset=[top_in])
    if not tdm.empty:
        g = tdm.groupby("month")[top_in].quantile([0.25, 0.5, 0.75]).unstack()
        xm = pd.to_datetime(g.index)
        ax_d.fill_between(xm, g[0.25], g[0.75], color=OKABE[0], alpha=0.25,
                          lw=0, label="p25–p75")
        ax_d.plot(xm, g[0.5], color=OKABE[0], lw=1.4, label="median")
    ax_d.set_title("(d) top-counterparty share of receiver inflow, TD monthly")
    ax_d.set_ylabel("top transmitter share")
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
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for row, phase in enumerate(PHASES):
        win = qe[(qe["phase"] == phase) & (qe["quarter"].isin(window))]
        G = build_graph(win)
        ax_deg, ax_str = axes[row]
        _ccdf(ax_deg, [d for _, d in G.in_degree()], OKABE[0], "in-degree")
        _ccdf(ax_deg, [d for _, d in G.out_degree()], OKABE[3], "out-degree")
        ax_deg.set_title(f"{PHASE_SHORT[phase]} degree CCDF, {window[0]}–{window[-1]}")
        ax_deg.set_xlabel("degree (distinct counterparties)")
        ax_deg.set_ylabel("P(X ≥ x), share of orgs")
        ax_deg.legend(fontsize=8)
        _ccdf(ax_str, [s for _, s in G.in_degree(weight="w")], OKABE[0], "in-strength")
        _ccdf(ax_str, [s for _, s in G.out_degree(weight="w")], OKABE[3], "out-strength")
        ax_str.set_title(f"{PHASE_SHORT[phase]} strength CCDF, {window[0]}–{window[-1]}")
        ax_str.set_xlabel("strength (adjusted calls over the window)")
        ax_str.set_ylabel("P(X ≥ x), share of orgs")
        ax_str.legend(fontsize=8)
    fig.suptitle("Complementary CDFs over organisations, self-loops excluded "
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
        # Horizon K chosen to maximise cohorts x K.
        kmax = td.groupby(td[cohort_c].astype(str))[age_c].max()
        kmax = kmax[kmax.index.isin(cohorts)]
        K = max(range(1, int(kmax.max()) + 1), key=lambda k: k * int((kmax >= k).sum()))
        keep = kmax[kmax >= K].index
        p = (td[td[cohort_c].astype(str).isin(keep) & (td[age_c] <= K)]
             .groupby(age_c, as_index=False)[["n_at_risk", "n_alive", "n_active"]].sum())
        ax1.plot(p[age_c], p["n_alive"] / p["n_at_risk"], color="#222222", lw=2.2,
                 zorder=5, label=f"pooled survival, {len(keep)} cohorts balanced to "
                                 f"k={K}: active every quarter since entry")
        ax1.plot(p[age_c], p["n_active"] / p["n_at_risk"], color="#222222", lw=1.6,
                 ls=":", zorder=5,
                 label="pooled prevalence, same cohorts: active in that quarter "
                       "(re-entry allowed)")
        pooled = p
    sm = ScalarMappable(norm=norm, cmap=cmap)
    mid = len(cohorts) // 2
    ticks = [0, mid, len(cohorts) - 1]
    cbar = fig.colorbar(sm, ax=ax1, ticks=ticks)
    cbar.ax.set_yticklabels([cohorts[0], cohorts[mid], cohorts[-1]])
    cbar.set_label("entry cohort")
    if pooled is not None:
        h, lab = ax1.get_legend_handles_labels()
        h.append(Line2D([], [], color=cmap(norm(len(cohorts) // 2)), lw=1.3))
        lab.append("one cohort (colour = entry quarter)")
        ax1.legend(h, lab, fontsize=7, loc="lower left")
    ax1.set_title("TD edge survival by first-appearance cohort\n"
                  "(last cohort dropped: right-censored)")
    ax1.set_xlabel("quarters since first appearance")
    ax1.set_ylabel("share of the cohort's edges still present")
    ax1.set_ylim(0, 1.02)

    tq = tq[tq["quarter"] != "alltime"].copy()
    jac_c = _pick(tq, ["jaccard_prev", "edge_jaccard_prev", "jaccard_edges_prev",
                       "jaccard"], "net_temporal_quarter")
    for phase in PHASES:
        sub = tq[tq["phase"] == phase].dropna(subset=[jac_c]).sort_values("quarter")
        if sub.empty:
            continue
        x = pd.PeriodIndex(sub["quarter"], freq="Q").to_timestamp()
        ax2.plot(x, sub[jac_c], color=PHASE_COLOR[phase], lw=1.4, marker="o",
                 ms=3, label=PHASE_SHORT[phase])
    ax2.set_title("Quarter-on-quarter edge-set Jaccard similarity")
    ax2.set_xlabel("quarter")
    ax2.set_ylabel("|E_t ∩ E_{t-1}| / |E_t ∪ E_{t-1}|")
    ax2.set_ylim(0, 1.02)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for t in ax2.get_xticklabels():          # default locator ran the labels together
        t.set_rotation(30)
        t.set_ha("right")
    ax2.legend(fontsize=8)
    _save(fig, "n12_edge_survival.png")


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
    # transmitter and a receiver), summed here because a node carries one colour;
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
            log.warning("explorer: net_gravity_nodefit lacks %s — fit colouring skipped",
                        sorted(need - set(nf.columns)))
    else:
        log.info("explorer: no net_gravity_nodefit (run net_8_gravity.py) — the fit "
                 "colouring is omitted from the HTML")
    return attrs, expo, fit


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
    # Bank-type palette: the economically meaningful split the static maps cannot show
    # (n5 colours by Louvain community, which is topological, not institutional).
    BD_COLOR = {"B": "#D55E00", "D": "#0072B2"}      # brick-and-mortar / digital
    emax = max(expo.values()) if expo else 0.0

    drawn_nodes = set(backbone["transactional-data"]) | set(backbone["payment-initiation"])
    if not drawn_nodes:
        log.warning("explorer: no backbone nodes, skipping HTML")
        return
    smax = max(in_s.get(v, 0.0) + out_s.get(v, 0.0) for v in drawn_nodes)

    net = Network(height="900px", width="100%", directed=True,
                  cdn_resources="in_line", bgcolor="#ffffff", font_color="#222222")
    net.barnes_hut(gravity=-12000, central_gravity=0.3, spring_length=150,
                   spring_strength=0.01, damping=0.4, overlap=0)

    for v in sorted(drawn_nodes, key=str):
        name = names.get(v, str(v))
        s = in_s.get(v, 0.0) + out_s.get(v, 0.0)
        size = max(8.0, 45.0 * math.sqrt(s) / math.sqrt(max(smax, 1e-12)))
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
        dep = f"{sum((w / tot_in) ** 2 for w in inflow):.3f}" if tot_in > 0 else "n/a"
        a = A.get(v, {})
        bd = a.get("is_digital_D")
        bd = str(bd) if bd in ("B", "D") else None
        lines = [name]
        # institution identity first: the attribute layer added in net_6
        ident = []
        if a.get("segmento_tb"):
            ident.append(str(a["segmento_tb"]))
        if a.get("tcb"):
            ident.append(f"tcb {a['tcb']}")
        if bd:
            ident.append("digital" if bd == "D" else "brick-and-mortar")
        if ident:
            lines.append(" · ".join(ident))
        extra = []
        if a.get("sr"):
            extra.append(f"prudential {a['sr']}")
        if a.get("log_total_assets") is not None and np.isfinite(
                pd.to_numeric(a.get("log_total_assets"), errors="coerce") or np.nan):
            extra.append(f"log assets {float(a['log_total_assets']):.1f}")
        for flag, lab in (("is_coop", "cooperative"), ("has_ip", "payment institution"),
                          ("is_state_owned", "state-owned")):
            if a.get(flag) is True:
                extra.append(lab)
        if a.get("situacao") and str(a["situacao"]) != "A":
            extra.append(f"situacao {a['situacao']}")
        if extra:
            lines.append(" · ".join(extra))
        lines += [
            f"Roles — {' | '.join(roles)}",
            f"Out: {_human(out_s.get(v, 0.0))}   In: {_human(in_s.get(v, 0.0))}"
            f"   (adj calls, {window[0]}–{window[-1]}, both phases)",
            f"Top in: {_top_counterparties(Gall, v, names, 'in')}",
            f"Top out: {_top_counterparties(Gall, v, names, 'out')}",
            f"Dependency HHI (in): {dep}",
        ]
        if str(v) in expo:
            lines.append(
                f"Deposit-panel exposure: {expo[str(v)]:.2f} SD — one of the {len(expo)} "
                f"conglomerates carrying the identifying variation in section 10 "
                f"(a sample property, NOT an estimated effect)")
        f = fit.get(str(v))
        if f:
            per_role = "; ".join(
                f"as {role} {act:.0f} actual vs {pred:.1f} expected"
                for role, (act, pred) in sorted(f["roles"].items()))
            lines.append(
                f"Gravity fit gap: {f['gap']:+.1f} ties ({per_role}) — how far the "
                f"observable-attribute model misses this institution's partner count; "
                f"a property of the model, not of the bank")
        title = "\n".join(lines)
        net.add_node(str(v), label=_trunc(name, 20), title=title, size=size,
                     color=(BD_COLOR.get(bd) or GRAY), shape="dot")

    all_lw = [np.log1p(d["w"]) for phase in PHASES
              for _, _, d in backbone[phase].edges(data=True)]
    lo, hi = (min(all_lw), max(all_lw)) if all_lw else (0.0, 1.0)
    edge_rgba = {"transactional-data": "rgba(0,114,178,0.35)",
                 "payment-initiation": "rgba(230,159,0,0.45)"}
    for phase in PHASES:
        for u, v, d in backbone[phase].edges(data=True):
            width = 1.0 + 7.0 * (np.log1p(d["w"]) - lo) / max(hi - lo, 1e-12)
            title = (f"{names.get(u, str(u))} → {names.get(v, str(v))}\n"
                     f"{phase}: {_human(d['w'])} adjusted calls")
            net.add_edge(str(u), str(v), width=float(width),
                         color=edge_rgba[phase], title=title)

    # Colour schemes the viewer can switch between. Bank type is the default because
    # it is the split the paper is about; community is topological; exposure shows
    # where section 10's identifying variation actually sits (one unit dominates);
    # the fit gap shows where net_8's covariates-only model misses. The last two are
    # present only when their upstream stage has run.
    import json as _json
    cols_bd = {str(v): (BD_COLOR.get(str(A.get(v, {}).get("is_digital_D")) )or GRAY)
               for v in drawn_nodes}
    cols_comm = {str(v): color_of.get(v, GRAY) for v in drawn_nodes}
    NODATA = "#eeeeee"

    def _heat(x: float) -> str:
        t = 0.0 if emax <= 0 else min(max(x / emax, 0.0), 1.0)
        r = int(240 - 200 * t)
        g = int(240 - 210 * t)
        b = int(245 - 60 * t)
        return f"rgb({r},{g},{b})"

    cols_expo = {str(v): (_heat(expo.get(str(v), 0.0)) if str(v) in expo else NODATA)
                 for v in drawn_nodes}
    n_bd = sum(1 for v in drawn_nodes if str(A.get(v, {}).get("is_digital_D")) in ("B", "D"))

    # Fit gap: DIVERGING and symmetric about zero, because the sign is the whole
    # point (over- vs under-predicted) and a sequential ramp would hide it. The
    # limit is the largest absolute gap actually drawn, so the scale never implies
    # a range the data does not reach. Endpoints are Okabe-Ito bluish-green and
    # reddish-purple — deliberately NOT the blue/vermillion pair the bank-type
    # colouring uses, so a reader cannot confuse the two legends.
    FIT_UNDER, FIT_OVER = (0, 158, 115), (204, 121, 167)
    FIT_MID = (245, 245, 245)
    fit_drawn = {str(v): fit[str(v)]["gap"] for v in drawn_nodes if str(v) in fit}
    fit_lim = max((abs(g) for g in fit_drawn.values()), default=0.0)

    def _rgb(t: tuple[int, int, int]) -> str:
        return f"rgb({t[0]},{t[1]},{t[2]})"

    def _diverge(x: float) -> str:
        if fit_lim <= 0:
            return _rgb(FIT_MID)
        t = max(-1.0, min(1.0, x / fit_lim))
        end = FIT_UNDER if t < 0 else FIT_OVER
        a = abs(t)
        return _rgb(tuple(int(m + (e - m) * a) for m, e in zip(FIT_MID, end)))

    cols_fit = {str(v): (_diverge(fit_drawn[str(v)]) if str(v) in fit_drawn else NODATA)
                for v in drawn_nodes}

    html = net.generate_html(notebook=False)
    # vis-network inserts string titles as text: preserve our newlines
    html = html.replace(
        "</head>",
        "<title>Open Finance transmission network — interactive explorer</title>"
        "<style>div.vis-tooltip{white-space:pre-line;}"
        "#ofctl{font:13px system-ui,sans-serif;padding:8px 10px;border:1px solid #ddd;"
        "border-radius:6px;margin:8px 0;background:#fafafa;}"
        "#ofctl button{font:12px system-ui;margin-right:6px;padding:3px 9px;cursor:pointer;}"
        "#ofctl .sw{display:inline-block;width:11px;height:11px;border-radius:2px;"
        "margin:0 4px 0 12px;vertical-align:middle;}</style></head>")
    sw = '<span class="sw" style="background:%s"></span>'
    leg_bd = (f'{sw % BD_COLOR["B"]}brick-and-mortar{sw % BD_COLOR["D"]}digital'
              f'{sw % GRAY}unclassified ({len(drawn_nodes) - n_bd} of {len(drawn_nodes)})')
    leg_comm = ('<span style="margin-left:12px;color:#555">Louvain communities — a '
                'topological grouping, not an institutional one (seed 42)</span>')
    leg_expo = ('<span style="margin-left:12px;color:#555">darker = larger share of the '
                "identifying variation behind section 10; pale = not in the deposit "
                'panel</span>')
    schemes = {"bd": cols_bd, "comm": cols_comm, "expo": cols_expo}
    legends = {"bd": leg_bd, "comm": leg_comm, "expo": leg_expo}
    buttons = ("<button onclick=\"ofColour('bd')\">bank type</button>"
               "<button onclick=\"ofColour('comm')\">community</button>"
               "<button onclick=\"ofColour('expo')\">exposure</button>")
    note = ('Node size = adjusted call volume; edges are the disparity-filter backbone. '
            "Exposure shading marks the conglomerates that carry section 10's "
            'identifying variation — a property of the sample, not an estimated effect.')
    if fit_drawn:
        n_fit = len(fit_drawn)
        leg_fit = (
            f'{sw % _rgb(FIT_UNDER)}under-predicted'
            f'{sw % _rgb(FIT_MID)}on target'
            f'{sw % _rgb(FIT_OVER)}over-predicted'
            f'{sw % NODATA}no fit'
            f'<span style="margin-left:12px;color:#555">gap = expected − actual partner '
            f'count from the observable-attribute model, ±{fit_lim:.0f} ties '
            f'({n_fit} of {len(drawn_nodes)} nodes are in the transactional-data dyad '
            f'universe). This grades the MODEL, not the institution.</span>')
        schemes["fit"] = cols_fit
        legends["fit"] = leg_fit
        buttons += "<button onclick=\"ofColour('fit')\">gravity fit gap</button>"
        note += (' The fit-gap shading shows where a model built only from observable '
                 'attributes misses an institution\'s partner count; net_8 finds those '
                 'attributes explain little, so the gaps are large by construction and '
                 'are not predictions about any particular pair.')
    ctl = (
        '<div id="ofctl">'
        '<b>Colour nodes by:</b> '
        f'{buttons}'
        f'<span id="oflegend">{leg_bd}</span>'
        f'<div style="margin-top:6px;color:#555">{note}</div></div>'
        "<script>\n"
        f"const OFC = {_json.dumps(schemes)};\n"
        f"const OFLEG = {_json.dumps(legends)};\n"
        "function ofColour(k){\n"
        "  var m = OFC[k]; if(!m) return;\n"
        "  if(typeof nodes === 'undefined') return;\n"
        "  nodes.update(Object.keys(m).map(function(id){"
        "return {id: id, color: m[id]};}));\n"
        "  document.getElementById('oflegend').innerHTML = OFLEG[k];\n"
        "}\n"
        "</script>")
    html = html.replace("<body>", "<body>" + ctl, 1)
    # cdn_resources="in_line" inlines vis-network but still emits Bootstrap CDN tags for
    # the (unused) filter menu. Drop them so the file renders identically with no network.
    html = re.sub(r'\s*<(link|script)[^>]*cdn\.jsdelivr\.net[^>]*>(\s*</script>)?', "", html)
    # pyvis leaves an empty <h1> above the canvas; use it for a title and the key, since
    # a bare force-graph tells the reader nothing about what size or colour encode.
    header = (
        '<div style="font-family:Helvetica,Arial,sans-serif;max-width:1150px;'
        'margin:14px auto 4px;color:#222">'
        f'<h2 style="margin:0 0 4px;font-size:19px">Open Finance information-transmission '
        f'network — {window[0]}–{window[-1]}</h2>'
        f'<p style="margin:0;font-size:12.5px;line-height:1.45;color:#555">'
        f'Disparity-filter backbone (α={alpha:g}) of both bilateral phases. '
        'Node size ∝ √(in+out adjusted calls, both phases); node colour starts as '
        f'bank type and switches with the buttons above ({len(schemes)} schemes). '
        'Edge colour = phase: '
        '<b style="color:#0072B2">blue = transactional data</b>, '
        '<b style="color:#E69F00">orange = payment initiation</b>; width ∝ log volume; '
        'arrow points transmitter → receiver. Hover a node for its roles, in/out volume, '
        'top counterparties and inflow dependency HHI; hover an edge for its volume. '
        'Click a node to isolate its neighbourhood. Self-loops excluded.</p></div>')
    empty_h1 = r'<center>\s*<h1></h1>\s*</center>'
    html = re.sub(empty_h1, header, html, count=1)
    html = re.sub(empty_h1, "", html)          # pyvis emits the placeholder twice
    ext = re.findall(r'<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["\']https?://[^"\']+',
                     html)
    if ext:
        log.warning("explorer still references an external host — not fully offline: %s",
                    ext[:3])
    out = HTML_DIR / "net_explorer.html"
    out.write_text(html, encoding="utf-8")
    log.info("explorer written: %s (%d nodes, %d edges)", out, len(drawn_nodes),
             sum(backbone[p].number_of_edges() for p in PHASES))


# ------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="network figures n5-n12 + pyvis explorer")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT,
                    help="disparity-filter significance level (default 0.05)")
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["n5", "n6", "n7", "n8", "n9", "n10", "n11", "n12", "html"],
                    help="produce only the listed outputs (default: all)")
    args = ap.parse_args()
    todo = set(args.only) if args.only else \
        {"n5", "n6", "n7", "n8", "n9", "n10", "n11", "n12", "html"}

    _setup_logging()
    _guard_inputs()
    FIG.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)

    ew = _read("net_edges_week")
    _read("net_edges_month")  # guarded input; monthly grain not used by any figure
    qe = _read("net_edges_quarter")
    qe = qe[qe["quarter"] != "alltime"]
    nodes = _read("net_nodes")
    gw = _read("net_metrics_global_week")
    nm = _read("net_metrics_node_month")
    es = _read("net_edge_survival")
    tq = _read("net_temporal_quarter")
    names = dict(zip(nodes["org_id"], nodes["organisation"]))
    meso = meso_sum = None                      # optional: n7 orders by the stored core
    for nm_, tgt in (("net_meso_node_quarter", "meso"),
                     ("net_meso_summary_quarter", "meso_sum")):
        p = PROC / f"{nm_}.parquet"
        if p.exists():
            if tgt == "meso":
                meso = pd.read_parquet(p)
            else:
                meso_sum = pd.read_parquet(p)

    window = _complete_quarters(ew["date"])[-4:]
    log.info("latest 4 complete quarters: %s", window)
    if window != ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]:
        log.warning("window differs from the planned 2025Q3..2026Q2 — data changed?")

    if "n5" in todo:
        fig_network_map(qe, names, "transactional-data", window,
                        "n5_network_map_td.png", args.alpha)
    if "n6" in todo:
        fig_network_map(qe, names, "payment-initiation", window,
                        "n6_network_map_pi.png", args.alpha)
    if "n7" in todo:
        fig_adjacency_heatmap(ew, names, meso, meso_sum)
    if "n8" in todo:
        fig_flows_top(qe, names, window)
    if "n9" in todo:
        fig_temporal_maps(qe, names, args.alpha)
    if "n10" in todo:
        fig_concentration(gw, nm)
    if "n11" in todo:
        fig_degree_distributions(qe, window)
    if "n12" in todo:
        fig_edge_survival(es, tq)
    if "html" in todo:
        make_explorer(qe, names, window, args.alpha)
    log.info("done: %d outputs requested", len(todo))


if __name__ == "__main__":
    main()
