"""net_3_structure.py — structural metrics suite for the OF transmission network.

Author: Pedro Feijo de Moraes

Consumes the canonical network panels written by net_2_build.py (net_edges_week /
net_edges_month / net_edges_quarter + net_nodes) and computes the Part-3 structural
metrics on nx.DiGraph snapshots per (window, phase), weight = summed total_adj.
Self-loops are kept + flagged in the stored edge panels but EXCLUDED from every
graph metric here; a window's node set is exactly the endpoints of its surviving
edges. Weighted metrics use the `adj` weight (total x transmitter success share);
binary metrics (density, reciprocity, components, survival, Jaccard) use presence.

Outputs (processed/, dual CSV+Parquet):
    net_metrics_global_week      date, phase, n_nodes, n_edges, density, reciprocity,
                                 w_reciprocity, gwcc_share, gscc_share, assort_out_in,
                                 clustering_w, hhi_tx, hhi_rx, cr4_tx, cr4_rx, cr8_tx,
                                 cr8_rx, gini_out, gini_in
    net_metrics_global_quarter   quarter, phase, variant (baseline | ex_conglomerate |
                                 collapsed) + the same metric columns
    net_metrics_node_month       month, phase, org_id, degrees, strengths, pr_recv,
                                 pr_send, hub, authority, dep_hhi_in, dep_hhi_out,
                                 top_in_share, top_in_org, top_out_share, top_out_org
    net_metrics_node_quarter     quarter, phase, org_id, betweenness (dist=1/total_adj)
                                 — caveat: API calls are NOT relayed onward, so this is
                                 potential brokerage position only, never a headline
    net_meso_node_quarter        quarter (incl. "alltime"), phase, org_id, community,
                                 is_core, k_core (core_number of the undirected binary
                                 view of the same window graph)
    net_meso_summary_quarter     quarter (incl. "alltime"), phase, core_size,
                                 be_correlation, cvp_error_share, core_node_share,
                                 core_vol_share, core_touch_vol_share,
                                 core_size_strength, be_corr_strength, n_communities,
                                 modularity, nodf — core_node_share is core_size /
                                 n_nodes; core_vol_share the share of the window's
                                 adjusted volume on edges with BOTH endpoints in the
                                 fitted core; core_touch_vol_share the share on edges
                                 with AT LEAST ONE endpoint in it (so core_vol_share <=
                                 core_touch_vol_share always). All three share the fit's
                                 own denominator: total total_adj over the window's
                                 self-loop-free edges
    net_edge_dependency_quarter  quarter, phase, transmitter_id, receiver_id, w_adj,
                                 share_in, share_out, choke_flag (share_in > 0.5)
    net_removal_curve_quarter    quarter (incl. "alltime"), phase, strategy, k,
                                 removed_org, n_nodes_left, n_edges_left, gwcc_share,
                                 gscc_share, volume_share, recv_majority_hit,
                                 recv_majority_hit_share, volume_share_sd, gwcc_share_sd
                                 — caveat: nothing REROUTES when a node is deleted (see
                                 the removal caveat below), so this is exposure and
                                 topological fragmentation, never cascade propagation
    net_removal_summary_quarter  quarter (incl. "alltime"), phase, strategy,
                                 vol_at_risk_top1, vol_at_risk_top3, vol_at_risk_top5,
                                 k_half_volume, auc_gwcc, recv_majority_hit_top3
                                 — same caveat
    net_temporal_quarter         quarter, phase, n_nodes, n_edges, n_entry_nodes,
                                 n_entry_edges, n_final_exit_nodes, n_final_exit_edges,
                                 n_new_nodes, n_exit_nodes, n_new_edges, n_exit_edges,
                                 jaccard_prev — n_new_*/n_exit_* are adjacent-quarter
                                 CHURN (a re-activation counts as new again);
                                 n_entry_*/n_final_exit_* are TRUE first-ever / last-ever
                                 appearances, counted once per node or edge. See
                                 build_temporal: conflating them overstates entry
    net_temporal_summary         phase, densification_slope, densification_r2
    net_edge_survival            phase, cohort_quarter, k, n_at_risk, n_active,
                                 active_share, n_alive, survival_share

Units: HHI and CR4/CR8 are SHARES in [0, 1] (not x10,000 / x100 as in panel_3 — the
network report normalises everything to shares). Gini is computed over all window-
active nodes, zeros included (pure receivers have zero out-strength and vice versa).
The `quarter` grain uses the literal string "alltime" for whole-sample rows. Every
stochastic call is seeded (seed=42). Eigenvector centrality is intentionally absent:
the digraph is not strongly connected and PageRank is the damped fix.

Removal caveat (the analogue of the betweenness caveat above, and just as binding):
this network carries BILATERAL API pulls, not routed traffic. Deleting a node measures
EXPOSURE — how much shared volume sits behind that institution — and TOPOLOGICAL
FRAGMENTATION of what is left. It never measures rerouting failure or cascade
propagation: nothing reroutes when a node dies, because nothing was being routed. A
receiver that loses its transmitter simply loses that data; it does not shed load onto
a substitute inside this graph. Read net_removal_* as volume-at-risk, never as a
contagion or systemic-cascade result.

Naming: "variant" (baseline | ex_conglomerate | collapsed) is the SPECIFICATION
robustness dimension; "strategy" and the net_removal_* panels are node deletion. The
two vocabularies are deliberately kept apart — nothing here is called "robustness".

Usage (from Open-Finance/Code/Open_Fin/, after net_2_build.py):
    python Open_Finance_Competition/net_3_structure.py
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import time
import warnings
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths                          # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402

import networkx as nx   # noqa: E402
import numpy as np      # noqa: E402
import pandas as pd     # noqa: E402

PROC = paths.PROCESSED
BILATERAL_PHASES = ("transactional-data", "payment-initiation")
VARIANTS = ("baseline", "ex_conglomerate", "collapsed")
SEED = 42
log = logging.getLogger("net_structure")

GLOBAL_METRIC_COLS = [
    "n_nodes", "n_edges", "density", "reciprocity", "w_reciprocity", "gwcc_share",
    "gscc_share", "assort_out_in", "clustering_w", "hhi_tx", "hhi_rx", "cr4_tx",
    "cr4_rx", "cr8_tx", "cr8_rx", "gini_out", "gini_in",
]
NODE_MONTH_COLS = [
    "month", "phase", "org_id", "in_degree", "out_degree", "in_strength",
    "out_strength", "pr_recv", "pr_send", "hub", "authority", "dep_hhi_in",
    "dep_hhi_out", "top_in_share", "top_in_org", "top_out_share", "top_out_org",
]

REMOVAL_STRATEGIES = ("out_strength", "total_strength", "pagerank_send", "core_first",
                      "random")
REMOVAL_K_MAX = 30          # cap on removal depth; K = min(this, n_nodes - 2)
REMOVAL_N_DRAWS = 100       # draws averaged for the `random` strategy
REMOVAL_CURVE_COLS = [
    "quarter", "phase", "strategy", "k", "removed_org", "n_nodes_left", "n_edges_left",
    "gwcc_share", "gscc_share", "volume_share", "recv_majority_hit",
    "recv_majority_hit_share", "volume_share_sd", "gwcc_share_sd",
]
REMOVAL_SUMMARY_COLS = [
    "quarter", "phase", "strategy", "vol_at_risk_top1", "vol_at_risk_top3",
    "vol_at_risk_top5", "k_half_volume", "auc_gwcc", "recv_majority_hit_top3",
]


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_structure.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


# ---------------------------------------------------------------------------
# Loading / preparation
# ---------------------------------------------------------------------------

def _load(name: str) -> pd.DataFrame | None:
    """Load a processed panel (parquet preferred) and normalise `date` to ISO strings."""
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            return df
    return None


def _as_bool(s: pd.Series) -> pd.Series:
    """Robust bool coercion: a CSV round-trip stores flags as 'True'/'False' strings."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))


def _prep_edges(df: pd.DataFrame, grain_col: str, name: str) -> pd.DataFrame:
    """Validate one edge panel, drop self-loops, keep only the columns net_3 uses."""
    need = {grain_col, "phase", "transmitter_id", "receiver_id", "total_adj",
            "self_loop", "same_conglomerate"}
    missing = need - set(df.columns)
    if missing:
        log.error("%s is missing columns %s — run net_2_build.py first.", name, sorted(missing))
        raise SystemExit(2)
    df = df[df["phase"].isin(BILATERAL_PHASES)].copy()
    df[grain_col] = df[grain_col].astype(str)
    df["self_loop"] = _as_bool(df["self_loop"])
    df["same_conglomerate"] = _as_bool(df["same_conglomerate"])
    df["total_adj"] = pd.to_numeric(df["total_adj"], errors="coerce")
    n_na = int(df["total_adj"].isna().sum())
    if n_na:
        log.error("%s: %d NaN total_adj values — net_2 should impute success_share=1.", name, n_na)
        raise SystemExit(2)
    n_loops = int(df["self_loop"].sum())
    keep = df.loc[~df["self_loop"],
                  [grain_col, "phase", "transmitter_id", "receiver_id",
                   "total_adj", "same_conglomerate"]].reset_index(drop=True)
    log.info("%s: %d rows kept (%d self-loop rows excluded from all graph metrics)",
             name, len(keep), n_loops)
    return keep


def _conglomerate_map(nodes: pd.DataFrame) -> dict:
    """org_id -> 'cg:<cnpj_root>' for mapped orgs; unmapped orgs stay themselves.

    The 'cg:' prefix keeps collapsed node ids from ever colliding with an org_id.
    """
    if "cnpj_root" not in nodes.columns:
        log.warning("net_nodes has no cnpj_root column — collapsed variant == baseline")
        return {}
    out: dict = {}
    for org, root in nodes[["org_id", "cnpj_root"]].itertuples(index=False):
        if pd.isna(root):
            continue
        s = str(root).strip()
        if s.endswith(".0"):                       # float-typed CSV round-trip
            s = s[:-2]
        if s and s.lower() not in ("nan", "none"):
            out[org] = f"cg:{s}"
    log.info("conglomerate map: %d of %d orgs carry a cnpj_root", len(out), len(nodes))
    return out


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _window_agg(g: pd.DataFrame) -> pd.DataFrame:
    """Collapse a window's rows to unique directed edges with summed adj weight."""
    return g.groupby(["transmitter_id", "receiver_id"], as_index=False)["total_adj"].sum()


def _digraph(g: pd.DataFrame) -> nx.DiGraph:
    """DiGraph from unique (transmitter_id, receiver_id, total_adj) rows, no self-loops."""
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        (t, r, float(w))
        for t, r, w in g[["transmitter_id", "receiver_id", "total_adj"]].itertuples(index=False))
    return G


def _gini(values: np.ndarray) -> float:
    """Gini coefficient of a non-negative vector (zeros included)."""
    v = np.sort(np.asarray(values, dtype=float))
    n = v.size
    s = float(v.sum())
    if n == 0 or s <= 0:
        return float("nan")
    cum = np.cumsum(v)
    return float((n + 1 - 2.0 * (cum.sum() / s)) / n)


def _conc_block(strength: pd.Series, side: str) -> dict:
    """HHI / CR4 / CR8 of one side's strength shares — all as shares in [0, 1]."""
    tot = float(strength.sum())
    if tot <= 0:
        return {f"hhi_{side}": float("nan"), f"cr4_{side}": float("nan"),
                f"cr8_{side}": float("nan")}
    sh = np.sort(strength.to_numpy(dtype=float) / tot)[::-1]
    return {f"hhi_{side}": float((sh ** 2).sum()),
            f"cr4_{side}": float(sh[:4].sum()),
            f"cr8_{side}": float(sh[:8].sum())}


# ---------------------------------------------------------------------------
# Global scalar metrics (weekly baseline; quarterly robustness variants)
# ---------------------------------------------------------------------------

def _global_metrics(g: pd.DataFrame) -> dict:
    """All net_metrics_global_* metric columns for one window's unique edge frame."""
    G = _digraph(g)
    n, m = G.number_of_nodes(), G.number_of_edges()
    nodes = sorted(G.nodes)
    out_full = g.groupby("transmitter_id")["total_adj"].sum().reindex(nodes).fillna(0.0)
    in_full = g.groupby("receiver_id")["total_adj"].sum().reindex(nodes).fillna(0.0)

    # Weighted reciprocity (Squartini et al. 2013): sum over ordered pairs of
    # min(w_ij, w_ji) / sum of w_ij — the reversed self-merge covers every ordered
    # pair with a present edge; absent reverse edges contribute min(w, 0) = 0.
    rev = g[["transmitter_id", "receiver_id", "total_adj"]].rename(columns={
        "transmitter_id": "receiver_id", "receiver_id": "transmitter_id",
        "total_adj": "w_rev"})
    mrg = g[["transmitter_id", "receiver_id", "total_adj"]].merge(
        rev, on=["transmitter_id", "receiver_id"], how="left")
    w_sum = float(mrg["total_adj"].sum())
    w_rec = (float(np.minimum(mrg["total_adj"].to_numpy(),
                              mrg["w_rev"].fillna(0.0).to_numpy()).sum()) / w_sum
             if w_sum > 0 else float("nan"))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            assort = float(nx.degree_assortativity_coefficient(G, x="out", y="in"))
        except Exception:
            assort = float("nan")

    rec = {
        "n_nodes": n,
        "n_edges": m,
        "density": float(nx.density(G)),
        "reciprocity": float(nx.overall_reciprocity(G)),
        "w_reciprocity": w_rec,
        "gwcc_share": len(max(nx.weakly_connected_components(G), key=len)) / n,
        "gscc_share": len(max(nx.strongly_connected_components(G), key=len)) / n,
        "assort_out_in": assort,
        "clustering_w": float(nx.average_clustering(G, weight="weight")),
        "gini_out": _gini(out_full.to_numpy()),
        "gini_in": _gini(in_full.to_numpy()),
    }
    rec.update(_conc_block(out_full, "tx"))
    rec.update(_conc_block(in_full, "rx"))
    return rec


def build_global_week(ew: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (d, ph), g in ew.groupby(["date", "phase"], sort=True):
        rec = {"date": d, "phase": ph}
        rec.update(_global_metrics(_window_agg(g)))
        rows.append(rec)
    df = pd.DataFrame(rows)[["date", "phase"] + GLOBAL_METRIC_COLS]
    log.info("net_metrics_global_week: %d (week, phase) snapshots", len(df))
    return df


def _variant_edges(g: pd.DataFrame, variant: str, cg_map: dict) -> pd.DataFrame:
    if variant == "baseline":
        return _window_agg(g)
    if variant == "ex_conglomerate":
        return _window_agg(g[~g["same_conglomerate"]])
    # collapsed: contract mapped orgs onto their cnpj_root node; unmapped orgs stay
    # themselves; edges turned into self-loops by the contraction (intra-conglomerate
    # traffic) are dropped, consistent with the self-loop doctrine.
    c = g[["transmitter_id", "receiver_id", "total_adj"]].copy()
    c["transmitter_id"] = c["transmitter_id"].map(lambda o: cg_map.get(o, o))
    c["receiver_id"] = c["receiver_id"].map(lambda o: cg_map.get(o, o))
    c = _window_agg(c)
    return c[c["transmitter_id"] != c["receiver_id"]].reset_index(drop=True)


def build_global_quarter(eq: pd.DataFrame, cg_map: dict) -> pd.DataFrame:
    rows = []
    for (q, ph), g in eq.groupby(["quarter", "phase"], sort=True):
        for variant in VARIANTS:
            gv = _variant_edges(g, variant, cg_map)
            if gv.empty:
                log.warning("variant %s empty for (%s, %s) — row skipped", variant, q, ph)
                continue
            rec = {"quarter": q, "phase": ph, "variant": variant}
            rec.update(_global_metrics(gv))
            rows.append(rec)
    df = pd.DataFrame(rows)[["quarter", "phase", "variant"] + GLOBAL_METRIC_COLS]
    log.info("net_metrics_global_quarter: %d (quarter, phase, variant) rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Node-level monthly metrics
# ---------------------------------------------------------------------------

def _dependency(g: pd.DataFrame, node_col: str, cpty_col: str) -> dict:
    """Per node: HHI of its counterparty portfolio + top counterparty share and id.

    node_col='receiver_id' gives the inflow portfolio across transmitters
    (dep_hhi_in); node_col='transmitter_id' the outflow portfolio (dep_hhi_out).
    Zero-flow portfolios (all-adj-zero edges) yield NaN shares and a null top org.
    """
    out: dict = {}
    for o, sub in g.groupby(node_col):
        tot = float(sub["total_adj"].sum())
        if tot <= 0:
            out[o] = (float("nan"), float("nan"), None)
            continue
        sub = sub.sort_values(["total_adj", cpty_col], ascending=[False, True])
        sh = sub["total_adj"].to_numpy(dtype=float) / tot
        out[o] = (float((sh ** 2).sum()), float(sh[0]), sub.iloc[0][cpty_col])
    return out


def build_node_month(em: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mth, ph), g0 in em.groupby(["month", "phase"], sort=True):
        g = _window_agg(g0)
        G = _digraph(g)
        pr_recv = nx.pagerank(G, alpha=0.85, weight="weight")
        pr_send = nx.pagerank(G.reverse(copy=True), alpha=0.85, weight="weight")
        for name, pr in (("pr_recv", pr_recv), ("pr_send", pr_send)):
            s = sum(pr.values())
            assert abs(s - 1.0) <= 1e-6, f"{name} sums to {s:.8f} in ({mth}, {ph})"
        try:
            hub, auth = nx.hits(G, max_iter=1000, tol=1e-10)
        except Exception as exc:                    # non-convergence -> NaN columns
            log.warning("HITS did not converge for (%s, %s): %s — hub/authority = NaN",
                        mth, ph, exc)
            hub, auth = {}, {}
        indeg, outdeg = dict(G.in_degree()), dict(G.out_degree())
        in_s = g.groupby("receiver_id")["total_adj"].sum()
        out_s = g.groupby("transmitter_id")["total_adj"].sum()
        dep_in = _dependency(g, "receiver_id", "transmitter_id")
        dep_out = _dependency(g, "transmitter_id", "receiver_id")
        nan3 = (float("nan"), float("nan"), None)
        for o in sorted(G.nodes):
            di, do = dep_in.get(o, nan3), dep_out.get(o, nan3)
            rows.append({
                "month": mth, "phase": ph, "org_id": o,
                "in_degree": int(indeg.get(o, 0)),
                "out_degree": int(outdeg.get(o, 0)),
                "in_strength": float(in_s.get(o, 0.0)),
                "out_strength": float(out_s.get(o, 0.0)),
                "pr_recv": float(pr_recv[o]),
                "pr_send": float(pr_send[o]),
                "hub": float(hub.get(o, float("nan"))),
                "authority": float(auth.get(o, float("nan"))),
                "dep_hhi_in": di[0], "dep_hhi_out": do[0],
                "top_in_share": di[1], "top_in_org": di[2],
                "top_out_share": do[1], "top_out_org": do[2],
            })
    df = pd.DataFrame(rows)[NODE_MONTH_COLS]
    log.info("net_metrics_node_month: %d (month, phase, org) rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Quarterly betweenness
# ---------------------------------------------------------------------------

def build_node_quarter(eq: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (q, ph), g in eq.groupby(["quarter", "phase"], sort=True):
        G = _digraph(_window_agg(g))
        # dist = 1/weight so heavy edges are short. Zero-adj edges (a transmitter whose
        # whole window was HTTP 500s) must be REMOVED, not given dist = inf: infinite
        # lengths make every unreachable pair tie at inf == inf inside Brandes, which
        # corrupts the predecessor DAG, blows up the path counts sigma, and returns
        # values orders of magnitude outside [0, 1] with the ranking scrambled.
        zero_w = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] <= 0]
        if zero_w:
            G.remove_edges_from(zero_w)
            log.info("betweenness (%s, %s): dropped %d zero-adjusted-weight edge(s)",
                     q, ph, len(zero_w))
        for _, _, d in G.edges(data=True):
            d["dist"] = 1.0 / d["weight"]
        t0 = time.perf_counter()
        bt = nx.betweenness_centrality(G, weight="dist")
        log.info("betweenness (%s, %s): %d nodes / %d edges in %.1fs",
                 q, ph, G.number_of_nodes(), G.number_of_edges(), time.perf_counter() - t0)
        rows.extend({"quarter": q, "phase": ph, "org_id": o, "betweenness": float(b)}
                    for o, b in sorted(bt.items()))
    df = pd.DataFrame(rows)[["quarter", "phase", "org_id", "betweenness"]]
    log.info("net_metrics_node_quarter: %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Meso structure: communities, core-periphery, nestedness
# ---------------------------------------------------------------------------

def _assert_louvain_directed() -> None:
    """Runtime guard: louvain_communities must accept a DiGraph (directed modularity)."""
    toy = nx.DiGraph()
    toy.add_weighted_edges_from([("a", "b", 1.0), ("b", "c", 2.0), ("c", "a", 3.0)])
    comms = nx.community.louvain_communities(toy, weight="weight", seed=SEED)
    got = {n for c in comms for n in c}
    assert got == {"a", "b", "c"}, "louvain_communities failed on a 3-node toy DiGraph"


def _cp_corr(xc: np.ndarray, xss: float, core_mask: np.ndarray,
             iu0: np.ndarray, iu1: np.ndarray) -> float:
    """Pearson corr between observed off-diagonal ties and the ideal CP pattern.

    Ideal pattern (Borgatti-Everett): pair (i, j) should be tied iff i or j is in
    the core. Returns -inf on degenerate (zero-variance) patterns so the sweep
    never selects them.
    """
    ideal = (core_mask[iu0] | core_mask[iu1]).astype(float)
    yc = ideal - ideal.mean()
    yss = float((yc * yc).sum())
    if xss <= 0 or yss <= 0:
        return float("-inf")
    return float((xc * yc).sum() / math.sqrt(xss * yss))


def _be_fit(As: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, float]:
    """Borgatti-Everett discrete core-periphery fit on the symmetrized binary graph.

    Sweep core sizes k = 1..n-1 down the given node ordering, score each prefix by
    the correlation with the ideal CP pattern, keep the best k, then run ONE pass
    of single-node swaps (flip any node across the boundary when it improves the
    correlation). Returns (core mask, best correlation).
    """
    n = As.shape[0]
    if n < 3:
        return np.zeros(n, dtype=bool), float("nan")
    iu0, iu1 = np.triu_indices(n, k=1)
    x = As[iu0, iu1].astype(float)
    xc = x - x.mean()
    xss = float((xc * xc).sum())
    best_corr, best_mask = float("-inf"), None
    for k in range(1, n):
        mask = np.zeros(n, dtype=bool)
        mask[order[:k]] = True
        c = _cp_corr(xc, xss, mask, iu0, iu1)
        if c > best_corr:
            best_corr, best_mask = c, mask
    if best_mask is None or not math.isfinite(best_corr):
        return np.zeros(n, dtype=bool), float("nan")
    mask = best_mask
    for i in order:                                  # one refinement pass
        trial = mask.copy()
        trial[i] = not trial[i]
        if 0 < int(trial.sum()) < n:
            c = _cp_corr(xc, xss, trial, iu0, iu1)
            if c > best_corr + 1e-12:
                best_corr, mask = c, trial
    return mask, float(best_corr)


def _cvp_error_share(Ad: np.ndarray, core_mask: np.ndarray) -> float:
    """Craig-von Peter error score of a CP partition on the DIRECTED binary graph.

    Violations:
      1. missing core-core links       — every ordered core pair (i != j) should link
      2. present periphery-periphery   — no ordered periphery pair should link
      3. core nodes with no out-link to ANY periphery node
      4. core nodes with no in-link from ANY periphery node
    Denominator convention: one check per ordered core-core pair (k(k-1)), one per
    ordered periphery-periphery pair (p(p-1)), plus one out-coverage and one
    in-coverage check per core node (2k):  denom = k(k-1) + p(p-1) + 2k.
    Diagonals never enter (self-loops are excluded upstream).
    """
    k = int(core_mask.sum())
    n = Ad.shape[0]
    p = n - k
    denom = k * (k - 1) + p * (p - 1) + 2 * k
    if k == 0 or denom == 0:
        return float("nan")
    core = np.where(core_mask)[0]
    peri = np.where(~core_mask)[0]
    missing_cc = k * (k - 1) - int(Ad[np.ix_(core, core)].sum())
    present_pp = int(Ad[np.ix_(peri, peri)].sum())
    no_out = int((Ad[np.ix_(core, peri)].sum(axis=1) == 0).sum())
    no_in = int((Ad[np.ix_(peri, core)].sum(axis=0) == 0).sum())
    return (missing_cc + present_pp + no_out + no_in) / denom


def _nodf(M: np.ndarray) -> float:
    """NODF (Almeida-Neto et al. 2008) on the binary transmitter x receiver incidence.

    Rows and columns sorted by marginal totals desc. For each ordered pair (i above
    j) the paired overlap |N_i ∩ N_j| / |N_j| counts ONLY when the fill strictly
    decreases (|N_j| < |N_i|), else 0. NODF = 100 * mean over all row pairs and all
    column pairs; in [0, 100], NaN when no pairs exist.
    """
    if M.size == 0:
        return float("nan")
    B = M.astype(bool)
    B = B[np.argsort(-B.sum(axis=1), kind="stable")]
    B = B[:, np.argsort(-B.sum(axis=0), kind="stable")]

    def _axis(bx: np.ndarray) -> tuple[float, int]:
        fills = bx.sum(axis=1)
        nr = bx.shape[0]
        tot = 0.0
        for i in range(nr - 1):
            for j in range(i + 1, nr):
                if 0 < fills[j] < fills[i]:
                    tot += float((bx[i] & bx[j]).sum()) / float(fills[j])
        return tot, nr * (nr - 1) // 2

    s_r, p_r = _axis(B)
    s_c, p_c = _axis(B.T)
    return 100.0 * (s_r + s_c) / (p_r + p_c) if (p_r + p_c) else float("nan")


def _meso_one(label: str, ph: str, g: pd.DataFrame) -> tuple[list[dict], dict]:
    """Communities + CP fit + nestedness + core volume shares for one window graph.

    One (quarter-or-alltime, phase) window. The core volume shares are computed on the
    SAME window-aggregated edge frame the CP fit ran on, so their denominator is the
    window's total adjusted volume over self-loop-free edges and they are internally
    consistent with core_size / the is_core flags written to net_meso_node_quarter.
    """
    nodes = sorted(set(g["transmitter_id"]) | set(g["receiver_id"]))
    n = len(nodes)
    idx = {o: i for i, o in enumerate(nodes)}
    W = np.zeros((n, n))
    Ad = np.zeros((n, n), dtype=bool)
    for t, r, w in g[["transmitter_id", "receiver_id", "total_adj"]].itertuples(index=False):
        W[idx[t], idx[r]] = float(w)
        # A TIE IS PRESENCE OF THE RELATIONSHIP, not positive adjusted volume. Deriving
        # the binary matrix as W > 0 would erase every transmitter-window whose calls
        # were all HTTP 500s (total_adj == 0 but the relationship exists and is counted
        # by density, reciprocity, components and Louvain in this same function), leaving
        # such nodes isolated for the core-periphery and nestedness fits only.
        Ad[idx[t], idx[r]] = True
    As = Ad | Ad.T
    G = _digraph(g)

    comms = nx.community.louvain_communities(G, weight="weight", seed=SEED)
    comms = sorted((sorted(c) for c in comms), key=lambda c: (-len(c), c[0]))
    label_of = {o: i for i, c in enumerate(comms) for o in c}
    modularity = float(nx.community.modularity(G, comms, weight="weight"))

    order_deg = np.argsort(-As.sum(axis=1), kind="stable")       # total degree desc
    mask_deg, corr_deg = _be_fit(As, order_deg)
    order_str = np.argsort(-(W.sum(axis=0) + W.sum(axis=1)), kind="stable")
    mask_str, corr_str = _be_fit(As, order_str)                  # strength robustness
    cvp = _cvp_error_share(Ad, mask_deg) if mask_deg.any() else float("nan")

    tx = np.where(Ad.sum(axis=1) > 0)[0]
    rx = np.where(Ad.sum(axis=0) > 0)[0]
    nodf = _nodf(Ad[np.ix_(tx, rx)])

    # k-core: core_number on the UNDIRECTED BINARY view of the same window graph, so a
    # tie counts once regardless of direction or adjusted volume (a continuous ordinal
    # complement to the binary is_core flag from the Borgatti-Everett fit).
    k_core = nx.core_number(nx.Graph(G))

    # How much VOLUME the fitted core carries, on exactly the edge set the fit ran on
    # (window-aggregated, self-loop-free), so the shares are internally consistent with
    # core_size. W already holds those weights, so this is pure array arithmetic — no
    # graph is rebuilt and no panel re-read. Zero-volume windows give NaN shares rather
    # than a 0/0; core_node_share stays defined because n > 0 whenever edges exist.
    core_i = np.where(mask_deg)[0]
    peri_i = np.where(~mask_deg)[0]
    vol_tot = float(W.sum())
    if vol_tot > 0:
        core_vol = float(W[np.ix_(core_i, core_i)].sum()) / vol_tot
        # "touches the core" = total minus the periphery-periphery block, which is the
        # complement of "at least one endpoint in the core" over the same denominator.
        touch_vol = 1.0 - float(W[np.ix_(peri_i, peri_i)].sum()) / vol_tot
    else:
        core_vol = touch_vol = float("nan")

    node_rows = [{"quarter": label, "phase": ph, "org_id": o,
                  "community": int(label_of[o]), "is_core": bool(mask_deg[idx[o]]),
                  "k_core": int(k_core.get(o, 0))}
                 for o in nodes]
    summary = {"quarter": label, "phase": ph,
               "core_size": int(mask_deg.sum()), "be_correlation": corr_deg,
               "cvp_error_share": cvp,
               "core_node_share": float(mask_deg.sum()) / n if n else float("nan"),
               "core_vol_share": core_vol, "core_touch_vol_share": touch_vol,
               "core_size_strength": int(mask_str.sum()), "be_corr_strength": corr_str,
               "n_communities": len(comms), "modularity": modularity, "nodf": nodf}
    return node_rows, summary


def build_meso(eq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    _assert_louvain_directed()                       # guard BEFORE any real graph
    node_rows: list[dict] = []
    sum_rows: list[dict] = []
    for (q, ph), g in eq.groupby(["quarter", "phase"], sort=True):
        nr, sr = _meso_one(q, ph, _window_agg(g))
        node_rows.extend(nr)
        sum_rows.append(sr)
    for ph, g in eq.groupby("phase", sort=True):     # whole-sample rows
        nr, sr = _meso_one("alltime", ph, _window_agg(g))
        node_rows.extend(nr)
        sum_rows.append(sr)
    node_df = pd.DataFrame(node_rows)[["quarter", "phase", "org_id", "community",
                                       "is_core", "k_core"]]
    sum_df = pd.DataFrame(sum_rows)[[
        "quarter", "phase", "core_size", "be_correlation", "cvp_error_share",
        "core_node_share", "core_vol_share", "core_touch_vol_share",
        "core_size_strength", "be_corr_strength", "n_communities", "modularity", "nodf"]]
    log.info("net_meso_node_quarter: %d rows; net_meso_summary_quarter: %d rows",
             len(node_df), len(sum_df))
    return node_df, sum_df


# ---------------------------------------------------------------------------
# Edge dependency / choke points
# ---------------------------------------------------------------------------

def build_edge_dependency(eq: pd.DataFrame) -> pd.DataFrame:
    dep = (eq.groupby(["quarter", "phase", "transmitter_id", "receiver_id"],
                      as_index=False)["total_adj"].sum()
           .rename(columns={"total_adj": "w_adj"}))
    infl = dep.groupby(["quarter", "phase", "receiver_id"])["w_adj"].transform("sum")
    outf = dep.groupby(["quarter", "phase", "transmitter_id"])["w_adj"].transform("sum")
    dep["share_in"] = dep["w_adj"] / infl.replace(0.0, np.nan)
    dep["share_out"] = dep["w_adj"] / outf.replace(0.0, np.nan)
    dep["choke_flag"] = dep["share_in"] > 0.5        # NaN share -> False
    dep = dep[["quarter", "phase", "transmitter_id", "receiver_id",
               "w_adj", "share_in", "share_out", "choke_flag"]]
    log.info("net_edge_dependency_quarter: %d rows (%d choke edges)",
             len(dep), int(dep["choke_flag"].sum()))
    return dep


# ---------------------------------------------------------------------------
# Node-removal exposure
# ---------------------------------------------------------------------------

def _removal_metrics(H: nx.DiGraph, tx_i: np.ndarray, rx_i: np.ndarray, w: np.ndarray,
                     in_intact: np.ndarray, recv_mask: np.ndarray, vol_intact: float,
                     alive: np.ndarray) -> tuple:
    """Surviving-graph metrics for ``H`` (the intact graph minus the deleted nodes).

    ``H`` is a working copy the caller mutates with remove_node between steps — far
    cheaper than rebuilding a DiGraph per k — and ``alive`` is the matching boolean
    mask over the window's node index, used for the numpy volume/inflow arithmetic.
    Returns (n_nodes_left, n_edges_left, gwcc_share, gscc_share, volume_share,
    recv_majority_hit) in that fixed order — the caller packs them into rows or
    averages them across random draws.

    Components are recomputed on the SURVIVING node set, so a node that loses every
    counterparty stays in the denominator as its own singleton component; the shares
    mirror _global_metrics exactly (largest component / node count), only with a node
    set that can now contain isolates.
    """
    em = alive[tx_i] & alive[rx_i]
    n_left = H.number_of_nodes()
    inflow = np.bincount(rx_i[em], weights=w[em], minlength=alive.size)
    hit = int((alive & recv_mask & (inflow < 0.5 * in_intact)).sum())
    return (n_left,
            H.number_of_edges(),
            len(max(nx.weakly_connected_components(H), key=len)) / n_left,
            len(max(nx.strongly_connected_components(H), key=len)) / n_left,
            float(w[em].sum()) / vol_intact,
            hit)


def _removal_one(label: str, ph: str, g: pd.DataFrame, core_ids: set) -> list[dict]:
    """Removal curves for one (quarter-or-alltime, phase) window-aggregated graph."""
    nodes_l = sorted(set(g["transmitter_id"]) | set(g["receiver_id"]))
    n = len(nodes_l)
    K = min(REMOVAL_K_MAX, n - 2)
    if K < 1:
        log.warning("removal (%s, %s): only %d node(s) — window skipped", label, ph, n)
        return []
    idx = {o: i for i, o in enumerate(nodes_l)}
    tx_i = np.fromiter((idx[t] for t in g["transmitter_id"]), dtype=np.int64, count=len(g))
    rx_i = np.fromiter((idx[r] for r in g["receiver_id"]), dtype=np.int64, count=len(g))
    w = g["total_adj"].to_numpy(dtype=float)
    vol_intact = float(w.sum())
    if vol_intact <= 0:
        log.warning("removal (%s, %s): zero adjusted volume — window skipped", label, ph)
        return []
    in_intact = np.bincount(rx_i, weights=w, minlength=n)
    out_intact = np.bincount(tx_i, weights=w, minlength=n)
    # A "receiver" is a node that actually pulled positive adjusted volume intact —
    # a zero-inflow node can never fall below half of zero, so including it would only
    # dilute recv_majority_hit_share.
    recv_mask = in_intact > 0
    n_recv = int(recv_mask.sum())

    G = _digraph(g)
    pr_send = nx.pagerank(G.reverse(copy=True), alpha=0.85, weight="weight")
    pr = np.array([pr_send[o] for o in nodes_l], dtype=float)

    def _rank(key: np.ndarray) -> list[int]:
        """Node indices by descending key, org_id ascending as the tie-break."""
        return sorted(range(n), key=lambda i: (-float(key[i]), nodes_l[i]))

    tot_str = out_intact + in_intact
    by_str = _rank(tot_str)
    core_set = {idx[o] for o in core_ids if o in idx}
    if not core_set:
        log.warning("removal (%s, %s): no is_core members found in net_meso_node_quarter"
                    " — core_first degenerates to total_strength", label, ph)
    orders = {
        "out_strength": _rank(out_intact),
        "total_strength": by_str,
        "pagerank_send": _rank(pr),
        "core_first": ([i for i in by_str if i in core_set]
                       + [i for i in by_str if i not in core_set]),
    }

    rows: list[dict] = []
    base = {"quarter": label, "phase": ph}
    for strat, order in orders.items():
        alive = np.ones(n, dtype=bool)
        H = G.copy()
        for k in range(K + 1):
            if k:
                alive[order[k - 1]] = False
                H.remove_node(nodes_l[order[k - 1]])
            nl, ne, gwcc, gscc, vol, hit = _removal_metrics(
                H, tx_i, rx_i, w, in_intact, recv_mask, vol_intact, alive)
            rows.append({**base, "strategy": strat, "k": k,
                         "removed_org": nodes_l[order[k - 1]] if k else None,
                         "n_nodes_left": nl, "n_edges_left": float(ne),
                         "gwcc_share": gwcc, "gscc_share": gscc, "volume_share": vol,
                         "recv_majority_hit": float(hit),
                         "recv_majority_hit_share": hit / n_recv if n_recv else float("nan"),
                         "volume_share_sd": float("nan"),
                         "gwcc_share_sd": float("nan")})

    # random: REMOVAL_N_DRAWS uniform orderings, means stored in the metric columns and
    # sample sd (ddof=1) in the two *_sd columns. Each draw is monotone in volume by
    # construction, so the mean is monotone too.
    rng = np.random.default_rng(SEED)
    buf = np.empty((REMOVAL_N_DRAWS, K + 1, 6), dtype=float)
    for d in range(REMOVAL_N_DRAWS):
        order = rng.permutation(n)
        alive = np.ones(n, dtype=bool)
        H = G.copy()
        for k in range(K + 1):
            if k:
                alive[order[k - 1]] = False
                H.remove_node(nodes_l[order[k - 1]])
            buf[d, k] = _removal_metrics(
                H, tx_i, rx_i, w, in_intact, recv_mask, vol_intact, alive)
    mean, sd = buf.mean(axis=0), buf.std(axis=0, ddof=1)
    for k in range(K + 1):
        rows.append({**base, "strategy": "random", "k": k, "removed_org": None,
                     "n_nodes_left": n - k, "n_edges_left": float(mean[k, 1]),
                     "gwcc_share": float(mean[k, 2]), "gscc_share": float(mean[k, 3]),
                     "volume_share": float(mean[k, 4]),
                     "recv_majority_hit": float(mean[k, 5]),
                     "recv_majority_hit_share": (float(mean[k, 5]) / n_recv
                                                 if n_recv else float("nan")),
                     "volume_share_sd": float(sd[k, 4]),
                     "gwcc_share_sd": float(sd[k, 2])})

    for r in rows:                                   # construction-time identity check
        if r["k"] == 0:
            assert r["n_nodes_left"] == n, f"({label}, {ph}) k=0 node count != {n}"
            assert abs(r["volume_share"] - 1.0) <= 1e-12, f"({label}, {ph}) k=0 volume"
    return rows


def _removal_summary(curve: pd.DataFrame) -> pd.DataFrame:
    """Collapse the removal curves to one headline row per (quarter, phase, strategy)."""
    rows = []
    for (q, ph, st), g in curve.groupby(["quarter", "phase", "strategy"], sort=True):
        g = g.sort_values("k")
        vs = dict(zip(g["k"], g["volume_share"]))
        hit = dict(zip(g["k"], g["recv_majority_hit"]))
        below = g.loc[g["volume_share"] < 0.5, "k"]
        rows.append({
            "quarter": q, "phase": ph, "strategy": st,
            "vol_at_risk_top1": 1.0 - vs[1] if 1 in vs else float("nan"),
            "vol_at_risk_top3": 1.0 - vs[3] if 3 in vs else float("nan"),
            "vol_at_risk_top5": 1.0 - vs[5] if 5 in vs else float("nan"),
            "k_half_volume": int(below.min()) if len(below) else None,
            "auc_gwcc": float(g["gwcc_share"].mean()),
            "recv_majority_hit_top3": hit.get(3, float("nan")),
        })
    df = pd.DataFrame(rows)[REMOVAL_SUMMARY_COLS]
    df["k_half_volume"] = df["k_half_volume"].astype("Int64")
    return df


def build_removal(eq: pd.DataFrame, meso_node: pd.DataFrame) -> tuple[pd.DataFrame,
                                                                     pd.DataFrame]:
    """Node-removal exposure curves + headline summary, per (quarter, phase, strategy).

    EXPOSURE, NOT CASCADE. This network carries bilateral API pulls, not routed
    traffic. Deleting an institution here answers "how much shared volume sits behind
    it, and how does what remains fragment" — it never answers "does the traffic find
    another path", because nothing is relayed onward and nothing reroutes. A receiver
    cut off from a transmitter simply stops getting that data; it does not shed load
    onto a substitute inside this graph. Same doctrine as the betweenness caveat: read
    these panels as volume-at-risk and topological fragmentation, never as contagion.

    Model: whole-node deletion (all in- AND out-edges at once) from the window-
    aggregated, self-loop-free DiGraph, mirroring build_meso's grain — every quarter
    plus a per-phase "alltime" window, built with _window_agg + _digraph.

    Because deletion is whole-node, volume_share drops by the node's out-strength PLUS
    its in-strength even under the out_strength ordering: `strategy` names how nodes are
    RANKED, not which edges are cut. In 2026Q2 transactional-data the top transmitter
    supplies 24.1% of adjusted volume and pulls a further 31.3%, so vol_at_risk_top1 is
    55.4%, not 24.1%. Do not report vol_at_risk_* as a one-sided supply share.

    Ordering is STATIC: every strategy ranks once on the intact graph, then removes
    cumulatively top-1 .. top-K with K = min(30, n_nodes - 2); k = 0 is the intact
    baseline row. Adaptive re-ranking (recomputing the ranking on the damaged graph
    after each deletion) is a deliberate non-implemented variant — it answers an
    attacker's question rather than a "who are the standing single points of exposure"
    question, and it makes removed_org depend on the metric being reported.

    Strategies (column `strategy`):
      out_strength    descending adjusted out-strength — supply at risk, the headline
      total_strength  descending out + in strength
      pagerank_send   PageRank on the REVERSED graph (alpha=0.85, weight="weight"),
                      the same construction as pr_send in build_node_month
      core_first      the same (quarter, phase)'s is_core members from meso_node,
                      ordered by total strength, then everyone else by total strength
      random          uniform random order, REMOVAL_N_DRAWS draws from
                      np.random.default_rng(SEED); the metric columns hold the MEAN
                      across draws and volume_share_sd / gwcc_share_sd the sample sd

    recv_majority_hit generalises build_edge_dependency's choke_flag from k = 1 to
    top-k: surviving receivers whose remaining inflow is under half their intact
    inflow. Its denominator is the count of intact receivers (positive intact inflow).
    """
    core_by = {(q, ph): set(sub.loc[_as_bool(sub["is_core"]), "org_id"])
               for (q, ph), sub in meso_node.groupby(["quarter", "phase"], sort=False)}
    rows: list[dict] = []
    t0 = time.perf_counter()
    for (q, ph), g in eq.groupby(["quarter", "phase"], sort=True):
        rows.extend(_removal_one(q, ph, _window_agg(g), core_by.get((q, ph), set())))
    for ph, g in eq.groupby("phase", sort=True):      # whole-sample rows
        rows.extend(_removal_one("alltime", ph, _window_agg(g),
                                 core_by.get(("alltime", ph), set())))
    curve = pd.DataFrame(rows)[REMOVAL_CURVE_COLS]
    summary = _removal_summary(curve)
    log.info("net_removal_curve_quarter: %d rows; net_removal_summary_quarter: %d rows "
             "(%d strategies, K<=%d, %d random draws) in %.1fs",
             len(curve), len(summary), len(REMOVAL_STRATEGIES), REMOVAL_K_MAX,
             REMOVAL_N_DRAWS, time.perf_counter() - t0)
    return curve, summary


# ---------------------------------------------------------------------------
# Temporal dynamics: turnover, densification, edge survival
# ---------------------------------------------------------------------------

def build_temporal(eq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quarter-over-quarter turnover + edge-cohort survival (binary presence).

    TWO DIFFERENT NOTIONS, both emitted, because conflating them overstates entry by
    roughly half (re-activations look like births):

    * ``n_new_*`` / ``n_exit_*`` — adjacent-quarter CHURN: present now and absent in the
      previous quarter, and vice versa. An institution that goes quiet for a quarter and
      returns counts as new again. This is the right input for rewiring/turnover.
    * ``n_entry_*`` / ``n_final_exit_*`` — true ENTRY and EXIT: the quarter is the
      first-ever (resp. last-ever) appearance in the whole sample. Each node and edge is
      counted at most once across all quarters. This is what the report's entry/exit
      table uses. Last-ever appearances in the final observed quarter are right-censored,
      not exits, so they are excluded.

    The first quarter of each phase has no baseline -> nullable churn counts and NaN
    jaccard_prev.
    """
    turn_rows: list[dict] = []
    surv_rows: list[dict] = []
    for ph, gph in eq.groupby("phase", sort=True):
        qs = sorted(gph["quarter"].unique(), key=lambda s: pd.Period(s, freq="Q"))
        edges_by = {q: set(zip(sub["transmitter_id"], sub["receiver_id"]))
                    for q, sub in gph.groupby("quarter")}
        nodes_by = {q: {o for e in edges_by[q] for o in e} for q in qs}
        # first-ever / last-ever appearance, for true entry and exit
        qi = {q: i for i, q in enumerate(qs)}
        e_first, e_last, n_first, n_last = {}, {}, {}, {}
        for q in qs:
            for e in edges_by[q]:
                e_first.setdefault(e, q)
                e_last[e] = q
            for o in nodes_by[q]:
                n_first.setdefault(o, q)
                n_last[o] = q
        last_q = qs[-1]
        entry_e, entry_n, exit_e, exit_n = {}, {}, {}, {}
        for e, q in e_first.items():
            entry_e[q] = entry_e.get(q, 0) + 1
        for o, q in n_first.items():
            entry_n[q] = entry_n.get(q, 0) + 1
        for e, q in e_last.items():                     # right-censored final quarter
            if q != last_q:
                exit_e[q] = exit_e.get(q, 0) + 1
        for o, q in n_last.items():
            if q != last_q:
                exit_n[q] = exit_n.get(q, 0) + 1

        prev = None
        for q in qs:
            rec = {"quarter": q, "phase": ph,
                   "n_nodes": len(nodes_by[q]), "n_edges": len(edges_by[q]),
                   "n_entry_nodes": entry_n.get(q, 0), "n_entry_edges": entry_e.get(q, 0),
                   "n_final_exit_nodes": exit_n.get(q, 0),
                   "n_final_exit_edges": exit_e.get(q, 0)}
            if prev is None:
                rec.update({"n_new_nodes": None, "n_exit_nodes": None,
                            "n_new_edges": None, "n_exit_edges": None,
                            "jaccard_prev": float("nan")})
            else:
                union = edges_by[q] | edges_by[prev]
                rec.update({
                    "n_new_nodes": len(nodes_by[q] - nodes_by[prev]),
                    "n_exit_nodes": len(nodes_by[prev] - nodes_by[q]),
                    "n_new_edges": len(edges_by[q] - edges_by[prev]),
                    "n_exit_edges": len(edges_by[prev] - edges_by[q]),
                    "jaccard_prev": (len(edges_by[q] & edges_by[prev]) / len(union)
                                     if union else float("nan")),
                })
            turn_rows.append(rec)
            prev = q

        # Edge survival by first-appearance cohort. TWO series, because they answer
        # different questions and only one of them is a survival function:
        #   active_share   — share of the cohort transacting in cohort_quarter + k.
        #                    NOT monotone: an edge that goes quiet and returns comes
        #                    back into the count, so this is period prevalence.
        #   survival_share — share that has been present in EVERY quarter from 0..k
        #                    (running intersection). Monotone non-increasing by
        #                    construction; this is the actual survival function S(k).
        # n_at_risk is the cohort size at every k. The final-quarter cohort is fully
        # right-censored and excluded.
        first_q: dict = {}
        for q in qs:
            for e in edges_by[q]:
                first_q.setdefault(e, q)
        cohorts: dict = {}
        for e, q0 in first_q.items():
            cohorts.setdefault(q0, set()).add(e)
        last_p = pd.Period(qs[-1], freq="Q")
        for q0 in qs:
            p0 = pd.Period(q0, freq="Q")
            if q0 not in cohorts or p0 == last_p:
                continue
            members = cohorts[q0]
            alive = set(members)                       # running intersection for S(k)
            for k in range((last_p - p0).n + 1):
                present = edges_by.get(str(p0 + k), set())
                active = len(members & present)
                alive &= present
                surv_rows.append({"phase": ph, "cohort_quarter": q0, "k": k,
                                  "n_at_risk": len(members), "n_active": active,
                                  "active_share": active / len(members),
                                  "n_alive": len(alive),
                                  "survival_share": len(alive) / len(members)})

    turn = pd.DataFrame(turn_rows)[["quarter", "phase", "n_nodes", "n_edges",
                                    "n_entry_nodes", "n_entry_edges",
                                    "n_final_exit_nodes", "n_final_exit_edges",
                                    "n_new_nodes", "n_exit_nodes", "n_new_edges",
                                    "n_exit_edges", "jaccard_prev"]]
    for c in ("n_new_nodes", "n_exit_nodes", "n_new_edges", "n_exit_edges"):
        turn[c] = turn[c].astype("Int64")
    surv = pd.DataFrame(surv_rows)[["phase", "cohort_quarter", "k", "n_at_risk",
                                    "n_active", "active_share", "n_alive",
                                    "survival_share"]]
    bad = surv.groupby(["phase", "cohort_quarter"])["survival_share"].apply(
        lambda s: bool((s.diff().dropna() > 1e-12).any())).sum()
    assert bad == 0, f"survival_share must be non-increasing in k ({bad} cohorts violate)"
    log.info("net_temporal_quarter: %d rows; net_edge_survival: %d rows",
             len(turn), len(surv))
    return turn, surv


def build_temporal_summary(gw: pd.DataFrame) -> pd.DataFrame:
    """Densification law per phase: OLS of log n_edges on log n_nodes, weekly snapshots."""
    rows = []
    for ph, g in gw.groupby("phase", sort=True):
        x = np.log(g["n_nodes"].to_numpy(dtype=float))
        y = np.log(g["n_edges"].to_numpy(dtype=float))
        if len(x) >= 2 and float(np.ptp(x)) > 0:
            slope = float(np.polyfit(x, y, 1)[0])
            r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        else:
            slope, r2 = float("nan"), float("nan")
        rows.append({"phase": ph, "densification_slope": slope, "densification_r2": r2})
    df = pd.DataFrame(rows)[["phase", "densification_slope", "densification_r2"]]
    log.info("net_temporal_summary: %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Sanity asserts
# ---------------------------------------------------------------------------

def _assert_in_range(df: pd.DataFrame, table: str, col: str, lo: float, hi: float,
                     lo_open: bool = False) -> None:
    v = pd.to_numeric(df[col], errors="coerce").dropna()
    if v.empty:
        return
    eps = 1e-9
    ok = (v >= lo - eps) & (v <= hi + eps)
    if lo_open:
        ok &= v > lo
    n_bad = int((~ok).sum())
    lo_b = "(" if lo_open else "["
    assert n_bad == 0, f"{table}.{col}: {n_bad} values outside {lo_b}{lo}, {hi}]"


def _sanity(gw: pd.DataFrame, gq: pd.DataFrame, nm: pd.DataFrame, nq: pd.DataFrame,
            meso_sum: pd.DataFrame, dep: pd.DataFrame, rem: pd.DataFrame,
            eq: pd.DataFrame) -> None:
    for tbl, df in (("net_metrics_global_week", gw), ("net_metrics_global_quarter", gq)):
        _assert_in_range(df, tbl, "density", 0.0, 1.0, lo_open=True)
        for c in ("hhi_tx", "hhi_rx", "cr4_tx", "cr4_rx", "cr8_tx", "cr8_rx",
                  "reciprocity", "w_reciprocity", "gini_out", "gini_in",
                  "gwcc_share", "gscc_share"):
            _assert_in_range(df, tbl, c, 0.0, 1.0)
    for c in ("dep_hhi_in", "dep_hhi_out", "top_in_share", "top_out_share"):
        _assert_in_range(nm, "net_metrics_node_month", c, 0.0, 1.0)
    # Normalized betweenness is a share of shortest paths and CANNOT leave [0, 1]. This is
    # the tripwire for the dist = 1/weight trap in build_node_quarter: give a zero-weight
    # edge dist = inf instead of dropping it and Brandes ties unreachable pairs at
    # inf == inf, which scrambles the RANKING (not just the scale) while every other
    # check here still passes. Observed max is ~0.63, so a breach means the fix was undone.
    _assert_in_range(nq, "net_metrics_node_quarter", "betweenness", 0.0, 1.0)
    _assert_in_range(meso_sum, "net_meso_summary_quarter", "nodf", 0.0, 100.0)
    for c in ("cvp_error_share", "core_node_share", "core_vol_share",
              "core_touch_vol_share"):
        _assert_in_range(meso_sum, "net_meso_summary_quarter", c, 0.0, 1.0)
    # A core-core edge also TOUCHES the core, so the internal share can never exceed the
    # touching share; a violation means the two blocks were computed off different node
    # masks or different denominators.
    cvs = pd.to_numeric(meso_sum["core_vol_share"], errors="coerce")
    ctvs = pd.to_numeric(meso_sum["core_touch_vol_share"], errors="coerce")
    n_bad_core = int((cvs - ctvs > 1e-9).sum())
    assert n_bad_core == 0, ("net_meso_summary_quarter: %d rows with core_vol_share > "
                             "core_touch_vol_share" % n_bad_core)
    for c in ("share_in", "share_out"):
        _assert_in_range(dep, "net_edge_dependency_quarter", c, 0.0, 1.0)

    # --- node removal -------------------------------------------------------
    tbl = "net_removal_curve_quarter"
    for c in ("gwcc_share", "gscc_share", "volume_share", "recv_majority_hit_share",
              "volume_share_sd", "gwcc_share_sd"):
        _assert_in_range(rem, tbl, c, 0.0, 1.0)
    bad = rem.sort_values("k").groupby(["quarter", "phase", "strategy"])[
        "volume_share"].apply(lambda s: bool((s.diff().dropna() > 1e-12).any())).sum()
    assert bad == 0, (f"{tbl}.volume_share must be non-increasing in k "
                      f"({bad} (quarter, phase, strategy) groups violate)")
    # k = 0 must be the identity row: full adjusted volume and the intact node count,
    # recomputed here straight from the edge panel rather than trusted from the builder.
    intact = {(q, ph): len(set(g["transmitter_id"]) | set(g["receiver_id"]))
              for (q, ph), g in eq.groupby(["quarter", "phase"], sort=False)}
    intact.update({("alltime", ph): len(set(g["transmitter_id"]) | set(g["receiver_id"]))
                   for ph, g in eq.groupby("phase", sort=False)})
    z = rem[rem["k"] == 0]
    n_bad_vol = int((z["volume_share"].sub(1.0).abs() > 1e-12).sum())
    assert n_bad_vol == 0, f"{tbl}: {n_bad_vol} k=0 rows with volume_share != 1.0"
    n_bad_n = int(sum(int(r.n_nodes_left) != intact[(r.quarter, r.phase)]
                      for r in z.itertuples(index=False)))
    assert n_bad_n == 0, f"{tbl}: {n_bad_n} k=0 rows whose n_nodes_left != intact nodes"
    n_bad_hit = int((z["recv_majority_hit"] > 0).sum())
    assert n_bad_hit == 0, f"{tbl}: {n_bad_hit} k=0 rows with a majority-hit receiver"

    log.info("sanity asserts passed (HHI/CR/shares in [0,1]; density in (0,1]; "
             "betweenness in [0,1]; "
             "NODF in [0,100]; core node/volume shares in [0,1] with core_vol_share <= "
             "core_touch_vol_share; PageRank sums checked per snapshot; removal shares "
             "in [0,1], volume_share non-increasing in k, k=0 rows are the identity)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    argparse.ArgumentParser(
        description="Structural metrics suite for the OF transmission network "
                    "(reads net_edges_* + net_nodes, writes net_metrics_* / net_meso_* "
                    "/ net_edge_* / net_removal_* / net_temporal_* panels).").parse_args()
    _setup_logging()
    t0 = time.perf_counter()

    raw = {name: _load(name) for name in
           ("net_edges_week", "net_edges_month", "net_edges_quarter", "net_nodes")}
    missing = [k for k, v in raw.items() if v is None or v.empty]
    if missing:
        log.error("missing inputs %s — run net_2_build.py first.", missing)
        raise SystemExit(2)

    ew = _prep_edges(raw["net_edges_week"], "date", "net_edges_week")
    em = _prep_edges(raw["net_edges_month"], "month", "net_edges_month")
    eq = _prep_edges(raw["net_edges_quarter"], "quarter", "net_edges_quarter")
    cg_map = _conglomerate_map(raw["net_nodes"])

    gw = build_global_week(ew)
    gq = build_global_quarter(eq, cg_map)
    nm = build_node_month(em)
    nq = build_node_quarter(eq)
    meso_node, meso_sum = build_meso(eq)
    rem_curve, rem_sum = build_removal(eq, meso_node)
    dep = build_edge_dependency(eq)
    turn, surv = build_temporal(eq)
    tsum = build_temporal_summary(gw)

    _sanity(gw, gq, nm, nq, meso_sum, dep, rem_curve, eq)

    atomic_write_outputs(gw, PROC, "net_metrics_global_week",
                         sort_cols=["phase", "date"], log=log)
    atomic_write_outputs(gq, PROC, "net_metrics_global_quarter",
                         sort_cols=["phase", "variant", "quarter"], log=log)
    atomic_write_outputs(nm, PROC, "net_metrics_node_month",
                         sort_cols=["phase", "month", "org_id"], log=log)
    atomic_write_outputs(nq, PROC, "net_metrics_node_quarter",
                         sort_cols=["phase", "quarter", "org_id"], log=log)
    atomic_write_outputs(meso_node, PROC, "net_meso_node_quarter",
                         sort_cols=["phase", "quarter", "org_id"], log=log)
    atomic_write_outputs(meso_sum, PROC, "net_meso_summary_quarter",
                         sort_cols=["phase", "quarter"], log=log)
    atomic_write_outputs(dep, PROC, "net_edge_dependency_quarter",
                         sort_cols=["phase", "quarter", "transmitter_id", "receiver_id"],
                         log=log)
    atomic_write_outputs(rem_curve, PROC, "net_removal_curve_quarter",
                         sort_cols=["phase", "quarter", "strategy", "k"], log=log)
    atomic_write_outputs(rem_sum, PROC, "net_removal_summary_quarter",
                         sort_cols=["phase", "quarter", "strategy"], log=log)
    atomic_write_outputs(turn, PROC, "net_temporal_quarter",
                         sort_cols=["phase", "quarter"], log=log)
    atomic_write_outputs(tsum, PROC, "net_temporal_summary",
                         sort_cols=["phase"], log=log)
    atomic_write_outputs(surv, PROC, "net_edge_survival",
                         sort_cols=["phase", "cohort_quarter", "k"], log=log)

    log.info("Done in %.1fs.", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
