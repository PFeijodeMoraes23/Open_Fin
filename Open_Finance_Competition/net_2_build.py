"""net_2_build.py — canonical network data model for the OF transmission network.

Author: Pedro Feijo de Moraes

Turns the raw bilateral pull (`of_pair_week`, 240,845 rows) into the single data
model every downstream network script consumes (plan Part 2):

  * net_edges_week     canonical weekly edge panel: raw `total` plus the
                       success-adjusted weight `total_adj = total x
                       success_share(transmitter, week, phase)` (server-side 200
                       share from of_org_status_week; missing -> 1.0 with
                       `succ_imputed=True`), self-loop and same-conglomerate
                       flags. Zero edges stay IMPLICIT (absence = 0); consumers
                       that need the full pair x week grid call `densify()`.
  * net_nodes          one row per org ever seen in the bilateral panel: roster
                       roles and entry/exit weeks per role x phase, left-censor
                       flags, cnpj_root (of_org_cnpj), IF.Data segment where the
                       panel_8 crosswalk maps the cnpj_root (no guessing),
                       all-time adjusted strengths (self-loops excluded), and
                       server-side product-mix shares by semantic category.
  * net_edges_month    calendar aggregations (sums of total/total_adj; the
    net_edges_quarter  pair-constant flags carried) so monthly centralities and
                       quarterly meso structure share one source.
  * graphml/           Gephi-ready snapshots (never read back): TD + PI all-time
                       and TD latest-4-complete-quarters, self-loops dropped,
                       weight = summed total_adj, logw = log1p(weight).

Self-loops are kept + flagged in the stored panels but excluded from strengths
and the GraphML exports, per the weights doctrine. Bilateral phases only
(transactional-data, payment-initiation); open-data has no receiver identity.

Hard asserts: 240,845 rows; sum(total) reconciles exactly with of_pair_week;
2,904 self-loop rows; two spot-check edges verified against the dashboard UI.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Competition/net_2_build.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402
import net_asof  # noqa: E402

import argparse           # noqa: E402
import logging            # noqa: E402
from logging.handlers import RotatingFileHandler  # noqa: E402

import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402
import networkx as nx     # noqa: E402

PROC = paths.PROCESSED
REF = paths.DATA_ROOT / "reference"
GRAPHML_DIR = PROC / "graphml"

log = logging.getLogger("net_2_build")

# Bilateral phases only: open-data has no receiver identity.
PHASES = ["transactional-data", "payment-initiation"]
PHASE_TAG = {"transactional-data": "td", "payment-initiation": "pi"}
# First scraped week of each bilateral phase (left-censoring boundary).
PHASE_FIRST_WEEK = {"transactional-data": "2023-01-06", "payment-initiation": "2023-05-26"}

# Endpoint-tensor weeks with unreliable breakdowns (pair-level data unaffected).
# net_1_quality emits these as machine-readable flags; consume them when present
# and fall back to the measured constants otherwise.
BAD_ENDPOINT_WEEKS_FALLBACK = {"2026-06-12", "2026-06-19", "2026-06-26"}

# The 9 semantic categories of reference/of_endpoint_catalog.csv -> mix_* columns.
MIX_CATEGORIES = ["consent-mgmt", "identity", "accounts", "credit-browsing",
                  "credit-detail", "cards", "investments", "payments", "misc"]

EDGE_COLS = ["date", "phase", "transmitter_id", "receiver_id", "total", "success_share",
             "total_adj", "self_loop", "same_conglomerate", "succ_imputed"]

# Spot-check truths (verified once against the dashboard UI).
SPOT_CHECKS = [
    ("NUBANK", "CAIXA ECONOMICA FEDERAL", "transactional-data", "2025-05-16", 538_921_808),
    ("MERCADO PAGO", "MERCADO PAGO", "transactional-data", "2025-12-26", 861_532_582),
]


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_2_build.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _load(name: str) -> pd.DataFrame:
    """Load a processed panel (parquet preferred) and normalise `date` to ISO strings."""
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            return net_asof.apply(name, df, log)
    raise FileNotFoundError(f"{name} not found in {PROC}")


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------

def build_success_share(status: pd.DataFrame) -> pd.DataFrame:
    """Server-side success_share = n200/(n200+n500) per (phase, date, org_id).

    The server (transmitter) is the side whose failures scale down the pair
    total; assumption (net_1 section A4): failures are proportional across
    counterparties within a week. Zero-denominator cells come back NaN and are
    imputed to 1.0 downstream with `succ_imputed=True`.
    """
    srv = status[status["role"] == "server"]
    piv = (srv.pivot_table(index=["phase", "date", "org_id"], columns="status_code",
                           values="count", aggfunc="sum", fill_value=0)
           .reset_index())
    n200 = piv[200] if 200 in piv.columns else 0.0
    n500 = piv[500] if 500 in piv.columns else 0.0
    denom = n200 + n500
    piv["success_share"] = np.where(denom > 0, n200 / denom.replace(0, np.nan), np.nan)
    out = piv[["phase", "date", "org_id", "success_share"]].rename(
        columns={"org_id": "transmitter_id"})
    log.info("success_share grid: %d (phase, week, server-org) cells (%d NaN -> impute 1.0)",
             len(out), int(out["success_share"].isna().sum()))
    return out


def build_edges(pair: pd.DataFrame, succ: pd.DataFrame,
                cnpj_of: dict[str, str]) -> pd.DataFrame:
    """Canonical weekly edge panel (names dropped — join net_nodes for labels)."""
    e = pair.merge(succ, on=["phase", "date", "transmitter_id"], how="left")
    e["succ_imputed"] = e["success_share"].isna()
    e["success_share"] = e["success_share"].fillna(1.0).astype(float)
    e["total_adj"] = e["total"] * e["success_share"]
    e["self_loop"] = (e["transmitter_id"] == e["receiver_id"]).astype(bool)
    tx_root = e["transmitter_id"].map(cnpj_of)
    rx_root = e["receiver_id"].map(cnpj_of)
    e["same_conglomerate"] = (tx_root.notna() & rx_root.notna()
                              & (tx_root == rx_root)).astype(bool)
    e["succ_imputed"] = e["succ_imputed"].astype(bool)
    return e[EDGE_COLS]


def densify(edges: pd.DataFrame, phase: str) -> pd.DataFrame:
    """Full realized-pair x week grid for ONE phase, zeros made explicit.

    `net_edges_week` stores only observed pair-weeks (absence = 0 by
    construction of the dashboard pull). Consumers that need balanced panels
    (survival, entry/exit hazards, zero-inflated models) call this: every
    realized (transmitter_id, receiver_id) pair of the phase is crossed with
    every scraped week of the phase. Filled rows get total=0, total_adj=0.0,
    success_share=NaN, succ_imputed=False; the pair-constant flags
    (self_loop, same_conglomerate) are carried onto the filled rows.
    """
    e = edges[edges["phase"] == phase]
    weeks = pd.DataFrame({"date": sorted(e["date"].unique())})
    pairs = (e[["transmitter_id", "receiver_id", "self_loop", "same_conglomerate"]]
             .drop_duplicates(["transmitter_id", "receiver_id"]))
    grid = pairs.merge(weeks, how="cross")
    out = grid.merge(
        e[["date", "transmitter_id", "receiver_id", "total", "success_share",
           "total_adj", "succ_imputed"]],
        on=["date", "transmitter_id", "receiver_id"], how="left")
    out["phase"] = phase
    out["total"] = out["total"].fillna(0).astype("int64")
    out["total_adj"] = out["total_adj"].fillna(0.0).astype(float)
    out["succ_imputed"] = out["succ_imputed"].astype("boolean").fillna(False).astype(bool)
    return out[EDGE_COLS].sort_values(
        ["date", "transmitter_id", "receiver_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def _bad_endpoint_weeks() -> set[str]:
    """Weeks to exclude from the endpoint-tensor mix (net_1 flags if present)."""
    flags_path = PROC / "net_quality_flags.csv"
    if flags_path.exists():
        fl = pd.read_csv(flags_path)
        if {"date", "flag"}.issubset(fl.columns):
            bad = set(pd.to_datetime(
                fl.loc[fl["flag"].str.contains("endpoint", case=False, na=False), "date"]
            ).dt.strftime("%Y-%m-%d"))
            if bad:
                log.info("bad endpoint weeks from net_quality_flags: %s", sorted(bad))
                return bad
    log.info("net_quality_flags absent/empty — fallback bad endpoint weeks: %s",
             sorted(BAD_ENDPOINT_WEEKS_FALLBACK))
    return set(BAD_ENDPOINT_WEEKS_FALLBACK)


def build_mix(tensor: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Server-role shares of each org's all-time volume by semantic category.

    All phases enter (the product mix is an org attribute, so open-data server
    traffic counts too); the three unreliable tensor weeks are excluded. Orgs
    with no server rows are absent -> NaN after the left join in build_nodes.
    """
    bad = _bad_endpoint_weeks()
    srv = tensor[(tensor["role"] == "server") & ~tensor["date"].isin(bad)]
    j = srv.merge(catalog[["phase", "endpoint_id", "semantic_category"]],
                  on=["phase", "endpoint_id"], how="left")
    n_unmatched = int(j["semantic_category"].isna().sum())
    if n_unmatched:
        log.warning("%d tensor rows without catalog match dropped from mix", n_unmatched)
        j = j.dropna(subset=["semantic_category"])
    g = j.groupby(["org_id", "semantic_category"], as_index=False)["total"].sum()
    g["share"] = g["total"] / g.groupby("org_id")["total"].transform("sum")
    wide = g.pivot_table(index="org_id", columns="semantic_category",
                         values="share", fill_value=0.0)
    wide = wide.reindex(columns=MIX_CATEGORIES, fill_value=0.0)
    wide.columns = [f"mix_{c.replace('-', '_')}" for c in wide.columns]
    return wide.reset_index()


def load_segment_map() -> dict[str, str]:
    """cnpj_root (8-digit string) -> IF.Data segment, via panel_8's crosswalk.

    `of_participation_institution.csv` (panel_8) already joins OF orgs to the
    IF.Data registry; its (cnpj_root, segment) pairs are unambiguous (verified:
    no cnpj_root maps to two segments). No fuzzy matching is attempted here.
    """
    p = PROC / "of_participation_institution.csv"
    if not p.exists():
        log.warning("of_participation_institution.csv missing — seg_type left NaN")
        return {}
    part = pd.read_csv(p)
    sub = part[["cnpj_root", "segment"]].dropna()
    sub["cnpj_root"] = sub["cnpj_root"].astype("int64").astype(str).str.zfill(8)
    amb = sub.groupby("cnpj_root")["segment"].nunique()
    if (amb > 1).any():
        drop = set(amb[amb > 1].index)
        log.warning("dropping %d ambiguous cnpj_root->segment keys: %s", len(drop), drop)
        sub = sub[~sub["cnpj_root"].isin(drop)]
    seg = dict(sub.drop_duplicates("cnpj_root").itertuples(index=False, name=None))
    log.info("segment crosswalk: %d cnpj_roots mapped to IF.Data segments", len(seg))
    return seg


def build_nodes(pair: pd.DataFrame, edges: pd.DataFrame, cnpj: pd.DataFrame,
                mix: pd.DataFrame) -> pd.DataFrame:
    """One row per org ever observed in the bilateral panel."""
    names = pd.concat([
        pair[["transmitter_id", "transmitter"]]
            .rename(columns={"transmitter_id": "org_id", "transmitter": "organisation"}),
        pair[["receiver_id", "receiver"]]
            .rename(columns={"receiver_id": "org_id", "receiver": "organisation"}),
    ]).drop_duplicates("org_id")
    nodes = names.sort_values("organisation").reset_index(drop=True)

    # Roster roles + entry/exit weeks per role x phase (ISO strings sort correctly).
    for phase in PHASES:
        tag = PHASE_TAG[phase]
        pp = pair[pair["phase"] == phase]
        for role, id_col in (("tx", "transmitter_id"), ("rx", "receiver_id")):
            spans = pp.groupby(id_col)["date"].agg(["min", "max"])
            nodes[f"is_{role}_{tag}"] = nodes["org_id"].isin(spans.index)
            nodes[f"first_week_{role}_{tag}"] = nodes["org_id"].map(spans["min"])
            nodes[f"last_week_{role}_{tag}"] = nodes["org_id"].map(spans["max"])
        first_active = nodes[[f"first_week_tx_{tag}", f"first_week_rx_{tag}"]].min(axis=1)
        nodes[f"left_censored_{tag}"] = (first_active == PHASE_FIRST_WEEK[phase]).fillna(False)
        log.info("%s roster: %d transmitters, %d receivers, %d left-censored",
                 phase, int(nodes[f"is_tx_{tag}"].sum()), int(nodes[f"is_rx_{tag}"].sum()),
                 int(nodes[f"left_censored_{tag}"].sum()))

    # All-time adjusted strengths, self-loops EXCLUDED (weights doctrine).
    noloop = edges[~edges["self_loop"]]
    for phase in PHASES:
        tag = PHASE_TAG[phase]
        ep = noloop[noloop["phase"] == phase]
        s_out = ep.groupby("transmitter_id")["total_adj"].sum()
        s_in = ep.groupby("receiver_id")["total_adj"].sum()
        nodes[f"str_out_{tag}"] = nodes["org_id"].map(s_out).fillna(0.0)
        nodes[f"str_in_{tag}"] = nodes["org_id"].map(s_in).fillna(0.0)

    # cnpj_root (nullable) + IF.Data segment via the panel_8 crosswalk.
    cmap = dict(cnpj.dropna(subset=["cnpj_root"])[["org_id", "cnpj_root"]]
                .itertuples(index=False, name=None))
    nodes["cnpj_root"] = nodes["org_id"].map(cmap)
    seg = load_segment_map()
    nodes["seg_type"] = nodes["cnpj_root"].map(seg)
    log.info("nodes: %d orgs, %d with cnpj_root, %d with seg_type",
             len(nodes), int(nodes["cnpj_root"].notna().sum()),
             int(nodes["seg_type"].notna().sum()))

    nodes = nodes.merge(mix, on="org_id", how="left")
    n_no_mix = int(nodes["mix_accounts"].isna().sum())
    log.info("product mix joined: %d orgs without server-side tensor rows (mix_* NaN)",
             n_no_mix)

    ordered = ["org_id", "organisation", "cnpj_root", "seg_type",
               "is_tx_td", "is_rx_td", "is_tx_pi", "is_rx_pi",
               "first_week_tx_td", "first_week_rx_td", "first_week_tx_pi", "first_week_rx_pi",
               "last_week_tx_td", "last_week_rx_td", "last_week_tx_pi", "last_week_rx_pi",
               "left_censored_td", "left_censored_pi",
               "str_out_td", "str_in_td", "str_out_pi", "str_in_pi",
               ] + [f"mix_{c.replace('-', '_')}" for c in MIX_CATEGORIES]
    return nodes[ordered]


# ---------------------------------------------------------------------------
# Calendar aggregations + GraphML
# ---------------------------------------------------------------------------

def aggregate_calendar(edges: pd.DataFrame, grain: str) -> pd.DataFrame:
    """Sum total/total_adj to `month` (YYYY-MM) or `quarter` (YYYYQn).

    The flags self_loop / same_conglomerate are functions of the pair alone, so
    putting them in the groupby keys carries them without duplication.
    """
    e = edges.copy()
    if grain == "month":
        e[grain] = e["date"].str[:7]
    else:
        e[grain] = pd.PeriodIndex(pd.to_datetime(e["date"]), freq="Q").astype(str)
    out = (e.groupby([grain, "phase", "transmitter_id", "receiver_id",
                      "self_loop", "same_conglomerate"], as_index=False)
           [["total", "total_adj"]].sum())
    return out[[grain, "phase", "transmitter_id", "receiver_id",
                "total", "total_adj", "self_loop", "same_conglomerate"]]


def latest_complete_quarters(edges: pd.DataFrame, phase: str, n: int = 4) -> list[str]:
    """Latest n quarters whose last scraped week reaches the quarter's end.

    A quarter is complete when its final ISO-week Friday is in the data, i.e.
    the gap between the quarter's calendar end and the last scraped week is
    under 7 days.
    """
    d = pd.to_datetime(edges.loc[edges["phase"] == phase, "date"].unique())
    per = pd.PeriodIndex(d, freq="Q")
    last_in_q = pd.Series(d, index=per).groupby(level=0).max()
    complete = [str(q) for q, last in last_in_q.items()
                if (q.end_time - last).days < 7]
    return sorted(complete)[-n:]


def export_graphml(edges: pd.DataFrame, nodes: pd.DataFrame) -> list[tuple[str, int, int]]:
    """Write the three Gephi-fallback snapshots. Returns (name, n_nodes, n_edges)."""
    GRAPHML_DIR.mkdir(parents=True, exist_ok=True)
    name_of = dict(zip(nodes["org_id"], nodes["organisation"]))
    root_of = dict(zip(nodes["org_id"], nodes["cnpj_root"]))  # NaN handled below

    q4 = latest_complete_quarters(edges, "transactional-data", n=4)
    log.info("TD latest 4 complete quarters: %s", q4)
    if q4 != ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]:
        log.warning("latest-4Q window differs from the planned 2025Q3..2026Q2")
    e = edges.copy()
    e["quarter"] = pd.PeriodIndex(pd.to_datetime(e["date"]), freq="Q").astype(str)

    jobs = [
        ("net_td_alltime", e[e["phase"] == "transactional-data"]),
        ("net_pi_alltime", e[e["phase"] == "payment-initiation"]),
        ("net_td_latest4q", e[(e["phase"] == "transactional-data")
                              & e["quarter"].isin(q4)]),
    ]
    written: list[tuple[str, int, int]] = []
    for name, sub in jobs:
        agg = (sub[~sub["self_loop"]]
               .groupby(["transmitter_id", "receiver_id"], as_index=False)
               ["total_adj"].sum())
        G = nx.DiGraph()
        for tx, rx, w in agg.itertuples(index=False, name=None):
            G.add_edge(tx, rx, weight=float(w), logw=float(np.log1p(w)))
        for node in G.nodes:  # GraphML forbids None attrs — sanitize to str
            G.nodes[node]["organisation"] = str(name_of.get(node, ""))
            root = root_of.get(node)
            G.nodes[node]["cnpj_root"] = "" if pd.isna(root) else str(root)
        path = GRAPHML_DIR / f"{name}.graphml"
        nx.write_graphml(G, path)
        log.info("wrote %s (%d nodes, %d edges)", path.name,
                 G.number_of_nodes(), G.number_of_edges())
        written.append((name, G.number_of_nodes(), G.number_of_edges()))
    return written


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def run_asserts(edges: pd.DataFrame, pair: pd.DataFrame,
                em: pd.DataFrame, eq: pd.DataFrame) -> None:
    # VINTAGE PIN - re-pinned 2026-08-29 (sample now ends 2026-07-31; was 240,845).
    assert len(edges) == net_asof.pins()["edges"], f"net_edges_week rows {len(edges):,} != pin"
    assert int(edges["total"].sum()) == int(pair["total"].sum()), \
        "sum(total) does not reconcile exactly with of_pair_week"
    assert int(edges["self_loop"].sum()) == net_asof.pins()["self_loop_rows"], \
        f"self-loop rows {int(edges['self_loop'].sum())} != pin"

    id_of = dict(pair.drop_duplicates("transmitter")[["transmitter", "transmitter_id"]]
                 .itertuples(index=False, name=None))
    id_of.update(dict(pair.drop_duplicates("receiver")[["receiver", "receiver_id"]]
                      .itertuples(index=False, name=None)))
    for tx, rx, phase, date, truth in SPOT_CHECKS:
        row = edges[(edges["transmitter_id"] == id_of[tx])
                    & (edges["receiver_id"] == id_of[rx])
                    & (edges["phase"] == phase) & (edges["date"] == date)]
        assert len(row) == 1 and int(row["total"].iloc[0]) == truth, \
            f"spot check failed: {tx}->{rx} {phase} {date} != {truth:,}"
        log.info("spot check OK: %s->%s %s %s == %s (self_loop=%s)",
                 tx, rx, phase, date, f"{truth:,}", bool(row["self_loop"].iloc[0]))

    # BAD_ENDPOINT_WEEKS_FALLBACK is an ENDPOINT-tensor exclusion only (build_mix); the
    # pair-level counts for those same weeks are sound. Applying that filter globally
    # "for consistency" would silently drop ~7.5k good bilateral observations and every
    # other assert here would still pass, so the selectivity is pinned in both directions.
    for name, df in (("net_edges_week", edges), ("of_pair_week", pair)):
        kept = set(df["date"].astype(str)) & BAD_ENDPOINT_WEEKS_FALLBACK
        assert kept == BAD_ENDPOINT_WEEKS_FALLBACK, \
            f"{name} is missing bad-ENDPOINT week(s) " \
            f"{sorted(BAD_ENDPOINT_WEEKS_FALLBACK - kept)} — that exclusion is " \
            f"endpoint-level only and must never be applied to the pair/edge panels"
    log.info("bad-endpoint-week selectivity OK: %s still present in the pair/edge panels",
             sorted(BAD_ENDPOINT_WEEKS_FALLBACK))

    # Sanity (logged checks, not part of the four hard asserts above).
    assert edges["success_share"].between(0, 1).all(), "success_share outside [0,1]"
    assert (edges["total_adj"] <= edges["total"] + 1e-9).all(), "total_adj > total"
    for name, agg in (("net_edges_month", em), ("net_edges_quarter", eq)):
        assert int(agg["total"].sum()) == int(edges["total"].sum()), \
            f"{name} sum(total) does not reconcile with weekly panel"
    log.info("all asserts passed")


def smoke_densify(edges: pd.DataFrame) -> None:
    """densify() is shipped for consumers — prove the grid closes on both phases."""
    for phase in PHASES:
        e = edges[edges["phase"] == phase]
        n_pairs = e[["transmitter_id", "receiver_id"]].drop_duplicates().shape[0]
        n_weeks = e["date"].nunique()
        dense = densify(edges, phase)
        assert len(dense) == n_pairs * n_weeks, \
            f"densify({phase}): {len(dense)} != {n_pairs} x {n_weeks}"
        assert int(dense["total"].sum()) == int(e["total"].sum()), \
            f"densify({phase}): totals not preserved"
        log.info("densify(%s): %d pairs x %d weeks = %d rows, totals preserved",
                 phase, n_pairs, n_weeks, len(dense))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Build the canonical OF network data model.")
    ap.parse_args()
    _setup_logging()

    pair = _load("of_pair_week")
    status = _load("of_org_status_week")
    tensor = _load("of_org_endpoint_week")
    catalog = pd.read_csv(REF / "of_endpoint_catalog.csv", encoding="latin-1")
    cnpj = pd.read_csv(PROC / "of_org_cnpj.csv", dtype=str)
    log.info("loaded: of_pair_week %d rows, of_org_status_week %d, "
             "of_org_endpoint_week %d, catalog %d, of_org_cnpj %d (%d mapped)",
             len(pair), len(status), len(tensor), len(catalog), len(cnpj),
             int(cnpj["cnpj_root"].notna().sum()))

    succ = build_success_share(status)
    cnpj_of = dict(cnpj.dropna(subset=["cnpj_root"])[["org_id", "cnpj_root"]]
                   .itertuples(index=False, name=None))
    edges = build_edges(pair, succ, cnpj_of)
    log.info("net_edges_week: %d rows, %d imputed success shares, "
             "%d self-loop rows, %d same-conglomerate rows",
             len(edges), int(edges["succ_imputed"].sum()),
             int(edges["self_loop"].sum()), int(edges["same_conglomerate"].sum()))

    mix = build_mix(tensor, catalog)
    nodes = build_nodes(pair, edges, cnpj, mix)
    em = aggregate_calendar(edges, "month")
    eq = aggregate_calendar(edges, "quarter")

    run_asserts(edges, pair, em, eq)
    smoke_densify(edges)

    atomic_write_outputs(edges, PROC, "net_edges_week",
                         sort_cols=["phase", "date", "transmitter_id", "receiver_id"], log=log)
    atomic_write_outputs(nodes, PROC, "net_nodes",
                         sort_cols=["organisation", "org_id"], log=log)
    atomic_write_outputs(em, PROC, "net_edges_month",
                         sort_cols=["phase", "month", "transmitter_id", "receiver_id"], log=log)
    atomic_write_outputs(eq, PROC, "net_edges_quarter",
                         sort_cols=["phase", "quarter", "transmitter_id", "receiver_id"], log=log)
    export_graphml(edges, nodes)
    log.info("done: net_edges_week %d | net_nodes %d | net_edges_month %d | "
             "net_edges_quarter %d", len(edges), len(nodes), len(em), len(eq))


if __name__ == "__main__":
    main()
