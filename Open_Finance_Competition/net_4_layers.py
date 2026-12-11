"""net_4_layers.py — information-type layers of the OF transmission network.

Author: Pedro Feijo de Moraes

Consumes the pair x API joint panels written by scrape_23_of_pair_api.py
(of_pair_api_mix, of_pair_api_week) and answers what the bilateral network alone
cannot: who sends WHAT KIND of information to whom. Every API of the dashboard's
`api` axis is one LAYER of a multilayer directed network; layers are also rolled
up to the semantic categories of reference/of_endpoint_catalog.csv, so a
receiver's dependence can be read per information type — a bank may have many
sources for account data and a single source for credit data, and only the
per-category dependency HHI (net_layer_node_month) shows that.

KEY CORRECTNESS CHECK — the layers PARTITION the bilateral edge. Summing
net_layer_edges_week.total over api_id for every (date, phase, transmitter_id,
receiver_id) must reproduce net_edges_week.total for that key. The worst
relative deviation is logged and anything above --recon-tol (default 0.01%) is
FATAL (exit 1). The comparison is an OUTER join with zero fill, so a key present
on only one side counts as a 100% deviation and a missing tier-2 shard cannot
pass unnoticed. Everything else in this script is downstream of that identity.

Semantic mapping (measured, not assumed): the catalog is per-ENDPOINT and its
`api_id` column is the endpoint's own numeric id (api_id == endpoint_id for all
74 TD / 21 PI rows), whereas the `api` axis — and therefore of_pair_api_* —
keys layers by a SLUG ("accounts", "loans", "consents"). The two id spaces do
not meet. Resolution order per observed (phase, api_id): (1) exact api_id match
against the catalog aggregated by (phase, api_id), as the plan specifies; (2)
normalised-label match of api_name against the catalog aggregated by
(phase, api_group); (3) "unknown", logged. Route (2) is the one that fires: it
resolves 15/15 TD and 3/3 PI catalog families. Each layer's category is the one
holding the PLURALITY of that family's all-time endpoint volume
(catalog.alltime_total); the full share vector and the winning share are stored
in net_layer_api_map so the purity of every assignment is auditable (e.g. TD
`loans` is credit-detail on 82% of its endpoint volume, `resources` is
consent-mgmt on 100%). PI `payments-pix` / `payments-consents` carry no
api_name and no catalog family (~2% of PI volume) — they stay "unknown".

Weights doctrine (identical to net_2_build / net_3_structure): total_adj =
total x success_share(transmitter, week, phase), the server-side 200 share;
missing -> 1.0. success_share is taken from net_edges_week itself so the layer
panel is adjusted by exactly the same numbers as the canonical edge panel, with
net_quality_success_share (role="server") as the fallback source. The all-time
adjusted mix is DERIVED by aggregating the adjusted weekly panel — never from
of_pair_api_mix.total_alltime directly — so the weekly and all-time views are
consistent by construction; the raw of_pair_api_mix totals are still cross-
checked and the raw `total` column is kept alongside `total_adj` throughout.

Self-loops (transmitter_id == receiver_id) are kept + flagged in
net_layer_edges_week and EXCLUDED from every metric, panel and figure below.

Outputs (processed/, dual CSV+Parquet):
    net_layer_edges_week         date, phase, api_id, api_name,
                                 semantic_category, transmitter_id,
                                 receiver_id, total, total_adj, self_loop
    net_layer_api_map            phase, api_id, api_name, semantic_category,
                                 match_route, cat_share_top, n_endpoints,
                                 catalog_alltime, cat_share_<category> x N
    net_layer_summary            phase, layer_type ("api" | "category"),
                                 layer_key, grain ("alltime" | quarter),
                                 n_edges, n_nodes, n_transmitters, n_receivers,
                                 density, reciprocity, hhi_tx, hhi_rx, cr4_tx,
                                 total_adj, volume_share_of_phase
    net_layer_overlap            phase, layer_type, layer_a, layer_b,
                                 jaccard_edges, cosine_volume, n_edges_a,
                                 n_edges_b, n_shared  (all-time, ordered pairs)
    net_layer_node_month         month, phase, semantic_category, org_id,
                                 in_strength_adj, out_strength_adj, dep_hhi_in
    net_layer_dependency_alltime phase, semantic_category, transmitter_id,
                                 receiver_id, w_adj, share_in, share_out,
                                 choke_flag (share_in > 0.5)

Figures (Drafts/Open_Fin/Open_Finance_Competition/figures/):
    n13_layer_volume_mix.png     stacked area of adjusted volume by category
                                 per phase + all-time category shares
    n14_layer_overlap.png        category-level edge-set Jaccard heatmaps
    n15_layer_concentration.png  HHI tx/rx by category over quarters, the
                                 dep_hhi_in distribution by category in the
                                 latest quarter, choke-edge counts by category

Units: HHI, CR4, densities, Jaccard, cosine and all shares are in [0, 1]
(asserted). The `grain` column uses the literal string "alltime" for whole-
sample rows, matching net_3_structure's convention.

This script does NOT touch the report. Section 8 of NETWORK_OPFIN.md
(make_network_report.sec8_layers) reads of_pair_api_mix / of_pair_api_week
directly and fills itself in as soon as they exist — nothing here renames those
columns — so simply re-run make_network_report.py afterwards.

Usage (from Open-Finance/Code/Open_Fin/, after stage 11 = scrape_23_of_pair_api.py):
    python Open_Finance_Competition/net_4_layers.py
    python Open_Finance_Competition/net_4_layers.py --no-figures
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths                          # noqa: E402
import net_paper  # noqa: E402
import net_paper_text  # noqa: E402
from net_paper import txt  # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402

import networkx as nx   # noqa: E402
import numpy as np      # noqa: E402
import pandas as pd     # noqa: E402
import matplotlib       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROC = paths.PROCESSED
REF = paths.DATA_ROOT / "reference"
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
CAT_PALETTE = OKABE + ["#666666", "#8C564B", "#BBBBBB"]
PHASES = ["transactional-data", "payment-initiation"]
PHASE_SHORT = {"transactional-data": "TD", "payment-initiation": "PI"}
PHASE_COLOR = {"transactional-data": OKABE[0], "payment-initiation": OKABE[1]}
UNKNOWN = "unknown"
RECON_TOL = 1e-4          # 0.01% — the plan's fatal threshold for the partition check
CHOKE_THRESHOLD = 0.5

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 12})

log = logging.getLogger("net_4_layers")

LAYER_EDGE_COLS = ["date", "phase", "api_id", "api_name", "semantic_category",
                   "transmitter_id", "receiver_id", "total", "total_adj", "self_loop"]
SUMMARY_METRIC_COLS = ["n_edges", "n_nodes", "n_transmitters", "n_receivers", "density",
                       "reciprocity", "hhi_tx", "hhi_rx", "cr4_tx", "total_adj",
                       "volume_share_of_phase"]
OVERLAP_COLS = ["phase", "layer_type", "layer_a", "layer_b", "jaccard_edges",
                "cosine_volume", "n_edges_a", "n_edges_b", "n_shared"]
NODE_MONTH_COLS = ["month", "phase", "semantic_category", "org_id", "in_strength_adj",
                   "out_strength_adj", "dep_hhi_in"]
DEP_COLS = ["phase", "semantic_category", "transmitter_id", "receiver_id", "w_adj",
            "share_in", "share_out", "choke_flag"]
RECON_KEY = ["date", "phase", "transmitter_id", "receiver_id"]

# The catalog spells one TD family in English where the api axis uses Portuguese.
# Kept as data, not as a semantic decision: it only makes the two labels join.
LABEL_ALIAS = {"resources": "recursos"}


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_4_layers.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


# ---------------------------------------------------------------------------
# Loading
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


def _require(name: str, producer: str) -> pd.DataFrame:
    """Load a mandatory input or exit 2 with the command that produces it."""
    df = _load(name)
    if df is None or df.empty:
        log.error("missing input %s in %s — run %s first.", name, PROC, producer)
        log.error("the pair x API layer needs the overnight scrape: "
                  "`python Open_Finance_Competition/run_of_dashboard_scrapes.py --only 11` "
                  "(stage 11 = scrape_23_of_pair_api.py), then re-run this script.")
        raise SystemExit(2)
    log.info("read %s: %d rows", name, len(df))
    return df


def _as_bool(s: pd.Series) -> pd.Series:
    """Robust bool coercion: a CSV round-trip stores flags as 'True'/'False' strings."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))


# ---------------------------------------------------------------------------
# Semantic-category mapping (endpoint catalog -> api layer)
# ---------------------------------------------------------------------------

def _norm_label(s) -> str:
    """Fold an API / api_group label to a join key robust to the catalog's encoding.

    reference/of_endpoint_catalog.csv is read as latin-1 by project convention,
    which renders UTF-8 accents as mojibake ("Titulo" -> "TA-tulo"). Dropping
    EVERY non-ASCII character on both sides collapses the two spellings onto the
    same key, which plain accent-folding does not (the mojibake expands one
    accented character into two bytes that fold differently). The api axis
    prefixes the four TD credit families with "Operacoes de Credito - ", so only
    the text after the last " - " is used. Null / empty labels return "" and are
    never matched.
    """
    # `s` may be missing as None, float nan OR pd.NA depending on which dtype the
    # panel came back with; str(pd.NA) is "<NA>", which would fold to a truthy "na"
    # key and count as a NAME. Treat every missing flavour as unnamed.
    if s is None or (not isinstance(s, str) and pd.isna(s)):
        return ""
    s = str(s).strip()
    if not s or s.lower() in ("nan", "none", "<na>", "na"):
        return ""
    if " - " in s:
        s = s.rsplit(" - ", 1)[1]
    s = "".join(ch for ch in s if ord(ch) < 128)
    s = re.sub(r"[^a-z0-9]+", "", s.lower())
    return LABEL_ALIAS.get(s, s)


def _catalog_shares(cat: pd.DataFrame, key_col: str) -> tuple[dict, dict]:
    """Aggregate the per-endpoint catalog to one key -> (winner record, share vector).

    Returns two dicts keyed by (phase, key): the plurality record
    (semantic_category, cat_share_top, n_endpoints, catalog_alltime) and the full
    category -> share mapping. Ties break on the alphabetically first category so
    the mapping is deterministic across runs.
    """
    g = (cat.groupby(["phase", key_col, "semantic_category"], as_index=False)
         .agg(vol=("alltime_total", "sum"), n_ep=("endpoint_id", "nunique")))
    tot = g.groupby(["phase", key_col])["vol"].transform("sum")
    g["share"] = np.where(tot > 0, g["vol"] / tot.where(tot > 0), np.nan)
    tot_ep = g.groupby(["phase", key_col])["n_ep"].transform("sum")
    g["n_endpoints"] = tot_ep
    g["catalog_alltime"] = tot
    win = (g.sort_values(["vol", "semantic_category"], ascending=[False, True])
           .drop_duplicates(["phase", key_col]))
    best = {(p, k): {"semantic_category": c, "cat_share_top": float(s),
                     "n_endpoints": int(n), "catalog_alltime": float(t)}
            for p, k, c, s, n, t in win[["phase", key_col, "semantic_category", "share",
                                         "n_endpoints", "catalog_alltime"]]
            .itertuples(index=False)}
    vecs: dict = {}
    for p, k, c, s in g[["phase", key_col, "semantic_category", "share"]].itertuples(index=False):
        vecs.setdefault((p, k), {})[c] = float(s) if pd.notna(s) else np.nan
    return best, vecs


def build_api_category_map(cat: pd.DataFrame, apis: pd.DataFrame) -> pd.DataFrame:
    """One row per observed (phase, api_id): its semantic category + share vector.

    `apis` carries the distinct (phase, api_id, api_name) triples seen in the pair
    panels. See the module docstring for why the api_id route never fires on the
    current catalog and the label route does.
    """
    need = {"phase", "endpoint_id", "api_id", "api_group", "semantic_category",
            "alltime_total"}
    missing = need - set(cat.columns)
    if missing:
        log.error("of_endpoint_catalog.csv is missing columns %s", sorted(missing))
        raise SystemExit(2)
    cat = cat.copy()
    cat["semantic_category"] = cat["semantic_category"].fillna(UNKNOWN).astype(str)
    cat["alltime_total"] = pd.to_numeric(cat["alltime_total"], errors="coerce").fillna(0.0)
    cat["_api_key"] = cat["api_id"].astype(str).str.strip()
    cat["_lab_key"] = cat["api_group"].map(_norm_label)

    by_id, vec_id = _catalog_shares(cat, "_api_key")
    by_lab, vec_lab = _catalog_shares(cat, "_lab_key")
    categories = sorted(cat["semantic_category"].unique())

    rows: list[dict] = []
    for phase, api_id, api_name in apis[["phase", "api_id", "api_name"]].itertuples(index=False):
        k_id = (phase, str(api_id).strip())
        k_lab = (phase, _norm_label(api_name))
        if k_id in by_id:
            route, rec, vec = "api_id", by_id[k_id], vec_id.get(k_id, {})
        elif k_lab[1] and k_lab in by_lab:
            route, rec, vec = "label", by_lab[k_lab], vec_lab.get(k_lab, {})
        else:
            route = UNKNOWN
            rec = {"semantic_category": UNKNOWN, "cat_share_top": float("nan"),
                   "n_endpoints": 0, "catalog_alltime": 0.0}
            vec = {}
        row = {"phase": phase, "api_id": api_id, "api_name": api_name,
               "match_route": route, **rec}
        row.update({f"cat_share_{c}": float(vec.get(c, 0.0)) for c in categories})
        rows.append(row)

    if not rows:
        # Empty only if no input row carried a bilateral phase. Slicing an empty frame
        # by column name raises a bare KeyError; say what is actually wrong instead.
        log.error("no API layers to map: of_pair_api_mix / of_pair_api_week contain no "
                  "rows for phases %s (open-data has no receivers and is excluded) — "
                  "check that scrape_23_of_pair_api.py completed", PHASES)
        raise SystemExit(2)
    out = pd.DataFrame(rows)[
        ["phase", "api_id", "api_name", "semantic_category", "match_route",
         "cat_share_top", "n_endpoints", "catalog_alltime"]
        + [f"cat_share_{c}" for c in categories]]
    for route, n in out["match_route"].value_counts().items():
        log.info("semantic map: %d layer(s) resolved via the %s route", n, route)
    bad = out[out["match_route"] == UNKNOWN]
    for phase, api_id, api_name in bad[["phase", "api_id", "api_name"]].itertuples(index=False):
        log.warning("api_id %r (%s, name=%r) has no catalog family — semantic_category "
                    "= %r", api_id, phase, api_name, UNKNOWN)
    impure = out[(out["match_route"] != UNKNOWN) & (out["cat_share_top"] < 0.6)]
    for phase, api_id, c, s in impure[["phase", "api_id", "semantic_category",
                                       "cat_share_top"]].itertuples(index=False):
        log.info("layer %s (%s) -> %s on only %.0f%% of its endpoint volume "
                 "(plurality, not majority)", api_id, phase, c, 100 * s)
    log.info("net_layer_api_map: %d (phase, api_id) layers over %d categories",
             len(out), len(categories))
    return out


# ---------------------------------------------------------------------------
# Success adjustment (same numbers as net_2_build)
# ---------------------------------------------------------------------------

def build_success_lookup(ew: pd.DataFrame, quality: pd.DataFrame | None) -> pd.DataFrame:
    """(phase, date, transmitter_id) -> success_share, preferring net_edges_week.

    net_edges_week already carries the exact share net_2_build applied, so reusing
    it guarantees the layer panel and the canonical edge panel are adjusted by
    identical numbers. net_quality_success_share (server role) fills any key the
    edge panel does not cover; anything still missing is imputed to 1.0 by the
    caller, per the A4 doctrine.
    """
    key = ["phase", "date", "transmitter_id"]
    src = pd.DataFrame(columns=key + ["success_share"])
    if "success_share" in ew.columns:
        src = ew[key + ["success_share"]].drop_duplicates()
        dup = int(src.duplicated(key).sum())
        if dup:
            log.warning("net_edges_week has %d (phase, date, transmitter) keys with more "
                        "than one success_share — keeping the first", dup)
            src = src.drop_duplicates(key)
        log.info("success_share from net_edges_week: %d (phase, week, transmitter) keys",
                 len(src))
    if quality is not None and {"role", "org_id", "success_share"}.issubset(quality.columns):
        q = (quality[quality["role"] == "server"][["phase", "date", "org_id", "success_share"]]
             .rename(columns={"org_id": "transmitter_id"}).drop_duplicates(key))
        extra = q.merge(src[key], on=key, how="left", indicator=True)
        extra = extra[extra["_merge"] == "left_only"][key + ["success_share"]]
        if len(extra):
            log.info("success_share: %d extra keys taken from net_quality_success_share",
                     len(extra))
            src = pd.concat([src, extra], ignore_index=True)
    src["success_share"] = pd.to_numeric(src["success_share"], errors="coerce")
    return src


# ---------------------------------------------------------------------------
# net_layer_edges_week
# ---------------------------------------------------------------------------

def build_layer_edges_week(wk: pd.DataFrame, api_map: pd.DataFrame,
                           succ: pd.DataFrame) -> pd.DataFrame:
    """The layered weekly edge panel: raw `total` plus the adjusted `total_adj`."""
    need = {"date", "phase", "transmitter_id", "receiver_id", "api_id", "api_name", "total"}
    missing = need - set(wk.columns)
    if missing:
        log.error("of_pair_api_week is missing columns %s — check scrape_23_of_pair_api.py",
                  sorted(missing))
        raise SystemExit(2)
    e = wk[sorted(need)].copy()
    e = e[e["phase"].isin(PHASES)]
    tot = pd.to_numeric(e["total"], errors="coerce").fillna(0.0)
    # Call counts are integers; keep the int64 dtype net_edges_week.total uses so the
    # two panels compare (and print) identically. Never truncate silently.
    e["total"] = (tot.round().astype("int64")
                  if np.allclose(tot, np.round(tot)) else tot)
    # A NaN api_id is a NaN GROUP KEY: pandas drops it from the dedupe groupby below
    # and from every api-layer aggregation, so the volume would vanish from the `api`
    # partition while volume_share_of_phase still renormalised to 1 (the sanity assert
    # cannot see the loss). Give it the UNKNOWN slug so the partition stays exhaustive.
    n_noid = int(e["api_id"].isna().sum())
    if n_noid:
        log.warning("%d weekly rows have no api_id — assigned to the %r layer so the api "
                    "partition stays exhaustive", n_noid, UNKNOWN)
        e["api_id"] = e["api_id"].astype(object).fillna(UNKNOWN)
    # NaN api_name would silently drop rows from every groupby: label the layer by
    # its slug instead (PI's payments-pix / payments-consents arrive nameless).
    n_noname = int(e["api_name"].isna().sum())
    if n_noname:
        log.warning("%d weekly rows have no api_name — labelled by api_id instead", n_noname)
        e["api_name"] = e["api_name"].astype(object).fillna(
            e["api_id"].astype(object).astype(str))

    keys = ["date", "phase", "api_id", "api_name", "transmitter_id", "receiver_id"]
    n_dup = int(e.duplicated(keys).sum())
    if n_dup:
        log.warning("of_pair_api_week has %d duplicated %s rows — summed", n_dup, keys)
        e = e.groupby(keys, as_index=False)["total"].sum()

    cats = api_map[["phase", "api_id", "semantic_category"]]
    e = e.merge(cats, on=["phase", "api_id"], how="left")
    e["semantic_category"] = e["semantic_category"].fillna(UNKNOWN)

    e = e.merge(succ, on=["phase", "date", "transmitter_id"], how="left")
    n_imp = int(e["success_share"].isna().sum())
    e["success_share"] = e["success_share"].fillna(1.0).astype(float)
    e["total_adj"] = e["total"] * e["success_share"]
    e["self_loop"] = (e["transmitter_id"] == e["receiver_id"]).astype(bool)
    out = e[LAYER_EDGE_COLS].reset_index(drop=True)
    log.info("net_layer_edges_week: %d rows, %d imputed success shares, %d self-loop rows, "
             "%d rows in the %r category",
             len(out), n_imp, int(out["self_loop"].sum()),
             int((out["semantic_category"] == UNKNOWN).sum()), UNKNOWN)
    return out


# ---------------------------------------------------------------------------
# Reconciliation — the key correctness check
# ---------------------------------------------------------------------------

def reconcile(lw: pd.DataFrame, ew: pd.DataFrame, tol: float) -> None:
    """Assert the layers partition the bilateral edge; exit 1 on any breach.

    Outer join with zero fill so a key present on only one side is a 100%
    deviation. Relative deviation uses max(layer, edge) as the denominator
    (floored at 1) so it is symmetric and finite even for a zero-volume key.
    """
    # A NaN in any RECON_KEY column (e.g. a date that failed to parse) is dropped by
    # groupby on BOTH sides, so such a row would pass this check while being silently
    # absent from every dated grain yet counted in the all-time one. Fail loudly instead.
    for side, df in (("layer", lw), ("edges", ew)):
        nulls = df[RECON_KEY].isna().any(axis=1).sum()
        if nulls:
            log.error("%s panel has %d row(s) with a null value in the reconciliation "
                      "key %s — these would vanish from the dated grains without "
                      "failing the partition check", side, int(nulls), RECON_KEY)
            raise SystemExit(1)
    a = (lw.groupby(RECON_KEY, as_index=False)["total"].sum()
         .rename(columns={"total": "layer_total"}))
    b = (ew[ew["phase"].isin(PHASES)].groupby(RECON_KEY, as_index=False)["total"].sum()
         .rename(columns={"total": "edge_total"}))
    m = a.merge(b, on=RECON_KEY, how="outer")
    m["layer_total"] = pd.to_numeric(m["layer_total"], errors="coerce").fillna(0.0)
    m["edge_total"] = pd.to_numeric(m["edge_total"], errors="coerce").fillna(0.0)
    m["diff"] = m["layer_total"] - m["edge_total"]
    denom = m[["layer_total", "edge_total"]].max(axis=1).clip(lower=1.0)
    m["dev"] = m["diff"].abs() / denom

    n_bad = int((m["dev"] > tol).sum())
    worst = m.sort_values("dev", ascending=False).head(5)
    gross = float(m["diff"].abs().sum())
    base = float(m["edge_total"].sum())
    log.info("reconciliation: %d (date, phase, transmitter, receiver) keys compared; "
             "layer sum %.0f vs net_edges_week %.0f (gross abs gap %.0f = %.6f%%)",
             len(m), float(m["layer_total"].sum()), base, gross,
             100 * gross / max(base, 1.0))
    if len(worst):
        w = worst.iloc[0]
        log.info("worst relative deviation %.8f%% at %s %s %s -> %s "
                 "(layer %.0f vs edges %.0f)", 100 * float(w["dev"]), w["date"], w["phase"],
                 str(w["transmitter_id"])[:8], str(w["receiver_id"])[:8],
                 float(w["layer_total"]), float(w["edge_total"]))
    if n_bad:
        log.error("PARTITION CHECK FAILED: %d of %d keys deviate by more than %.4f%% — "
                  "the pair x API layers do NOT sum to net_edges_week.", n_bad, len(m),
                  100 * tol)
        for r in m[m["dev"] > tol].sort_values("dev", ascending=False).head(10) \
                .itertuples(index=False):
            log.error("  %s %s %s -> %s: layer %.0f vs edges %.0f (%.6f%%)",
                      r.date, r.phase, str(r.transmitter_id)[:8], str(r.receiver_id)[:8],
                      r.layer_total, r.edge_total, 100 * r.dev)
        log.error("likely causes: an incomplete tier-2 scrape (missing week__* shards) or a "
                  "date-grid drift between of_pair_week and of_pair_api_week. Re-run "
                  "`run_of_dashboard_scrapes.py --only 11` and `--only 12` (checks I/J).")
        raise SystemExit(1)
    log.info("PARTITION CHECK PASSED: every key reconciles within %.4f%%", 100 * tol)


def crosscheck_alltime(lw: pd.DataFrame, mix: pd.DataFrame) -> None:
    """Warn (never fail) if the weekly panel does not re-create of_pair_api_mix.

    The hard version of this identity is check I/J in check_of_consistency.py; here
    it only documents that deriving the all-time mix from the weekly panel — which
    is what every downstream table does — loses nothing.
    """
    need = {"phase", "transmitter_id", "receiver_id", "api_id", "total_alltime"}
    if not need.issubset(mix.columns):
        log.warning("of_pair_api_mix lacks %s — all-time cross-check skipped",
                    sorted(need - set(mix.columns)))
        return
    key = ["phase", "transmitter_id", "receiver_id", "api_id"]
    a = lw.groupby(key, as_index=False)["total"].sum().rename(columns={"total": "from_week"})
    b = (mix.groupby(key, as_index=False)["total_alltime"].sum()
         .rename(columns={"total_alltime": "from_mix"}))
    m = a.merge(b, on=key, how="outer")
    m["from_week"] = pd.to_numeric(m["from_week"], errors="coerce").fillna(0.0)
    m["from_mix"] = pd.to_numeric(m["from_mix"], errors="coerce").fillna(0.0)
    dev = (m["from_week"] - m["from_mix"]).abs() / \
        m[["from_week", "from_mix"]].max(axis=1).clip(lower=1.0)
    n_bad = int((dev > RECON_TOL).sum())
    if n_bad:
        log.warning("all-time cross-check: %d of %d (pair, api) cells differ between the "
                    "weekly panel and of_pair_api_mix (worst %.6f%%) — tier-2 may be "
                    "incomplete; all-time tables here follow the WEEKLY panel",
                    n_bad, len(m), 100 * float(dev.max()))
    else:
        log.info("all-time cross-check: %d (pair, api) cells re-created from the weekly "
                 "panel within %.4f%% of of_pair_api_mix", len(m), 100 * RECON_TOL)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _conc(strength: pd.Series, side: str) -> dict:
    """HHI and CR4 of one side's strength shares within a layer — shares in [0, 1]."""
    tot = float(strength.sum())
    if tot <= 0:
        return {f"hhi_{side}": float("nan"), f"cr4_{side}": float("nan")}
    sh = np.sort(strength.to_numpy(dtype=float) / tot)[::-1]
    return {f"hhi_{side}": float((sh ** 2).sum()), f"cr4_{side}": float(sh[:4].sum())}


def _layer_metrics(g: pd.DataFrame) -> dict:
    """Structural metrics for one layer x grain, from unique directed edges.

    `g` holds one row per (transmitter_id, receiver_id) with the summed total_adj
    and NO self-loops. density / reciprocity use nx on the binary graph so their
    definitions are identical to net_3_structure's global metrics.
    """
    G = nx.DiGraph()
    G.add_edges_from(zip(g["transmitter_id"], g["receiver_id"]))
    n, m = G.number_of_nodes(), G.number_of_edges()
    out_s = g.groupby("transmitter_id")["total_adj"].sum()
    in_s = g.groupby("receiver_id")["total_adj"].sum()
    rec = {
        "n_edges": m,
        "n_nodes": n,
        "n_transmitters": int(out_s.size),
        "n_receivers": int(in_s.size),
        "density": float(nx.density(G)) if n > 1 else float("nan"),
        "reciprocity": float(nx.overall_reciprocity(G)) if m else float("nan"),
        "total_adj": float(g["total_adj"].sum()),
    }
    rec.update(_conc(out_s, "tx"))
    rec.update(_conc(in_s, "rx"))
    return rec


def _grain_edges(e: pd.DataFrame, layer_col: str,
                 alltime_only: bool = False) -> pd.DataFrame:
    """Unique directed edges per (phase, grain, layer_key): quarters + one alltime row.

    ``alltime_only`` is for --from-mix, where the input has no weekly resolution: the
    quarter block would then emit a second set of rows already labelled "alltime".
    """
    base = ["phase", layer_col, "transmitter_id", "receiver_id"]
    a = (e.groupby(base, as_index=False)["total_adj"].sum()
         .rename(columns={layer_col: "layer_key"}))
    a["grain"] = "alltime"
    if alltime_only:
        return a
    q = (e.groupby(["quarter"] + base, as_index=False)["total_adj"].sum()
         .rename(columns={"quarter": "grain", layer_col: "layer_key"}))
    return pd.concat([q, a], ignore_index=True)


# ---------------------------------------------------------------------------
# net_layer_summary
# ---------------------------------------------------------------------------

def build_layer_edges_alltime(mix: pd.DataFrame, api_map: pd.DataFrame,
                              ew: pd.DataFrame) -> pd.DataFrame:
    """All-time layered edge panel from `of_pair_api_mix` alone (--from-mix).

    Tier 1 of scrape_23 answers "who sends WHAT to whom" at the all-time grain; tier 2
    adds the weekly series and costs ~68k requests. This path lets the per-layer
    STRUCTURE (density, reciprocity, concentration, dependency by information type) be
    measured from tier 1 only.

    The adjusted weight is built the honest way round: the pair's all-time adjusted
    total is taken EXACTLY from net_edges_week (the sum over weeks of
    total x success_share), then split across that pair's layers by their observed
    all-time volume shares. That is exact at the pair level and assumes only that a
    pair's API composition does not co-vary with its weekly success rate — an
    approximation, and the reason this panel is not a substitute for tier 2.
    """
    need = {"phase", "transmitter_id", "receiver_id", "api_id", "api_name",
            "total_alltime"}
    missing = need - set(mix.columns)
    if missing:
        log.error("of_pair_api_mix is missing columns %s — check "
                  "scrape_23_of_pair_api.py", sorted(missing))
        raise SystemExit(2)
    e = mix[mix["phase"].isin(PHASES)].copy()
    e["total"] = pd.to_numeric(e["total_alltime"], errors="coerce").fillna(0).astype("int64")

    pair = ["phase", "transmitter_id", "receiver_id"]
    share = e.groupby(pair)["total"].transform("sum")
    e["_share"] = np.where(share > 0, e["total"] / share.where(share > 0), 0.0)

    adj = (ew[ew["phase"].isin(PHASES)].groupby(pair, as_index=False)["total_adj"].sum()
           .rename(columns={"total_adj": "_pair_adj"}))
    raw = (ew[ew["phase"].isin(PHASES)].groupby(pair, as_index=False)["total"].sum()
           .rename(columns={"total": "_pair_raw"}))
    before = len(e)
    e = e.merge(adj, on=pair, how="left").merge(raw, on=pair, how="left")
    assert len(e) == before, "pair join changed the row count"
    if e["_pair_adj"].isna().any():
        n = int(e["_pair_adj"].isna().sum())
        log.error("%d layer row(s) reference a pair absent from net_edges_week — the "
                  "two panels are from different vintages; re-run net_2_build.py", n)
        raise SystemExit(1)
    # Pair totals must already agree (consistency check I); refuse to proceed if not.
    bad = e.groupby(pair).agg(mix_tot=("total", "sum"), edge_tot=("_pair_raw", "first"))
    off = bad[bad["mix_tot"] != bad["edge_tot"]]
    if len(off):
        log.error("%d pair(s) where of_pair_api_mix does not sum to net_edges_week "
                  "(worst %s) — the layer split does not partition the edge",
                  len(off), off.head(1).to_dict("records"))
        raise SystemExit(1)

    e["total_adj"] = e["_pair_adj"] * e["_share"]
    e = e.merge(api_map[["phase", "api_id", "semantic_category"]],
                on=["phase", "api_id"], how="left")
    e["semantic_category"] = e["semantic_category"].fillna("unknown")
    e["self_loop"] = e["transmitter_id"] == e["receiver_id"]
    e["quarter"] = "alltime"
    log.info("all-time layer panel: %d rows, %d pairs, %d layers (adjusted volume %s)",
             len(e), e.groupby(pair).ngroups, e["api_id"].nunique(),
             f"{e['total_adj'].sum():,.0f}")
    return e.drop(columns=["_share", "_pair_adj", "_pair_raw", "total_alltime"])


def build_layer_summary(e: pd.DataFrame, alltime_only: bool = False) -> pd.DataFrame:
    """Per-layer structure at both layer types, all-time and per quarter.

    `volume_share_of_phase` is normalised WITHIN a (phase, grain, layer_type)
    block, so the shares of either partition sum to 1 (asserted downstream).
    """
    rows: list[dict] = []
    for layer_type, col in (("api", "api_id"), ("category", "semantic_category")):
        ge = _grain_edges(e, col, alltime_only=alltime_only)
        for (ph, grain, key), g in ge.groupby(["phase", "grain", "layer_key"], sort=True):
            rec = {"phase": ph, "layer_type": layer_type, "layer_key": key, "grain": grain}
            rec.update(_layer_metrics(g))
            rows.append(rec)
    df = pd.DataFrame(rows)
    tot = df.groupby(["phase", "layer_type", "grain"])["total_adj"].transform("sum")
    df["volume_share_of_phase"] = np.where(tot > 0, df["total_adj"] / tot.where(tot > 0),
                                           np.nan)
    df = df[["phase", "layer_type", "layer_key", "grain"] + SUMMARY_METRIC_COLS]
    log.info("net_layer_summary: %d rows (%d api-layer, %d category-layer)", len(df),
             int((df["layer_type"] == "api").sum()),
             int((df["layer_type"] == "category").sum()))
    return df


# ---------------------------------------------------------------------------
# net_layer_overlap
# ---------------------------------------------------------------------------

def build_layer_overlap(e: pd.DataFrame) -> pd.DataFrame:
    """All-time pairwise layer similarity within a phase, for both layer types.

    jaccard_edges compares the binary edge SETS; cosine_volume compares the
    all-time adjusted weight vectors over the union of edges (absent edges weigh
    0, so only shared edges enter the numerator). Every ordered pair is emitted,
    diagonal included, so consumers can pivot straight to a square matrix.
    """
    rows: list[dict] = []
    for layer_type, col in (("api", "api_id"), ("category", "semantic_category")):
        agg = e.groupby(["phase", col, "transmitter_id", "receiver_id"],
                        as_index=False)["total_adj"].sum()
        for ph, gph in agg.groupby("phase", sort=True):
            vec = {k: dict(zip(zip(sub["transmitter_id"], sub["receiver_id"]),
                               sub["total_adj"].astype(float)))
                   for k, sub in gph.groupby(col, sort=True)}
            norms = {k: float(np.sqrt(sum(w * w for w in v.values()))) for k, v in vec.items()}
            for a in sorted(vec):
                for b in sorted(vec):
                    va, vb = vec[a], vec[b]
                    shared = set(va) & set(vb)
                    union = len(va) + len(vb) - len(shared)
                    dot = sum(va[k] * vb[k] for k in shared)
                    den = norms[a] * norms[b]
                    rows.append({
                        "phase": ph, "layer_type": layer_type, "layer_a": a, "layer_b": b,
                        "jaccard_edges": len(shared) / union if union else float("nan"),
                        "cosine_volume": dot / den if den > 0 else float("nan"),
                        "n_edges_a": len(va), "n_edges_b": len(vb), "n_shared": len(shared),
                    })
    df = pd.DataFrame(rows)[OVERLAP_COLS]
    log.info("net_layer_overlap: %d ordered layer pairs", len(df))
    return df


# ---------------------------------------------------------------------------
# net_layer_node_month — dependency concentration BY information type
# ---------------------------------------------------------------------------

def build_layer_node_month(e: pd.DataFrame) -> pd.DataFrame:
    """Per (month, phase, category, org): strengths + the receiver's inflow HHI.

    dep_hhi_in is the HHI of a receiver's inflow portfolio across transmitters
    WITHIN one information type — the object that says whether a bank's sourcing
    is diversified for account data but single-sourced for credit data. Receivers
    with no adjusted inflow that month get NaN, never 0.
    """
    g = e.copy()
    g["month"] = g["date"].str[:7]
    keys = ["month", "phase", "semantic_category"]
    edge = g.groupby(keys + ["transmitter_id", "receiver_id"],
                     as_index=False)["total_adj"].sum()

    out_s = (edge.groupby(keys + ["transmitter_id"], as_index=False)["total_adj"].sum()
             .rename(columns={"transmitter_id": "org_id", "total_adj": "out_strength_adj"}))
    in_s = (edge.groupby(keys + ["receiver_id"], as_index=False)["total_adj"].sum()
            .rename(columns={"receiver_id": "org_id", "total_adj": "in_strength_adj"}))

    infl = edge.groupby(keys + ["receiver_id"])["total_adj"].transform("sum")
    pos = edge[infl > 0].copy()
    pos["sh2"] = (pos["total_adj"] / infl[infl > 0]) ** 2
    dep = (pos.groupby(keys + ["receiver_id"], as_index=False)["sh2"].sum()
           .rename(columns={"receiver_id": "org_id", "sh2": "dep_hhi_in"}))

    df = (out_s.merge(in_s, on=keys + ["org_id"], how="outer")
          .merge(dep, on=keys + ["org_id"], how="left"))
    for c in ("in_strength_adj", "out_strength_adj"):
        df[c] = df[c].fillna(0.0).astype(float)
    df = df[NODE_MONTH_COLS]
    log.info("net_layer_node_month: %d (month, phase, category, org) rows (%d with a "
             "dependency HHI)", len(df), int(df["dep_hhi_in"].notna().sum()))
    return df


# ---------------------------------------------------------------------------
# net_layer_dependency_alltime — choke points BY information type
# ---------------------------------------------------------------------------

def build_layer_dependency(e: pd.DataFrame) -> pd.DataFrame:
    """All-time per-category edge dependency; choke_flag = share_in > 0.5."""
    dep = (e.groupby(["phase", "semantic_category", "transmitter_id", "receiver_id"],
                     as_index=False)["total_adj"].sum()
           .rename(columns={"total_adj": "w_adj"}))
    grp = ["phase", "semantic_category"]
    infl = dep.groupby(grp + ["receiver_id"])["w_adj"].transform("sum")
    outf = dep.groupby(grp + ["transmitter_id"])["w_adj"].transform("sum")
    dep["share_in"] = np.where(infl > 0, dep["w_adj"] / infl.where(infl > 0), np.nan)
    dep["share_out"] = np.where(outf > 0, dep["w_adj"] / outf.where(outf > 0), np.nan)
    dep["choke_flag"] = dep["share_in"] > CHOKE_THRESHOLD      # NaN share -> False
    dep = dep[DEP_COLS]
    log.info("net_layer_dependency_alltime: %d rows (%d choke edges over %d receivers)",
             len(dep), int(dep["choke_flag"].sum()),
             int(dep.loc[dep["choke_flag"], "receiver_id"].nunique()))
    return dep


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, fname: str) -> None:
    net_paper_text.apply(fig, fname)                     # Part S: paper only
    out = net_paper.prepare(fig, FIG, fname, PAPER_PANELS.get(fname, ()))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info("figure written: %s", out)


def _cat_order(cats) -> list[str]:
    """Stable category order: alphabetical, with `unknown` pushed to the end."""
    cs = sorted({str(c) for c in cats})
    return [c for c in cs if c != UNKNOWN] + ([UNKNOWN] if UNKNOWN in cs else [])


def _cat_colors(cats: list[str]) -> dict:
    return {c: CAT_PALETTE[i % len(CAT_PALETTE)] for i, c in enumerate(cats)}


def _guarded(name: str, fn, *args) -> None:
    """Run a figure builder; a missing or empty layer degrades to a warning."""
    try:
        fn(*args)
    except Exception as exc:                       # pragma: no cover - defensive
        log.warning("%s skipped: %s: %s", name, type(exc).__name__, exc)


def fig_layer_volume_mix(e: pd.DataFrame, order: list[str], colors: dict) -> None:
    """n13: monthly stacked area of adjusted volume by category + all-time shares."""
    if e.empty:
        log.warning("n13: no non-self-loop layer edges, skipping")
        return
    g = e.copy()
    g["month"] = g["date"].str[:7]
    phs = net_paper.phases(PHASES)          # TD only under --paper (Part I)
    top, bot = ("ab", "cd") if len(phs) == 2 else ("a" * len(phs), "b" * len(phs))
    fig, axes = plt.subplots(2, len(phs), figsize=(13.5 * len(phs) / 2, 9), squeeze=False)
    for j, phase in enumerate(phs):
        ax, ax2 = axes[0, j], axes[1, j]
        sub = g[g["phase"] == phase]
        if sub.empty:
            log.warning("n13: no %s rows", phase)
            ax.set_axis_off()
            ax2.set_axis_off()
            continue
        piv = (sub.pivot_table(index="month", columns="semantic_category",
                               values="total_adj", aggfunc="sum", fill_value=0.0)
               .sort_index())
        cats = [c for c in order if c in piv.columns]
        x = pd.to_datetime(pd.Series(piv.index.astype(str)) + "-01")
        ax.stackplot(x, [piv[c].to_numpy(dtype=float) for c in cats], labels=cats,
                     colors=[colors[c] for c in cats])
        ax.set_title(f"({top[j]}) {PHASE_SHORT[phase]} adjusted volume by information type")
        ax.set_ylabel("adjusted calls per month")
        ax.tick_params(axis="x", labelsize=7)
        ax.legend(fontsize=6, ncol=2, loc="upper left", framealpha=0.85)

        sh = sub.groupby("semantic_category")["total_adj"].sum()
        sh = (sh / sh.sum()).sort_values()
        ax2.barh(range(len(sh)), sh.to_numpy(dtype=float),
                 color=[colors.get(c, "#999999") for c in sh.index])
        ax2.set_yticks(range(len(sh)))
        ax2.set_yticklabels(list(sh.index), fontsize=8)
        ax2.set_xlim(0, 1)
        ax2.set_xlabel("share of all-time adjusted volume")
        ax2.set_title(f"({bot[j]}) {PHASE_SHORT[phase]} all-time category shares")
        for i, v in enumerate(sh.to_numpy(dtype=float)):
            ax2.text(min(v + 0.015, 0.97), i, f"{100 * v:.1f}%", va="center", fontsize=7)
    fig.suptitle("Information-type composition of bilateral transmission "
                 "(self-loops excluded, success-adjusted)", y=1.0, fontsize=13)
    _save(fig, "n13_layer_volume_mix.png")


def fig_layer_overlap(ov: pd.DataFrame, order: list[str]) -> None:
    """n14: category-level edge-set Jaccard heatmaps, one panel per phase."""
    d = ov[ov["layer_type"] == "category"]
    if d.empty:
        log.warning("n14: no category-level overlap rows, skipping")
        return
    phs = net_paper.phases(PHASES)          # TD only under --paper (Part I)
    fig, axes = plt.subplots(1, len(phs), figsize=(7 * len(phs), 6.5), squeeze=False)
    for j, phase in enumerate(phs):
        ax = axes[0][j]
        ax.grid(False)
        sub = d[d["phase"] == phase]
        if sub.empty:
            log.warning("n14: no %s overlap rows", phase)
            ax.set_axis_off()
            continue
        labels = [c for c in order
                  if c in set(sub["layer_a"]).union(set(sub["layer_b"]))]
        M = (sub.pivot_table(index="layer_a", columns="layer_b", values="jaccard_edges")
             .reindex(index=labels, columns=labels))
        A = M.to_numpy(dtype=float)
        im = ax.imshow(A, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        for r in range(A.shape[0]):
            for c in range(A.shape[1]):
                v = A[r, c]
                if not np.isfinite(v):
                    continue
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 else "#222222")
        ax.set_title(f"({'ab'[j]}) {PHASE_SHORT[phase]} — edge-set Jaccard between "
                     "information types")
        fig.colorbar(im, ax=ax, shrink=0.72, label="Jaccard (1 = identical pair sets)")
    fig.suptitle("Do information types travel over the same edges? "
                 "(all-time, self-loops excluded)", y=1.0, fontsize=13)
    _save(fig, "n14_layer_overlap.png")


def fig_layer_concentration(summary: pd.DataFrame, e: pd.DataFrame, dep: pd.DataFrame,
                            order: list[str], colors: dict) -> None:
    """n15: 2x2 concentration panel — HHI tx/rx by quarter, dep_hhi_in, choke counts."""
    if net_paper.is_paper():
        # Part S4 (Pedro 2026-11-22): the paper keeps panels (a) and (b) only, as one row.
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.5, 4.8))
        ax_c = ax_d = None
    else:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
        (ax_a, ax_b), (ax_c, ax_d) = axes
    td = "transactional-data"
    drawn = 0

    s = summary[(summary["layer_type"] == "category") & (summary["phase"] == td)
                & (summary["grain"] != "alltime")].copy()
    # --from-mix has only the all-time grain, so the quarterly series would leave two
    # blank panels. Fall back to an all-time bar chart of the same quantity rather than
    # publishing an empty axis, and say which one is drawn in the title.
    quarterly = not s.empty
    if not quarterly:
        s = summary[(summary["layer_type"] == "category") & (summary["phase"] == td)
                    & (summary["grain"] == "alltime")].copy()
        log.info("n15: no quarterly grain (--from-mix) — panels (a)/(b) show the "
                 "all-time HHI per information type instead")
    suffix = "by quarter" if quarterly else "all-time"
    for ax, col, lab in ((ax_a, "hhi_tx", "transmission"), (ax_b, "hhi_rx", "reception")):
        if s.empty:
            log.warning("n15: no TD category rows for the %s panel", lab)
            continue
        drawn += 1
        if quarterly:
            for c in order:
                sub = s[s["layer_key"] == c].sort_values("grain")
                if sub.empty:
                    continue
                x = pd.PeriodIndex(sub["grain"], freq="Q").to_timestamp()
                ax.plot(x, sub[col], color=colors.get(c, "#999999"), lw=1.3, marker="o",
                        ms=2.5, label=c)
            ax.tick_params(axis="x", labelsize=7)
        else:
            cats = [c for c in order if (s["layer_key"] == c).any()]
            vals = [float(s.loc[s["layer_key"] == c, col].iloc[0]) for c in cats]
            ax.bar(range(len(cats)), vals,
                   color=[colors.get(c, "#999999") for c in cats])
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=8)
            for i, v in enumerate(vals):
                ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=7)
            ax.set_ylim(0, max(vals) * 1.35 if vals else 1.0)
        ax.set_ylabel("HHI (0–1)")
        if quarterly:
            ax.set_ylim(0, 1.02)
    ax_a.set_title(f"(a) TD: HHI of transmission within each information type ({suffix})")
    ax_b.set_title(f"(b) TD: HHI of reception within each information type ({suffix})")
    if quarterly and ax_a.get_legend_handles_labels()[0]:
        ax_a.legend(fontsize=6, ncol=2)

    # (c) dep_hhi_in across receivers, latest quarter, computed here so the panel is
    # at the quarter grain the caption claims (net_layer_node_month is monthly).
    q = e[e["phase"] == td].copy()
    if ax_c is None:                     # paper variant: no panel (c)
        pass
    elif q.empty:
        log.warning("n15: no TD edges for the dependency panel")
    else:
        last_q = sorted(q["quarter"].unique())[-1]
        q = q[q["quarter"] == last_q]
        agg = q.groupby(["semantic_category", "transmitter_id", "receiver_id"],
                        as_index=False)["total_adj"].sum()
        infl = agg.groupby(["semantic_category", "receiver_id"])["total_adj"].transform("sum")
        agg = agg[infl > 0].copy()
        agg["sh2"] = (agg["total_adj"] / infl[infl > 0]) ** 2
        hh = agg.groupby(["semantic_category", "receiver_id"], as_index=False)["sh2"].sum()
        cats = [c for c in order if c in set(hh["semantic_category"])]
        for i, c in enumerate(cats):
            v = hh.loc[hh["semantic_category"] == c, "sh2"]
            p25, med, p75 = v.quantile([0.25, 0.5, 0.75])
            ax_c.vlines(i, p25, p75, color=colors.get(c, "#999999"), lw=6, alpha=0.5)
            ax_c.plot([i], [med], marker="o", ms=6, color=colors.get(c, "#999999"))
            ax_c.text(i, 1.03, f"n={len(v)}", ha="center", fontsize=6, color="#555555")
        ax_c.set_xticks(range(len(cats)))
        ax_c.set_xticklabels(cats, rotation=45, ha="right", fontsize=7)
        ax_c.set_ylim(0, 1.10)
        ax_c.set_ylabel("dependency HHI of receiver inflow")
        ax_c.set_title(f"(c) TD {last_q}: receiver dependency by information type\n"
                       "(median dot, p25–p75 bar)")
        drawn += 1

    ch = dep[dep["choke_flag"]]
    if ax_d is None:                     # paper variant: no panel (d)
        pass
    elif ch.empty:
        log.warning("n15: no choke edges to plot")
    else:
        cnt = (ch.groupby(["semantic_category", "phase"]).size().unstack(fill_value=0)
               .reindex(columns=net_paper.phases(PHASES), fill_value=0))
        cats = [c for c in order if c in cnt.index]
        cnt = cnt.reindex(index=cats, fill_value=0)
        xs = np.arange(len(cats))
        w = 0.38
        _phs = net_paper.phases(PHASES)    # TD only under --paper (Part I)
        for k, phase in enumerate(_phs):
            ax_d.bar(xs + (k - (len(_phs) - 1) / 2) * w, cnt[phase].to_numpy(dtype=float), width=w,
                     color=PHASE_COLOR[phase], label=PHASE_SHORT[phase])
        ax_d.set_xticks(xs)
        ax_d.set_xticklabels(cats, rotation=45, ha="right", fontsize=7)
        ax_d.set_ylabel(txt("choke edges (share_in > 0.5)",
                            "Choke edges (more than half of receiver inflow)"))
        ax_d.set_title("(d) all-time choke edges by information type")
        ax_d.legend(fontsize=8)
        drawn += 1
    if not drawn:
        log.warning("n15: every panel is empty, not writing a blank figure")
        plt.close(fig)
        return
    _save(fig, "n15_layer_concentration.png")


# ---------------------------------------------------------------------------
# Sanity asserts
# ---------------------------------------------------------------------------

def _assert_in_range(df: pd.DataFrame, table: str, col: str, lo: float, hi: float,
                     lo_open: bool = False) -> None:
    if col not in df.columns:
        return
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


def _sanity(summary: pd.DataFrame, ov: pd.DataFrame, nm: pd.DataFrame,
            dep: pd.DataFrame) -> None:
    for c in ("hhi_tx", "hhi_rx", "cr4_tx", "reciprocity", "volume_share_of_phase"):
        _assert_in_range(summary, "net_layer_summary", c, 0.0, 1.0)
    _assert_in_range(summary, "net_layer_summary", "density", 0.0, 1.0, lo_open=True)
    for c in ("jaccard_edges", "cosine_volume"):
        _assert_in_range(ov, "net_layer_overlap", c, 0.0, 1.0)
    _assert_in_range(nm, "net_layer_node_month", "dep_hhi_in", 0.0, 1.0)
    for c in ("share_in", "share_out"):
        _assert_in_range(dep, "net_layer_dependency_alltime", c, 0.0, 1.0)

    # The two layer partitions must each exhaust the phase's volume in every grain.
    # min_count=1: a block whose adjusted volume is entirely zero has an all-NaN share
    # column, and a plain .sum() would report 0.0 for it (skipna) and fail this assert
    # on a legitimately empty layer. NaN blocks are skipped, not treated as breaches.
    sh = (summary.groupby(["phase", "layer_type", "grain"])["volume_share_of_phase"]
          .sum(min_count=1).dropna())
    bad = sh[(sh - 1.0).abs() > 1e-6]
    assert bad.empty, f"volume_share_of_phase does not sum to 1 for {list(bad.index)[:5]}"
    log.info("sanity asserts passed (HHI/CR4/shares/Jaccard/cosine in [0,1]; density in "
             "(0,1]; each layer partition's volume shares sum to 1)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# Panels behind each figure, for the paper sidecar (net_paper.prepare).
PAPER_PANELS = {
    "n13_layer_volume_mix.png": ("of_pair_api_week",),   # paper: types (2026-12-10)
    "n14_layer_overlap.png": ("net_layer_overlap",),
    "n15_layer_concentration.png": ("net_layer_summary", "net_layer_edges_week",
                                    "net_layer_dependency_alltime"),
}


def fig_types_paper() -> None:
    """n13 under --paper (Appendix A.3, 2026-12-10): weekly raw calls by type of data
    (net_17's grouping) and consent management, transactional data, self pairs out."""
    import net_17_demand_mix as d17
    import net_23_layer_types as n23
    import matplotlib.dates as mdates
    d = net_paper.cut(d17.load_pair_api(), "of_pair_api_week")
    fig, ax = plt.subplots(figsize=(11, 5.0))
    n23.draw_types(ax, d17.pair_week(d))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    _save(fig, "n13_layer_volume_mix.png")


def _paper_figures() -> None:
    """--paper: n13-n15 from the STORED layer panels, cut to the paper's last week.

    Nothing is rebuilt or written; the pooled panels (summary, overlap, dependency)
    cannot be cut, only recorded, and the sidecar says how far each runs."""
    net_paper.set_paper(True, "net_4_layers.py")
    lw = net_paper.cut(_require("net_layer_edges_week", "net_4_layers.py"),
                       "net_layer_edges_week")
    e = lw[~_as_bool(lw["self_loop"])].copy()
    e["quarter"] = pd.PeriodIndex(pd.to_datetime(e["date"]), freq="Q").astype(str)
    summary = net_paper.seen(_require("net_layer_summary", "net_4_layers.py"),
                             "net_layer_summary")
    overlap = net_paper.seen(_require("net_layer_overlap", "net_4_layers.py"),
                             "net_layer_overlap")
    dep = net_paper.seen(_require("net_layer_dependency_alltime", "net_4_layers.py"),
                         "net_layer_dependency_alltime")
    order = _cat_order(e["semantic_category"])
    colors = _cat_colors(order)
    _guarded("n13_layer_volume_mix.png", fig_types_paper)
    _guarded("n14_layer_overlap.png", fig_layer_overlap, overlap, order)
    _guarded("n15_layer_concentration.png", fig_layer_concentration, summary, e, dep,
             order, colors)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Information-type layer analysis of the OF transmission network "
                    "(reads of_pair_api_mix / of_pair_api_week from stage 11, writes the "
                    "net_layer_* panels and figures n13-n15).")
    ap.add_argument("--recon-tol", type=float, default=RECON_TOL,
                    help="max relative deviation of the layer partition from "
                         "net_edges_week before failing (default 1e-4 = 0.01%%)")
    ap.add_argument("--no-figures", action="store_true",
                    help="write the panels only, skip n13-n15")
    ap.add_argument("--from-mix", action="store_true",
                    help="ALL-TIME ONLY: build the layer panels from of_pair_api_mix "
                         "(scrape_23 tier 1) without of_pair_api_week (tier 2). Gives "
                         "per-layer structure and dependency but no weekly series; "
                         "skips net_layer_edges_week and net_layer_node_month.")
    ap.add_argument("--paper", action="store_true",
                    help="draw the paper variants into figures/paper/ from the STORED "
                         "panels (net_paper.py); estimates and writes nothing")
    args = ap.parse_args()
    _setup_logging()
    t0 = time.perf_counter()
    if args.paper:
        _paper_figures()
        return

    mix = _require("of_pair_api_mix", "scrape_23_of_pair_api.py (stage 11)")
    if args.from_mix:
        wk = None
        log.info("--from-mix: all-time layer structure from tier 1 only; the weekly "
                 "layer series (net_layer_edges_week, net_layer_node_month) needs "
                 "tier 2 and is skipped")
    else:
        wk = _require("of_pair_api_week", "scrape_23_of_pair_api.py (stage 11)")
    ew = _require("net_edges_week", "net_2_build.py")
    quality = _load("net_quality_success_share")
    if quality is None:
        log.warning("net_quality_success_share absent — success shares come from "
                    "net_edges_week only")
    cat_path = REF / "of_endpoint_catalog.csv"
    if not cat_path.exists():
        log.error("missing %s — required for the semantic-category mapping", cat_path)
        raise SystemExit(2)
    catalog = pd.read_csv(cat_path, encoding="latin-1")   # latin-1: project convention
    log.info("read of_endpoint_catalog.csv: %d endpoints", len(catalog))

    # Check the columns BEFORE slicing: build_layer_edges_week has a friendly missing-
    # column message, but this slice runs first and would raise a bare KeyError.
    sources = [("of_pair_api_mix", mix)] if args.from_mix else \
        [("of_pair_api_week", wk), ("of_pair_api_mix", mix)]
    for nm_, df_ in sources:
        miss = [c for c in ("phase", "api_id", "api_name") if c not in df_.columns]
        if miss:
            log.error("%s is missing column(s) %s (found: %s) — check "
                      "scrape_23_of_pair_api.py", nm_, miss, list(df_.columns))
            raise SystemExit(2)
    apis = (pd.concat([df_[["phase", "api_id", "api_name"]] for _, df_ in sources],
                      ignore_index=True)
            .dropna(subset=["api_id"]))
    # One nameless shard row must not decide a whole family's category: the label
    # route is the ONLY one that fires, so keep a NAMED row per (phase, api_id)
    # whenever any shard reported one. Plain drop_duplicates keeps whichever row
    # happens to come first, which silently sends e.g. TD `loans` to "unknown".
    apis = (apis.assign(_named=apis["api_name"].map(_norm_label).ne(""))
            .sort_values(["phase", "api_id", "_named"], ascending=[True, True, False],
                         kind="stable")
            .drop_duplicates(["phase", "api_id"])
            .drop(columns="_named"))
    apis = apis[apis["phase"].isin(PHASES)]
    api_map = build_api_category_map(catalog, apis)

    if args.from_mix:
        lw = build_layer_edges_alltime(mix, api_map, ew)
    else:
        succ = build_success_lookup(ew, quality)
        lw = build_layer_edges_week(wk, api_map, succ)
        reconcile(lw, ew, args.recon_tol)
        crosscheck_alltime(lw, mix)

    # Every metric below runs on the self-loop-free view with a quarter grain.
    e = lw[~_as_bool(lw["self_loop"])].copy()
    if not args.from_mix:                       # --from-mix already carries "alltime"
        e["quarter"] = pd.PeriodIndex(pd.to_datetime(e["date"]), freq="Q").astype(str)
    log.info("metrics view: %d rows after dropping %d self-loop rows",
             len(e), len(lw) - len(e))
    if e.empty:
        # Downstream builders would raise a bare KeyError on the empty frame; say why.
        log.error("every layer edge is a self-loop — there is no inter-institution "
                  "layer to measure, so no net_layer_* panel or figure can be built. "
                  "Check of_pair_api_week: it should hold the realized bilateral pairs.")
        raise SystemExit(2)

    summary = build_layer_summary(e, alltime_only=args.from_mix)
    overlap = build_layer_overlap(e)
    node_month = pd.DataFrame() if args.from_mix else build_layer_node_month(e)
    dep = build_layer_dependency(e)
    _sanity(summary, overlap, node_month, dep)

    if not args.from_mix:
        atomic_write_outputs(lw, PROC, "net_layer_edges_week",
                             sort_cols=["phase", "date", "api_id", "transmitter_id",
                                        "receiver_id"], log=log)
    atomic_write_outputs(api_map, PROC, "net_layer_api_map",
                         sort_cols=["phase", "api_id"], log=log)
    atomic_write_outputs(summary, PROC, "net_layer_summary",
                         sort_cols=["phase", "layer_type", "grain", "layer_key"], log=log)
    atomic_write_outputs(overlap, PROC, "net_layer_overlap",
                         sort_cols=["phase", "layer_type", "layer_a", "layer_b"], log=log)
    if not args.from_mix:
        atomic_write_outputs(node_month, PROC, "net_layer_node_month",
                             sort_cols=["phase", "month", "semantic_category", "org_id"],
                             log=log)
    atomic_write_outputs(dep, PROC, "net_layer_dependency_alltime",
                         sort_cols=["phase", "semantic_category", "transmitter_id",
                                    "receiver_id"], log=log)

    if args.no_figures:
        log.info("--no-figures: n13-n15 skipped")
    else:
        FIG.mkdir(parents=True, exist_ok=True)
        order = _cat_order(e["semantic_category"])
        colors = _cat_colors(order)
        _guarded("n13_layer_volume_mix.png", fig_layer_volume_mix, e, order, colors)
        _guarded("n14_layer_overlap.png", fig_layer_overlap, overlap, order)
        _guarded("n15_layer_concentration.png", fig_layer_concentration, summary, e, dep,
                 order, colors)

    log.info("NEXT STEP: re-run `python Open_Finance_Competition/make_network_report.py` — "
             "section 8 of NETWORK_OPFIN.md auto-detects of_pair_api_mix / of_pair_api_week "
             "and fills itself in from THOSE panels (transmitter_id, receiver_id, api_name, "
             "total_alltime, phase), none of which this script renames or rewrites.")
    log.info("Done in %.1fs.", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
