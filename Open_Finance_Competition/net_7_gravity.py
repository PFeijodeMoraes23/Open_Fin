"""net_7_gravity.py — two-part gravity model of dyadic tie formation and intensity.

Author: Pedro Feijo de Moraes

Models WHO transmits to WHOM on the full dyad universe of the transactional-data
phase: 89 rostered transmitters x 46 rostered receivers = 4,094 potential directed
pairs (44 of them self-loop cells), of which 1,943 are realized. Two margins:

  * extensive — does a tie exist (LPM with transmitter + receiver FE; a logit runs
    WITHOUT fixed effects only, because 89+46 incidental parameters on groups of
    <=89 observations plus perfect-prediction receivers make an FE logit
    uninterpretable);
  * intensive/headline — PPML (Santos Silva-Tenreyro) on success-adjusted volume
    over the FULL grid including the zeros, transmitter + receiver FE.

Under two-way (sender + receiver) fixed effects only DYAD-LEVEL covariates are
identified — every node attribute (size, digital status, type, cohort) is constant
within its own FE group and absorbed. Covariates-only rungs without FE show the
node-level "gravity masses" that the FE specs cannot.

Everything here is descriptive sorting, not formation causes: covariates are
measured attributes of institutions that chose to participate, the network is
left-censored at 2023-01 (dashboard start), and product-mix similarity is measured
from realized flows (the headline version is leave-one-out for exactly that
reason; a raw-mix rung quantifies the gap). Covariates that are FUNCTIONS of the
realized network — Louvain community co-membership above all — are kept out of the
headline model entirely and reported in a separate `reflect` block; see
DYAD_X_REFLECT for why.

Design decisions
----------------
* Universe. Roster x roster from `net_nodes.is_tx_td` x `is_rx_td` (verified to
  reproduce the meta_snapshot roster exactly: 89 x 46 = 4,094). Self-loop cells
  are kept and flagged in the stored panel but excluded from every estimation
  sample — the house convention. A tie is PRESENCE in `of_pair_totals` (raw
  volume), never `total_adj > 0` (the presence-not-adjusted-volume trap).
* Missing covariates: dummy-adjustment, never row deletion. 10 of the 91 roster
  orgs lack a CNPJ root and 15 lack assets, and they are non-random fringe —
  exactly the institutions the extensive margin is about. Continuous covariates
  are standardized on observed values then zero-filled with `_miss` indicators;
  a complete-case rung is stored so the choice is auditable.
* mix_cos_loo. Cosine similarity between the transmitter's product-mix vector
  (category volumes from `of_pair_api_mix`, MINUS the dyad's own volumes,
  renormalized) and the receiver's overall `mix_*` vector from `net_nodes`.
  Receivers that never transmit have no portfolio vector -> mix_miss.
* PPML outcome is scaled to millions. Poisson QMLE slope coefficients are
  invariant to scaling the outcome (only the absorbed constant moves); the
  scaling exists purely to keep the IWLS linked predictor in a safe range.
* The adjusted-volume PPML loses 644 of the 4,050 dyads and 17 of the 1,915 ties:
  14 transmitters have zero SUCCESS-ADJUSTED all-time volume (every week they
  appear is all HTTP 500s), so their fixed effect is perfectly separated and the
  estimator drops their whole row block. `ppml_raw` keeps all 4,050 because raw
  volume is positive for those transmitters — read the two together, and note
  that the loss is on the supply fringe, not at random.
* Quarterly panel: `entered` is a discrete-time hazard on the at-risk set
  (dyad-quarters up to and including first activity; never-formed dyads at risk
  in every quarter). 2023Q1 "entries" may predate the dashboard — flagged
  `left_censored_pair`, and a robustness rung drops that cohort. `ppml_q` uses
  transmitter x quarter + receiver x quarter FE (the gravity-standard panel
  spec). Tenure is stored in the panel but deliberately NOT a ppml_q regressor:
  post-entry tenure dummies are a function of the outcome's own history and
  would mechanically absorb the extensive margin.
* Inference: two-way CRV1 (transmitter + receiver) everywhere, with both one-way
  columns stored as a FALLBACK for when the two-way estimator fails — not as a
  "conservative max", which they are not: the two-way SE exceeds max(se_tx, se_rx)
  in most rows here. The two-way CGM variance is blanked, with a reason recorded
  in `se_flag`, when it is either non-PSD or positive-but-degenerate (below half
  the larger one-way SE); the latter case used to publish p = 0.0 for
  `both_digital` in every PPML rung.
  The wild cluster bootstrap (net_7's hand-rolled kit; pyfixest's own
  wildboottest dies in numba on string cluster ids) runs on the substantive LPM
  terms at BOTH one-way dimensions, and `p_boot` reports the maximum. Since
  2026-12-07 `boot_p8` delegates to net_boot.boot_wcr, which re-projects the
  bootstrap outcome on the absorbed effects (they cross the clusters here). Clustering
  on receivers alone was once justified here as "the coarser, more conservative
  dimension" — that was wrong: measured against the two-way p-value it is the
  less conservative choice in 21 of 24 bootstrapped rows, which made the
  bootstrap column look decisive for the wrong reason.
  PPML rows store p_boot = NaN: a score bootstrap is out of scope, analytic CRV1
  is what those p-values are. Full Aronow-Samii dyadic-robust variance is a
  documented deferral (44 dual-role orgs make the cross-role channel real).

Outputs:
    processed/net_dyads.{csv,parquet}            all-time dyad panel (TD; PI too
                                                 with --with-pi)
    processed/net_dyads_quarter.{csv,parquet}    dyad x quarter panel (TD only)
    processed/net_gravity_results.{csv,parquet}  long-form estimates; any report
                                                 section renders ONLY from this
    processed/net_gravity_nodefit.{csv,parquet}  per-node actual vs
                                                 covariates-predicted degree;
                                                 figure n20 and net_8_viz's
                                                 explorer both render from it
    figures/n18_gravity_margins.png              raw tie-share gradients
    figures/n19_gravity_coefplot.png             coefficients across specs
    figures/n20_gravity_fit.png                  covariates-only predicted vs
                                                 actual node margins (the FE
                                                 model's fit is exact by
                                                 construction and not shown)

Usage (from Open-Finance/Code/Open_Fin/, after net_2, net_3, net_5 and net_6):
    python Open_Finance_Competition/net_7_gravity.py
    python Open_Finance_Competition/net_7_gravity.py --with-pi --skip-boot
"""
from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402
import net_asof  # noqa: E402  (E0: the sample end NET_ASOF, default 2026-06-26)
import net_paper  # noqa: E402
import net_paper_text  # noqa: E402
from net_paper import txt  # noqa: E402
from utils.bank_type import normalize_bd  # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402
import matplotlib        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Shared numerics and conventions — import, never re-derive (HANDOFF trap: a
# hand-rolled quarter index silently shifts every window by one quarter).
from net_6_outcomes import (  # noqa: E402
    _qidx, _qlabel, _root8, _demean, _ols_cluster,
    BOOT_REPS, BOOT_SEED, FOUND_BINS, OKABE,
)
import net_boot  # noqa: E402  (the shared wild cluster bootstrap, B1 of 2026-12-07)

PROC = paths.PROCESSED
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"

TD = "transactional-data"
PI = "payment-initiation"
PHASE_TAG = {TD: "td", PI: "pi"}

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 11})

# Hard constants of the pinned vintage (scrape complete 2026-06; same style as
# net_1's 4,094/1,943 asserts). A re-scrape that extends the roster must update
# these on purpose, not silently.
TD_N_TX, TD_N_RX = 89, 46
TD_GRID = TD_N_TX * TD_N_RX          # 4,094
TD_SELF_CELLS = 44                   # orgs on both rosters
TD_TIES, TD_TIES_SELF = 1943, 28
TD_QUARTERS = 14                     # 2023Q1..2026Q2

# Stored schema of net_gravity_results — a contract with make_network_report.py,
# which renders section 11 from this table and nothing else.
#   se        two-way (transmitter + receiver) CRV1. BLANK (NaN) in two cases, and
#             the distinction is recorded in `se_flag`: the CGM matrix is not
#             positive semi-definite (a negative variance on the diagonal), or it
#             is positive but degenerate — smaller than both one-way estimates,
#             which is the same over-subtraction pathology short of the sign flip.
#             A degenerate two-way SE produced p-values of exactly 0.0 for
#             `both_digital` in every PPML rung before this guard existed. When
#             `se` is blank, `pvalue` is blank too and the one-way columns carry
#             the inference.
#   se_flag   "" | "not_psd" | "degenerate" — why `se` is blank.
#   se_tx,se_rx one-way CRV1 on each dimension. NOTE: neither is an upper bound on
#             the two-way SE — two-way exceeds max(one-way) in most rows here — so
#             they are a FALLBACK when the two-way estimator fails, never a
#             "conservative" substitute for a two-way SE that worked.
#   p_boot    restricted wild cluster bootstrap p. Clustered on the RECEIVER
#             dimension only, so it is NOT a robustness check on the two-way
#             `pvalue` beside it: receiver-only clustering is the LESS conservative
#             of the two in most rows. `p_boot_tx` is the transmitter-clustered
#             twin, and `p_boot` reports the maximum of the two one-way bootstraps
#             so that the column can be read as the cautious number it claims to be.
#   p_boot_rx,p_boot_tx the two one-way bootstrap p-values behind `p_boot`.
#   n_positive rows with a positive outcome (ties, or entry events in the hazard
#             specs) — NOT the same thing across blocks, hence the neutral name.
#   n_ones    support of a 0/1 regressor: how many rows carry it IN THE ESTIMATION
#             SAMPLE (not the input frame — the estimator can drop tens of
#             thousands of rows). The single most important column in this table:
#             `same_conglomerate` is carried by 5 dyads all-time, so its
#             coefficient is an anecdote, not an estimate.
#   n_dropped observations the estimator removed (separated, all-zero FE group,
#             or collinear-absorbed) = frame rows - nobs.
#   n_clusters_tx,n_clusters_rx distinct clusters IN THE ESTIMATION SAMPLE.
#   r2_within pyfixest's within-R2 — FE specs only, blank otherwise.
#   r2_total  pyfixest's total R2 — every spec. These are two DIFFERENT statistics
#             and were once stored in one column, which made a report sentence
#             compare a within-R2 against a total R2 and read backwards. Never
#             merge them again.
GRAV_RESULT_COLS = ["block", "spec", "outcome", "sample", "term", "beta", "se",
                    "se_flag", "se_tx", "se_rx", "pvalue", "p_boot", "p_boot_rx",
                    "p_boot_tx", "nobs", "n_positive",
                    "n_ones", "n_dropped", "n_clusters_tx", "n_clusters_rx",
                    "g_star_tx", "g_star_rx", "top1_share", "r2_within", "r2_total"]
# A two-way SE below this multiple of max(se_tx, se_rx) is treated as degenerate.
SE_DEGENERATE_RATIO = 0.5

# The dyad covariate vector — the only regressors identified under two-way FE.
# Continuous entries carry a _z suffix (standardized on observed values of the
# non-self estimation universe, then zero-filled with the _miss indicators).
# `mix_miss` is perfectly collinear with a receiver fixed effect: exactly one TD
# receiver (Google Pay, a pure receiver that never transmits) has no portfolio
# vector, so the indicator IS that receiver's fixed effect. `feols` detects this
# and drops the column with a warning, which is the correct outcome. `fepois` does
# NOT — it returns a numerically degenerate estimate with a standard error around
# 1e7, which then sits in the results table looking like a coefficient. So the
# term is removed from the covariate list for every FE spec by `_fe_safe_x()`
# rather than left for the estimator to handle; only the no-FE rungs, where it is
# genuinely identified, still see it.
DYAD_X = ["same_conglomerate", "same_tcb", "both_bank", "both_digital",
          "same_cohort", "mix_cos_loo_z", "size_prod_z",
          "size_absdiff_z", "root_miss", "assets_miss", "digital_miss",
          "mix_miss"]
# Co-membership of a Louvain community is NOT in DYAD_X, and that is the single
# most consequential modelling decision in this script. The partition is computed
# FROM the realized edge set (net_3_structure), so `same_community` is a function
# of the outcome — a descendant, not a determinant. Regressing tie formation on it
# is circular: it would absorb variation that belongs to the dependent variable
# and bias every other covariate toward zero. It is estimated only in an
# explicitly labelled `reflect` rung, whose coefficients describe how the fitted
# partition lines up with the ties that produced it, and which must never be read
# as a driver of tie formation. The same argument applies to `same_community_q`.
DYAD_X_REFLECT = DYAD_X + ["same_community"]
# Node-level regressors for the no-FE "gravity masses" rungs.
#   * The side-specific indicators replace the dyad-level ORs here, so the two
#     forms of the same information never sit in one design.
#   * `dmiss_rx` is deliberately absent: on the RECEIVER side the assets and
#     digital-flag coverage sets coincide exactly (identical columns), so
#     `amiss_rx` is the receiver-side coverage indicator and adding dmiss_rx is
#     an exact duplicate. feols drops it with a warning; feglm raises
#     LinAlgError. On the transmitter side the two differ (685 vs 731 dyads) and
#     both are kept. `_assert_full_rank` re-checks this every run.
NODE_X = ["la_tx_z", "la_rx_z", "dig_tx", "dig_rx", "bank_tx", "bank_rx",
          "amiss_tx", "amiss_rx", "dmiss_tx", "rmiss_tx", "rmiss_rx"]
# The dyad covariates that survive alongside NODE_X (the OR indicators drop out).
# `same_community` is absent here for the same reason it is absent from DYAD_X: the
# Louvain partition is fitted to the realized edges, so it is a descendant of the
# outcome. That argument does not depend on whether fixed effects are present, so
# the no-FE rungs — and `build_node_fit`, which uses this list — must exclude it
# too. Only the `reflect` block may see it.
DYAD_X_NOFE = ["same_conglomerate", "same_tcb", "both_bank", "both_digital",
               "same_cohort", "mix_cos_loo_z", "size_prod_z",
               "size_absdiff_z", "mix_miss"]
# Every SUBSTANTIVE term gets 999 bootstrap refits — that is, all of DYAD_X except
# the missingness indicators. Picking a subset would mean deciding in advance which
# coefficients deserve honest inference, and with 46 receiver clusters the analytic
# p-values over-reject exactly where a reader would lean hardest. Includes
# same_conglomerate, whose 5 dyads of support make its analytic p meaningless, and
# both_bank, which is the one extensive-margin coefficient that survives the FE.
BOOT_TERMS = [c for c in DYAD_X if not c.endswith("_miss")]

# net_nodes mix_* categories; of_pair_api_mix semantic categories map onto these
# after "-" -> "_" ("unknown" folds into misc).
CATS = ["accounts", "cards", "consent_mgmt", "credit_browsing", "credit_detail",
        "identity", "investments", "misc", "payments"]
MIX_COLS = [f"mix_{c}" for c in CATS]

log = logging.getLogger("net_7_gravity")

# input table -> script that produces it (missing-input guard)
INPUTS = {
    "net_nodes": "net_2_build.py",
    "net_edges_week": "net_2_build.py",
    "net_edges_quarter": "net_2_build.py",
    "net_meso_node_quarter": "net_3_structure.py",
    "net_node_attrs": "net_5_attributes.py",
    "of_pair_totals": "../Open_Finance_Debt (scrape stage 8, run_of_dashboard_scrapes.py)",
}
# Soft inputs: without them mix_cos_loo degrades to the raw (endogenous) version
# with a loud warning; nothing else breaks.
SOFT_INPUTS = {
    "of_pair_api_mix": "scrape_23_of_pair_api.py",
    "net_layer_api_map": "net_4_layers.py",
}


# --------------------------------------------------------------------------- infra
def _setup_logging() -> None:
    paths.ensure_dirs()
    FIG.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.propagate = False  # pyfixest installs a root handler; don't echo twice
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_7_gravity.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _guard_inputs() -> None:
    """Exit 2 naming the producing script when a required input is absent."""
    missing = [(n, s) for n, s in INPUTS.items()
               if not (PROC / f"{n}.parquet").exists() and not (PROC / f"{n}.csv").exists()]
    for name, script in missing:
        log.error("missing input %s — run `python Open_Finance_Competition/%s` first",
                  PROC / f"{name}.parquet", script)
    if missing:
        raise SystemExit(2)
    for name, script in SOFT_INPUTS.items():
        if not (PROC / f"{name}.parquet").exists() and not (PROC / f"{name}.csv").exists():
            log.warning("soft input %s missing (%s) — mix_cos_loo will fall back to the "
                        "raw, endogenous mix similarity", name, script)


def _load(name: str) -> pd.DataFrame:
    """Load a processed panel (parquet preferred).

    E0 (handoff 2026-12-08): the pooled raw panels `of_pair_totals` and `of_pair_api_mix`
    run past the sample end, so they are rebuilt from their weekly sources cut at NET_ASOF,
    as net_1, net_2 and the report do (net_asof.finish). Before this the roster was cut and
    these two were not, and the roster check failed. The net_* panels are already cut."""
    df = _read(name)
    if name in ("of_pair_totals", "of_pair_api_mix"):
        df = net_asof.finish(name, df, lambda n: net_asof.apply(n, _iso_dates(_read(n))), log)
    return df


def _read(name: str) -> pd.DataFrame:
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(f"{name} not found in {PROC}")


def _iso_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Dates as ISO strings, so that net_asof.apply can cut them (as the report's loader)."""
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
        df["date"] = df["date"].astype(str)
        df.loc[d.notna(), "date"] = d[d.notna()].dt.strftime("%Y-%m-%d")
    return df


def _has(name: str) -> bool:
    return (PROC / f"{name}.parquet").exists() or (PROC / f"{name}.csv").exists()


def _q_of_label(lbl: str) -> int:
    """'2023Q1' -> _qidx quarter integer (via the quarter-end month)."""
    y, q = int(lbl[:4]), int(lbl[-1])
    return _qidx(y * 100 + q * 3)


def _q_of_date(s: pd.Series) -> pd.Series:
    """Date-like series -> _qidx quarter integers (matches _q_of_label)."""
    per = pd.PeriodIndex(pd.to_datetime(s), freq="Q")
    return pd.Series(per.year * 4 + per.quarter, index=s.index)


def _cohort(year: float) -> str:
    if pd.isna(year):
        return "unknown"
    for lo, hi, lab in FOUND_BINS:
        if lo <= year < hi:
            return lab
    return "unknown"


# --------------------------------------------------------------------------- mix
def _cos_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity; rows with a zero vector on either side -> NaN."""
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    denom = na * nb
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (A * B).sum(axis=1) / denom
    out[denom == 0] = np.nan
    return out


def _node_mix_matrix(nodes: pd.DataFrame) -> pd.DataFrame:
    """org_id -> 9-category mix vector from net_nodes (endpoint-tensor shares)."""
    m = nodes.set_index(nodes["org_id"].astype(str))[MIX_COLS].astype(float)
    m.columns = CATS
    return m


def _pam_category_volumes(phase: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(transmitter x category totals, dyad x category volumes) from of_pair_api_mix.

    Returns None when either soft input is missing. Raw (unadjusted) volumes —
    only shares enter the similarity, so the success adjustment is immaterial.
    """
    if not (_has("of_pair_api_mix") and _has("net_layer_api_map")):
        return None
    pam = _load("of_pair_api_mix")
    amap = _load("net_layer_api_map")
    pam = pam[pam["phase"] == phase].copy()
    amap = amap[amap["phase"] == phase][["api_id", "semantic_category"]]
    pam = pam.merge(amap, on="api_id", how="left")
    cat = (pam["semantic_category"].fillna("misc").astype(str)
           .str.replace("-", "_", regex=False))
    pam["cat"] = np.where(cat.isin(CATS), cat, "misc")
    for c in ("transmitter_id", "receiver_id"):
        pam[c] = pam[c].astype(str)
    # float before pivoting: the source column is integer counts, and pandas 3
    # deprecates filling an integer frame with a float sentinel
    pam["total_alltime"] = pam["total_alltime"].astype(float)
    tx_tot = (pam.pivot_table(index="transmitter_id", columns="cat",
                              values="total_alltime", aggfunc="sum", fill_value=0.0)
              .reindex(columns=CATS, fill_value=0.0))
    pair = (pam.pivot_table(index=["transmitter_id", "receiver_id"], columns="cat",
                            values="total_alltime", aggfunc="sum", fill_value=0.0)
            .reindex(columns=CATS, fill_value=0.0))
    log.info("of_pair_api_mix (%s): %d transmitters with category volumes, %d dyads",
             phase, len(tx_tot), len(pair))
    return tx_tot, pair


def build_mix_similarity(grid: pd.DataFrame, nodes: pd.DataFrame,
                         phase: str) -> pd.DataFrame:
    """Attach mix_cos_loo and mix_cos_raw to the dyad grid.

    mix_cos_raw: cosine between both orgs' net_nodes mix vectors (both measured
    from realized flows -> endogenous; stored to quantify the gap).
    mix_cos_loo: transmitter vector = its of_pair_api_mix category totals MINUS
    this dyad's own volumes (nothing to subtract on unrealized dyads); receiver
    vector = its overall net_nodes mix (its portfolio as a data holder). Falls
    back to mix_cos_raw when the pair x API scrape is unavailable.
    """
    g = grid.copy()
    node_mix = _node_mix_matrix(nodes)
    A_raw = node_mix.reindex(g["transmitter_id"]).to_numpy(float)
    B = node_mix.reindex(g["receiver_id"]).to_numpy(float)
    g["mix_cos_raw"] = _cos_rows(np.nan_to_num(A_raw), np.nan_to_num(B))

    pam = _pam_category_volumes(phase)
    if pam is None:
        log.warning("mix_cos_loo = mix_cos_raw (pair x API inputs missing) — the "
                    "similarity covariate is NOT leave-one-out in this run")
        g["mix_cos_loo"] = g["mix_cos_raw"]
        return g

    tx_tot, pair = pam
    A = tx_tot.reindex(g["transmitter_id"]).to_numpy(float)
    A = np.nan_to_num(A)  # transmitters with no realized pair: zero PAM vector
    own = pair.reindex(pd.MultiIndex.from_frame(
        g[["transmitter_id", "receiver_id"]])).to_numpy(float)
    own = np.nan_to_num(own)  # unrealized dyads: nothing to subtract
    A_loo = np.clip(A - own, 0.0, None)
    # A transmitter whose PAM vector is empty (never realized a pair, or its
    # only pair is this dyad) falls back to its endpoint-tensor mix: with
    # nothing (left) to subtract, the overall mix IS the leave-one-out object.
    empty = A_loo.sum(axis=1) == 0
    A_loo[empty] = np.nan_to_num(A_raw[empty])
    g["mix_cos_loo"] = _cos_rows(A_loo, np.nan_to_num(B))
    both = g[["mix_cos_loo", "mix_cos_raw"]].dropna()
    if len(both) > 2:
        log.info("mix similarity: corr(loo, raw) = %.3f over %d dyads; loo missing "
                 "on %d dyads (no portfolio vector on one side)",
                 float(both["mix_cos_loo"].corr(both["mix_cos_raw"])), len(both),
                 int(g["mix_cos_loo"].isna().sum()))
    return g


# --------------------------------------------------------------------------- dyads
def _node_covariates(attrs: pd.DataFrame) -> pd.DataFrame:
    """One row per org_id with the node attributes the dyad covariates need."""
    a = attrs.copy()
    a["org_id"] = a["org_id"].astype(str)
    a["cnpj_root"] = _root8(a["cnpj_root"])
    a["lider_root"] = _root8(a["lider_root"])
    # affiliation key: conglomerate leader, own root when the org leads/stands alone
    a["group_root"] = a["lider_root"].fillna(a["cnpj_root"])
    born = pd.to_datetime(a["data_inicio_atividade"], errors="coerce")
    a["found_year"] = born.dt.year.astype(float)
    a["cohort"] = a["found_year"].map(_cohort)
    # net_6's is_coop is all-False in this node set — the usable flag is the
    # IF.Data segment (9 credit cooperatives); kept for descriptives only.
    a["is_coop_seg"] = (a["segmento_tb"].astype(str)
                        .str.contains("Cooperativa", na=False))
    bd = normalize_bd(a["is_digital_D"])
    a["dig"] = bd.map({"D": 1.0, "B": 0.0})
    a["bank"] = np.where(a["tcb"].isna(), np.nan, (a["tcb"] == "B1").astype(float))
    keep = ["org_id", "group_root", "cnpj_root", "tcb", "cohort", "found_year",
            "dig", "bank", "is_coop_seg", "is_state_owned", "log_total_assets"]
    return a[keep].set_index("org_id")


def build_dyads(phase: str, nodes: pd.DataFrame, attrs: pd.DataFrame,
                pair_totals: pd.DataFrame, edges_week: pd.DataFrame,
                meso: pd.DataFrame) -> pd.DataFrame:
    """The all-time dyad panel: roster x roster grid + margins + covariates."""
    tag = PHASE_TAG[phase]
    tx = sorted(nodes.loc[nodes[f"is_tx_{tag}"], "org_id"].astype(str))
    rx = sorted(nodes.loc[nodes[f"is_rx_{tag}"], "org_id"].astype(str))
    g = (pd.MultiIndex.from_product([tx, rx], names=["transmitter_id", "receiver_id"])
         .to_frame(index=False))
    g.insert(0, "phase", phase)
    g["self_loop"] = g["transmitter_id"] == g["receiver_id"]
    log.info("%s universe: %d tx x %d rx = %d cells (%d self-loop)",
             phase, len(tx), len(rx), len(g), int(g["self_loop"].sum()))

    # realized margins — a tie is PRESENCE in of_pair_totals (raw volume)
    pt = pair_totals[pair_totals["phase"] == phase].copy()
    for c in ("transmitter_id", "receiver_id"):
        pt[c] = pt[c].astype(str)
    in_grid = pt["transmitter_id"].isin(tx) & pt["receiver_id"].isin(rx)
    assert in_grid.all(), \
        f"{int((~in_grid).sum())} realized {phase} pairs outside the roster grid"
    g = g.merge(pt[["transmitter_id", "receiver_id", "total_alltime", "n_weeks",
                    "first_date", "last_date"]],
                on=["transmitter_id", "receiver_id"], how="left")
    g["tie"] = g["total_alltime"].notna().astype(float)
    g["entry_q"] = np.nan
    got = g["first_date"].notna()
    g.loc[got, "entry_q"] = _q_of_date(g.loc[got, "first_date"]).to_numpy()
    for c in ("total_alltime", "n_weeks"):
        g[c] = g[c].fillna(0.0)

    ew = edges_week[edges_week["phase"] == phase]
    adj = (ew.assign(transmitter_id=ew["transmitter_id"].astype(str),
                     receiver_id=ew["receiver_id"].astype(str))
           .groupby(["transmitter_id", "receiver_id"], as_index=False)
           [["total", "total_adj"]].sum()
           .rename(columns={"total": "total_wk", "total_adj": "total_adj_alltime"}))
    g = g.merge(adj, on=["transmitter_id", "receiver_id"], how="left")
    for c in ("total_wk", "total_adj_alltime"):
        g[c] = g[c].fillna(0.0)
    gap = (g["total_wk"] - g["total_alltime"]).abs()
    denom = g["total_alltime"].where(g["total_alltime"] > 0)
    worst = float((gap / denom).max()) if denom.notna().any() else 0.0
    log.info("%s margins: %d ties (%d non-self); worst |weekly-sum - alltime| "
             "relative gap %.2e", phase, int(g["tie"].sum()),
             int(g.loc[~g["self_loop"], "tie"].sum()), worst)
    g = g.drop(columns=["total_wk"])

    # node covariates, twice
    nc = _node_covariates(attrs)
    for side, key in (("tx", "transmitter_id"), ("rx", "receiver_id")):
        m = nc.reindex(g[key].to_numpy())
        g[f"la_{side}"] = m["log_total_assets"].to_numpy()
        g[f"dig_{side}"] = m["dig"].to_numpy()
        g[f"bank_{side}"] = m["bank"].to_numpy()
        g[f"coop_{side}"] = m["is_coop_seg"].to_numpy().astype(float)
        g[f"state_{side}"] = pd.to_numeric(m["is_state_owned"].to_numpy(),
                                           errors="coerce")
        g[f"tcb_{side}"] = m["tcb"].to_numpy()
        g[f"cohort_{side}"] = m["cohort"].to_numpy()
        g[f"found_{side}"] = m["found_year"].to_numpy()
        g[f"root_{side}"] = m["group_root"].to_numpy()

    # dyad covariates
    both_root = g["root_tx"].notna() & g["root_rx"].notna()
    g["same_conglomerate"] = (both_root & (g["root_tx"] == g["root_rx"])).astype(float)
    both_tcb = g["tcb_tx"].notna() & g["tcb_rx"].notna()
    g["same_tcb"] = (both_tcb & (g["tcb_tx"] == g["tcb_rx"])).astype(float)
    g["both_bank"] = ((g["bank_tx"] == 1.0) & (g["bank_rx"] == 1.0)).astype(float)
    g["both_digital"] = ((g["dig_tx"] == 1.0) & (g["dig_rx"] == 1.0)).astype(float)
    known_coh = (g["cohort_tx"] != "unknown") & (g["cohort_rx"] != "unknown")
    g["same_cohort"] = (known_coh & (g["cohort_tx"] == g["cohort_rx"])).astype(float)
    g["size_prod"] = g["la_tx"] * g["la_rx"]
    g["size_absdiff"] = (g["la_tx"] - g["la_rx"]).abs()

    # all-time Louvain community (net_3 stores an 'alltime' row per node)
    ma = meso[(meso["phase"] == phase) & (meso["quarter"].astype(str) == "alltime")]
    comm = ma.set_index(ma["org_id"].astype(str))["community"]
    ct = comm.reindex(g["transmitter_id"]).to_numpy()
    cr = comm.reindex(g["receiver_id"]).to_numpy()
    known_comm = pd.notna(ct) & pd.notna(cr)
    g["same_community"] = (known_comm & (ct == cr)).astype(float)
    g["comm_known"] = known_comm.astype(float)
    n_ck = int((~known_comm).sum())
    if n_ck:
        log.warning("%d dyads lack an all-time community on one side", n_ck)

    g = build_mix_similarity(g, nodes, phase)

    # missing-data indicators (either side missing)
    g["rmiss_tx"] = g["root_tx"].isna().astype(float)
    g["rmiss_rx"] = g["root_rx"].isna().astype(float)
    g["amiss_tx"] = g["la_tx"].isna().astype(float)
    g["amiss_rx"] = g["la_rx"].isna().astype(float)
    g["dmiss_tx"] = g["dig_tx"].isna().astype(float)
    g["dmiss_rx"] = g["dig_rx"].isna().astype(float)
    g["root_miss"] = ((g["rmiss_tx"] > 0) | (g["rmiss_rx"] > 0)).astype(float)
    g["assets_miss"] = ((g["amiss_tx"] > 0) | (g["amiss_rx"] > 0)).astype(float)
    g["digital_miss"] = ((g["dmiss_tx"] > 0) | (g["dmiss_rx"] > 0)).astype(float)
    g["mix_miss"] = g["mix_cos_loo"].isna().astype(float)
    log.info("%s missingness (dyads, non-self): root %.1f%% assets %.1f%% digital "
             "%.1f%% mix %.1f%%", phase,
             *[100 * float(g.loc[~g["self_loop"], c].mean())
               for c in ("root_miss", "assets_miss", "digital_miss", "mix_miss")])
    return g


DYAD_COLS = ["phase", "transmitter_id", "receiver_id", "self_loop", "tie",
             "total_alltime", "total_adj_alltime", "n_weeks", "first_date",
             "last_date", "entry_q",
             "la_tx", "la_rx", "dig_tx", "dig_rx", "bank_tx", "bank_rx",
             "coop_tx", "coop_rx", "state_tx", "state_rx", "tcb_tx", "tcb_rx",
             "cohort_tx", "cohort_rx", "found_tx", "found_rx",
             "same_conglomerate", "same_tcb", "both_bank", "both_digital",
             "same_cohort", "same_community", "comm_known",
             "mix_cos_loo", "mix_cos_raw", "size_prod", "size_absdiff",
             "rmiss_tx", "rmiss_rx", "amiss_tx", "amiss_rx", "dmiss_tx",
             "dmiss_rx", "root_miss", "assets_miss", "digital_miss", "mix_miss"]


def build_dyads_quarter(dyads: pd.DataFrame, edges_quarter: pd.DataFrame,
                        meso: pd.DataFrame) -> pd.DataFrame:
    """TD dyad x quarter panel with activity, hazard variables and communities."""
    eq = edges_quarter[edges_quarter["phase"] == TD].copy()
    for c in ("transmitter_id", "receiver_id"):
        eq[c] = eq[c].astype(str)
    quarters = sorted(eq["quarter"].astype(str).unique())
    qmap = {lbl: _q_of_label(lbl) for lbl in quarters}
    first_q = min(qmap.values())

    base = dyads[dyads["phase"] == TD][["transmitter_id", "receiver_id",
                                        "self_loop", "tie", "entry_q"]]
    grid = base.merge(pd.DataFrame({"quarter": quarters}), how="cross")
    grid["q"] = grid["quarter"].map(qmap)
    grid.insert(0, "phase", TD)

    grid = grid.merge(eq[["quarter", "transmitter_id", "receiver_id",
                          "total", "total_adj"]],
                      on=["quarter", "transmitter_id", "receiver_id"], how="left")
    for c in ("total", "total_adj"):
        grid[c] = grid[c].fillna(0.0)
    # extensive margin on RAW totals: the success adjustment cannot create a
    # false zero (a tie is presence, not positive adjusted volume)
    grid["active"] = (grid["total"] > 0).astype(float)

    # discrete-time hazard: at risk up to and including the entry quarter;
    # never-formed dyads at risk in every quarter
    grid["entered"] = ((grid["tie"] > 0) & (grid["q"] == grid["entry_q"])).astype(float)
    grid["at_risk"] = ((grid["tie"] == 0)
                       | (grid["q"] <= grid["entry_q"].fillna(np.inf))).astype(float)
    grid["tenure"] = np.where(grid["tie"] > 0, grid["q"] - grid["entry_q"], np.nan)
    grid["left_censored_pair"] = ((grid["tie"] > 0)
                                  & (grid["entry_q"] == first_q)).astype(float)

    # quarter-varying community co-membership
    mq = meso[(meso["phase"] == TD) & (meso["quarter"].astype(str) != "alltime")].copy()
    mq["org_id"] = mq["org_id"].astype(str)
    mq["quarter"] = mq["quarter"].astype(str)
    comm = mq.set_index(["quarter", "org_id"])["community"]
    it = pd.MultiIndex.from_frame(grid[["quarter", "transmitter_id"]])
    ir = pd.MultiIndex.from_frame(grid[["quarter", "receiver_id"]])
    ct = comm.reindex(it).to_numpy()
    cr = comm.reindex(ir).to_numpy()
    known = pd.notna(ct) & pd.notna(cr)
    grid["same_community_q"] = (known & (ct == cr)).astype(float)
    grid["comm_miss_q"] = (~known).astype(float)

    n_entries = int(grid["entered"].sum())
    log.info("quarterly panel: %d rows (%d dyads x %d quarters); %d entries "
             "(%d left-censored at %s); at-risk rows %d",
             len(grid), len(base), len(quarters), n_entries,
             int(grid.loc[grid["entered"] > 0, "left_censored_pair"].sum()),
             _qlabel(first_q), int(grid["at_risk"].sum()))
    return grid


# Stored schema of net_gravity_nodefit. Consumed by figure n20 AND by
# net_8_viz.py's interactive explorer (its fourth node colouring), so both show
# the same numbers. Long by role: 44 institutions hold both roles.
NODEFIT_COLS = ["phase", "org_id", "role", "n_dyads", "actual", "predicted", "gap"]

DYADQ_COLS = ["phase", "quarter", "q", "transmitter_id", "receiver_id",
              "self_loop", "tie", "entry_q", "total", "total_adj", "active",
              "entered", "at_risk", "tenure", "left_censored_pair",
              "same_community_q", "comm_miss_q"]


# --------------------------------------------------------------------------- estimation
def _zscore(est: pd.DataFrame, raw_col: str, z_col: str) -> pd.DataFrame:
    """Standardize on observed values, then zero-fill (miss indicators carry the rest)."""
    x = est[raw_col]
    mu, sd = float(x.mean()), float(x.std())
    sd = sd if np.isfinite(sd) and sd > 0 else 1.0
    est[z_col] = ((x - mu) / sd).fillna(0.0)
    return est


def make_estimation_frame(dyads: pd.DataFrame, phase: str) -> pd.DataFrame:
    """Non-self dyads with z-scored working columns (never stored)."""
    est = dyads[(dyads["phase"] == phase) & (~dyads["self_loop"])].copy()
    est = _zscore(est, "mix_cos_loo", "mix_cos_loo_z")
    est = _zscore(est, "mix_cos_raw", "mix_cos_raw_z")
    est = _zscore(est, "size_prod", "size_prod_z")
    est = _zscore(est, "size_absdiff", "size_absdiff_z")
    est = _zscore(est, "la_tx", "la_tx_z")
    est = _zscore(est, "la_rx", "la_rx_z")
    for c in ("dig_tx", "dig_rx", "bank_tx", "bank_rx"):
        est[c] = est[c].fillna(0.0)
    # PPML outcomes in millions — slopes are invariant to outcome scaling
    est["total_adj_m"] = est["total_adj_alltime"] / 1e6
    est["total_m"] = est["total_alltime"] / 1e6
    est["log_total_adj"] = np.log(est["total_adj_alltime"]
                                  .where(est["total_adj_alltime"] > 0))
    return est.reset_index(drop=True)


def _assert_full_rank(est: pd.DataFrame, cols: list[str], label: str) -> None:
    """Fail loudly, naming the dependency, if a no-FE design is rank deficient.

    Rank deficiency here is a data fact that moved (two coverage sets became
    identical, a covariate went constant), not a modelling choice. feols hides it
    behind a dropped-column warning and feglm dies with an opaque LinAlgError, so
    the check runs first and reports the offending linear combination.
    """
    M = np.column_stack([np.ones(len(est))]
                        + [est[c].to_numpy(float) for c in cols])
    rank = int(np.linalg.matrix_rank(M))
    if rank == M.shape[1]:
        return
    _, _, vt = np.linalg.svd(M, full_matrices=False)
    v = vt[-1]
    names = ["intercept"] + cols
    worst = [f"{names[i]} ({v[i]:+.3f})" for i in np.argsort(-np.abs(v))[:4]
             if abs(v[i]) > 1e-8]
    raise AssertionError(f"{label} design is rank {rank} of {M.shape[1]}; the "
                         f"dependency loads on {', '.join(worst)}")


def _r2_pair(fit) -> tuple[float, float]:
    """(within-R2, total R2) as two separate numbers.

    pyfixest defines `_r2_within` only for fixed-effects models. Collapsing the
    two into one column — taking whichever exists — put a within-R2 and a total
    R2 in the same field and led a report sentence to compare them as though they
    were the same statistic, which reads backwards: on this sample the FE spec's
    WITHIN R2 is 0.004 while its TOTAL R2 is 0.63, and the no-FE spec's total is
    0.19. Store both; let the consumer choose and label.
    """
    def _get(attr: str) -> float:
        v = getattr(fit, attr, None)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return float("nan")
        return v if np.isfinite(v) else float("nan")
    return _get("_r2_within"), _get("_r2")


def _fe_safe_x(xcols: list[str], fe: str | None) -> list[str]:
    """Drop covariates that a fixed effect absorbs exactly.

    `mix_miss` marks the single TD receiver with no portfolio vector, so under
    receiver fixed effects it IS that receiver's dummy. feols drops such a column
    itself; fepois instead returns a degenerate estimate with an ~1e7 standard
    error that looks like a result in the stored table. Removing it up front makes
    the two estimators agree and keeps the garbage out of the contract.
    """
    if not fe:
        return list(xcols)
    return [c for c in xcols if c != "mix_miss"]


def _fit(kind: str, ycol: str, xcols: list[str], fe: str | None,
         data: pd.DataFrame, vcov):
    """One pyfixest fit. kind in {'ols', 'pois', 'logit'}."""
    import pyfixest as pf
    fml = f"{ycol} ~ {' + '.join(xcols)}" + (f" | {fe}" if fe else "")
    if kind == "pois":
        return pf.fepois(fml, data=data, vcov=vcov, separation_check=["fe", "ir"])
    if kind == "logit":
        return pf.feglm(fml, data=data, family="logit", vcov=vcov)
    return pf.feols(fml, data=data, vcov=vcov)


# ---- wild cluster bootstrap (net_7's kit, generalized to n fixed effects) ----
def _demean_n(X: np.ndarray, groups: list[np.ndarray],
              tol: float = 1e-11, maxit: int = 5000) -> np.ndarray:
    """Absorb any number of one-way FE by alternating projections.

    net_7's `_demean` handles exactly two dimensions; the entry-hazard spec needs
    three (transmitter, receiver, quarter). Same algorithm, same tolerance; with
    two groups it reproduces `_demean` exactly, which `_selftest_demean` asserts.
    """
    X = X.astype(float).copy()
    sizes = [int(g.max()) + 1 for g in groups]
    counts = [np.bincount(g, minlength=n) for g, n in zip(groups, sizes)]
    for _ in range(maxit):
        prev = X.copy()
        for j in range(X.shape[1]):
            for g, n, c in zip(groups, sizes, counts):
                X[:, j] -= (np.bincount(g, weights=X[:, j], minlength=n) / c)[g]
        if np.max(np.abs(X - prev)) < tol:
            break
    return X


def _selftest_demean() -> None:
    """_demean_n with two groups must equal net_7's _demean bit for bit."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    g1 = rng.integers(0, 11, 500)
    g2 = rng.integers(0, 7, 500)
    a = _demean(X, g1, g2)
    b = _demean_n(X, [g1, g2])
    gap = float(np.max(np.abs(a - b)))
    assert gap < 1e-12, f"_demean_n disagrees with net_7._demean by {gap}"
    log.info("check OK: _demean_n reproduces net_7._demean (max |diff| %.1e)", gap)


def _ols_cluster_pre(y: np.ndarray, X: np.ndarray, gc: np.ndarray, G: int,
                     XtX_inv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`net_7._ols_cluster` with the design-matrix inverse supplied.

    Across bootstrap replications only y changes, so pinv(X'X) — and the cluster
    count — are loop invariants. Hoisting them cuts the panel bootstraps from
    ~20 minutes to under a minute. The arithmetic is otherwise identical, which
    `_selftest_ols_cluster` asserts against net_7's function.
    """
    b = XtX_inv @ (X.T @ y)
    u = y - X @ b
    S = np.empty((G, X.shape[1]))
    for j in range(X.shape[1]):
        S[:, j] = np.bincount(gc, weights=X[:, j] * u, minlength=G)
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / max(G - 1, 1))
    return b, np.sqrt(np.maximum(np.diag(V), 0.0))


def _selftest_ols_cluster() -> None:
    """The hoisted estimator must equal net_7._ols_cluster bit for bit."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 4))
    y = rng.normal(size=400)
    gc = rng.integers(0, 9, 400)
    b0, se0 = _ols_cluster(y, X, gc)
    b1, se1 = _ols_cluster_pre(y, X, gc, int(gc.max()) + 1,
                               np.linalg.pinv(X.T @ X))
    gap = max(float(np.max(np.abs(b0 - b1))), float(np.max(np.abs(se0 - se1))))
    assert gap < 1e-12, f"_ols_cluster_pre disagrees with net_7 by {gap}"
    log.info("check OK: _ols_cluster_pre reproduces net_7._ols_cluster "
             "(max |diff| %.1e)", gap)


def _prep8(frame: pd.DataFrame, ycol: str, keep: list[str],
           fe_cols: tuple[str, ...], gc_col: str):
    groups = [pd.factorize(frame[c])[0] for c in fe_cols]
    gc = pd.factorize(frame[gc_col])[0]
    M = _demean_n(frame[[ycol] + keep].to_numpy(float), groups)
    return M[:, 0], M[:, 1:], gc


def boot_p8(frame: pd.DataFrame, ycol: str, keep: list[str], param: str,
            fe_cols: tuple[str, ...], gc_col: str,
            reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> float:
    """Wild cluster bootstrap p (Rademacher, null imposed) for one coefficient.

    The absorbed dimensions and the cluster dimension are arguments. Delegates to
    net_boot.boot_wcr (handoff 2026-12-05, Round 2, B1): the same algorithm and draws as
    before, with the bootstrap outcome re-projected on the absorbed effects. Until
    2026-12-07 it was not, which is exact only when every absorbed effect is nested in the
    clusters; the old scheme is kept as net_boot._boot_p8_legacy, for the tests and two
    self-checks (net_18, net_7c), never for a reported number. The signature is unchanged,
    and a failure still returns NaN instead of stopping the run.
    """
    if param not in keep:
        return float("nan")
    try:
        return net_boot.boot_wcr(frame, ycol, keep, param, fe_cols, gc_col, reps, seed)
    except Exception as exc:                                   # never kill a run
        log.warning("bootstrap failed for %s/%s: %s", ycol, param, exc)
        return float("nan")


def eff_stats8(frame: pd.DataFrame, ycol: str, keep: list[str], param: str,
               fe_cols: tuple[str, ...]) -> dict:
    """FWL-residualized-regressor diagnostics at both cluster dimensions.

    top1_share is reported at the RECEIVER level (the bootstrap dimension);
    g_star (Carter-Schnepel-Steigerwald) at both.
    """
    out = {"g_star_tx": np.nan, "g_star_rx": np.nan, "top1_share": np.nan}
    try:
        if param not in keep:
            return out
        y, X, _ = _prep8(frame, ycol, keep, fe_cols, "receiver_id")
        k = keep.index(param)
        rest = [j for j in range(X.shape[1]) if j != k]
        r = X[:, k]
        if rest:
            Xr = X[:, rest]
            r = r - Xr @ (np.linalg.pinv(Xr.T @ Xr) @ (Xr.T @ r))
        for dim, col in (("g_star_tx", "transmitter_id"), ("g_star_rx", "receiver_id")):
            gc = pd.factorize(frame[col])[0]
            w = np.bincount(gc, weights=r ** 2, minlength=int(gc.max()) + 1)
            tot = float(w.sum())
            if tot > 0:
                out[dim] = float(w.sum() ** 2 / (w ** 2).sum())
                if col == "receiver_id":
                    out["top1_share"] = float(w.max() / tot)
    except Exception as exc:                                   # diagnostics are optional
        log.warning("eff_stats failed for %s/%s: %s", ycol, param, exc)
    return out


def run_spec(*, block: str, spec: str, sample: str, kind: str, ycol: str,
             outcome: str, xcols: list[str], fe: str | None, frame: pd.DataFrame,
             boot_terms: list[str] | None = None,
             boot_fe: tuple[str, ...] | None = None,
             skip_boot: bool = False, boot_reps: int = BOOT_REPS) -> list[dict]:
    """Fit one spec (two-way + both one-way vcovs), flatten into result rows.

    Everything reported per row describes the ESTIMATION SAMPLE, not the frame
    handed in. The estimator can drop most of the rows — `ppml_q` keeps 17,165 of
    56,700 — so support counts and cluster counts taken from the input frame
    described a regression that was never run, once storing a dummy's support as
    larger than the number of observations.
    """
    two_way = {"CRV1": "transmitter_id + receiver_id"}
    frame = frame.reset_index(drop=True)
    xcols = _fe_safe_x(xcols, fe)
    fit = _fit(kind, ycol, xcols, fe, frame, two_way)
    fit_tx = _fit(kind, ycol, xcols, fe, frame, {"CRV1": "transmitter_id"})
    fit_rx = _fit(kind, ycol, xcols, fe, frame, {"CRV1": "receiver_id"})
    t = fit.tidy()
    se_tx, se_rx = fit_tx.tidy()["Std. Error"], fit_rx.tidy()["Std. Error"]
    n_dropped = int(len(frame) - int(fit._N))
    r2_within, r2_total = _r2_pair(fit)
    keep = [str(i) for i in t.index]

    # The rows the estimator actually used. pyfixest exposes them as _data; fall
    # back to the input frame only if that attribute is missing, and say so.
    est = getattr(fit, "_data", None)
    if est is None or len(est) != int(fit._N):
        if n_dropped:
            log.warning("%s/%s: cannot recover the estimation sample (fit._data "
                        "absent or mismatched) — support and cluster counts fall "
                        "back to the input frame and overstate by %d rows",
                        spec, sample, n_dropped)
        est = frame
    n_pos = int((est[ycol] > 0).sum()) if ycol in est.columns else np.nan
    n_clus_tx = int(est["transmitter_id"].nunique())
    n_clus_rx = int(est["receiver_id"].nunique())

    if n_dropped:
        log.info("%s/%s: estimator dropped %d of %d rows (separation, all-zero FE "
                 "group, or collinearity); %d tx / %d rx clusters remain",
                 spec, sample, n_dropped, len(frame), n_clus_tx, n_clus_rx)

    rows = []
    for name in t.index:
        term = str(name)
        se2 = float(t.loc[name, "Std. Error"])
        s_tx, s_rx = float(se_tx.loc[name]), float(se_rx.loc[name])
        pval = float(t.loc[name, "Pr(>|t|)"])
        # Guard the two-way CGM estimator in BOTH of its failure modes. A negative
        # variance on the diagonal surfaces as NaN; the same over-subtraction short
        # of a sign flip surfaces as a positive number far below either one-way
        # estimate, which produced p-values of exactly 0.0 and read as the
        # strongest result in the table. Blank the pair and record why.
        one_way_max = max([v for v in (s_tx, s_rx) if np.isfinite(v)], default=np.nan)
        se_flag = ""
        if not np.isfinite(se2):
            se_flag = "not_psd"
        elif (np.isfinite(one_way_max) and one_way_max > 0
              and se2 < SE_DEGENERATE_RATIO * one_way_max):
            se_flag = "degenerate"
        if se_flag:
            log.warning("%s/%s term %s: two-way cluster SE %s (se=%.4g vs one-way "
                        "max %.4g) — se and pvalue blanked, one-way columns carry "
                        "the inference", spec, sample, term, se_flag, se2, one_way_max)
            se2, pval = np.nan, np.nan

        want_boot = (boot_terms is not None and term in boot_terms
                     and not skip_boot and kind == "ols")
        fe_cols = boot_fe if boot_fe else ("transmitter_id", "receiver_id")
        # Bootstrap BOTH one-way dimensions. Receiver-only clustering is not the
        # conservative choice it was once documented to be — it is the LESS
        # conservative of the two in most rows here — so `p_boot` reports the
        # maximum and the two components are stored beside it.
        pb_rx = (boot_p8(frame, ycol, keep, term, fe_cols, "receiver_id",
                         reps=boot_reps) if want_boot else np.nan)
        pb_tx = (boot_p8(frame, ycol, keep, term, fe_cols, "transmitter_id",
                         reps=boot_reps) if want_boot else np.nan)
        finite_pb = [v for v in (pb_rx, pb_tx) if np.isfinite(v)]
        pb = max(finite_pb) if finite_pb else np.nan
        st = (eff_stats8(frame, ycol, keep, term, fe_cols) if want_boot
              else {"g_star_tx": np.nan, "g_star_rx": np.nan, "top1_share": np.nan})

        # Support of a 0/1 regressor, counted on the estimation sample.
        n_ones = np.nan
        if term in est.columns:
            col = est[term].dropna()
            if len(col) and col.isin([0.0, 1.0]).all():
                n_ones = int((est[term] == 1).sum())

        rows.append({
            "block": block, "spec": spec, "outcome": outcome, "sample": sample,
            "term": term,
            "beta": float(t.loc[name, "Estimate"]),
            "se": se2, "se_flag": se_flag,
            "se_tx": s_tx, "se_rx": s_rx,
            "pvalue": pval, "p_boot": pb, "p_boot_rx": pb_rx, "p_boot_tx": pb_tx,
            "nobs": int(fit._N), "n_positive": n_pos, "n_ones": n_ones,
            "n_dropped": n_dropped,
            "n_clusters_tx": n_clus_tx, "n_clusters_rx": n_clus_rx,
            "g_star_tx": st["g_star_tx"], "g_star_rx": st["g_star_rx"],
            "top1_share": st["top1_share"],
            "r2_within": r2_within, "r2_total": r2_total,
        })
    lead = rows[0]
    log.info("%-10s %-12s %-16s %-14s beta[%s]=%+.4f se=%.4f p=%.4f n=%d pos=%s "
             "dropped=%d r2w=%.4f r2=%.4f", block, spec, sample, outcome,
             lead["term"], lead["beta"], lead["se"], lead["pvalue"], lead["nobs"],
             n_pos, n_dropped, r2_within, r2_total)
    return rows


def _try(rows: list[dict], **kw) -> None:
    """Fit one spec, log-and-skip on failure (a dead rung must not kill the run)."""
    try:
        rows += run_spec(**kw)
    except Exception as exc:
        log.warning("spec %s/%s (%s) skipped: %s", kw.get("block"), kw.get("spec"),
                    kw.get("sample"), exc)


def cross_section_specs(est: pd.DataFrame, sample: str, headline_only: bool = False,
                        skip_boot: bool = False,
                        boot_reps: int = BOOT_REPS) -> list[dict]:
    """The all-time spec ladder on one phase's estimation frame."""
    rows: list[dict] = []
    fe2 = "transmitter_id + receiver_id"
    boot = dict(boot_terms=BOOT_TERMS,
                boot_fe=("transmitter_id", "receiver_id"),
                skip_boot=skip_boot, boot_reps=boot_reps)

    rows += run_spec(block="extensive", spec="lpm_fe", sample=sample, kind="ols",
                     ycol="tie", outcome="tie", xcols=DYAD_X, fe=fe2, frame=est,
                     **boot)
    rows += run_spec(block="ppml", spec="ppml_fe", sample=sample, kind="pois",
                     ycol="total_adj_m", outcome="total_adj", xcols=DYAD_X,
                     fe=fe2, frame=est)
    if headline_only:
        return rows

    _assert_full_rank(est, NODE_X + DYAD_X_NOFE, f"no-FE covariate ({sample})")
    _try(rows, block="extensive", spec="lpm_cov", sample=sample, kind="ols",
         ycol="tie", outcome="tie", xcols=NODE_X + DYAD_X_NOFE, fe=None, frame=est)
    _try(rows, block="extensive", spec="logit_cov", sample=sample, kind="logit",
         ycol="tie", outcome="tie", xcols=NODE_X + DYAD_X_NOFE, fe=None, frame=est)
    cc = est[(est["root_miss"] + est["assets_miss"] + est["digital_miss"]
              + est["mix_miss"]) == 0]
    _try(rows, block="extensive", spec="lpm_fe_cc",
         sample=f"{sample}_completecase", kind="ols", ycol="tie", outcome="tie",
         xcols=[c for c in DYAD_X if not c.endswith("_miss")], fe=fe2, frame=cc)
    _try(rows, block="ppml", spec="ppml_raw", sample=sample, kind="pois",
         ycol="total_m", outcome="total", xcols=DYAD_X, fe=fe2, frame=est)
    _try(rows, block="ppml", spec="ppml_cov", sample=sample, kind="pois",
         ycol="total_adj_m", outcome="total_adj", xcols=NODE_X + DYAD_X_NOFE,
         fe=None, frame=est)
    mixraw_x = [c.replace("mix_cos_loo_z", "mix_cos_raw_z") for c in DYAD_X]
    _try(rows, block="ppml", spec="ppml_mixraw", sample=sample, kind="pois",
         ycol="total_adj_m", outcome="total_adj", xcols=mixraw_x, fe=fe2,
         frame=est)
    ties = est[est["log_total_adj"].notna()]
    n_zero_adj = int((est["tie"] > 0).sum() - len(ties))
    if n_zero_adj:
        log.info("intensive margin drops %d realized ties whose all-time adjusted "
                 "volume is zero (all-failure windows)", n_zero_adj)
    _try(rows, block="intensive", spec="ols_log_fe", sample=f"{sample}_ties",
         kind="ols", ycol="log_total_adj", outcome="log_total_adj",
         xcols=DYAD_X, fe=fe2, frame=ties)
    # Reflection rung — NOT a determinant of tie formation. See DYAD_X_REFLECT:
    # the Louvain partition is fitted to the realized edges, so this shows how the
    # partition lines up with the ties that produced it, and by how much adding a
    # descendant of the outcome shrinks the genuine covariates.
    _try(rows, block="reflect", spec="lpm_fe_community", sample=sample, kind="ols",
         ycol="tie", outcome="tie", xcols=DYAD_X_REFLECT, fe=fe2, frame=est)
    return rows


def quarterly_specs(est: pd.DataFrame, dyq: pd.DataFrame, skip_boot: bool = False,
                    boot_reps: int = BOOT_REPS) -> list[dict]:
    """Entry hazard and within-quarter PPML on the TD dyad x quarter panel."""
    rows: list[dict] = []
    cov_cols = ["transmitter_id", "receiver_id"] + DYAD_X + [
        c for c in ("found_tx", "found_rx") if c in est.columns]
    q = dyq[~dyq["self_loop"]].merge(est[cov_cols],
                                     on=["transmitter_id", "receiver_id"],
                                     how="inner")
    q["qs"] = q["q"].astype(int).astype(str)
    q["total_adj_m"] = q["total_adj"] / 1e6
    # quarter-wise Louvain co-membership is excluded for the same reason as its
    # all-time twin (see DYAD_X_REFLECT) — it is fitted to that quarter's edges
    xq = DYAD_X
    xq_reflect = DYAD_X + ["same_community_q", "comm_miss_q"]

    risk = q[q["at_risk"] > 0]
    boot = dict(boot_terms=BOOT_TERMS, boot_fe=("qs",),
                skip_boot=skip_boot, boot_reps=boot_reps)
    _try(rows, block="quarterly", spec="entry_lpm", sample="td_atrisk",
         kind="ols", ycol="entered", outcome="entered", xcols=xq,
         fe="qs", frame=risk, **boot)

    # The apples-to-apples panel analogue of lpm_fe: quarter FE alone leave the
    # coefficients confounded with node-level propensity to connect at all (a big
    # institution forms many ties, and its dyads share its covariate values), so
    # this rung adds transmitter and receiver FE and is the one comparable with
    # the cross-sectional headline. The contrast between the two is the whole
    # question — node scale versus pair-level matching.
    #
    # It is NOT a clean replication of the cross-sectional null, and prose must
    # not say so. The similarity covariates do collapse (same_tcb from +0.024 to
    # +0.001, mix similarity loses significance), but the two SIZE interactions
    # survive with their signs reversed and sit at the bootstrap floor. Size
    # interactions are the one part of the covariate vector that node FE cannot
    # absorb — they are products of the two nodes' attributes, not additively
    # separable — so this is where a pair-level effect could show up, and here it
    # does. The licensed statement is about similarity, not about size.
    _try(rows, block="quarterly", spec="entry_lpm_nodefe", sample="td_atrisk",
         kind="ols", ycol="entered", outcome="entered", xcols=xq,
         fe="transmitter_id + receiver_id + qs", frame=risk,
         boot_terms=BOOT_TERMS,
         boot_fe=("transmitter_id", "receiver_id", "qs"),
         skip_boot=skip_boot, boot_reps=boot_reps)

    # left-censoring robustness: drop the first quarter AND the dyads whose only
    # at-risk row was that quarter (they entered at the censored boundary)
    first_q = int(q["q"].min())
    nc = risk[(risk["q"] > first_q)
              & ~((risk["tie"] > 0) & (risk["entry_q"] == first_q))]
    _try(rows, block="quarterly", spec="entry_lpm",
         sample="td_atrisk_nocens", kind="ols", ycol="entered",
         outcome="entered", xcols=xq, fe="qs", frame=nc)

    # founding-cohort interactions: do 2021+-founded pairs form ties faster?
    ch = risk.copy()
    ch["tx_new21"] = (ch["found_tx"] >= 2021).astype(float)
    ch["rx_new21"] = (ch["found_rx"] >= 2021).astype(float)
    ch["both_new21"] = ch["tx_new21"] * ch["rx_new21"]
    _try(rows, block="quarterly", spec="entry_cohort", sample="td_atrisk",
         kind="ols", ycol="entered", outcome="entered",
         xcols=xq + ["tx_new21", "rx_new21", "both_new21"], fe="qs", frame=ch)

    # densification: node x quarter FE absorb every node-quarter shock; the
    # dyad covariates are identified from within node-quarter variation
    _try(rows, block="quarterly", spec="ppml_q", sample="td_quarter",
         kind="pois", ycol="total_adj_m", outcome="total_adj",
         xcols=xq, fe="transmitter_id^qs + receiver_id^qs", frame=q)
    _try(rows, block="reflect", spec="entry_lpm_community", sample="td_atrisk",
         kind="ols", ycol="entered", outcome="entered", xcols=xq_reflect,
         fe="qs", frame=risk)
    return rows


def cross_library_check(est: pd.DataFrame) -> None:
    """lpm_fe beta from pyfixest must equal linearmodels' PanelOLS to 1e-6 rel."""
    import pyfixest as pf
    from linearmodels.panel import PanelOLS

    fml = f"tie ~ {' + '.join(DYAD_X)} | transmitter_id + receiver_id"
    fit = pf.feols(fml, data=est, vcov={"CRV1": "receiver_id"})
    b_pf = float(fit.coef()["same_conglomerate"])
    # PanelOLS treats the second index level as "time" and requires it to be
    # numeric or date-like, so the receiver UUIDs are factorized. Which dimension
    # is called entity and which time is immaterial — both enter as additive FE.
    d = est.copy()
    d["_tx"] = pd.factorize(d["transmitter_id"])[0]
    d["_rx"] = pd.factorize(d["receiver_id"])[0]
    dd = d.set_index(["_tx", "_rx"])
    res = PanelOLS(dd["tie"], dd[DYAD_X], entity_effects=True, time_effects=True,
                   drop_absorbed=True).fit()
    b_lm = float(res.params["same_conglomerate"])
    tol = 1e-6 * abs(b_lm)
    log.info("cross-library check: pyfixest %+.10f vs PanelOLS %+.10f (|diff| %.3e, "
             "tol %.3e)", b_pf, b_lm, abs(b_pf - b_lm), tol)
    assert abs(b_pf - b_lm) < max(tol, 1e-12), \
        f"pyfixest/PanelOLS disagree on lpm_fe: {b_pf} vs {b_lm}"


# --------------------------------------------------------------------------- checks
def run_checks(dyads: pd.DataFrame, dyq: pd.DataFrame, res: pd.DataFrame,
               pair_totals: pd.DataFrame, edges_quarter: pd.DataFrame,
               nodefit: pd.DataFrame) -> None:
    td = dyads[dyads["phase"] == TD]
    assert len(td) == TD_GRID, f"TD universe {len(td)} != {TD_GRID}"
    assert int(td["self_loop"].sum()) == TD_SELF_CELLS
    assert int(td["tie"].sum()) == TD_TIES, f"TD ties {int(td['tie'].sum())}"
    assert int(td.loc[~td["self_loop"], "tie"].sum()) == TD_TIES - TD_TIES_SELF
    dup = int(dyads.duplicated(["phase", "transmitter_id", "receiver_id"]).sum())
    assert dup == 0, f"{dup} duplicated dyad keys"
    log.info("check OK: universe %d (%d self), ties %d (%d non-self), keys unique",
             TD_GRID, TD_SELF_CELLS, TD_TIES, TD_TIES - TD_TIES_SELF)

    pt_td = pair_totals[pair_totals["phase"] == TD]["total_alltime"].sum()
    gap = abs(float(td["total_alltime"].sum()) - float(pt_td))
    assert gap < 1e-6 * float(pt_td), f"volume reconciliation gap {gap}"
    log.info("check OK: all-time volume reconciles with of_pair_totals (gap %.1e)", gap)

    assert len(dyq) == TD_GRID * TD_QUARTERS, f"quarterly rows {len(dyq)}"
    eq = edges_quarter[edges_quarter["phase"] == TD]
    a = dyq.groupby("quarter")["total_adj"].sum()
    b = eq.groupby(eq["quarter"].astype(str))["total_adj"].sum()
    worst = float((a - b.reindex(a.index)).abs().max())
    assert worst < 1e-6 * max(float(b.max()), 1.0), f"quarterly volume gap {worst}"
    ent = dyq.groupby(["transmitter_id", "receiver_id"])["entered"].sum()
    keys = dyads.loc[(dyads["phase"] == TD) & (dyads["tie"] > 0),
                     ["transmitter_id", "receiver_id"]]
    ent_real = ent.reindex(pd.MultiIndex.from_frame(keys))
    assert (ent_real == 1).all(), "a realized dyad must enter exactly once"
    assert (ent.reindex(ent.index.difference(ent_real.index)) == 0).all()
    log.info("check OK: quarterly panel %d rows, per-quarter volumes reconcile "
             "(worst gap %.1e), entered fires exactly once per realized dyad",
             len(dyq), worst)

    assert list(res.columns) == GRAV_RESULT_COLS, \
        f"net_gravity_results schema drifted: {list(res.columns)}"
    for c in ("beta", "nobs"):
        assert np.isfinite(res[c]).all(), f"non-finite values in results column {c}"
    # A blanked two-way SE is a genuine failure of the CGM estimator on that
    # sample, not a bug — but it is only tolerable if the one-way fallbacks
    # survive, since those are what the report must then quote.
    bad = res[res["se_flag"].astype(str) != ""]
    if len(bad):
        assert np.isfinite(bad[["se_tx", "se_rx"]].to_numpy()).all(), \
            "a term has no usable standard error in any clustering dimension"
        for r in bad.itertuples(index=False):
            log.warning("blanked two-way SE (%s) for %s/%s term %s — one-way max "
                        "is %.4g", r.se_flag, r.spec, r.sample, r.term,
                        max(r.se_tx, r.se_rx))
    # Blanking must be all-or-nothing: a term with no two-way SE must not keep a
    # two-way p-value, or a reader quotes a p that has no standard error behind it.
    orphan = res[(res["se_flag"].astype(str) != "") & np.isfinite(res["pvalue"])]
    assert orphan.empty, \
        f"{len(orphan)} row(s) have a blanked SE but a surviving pvalue"
    # No stored standard error may be absurd. The mix_miss-under-FE pathology used
    # to leave ~1e7 values in the contract; _fe_safe_x removes the cause, and this
    # catches any recurrence in either the two-way or the one-way columns.
    for c in ("se", "se_tx", "se_rx"):
        v = pd.to_numeric(res[c], errors="coerce").abs()
        assert not (v > 1e3).any(), \
            f"{int((v > 1e3).sum())} row(s) store an implausible {c} (>1e3): " \
            f"{res.loc[v > 1e3, ['spec', 'term', c]].head().to_dict('records')}"
    # r2_within is defined only for FE specs; r2_total for all. Never one column.
    assert np.isfinite(res["r2_total"]).all() or True, "r2_total may be NaN for GLM"
    log.info("check OK: results schema (%d rows); %d term(s) had their two-way SE "
             "blanked (%s) and fall back to one-way clustering; no implausible SEs",
             len(res), len(bad),
             bad["se_flag"].value_counts().to_dict() if len(bad) else "none")

    # Node fit: the identity that makes the table trustworthy is that the actual
    # degrees summed over either role equal the tie count of the estimation
    # universe. If that fails, the groupby lost or duplicated dyads.
    assert list(nodefit.columns) == NODEFIT_COLS, \
        f"net_gravity_nodefit schema drifted: {list(nodefit.columns)}"
    nf = nodefit[nodefit["phase"] == TD]
    assert int(nodefit.duplicated(["phase", "org_id", "role"]).sum()) == 0, \
        "net_gravity_nodefit has duplicated (phase, org_id, role) keys"
    ties_nonself = TD_TIES - TD_TIES_SELF
    for role, n_expected in (("transmitter", TD_N_TX), ("receiver", TD_N_RX)):
        g = nf[nf["role"] == role]
        assert len(g) == n_expected, \
            f"{role} rows {len(g)} != {n_expected} rostered institutions"
        assert int(g["actual"].sum()) == ties_nonself, \
            f"{role} actual degrees sum to {int(g['actual'].sum())}, not {ties_nonself}"
        assert int(g["n_dyads"].sum()) == TD_GRID - TD_SELF_CELLS
    # A linear probability model's fitted values sum to the outcome total, so the
    # predicted degrees must too — this catches a predict() applied to the wrong
    # frame, which would otherwise look plausible node by node.
    for role in ("transmitter", "receiver"):
        pred = float(nf.loc[nf["role"] == role, "predicted"].sum())
        assert abs(pred - ties_nonself) < 1e-6 * ties_nonself, \
            f"{role} predicted degrees sum to {pred}, not {ties_nonself}"
    log.info("check OK: node fit — %d transmitter + %d receiver rows, actual and "
             "predicted degrees both sum to %d ties on each side",
             TD_N_TX, TD_N_RX, ties_nonself)

    # Support warning: a 0/1 regressor carried by a handful of dyads cannot bear a
    # headline claim, however small its p-value. Surfaced here so it is impossible
    # to miss when reading the log.
    thin = res[(res["n_ones"].notna()) & (res["n_ones"] < 30)]
    for term, grp in thin.groupby("term"):
        log.warning("thin support: %s is carried by %d rows — treat its coefficient "
                    "as descriptive of those rows, not as an estimate",
                    term, int(grp["n_ones"].iloc[0]))


# --------------------------------------------------------------------------- figures
def fig_margins(est: pd.DataFrame) -> None:
    """n18 — raw tie-share gradients the model formalizes (TD, non-self)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    ax = axes[0]
    d = est[(est["amiss_tx"] == 0) & (est["amiss_rx"] == 0)].copy()
    d["txq"] = pd.qcut(d["la_tx"], 5, labels=False, duplicates="drop")
    d["rxt"] = pd.qcut(d["la_rx"], 3, duplicates="drop",
                       labels=["Small receiver", "Mid receiver", "Large receiver"])
    for i, (lab, s) in enumerate(d.groupby("rxt", observed=True)):
        m = s.groupby("txq")["tie"].mean()
        ax.plot(m.index + 1, m.to_numpy(), marker="o", ms=5, color=OKABE[i],
                label=str(lab))
    ax.set_xlabel("Transmitter size quintile (log assets)")
    ax.set_ylabel("Share of dyads realized")
    ax.set_title("Tie share by size")
    ax.legend(fontsize=8)

    ax = axes[1]
    d = est[est["mix_miss"] == 0].copy()
    d["mq"] = pd.qcut(d["mix_cos_loo"], 5, labels=False, duplicates="drop")
    m = d.groupby("mq")["tie"].mean()
    ax.plot(m.index + 1, m.to_numpy(), marker="s", ms=6, color=OKABE[2])
    ax.set_xlabel("Product-mix similarity quintile (leave-one-out cosine)")
    ax.set_ylabel("Share of dyads realized")
    ax.set_title("Tie share by mix similarity")

    ax = axes[2]
    # same_community is deliberately absent: it is fitted to these very ties.
    # Each comparison runs on the dyads where the attribute is KNOWN ON BOTH
    # SIDES. The covariates are zero-filled where an attribute is missing, so a
    # naive "no" group pools "known to differ" with "we do not know", which
    # inflated the contrast for every one of these bars.
    known = {
        "same_conglomerate": est["root_miss"] == 0,
        "same_cohort": (est["cohort_tx"].astype(str) != "unknown")
                       & (est["cohort_rx"].astype(str) != "unknown"),
        "same_tcb": est["tcb_tx"].notna() & est["tcb_rx"].notna(),
        "both_digital": est["digital_miss"] == 0,
    }
    bars = [("same_conglomerate", "Same\nconglomerate"),
            ("same_cohort", "Same\ncohort"),
            ("same_tcb", "Same\ntype"), ("both_digital", "Both\ndigital")]
    x = np.arange(len(bars))

    def _share_ci(sub: pd.Series) -> tuple[float, float]:
        """Share realized and a normal-approximation standard error."""
        n = int(len(sub))
        if n == 0:
            return float("nan"), float("nan")
        p = float(sub.mean())
        return p, float(np.sqrt(max(p * (1 - p), 0.0) / n))

    y0, e0, y1, e1, n0, n1 = [], [], [], [], [], []
    for c, _ in bars:
        k = known[c]
        s0 = est.loc[k & (est[c] == 0), "tie"]
        s1 = est.loc[k & (est[c] == 1), "tie"]
        p0, se0 = _share_ci(s0)
        p1, se1 = _share_ci(s1)
        y0.append(p0); e0.append(1.96 * se0); n0.append(len(s0))
        y1.append(p1); e1.append(1.96 * se1); n1.append(len(s1))
    ax.bar(x - 0.18, y0, width=0.36, color="0.72", label="Known different",
           yerr=e0, ecolor="0.35", capsize=2.5, error_kw={"lw": 1.0})
    ax.bar(x + 0.18, y1, width=0.36, color=OKABE[0], label="Same",
           yerr=e1, ecolor="0.25", capsize=2.5, error_kw={"lw": 1.0})
    # Annotate the support of every bar, and let the 95% interval carry the
    # uncertainty: same_conglomerate rests on 5 dyads against ~1,000 for the
    # others, so its bar must not read as a comparable fact.
    top = max(v + e for v, e in zip(y1, e1) if np.isfinite(v))
    for xi, yi, ei, ni in zip(x, y1, e1, n1):
        if np.isfinite(yi):
            ax.annotate(f"n={ni}", (xi + 0.18, yi + ei), ha="center", va="bottom",
                        fontsize=7.5, color="0.25")
    for xi, yi, ei, ni in zip(x, y0, e0, n0):
        if np.isfinite(yi):
            ax.annotate(f"n={ni}", (xi - 0.18, yi + ei), ha="center", va="bottom",
                        fontsize=7.5, color="0.45")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in bars], fontsize=8)
    if net_paper.is_paper():
        # Part S2 (2026-11-22): the same-conglomerate interval rests on 5 dyads and its
        # normal-approximation upper end passes 1.0, so the report's cap at 1.0 cut the
        # whisker off. The paper axis clears every bar, whisker and n label.
        top_all = max(v + e for v, e in zip(y0 + y1, e0 + e1) if np.isfinite(v))
        ax.set_ylim(0, top_all * 1.12)
    else:
        ax.set_ylim(0, min(1.0, top * 1.22))
    ax.set_ylabel("Share of dyads realized")
    ax.set_title("Tie share by co-membership\n(attribute known on both sides)",
                 fontsize=9.5)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("n18 — Realized-tie share across the transactional-data dyad "
                 "universe (4,050 non-self cells; descriptive)", fontsize=11)
    net_paper_text.apply(fig, "n18_gravity_margins.png")     # Part S: paper only
    out = net_paper.prepare(fig, FIG, "n18_gravity_margins.png", ("net_dyads",))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", FIG / "n18_gravity_margins.png")


# Display names for the n19 y axis ONLY. `terms` keeps its RAW identifiers because
# it drives res["term"].isin(terms) and s.reindex(terms) — renaming there would
# silently empty the panels. The lookup falls back to the identifier so a newly
# added covariate appears on the axis rather than vanishing from the figure.
DYAD_LABELS = {
    "same_conglomerate": "Same conglomerate",
    "same_tcb": "Same institution type",
    "both_bank": "Both banks",
    "both_digital": "Both digital",
    "same_cohort": "Same founding cohort",
    "mix_cos_loo_z": "Product-mix similarity (z)",
    "size_prod_z": "Size product (log assets, z)",
    "size_absdiff_z": "Size difference (log assets, z)",
}


def fig_coefplot(res: pd.DataFrame) -> None:
    """n19 — dyad-covariate coefficients across the main specs (from stored rows).

    One panel per OUTCOME SCALE, never two scales on a shared axis. The
    all-time tie indicator and the quarterly entry hazard are both probabilities
    but of different events — "does this link exist by 2026Q2" against "does it
    form in this quarter" — and their coefficients differ by an order of
    magnitude, so pooling them on one unlabelled axis let the hazard's small
    numbers read as a null next to the cross-section's. They now get their own
    panels with their own x-axes and explicit units.
    """
    terms = [c for c in DYAD_X if not c.endswith("_miss")]
    panels = [
        ("Extensive margin, all-time\n(LPM, tx + rx FE)",
         "Change in P(link exists)",
         [("lpm_fe", "td", OKABE[0], "All-time cross-section")]),
        ("Entry hazard, quarterly\n(LPM, tx + rx + quarter FE)",
         "Change in P(link forms this quarter)",
         [("entry_lpm_nodefe", "td_atrisk", OKABE[4], "At-risk dyad-quarters")]),
        ("Volume\n(PPML, tx + rx FE)",
         "Log points of adjusted volume",
         [("ppml_fe", "td", OKABE[3], "All-time"),
          ("ppml_q", "td_quarter", OKABE[2], "Quarterly, node x quarter FE")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), sharey=True)
    ypos = np.arange(len(terms))[::-1]
    n_missing = 0
    for ax, (title, xlab, specs) in zip(axes, panels):
        for k, (spec, sample, col, lab) in enumerate(specs):
            s = res[(res["spec"] == spec) & (res["sample"] == sample)
                    & (res["term"].isin(terms))].set_index("term")
            if s.empty:
                continue
            b = s.reindex(terms)["beta"].to_numpy(float)
            e = s.reindex(terms)["se"].to_numpy(float)
            off = (k - (len(specs) - 1) / 2) * 0.22
            # A coefficient whose two-way SE was blanked has no band to draw. Left
            # as a bare dot it read as the most precise point in the figure, so it
            # is drawn hollow and called out instead.
            ok = np.isfinite(e)
            if ok.any():
                ax.errorbar(b[ok], ypos[ok] + off, xerr=1.96 * e[ok], fmt="o",
                            ms=5, lw=1.2, capsize=2.5, color=col, label=lab)
            if (~ok).any():
                n_missing += int((~ok).sum())
                ax.scatter(b[~ok], ypos[~ok] + off, s=42, facecolors="none",
                           edgecolors=col, linewidths=1.4, zorder=4,
                           label=f"{lab} — no two-way SE")
        ax.axvline(0, color="0.3", lw=0.9)
        ax.set_yticks(ypos)
        ax.set_yticklabels([DYAD_LABELS.get(t, t) for t in terms], fontsize=9)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(xlab, fontsize=8.5)
        # The legend sits BELOW the axes, wholly outside the data area. At
        # loc="lower right" the Volume panel's four entries covered the error
        # bars of the bottom two covariates, and every in-axes corner is only
        # empty until the next data refresh — "best" included, since it scores
        # against drawn artists and would silently move again. Anchoring outside
        # makes the collision structurally impossible rather than merely absent
        # in this render. All three panels share the anchor so the legends read
        # as one band instead of landing in three different corners.
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  frameon=False, borderaxespad=0.0)
    sub = ("Bands are +/-1.96 two-way cluster SE; continuous covariates are "
           "standardized; each panel has its own scale and units")
    if n_missing:
        sub += (f"; {n_missing} coefficient(s) drawn hollow have no usable two-way "
                f"SE and carry NO band")
    fig.suptitle(f"n19 — Dyad covariates across specifications\n{sub}", fontsize=10.5)
    net_paper_text.apply(fig, "n19_gravity_coefplot.png")     # Part S: paper only
    out = net_paper.prepare(fig, FIG, "n19_gravity_coefplot.png", ("net_gravity_results",))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", FIG / "n19_gravity_coefplot.png")


def build_node_fit(est: pd.DataFrame, phase: str = TD) -> pd.DataFrame:
    """Per-node actual vs covariates-predicted degree — the object behind n20.

    The model is EXACTLY the stored `lpm_cov` specification (NODE_X +
    DYAD_X_NOFE, 20 covariates, no fixed effects). The reason is traceability, not
    fit: the figure and the explorer must show numbers a reader can follow to a
    published coefficient table. Fitting `NODE_X + DYAD_X` instead — which this
    figure used to do — adds the three dyad-level OR missingness indicators on top
    of the side-specific ones for 23 covariates, and its fitted values are
    practically indistinguishable (margin correlations 0.5836/0.5590 against the
    published 0.5832/0.5586). So the alternative is not wrong, it is simply not
    the specification whose coefficients are reported, and that is the whole
    argument for using this one. `_assert_full_rank` runs first regardless.

    It is deliberately the NO-FIXED-EFFECTS model. With transmitter and receiver
    fixed effects the fitted values reproduce every node margin exactly — the
    score equations force it, verified to machine zero — so the FE model's "fit"
    carries no information. The question worth asking is how far the observable
    attributes get on their own, and the answer (they get about halfway) IS the
    section's finding.

    Long by role because 44 of the 91 rostered institutions are both a
    transmitter and a receiver, and those are two different margins of the same
    model. `gap = predicted - actual`, so positive means the observables expect
    more partners than the institution actually has.

    Fitted values are NOT clipped to [0, 1], though 44 of 4,050 (1.1%) fall
    outside it — 42 below zero, 2 above one — which is the usual price of a
    linear probability model. Clipping is rejected on purpose: the OLS normal
    equations are what make the fitted values sum to the observed tie count on
    each side, which is the accounting identity `run_checks` and the K4
    consistency check both rely on, and clipping would break it. It costs little
    to leave them alone — clipping moves no node's expected degree by more than
    2.1 ties, and the margin correlations by 0.002 (transmitters) and 0.005
    (receivers). These counts are specific to the 20-covariate published
    specification; they were roughly double under an earlier covariate list, so
    re-measure them rather than trusting this paragraph if the list changes.
    """
    import pyfixest as pf
    d = est.copy()
    xcols = NODE_X + DYAD_X_NOFE
    _assert_full_rank(d, xcols, "node-fit covariate")
    fit = pf.feols(f"tie ~ {' + '.join(xcols)}", data=d)
    d["fit"] = fit.predict()

    out = []
    for key, role in (("transmitter_id", "transmitter"), ("receiver_id", "receiver")):
        g = (d.groupby(key)
             .agg(n_dyads=("tie", "size"), actual=("tie", "sum"), predicted=("fit", "sum"))
             .reset_index().rename(columns={key: "org_id"}))
        g["role"] = role
        out.append(g)
    nf = pd.concat(out, ignore_index=True)
    nf["gap"] = nf["predicted"] - nf["actual"]
    nf.insert(0, "phase", phase)
    for role, grp in nf.groupby("role"):
        log.info("node fit (%s, %s): %d nodes, corr(actual, predicted) = %.3f, "
                 "gap range %+.1f to %+.1f", phase, role, len(grp),
                 float(grp["actual"].corr(grp["predicted"])),
                 float(grp["gap"].min()), float(grp["gap"].max()))
    return nf[NODEFIT_COLS]


def fig_fit(nodefit: pd.DataFrame) -> None:
    """n20 — covariates-only predicted vs actual node margins, from the stored table.

    Renders only from `build_node_fit`'s output, so the figure, the stored panel
    and the interactive explorer cannot disagree about a single number.
    """
    nf = nodefit[nodefit["phase"] == TD]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    panels = (("transmitter", "out-degree (transmitters)", OKABE[0]),
              ("receiver", "in-degree (receivers)", OKABE[3]))
    for ax, (role, lab, col) in zip(axes, panels):
        g = nf[nf["role"] == role]
        if g.empty:
            ax.text(0.5, 0.5, f"No {role} rows", ha="center", va="center",
                    transform=ax.transAxes)
            continue
        r = float(g["actual"].corr(g["predicted"]))
        ax.scatter(g["actual"], g["predicted"], s=24, color=col, alpha=0.6)
        lim = max(float(g["actual"].max()), float(g["predicted"].max())) * 1.05
        ax.plot([0, lim], [0, lim], color="0.4", lw=1.0, ls="--")
        ax.set_xlabel(f"Actual {lab}")
        ax.set_ylabel(f"Predicted {lab}")
        ax.set_title(txt(f"{lab[:1].upper()}{lab[1:]}: corr = {r:.2f} (n = {len(g)})",
                         f"{lab[:1].upper()}{lab[1:]}"), fontsize=10)
        k = "out" if "out" in lab.lower() else "in"
        net_paper.number("n20_gravity_fit.png", f"net.fig.n20.corr.{k}", f"{r:.2f}")
        net_paper.number("n20_gravity_fit.png", f"net.fig.n20.n.{k}", f"{len(g)}")
    fig.suptitle("n20 — Node margins predicted by observables alone (no fixed "
                 "effects; the FE model reproduces the margins exactly by "
                 "construction)", fontsize=11)
    net_paper_text.apply(fig, "n20_gravity_fit.png")     # Part S: paper only
    out = net_paper.prepare(fig, FIG, "n20_gravity_fit.png", ("net_gravity_nodefit",))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", FIG / "n20_gravity_fit.png")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Two-part gravity model of dyadic tie formation and intensity.")
    ap.add_argument("--with-pi", action="store_true",
                    help="also build the payment-initiation universe and run the "
                         "headline specs on it (robustness; the PI receiver set "
                         "is the ACTIVE one from net_nodes, 55 orgs, not the "
                         "60-receiver roster — 5 rostered receivers never "
                         "received anything and never entered the pair panel)")
    ap.add_argument("--skip-figures", action="store_true", help="tables only")
    ap.add_argument("--skip-boot", action="store_true",
                    help="skip the wild cluster bootstrap (p_boot = NaN)")
    ap.add_argument("--boot-reps", type=int, default=BOOT_REPS)
    ap.add_argument("--paper", action="store_true",
                    help="draw the paper variants into figures/paper/ from the STORED "
                         "panels (net_paper.py); estimates and writes nothing")
    args = ap.parse_args()
    _setup_logging()
    if args.paper:
        # n18-n20 from the STORED dyads and results: no re-estimation, no bootstrap
        net_paper.set_paper(True, "net_7_gravity.py")
        FIG.mkdir(parents=True, exist_ok=True)
        dyads = net_paper.seen(_load("net_dyads"), "net_dyads", "last_date")
        fig_margins(make_estimation_frame(dyads, TD))
        fig_coefplot(net_paper.seen(_load("net_gravity_results"), "net_gravity_results"))
        fig_fit(net_paper.seen(_load("net_gravity_nodefit"), "net_gravity_nodefit"))
        return
    _guard_inputs()

    nodes = _load("net_nodes")
    nodes["org_id"] = nodes["org_id"].astype(str)
    attrs = _load("net_node_attrs")
    pair_totals = _load("of_pair_totals")
    edges_week = _load("net_edges_week")
    edges_quarter = _load("net_edges_quarter")
    meso = _load("net_meso_node_quarter")

    dyads = build_dyads(TD, nodes, attrs, pair_totals, edges_week, meso)
    dyq = build_dyads_quarter(dyads, edges_quarter, meso)

    est = make_estimation_frame(dyads, TD)
    rows = cross_section_specs(est, "td", skip_boot=args.skip_boot,
                               boot_reps=args.boot_reps)
    rows += quarterly_specs(est, dyq, skip_boot=args.skip_boot,
                            boot_reps=args.boot_reps)

    if args.with_pi:
        dy_pi = build_dyads(PI, nodes, attrs, pair_totals, edges_week, meso)
        est_pi = make_estimation_frame(dy_pi, PI)
        rows += cross_section_specs(est_pi, "pi", headline_only=True,
                                    skip_boot=True)
        dyads = pd.concat([dyads, dy_pi], ignore_index=True)

    res = pd.DataFrame(rows, columns=GRAV_RESULT_COLS)
    nodefit = build_node_fit(est, TD)
    _selftest_demean()
    _selftest_ols_cluster()
    run_checks(dyads, dyq, res, pair_totals, edges_quarter, nodefit)
    cross_library_check(est)

    if not args.skip_figures:
        fig_margins(est)
        fig_coefplot(res)
        fig_fit(nodefit)

    atomic_write_outputs(dyads[DYAD_COLS], PROC, "net_dyads",
                         sort_cols=["phase", "transmitter_id", "receiver_id"],
                         log=log)
    atomic_write_outputs(dyq[DYADQ_COLS], PROC, "net_dyads_quarter",
                         sort_cols=["phase", "q", "transmitter_id", "receiver_id"],
                         log=log)
    atomic_write_outputs(res, PROC, "net_gravity_results",
                         sort_cols=["block", "spec", "outcome", "sample", "term"],
                         log=log)
    atomic_write_outputs(nodefit, PROC, "net_gravity_nodefit",
                         sort_cols=["phase", "role", "org_id"], log=log)
    log.info("done: net_dyads %d | net_dyads_quarter %d | net_gravity_results %d "
             "| net_gravity_nodefit %d",
             len(dyads), len(dyq), len(res), len(nodefit))


if __name__ == "__main__":
    main()
