"""net_6_outcomes.py — network position vs deposits, spreads and entry (descriptive).

Author: Pedro Feijo de Moraes

Links each conglomerate's position in the OF data-transmission network (net_3
metrics, TD phase, success-adjusted weights) to the deposit-market outcomes of
the Egan et al. replication panel, plus a descriptive entry cross-tab. Every
number this script writes is a CONDITIONAL CORRELATION inside a two-way
fixed-effects panel: network position is measured only from 2023-01 onward,
i.e. AFTER the 2021 Open Finance rollout, so the cross-sectional designs read as
dose-response/heterogeneity descriptions and NOT as identification. The report
text must keep that framing.

Design
------
* Outcome grain. `deposits_panel` is conglomerate x municipality x quarter,
  2013Q1-2025Q4, in two tiers (`Source=ESTBAN` branch banks, `Source=IFDATA`
  digital banks and payment institutions) that never overlap inside a
  CONGLOMERATE-quarter (verified at that grain — see the check below). At the
  ROOT grain they do overlap: 3 CNPJ roots carry two prudential codes at once,
  one per tier, reporting the SAME balance sheet (75 root-quarters). Stage 2
  therefore takes `total_deposits` from the dominant code rather than summing —
  summing double-counted those roots. One pooled panel with an `src_ifdata`
  flag; entity FE absorb the tier.
* `total_deposits` is CONSTANT within a conglomerate-quarter — it is the
  conglomerate total already, replicated across the municipality rows (verified:
  nunique == 1 on all 19,481 conglomerate-quarters, and the municipality columns
  `dep_a1..dep_outros` sum to it up to the ~5% tier gap). It is therefore taken
  with first(), NOT summed; only the genuinely municipality-level `dep_a1`/
  `dep_a4` are summed. Summing a replicated constant would have multiplied the
  outcome by the branch count and pushed branch-network variation into
  `log_dep`.
* Position. TD phase, adjusted weights, SUMMED across the dashboard orgs that
  share a conglomerate root (the analysis_12 aggregation rule): a conglomerate
  shows up on the dashboard as several organisations and keeping only the
  largest would understate its position. Monthly shares are averaged over the
  months of the quarter.
* Exposure. `expo_in` = full-window (2023Q1-2026Q2) mean of `net_in_share`,
  standardized by the SD of EXPOSED conglomerates only, with NO centering
  (analysis_12's rule). Conglomerates with no OF presence stay in the panel with
  exposure 0 — they are the comparison mass, not missing data.
* Spec 5 (`within_lag`) uses `net_in_share_z` at t-1, a DELIBERATE deviation
  from analysis_12's contemporaneous within-window spec: same-quarter pull
  volume is mechanically tied to same-quarter customer flows (a bank that just
  won accounts pulls their data that same quarter), so the contemporaneous
  coefficient would partly be an accounting identity. The one-quarter lag breaks
  that simultaneity; it does not make the coefficient causal.
* Event study: reference quarter 2021Q2 (the last pre-rollout quarter), window
  2018Q1-2025Q4, UNBALANCED panel as the headline — balancing would drop exactly
  the digital entrants that carry the exposure. A >=4-pre/>=4-post subsample is
  stored as a separate spec.
* Credit-layer position (net_5 pair x API layers) is a possible later extension;
  this script only uses the aggregate TD layer.

Outputs:
    processed/net_outcome_panel.{csv,parquet}    root x quarter, outcomes +
                                                 position + attributes
    processed/net_outcome_results.{csv,parquet}  long-form estimates; the report
                                                 section renders ONLY from this
    processed/net_outcome_entry.{csv,parquet}    founding x OF-connection cohorts
    figures/n16_event_study.png                  beta_k, both outcomes, 95% CI
    figures/n17_position_outcomes.png            pre->post d log_dep vs exposure

Usage (from Open-Finance/Code/Open_Fin/, after net_3_structure.py and net_5_attributes.py):
    python Open_Finance_Competition/net_6_outcomes.py
    python Open_Finance_Competition/net_6_outcomes.py --min-exposed 40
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
import net_paper  # noqa: E402
import net_paper_text  # noqa: E402
from net_paper import txt  # noqa: E402
from utils.bank_type import bank_type_map, normalize_bd  # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402
from linearmodels.panel import PanelOLS  # noqa: E402
import matplotlib        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Bank-type colors and words are defined once, in net_8_viz, and match the sibling
# Deposit Competition paper; see the comment there before changing either. Same
# same-directory import pattern net_7_gravity.py uses to borrow numerics from here.
from net_8_viz import BD_COLOR, BD_NAME, GRAY  # noqa: E402

PROC = paths.PROCESSED
EGAN = paths.OPEN_FINANCE / "BCB" / "Egan_et_al_2025_Rep" / "processed"
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"

DEPOSITS = EGAN / "deposits_panel.csv"
BANK_CHARS = EGAN / "bank_chars_panel.csv"
MARKET = EGAN / "market_panel_with_fees.csv"
MARKET_PQ = EGAN / "market_panel_with_fees.parquet"

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 11})

TD = "transactional-data"


# quarter index MUST match analysis_12._qidx: q = (anomes//100)*4 + (anomes%100)//3,
# which equals Year*4 + Quarter for a quarter-end month.
def _qidx(anomes: int) -> int:
    return (anomes // 100) * 4 + (anomes % 100) // 3


CUT21 = _qidx(202109)      # 2021Q3 — OF phase-2 (sharing) rollout
CUT23 = _qidx(202303)      # 2023Q1 — first measured network quarter
PLACEBO18 = _qidx(201809)  # 2018Q3 — falsification cutoff

NET_Q0 = _qidx(202303)     # 2023Q1 — network measurement window start
NET_Q1 = _qidx(202606)     # 2026Q2 — network measurement window end
ES_Q0 = _qidx(201803)      # 2018Q1 — event-study window start
ES_Q1 = _qidx(202512)      # 2025Q4 — event-study window end (outcome panel ends here)
ES_REF = _qidx(202106)     # 2021Q2 — reference (omitted) quarter
ES_PEAK = _qidx(202303)    # 2023Q1 — the coefficient the report quotes (bootstrapped)
N17_PRE = (_qidx(201803), _qidx(202106))   # 2018Q1-2021Q2
N17_POST = (_qidx(202203), _qidx(202512))  # 2022Q1-2025Q4
# Wild cluster bootstrap. 999 reps separates p~0.02-0.05 from p<0.001, which is the only
# question here, and keeps a full run to a few minutes.
BOOT_REPS = 999
BOOT_SEED = 42
# Stored schema of net_outcome_results — a contract with make_network_report.py.
RESULT_COLS = ["block", "spec", "outcome", "sample", "term", "quarter", "beta", "se",
               "pvalue", "p_boot", "nobs", "n_entities", "n_clusters", "n_exposed",
               "n_treated_eff", "top1_share", "g_star"]
# Brazil's five largest banks. With only 13 brick-and-mortar roots identifying the B
# gradient — five of them these — a big5 x post dummy is nearly collinear with exposure
# (FWL-residual corr -0.83), which is why the B/D result cannot be read as a dose.
BIG5_ROOTS = ("00000000", "00360305", "60872504", "60746948", "90400888")

FOUND_BINS = [(0, 2000, "pre-2000"), (2000, 2014, "2000-2013"),
              (2014, 2021, "2014-2020"), (2021, 9999, "2021+")]
# The plan's middle OF-cohort label ("2023H2-2024") left 2023-02..2023-06
# unassigned; the bin is widened to close the gap and renamed accordingly.
OF_COHORTS = ["<=2023-01 (left-censored)", "2023-02..2024-12", "2025+"]

log = logging.getLogger("net_6_outcomes")

# input table -> script that produces it (missing-input guard)
INPUTS = {
    "net_nodes": "net_2_build.py",
    "net_metrics_node_month": "net_3_structure.py",
    "net_meso_node_quarter": "net_3_structure.py",
    "net_node_attrs": "net_5_attributes.py",
}


# --------------------------------------------------------------------------- infra
def _setup_logging() -> None:
    paths.ensure_dirs()
    FIG.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.propagate = False  # pyfixest installs a root handler; don't echo every line twice
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_6_outcomes.log", maxBytes=5_000_000,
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
    for path in (DEPOSITS, BANK_CHARS):
        if not path.exists():
            log.error("missing input %s — produced by the Egan et al. replication "
                      "pipeline (read-only, outside Code/)", path)
            missing.append((path.name, "Egan_et_al_2025_Rep"))
    if not MARKET.exists() and not MARKET_PQ.exists():
        log.error("missing input %s — produced by the Egan et al. replication "
                  "pipeline (read-only, outside Code/)", MARKET)
        missing.append((MARKET.name, "Egan_et_al_2025_Rep"))
    if missing:
        raise SystemExit(2)


def _load(name: str) -> pd.DataFrame:
    """Load a processed panel (parquet preferred)."""
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(f"{name} not found in {PROC}")


def _qlabel(q: int) -> str:
    """Inverse of _qidx for display: 8093 -> '2023Q1'."""
    y = (int(q) - 1) // 4
    return f"{y}Q{int(q) - 4 * y}"


def _root8(s: pd.Series) -> pd.Series:
    """CNPJ-ish column -> 8-digit root string; blanks become NA (analysis_12 recipe)."""
    x = s.astype("string").str.split(".").str[0].str.replace(r"\D", "", regex=True)
    x = x.where(x.str.len().fillna(0) > 0)
    return x.str[:8].str.zfill(8)


# bank_type_map is imported from utils.bank_type — the B/D split is READ from the
# Deposit-Competition market panel, never re-derived here. See that module.


# --------------------------------------------------------------------------- outcomes
def build_outcomes() -> pd.DataFrame:
    """Egan deposits_panel -> one row per (cnpj_root, q), 2013Q1-2025Q4."""
    cols = ["CodConglomeradoPrudencial", "CNPJ_Lider", "CODMUN_IBGE", "Year", "Quarter",
            "Source", "total_deposits", "dep_a1", "dep_a4", "rate_a1", "rate_a4",
            "spread_ann_a1", "spread_ann_a4", "rate_a4_src", "rate_a4_carried"]
    d = pd.read_csv(DEPOSITS, usecols=cols,
                    dtype={"CodConglomeradoPrudencial": str, "CNPJ_Lider": str,
                           "CODMUN_IBGE": str})
    log.info("deposits_panel: %d municipality rows, %d conglomerates, %d-%d",
             len(d), d["CodConglomeradoPrudencial"].nunique(),
             int(d["Year"].min()), int(d["Year"].max()))

    key = ["CodConglomeradoPrudencial", "Year", "Quarter"]
    for col in ("Source", "CNPJ_Lider", "total_deposits", "rate_a4", "spread_ann_a4",
                "rate_a4_src", "rate_a4_carried"):
        nu = d.groupby(key, dropna=False)[col].nunique(dropna=False)
        n_bad = int((nu > 1).sum())
        if n_bad:
            log.warning("%s varies inside %d conglomerate-quarters — first() is arbitrary "
                        "there", col, n_bad)
        else:
            log.info("%s constant within conglomerate-quarter (verified)", col)

    # Stage 1: municipalities -> conglomerate-quarter. total_deposits is already the
    # conglomerate total replicated across municipality rows, so it takes first();
    # only dep_a1/dep_a4 are genuinely municipality-level and get summed.
    g1 = (d.groupby(key, dropna=False, as_index=False)
          .agg(total_deposits=("total_deposits", "first"),
               dep_a1=("dep_a1", "sum"), dep_a4=("dep_a4", "sum"),
               rate_a1=("rate_a1", "first"), rate_a4=("rate_a4", "first"),
               spread_ann_a1=("spread_ann_a1", "first"),
               spread_ann_a4=("spread_ann_a4", "first"),
               rate_a4_src=("rate_a4_src", "first"),
               rate_a4_carried=("rate_a4_carried", "first"),
               source=("Source", "first"), cnpj_lider=("CNPJ_Lider", "first"),
               n_munis=("CODMUN_IBGE", "size")))
    ratio = (g1[["dep_a1", "dep_a4"]].sum(axis=1)
             / g1["total_deposits"].where(g1["total_deposits"] > 0))
    log.info("stage 1: %d conglomerate-quarters; median (dep_a1+dep_a4)/total_deposits "
             "= %.3f (sanity on the first()-not-sum choice)", len(g1), float(ratio.median()))

    g1["cnpj_root"] = _root8(g1["cnpj_lider"])
    n_noroot = int(g1["cnpj_root"].isna().sum())
    if n_noroot:
        log.warning("%d conglomerate-quarters have no CNPJ_Lider — dropped (unkeyable)",
                    n_noroot)
        g1 = g1.dropna(subset=["cnpj_root"])
    g1["cnpj_root"] = g1["cnpj_root"].astype(str)
    zero_root = g1.loc[g1["cnpj_root"] == "00000000", "CodConglomeradoPrudencial"].unique()
    if len(zero_root):
        # NOT an unmatchable bucket: 00.000.000/0001-91 is Banco do Brasil's real CNPJ,
        # so this root is a single genuine institution (and an exposed one).
        log.info("root '00000000' = Banco do Brasil (genuine CNPJ), conglomerate(s) %s",
                 list(zero_root))

    g1["q"] = g1["Year"] * 4 + g1["Quarter"]
    n_multi = int((g1.groupby(["cnpj_root", "q"])["CodConglomeradoPrudencial"]
                   .nunique() > 1).sum())
    log.info("stage 2: %d root-quarters carry >1 prudential conglomerate code — collapsed "
             "(deposits AND rates from the largest-deposit code; the codes report the "
             "same balance sheet once per Source tier, so summing would double count)",
             n_multi)
    # Root-grain tier check (the conglomerate-grain check above cannot see this).
    multi = g1[g1.groupby(["cnpj_root", "q"])["CodConglomeradoPrudencial"]
               .transform("nunique") > 1]
    if len(multi):
        rel = (multi.groupby(["cnpj_root", "q"])["total_deposits"]
               .agg(lambda s: (s.max() - s.min()) / abs(s.max()) if s.max() else 0.0))
        log.info("  dual-code roots: %s; median relative gap between the two codes' "
                 "total_deposits %.4f (≈0 confirms they are the same balance sheet)",
                 sorted(multi["cnpj_root"].unique()), float(rel.median()))

    # Stage 2: conglomerates -> CNPJ-lider root. Sorting by total_deposits makes
    # first() == "the dominant conglomerate of the root" and == the only one when 1:1.
    g1 = g1.sort_values(["cnpj_root", "q", "total_deposits"],
                        ascending=[True, True, False])
    g2 = (g1.groupby(["cnpj_root", "q"], as_index=False)
          .agg(cod_conglom_prud=("CodConglomeradoPrudencial", "first"),
               year=("Year", "first"), quarter=("Quarter", "first"),
               total_deposits=("total_deposits", "first"),
               dep_a1=("dep_a1", "sum"), dep_a4=("dep_a4", "sum"),
               source=("source", "first"), n_munis=("n_munis", "sum")))
    # Rates, spreads and their source from the DOMINANT code even when they are missing:
    # GroupBy.first() skips NaN, so a dominant code without a measured rate would
    # silently borrow the smaller code's rate (C2, 2026-11-18). drop_duplicates keeps
    # the first row of the deposit-sorted frame, NaN included.
    dom = (g1.drop_duplicates(["cnpj_root", "q"], keep="first")
           [["cnpj_root", "q", "rate_a1", "rate_a4", "spread_ann_a1", "spread_ann_a4",
             "rate_a4_src", "rate_a4_carried"]])
    g2 = g2.merge(dom, on=["cnpj_root", "q"], how="left", validate="one_to_one")
    g2["src_ifdata"] = (g2["source"] == "IFDATA").astype(int)
    g2 = g2.drop(columns=["source"])

    g2["log_dep"] = np.log(g2["total_deposits"].where(g2["total_deposits"] > 0))
    # Deposit-taker flag: log_dep is NaN exactly where deposits are 0, so the deposit and
    # spread ladders otherwise run on different populations (52% of rows). This makes the
    # split explicit and lets the spread specs be reported on both samples.
    g2["has_deposits"] = (g2["total_deposits"] > 0).astype(int)
    g2 = g2.sort_values(["cnpj_root", "q"]).reset_index(drop=True)
    prev_q = g2.groupby("cnpj_root")["q"].shift(1)
    prev_y = g2.groupby("cnpj_root")["log_dep"].shift(1)
    g2["dep_growth"] = np.where(prev_q.eq(g2["q"] - 1), g2["log_dep"] - prev_y, np.nan)

    log.info("outcome panel: %d root-quarters, %d roots, %d with log_dep "
             "(%d roots ever positive)", len(g2), g2["cnpj_root"].nunique(),
             int(g2["log_dep"].notna().sum()),
             g2.loc[g2["log_dep"].notna(), "cnpj_root"].nunique())
    return g2


# --------------------------------------------------------------------------- position
def org_root_map(attrs: pd.DataFrame, dep_roots: set[str]) -> pd.DataFrame:
    """org_id -> conglomerate root used to join the deposit panel.

    Routes, first hit wins (counts logged): the prudential conglomerate code
    resolved against the deposit panel is the cleanest identity; `lider_root`
    is next because Egan's key IS the conglomerate leader's CNPJ; the org's own
    `cnpj_root` is the fallback (== lider_root whenever the org leads / stands
    alone).
    """
    a = attrs.copy()
    for col in ("cnpj_root", "lider_root"):
        a[col] = (_root8(a[col]) if col in a.columns
                  else pd.Series(pd.NA, index=a.index, dtype="string"))
    if "cod_conglom_prud" not in a.columns:
        a["cod_conglom_prud"] = pd.NA
    a["cod_conglom_prud"] = a["cod_conglom_prud"].astype("string")

    root = pd.Series(pd.NA, index=a.index, dtype="string")
    route = pd.Series(pd.NA, index=a.index, dtype="string")
    cand_lider = a["lider_root"].where(a["lider_root"].isin(dep_roots))
    cand_own = a["cnpj_root"].where(a["cnpj_root"].isin(dep_roots))
    for name, cand in (("lider_in_dep", cand_lider), ("cnpj_in_dep", cand_own),
                       ("lider", a["lider_root"]), ("cnpj", a["cnpj_root"])):
        fill = root.isna() & cand.notna()
        root = root.mask(fill, cand)
        route = route.mask(fill, name)
    out = pd.DataFrame({"org_id": a["org_id"].astype(str), "root": root, "route": route})
    out = out.dropna(subset=["root"])
    out["root"] = out["root"].astype(str)
    log.info("org -> root map: %d of %d orgs resolved; routes %s",
             len(out), len(a), out["route"].value_counts().to_dict())
    log.info("OF roots present in the deposit panel: %d of %d",
             out.loc[out["root"].isin(dep_roots), "root"].nunique(), out["root"].nunique())
    return out


def build_position(o2r: pd.DataFrame) -> pd.DataFrame:
    """(root, q) network-position panel over 2023Q1-2026Q2, TD phase, adjusted weights."""
    nm = _load("net_metrics_node_month")
    nm = nm[nm["phase"] == TD].copy()
    nm["org_id"] = nm["org_id"].astype(str)
    nm["month"] = nm["month"].astype(str)
    months = sorted(nm["month"].unique())
    mkt_in = nm.groupby("month")["in_strength"].sum()
    mkt_out = nm.groupby("month")["out_strength"].sum()
    log.info("net_metrics_node_month (TD): %d rows, %d orgs, %s..%s",
             len(nm), nm["org_id"].nunique(), months[0], months[-1])

    nm = nm.merge(o2r[["org_id", "root"]], on="org_id", how="inner")
    nm["_hw"] = nm["dep_hhi_in"] * nm["in_strength"]
    g = (nm.groupby(["root", "month"], as_index=False)
         .agg(in_s=("in_strength", "sum"), out_s=("out_strength", "sum"),
              pr_recv=("pr_recv", "sum"), hw=("_hw", "sum")))

    roots = sorted(g["root"].unique())
    grid = pd.MultiIndex.from_product([roots, months], names=["root", "month"]).to_frame(False)
    g = grid.merge(g, on=["root", "month"], how="left")
    g["observed"] = g["in_s"].notna() | g["out_s"].notna()
    for c in ("in_s", "out_s", "pr_recv", "hw"):
        g[c] = g[c].fillna(0.0)
    g["net_in_share"] = g["in_s"] / g["month"].map(mkt_in)
    g["net_out_share"] = g["out_s"] / g["month"].map(mkt_out)
    g["dep_hhi_in"] = np.where(g["in_s"] > 0, g["hw"] / g["in_s"].replace(0, np.nan), np.nan)

    per = pd.PeriodIndex(pd.to_datetime(g["month"] + "-01"), freq="Q")
    g["q"] = per.year * 4 + per.quarter
    pos = (g.groupby(["root", "q"], as_index=False)
           .agg(net_in_share=("net_in_share", "mean"),
                net_out_share=("net_out_share", "mean"),
                dep_hhi_in=("dep_hhi_in", "mean"), pr_recv=("pr_recv", "mean"),
                observed=("observed", "max")))

    meso = _load("net_meso_node_quarter")
    meso = meso[(meso["phase"] == TD) & (meso["quarter"].astype(str) != "alltime")].copy()
    meso["org_id"] = meso["org_id"].astype(str)
    meso = meso.merge(o2r[["org_id", "root"]], on="org_id", how="inner")
    mper = pd.PeriodIndex(meso["quarter"].astype(str), freq="Q")
    meso["q"] = mper.year * 4 + mper.quarter
    core = (meso.groupby(["root", "q"], as_index=False)["is_core"]
            .max().rename(columns={"is_core": "is_core"}))
    core["is_core"] = core["is_core"].astype(float)
    pos = pos.merge(core, on=["root", "q"], how="left")
    pos["is_core"] = pos["is_core"].fillna(0.0)

    pos = pos[(pos["q"] >= NET_Q0) & (pos["q"] <= NET_Q1)].copy()
    log.info("position panel: %d (root, quarter) rows, %d roots, %s..%s",
             len(pos), pos["root"].nunique(), _qlabel(pos["q"].min()), _qlabel(pos["q"].max()))
    return pos


def build_exposure(pos: pd.DataFrame) -> pd.DataFrame:
    """Per-root exposure scalars: full-window mean and first-4-observed-quarter mean."""
    full = (pos.groupby("root", as_index=False)["net_in_share"]
            .mean().rename(columns={"net_in_share": "expo_in"}))
    obs = pos[pos["observed"]].sort_values(["root", "q"])
    first4 = (obs.groupby("root").head(4)
              .groupby("root", as_index=False)["net_in_share"]
              .mean().rename(columns={"net_in_share": "expo_in_first4"}))
    out = full.merge(first4, on="root", how="left")
    out["expo_in_first4"] = out["expo_in_first4"].fillna(0.0)
    log.info("exposure: %d roots, %d with expo_in > 0; max %.4f, mean(positive) %.4f",
             len(out), int((out["expo_in"] > 0).sum()), float(out["expo_in"].max()),
             float(out.loc[out["expo_in"] > 0, "expo_in"].mean()))
    return out


# --------------------------------------------------------------------------- panel
# Stored schema of net_outcome_panel (contract with make_network_report).
# Measured routes of rate_a4 in the thesis deposit panel (panel_cosif_calibrate.py
# header): statement line, benchmarked strip, imputed strip, 2025 leaf.
MEASURED_SRC = ("statement", "benchmarked", "imputed", "leaf")
PANEL_COLS = ["cnpj_root", "cod_conglom_prud", "year", "quarter", "q", "src_ifdata",
              "n_munis", "total_deposits", "has_deposits", "log_dep", "dep_growth",
              "rate_a1", "rate_a4", "rate_a4_src", "rate_a4_carried",
              "spread_ann_a1", "spread_ann_a4", "net_in_share", "net_out_share",
              "dep_hhi_in", "is_core", "pr_recv", "expo_in", "expo_in_z",
              "expo_in_first4_z", "bank_type", "has_of", "n_orgs", "log_total_assets",
              "has_ip", "is_coop", "is_state_owned"]
# Derived regressors kept in memory for the estimation, not part of the schema.
WORK_COLS = ["net_in_share_z", "net_in_share_z_l1", "expo_in_first4", "dep_a1", "dep_a4"]


def _sd_exposed(x: pd.Series) -> float:
    """analysis_12 standardization: divide by the SD of EXPOSED units, no centering."""
    sd = float(pd.Series(x)[pd.Series(x) > 0].std())
    return sd if sd and np.isfinite(sd) and sd > 0 else 1.0


def build_panel(attrs: pd.DataFrame) -> pd.DataFrame:
    """Assemble net_outcome_panel: outcomes + position + exposure + attributes."""
    out = build_outcomes()
    dep_roots = set(out["cnpj_root"].unique())
    o2r = org_root_map(attrs, dep_roots)

    pos = build_position(o2r)
    expo = build_exposure(pos)

    p = out.merge(pos.rename(columns={"root": "cnpj_root"}).drop(columns=["observed"]),
                  on=["cnpj_root", "q"], how="left")
    in_win = p["q"].between(NET_Q0, NET_Q1)
    for c in ("net_in_share", "net_out_share", "pr_recv", "is_core"):
        p[c] = np.where(in_win, p[c].fillna(0.0), np.nan)
    # dep_hhi_in stays NaN where there are no in-flows: an undefined concentration.

    p = p.merge(expo.rename(columns={"root": "cnpj_root"}), on="cnpj_root", how="left")
    p["expo_in"] = p["expo_in"].fillna(0.0)
    p["expo_in_first4"] = p["expo_in_first4"].fillna(0.0)
    cross = p.drop_duplicates("cnpj_root")
    sd_full = _sd_exposed(cross["expo_in"])
    sd_f4 = _sd_exposed(cross["expo_in_first4"])
    p["expo_in_z"] = p["expo_in"] / sd_full
    p["expo_in_first4_z"] = p["expo_in_first4"] / sd_f4
    log.info("standardization: SD(expo_in | exposed) = %.6f, SD(expo_in_first4 | exposed) "
             "= %.6f (no centering)", sd_full, sd_f4)

    # Within-window regressor: net_in_share standardized on exposed observations,
    # then lagged one quarter (consecutive quarters only).
    sd_w = _sd_exposed(p.loc[p["q"] >= CUT23, "net_in_share"])
    p["net_in_share_z"] = p["net_in_share"] / sd_w
    p = p.sort_values(["cnpj_root", "q"]).reset_index(drop=True)
    prev_q = p.groupby("cnpj_root")["q"].shift(1)
    prev_x = p.groupby("cnpj_root")["net_in_share_z"].shift(1)
    p["net_in_share_z_l1"] = np.where(prev_q.eq(p["q"] - 1), prev_x, np.nan)

    n_org = o2r.groupby("root").size().rename("n_orgs")
    p["n_orgs"] = p["cnpj_root"].map(n_org).fillna(0).astype(int)
    p["has_of"] = (p["n_orgs"] > 0).astype(int)

    bt = bank_type_map()
    p["bank_type"] = p["cnpj_root"].map(bt)
    if "is_digital_D" in attrs.columns:
        a = attrs.copy()
        a["root"] = _root8(a["lider_root"] if "lider_root" in a.columns else a["cnpj_root"])
        # net_6 may carry is_digital_D as 'B'/'D' or as a boolean — normalise both.
        raw = normalize_bd(a["is_digital_D"])
        a["_bd"] = raw
        fb = (a.dropna(subset=["root", "_bd"]).groupby("root")["_bd"].max())
        p["bank_type"] = p["bank_type"].fillna(p["cnpj_root"].map(fb))
    log.info("bank_type: %s (roots: %s)",
             p["bank_type"].value_counts(dropna=False).to_dict(),
             p.drop_duplicates("cnpj_root")["bank_type"].value_counts(dropna=False).to_dict())

    bc = pd.read_csv(BANK_CHARS, dtype={"CodConglomeradoPrudencial": str},
                     usecols=["CodConglomeradoPrudencial", "year", "quarter", "has_ip",
                              "is_coop", "is_state_owned", "log_total_assets"])
    bc = bc.rename(columns={"CodConglomeradoPrudencial": "cod_conglom_prud"})
    bc = bc.drop_duplicates(["cod_conglom_prud", "year", "quarter"])
    p = p.merge(bc, on=["cod_conglom_prud", "year", "quarter"], how="left")
    for c in ("has_ip", "is_coop", "is_state_owned"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    log.info("bank chars merged: %d of %d rows carry log_total_assets",
             int(p["log_total_assets"].notna().sum()), len(p))

    return p[PANEL_COLS + WORK_COLS]


# --------------------------------------------------------------------------- estimator
def did(d: pd.DataFrame, ycol: str, tp_cols: list[str]):
    """entity(cnpj_root) + quarter FE, SEs clustered on the conglomerate root.

    Same shape as analysis_12.did(); the entity IS the cluster here (the outcome
    panel is already collapsed to the root), so the singleton fallback that
    analysis_12 needs for unmatched `codinst` rows is vacuous and omitted.
    Returns (result, estimation_frame) so the estimation sample can be replayed
    in the cross-library check.
    """
    dd = d.dropna(subset=[ycol]).copy()
    dd = dd[np.isfinite(dd[ycol])]
    dd = dd.drop_duplicates(["cnpj_root", "q"]).dropna(subset=tp_cols)
    keep = [c for c in tp_cols if float(np.nanmax(np.abs(dd[c].to_numpy(dtype=float)))) > 0] \
        if len(dd) else []
    dropped = [c for c in tp_cols if c not in keep]
    if dropped:
        log.warning("all-zero regressor(s) dropped before fitting: %s", dropped)
    if not keep or dd["cnpj_root"].nunique() < 2 or dd["q"].nunique() < 2:
        raise ValueError(f"degenerate sample for {ycol}: {len(dd)} rows, "
                         f"{dd['cnpj_root'].nunique()} entities")
    flat = dd.reset_index(drop=True)
    dd = flat.set_index(["cnpj_root", "q"])
    clus = pd.DataFrame({"_clus": pd.factorize(flat["cnpj_root"])[0]}, index=dd.index)
    # An OUTCOME with no variation left after the FE is not identified: the fit returns
    # machine noise (~1e-19) that reads like a null. did() already guards all-zero
    # REGRESSORS; this guards the dependent variable. (spread_ann_a1 was exactly this:
    # rate_a1 is identically 0 upstream, so the outcome IS the risk-free rate, constant
    # within every quarter.) Test the residual variance of y after absorbing the FE —
    # NOT the model's within-R2, which is legitimately ~0 whenever the regressor is weak.
    yv = flat[ycol].to_numpy(float)
    raw_ss = float(((yv - yv.mean()) ** 2).sum())
    if raw_ss > 0:
        yd = _demean(yv.reshape(-1, 1),
                     pd.factorize(flat["cnpj_root"])[0],
                     pd.factorize(flat["q"])[0])[:, 0]
        if float((yd ** 2).sum()) / raw_ss < 1e-10:
            raise ValueError(f"{ycol} is absorbed by the fixed effects (no residual "
                             f"variance) — not identified; any coefficient is noise")
    res = PanelOLS(dd[ycol], dd[keep], entity_effects=True, time_effects=True,
                   drop_absorbed=True).fit(cov_type="clustered", clusters=clus)
    return res, flat


# --------------------------------------------------------- inference diagnostics
# Why these live here rather than coming from a library: pyfixest's Feols.wildboottest()
# routes into numba and fails with `non-precise type array(pyobject)` on a string cluster
# id, after ~445s per call. This is the textbook wild cluster restricted bootstrap and it
# runs in ~3s. Validated against known cases (true effect -> hits the 1/(B+1) floor;
# no effect -> reproduces the analytic p to 3 decimals).

def _demean(X: np.ndarray, g1: np.ndarray, g2: np.ndarray,
            tol: float = 1e-11, maxit: int = 5000) -> np.ndarray:
    """Absorb two-way FE by alternating projections."""
    X = X.astype(float).copy()
    n1, n2 = int(g1.max()) + 1, int(g2.max()) + 1
    c1, c2 = np.bincount(g1, minlength=n1), np.bincount(g2, minlength=n2)
    for _ in range(maxit):
        prev = X.copy()
        for j in range(X.shape[1]):
            X[:, j] -= (np.bincount(g1, weights=X[:, j], minlength=n1) / c1)[g1]
            X[:, j] -= (np.bincount(g2, weights=X[:, j], minlength=n2) / c2)[g2]
        if np.max(np.abs(X - prev)) < tol:
            break
    return X


def _ols_cluster(y: np.ndarray, X: np.ndarray, gc: np.ndarray):
    """OLS with CRV1 cluster-robust SEs; cluster scores vectorized via bincount."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    u = y - X @ b
    G = int(gc.max()) + 1
    S = np.empty((G, X.shape[1]))
    for j in range(X.shape[1]):
        S[:, j] = np.bincount(gc, weights=X[:, j] * u, minlength=G)
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / max(G - 1, 1))
    return b, np.sqrt(np.maximum(np.diag(V), 0.0))


def _prep(frame: pd.DataFrame, ycol: str, keep: list[str]):
    g1 = pd.factorize(frame["cnpj_root"])[0]
    g2 = pd.factorize(frame["q"])[0]
    M = _demean(frame[[ycol] + keep].to_numpy(float), g1, g2)
    return M[:, 0], M[:, 1:], g1


def boot_p(frame: pd.DataFrame, ycol: str, keep: list[str], param: str,
           reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> float:
    """Wild cluster bootstrap p (Rademacher, null imposed) for one coefficient."""
    if param not in keep:
        return float("nan")
    try:
        y, X, gc = _prep(frame, ycol, keep)
        k = keep.index(param)
        b, se = _ols_cluster(y, X, gc)
        if not np.isfinite(se[k]) or se[k] <= 0:
            return float("nan")
        t_obs = b[k] / se[k]
        rest = [j for j in range(X.shape[1]) if j != k]
        if rest:
            Xr = X[:, rest]
            br = np.linalg.pinv(Xr.T @ Xr) @ (Xr.T @ y)
            fit_r, u_r = Xr @ br, y - Xr @ br
        else:
            fit_r, u_r = np.zeros_like(y), y.copy()
        rng = np.random.default_rng(seed)
        G = int(gc.max()) + 1
        hits = 0
        for _ in range(reps):
            w = rng.choice(np.array([-1.0, 1.0]), size=G)[gc]
            bs, ses = _ols_cluster(fit_r + w * u_r, X, gc)
            if ses[k] > 0 and np.isfinite(ses[k]) and abs(bs[k] / ses[k]) >= abs(t_obs) - 1e-12:
                hits += 1
        return (hits + 1) / (reps + 1)
    except Exception as exc:                                   # never kill a run for this
        log.warning("bootstrap failed for %s/%s: %s", ycol, param, exc)
        return float("nan")


def eff_stats(frame: pd.DataFrame, ycol: str, keep: list[str], param: str) -> dict:
    """Effective-sample diagnostics for the identifying regressor.

    n_exposed      entities with any positive exposure in the estimation sample
    n_treated_eff  exposed entities whose regressor actually varies within entity
                   (an exposed root with no pre-period is absorbed by its own FE)
    top1_share     largest cluster's share of the FWL-residualized regressor's SS
    g_star         Carter-Schnepel-Steigerwald effective number of clusters
    """
    out = {"n_exposed": np.nan, "n_treated_eff": np.nan,
           "top1_share": np.nan, "g_star": np.nan}
    try:
        if param not in keep or "expo_in_z" not in frame.columns:
            return out
        out["n_exposed"] = int((frame.drop_duplicates("cnpj_root")["expo_in_z"] > 0).sum())
        expo = frame[frame["expo_in_z"] > 0]
        out["n_treated_eff"] = int(expo.groupby("cnpj_root")[param].nunique().gt(1).sum())
        y, X, gc = _prep(frame, ycol, keep)
        k = keep.index(param)
        rest = [j for j in range(X.shape[1]) if j != k]
        r = X[:, k]
        if rest:
            Xr = X[:, rest]
            r = r - Xr @ (np.linalg.pinv(Xr.T @ Xr) @ (Xr.T @ r))
        w = np.bincount(gc, weights=r ** 2, minlength=int(gc.max()) + 1)
        tot = float(w.sum())
        if tot > 0:
            out["top1_share"] = float(w.max() / tot)
            out["g_star"] = float(w.sum() ** 2 / (w ** 2).sum())
    except Exception as exc:                                   # diagnostics are optional
        log.warning("eff_stats failed for %s/%s: %s", ycol, param, exc)
    return out


def _rows(res, frame: pd.DataFrame, block: str, spec: str, outcome: str,
          terms: dict[str, str] | None = None,
          quarters: dict[str, float] | None = None,
          sample: str = "full", boot_params: list[str] | None = None,
          ycol: str | None = None) -> list[dict]:
    """Flatten a PanelOLS result into net_outcome_results rows.

    `boot_params` names the coefficients worth bootstrapping (the identifying ones);
    everything else stores NaN rather than paying for 999 refits per term.
    """
    n_ent = int(frame["cnpj_root"].nunique())
    keep = [str(x) for x in res.params.index]
    out = []
    for name in res.params.index:
        want_boot = boot_params is not None and name in boot_params and ycol
        pb = boot_p(frame, ycol, keep, str(name)) if want_boot else np.nan
        st = eff_stats(frame, ycol, keep, str(name)) if want_boot else {}
        out.append({
            "block": block, "spec": spec, "outcome": outcome, "sample": sample,
            "term": (terms or {}).get(name, name),
            "quarter": (quarters or {}).get(name, np.nan),
            "beta": float(res.params[name]), "se": float(res.std_errors[name]),
            "pvalue": float(res.pvalues[name]), "p_boot": pb, "nobs": int(res.nobs),
            "n_entities": n_ent, "n_clusters": n_ent,
            "n_exposed": st.get("n_exposed", np.nan),
            "n_treated_eff": st.get("n_treated_eff", np.nan),
            "top1_share": st.get("top1_share", np.nan),
            "g_star": st.get("g_star", np.nan),
        })
    return out


# --------------------------------------------------------------------------- ladders
LADDER_OUTCOMES = [("log_dep", "deposits"), ("spread_ann_a4", "spreads")]
# spread_ann_a1 is NOT here: rate_a1 is identically 0 in the source panel, so
# spread_ann_a1 IS the risk-free rate replicated across every conglomerate — zero
# cross-sectional variation in all 52 quarters, perfectly absorbed by the quarter FE.
# It used to store a -2e-19 "null" that carried no information. did() now also guards
# against absorbed outcomes generally.
SECONDARY = [("dep_growth", "deposits")]


def spec_ladder(p: pd.DataFrame) -> list[dict]:
    """Spec ladder for the two headline outcomes (+ a cut21 rung for dep_growth).

    Three things differ from the first version, all forced by the audit:
      * `bd_triple` now includes the lower-order `D x post` term. D is time-invariant so
        entity FE absorb D itself, but NOT D x post; omitting it loaded any digital-bank
        post-2021 level shift onto the interaction terms.
      * spread specs run on TWO samples — the full panel and deposit-takers — because
        log_dep is missing exactly where deposits are zero (52% of rows), so the deposit
        and spread ladders otherwise describe different populations.
      * a `big5` rung stores the horse race that decides whether the B/D gradient can be
        read as an exposure dose. It cannot: see BIG5_ROOTS.
    """
    rows: list[dict] = []
    d = p.copy()
    d["post21"] = (d["q"] >= CUT21).astype(float)
    d["post23"] = (d["q"] >= CUT23).astype(float)
    d["D"] = np.where(d["bank_type"].isna(), np.nan, (d["bank_type"] == "D").astype(float))
    d["tp21"] = d["expo_in_z"] * d["post21"]
    d["tp23"] = d["expo_in_z"] * d["post23"]
    d["tp21_f4"] = d["expo_in_first4_z"] * d["post21"]
    d["tpD"] = d["tp21"] * d["D"]
    d["dpost"] = d["D"] * d["post21"]
    d["big5_post"] = d["cnpj_root"].isin(BIG5_ROOTS).astype(float) * d["post21"]

    dep = d[d["has_deposits"] == 1]
    # Screens on the SOURCE of the time-deposit rate (C2, 2026-11-18), replacing the
    # |spread| > 1e-6 screens written for the thesis panel's old CDI fill. Measured is one
    # of the four measured routes of panel_cosif_calibrate.py; carried rows
    # (rate_a4_carried == 1) and missing ones (NaN spread) are not measured.
    measured = (d["rate_a4_src"].isin(MEASURED_SRC)
                & d["spread_ann_a4"].notna()).astype(float)
    meas_share = measured.groupby(d["cnpj_root"]).mean()
    meas_roots = set(meas_share[meas_share > 0.95].index)

    for ycol, block in LADDER_OUTCOMES + SECONDARY:
        pl = d[d["q"] < CUT21].copy()
        pl["tp_pl"] = pl["expo_in_z"] * (pl["q"] >= PLACEBO18).astype(float)
        wl = d[d["q"] >= CUT23]
        bdD = d.dropna(subset=["D"])
        # (spec, sample-label, frame, regressors, labels, params to bootstrap)
        specs = [("cut21", "full", d, ["tp21"], {"tp21": "expo_in_z x post2021Q3"},
                  ["tp21"])]
        if (ycol, block) in LADDER_OUTCOMES:
            specs += [
                ("cut23", "full", d, ["tp23"], {"tp23": "expo_in_z x post2023Q1"},
                 ["tp23"]),
                ("placebo18", "full", pl, ["tp_pl"],
                 {"tp_pl": "expo_in_z x post2018Q3 (pre-only)"}, ["tp_pl"]),
                ("bd_triple", "full", bdD, ["tp21", "tpD", "dpost"],
                 {"tp21": "expo_in_z x post2021Q3 (B baseline)",
                  "tpD": "expo_in_z x post2021Q3 x D (extra, digital)",
                  "dpost": "D x post2021Q3 (digital level shift)"}, ["tp21", "tpD"]),
                ("big5", "full", bdD, ["tp21", "tpD", "dpost", "big5_post"],
                 {"tp21": "expo_in_z x post2021Q3 (B baseline)",
                  "tpD": "expo_in_z x post2021Q3 x D (extra, digital)",
                  "dpost": "D x post2021Q3 (digital level shift)",
                  "big5_post": "big-five x post2021Q3"}, ["tp21", "big5_post"]),
                ("within_lag", "full", wl, ["net_in_share_z_l1"],
                 {"net_in_share_z_l1": "net_in_share_z (t-1), q>=2023Q1"},
                 ["net_in_share_z_l1"]),
                ("expo_first4", "full", d, ["tp21_f4"],
                 {"tp21_f4": "expo_in_first4_z x post2021Q3"}, ["tp21_f4"]),
                ("drop_root00", "full", d[d["cnpj_root"] != "00000000"], ["tp21"],
                 {"tp21": "expo_in_z x post2021Q3 (excl. Banco do Brasil)"}, ["tp21"]),
            ]
        if ycol == "spread_ann_a4":
            # user decision: report both samples; plus the two fragility boundaries
            specs += [
                ("cut21", "dep_takers", dep, ["tp21"],
                 {"tp21": "expo_in_z x post2021Q3"}, ["tp21"]),
                ("bd_triple", "dep_takers", dep.dropna(subset=["D"]),
                 ["tp21", "tpD", "dpost"],
                 {"tp21": "expo_in_z x post2021Q3 (B baseline)",
                  "tpD": "expo_in_z x post2021Q3 x D (extra, digital)",
                  "dpost": "D x post2021Q3 (digital level shift)"}, ["tp21", "tpD"]),
                ("cut21", "measured_only", d[measured == 1],
                 ["tp21"], {"tp21": "expo_in_z x post2021Q3"}, ["tp21"]),
                ("cut21", "measured_ge95", d[d["cnpj_root"].isin(meas_roots)], ["tp21"],
                 {"tp21": "expo_in_z x post2021Q3"}, ["tp21"]),
            ]
        if ycol == "log_dep":
            # outcome-balanced ES window: makes the composition sensitivity citable
            wq = d[(d["q"] >= ES_Q0) & (d["q"] <= ES_Q1)]
            nq = wq["q"].nunique()
            cnt = wq.dropna(subset=["log_dep"]).groupby("cnpj_root")["q"].nunique()
            bal = set(cnt[cnt == nq].index)
            specs += [
                ("cut21_esbal", "es_balanced32", wq[wq["cnpj_root"].isin(bal)], ["tp21"],
                 {"tp21": "expo_in_z x post2021Q3 (roots complete in all 32 quarters)"},
                 ["tp21"]),
                ("cut21_eswin", "es_window", wq, ["tp21"],
                 {"tp21": "expo_in_z x post2021Q3 (2018Q1-2025Q4 window)"}, ["tp21"]),
            ]
        for spec, sample, sub, terms, labels, bootp in specs:
            try:
                res, frame = did(sub, ycol, terms)
            except Exception as exc:
                log.warning("spec %s/%s / %s skipped: %s", spec, sample, ycol, exc)
                continue
            rows += _rows(res, frame, block, spec, ycol, terms=labels, sample=sample,
                          boot_params=bootp, ycol=ycol)
            got = [r for r in rows[-len(res.params):] if r["term"] in labels.values()]
            pb = next((r["p_boot"] for r in got if np.isfinite(r["p_boot"])), np.nan)
            log.info("%-12s %-13s %-14s beta=%+.4f se=%.4f p=%.4f p_boot=%.3f n=%d ent=%d",
                     spec, sample, ycol, float(res.params.iloc[0]),
                     float(res.std_errors.iloc[0]), float(res.pvalues.iloc[0]), pb,
                     int(res.nobs), int(frame["cnpj_root"].nunique()))
    return rows


def event_study(p: pd.DataFrame) -> list[dict]:
    """expo_in_z x quarter dummies, 2018Q1-2025Q4, reference 2021Q2 omitted."""
    rows: list[dict] = []
    w = p[(p["q"] >= ES_Q0) & (p["q"] <= ES_Q1)].copy()
    qs = [q for q in sorted(w["q"].unique()) if q != ES_REF]
    cols: dict[str, int] = {}
    for q in qs:
        c = f"es_{q}"
        w[c] = w["expo_in_z"] * (w["q"] == q).astype(float)
        cols[c] = int(q)
    labels = {c: f"expo_in_z x {_qlabel(q)}" for c, q in cols.items()}
    quarters = {c: float(q) for c, q in cols.items()}

    per_q = w.groupby("q").agg(n=("cnpj_root", "nunique"),
                               n_dep=("log_dep", "count"),
                               n_expo=("expo_in_z", lambda s: int((s > 0).sum())))
    for q, r in per_q.iterrows():
        log.info("event-study %s: %d roots (%d with log_dep, %d exposed)",
                 _qlabel(q), int(r["n"]), int(r["n_dep"]), int(r["n_expo"]))

    # Robustness subsample: >=4 pre and >=4 post quarters inside the window.
    pre = w[w["q"] < CUT21].groupby("cnpj_root")["q"].nunique()
    post = w[w["q"] >= CUT21].groupby("cnpj_root")["q"].nunique()
    keep = set(pre[pre >= 4].index) & set(post[post >= 4].index)
    log.info("event-study balanced-ish subsample: %d of %d roots have >=4 pre and >=4 post",
             len(keep), w["cnpj_root"].nunique())

    for ycol, _ in LADDER_OUTCOMES:
        for spec, sub in (("unbalanced", w),
                          ("ge4pre_ge4post", w[w["cnpj_root"].isin(keep)])):
            try:
                res, frame = did(sub, ycol, list(cols))
            except Exception as exc:
                log.warning("event study %s / %s skipped: %s", spec, ycol, exc)
                continue
            # Bootstrap only the 2023Q1 peak: 124 coefficients x 999 refits would cost
            # minutes for nothing, and the peak is the only one the report quotes.
            peak = f"es_{ES_PEAK}"
            rows += _rows(res, frame, "eventstudy", spec, ycol,
                          terms=labels, quarters=quarters, sample=spec,
                          boot_params=[peak] if peak in cols else None, ycol=ycol)
            log.info("event study %-14s %-14s %d coefficients, n=%d, entities=%d",
                     spec, ycol, len(res.params), int(res.nobs),
                     int(frame["cnpj_root"].nunique()))
    return rows


# --------------------------------------------------------------------------- entry
def entry_crosstab(attrs: pd.DataFrame) -> pd.DataFrame:
    """Founding cohort x OF-connection cohort counts (descriptive, no regression)."""
    nodes = _load("net_nodes")
    fw = [c for c in nodes.columns if c.startswith("first_week_")]
    first = nodes[fw].apply(lambda s: pd.to_datetime(s, errors="coerce")).min(axis=1)
    conn = pd.DataFrame({"org_id": nodes["org_id"].astype(str), "first_week": first})

    a = attrs[["org_id"]].copy()
    a["org_id"] = a["org_id"].astype(str)
    if "data_inicio_atividade" in attrs.columns:
        born = pd.to_datetime(attrs["data_inicio_atividade"], errors="coerce")
        a["born_year"] = born.dt.year.to_numpy()
    else:
        log.warning("net_node_attrs has no data_inicio_atividade — founding cohort unknown")
        a["born_year"] = np.nan
    m = a.merge(conn, on="org_id", how="left")

    def _found(y):
        if pd.isna(y):
            return "unknown"
        for lo, hi, lab in FOUND_BINS:
            if lo <= y < hi:
                return lab
        return "unknown"

    def _of(ts):
        if pd.isna(ts):
            return "never connected"
        if ts < pd.Timestamp("2023-02-01"):
            return OF_COHORTS[0]
        if ts < pd.Timestamp("2025-01-01"):
            return OF_COHORTS[1]
        return OF_COHORTS[2]

    m["founding_cohort"] = m["born_year"].map(_found)
    m["of_cohort"] = m["first_week"].map(_of)
    ct = (m.groupby(["founding_cohort", "of_cohort"], as_index=False)
          .size().rename(columns={"size": "n"}))
    log.info("entry cross-tab: %d cells over %d orgs; founding %s", len(ct), len(m),
             m["founding_cohort"].value_counts().to_dict())
    log.info("OF-connection cohorts: %s", m["of_cohort"].value_counts().to_dict())
    return ct


# --------------------------------------------------------------------------- checks
def _check_spread_sources(p: pd.DataFrame) -> None:
    """No spread within 1e-6 of zero unless its rate is measured (C2 acceptance)."""
    near0 = p["spread_ann_a4"].abs() <= 1e-6
    bad = near0 & ~p["rate_a4_src"].isin(MEASURED_SRC)
    assert not bad.any(), f"{int(bad.sum())} near-zero spreads with a non-measured rate"
    log.info("spread sources: measured %d, carried %d, missing %d root-quarters; "
             "near-zero spreads %d, all measured",
             int((p["rate_a4_src"].isin(MEASURED_SRC) & p["spread_ann_a4"].notna()).sum()),
             int((p["rate_a4_carried"] == 1).sum()), int(p["spread_ann_a4"].isna().sum()),
             int(near0.sum()))


def run_checks(p: pd.DataFrame, res: pd.DataFrame, min_exposed: int) -> None:
    _check_spread_sources(p)
    # Quarter-index convention, pinned to a known label<->index pair. An off-by-one
    # re-derivation of _qidx (e.g. (anomes%100 - 1)//3, or a 1-based quarter) shifts
    # CUT21 and every event-study window by a quarter and fails NO other assertion here.
    assert _qidx(202109) == 8087, f"_qidx(202109) must be 8087 (2021Q3), got {_qidx(202109)}"
    assert _qlabel(8087) == "2021Q3", f"_qlabel(8087) must be '2021Q3', got {_qlabel(8087)}"
    log.info("check OK: quarter index convention pinned (_qidx(202109) == 8087 == 2021Q3)")

    dup = int(p.duplicated(["cnpj_root", "q"]).sum())
    assert dup == 0, f"net_outcome_panel has {dup} duplicated (cnpj_root, q) keys"
    log.info("check OK: (cnpj_root, q) unique over %d rows", len(p))

    # Schema is a contract with make_network_report.py — drift breaks the tables silently.
    assert list(res.columns) == RESULT_COLS, \
        f"net_outcome_results schema drifted: {list(res.columns)}"
    assert not (res["outcome"] == "spread_ann_a1").any(), \
        "spread_ann_a1 is absorbed by the quarter FE and must not be stored as a result"
    bd = res[(res.spec == "bd_triple") & (res.outcome == "spread_ann_a4") &
             (res["sample"] == "full")]
    assert len(bd) == 3, f"bd_triple must carry 3 terms (incl. D x post), got {len(bd)}"
    # Spread outcomes are stored as DECIMAL FRACTIONS; only the renderer (fig_event_study
    # and make_network_report) multiplies by 100 to print pp. A beta at/above 1.0 in
    # absolute value means someone pre-scaled the outcome upstream, after which the
    # renderer's x100 reports a 100x-inflated effect that still looks plausible.
    # Observed max |beta| is ~0.039.
    # `diagnostic` rows are excluded on purpose: big5_collinearity files a CORRELATION
    # under a spread outcome, and a correlation is < 1.0 by definition. Leaving it in
    # would satisfy the assertion while making the logged max meaningless — the guard
    # would report the diagnostic's 0.89 instead of the largest real spread coefficient,
    # which is the number a maintainer reads to see the 100x error this check exists for.
    spr = res[res["outcome"].astype("string").str.startswith("spread", na=False)
              & (res["block"].astype("string") != "diagnostic")]
    b_max = float(spr["beta"].abs().max()) if len(spr) else 0.0
    assert b_max < 1.0, \
        f"spread beta |{b_max}| >= 1.0 — spreads must stay decimal fractions, not pp"
    lad = res[(res.block.isin(["deposits", "spreads"])) & (res["sample"] == "full")]
    missing = lad[lad["p_boot"].isna()]["spec"].unique()
    if len(missing):
        log.warning("no bootstrap p for full-sample spec(s): %s", list(missing))
    log.info("check OK: schema, no absorbed outcome, bd_triple has the D x post term, "
             "spread betas are decimal fractions (max |beta| %.4f < 1.0)", b_max)

    # The CEILING here is the roster, not the crosswalk: transactional-data has only 46
    # receiver institutions in total, of which 39 conglomerate roots reach the deposits
    # panel (98.0% of TD inflow volume). So a floor above ~40 is unsatisfiable by
    # construction; this check exists to catch a BROKEN root mapping (which would drop
    # the count to single digits), not to certify statistical power. The small treated
    # group is a real limitation: it is carried into the report through the stored
    # n_exposed / n_treated_eff / top1_share / g_star columns, which section 10 prints.
    n_exposed = int((p.drop_duplicates("cnpj_root")["expo_in"] > 0).sum())
    log.info("check: %d exposed conglomerates (expo_in > 0) of %d in the panel "
             "(ceiling: 46 TD receivers exist network-wide)",
             n_exposed, p["cnpj_root"].nunique())
    assert n_exposed >= min_exposed, \
        f"only {n_exposed} exposed conglomerates (< {min_exposed}) — check the " \
        f"net_node_attrs root mapping"

    es = res[(res["block"] == "eventstudy") & (res["quarter"] == float(ES_REF))]
    assert es.empty, f"reference quarter {_qlabel(ES_REF)} present in the event study"
    log.info("check OK: event-study reference quarter %s absent by construction",
             _qlabel(ES_REF))


def cross_library_check(p: pd.DataFrame) -> None:
    """spec-1 beta from PanelOLS must equal pyfixest's within-estimator to 1e-6 rel."""
    import pyfixest as pf  # local import: only this check needs it

    d = p.copy()
    d["tp"] = d["expo_in_z"] * (d["q"] >= CUT21).astype(float)
    res, frame = did(d, "log_dep", ["tp"])
    b_lm = float(res.params["tp"])
    fit = pf.feols("log_dep ~ tp | cnpj_root + q", data=frame,
                   vcov={"CRV1": "cnpj_root"})
    b_pf = float(fit.coef()["tp"])
    tol = 1e-6 * abs(b_lm)
    log.info("cross-library check: PanelOLS %+.10f vs pyfixest %+.10f (|diff| %.3e, "
             "tol %.3e)", b_lm, b_pf, abs(b_lm - b_pf), tol)
    assert abs(b_lm - b_pf) < max(tol, 1e-12), \
        f"PanelOLS/pyfixest disagree on spec 1: {b_lm} vs {b_pf}"


# --------------------------------------------------------------------------- figures
def fig_event_study(res: pd.DataFrame) -> None:
    """n16 — beta_k with 95% CI for both headline outcomes."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.0), sharex=True)
    panels = [("log_dep", "log deposits", OKABE[0]),
              ("spread_ann_a4", "annualized deposit spread", OKABE[3])]
    for ax, (ycol, lab, col) in zip(axes, panels):
        s = res[(res["block"] == "eventstudy") & (res["spec"] == "unbalanced")
                & (res["outcome"] == ycol)].sort_values("quarter")
        if s.empty:
            ax.text(0.5, 0.5, f"No estimates for {ycol}", ha="center", va="center",
                    transform=ax.transAxes)
            continue
        x = s["quarter"].to_numpy(dtype=float)
        scale = 100.0 if ycol.startswith("spread") else 1.0   # decimals -> pp
        ax.errorbar(x, s["beta"] * scale, yerr=1.96 * s["se"] * scale, fmt="o", ms=4,
                    lw=1.1, capsize=2, color=col, ecolor=col, alpha=0.9,
                    label="Unbalanced (headline)")
        # Overlay the balanced variant: the deposit path is composition-sensitive, and
        # showing only the unbalanced series invites reading entry as an effect.
        b = res[(res["block"] == "eventstudy") & (res["spec"] == "ge4pre_ge4post")
                & (res["outcome"] == ycol)].sort_values("quarter")
        if not b.empty:
            ax.errorbar(b["quarter"].to_numpy(dtype=float) + 0.18, b["beta"] * scale,
                        yerr=1.96 * b["se"] * scale, fmt="o", ms=4, lw=1.0, capsize=2,
                        mfc="white", color="0.35", ecolor="0.55", alpha=0.85,
                        label="At least 4 pre and 4 post quarters")
        ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
        ax.axhline(0, color="0.3", lw=0.9)
        ax.axvline(CUT21 - 0.5, color=OKABE[1], lw=1.4, ls="--")
        ax.annotate("2021Q3 rollout", (CUT21 - 0.5, ax.get_ylim()[1]), fontsize=8,
                    color=OKABE[1], xytext=(4, -12), textcoords="offset points")
        ax.plot([ES_REF], [0.0], marker="D", ms=7, mfc="white", mec="0.25", mew=1.2,
                zorder=5)
        ax.annotate(f"Reference {_qlabel(ES_REF)}", (ES_REF, 0.0), fontsize=8,
                    color="0.25", ha="right", xytext=(-8, 9),
                    textcoords="offset points")
        unit = " (pp)" if ycol.startswith("spread") else ""
        ax.set_ylabel(txt(f"beta_k, {lab}{unit}", f"Coefficient, {lab}{unit}"))
        head = f"{lab[:1].upper()}{lab[1:]} ({ycol})"
        ax.set_title(txt(f"{head} — coefficient on exposure x quarter (entity + quarter FE)",
                         f"{lab[:1].upper()}{lab[1:]}"))
    ticks = [q for q in range(ES_Q0, ES_Q1 + 1) if (q - ES_Q0) % 4 == 0]
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([_qlabel(q) for q in ticks], rotation=45, ha="right")
    axes[-1].set_xlabel("Quarter")
    fig.suptitle("n16 — Network in-share exposure and deposit outcomes, quarter by "
                 "quarter\nDescriptive: exposure is measured from 2023 onward; bands are "
                 "asymptotic +/-1.96 cluster SE, which over-reject at this cluster count",
                 fontsize=11)
    net_paper_text.apply(fig, "n16_event_study.png")     # Part S: paper only
    out = net_paper.prepare(fig, FIG, "n16_event_study.png", ("net_outcome_results",))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", FIG / "n16_event_study.png")


def big5_collinearity(p: pd.DataFrame) -> list[dict]:
    """FWL-residual correlation between the two horse-race regressors, per outcome.

    The horse race's conclusion — that this design cannot separate an exposure dose
    from a big-five level shift — rests entirely on how collinear `expo_in_z x post`
    and `big-five x post` are once the entity and quarter effects AND the other terms
    in the equation are partialled out. That number was a literal in the report, so it
    survived a rebuild of the B/D classification that moved the estimation sample under
    it. It is computed here, on the big5 spec's own sample, and stored.

    Stored under sample "collinearity" rather than "full" on purpose: the horse-race
    table renders EVERY stored row of the (outcome, big5, full) cell, so a diagnostic
    filed there would show up as a phantom coefficient.
    """
    import pyfixest as pf  # local import, as in cross_library_check

    d = p.copy()
    d["post21"] = (d["q"] >= CUT21).astype(float)
    d["D"] = np.where(d["bank_type"].isna(), np.nan, (d["bank_type"] == "D").astype(float))
    d["tp21"] = d["expo_in_z"] * d["post21"]
    d["tpD"] = d["tp21"] * d["D"]
    d["dpost"] = d["D"] * d["post21"]
    d["big5_post"] = d["cnpj_root"].isin(BIG5_ROOTS).astype(float) * d["post21"]

    rows: list[dict] = []
    for ycol, _block in LADDER_OUTCOMES:
        s = d.dropna(subset=["D"]).dropna(
            subset=[ycol, "tp21", "tpD", "dpost", "big5_post"])
        if len(s) < 3 or s["big5_post"].nunique() < 2:
            continue
        r1 = pf.feols("tp21 ~ tpD + dpost | cnpj_root + q", data=s).resid()
        r2 = pf.feols("big5_post ~ tpD + dpost | cnpj_root + q", data=s).resid()
        if np.std(r1) == 0 or np.std(r2) == 0:
            continue
        corr = float(np.corrcoef(r1, r2)[0, 1])
        log.info("big5 collinearity (%s): FWL-residual corr(expo x post, big5 x post) "
                 "= %+.4f on %d rows / %d entities",
                 ycol, corr, len(s), s["cnpj_root"].nunique())
        rows.append({"block": "diagnostic", "spec": "big5", "outcome": ycol,
                     "sample": "collinearity",
                     "term": "FWL-residual corr(expo x post, big-five x post)",
                     "quarter": np.nan, "beta": corr, "se": np.nan, "pvalue": np.nan,
                     "nobs": int(len(s)), "n_entities": int(s["cnpj_root"].nunique()),
                     "n_clusters": np.nan})
    return rows


def n17_frame(p: pd.DataFrame) -> pd.DataFrame:
    """The n17 scatter frame: one row per conglomerate with BOTH windows observed.

    Split out of the figure so the picture's legend and the report's caption are the
    same computation. The caption used to carry its counts as literals, which went
    stale the first time the B/D classification moved; they are stored by `n17_rows`
    and looked up instead.
    """
    pre = (p[p["q"].between(*N17_PRE)].groupby("cnpj_root")["log_dep"].mean()
           .rename("pre"))
    post = (p[p["q"].between(*N17_POST)].groupby("cnpj_root")["log_dep"].mean()
            .rename("post"))
    base = p.drop_duplicates("cnpj_root").set_index("cnpj_root")
    g = pd.concat([pre, post, base["expo_in_z"], base["bank_type"]], axis=1).dropna(
        subset=["pre", "post", "expo_in_z"])
    g["delta"] = g["post"] - g["pre"]
    return g


def n17_guide(g: pd.DataFrame) -> tuple[float, float, float]:
    """OLS guide slope, the same slope minus the most-exposed unit, and that unit's SD.

    The slope is leverage-dominated — one institution sits far out on the exposure axis
    while almost every other point is at zero — so it is only ever drawn and quoted
    beside its drop-the-top-unit counterpart, never as an estimate. NaNs when the frame
    is too small to fit.
    """
    if len(g) < 3 or g["expo_in_z"].nunique() <= 1:
        return (float("nan"), float("nan"), float("nan"))
    b = float(np.polyfit(g["expo_in_z"], g["delta"], 1)[0])
    top = g["expo_in_z"].idxmax()
    g2 = g.drop(top)
    b2 = float(np.polyfit(g2["expo_in_z"], g2["delta"], 1)[0]) if len(g2) >= 3 \
        else float("nan")
    return b, b2, float(g.loc[top, "expo_in_z"])


def n17_rows(g: pd.DataFrame) -> list[dict]:
    """Figure-17 frame diagnostics, stored so the report's caption is a lookup.

    Written under a non-regression outcome name (`n17_frame`) for the same reason the
    entry cross-tab is: these are counts and an orientation slope, not estimates, and
    the schema checks that police `spread*` betas must not see them.
    """
    b, b2, top_z = n17_guide(g)
    bt = g["bank_type"]
    vals = [("points (total)", float(len(g))),
            ("points (B)", float((bt == "B").sum())),
            ("points (D)", float((bt == "D").sum())),
            ("points (unclassified)", float(bt.isna().sum())),
            ("exposed conglomerates in frame", float((g["expo_in_z"] > 0).sum())),
            ("guide slope (all points)", b),
            ("guide slope (excl. most-exposed)", b2),
            ("most-exposed unit (SD)", top_z)]
    return [{"block": "figure", "spec": "n17", "outcome": "n17_frame", "sample": "full",
             "term": t, "quarter": np.nan, "beta": v, "se": np.nan, "pvalue": np.nan,
             "nobs": int(len(g)), "n_entities": int(len(g)), "n_clusters": np.nan}
            for t, v in vals]


def fig_position_outcomes(g: pd.DataFrame) -> None:
    """n17 — within-conglomerate pre->post change in log_dep vs exposure."""
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    for bt in ("B", "D"):
        s = g[g["bank_type"] == bt]
        ax.scatter(s["expo_in_z"], s["delta"], s=26, color=BD_COLOR[bt], alpha=0.55,
                   label=f"{bt} ({BD_NAME[bt]}, n={len(s)})")
    s = g[g["bank_type"].isna()]
    if len(s):
        # GRAY is "#999999", which is exactly what matplotlib's "0.6" resolved to.
        ax.scatter(s["expo_in_z"], s["delta"], s=22, color=GRAY, alpha=0.5,
                   label=f"Unclassified (n={len(s)})")

    # Binned means: the unexposed mass is its own bin, positives split into quintiles.
    bins = [("expo = 0", g[g["expo_in_z"] <= 0])]
    posi = g[g["expo_in_z"] > 0]
    if len(posi) >= 10:
        try:
            lab = pd.qcut(posi["expo_in_z"], 5, duplicates="drop")
            bins += [(str(k), v) for k, v in posi.groupby(lab, observed=True)]
        except ValueError:
            bins += [("expo > 0", posi)]
    else:
        bins += [("expo > 0", posi)]
    bx = [float(v["expo_in_z"].mean()) for _, v in bins if len(v)]
    by = [float(v["delta"].mean()) for _, v in bins if len(v)]
    ax.plot(bx, by, marker="s", ms=8, lw=1.6, color=OKABE[2], zorder=6,
            label=f"Binned means ({len(bx)} bins)")

    if len(g) >= 3 and g["expo_in_z"].nunique() > 1:
        # Same helper the stored caption numbers come from, so the legend on the picture
        # and the sentence beneath it cannot disagree.
        b, b2, top_z = n17_guide(g)
        a = float(np.polyfit(g["expo_in_z"], g["delta"], 1)[1])
        xs = np.linspace(g["expo_in_z"].min(), g["expo_in_z"].max(), 20)
        ax.plot(xs, a + b * xs, color="0.35", lw=1.4, ls="--",
                label=f"OLS guide (leverage check): {b:+.2f} all points, "
                      f"{b2:+.2f} excl. most-exposed")
        log.info("n17 guide slope %+.4f (all, n=%d) vs %+.4f (excl. most-exposed root "
                 "at %.1f SD) — leverage-dominated, not an estimate",
                 b, len(g), b2, top_z)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xlabel("Network in-share exposure (z-scored, expo_in_z) — mean "
                  "2023Q1-2026Q2 in-share, SD of exposed units")
    ax.set_ylabel("Change in log deposits\n(mean 2022Q1-2025Q4 - mean 2018Q1-2021Q2)")
    ax.set_title("n17 — Network in-share and the pre->post change in deposits "
                 "(descriptive association)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "n17_position_outcomes.png", bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", FIG / "n17_position_outcomes.png")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Network position vs deposits/spreads/entry (descriptive FE panel).")
    ap.add_argument("--min-exposed", type=int, default=30,
                    help="hard floor on the number of exposed conglomerates (default 30; "
                         "the attainable maximum is ~39 because transactional-data has "
                         "only 46 receiver institutions network-wide — this guards "
                         "against a broken root mapping, not against low power)")
    ap.add_argument("--skip-figures", action="store_true", help="tables only")
    ap.add_argument("--paper", action="store_true",
                    help="draw the paper variants into figures/paper/ from the STORED "
                         "panels (net_paper.py); estimates and writes nothing")
    args = ap.parse_args()
    _setup_logging()
    if args.paper:
        # n16 only (n17 is not in the paper), from the STORED results: no re-estimation
        net_paper.set_paper(True, "net_6_outcomes.py")
        fig_event_study(net_paper.seen(_load("net_outcome_results"), "net_outcome_results"))
        return
    _guard_inputs()

    attrs = _load("net_node_attrs")
    log.info("net_node_attrs: %d orgs, %d columns", len(attrs), attrs.shape[1])

    panel = build_panel(attrs)
    rows = spec_ladder(panel) + event_study(panel)
    entry = entry_crosstab(attrs)
    rows += [{"block": "entry", "spec": "cohort_crosstab", "outcome": "n_orgs",
              "sample": "full",
              "term": f"{r.founding_cohort} | {r.of_cohort}", "quarter": np.nan,
              "beta": float(r.n), "se": np.nan, "pvalue": np.nan,
              "nobs": int(entry["n"].sum()), "n_entities": int(entry["n"].sum()),
              "n_clusters": np.nan} for r in entry.itertuples(index=False)]

    # Built unconditionally, not inside the figure branch: the report's figure-17
    # caption reads these, and --skip-figures must not silently empty it.
    g17 = n17_frame(panel)
    rows += n17_rows(g17)
    rows += big5_collinearity(panel)

    res = pd.DataFrame(rows, columns=RESULT_COLS)
    run_checks(panel, res, args.min_exposed)
    cross_library_check(panel)

    if not args.skip_figures:
        fig_event_study(res)
        fig_position_outcomes(g17)

    atomic_write_outputs(panel[PANEL_COLS], PROC, "net_outcome_panel",
                         sort_cols=["cnpj_root", "q"], log=log)
    atomic_write_outputs(res, PROC, "net_outcome_results",
                         sort_cols=["block", "spec", "outcome", "sample", "quarter",
                                    "term"], log=log)
    atomic_write_outputs(entry, PROC, "net_outcome_entry",
                         sort_cols=["founding_cohort", "of_cohort"], log=log)
    log.info("done: net_outcome_panel %d | net_outcome_results %d | net_outcome_entry %d",
             len(panel), len(res), len(entry))


if __name__ == "__main__":
    main()
