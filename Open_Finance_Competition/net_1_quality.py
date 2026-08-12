"""net_1_quality.py — data-quality assessment of the OF information-transmission network.

Author: Pedro Feijo de Moraes

Part 1 of the network pipeline (net_1 quality -> net_2 build -> net_3 structure -> net_4
viz). Reads only Open_Finance_Debt/processed/ + reference/ (no network calls) and turns
the passing consistency checks into report-ready quality statistics for the bilateral
edge panel `of_pair_week` and its companion panels:

  A1 Coverage       possible vs realized transmitter x receiver pairs per bilateral
                    phase; cumulative realized-pair fill curve; per-pair
                    activity_ratio = n_weeks / span_weeks -> continuous (>=0.95) /
                    intermittent / one-shot (<=2 weeks) classes with COUNT and VOLUME
                    shares; left-censoring audit (pairs/orgs active in week 1 of phase).
  A2 Reconciliation weekly pair_coverage_pct = sum(pairs) / sum(org server marginals)
                    and anchor_pct = sum(org marginals) / national anchor
                    (api_requests_evolution_panel). The pair-coverage gap = bilateral
                    traffic not attributable to a rostered receiver.
  A3 Bad weeks      endpoint-tensor weekly coverage vs org marginals; machine-readable
                    exclusion flags so downstream scripts consume flags, never
                    hard-coded dates. Pair-level data is unaffected.
  A4 Success rates  success_share = n200/(n200+n500) per (phase, week, org, role).
                    Assumptions, stated once: failures hit counterparties
                    proportionally within a week; the SERVER (transmitter) side is the
                    one to adjust; org-weeks in of_org_week but missing from the status
                    panel -> share 1.0 with succ_imputed=True.
  A5 Polling mix    TD weekly volume by semantic_category (org x endpoint tensor joined
                    to the catalog); consent-mgmt + identity = "polling-ish" share.
                    Justifies not baking categories into edge weights pre-scrape.
  A6 Self-loops     count, volume share, top-10 audit. Kept + flagged in stored panels,
                    EXCLUDED from every graph metric and figure downstream
                    (intra-conglomerate / technical traffic, not market transmission).

Outputs (processed/, dual CSV+Parquet via atomic_write_outputs):
    net_quality_pair_coverage   phase, possible_pairs, realized_pairs, realized_share,
                                n_continuous, n_intermittent, n_oneshot,
                                volume_share_{continuous,intermittent,oneshot},
                                median_n_weeks
    net_quality_recon_week      date, phase, pair_sum, org_server_sum, anchor_total,
                                pair_coverage_pct, anchor_pct
    net_quality_success_share   date, phase, role, org_id, organisation, n_200, n_500,
                                success_share, succ_imputed
    net_quality_flags           date, phase, flag, reason

Figures (Drafts/Open_Finance_Competition/figures/):
    n1_quality_coverage.png     cumulative realized pairs; weekly reconciliation series
    n2_quality_continuity.png   activity-ratio histogram; count/volume shares by class
    n3_quality_success.png      national success share + p10 band; failure rug marks
    n4_quality_semantic_mix.png TD volume by semantic category, bad weeks shaded

Usage (from Open-Finance/Code/):
    python Open_Finance_Competition/net_1_quality.py
    python Open_Finance_Competition/net_1_quality.py --no-figures
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
from logging.handlers import RotatingFileHandler  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402

PROC = paths.PROCESSED
REF = paths.DATA_ROOT / "reference"
FIGS = paths.OPEN_FINANCE / "Drafts" / "Open_Finance_Competition" / "figures"

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 12})
# Okabe-Ito colorblind-safe qualitative palette (same order as make_report.py).
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]

BILATERAL = ["transactional-data", "payment-initiation"]   # open-data has no receivers
PH_COLORS = {"transactional-data": OKABE[0], "payment-initiation": OKABE[1],
             "open-data": OKABE[2]}
PH_ABBR = {"transactional-data": "TD", "payment-initiation": "PI", "open-data": "OD"}
CLASSES = ["continuous", "intermittent", "oneshot"]
POLLING_CATS = ["consent-mgmt", "identity"]                # "polling-ish" categories

log = logging.getLogger("net_quality")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_quality.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _load(name: str) -> pd.DataFrame:
    """Load a processed panel (parquet preferred) and normalise `date` to ISO strings.

    Same normalisation as check_of_consistency._load: without it, join keys written by
    different scripts (datetime.date vs str) silently fail to overlap.
    """
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            for c in ("date", "first_date", "last_date"):
                if c in df.columns:
                    df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%Y-%m-%d")
            return df
    log.error("required panel %s missing from %s", name, PROC)
    raise SystemExit(2)


def _assert(cond: bool, msg: str) -> None:
    """Hard in-script check: log OK or die loudly (a violation = upstream bug)."""
    if not cond:
        log.error("ASSERT FAILED: %s", msg)
        raise AssertionError(msg)
    log.info("assert ok: %s", msg)


def _date_axis(ax, rotate: int = 30) -> None:
    """Half-year ticks, rotated: the default locator collides at half-panel width."""
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for t in ax.get_xticklabels():
        t.set_rotation(rotate)
        t.set_ha("right")


def _save(fig, fname: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    path = FIGS / fname
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("fig %s -> %s", fname, path)


# ---------------------------------------------------------------------------
# A1 — pair coverage, fill curve, continuity classes
# ---------------------------------------------------------------------------

def load_roster() -> dict[tuple[str, str], int]:
    """Roster sizes as enumerated live at scrape time (raw/of_panel/meta_snapshot.json).

    The denominator for "possible pairs" is the ROSTER — every institution registered in
    the phase for that role — not the set observed transmitting or receiving. The two
    differ (payment-initiation lists 60 receivers but only 55 ever received anything),
    and that gap is itself a participation finding, so it must not be defined away by
    deriving the roster from the panel.
    """
    snap = json.loads((paths.RAW / "of_panel" / "meta_snapshot.json").read_text(encoding="utf-8"))
    out = {}
    for key, orgs in snap["rosters"].items():
        ph, role = key.split("/")
        out[(ph, role)] = len(orgs)
    return out


def pair_coverage(pair: pd.DataFrame, pt: pd.DataFrame,
                  roster: dict[tuple[str, str], int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (net_quality_pair_coverage, per-pair table with activity class)."""
    pt = pt.copy()
    first = pd.to_datetime(pt["first_date"])
    last = pd.to_datetime(pt["last_date"])
    span_days = (last - first).dt.days
    _assert(bool((span_days % 7 == 0).all()), "pair first->last spans are whole weeks")
    pt["span_weeks"] = span_days // 7 + 1
    pt["activity_ratio"] = pt["n_weeks"] / pt["span_weeks"]
    _assert(bool((pt["activity_ratio"] <= 1.0 + 1e-9).all()), "activity_ratio <= 1")
    pt["activity_class"] = np.where(
        pt["n_weeks"] <= 2, "oneshot",
        np.where(pt["activity_ratio"] >= 0.95, "continuous", "intermittent"))

    rows = []
    for ph in BILATERAL:
        pp = pair[pair["phase"] == ph]
        tp = pt[pt["phase"] == ph]
        n_tx = pp["transmitter_id"].nunique()          # ever transmitted
        n_rx = pp["receiver_id"].nunique()             # ever received
        r_tx = roster[(ph, "server")]
        r_rx = roster[(ph, "client")]
        possible = r_tx * r_rx
        realized = len(tp)
        vol = tp.groupby("activity_class")["total_alltime"].sum()
        cnt = tp["activity_class"].value_counts()
        tot = tp["total_alltime"].sum()
        _assert(int(tot) == int(pp["total"].sum()),
                f"{ph}: of_pair_totals volume == of_pair_week volume")
        rows.append({
            "phase": ph,
            "roster_transmitters": int(r_tx),
            "roster_receivers": int(r_rx),
            "active_transmitters": int(n_tx),
            "active_receivers": int(n_rx),
            "possible_pairs": int(possible),
            "realized_pairs": int(realized),
            "realized_share": realized / possible,
            "n_continuous": int(cnt.get("continuous", 0)),
            "n_intermittent": int(cnt.get("intermittent", 0)),
            "n_oneshot": int(cnt.get("oneshot", 0)),
            "volume_share_continuous": float(vol.get("continuous", 0)) / tot,
            "volume_share_intermittent": float(vol.get("intermittent", 0)) / tot,
            "volume_share_oneshot": float(vol.get("oneshot", 0)) / tot,
            "median_n_weeks": float(tp["n_weeks"].median()),
        })
        log.info("%s roster %dx%d -> %d possible, %d realized (%.1f%%); active %dx%d "
                 "(%d rostered receivers never received); median pair lifetime %d weeks",
                 PH_ABBR[ph], r_tx, r_rx, possible, realized,
                 100 * realized / possible, n_tx, n_rx, r_rx - n_rx,
                 tp["n_weeks"].median())

        # left-censoring audit: activity in week 1 of the phase means entry timing and
        # span-based activity_ratio are censored, not observed.
        wk1 = pp["date"].min()
        lc_pairs = tp[tp["first_date"] == wk1]
        lc_tx = (pp.groupby("transmitter_id")["date"].min() == wk1).sum()
        lc_rx = (pp.groupby("receiver_id")["date"].min() == wk1).sum()
        log.info("%s left-censored at %s: %d pairs (%.1f%% of realized, %.1f%% of "
                 "volume), %d/%d transmitters, %d/%d receivers", PH_ABBR[ph], wk1,
                 len(lc_pairs), 100 * len(lc_pairs) / realized,
                 100 * lc_pairs["total_alltime"].sum() / tot, lc_tx, n_tx, lc_rx, n_rx)

    cov = pd.DataFrame(rows)
    got = dict(zip(cov["phase"], cov["realized_pairs"]))
    _assert(got == {"transactional-data": 1943, "payment-initiation": 3105},
            "realized pairs == TD 1,943 / PI 3,105")
    gotp = dict(zip(cov["phase"], cov["possible_pairs"]))
    _assert(gotp == {"transactional-data": 4094, "payment-initiation": 9000},
            "possible pairs == TD 4,094 / PI 9,000")
    return cov, pt


# ---------------------------------------------------------------------------
# A2 — reconciliation series (the passing checks, as statistics)
# ---------------------------------------------------------------------------

def reconciliation(pair: pd.DataFrame, org: pd.DataFrame, evo: pd.DataFrame) -> pd.DataFrame:
    pair_sum = (pair.groupby(["phase", "date"], as_index=False)["total"].sum()
                .rename(columns={"total": "pair_sum"}))
    org_srv = (org[org["role"] == "server"]
               .groupby(["phase", "date"], as_index=False)["total"].sum()
               .rename(columns={"total": "org_server_sum"}))
    anchor = evo[["phase", "date", "total"]].rename(columns={"total": "anchor_total"})
    recon = (anchor.merge(org_srv, on=["phase", "date"], how="outer")
             .merge(pair_sum, on=["phase", "date"], how="left"))
    recon["pair_coverage_pct"] = 100 * recon["pair_sum"] / recon["org_server_sum"]
    recon["anchor_pct"] = 100 * recon["org_server_sum"] / recon["anchor_total"]

    worst = recon["pair_coverage_pct"].max()
    _assert(bool(worst <= 100.5),
            f"pair sums never exceed org server marginals (max {worst:.2f}%)")
    for ph in BILATERAL:
        r = recon[recon["phase"] == ph]
        log.info("%s reconciliation: pair_coverage_pct median %.2f%% (p10 %.2f%%), "
                 "anchor_pct median %.2f%%", PH_ABBR[ph],
                 r["pair_coverage_pct"].median(), r["pair_coverage_pct"].quantile(0.10),
                 r["anchor_pct"].median())
    return recon


# ---------------------------------------------------------------------------
# A3 — endpoint-tensor bad weeks -> machine-readable flags
# ---------------------------------------------------------------------------

def tensor_flags(tensor: pd.DataFrame, org: pd.DataFrame, floor_pct: float,
                 min_volume: float = 100_000.0) -> pd.DataFrame:
    """Flag institution-weeks whose per-endpoint breakdown does not sum to their own total.

    The grain matters. Aggregated to (phase, week) the shortfall dilutes to ~1.5% and
    disappears under any sane floor; the defect only shows at the ORG-week level, which
    is where check D of check_of_consistency.py finds it. ``min_volume`` mirrors that
    check's floor: a percentage deviation on a few-hundred-call denominator is noise,
    not a decomposition failure.
    """
    key = ["phase", "role", "org_id", "date"]
    o = org.groupby(key, as_index=False)["total"].sum().rename(columns={"total": "org_total"})
    t = tensor.groupby(key, as_index=False)["total"].sum().rename(columns={"total": "tensor_total"})
    cov = o.merge(t, on=key, how="left")
    cov["tensor_total"] = cov["tensor_total"].fillna(0)
    cov = cov[cov["org_total"] >= min_volume].copy()
    cov["coverage_pct"] = 100 * cov["tensor_total"] / cov["org_total"]

    bad = cov[cov["coverage_pct"] < floor_pct].copy()
    good = cov[cov["coverage_pct"] >= floor_pct]
    agg = 100 * cov["tensor_total"].sum() / cov["org_total"].sum()
    log.info("tensor coverage: aggregate %.4f%% of org volume; unflagged org-weeks "
             "median %.4f%%, min %.4f%% over %d cells (floor %.1f%%, min volume %s)",
             agg, good["coverage_pct"].median(), good["coverage_pct"].min(), len(good),
             floor_pct, f"{min_volume:,.0f}")
    _assert(set(bad["date"]) == {"2026-06-12", "2026-06-19", "2026-06-26"},
            "tensor-incomplete weeks are exactly 2026-06-12/19/26")

    flags = pd.DataFrame({
        "date": bad["date"],
        "phase": bad["phase"],
        "flag": "endpoint_tensor_incomplete",
        "reason": [f"{r}/{oid[:8]}: endpoint tensor covers {c:.2f}% of the institution's "
                   f"own weekly total (aggregate baseline {agg:.4f}%); exclude from "
                   f"endpoint-level analysis"
                   for r, oid, c in zip(bad["role"], bad["org_id"], bad["coverage_pct"])],
    })
    log.info("flagged %d org-weeks across %d dates as endpoint_tensor_incomplete "
             "(worst %.1f%%; pair-level data unaffected)", len(flags),
             bad["date"].nunique(), bad["coverage_pct"].min())
    return flags


# ---------------------------------------------------------------------------
# A4 — success-rate panel + mostly-failure flags
# ---------------------------------------------------------------------------

def success_share(status: pd.DataFrame, org: pd.DataFrame,
                  fail_floor: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    _assert(set(status["status_code"].unique()) <= {200, 500},
            "status codes are only 200/500")
    piv = (status.pivot_table(index=["phase", "date", "role", "org_id", "organisation"],
                              columns="status_code", values="count", aggfunc="sum",
                              fill_value=0)
           .reset_index())
    piv.columns.name = None
    for code, col in ((200, "n_200"), (500, "n_500")):
        piv[col] = piv[code].astype(float) if code in piv.columns else 0.0
    piv = piv.drop(columns=[c for c in (200, 500) if c in piv.columns])
    denom = piv["n_200"] + piv["n_500"]
    piv = piv[denom > 0].copy()
    piv["success_share"] = piv["n_200"] / (piv["n_200"] + piv["n_500"])
    piv["succ_imputed"] = False

    # org-weeks in of_org_week but absent from the status panel -> share 1.0, imputed.
    key = ["phase", "date", "role", "org_id"]
    obs_keys = piv[key].drop_duplicates()
    imp = (org[key + ["organisation"]].drop_duplicates(key)
           .merge(obs_keys.assign(_obs=1), on=key, how="left"))
    imp = imp[imp["_obs"].isna()].drop(columns="_obs")
    imp["n_200"] = np.nan
    imp["n_500"] = np.nan
    imp["success_share"] = 1.0
    imp["succ_imputed"] = True
    out = pd.concat([piv, imp], ignore_index=True)
    out = out[["date", "phase", "role", "org_id", "organisation",
               "n_200", "n_500", "success_share", "succ_imputed"]]

    _assert(not out.duplicated(["phase", "date", "role", "org_id"]).any(),
            "one row per (phase, week, org, role) in success panel")
    _assert(bool(out["success_share"].between(0, 1).all()), "success_share in [0, 1]")
    log.info("success panel: %d org-week rows (%d observed, %d imputed = %.1f%%)",
             len(out), len(piv), len(imp), 100 * len(imp) / len(out))

    fails = piv[piv["success_share"] < fail_floor]
    flags = pd.DataFrame({
        "date": fails["date"],
        "phase": fails["phase"],
        "flag": "mostly_failure_orgweek",
        "reason": [f"{o} [{r}] success_share={s:.3f}"
                   for o, r, s in zip(fails["organisation"], fails["role"],
                                      fails["success_share"])],
    })
    log.info("mostly-failure org-weeks (success_share < %.2f): %d of %d observed "
             "(%d server-side)", fail_floor, len(fails), len(piv),
             int((fails["role"] == "server").sum()))
    return out, flags


# ---------------------------------------------------------------------------
# A5 — semantic mix of the TD tensor (polling vs substantive)
# ---------------------------------------------------------------------------

def semantic_mix(tensor: pd.DataFrame, cat: pd.DataFrame,
                 flags: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    td = tensor[(tensor["phase"] == "transactional-data") & (tensor["role"] == "server")]
    m = td.merge(cat[["phase", "endpoint_id", "semantic_category"]],
                 on=["phase", "endpoint_id"], how="left")
    _assert(not m["semantic_category"].isna().any(),
            "every TD tensor endpoint_id resolves in the catalog")
    sem = (m.groupby(["date", "semantic_category"])["total"].sum()
           .unstack(fill_value=0).sort_index())

    bad_dates = set(flags.loc[(flags["flag"] == "endpoint_tensor_incomplete")
                              & (flags["phase"] == "transactional-data"), "date"])
    ok = sem.loc[[d for d in sem.index if d not in bad_dates]]
    polling = float(ok[[c for c in POLLING_CATS if c in ok.columns]].sum().sum())
    poll_share = 100 * polling / ok.sum().sum()
    log.info("TD semantic mix (excl. %d flagged weeks): polling-ish "
             "(consent-mgmt + identity) = %.1f%% of server volume; top categories: %s",
             len(bad_dates), poll_share,
             ", ".join(f"{k} {100 * v / ok.sum().sum():.1f}%"
                       for k, v in ok.sum().sort_values(ascending=False).head(4).items()))
    return sem, poll_share


# ---------------------------------------------------------------------------
# A6 — self-loop audit + spot checks
# ---------------------------------------------------------------------------

def self_loop_audit(pair: pd.DataFrame, pt: pd.DataFrame) -> None:
    sl = pair[pair["transmitter_id"] == pair["receiver_id"]]
    n_pairs = sl.groupby(["phase", "transmitter_id"]).ngroups
    share = 100 * sl["total"].sum() / pair["total"].sum()
    _assert(len(sl) == 2904, "self-loop rows == 2,904")
    _assert(n_pairs == 59, "self-loop pairs == 59")
    log.info("self-loops: %d rows, %d pairs, %.3f%% of total volume — kept+flagged in "
             "stored panels, EXCLUDED from all graph metrics/figures", len(sl), n_pairs,
             share)
    top = (sl.groupby(["phase", "transmitter"], as_index=False)["total"].sum()
           .sort_values("total", ascending=False).head(10))
    for _, r in top.iterrows():
        log.info("  self-loop top10: %-4s %-45s %15s", PH_ABBR[r["phase"]],
                 r["transmitter"], f"{r['total']:,.0f}")

    # spot-check truths (verified against the dashboard UI once)
    nc = pair[(pair["phase"] == "transactional-data") & (pair["date"] == "2025-05-16")
              & (pair["transmitter"] == "NUBANK")
              & (pair["receiver"] == "CAIXA ECONOMICA FEDERAL")]["total"].sum()
    _assert(int(nc) == 538921808, "NUBANK->CAIXA TD 2025-05-16 == 538,921,808")
    mp = sl[(sl["date"] == "2025-12-26") & (sl["transmitter"] == "MERCADO PAGO")
            & (sl["phase"] == "transactional-data")]["total"].sum()
    _assert(int(mp) == 861532582, "MERCADO PAGO self-loop TD 2025-12-26 == 861,532,582")
    top100 = 100 * (pt["total_alltime"].sort_values(ascending=False).head(100).sum()
                    / pt["total_alltime"].sum())
    _assert(abs(top100 - 90.66) < 0.05, f"top-100 pairs = {top100:.2f}% of volume (90.66)")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_coverage(pt: pd.DataFrame, recon: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    ax = axes[0]
    for ph in BILATERAL:
        tp = pt[pt["phase"] == ph]
        fills = (tp.groupby("first_date").size().sort_index().cumsum())
        x = pd.to_datetime(fills.index)
        ax.step(x, fills.values, where="post", color=PH_COLORS[ph], lw=2,
                label=f"{PH_ABBR[ph]} ({fills.iloc[-1]:,} pairs)")
    ax.set_title("Cumulative realized pairs (fill curve)")
    ax.set_xlabel("week of the pair's first appearance")
    ax.set_ylabel("distinct transmitter→receiver pairs")
    ax.legend(fontsize=8, loc="upper left")
    _date_axis(ax)

    ax = axes[1]
    for ph in BILATERAL:
        r = recon[(recon["phase"] == ph) & recon["pair_coverage_pct"].notna()] \
            .sort_values("date")
        x = pd.to_datetime(r["date"])
        ax.plot(x, r["pair_coverage_pct"], color=PH_COLORS[ph], lw=1.6,
                label=f"{PH_ABBR[ph]} pair coverage")
    for ph in ["transactional-data", "payment-initiation", "open-data"]:
        r = recon[(recon["phase"] == ph) & recon["anchor_pct"].notna()].sort_values("date")
        ax.plot(pd.to_datetime(r["date"]), r["anchor_pct"], color=PH_COLORS[ph], lw=1.2,
                ls="--", alpha=0.8, label=f"{PH_ABBR[ph]} anchor")
    ax.axhline(100, color="0.4", lw=0.8, ls=":")
    # Everything reconciles to 100.000% bar one week, so matplotlib autoscales onto a
    # "+1e2" offset axis whose ticks read like they are near zero. Pin the window and
    # kill the offset: the point of the panel is that the lines sit ON the 100% line.
    ax.set_ylim(99.9, 100.1)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    worst = recon.loc[recon["pair_coverage_pct"].idxmin()]
    ax.annotate(f"{PH_ABBR[worst['phase']]} {worst['date']}\n"
                f"{worst['pair_coverage_pct']:.3f}%",
                xy=(pd.Timestamp(worst["date"]), worst["pair_coverage_pct"]),
                xytext=(-6, 14), textcoords="offset points", fontsize=6.5,
                color="#555555", ha="right",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    ax.set_title("Weekly reconciliation (%) — note zoomed y-axis")
    ax.set_xlabel("week")
    ax.set_ylabel("% of reference total")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    _date_axis(ax)
    _save(fig, "n1_quality_coverage.png")


def fig_continuity(pt: pd.DataFrame, cov: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    ax = axes[0]
    for ph in BILATERAL:
        tp = pt[pt["phase"] == ph]
        # counts, not densities — but the two phases have different pair totals, so the
        # denominator goes in the legend or the reader compares incomparable heights.
        ax.hist(tp["activity_ratio"], bins=40, histtype="step", lw=2,
                color=PH_COLORS[ph], label=f"{PH_ABBR[ph]} ({len(tp):,} pairs)")
    ax.set_title("Pair activity ratio (n_weeks / span_weeks)")
    ax.set_xlabel("activity ratio (1 = active every week between first and last)")
    ax.set_ylabel("number of pairs")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    x = np.arange(len(CLASSES))
    width = 0.19
    for i, ph in enumerate(BILATERAL):
        row = cov[cov["phase"] == ph].iloc[0]
        tp = pt[pt["phase"] == ph]
        cshare = [100 * (tp["activity_class"] == c).mean() for c in CLASSES]
        vshare = [100 * row[f"volume_share_{c}"] for c in CLASSES]
        ax.bar(x + (2 * i - 1.5) * width, cshare, width * 0.92, color=PH_COLORS[ph],
               label=f"{PH_ABBR[ph]} count share")
        ax.bar(x + (2 * i - 0.5) * width, vshare, width * 0.92, color=PH_COLORS[ph],
               alpha=0.55, hatch="//", label=f"{PH_ABBR[ph]} volume share")
    ax.set_xticks(x, CLASSES)
    ax.set_xlabel("continuity class (continuous ≥0.95 activity ratio; one-shot ≤2 weeks)")
    ax.set_ylabel("% of the phase's pairs / % of its volume")
    ax.set_ylim(0, 105)
    ax.set_title("Continuity classes: counts vs volume")
    ax.legend(fontsize=7.5)
    _save(fig, "n2_quality_continuity.png")


def fig_success(succ: pd.DataFrame, flags: pd.DataFrame) -> None:
    obs = succ[(~succ["succ_imputed"]) & (succ["role"] == "server")]
    phases = ["transactional-data", "payment-initiation", "open-data"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True)
    for ax, ph in zip(axes, phases):
        g = obs[obs["phase"] == ph]
        nat = (g.groupby("date")[["n_200", "n_500"]].sum().sort_index())
        nat["share"] = nat["n_200"] / (nat["n_200"] + nat["n_500"])
        p10 = g.groupby("date")["success_share"].quantile(0.10).sort_index()
        x = pd.to_datetime(nat.index)
        c = PH_COLORS[ph]
        ax.plot(x, nat["share"], color=c, lw=1.8, label="national (volume-weighted)")
        ax.plot(pd.to_datetime(p10.index), p10, color=c, lw=1.0, ls="--", alpha=0.8,
                label="p10 across orgs")
        ax.fill_between(pd.to_datetime(p10.index), p10, 1.0, color=c, alpha=0.10)
        bad = flags[(flags["flag"] == "mostly_failure_orgweek")
                    & (flags["phase"] == ph) & flags["reason"].str.contains(r"\[server\]")]
        if len(bad):
            trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            ax.plot(pd.to_datetime(bad["date"]), np.full(len(bad), 0.03), "|",
                    color=OKABE[3], ms=9, mew=1.2, transform=trans,
                    label="mostly-failure org-week")
        ax.set_ylim(top=1.005)
        ax.set_ylabel("success share\n(200 / (200+500))")
        ax.set_title(f"{PH_ABBR[ph]} — weekly success share (server role)", fontsize=10)
        ax.legend(fontsize=7, loc="lower left", framealpha=0.9)
    axes[-1].set_xlabel("week")
    _date_axis(axes[-1])
    fig.suptitle("HTTP success share: national line, p10 org band, failure rug", y=1.0)
    _save(fig, "n3_quality_success.png")


def fig_semantic(sem: pd.DataFrame, flags: pd.DataFrame) -> None:
    order = sem.sum().sort_values(ascending=False).index.tolist()
    colors = (OKABE + ["#8C8C8C", "#4D4D4D"])[:len(order)]
    x = pd.to_datetime(sem.index)
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.stackplot(x, [sem[c].to_numpy() / 1e9 for c in order], labels=order,
                 colors=colors, alpha=0.9)
    bad = sorted(set(flags.loc[(flags["flag"] == "endpoint_tensor_incomplete")
                               & (flags["phase"] == "transactional-data"), "date"]))
    for i, d in enumerate(bad):
        dd = pd.Timestamp(d)
        # hatch, not a gray fill: a solid gray span both hid the data underneath and read
        # as another stack band next to the gray "misc" category.
        ax.axvspan(dd - pd.Timedelta(days=3.5), dd + pd.Timedelta(days=3.5),
                   facecolor="none", edgecolor="0.25", hatch="///", lw=0.7, zorder=5,
                   label="tensor incomplete" if i == 0 else None)
    ax.set_title("TD weekly server volume by semantic category (flagged weeks hatched)")
    ax.set_xlabel("week")
    ax.set_ylabel("billions of calls / week")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    _date_axis(ax)
    _save(fig, "n4_quality_semantic_mix.png")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Data-quality assessment of the OF "
                                             "transmission network (plan Part 1).")
    ap.add_argument("--no-figures", action="store_true", help="skip PNG rendering")
    ap.add_argument("--tensor-floor-pct", type=float, default=98.0,
                    help="flag org-weeks whose endpoint tensor covers less than this "
                         "share of the institution's own weekly total (mirrors the 2%% "
                         "deviation threshold of check D)")
    ap.add_argument("--failure-floor", type=float, default=0.5,
                    help="flag org-weeks with success_share below this")
    cli = ap.parse_args()
    _setup_logging()

    pair = _load("of_pair_week")
    pt = _load("of_pair_totals")
    org = _load("of_org_week")
    status = _load("of_org_status_week")
    tensor = _load("of_org_endpoint_week")
    evo = _load("api_requests_evolution_panel")
    cat = pd.read_csv(REF / "of_endpoint_catalog.csv", encoding="latin-1")
    log.info("loaded: pair %d, pair_totals %d, org %d, status %d, tensor %d rows",
             len(pair), len(pt), len(org), len(status), len(tensor))

    cov, pt = pair_coverage(pair, pt, load_roster())                    # A1
    recon = reconciliation(pair, org, evo)                              # A2
    tflags = tensor_flags(tensor, org, cli.tensor_floor_pct)            # A3
    succ, fflags = success_share(status, org, cli.failure_floor)        # A4
    flags = pd.concat([tflags, fflags], ignore_index=True)
    sem, poll_share = semantic_mix(tensor, cat, flags)                  # A5
    self_loop_audit(pair, pt)                                           # A6

    atomic_write_outputs(cov, PROC, "net_quality_pair_coverage",
                         sort_cols=["phase"], log=log)
    atomic_write_outputs(recon, PROC, "net_quality_recon_week",
                         sort_cols=["phase", "date"], log=log)
    atomic_write_outputs(succ, PROC, "net_quality_success_share",
                         sort_cols=["phase", "date", "role", "org_id"], log=log)
    atomic_write_outputs(flags, PROC, "net_quality_flags",
                         sort_cols=["flag", "phase", "date"], log=log)

    if not cli.no_figures:
        fig_coverage(pt, recon)
        fig_continuity(pt, cov)
        fig_success(succ, flags)
        fig_semantic(sem, flags)

    # -- headline block (consumed by the report) ---------------------------------
    obs = succ[~succ["succ_imputed"]]
    nat_all = 100 * obs["n_200"].sum() / (obs["n_200"].sum() + obs["n_500"].sum())
    srv = obs[obs["role"] == "server"]
    nat_srv = 100 * srv["n_200"].sum() / (srv["n_200"].sum() + srv["n_500"].sum())
    log.info("HEADLINE realized pairs: " + "; ".join(
        f"{PH_ABBR[r['phase']]} {r['realized_pairs']:,}/{r['possible_pairs']:,} "
        f"({100 * r['realized_share']:.1f}%)" for _, r in cov.iterrows()))
    log.info("HEADLINE continuous-pair volume share: " + "; ".join(
        f"{PH_ABBR[r['phase']]} {100 * r['volume_share_continuous']:.1f}%"
        for _, r in cov.iterrows()))
    log.info("HEADLINE national success rate (all phases/roles, observed): %.2f%% "
             "(server side %.2f%%)", nat_all, nat_srv)
    log.info("HEADLINE TD polling-ish share (consent-mgmt + identity): %.1f%%", poll_share)
    log.info("Done.")


if __name__ == "__main__":
    main()
