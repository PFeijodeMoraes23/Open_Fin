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
  A7 Funnels        OPTIONAL (built only if the dashboard funnel scrape has run). The
                    four national conversion funnels as weekly + quarterly panels
                    keyed to the network's phases: `funnel` IS the phase (consents =
                    transactional-data, payment = payment-initiation) and the series'
                    first weeks are exactly net_2_build.PHASE_FIRST_WEEK. Each rate is
                    a SINGLE-STEP ratio; the two consents variants have different
                    denominators (receivers = own intents, transmitters = intents from
                    all receivers at that transmitter) and are never pooled. The funnel
                    now runs PAST the last network week, so overlap is recorded as
                    `in_network_week`, never asserted as containment.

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
    net_funnel_week             date, phase, funnel, variant, rate, in_network_week
    net_funnel_quarter          quarter, phase, funnel, variant, rate_mean, rate_end,
                                n_weeks
    net_funnel_org_quarter      org_id, org_name, quarter, funnel, variant, rate_mean,
                                n_weeks   (only if funnels_org_week is on disk)

Figures (Drafts/Open_Fin/Open_Finance_Competition/figures/):
    n1_quality_coverage.png     cumulative realized pairs (fill curve)
    n2_quality_continuity.png   activity-ratio histogram; count/volume shares by class
    n3_quality_success.png      national success share + p10 band; failure rug marks
    n4_quality_semantic_mix.png TD volume by semantic category, bad weeks shaded
    n22_funnels.png             the four funnel rates + weekly active pairs, one axis

Usage (from Open-Finance/Code/Open_Fin/):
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
import net_asof  # noqa: E402
import net_paper  # noqa: E402
import net_paper_text  # noqa: E402
import net_paper_numbers  # noqa: E402
from net_paper import txt  # noqa: E402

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
FIGS = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 12})
# Okabe-Ito colorblind-safe qualitative palette (same order as make_report.py).
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]

BILATERAL = ["transactional-data", "payment-initiation"]   # open-data has no receivers
PH_COLORS = {"transactional-data": OKABE[0], "payment-initiation": OKABE[1],
             "open-data": OKABE[2]}
PH_ABBR = {"transactional-data": "TD", "payment-initiation": "PI", "open-data": "OD"}
# Plain-word phase names for the paper variants (--paper).
PAPER_PH = {"transactional-data": "Transactional data", "payment-initiation": "Payment initiation",
            "open-data": "Open data"}
CLASSES = ["continuous", "intermittent", "oneshot"]
POLLING_CATS = ["consent-mgmt", "identity"]                # "polling-ish" categories

# Dashboard conversion funnels (optional scrape). `funnel` IS the phase, so the
# mapping is a definition, not a guess; the variants within a phase are DIFFERENT
# objects (different denominators), which is why they get line styles, not a mean.
FUNNEL_PHASE = {"consents": "transactional-data", "payment": "payment-initiation"}
FUNNEL_ORDER = [("consents", "receivers"), ("consents", "transmitters"),
                ("payment", "payments"), ("payment", "automatic-payments")]
FUNNEL_LS = {"receivers": "-", "transmitters": "--",
             "payments": "-", "automatic-payments": "--"}
FUNNEL_LABEL = {
    ("consents", "receivers"): "TD consents / receivers (own intents → own consents)",
    ("consents", "transmitters"): "TD consents / transmitters (intents from ALL "
                                  "receivers at it)",
    ("payment", "payments"): "PI payment funnel (single payments)",
    ("payment", "automatic-payments"): "PI payment funnel (automatic payments)",
}
# Paper legend (2026-12-10): plain wording, TD rates only
FUNNEL_PAPER = {("consents", "receivers"): "Consents over consent intents, at receivers",
                ("consents", "transmitters"): "Consents over consent intents, at transmitters"}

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
    """Load a processed panel (parquet preferred) and normalize `date` to ISO strings.

    Same normalization as check_of_consistency._load: without it, join keys written by
    different scripts (datetime.date vs str) silently fail to overlap.
    """
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            for c in ("date", "first_date", "last_date"):
                if c in df.columns:
                    df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%Y-%m-%d")
            return net_asof.apply(name, df, log)
    log.error("required panel %s missing from %s", name, PROC)
    raise SystemExit(2)


def _load_opt(name: str) -> pd.DataFrame | None:
    """Load a processed panel if present; None (with a log line) if not.

    Same normalization as `_load`, but absence is not fatal. The funnel panels come
    from an OPT-IN dashboard scrape (scrape_4_funnels / scrape_5_funnels_by_institution),
    so a checkout without them must still produce every other panel rather than
    exiting 2 on a missing file.
    """
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            for c in ("date", "first_date", "last_date"):
                if c in df.columns:
                    df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%Y-%m-%d")
            return net_asof.apply(name, df, log)
    log.info("optional panel %s absent - its derived outputs are not built", name)
    return None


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


def _save(fig, fname: str, panels: tuple[str, ...] = ()) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    net_paper_text.apply(fig, fname)                     # Part S: paper only
    path = net_paper.prepare(fig, FIGS, fname, panels)   # FIGS/fname unless --paper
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
    # VINTAGE PIN, not an invariant. These counts move whenever the sample gains
    # weeks, so the assert exists to force a human to look rather than to hold
    # forever. Re-pinned 2026-08-29 after the scrape extended the pair panel from
    # 2026-06-26 to 2026-07-31: TD 1,943 -> 1,964 (+21) and PI 3,105 -> 3,204 (+99)
    # new relationships in five weeks, plus a 90th active TD transmitter and a 56th
    # active PI receiver (one of the five rostered-but-silent initiators started).
    _assert(got == net_asof.pins()["realized"],
            f"realized pairs == {net_asof.pins()['realized']}")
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
    # VINTAGE PINS (see the realized-pairs note above): these grow with the sample.
    # Re-pinned 2026-08-29 when the pair panel extended 2026-06-26 -> 2026-07-31:
    # rows 2,904 -> 3,009 and (phase, institution) self-loop pairs 59 -> 60.
    # The two spot-check anchors below are NOT vintage pins - they assert specific
    # historical cells and must keep holding; if one fires, the dashboard restated
    # history and that is a real finding, not a number to update.
    _assert(len(sl) == net_asof.pins()["self_loop_rows"], f"self-loop rows == {len(sl):,}")
    _assert(n_pairs == net_asof.pins()["self_loop_pairs"], f"self-loop pairs == {n_pairs}")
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
    # VINTAGE PIN - re-pinned 2026-08-29 (was 90.66 on the 2026-06-26 sample). The
    # top-100 share FELL to 90.04 as five weeks added 120 new relationships, i.e.
    # the tail grew faster than the head: mild deconcentration, not a data error.
    _assert(abs(top100 - net_asof.pins()["top100"]) < 0.05,
            f"top-100 pairs = {top100:.2f}% of volume ({net_asof.pins()['top100']})")


# ---------------------------------------------------------------------------
# A7 - dashboard conversion funnels (optional scrape) vs the network's weeks
# ---------------------------------------------------------------------------

def funnel_week(fun: pd.DataFrame, pair: pd.DataFrame) -> pd.DataFrame:
    """`funnels_panel` + phase + whether the network observes that week.

    `funnel` IS the phase: the consents funnel is the transactional-data journey, the
    payment funnel the payment-initiation one, and each series' first week is exactly
    net_2_build.PHASE_FIRST_WEEK for its phase. What is deliberately NOT asserted is
    containment of funnel dates in network dates: the dashboard funnel now runs PAST
    the last pair week, so that check would fail in the direction that means "more
    data", not "missing data". `in_network_week` records the overlap instead.

    The two consents variants are different objects and must never be pooled:
    receivers = consents received / intents requested BY THAT RECEIVER (own numerator
    and denominator); transmitters = consents granted at a transmitter / intents
    initiated by ALL receivers at it (network-aggregated denominator).
    """
    f = fun.copy()
    f["phase"] = f["funnel"].map(FUNNEL_PHASE)
    _assert(not f["phase"].isna().any(),
            "every funnel maps to a bilateral phase (consents=TD, payment=PI)")
    lo, hi = f["rate"].min(), f["rate"].max()
    _assert(bool(f["rate"].between(0, 1).all()),
            f"funnel rate in [0, 1] (observed {lo:.4f}-{hi:.4f})")
    _assert(not f.duplicated(["funnel", "variant", "date"]).any(),
            "one row per (funnel, variant, week) in the funnel panel")
    dow = pd.to_datetime(f["date"]).dt.dayofweek
    _assert(bool((dow == 4).all()), "every funnel week is a Friday anchor")

    net_dates = set(pair["date"])
    f["in_network_week"] = f["date"].isin(net_dates)
    fun_dates = set(f["date"])
    log.info("funnels: %d rows over %d weeks %s..%s vs %d network weeks %s..%s; "
             "%d funnel weeks past the network, %d network weeks with no funnel",
             len(f), len(fun_dates), min(fun_dates), max(fun_dates), len(net_dates),
             min(net_dates), max(net_dates), len(fun_dates - net_dates),
             len(net_dates - fun_dates))

    # Per-series gaps: a missing Friday INSIDE a series' own span is a hole in the
    # dashboard series, and the figure must break the line there, not interpolate.
    for (fn, va), g in f.groupby(["funnel", "variant"]):
        grid = pd.date_range(g["date"].min(), g["date"].max(), freq="W-FRI")
        miss = sorted(set(grid.strftime("%Y-%m-%d")) - set(g["date"]))
        log.info("  %s/%s: %d weeks %s..%s, mean rate %.3f, %d missing Friday(s)%s",
                 fn, va, len(g), g["date"].min(), g["date"].max(), g["rate"].mean(),
                 len(miss), (" " + ", ".join(miss)) if miss else "")

    return f[["date", "phase", "funnel", "variant", "rate", "in_network_week"]]


def funnel_quarter(fw: pd.DataFrame) -> pd.DataFrame:
    """Quarterly funnel rates per (funnel, variant), with n_weeks so partials show.

    Quarter labels use the same expression as net_2_build.aggregate_calendar, so they
    join to net_edges_quarter without a translation step. `n_weeks` is carried because
    a quarter observed for 5 of 13 weeks (2026Q3, the funnel's live edge) has a mean
    that means something different from a full quarter's, and averaging it in silently
    is exactly the mistake this column exists to prevent.
    """
    q = fw.sort_values("date").copy()
    q["quarter"] = pd.PeriodIndex(pd.to_datetime(q["date"]), freq="Q").astype(str)
    out = (q.groupby(["quarter", "phase", "funnel", "variant"], as_index=False)
           .agg(rate_mean=("rate", "mean"), rate_end=("rate", "last"),
                n_weeks=("rate", "size")))
    _assert(not out.duplicated(["quarter", "funnel", "variant"]).any(),
            "one row per (quarter, funnel, variant) in the funnel quarter panel")
    partial = out[out["n_weeks"] < 13]
    log.info("funnel quarters: %d rows over %d quarters (%s..%s); %d partial "
             "(n_weeks < 13): %s", len(out), out["quarter"].nunique(),
             out["quarter"].min(), out["quarter"].max(), len(partial),
             "; ".join(f"{r.funnel}/{r.variant} {r.quarter} n={r.n_weeks}"
                       for r in partial.itertuples(index=False)) or "none")
    return out


def funnel_coverage_flags(fw: pd.DataFrame, pair: pd.DataFrame) -> pd.DataFrame:
    """Network weeks the funnel does not cover, in the shared {date, phase, flag, reason}.

    Per phase, because each funnel starts on its own phase's first week: a PI week
    before 2023-05-26 does not exist, and a TD week is uncovered only if the consents
    funnel misses it.
    """
    rows = []
    for ph in BILATERAL:
        nd = set(pair.loc[pair["phase"] == ph, "date"])
        fd = set(fw.loc[fw["phase"] == ph, "date"])
        for d in sorted(nd - fd):
            rows.append({"date": d, "phase": ph, "flag": "funnel_week_uncovered",
                         "reason": f"{PH_ABBR[ph]} network week {d} has no dashboard "
                                   f"conversion-funnel observation (funnel spans "
                                   f"{min(fd)}..{max(fd)})"})
        log.info("%s funnel coverage: %d/%d network weeks covered, %d flagged; the "
                 "funnel extends %d weeks past the last network week", PH_ABBR[ph],
                 len(nd & fd), len(nd), len(nd - fd), len(fd - nd))
    flags = pd.DataFrame(rows, columns=["date", "phase", "flag", "reason"])
    if not len(flags):
        log.info("funnel_week_uncovered: none emitted - the funnel covers every "
                 "network week in both bilateral phases")
    return flags


def funnel_org_quarter(fo: pd.DataFrame) -> pd.DataFrame | None:
    """Per-institution quarterly funnel rates (optional `funnels_org_week`).

    The institution-filtered dashboard series drop zero-activity weeks, so this panel
    is ragged by construction; n_weeks is the only honest guard against reading a
    one-week institution-quarter as a quarterly rate.

    Two deliberate departures from the `_assert`-and-die house style, both because
    this input is OPTIONAL and written by a scrape that may be running right now:

    * a structural violation (missing column, non-Friday anchor, duplicate key)
      logs an error and returns None — "not built" — instead of taking down the four
      REQUIRED panels with it;
    * rates outside [0, 1] are dropped from the means rather than asserted away.
      scrape_5's docstring once claimed institution-level rates stay inside [0, 1];
      the delivered panel does not (measured 2026-08-27: 95 of 18,393 rows, max 238.5).
      A ratio above 1 is NOT cross-week attribution — that explanation was tested and
      refuted — but a numerator and a denominator drawn from populations the
      organisation filter splits unequally, which is why it shows per institution
      (0.52%) and never nationally (0 of 659). It is therefore not a share and cannot
      enter a mean, while being no reason to lose the rest of the run. The count is
      logged, loudly.
    """
    q = fo.copy()
    missing = [c for c in ("funnel", "variant", "org_id", "org_name", "date", "rate")
               if c not in q.columns]
    bad_dow = int((pd.to_datetime(q["date"], errors="coerce").dt.dayofweek != 4).sum())
    dups = int(q.duplicated(["funnel", "variant", "org_id", "date"]).sum())
    if missing or bad_dow or dups:
        log.error("funnels_org_week fails its shape contract (missing columns %s, "
                  "%d non-Friday weeks, %d duplicate keys) — net_funnel_org_quarter "
                  "NOT built; the required panels are unaffected", missing, bad_dow, dups)
        return None

    out_of_range = ~q["rate"].between(0, 1)
    if out_of_range.any():
        b = q[out_of_range]
        log.warning("funnels_org_week: %d of %d rows (%.2f%%) have rate outside [0, 1] "
                    "(max %.1f, %d orgs, worst %s %s %s) — EXCLUDED from the quarterly "
                    "means: a ratio above 1 is a numerator and a denominator over "
                    "populations the org filter splits unequally, not a share",
                    len(b), len(q),
                    100 * len(b) / len(q), b["rate"].max(), b["org_id"].nunique(),
                    b.loc[b["rate"].idxmax(), "org_name"],
                    b.loc[b["rate"].idxmax(), "funnel"],
                    b.loc[b["rate"].idxmax(), "date"])
        q = q[~out_of_range].copy()
    if not len(q):
        log.error("funnels_org_week has no in-range rows — net_funnel_org_quarter "
                  "NOT built")
        return None
    q["quarter"] = pd.PeriodIndex(pd.to_datetime(q["date"]), freq="Q").astype(str)
    out = (q.groupby(["org_id", "org_name", "quarter", "funnel", "variant"],
                     as_index=False)
           .agg(rate_mean=("rate", "mean"), n_weeks=("rate", "size")))
    out = out[["org_id", "org_name", "quarter", "funnel", "variant",
               "rate_mean", "n_weeks"]]
    log.info("org funnel quarters: %d rows, %d orgs, %d quarters (%s..%s); median "
             "n_weeks %.0f, %d org-quarters with n_weeks < 13", len(out),
             out["org_id"].nunique(), out["quarter"].nunique(), out["quarter"].min(),
             out["quarter"].max(), out["n_weeks"].median(),
             int((out["n_weeks"] < 13).sum()))
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_coverage(pt: pd.DataFrame) -> None:
    """Cumulative realized-pair fill curve, both bilateral phases overlaid.

    The weekly reconciliation series that used to share this figure is still computed
    and stored in net_quality_recon_week; it is simply no longer drawn.
    """
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    if net_paper.is_paper():   # the paper's pair counts exclude self pairs
        pt = pt[pt["transmitter_id"] != pt["receiver_id"]]

    for ph in BILATERAL:
        tp = pt[pt["phase"] == ph]
        fills = (tp.groupby("first_date").size().sort_index().cumsum())
        x = pd.to_datetime(fills.index)
        net_paper.number("n1_quality_coverage.png",
                         f"net.fig.n1.pairs.{PH_ABBR[ph].lower()}", f"{fills.iloc[-1]:,}")
        if ph not in net_paper.phases(BILATERAL):      # paper: TD only (2026-12-10)
            continue
        ax.step(x, fills.values, where="post", color=PH_COLORS[ph], lw=2,
                label=txt(f"{PH_ABBR[ph]} ({fills.iloc[-1]:,} pairs)", PAPER_PH[ph]))
    ax.set_title(txt("Cumulative realized pairs (fill curve)", "Cumulative realized pairs"))
    ax.set_xlabel("Week of the pair's first appearance")
    ax.set_ylabel(txt("Distinct transmitter→receiver pairs",
                      "Pairs of distinct institutions"))
    if not net_paper.is_paper():               # one curve in the paper: no legend
        ax.legend(fontsize=8, loc="upper left")
    _date_axis(ax)
    _save(fig, "n1_quality_coverage.png", ("of_pair_totals",))


def fig_continuity(pt: pd.DataFrame, cov: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    if net_paper.is_paper():   # the paper's pair counts exclude self pairs
        pt = pt[pt["transmitter_id"] != pt["receiver_id"]]

    ax = axes[0]
    phs = net_paper.phases(BILATERAL)     # TD only under --paper (Part I)
    # The pair counts stay registered for both layers, so no existing key disappears
    # when the paper variant stops drawing PI.
    for ph in BILATERAL:
        net_paper.number("n2_quality_continuity.png",
                         f"net.fig.n2.pairs.{PH_ABBR[ph].lower()}",
                         f"{int((pt['phase'] == ph).sum()):,}")
    for ph in phs:
        tp = pt[pt["phase"] == ph]
        # counts, not densities — but the two phases have different pair totals, so the
        # denominator goes in the legend or the reader compares incomparable heights.
        ax.hist(tp["activity_ratio"], bins=40, histtype="step", lw=2,
                color=PH_COLORS[ph],
                label=txt(f"{PH_ABBR[ph]} ({len(tp):,} pairs)", PAPER_PH[ph]))
    ax.set_title(txt("Pair activity ratio (n_weeks / span_weeks)",
                     "(a) Share of a pair's span in which it is active"))
    ax.set_xlabel("Activity ratio (1 = active every week between first and last)")
    ax.set_ylabel("Number of pairs")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    x = np.arange(len(CLASSES))
    width = 0.19
    for i, ph in enumerate(phs):
        row = cov[cov["phase"] == ph].iloc[0]
        tp = pt[pt["phase"] == ph]
        cshare = [100 * (tp["activity_class"] == c).mean() for c in CLASSES]
        vshare = [100 * row[f"volume_share_{c}"] for c in CLASSES]
        if net_paper.is_paper():   # one base for both bars: distinct institutions (R7)
            dist = net_paper_numbers.continuity_distinct(tp)[ph]
            cshare = [100 * dist[c][0] for c in CLASSES]
            vshare = [100 * dist[c][1] for c in CLASSES]
        ax.bar(x + (2 * i - (2 * len(phs) - 1) / 2) * width, cshare, width * 0.92, color=PH_COLORS[ph],
               label=txt(f"{PH_ABBR[ph]} count share", f"{PH_ABBR[ph]}, share of pairs"))
        ax.bar(x + (2 * i - (2 * len(phs) - 1) / 2 + 1) * width, vshare, width * 0.92, color=PH_COLORS[ph],
               alpha=0.55, hatch="//",
               label=txt(f"{PH_ABBR[ph]} volume share", f"{PH_ABBR[ph]}, share of volume"))
    ax.set_xticks(x, [txt(c, c.replace("oneshot", "one-shot")) for c in CLASSES])
    ax.set_xlabel(txt("Continuity class (continuous ≥0.95 activity ratio; one-shot ≤2 weeks)",
                      "Continuity class"))
    ax.set_ylabel(txt("% of the phase's pairs / % of its volume", "Percent"))
    ax.set_ylim(0, 105)
    ax.set_title(txt("Continuity classes: counts vs volume",
                     "(b) Continuity classes, by count and by volume"))
    ax.legend(fontsize=7.5)
    _save(fig, "n2_quality_continuity.png", ("of_pair_totals", "net_quality_pair_coverage"))


def fig_success(succ: pd.DataFrame, flags: pd.DataFrame) -> None:
    obs = succ[(~succ["succ_imputed"]) & (succ["role"] == "server")]
    # Under --paper, transactional data only (Pedro 2026-12-10, "only the TD matters for
    # the paper"); this ends the Part K exemption for n1, n3 and n22.
    phases = net_paper.phases(["transactional-data", "payment-initiation", "open-data"])
    fig, axes = plt.subplots(len(phases), 1,
                             figsize=(11, 7.6 if len(phases) > 1 else 4.2),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, ph in zip(axes, phases):
        g = obs[obs["phase"] == ph]
        nat = (g.groupby("date")[["n_200", "n_500"]].sum().sort_index())
        nat["share"] = nat["n_200"] / (nat["n_200"] + nat["n_500"])
        p10 = g.groupby("date")["success_share"].quantile(0.10).sort_index()
        x = pd.to_datetime(nat.index)
        c = PH_COLORS[ph]
        ax.plot(x, nat["share"], color=c, lw=1.8, label="National (volume-weighted)")
        ax.plot(pd.to_datetime(p10.index), p10, color=c, lw=1.0, ls="--", alpha=0.8,
                label=txt("p10 across orgs", "10th percentile across institutions"))
        ax.fill_between(pd.to_datetime(p10.index), p10, 1.0, color=c, alpha=0.10)
        bad = flags[(flags["flag"] == "mostly_failure_orgweek")
                    & (flags["phase"] == ph) & flags["reason"].str.contains(r"\[server\]")]
        if len(bad):
            trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            ax.plot(pd.to_datetime(bad["date"]), np.full(len(bad), 0.03), "|",
                    color=OKABE[3], ms=9, mew=1.2, transform=trans,
                    label=txt("Mostly-failure org-week",
                              "Institution-week with mostly failed calls"))
        ax.set_ylim(top=1.005)
        ax.set_ylabel(txt("Success share\n(200 / (200+500))", "Success share"))
        name = f"{PH_ABBR[ph]} (open-data)" if ph == "open-data" else PH_ABBR[ph]
        letter = "abc"[phases.index(ph)]
        ax.set_title(txt(f"{name} — weekly success share (server role)",
                         f"({letter}) {PAPER_PH.get(ph, name)}" if len(phases) > 1
                         else ""), fontsize=10)
        if len(phases) > 1:
            ax.legend(fontsize=7, loc="lower left", framealpha=0.9)
        else:                                  # one panel: legend above, off the data
            ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                      ncol=3, frameon=False)
    axes[-1].set_xlabel("Week")
    _date_axis(axes[-1])
    fig.suptitle("HTTP success share: national line, p10 org band, failure rug", y=1.0)
    _save(fig, "n3_quality_success.png", ("net_quality_success_share",))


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
                   label=txt("Tensor incomplete", "Endpoint breakdown incomplete")
                   if i == 0 else None)
    ax.set_title(txt("TD weekly server volume by semantic category (flagged weeks hatched)",
                     "Transactional data, weekly calls by information type"))
    ax.set_xlabel("Week")
    ax.set_ylabel(txt("Billions of calls / week", "Billions of calls per week"))
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    _date_axis(ax)
    _save(fig, "n4_quality_semantic_mix.png", ("of_org_endpoint_week",))


def fig_semantic_paper(tensor: pd.DataFrame, flags: pd.DataFrame) -> None:
    """n4 under --paper (Appendix A.3, 2026-12-10): national weekly calls by kind of data
    (net_21's of_endpoint_kind.csv) and consent management, stacked; flagged weeks
    hatched as in the report version."""
    import net_23_layer_types as n23
    kinds = pd.read_csv(REF / "of_endpoint_kind.csv",
                        encoding="utf-8")
    fig, ax = plt.subplots(figsize=(11, 5.0))
    n23.draw_kinds(ax, tensor, kinds)
    bad = sorted(set(flags.loc[(flags["flag"] == "endpoint_tensor_incomplete")
                               & (flags["phase"] == "transactional-data"), "date"]))
    for i, d in enumerate(bad):
        dd = pd.Timestamp(d)
        ax.axvspan(dd - pd.Timedelta(days=3.5), dd + pd.Timedelta(days=3.5),
                   facecolor="none", edgecolor="0.25", hatch="///", lw=0.7, zorder=5,
                   label="Endpoint breakdown incomplete" if i == 0 else None)
    n23.legend(ax, 4)
    _date_axis(ax)
    _save(fig, "n4_quality_semantic_mix.png", ("of_org_endpoint_week",))


def fig_funnels(fw: pd.DataFrame, pair: pd.DataFrame) -> None:
    """n22 - the dashboard's conversion funnels against the network's weekly traffic.

    Two stacked panels on one weekly axis. Top: the four national rates, colored by
    phase and separated by line style within a phase - each series is reindexed onto
    its own complete Friday grid so a missing dashboard week BREAKS the line instead
    of being interpolated across (automatic-payments has three such holes). Bottom:
    distinct active pairs per week, self-loops excluded per the weights doctrine, so
    the funnel can be read against the traffic it is supposed to be feeding. The span
    observed by only one of the two sources is hatched across both panels.
    """
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.35, 1]})

    ax = axes[0]
    gap_marked = False
    for fn, va in FUNNEL_ORDER:
        if FUNNEL_PHASE[fn] not in net_paper.phases(BILATERAL):
            continue
        g = fw[(fw["funnel"] == fn) & (fw["variant"] == va)].sort_values("date")
        if not len(g):
            continue
        s = pd.Series(g["rate"].to_numpy(), index=pd.to_datetime(g["date"]))
        # Reindex onto the complete Friday grid: the NaNs ARE the visible breaks.
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="W-FRI"))
        n_gap = int(s.isna().sum())
        lab = (txt(FUNNEL_LABEL[(fn, va)], FUNNEL_PAPER.get((fn, va), ""))
               + (txt(f" [{n_gap} wk missing]") if n_gap else ""))
        c = PH_COLORS[FUNNEL_PHASE[fn]]
        ax.plot(s.index, s.to_numpy(), color=c, ls=FUNNEL_LS[va], lw=1.7, alpha=0.95,
                label=lab)
        # An observation with a hole on BOTH sides has no segment to draw and would
        # otherwise vanish from a line plot (automatic-payments' 2024-04-12 opener).
        lone = s.notna() & s.shift(1).isna() & s.shift(-1).isna()
        if lone.any():
            ax.plot(s.index[lone], s[lone].to_numpy(), "o", color=c, ms=3.2, zorder=6)
        if n_gap:
            # A dotted rule + a bottom rug at each hole, so "the line stops here" is
            # legible at print size and cannot be misread as a dip to zero.
            miss = s.index[s.isna()]
            for d in miss:
                ax.axvline(d, color="0.55", ls=":", lw=0.8, zorder=1)
            lab_gap = "Missing dashboard week (line breaks, not interpolated)"
            ax.plot(miss, np.full(len(miss), 0.02), "x", color="0.25", ms=6, mew=1.3,
                    zorder=6, label=None if gap_marked else lab_gap)
            gap_marked = True
    ax.set_ylim(0, 1.18)                       # headroom for the two-column legend
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Single-step conversion rate")
    ax.set_title(txt("Dashboard conversion funnels, national weekly rates - the two "
                     "consents variants have different denominators and are not "
                     "comparable to each other",
                     "(a) Consent conversion rates"),
                 fontsize=9.5)

    ax = axes[1]
    noloop = pair[pair["transmitter_id"] != pair["receiver_id"]]
    for ph in BILATERAL:
        g = noloop[noloop["phase"] == ph].groupby("date").size().sort_index()
        ax.plot(pd.to_datetime(g.index), g.to_numpy(), color=PH_COLORS[ph], lw=1.7,
                label=txt(f"{PH_ABBR[ph]} active pairs (last week {g.iloc[-1]:,})",
                          PAPER_PH[ph]))
        net_paper.number("n22_funnels.png",
                         f"net.fig.n22.active_pairs_last.{PH_ABBR[ph].lower()}",
                         f"{g.iloc[-1]:,}")
        if ph not in net_paper.phases(BILATERAL):
            ax.lines[-1].remove()              # counted for the macro, not drawn
    ax.set_ylabel(txt("Active pairs / week\n(self-loops excluded)",
                      "Active pairs per week\n(distinct institutions)"))
    ax.set_xlabel("Week")
    ax.set_title(txt("Network traffic on the same axis: distinct transmitter→receiver "
                     "pairs observed per week",
                     "(b) Pairs of distinct institutions active each week"), fontsize=9.5)
    if not net_paper.is_paper():               # one series in the paper: no legend
        ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)

    # One-source spans: hatch, not fill, so the series underneath stay readable.
    fd, nd = set(fw["date"]), set(pair["date"])
    for only, lab in ((fd - nd, "Funnel only (past the last network week)"),
                      (nd - fd, "Network only (no funnel week)")):
        if not only:
            continue
        lo = pd.Timestamp(min(only)) - pd.Timedelta(days=3.5)
        hi = pd.Timestamp(max(only)) + pd.Timedelta(days=3.5)
        for i, a in enumerate(axes):
            a.axvspan(lo, hi, facecolor="none", edgecolor="0.30", hatch="///", lw=0.7,
                      zorder=5, label=lab if i == 0 else None)
    # Upper left, not lower: the bottom strip of this panel is the missing-week rug.
    axes[0].legend(fontsize=7, loc="upper left", ncol=2, framealpha=0.92)

    _date_axis(axes[-1])
    _save(fig, "n22_funnels.png", ("net_funnel_week", "of_pair_week"))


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
    ap.add_argument("--paper", action="store_true",
                    help="draw the paper variants into figures/paper/ (net_paper.py); "
                         "writes no panel")
    cli = ap.parse_args()
    _setup_logging()
    net_paper.set_paper(cli.paper, "net_1_quality.py")
    # Under --paper nothing is stored: the panels stay as the last report run left them.
    _write = (lambda *a, **k: None) if cli.paper else atomic_write_outputs

    pair = _load("of_pair_week")
    pt = (net_asof.pair_totals(pair) if net_asof.NET_ASOF else _load("of_pair_totals"))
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

    # A7 — the funnel scrape is opt-in, so every funnel output degrades to "not
    # built" rather than aborting the run that produces the other four panels.
    fun = _load_opt("funnels_panel")
    fw = funnel_week(fun, pair) if fun is not None and len(fun) else None
    fq = funnel_quarter(fw) if fw is not None else None
    ufl = funnel_coverage_flags(fw, pair) if fw is not None else None
    # The org scrape may literally be writing this file while we read it, so its
    # whole branch is contained: any failure here costs the optional panel, nothing else.
    try:
        fo = _load_opt("funnels_org_week")
        foq = funnel_org_quarter(fo) if fo is not None and len(fo) else None
    except Exception as exc:                                # optional stage, contained
        log.warning("optional org funnel panel unusable (%s) — not built", exc)
        foq = None

    flags = pd.concat([tflags, fflags] + ([ufl] if ufl is not None and len(ufl) else []),
                      ignore_index=True)
    sem, poll_share = semantic_mix(tensor, cat, flags)                  # A5
    self_loop_audit(pair, pt)                                           # A6

    _write(cov, PROC, "net_quality_pair_coverage",
                         sort_cols=["phase"], log=log)
    _write(recon, PROC, "net_quality_recon_week",
                         sort_cols=["phase", "date"], log=log)
    _write(succ, PROC, "net_quality_success_share",
                         sort_cols=["phase", "date", "role", "org_id"], log=log)
    _write(flags, PROC, "net_quality_flags",
                         sort_cols=["flag", "phase", "date"], log=log)
    if fw is not None:
        _write(fw, PROC, "net_funnel_week",
                             sort_cols=["funnel", "variant", "date"], log=log)
        _write(fq, PROC, "net_funnel_quarter",
                             sort_cols=["funnel", "variant", "quarter"], log=log)
    if foq is not None:
        _write(foq, PROC, "net_funnel_org_quarter",
                             sort_cols=["funnel", "variant", "org_id", "quarter"], log=log)

    if not cli.no_figures:
        # identity unless --paper; under it, the sidecar records how far each panel runs
        pt = net_paper.seen(pt, "of_pair_totals", "last_date")
        net_paper.seen(cov, "net_quality_pair_coverage")
        net_paper.seen(succ, "net_quality_success_share")
        net_paper.seen(tensor, "of_org_endpoint_week")
        pair = net_paper.cut(pair, "of_pair_week")
        if fw is not None:
            fw = net_paper.cut(fw, "net_funnel_week")     # 2026-12-10: ends with the sample
        fig_coverage(pt)
        fig_continuity(pt, cov)
        fig_success(succ, flags)
        if net_paper.is_paper():
            fig_semantic_paper(net_paper.cut(tensor, "of_org_endpoint_week"), flags)
        else:
            fig_semantic(sem, flags)
        if fw is not None:
            fig_funnels(fw, pair)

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
    if fw is not None:
        last = fw[fw["date"] == fw["date"].max()]
        log.info("HEADLINE funnel conversion, week %s: " + "; ".join(
            f"{r.funnel}/{r.variant} {100 * r.rate:.1f}%%" for r in last.itertuples()),
            fw["date"].max())
    log.info("Done.")


if __name__ == "__main__":
    main()
