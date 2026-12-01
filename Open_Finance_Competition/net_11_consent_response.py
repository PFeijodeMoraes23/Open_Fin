"""net_11_consent_response.py — local projections of data calls on implied new consents.

Author: Pedro Feijo de Moraes

Consent-response exercise (consent_response_handoff_2026-11-30, C3 and C4, as amended in
its Section 8 on 2026-12-01). Exploratory: no paper table, no \\pn key; three PNG figures
with the prefix consent_ in figures/, referenced by nothing under paper/. Reads
net_consent_rx_week (net_10_consent_panel.py). Transactional data only. Sample end
2026-07-31 for this exercise only (NET_ASOF set in this process, as in net_10).

HEADLINE H (amendment A2), log form, for h = 0..26, receiver j, week t:
    log y[t+h] - log y[t-1] = beta_h * asinh(new[t])
        + sum_{l=1..4} gamma_l asinh(new[t-l]) + delta_l (log y[t-l] - log y[t-l-1])
        + a_j + w_t + e
y = calls_data, new = new_org; beta_h is an elasticity (asinh(x) ~ log(2x)). Sample:
calls_data > 0 at t-1 and t+h, rate_rx observed; `n_drop_positivity` counts the
receiver-weeks the positivity condition removes.

SCALED LEVELS (L1, secondary): (y[t+h] - y[t-1]) / k[t-1] on new[t] / k[t-1], the same lags
scaled by k[t-1], k = k52_org, sample k[t-1] > 0 and rate_rx observed; beta_h is additional
data calls per additional implied consent.

Variants (form in brackets; spec labels with _lev are the scaled-levels twins):
L3 [log] shock from new_nat; L4 [log] outcome calls_data_adj, outcomes dated <= 2026-06-26
(succ_share ends there, A6); L5 [log] by category (accounts, cards, credit_detail, poll =
poll_consent + poll_resources); L6 / L6_lev shock x bloc — the three named blocs (5, 2, 7
receivers) are DESCRIPTIVE ONLY (A4): beta and se_cluster, no p-values, descriptive_only = 1;
L7 [log] + receiver linear trends; L8a [log] drops flag_first8 and flag_tensor_bad
receiver-weeks (t-1, t, t+h); L8b [log] outcomes dated <= 2026-06-26; L9a / L9a_lev placebo
horizons -4..-1, base t-5 with the outcome-change lags 5..8 (so the left side is not a
control); L9b [log] reverse: asinh(kcum[t+h] - kcum[t-1]) on the calls shock
log y[t] - log y[t-1], same lags; L10 / L10_lev H and L1 without flag_no_creation_rx
receivers (A3).

Inference: receiver and week fixed effects absorbed by alternating projections
(net_7_gravity._demean_n); standard errors clustered by receiver (net_6_outcomes._ols_cluster),
p from t(G-1); restricted wild cluster bootstrap p, 999 Rademacher draws, null imposed,
receiver clusters (net_7_gravity.boot_p8); Driscoll-Kraay standard errors, Bartlett window
h + 4 weeks (at least 1). A cell with fewer than 20 receivers gets no beta unless it is a
descriptive-only bloc (A4), which gets beta and se_cluster but no p-value.

Output: net_consent_lp (csv + parquet), one row per (spec, outcome, group, h): spec, form,
outcome, shock, group, h, beta, se_cluster, p_cluster, p_boot, se_dk, n_obs, n_rx,
g_clusters, n_drop_positivity, descriptive_only, fe, sample_note. Each spec is checkpointed
under processed/_net11_parts/ so an interrupted run resumes (--fresh starts over).
Figures: consent_lp_h.png (H with placebo), consent_lp_l6.png (L6, log),
consent_lp_l1.png (L1 with placebo).
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("NET_ASOF", "2026-07-31")       # this exercise only (Pedro, 2026-11-30)

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))
sys.path.insert(0, str(HERE))

import matplotlib                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from scipy import stats                               # noqa: E402

from utils import paths                               # noqa: E402
from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_asof                                       # noqa: E402
from net_6_outcomes import _ols_cluster               # noqa: E402
from net_7_gravity import _demean_n, boot_p8          # noqa: E402

PROC = paths.PROCESSED
PARTS = PROC / "_net11_parts"
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"
END, PAPER_END = "2026-07-31", "2026-06-26"
H = list(range(0, 27))
H_PLACEBO = [-4, -3, -2, -1]
LAGS = 4
MIN_RX = 20
REPS, SEED = 999, 42
BLOCS = ["big5", "digital2", "agg", "other"]
DESCRIPTIVE = {"big5", "digital2", "agg"}             # A4
BLOC_LABEL = {"big5": "Big five", "digital2": "Nubank and Mercado Pago",
              "agg": "Aggregators and initiators", "other": "Other receivers"}
FE = ("org_id", "date")
# (spec, form, outcome, horizons) in the order they run: the headline first, L7 last (slow)
JOBS = [("H", "log", "calls_data", H), ("L9a", "log", "calls_data", H_PLACEBO),
        ("L9b", "log", "kcum_org", H), ("L1", "lev", "calls_data", H),
        ("L9a_lev", "lev", "calls_data", H_PLACEBO), ("L6", "log", "calls_data", H),
        ("L6_lev", "lev", "calls_data", H), ("L10", "log", "calls_data", H),
        ("L10_lev", "lev", "calls_data", H), ("L8b", "log", "calls_data", H),
        ("L8a", "log", "calls_data", H), ("L3", "log", "calls_data", H),
        ("L4", "log", "calls_data_adj", H)] + \
    [("L5", "log", o, H) for o in ("calls_accounts", "calls_cards", "calls_credit_detail",
                                    "poll")] + [("L7", "log", "calls_data", H)]
SHOCK = {"log": "asinh(new_org)", "lev": "new_org / k52_org"}

log = logging.getLogger("net_11_consent_response")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")


def load_panel() -> pd.DataFrame:
    p = pd.read_parquet(PROC / "net_consent_rx_week.parquet")
    p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
    p = p[p["date"] <= (net_asof.NET_ASOF or END)]
    p = p.sort_values(["org_id", "date"]).reset_index(drop=True)
    p["t"] = (pd.to_datetime(p["date"]) - pd.Timestamp("2023-01-06")).dt.days // 7
    p["poll"] = p["poll_consent"] + p["poll_resources"]
    for c in ("flag_tensor_bad", "flag_first8"):
        p[c] = p[c].astype(bool)
    return p


def _sh(p: pd.DataFrame, col: str, k: int) -> pd.Series:
    """Value of `col` k weeks AHEAD (k > 0) or behind (k < 0) within the receiver; the grid
    is weekly and complete from entry, and the week-gap check guards that."""
    s = p.groupby("org_id")[col].shift(-k)
    gap = p.groupby("org_id")["t"].shift(-k) - p["t"]
    return s.where(gap == k)


# --------------------------------------------------------------------------- frames
def frame(p: pd.DataFrame, spec: str, form: str, h: int, y: str) -> tuple:
    """(frame, keep, params, note, n_drop_positivity) for one regression."""
    base_spec = spec.replace("_lev", "")
    new, k = ("new_nat", "k52_nat") if base_spec == "L3" else ("new_org", "k52_org")
    placebo = base_spec == "L9a"
    base, lag0 = (-5, 5) if placebo else (-1, 1)
    d = pd.DataFrame({"org_id": p["org_id"], "date": p["date"], "t": p["t"],
                      "bloc": p["bloc"]})
    note = f"NET_ASOF {net_asof.NET_ASOF}; form {form}"
    n_drop = 0
    if base_spec == "L9b":                       # reverse ordering, log form
        ly = np.log(p["calls_data"].where(p["calls_data"] > 0))
        q = p.assign(_ly=ly)
        d["lhs"] = np.arcsinh(_sh(q, "kcum_org", h) - _sh(q, "kcum_org", -1))
        d["shock"] = q["_ly"] - _sh(q, "_ly", -1)
        for l in range(1, LAGS + 1):
            d[f"new_l{l}"] = np.arcsinh(_sh(q, new, -l))
            d[f"dy_l{l}"] = _sh(q, "_ly", -l) - _sh(q, "_ly", -l - 1)
        note += "; reverse: asinh(cumulative implied consents t..t+h) on dlog calls at t"
    elif form == "log":
        q = p.assign(_ly=np.log(p[y].where(p[y] > 0)))
        y_hi, y_lo = _sh(p, y, h), _sh(p, y, base)
        d["lhs"] = _sh(q, "_ly", h) - _sh(q, "_ly", base)
        d["shock"] = np.arcsinh(p[new])
        for l in range(1, LAGS + 1):
            d[f"new_l{l}"] = np.arcsinh(_sh(p, new, -l))
            d[f"dy_l{lag0 + l - 1}"] = (_sh(q, "_ly", -(lag0 + l - 1))
                                        - _sh(q, "_ly", -(lag0 + l)))
        nonpos = y_hi.notna() & y_lo.notna() & ((y_hi <= 0) | (y_lo <= 0))
        d["_nonpos"] = nonpos
        note += "; y > 0 at the base and at t+h"
    else:                                        # scaled levels
        kl = _sh(p, k, -1)
        d["lhs"] = (_sh(p, y, h) - _sh(p, y, base)) / kl
        d["shock"] = p[new] / kl
        for l in range(1, LAGS + 1):
            d[f"new_l{l}"] = _sh(p, new, -l) / kl
            d[f"dy_l{lag0 + l - 1}"] = (_sh(p, y, -(lag0 + l - 1))
                                        - _sh(p, y, -(lag0 + l))) / kl
        d = d[kl > 0]
        note += "; k52 lag > 0"
    if placebo:
        note += "; placebo: base t-5, outcome-change lags 5..8"
    if base_spec != "L3":
        d = d[p.loc[d.index, "rate_rx"].notna()]
        note += "; rate_rx observed"
    if base_spec == "L10":
        d = d[p.loc[d.index, "flag_no_creation_rx"] == 0]
        note += "; without flag_no_creation_rx receivers (A3)"
    if base_spec == "L8a":
        drop = (p["flag_tensor_bad"]
                | _sh(p, "flag_tensor_bad", -1).fillna(False).astype(bool)
                | _sh(p, "flag_tensor_bad", h).fillna(False).astype(bool) | p["flag_first8"])
        d = d[~drop.loc[d.index]]
        note += "; drops first-8-week and flagged-tensor receiver-weeks (t-1, t, t+h)"
    if base_spec in ("L8b", "L4"):
        dh = pd.to_datetime(d["date"]) + pd.to_timedelta(7 * max(h, 0), unit="D")
        d = d[dh <= pd.Timestamp(PAPER_END)]
        note += "; outcomes dated <= 2026-06-26" + (" (succ_share ends there, A6)"
                                                    if base_spec == "L4" else "")
    ctrl = [c for c in d.columns if c.startswith(("new_l", "dy_l"))]
    if base_spec == "L6":
        for b in BLOCS:
            d[f"shock_{b}"] = d["shock"] * (d["bloc"] == b)
        params = [f"shock_{b}" for b in BLOCS]
        d = d.drop(columns="shock")
    else:
        params = ["shock"]
    if base_spec == "L7":
        for o in d["org_id"].unique():
            d[f"tr_{o[:8]}"] = np.where(d["org_id"] == o, d["t"], 0.0)
        ctrl += [c for c in d.columns if c.startswith("tr_")]
        note += "; receiver-specific linear trends"
    keep = params + ctrl
    d = d.replace([np.inf, -np.inf], np.nan)
    if "_nonpos" in d.columns:
        complete = d.drop(columns=["lhs", "_nonpos"]).dropna(subset=keep)
        n_drop = int(d.loc[complete.index, "_nonpos"].sum())
        d = d.drop(columns="_nonpos")
    d = d.dropna(subset=["lhs"] + keep)
    return d.reset_index(drop=True), keep, params, note, n_drop


# --------------------------------------------------------------------------- estimation
def driscoll_kraay(X: np.ndarray, u: np.ndarray, time_idx: np.ndarray, lag: int) -> np.ndarray:
    """Driscoll-Kraay standard errors on demeaned data (Bartlett weights, `lag` weeks)."""
    T = int(time_idx.max()) + 1
    s = np.zeros((T, X.shape[1]))
    for j in range(X.shape[1]):
        s[:, j] = np.bincount(time_idx, weights=X[:, j] * u, minlength=T)
    S = s.T @ s
    for l in range(1, lag + 1):
        G = s[l:].T @ s[:-l]
        S += (1 - l / (lag + 1)) * (G + G.T)
    XtX_inv = np.linalg.pinv(X.T @ X)
    return np.sqrt(np.maximum(np.diag(XtX_inv @ S @ XtX_inv), 0.0))


def estimate(d: pd.DataFrame, keep: list, params: list, h: int) -> list[dict]:
    groups = [pd.factorize(d[c])[0] for c in FE]
    gc = pd.factorize(d["org_id"])[0]
    M = _demean_n(d[["lhs"] + keep].to_numpy(float), groups)
    y, X = M[:, 0], M[:, 1:]
    b, se = _ols_cluster(y, X, gc)
    u = y - X @ b
    tix = pd.factorize(d["date"], sort=True)[0]
    se_dk = driscoll_kraay(X, u, tix, max(h + 4, 1))
    G = int(gc.max()) + 1
    out = []
    for prm in params:
        j = keep.index(prm)
        grp = prm.replace("shock_", "") if prm != "shock" else "all"
        rows = d if prm == "shock" else d[d["bloc"] == grp]
        n_rx = rows["org_id"].nunique()
        desc = grp in DESCRIPTIVE
        r = {"group": grp, "n_obs": len(rows), "n_rx": n_rx, "g_clusters": G,
             "descriptive_only": int(desc)}
        ok = np.isfinite(se[j]) and se[j] > 0
        if desc and ok:                                   # A4: beta and SE only
            r.update(beta=b[j], se_cluster=se[j])
        elif ok and n_rx >= MIN_RX:
            tstat = b[j] / se[j]
            r.update(beta=b[j], se_cluster=se[j], se_dk=se_dk[j],
                     p_cluster=2 * stats.t.sf(abs(tstat), G - 1),
                     p_boot=boot_p8(d, "lhs", keep, prm, FE, "org_id", REPS, SEED))
        out.append(r)
    return out


def run_spec(p: pd.DataFrame, spec: str, form: str, outcome: str, hs: list) -> pd.DataFrame:
    rows = []
    y = "calls_data" if spec == "L9b" else outcome
    for h in hs:
        d, keep, params, note, n_drop = frame(p, spec, form, h, y)
        fe = "receiver + week" + (" + receiver trends" if spec == "L7" else "")
        shock = ("dlog calls_data at t" if spec == "L9b" else
                 "asinh(new_nat)" if spec == "L3" else SHOCK[form])
        if spec.startswith("L6"):
            shock += " x bloc"
        for r in estimate(d, keep, params, h):
            rows.append({"spec": spec, "form": form, "outcome": outcome, "shock": shock,
                         "h": h, "beta": r.get("beta", np.nan),
                         "se_cluster": r.get("se_cluster", np.nan),
                         "p_cluster": r.get("p_cluster", np.nan),
                         "p_boot": r.get("p_boot", np.nan), "se_dk": r.get("se_dk", np.nan),
                         "n_drop_positivity": n_drop, "fe": fe, "sample_note": note,
                         **{k: r[k] for k in ("group", "n_obs", "n_rx", "g_clusters",
                                              "descriptive_only")}})
    return pd.DataFrame(rows)


def run(p: pd.DataFrame, fresh: bool) -> pd.DataFrame:
    if fresh and PARTS.exists():
        shutil.rmtree(PARTS)
    PARTS.mkdir(parents=True, exist_ok=True)
    out = []
    for spec, form, outcome, hs in JOBS:
        part = PARTS / f"{spec}__{outcome}.parquet"
        if part.exists():
            out.append(pd.read_parquet(part))
            log.info("%s %s: from checkpoint", spec, outcome)
            continue
        t0 = time.time()
        df = run_spec(p, spec, form, outcome, hs)
        df.to_parquet(part, index=False)
        out.append(df)
        log.info("%s %s: %d horizons in %.0fs", spec, outcome, len(hs), time.time() - t0)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- figures
def _band(r: pd.DataFrame) -> tuple:
    # same degrees of freedom as p_cluster: t(G - 1), G = clusters in the whole regression
    crit = stats.t.ppf(0.975, (r["g_clusters"] - 1).clip(lower=1))
    return r["beta"] - crit * r["se_cluster"], r["beta"] + crit * r["se_cluster"]


def _fig_with_placebo(lp, specs, ylabel, fname):
    a = lp[lp["spec"].isin(specs) & (lp["group"] == "all")].sort_values("h")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lo, hi = _band(a)
    ax.fill_between(a["h"], lo, hi, color="#0072B2", alpha=0.18, lw=0,
                    label="95 percent band, clustered by receiver")
    ax.plot(a["h"], a["beta"], color="#0072B2", marker="o", ms=3, lw=1.4, label="Estimate")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.axvline(-0.5, color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("Weeks after the consent shock (negative: placebo horizons, base t − 5)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.savefig(FIG / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figures(lp: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    _fig_with_placebo(lp, ["H", "L9a"], "Elasticity of data calls to implied new consents",
                      "consent_lp_h.png")
    _fig_with_placebo(lp, ["L1", "L9a_lev"], "Additional data calls per implied consent",
                      "consent_lp_l1.png")
    b = lp[lp["spec"] == "L6"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = {"big5": "#D55E00", "digital2": "#009E73", "agg": "#CC79A7", "other": "#0072B2"}
    for g in BLOCS:
        r = b[b["group"] == g].sort_values("h")
        if r["beta"].notna().sum() == 0:
            continue
        n = int(r["n_rx"].max())
        if g in DESCRIPTIVE:                     # A4: dashed, no band, no inference
            ax.plot(r["h"], r["beta"], color=colors[g], lw=1.2, ls="--",
                    label=f"{BLOC_LABEL[g]} ({n} receivers, descriptive only)")
        else:
            lo, hi = _band(r)
            ax.fill_between(r["h"], lo, hi, color=colors[g], alpha=0.15, lw=0)
            ax.plot(r["h"], r["beta"], color=colors[g], marker="o", ms=3, lw=1.4,
                    label=f"{BLOC_LABEL[g]} ({n} receivers, 95 percent band)")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xlim(-0.5, 26.5)
    ax.set_xlabel("Weeks after the consent shock")
    ax.set_ylabel("Elasticity of data calls to implied new consents")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.savefig(FIG / "consent_lp_l6.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fresh", action="store_true", help="ignore the spec checkpoints")
    args = ap.parse_args()
    _setup_logging()
    assert net_asof.NET_ASOF == END, (f"run with NET_ASOF={END} (this exercise only); "
                                      f"got {net_asof.NET_ASOF}")
    p = load_panel()
    lp = run(p, args.fresh)
    assert not lp.duplicated(["spec", "outcome", "group", "h"]).any(), "duplicate LP cell"
    inf = lp[lp["descriptive_only"] == 0]
    assert inf.loc[inf["n_rx"] < MIN_RX, "beta"].isna().all(), \
        "a beta with inference is reported for a cell under 20 receivers"
    assert lp.loc[lp["descriptive_only"] == 1, ["p_cluster", "p_boot", "se_dk"]] \
        .isna().all().all(), "a descriptive-only bloc carries a p-value"
    atomic_write_outputs(lp, PROC, "net_consent_lp", ["spec", "outcome", "group", "h"], log)
    figures(lp)
    log.info("net_consent_lp: %d rows; figures consent_lp_h.png, consent_lp_l6.png, "
             "consent_lp_l1.png", len(lp))


if __name__ == "__main__":
    main()
