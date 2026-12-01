"""net_13_consent_stock.py — stock elasticity of data calls and long horizons (exploratory).

Author: Pedro Feijo de Moraes

Round 2 of consent_response_handoff_2026-11-30 (task C6, Pedro 2026-12-01). Transactional data
only; reads net_consent_rx_week and net_consent_national_week (net_10) and of_endpoint_week.
Sample end 2026-07-31 for this exercise only (NET_ASOF set in this process); the national
endpoint series end on 2026-06-26. No paper table, no \\pn key.

C6a  long differences, h in {4, 13, 26, 52}:
         log y[t] - log y[t-h] = theta_h (log k52[t] - log k52[t-h]) + w_t (+ a_j) + e
     y = calls_data, k52 = k52_org. theta_h is the elasticity of data calls to the implied
     consent stock. With receiver effects, a_j in a difference is a receiver trend. Sample:
     flag_no_creation_rx == 0, y > 0 and k52 > 0 at both ends, age_weeks >= 52 + h (the
     52-week window full at both ends). Variants: outcomes by category (accounts, cards,
     credit_detail, poll = poll_consent + poll_resources); k52_nat for k52_org;
     non-overlapping differences (t on a grid of step h); paper sample (t <= 2026-06-26).
     National benchmark: the same long differences of log national data calls on log
     active consents (client), OLS with a constant and Newey-West errors (h lags),
     overlapping; no proxy involved.
C6b  H and L10 of net_11 extended to h = 27..60 (the 12-month consent life).
C6c  expiry: (i) asinh(intents) on its lags 1..4 and lag 52; (ii) log y[t+56] - log y[t+48]
     on asinh(new_org[t]) with four lags of asinh(new_org) and of dlog y; both with receiver
     and week effects. Renewals (endpoint 112) by six-month window ending in March and
     September: national (of_endpoint_week), all receivers, and receivers kept
     (flag_no_creation_rx == 0).

Inference: receiver clusters (net_6_outcomes._ols_cluster, p from t(G-1)); restricted wild
cluster bootstrap (net_7_gravity.boot_p8, 999 draws). Cells with fewer than 20 receivers
are descriptive only (beta and SE, no p-value), as in net_11 (A4).

Outputs (csv + parquet, paths.PROCESSED): net_consent_stock (spec, variant, fe, outcome, h,
theta, se_cluster, p_cluster, p_boot, n_obs, n_rx, descriptive_only, note) and
net_consent_renewals (scope, window_end, renewals). Figure: figures/consent_stock_theta.png.
"""
from __future__ import annotations

import logging
import os
import sys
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
import net_11_consent_response as lp                  # noqa: E402  (frame, estimate, _sh)
from net_6_outcomes import _ols_cluster               # noqa: E402
from net_7_gravity import _demean_n, boot_p8          # noqa: E402

PROC = paths.PROCESSED
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"
END, PAPER_END = "2026-07-31", "2026-06-26"
HS = [4, 13, 26, 52]
MIN_RX, REPS, SEED = 20, 999, 42

log = logging.getLogger("net_13_consent_stock")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")


def ols_fe(d: pd.DataFrame, ycol: str, xcols: list, fe: tuple, param: str) -> dict:
    """theta, clustered SE, p from t(G-1), wild cluster bootstrap p, with the 20-receiver
    rule (descriptive_only below it)."""
    groups = [pd.factorize(d[c])[0] for c in fe]
    gc = pd.factorize(d["org_id"])[0]
    M = _demean_n(d[[ycol] + xcols].to_numpy(float), groups)
    b, se = _ols_cluster(M[:, 0], M[:, 1:], gc)
    j = xcols.index(param)
    G = int(gc.max()) + 1
    r = {"theta": b[j], "se_cluster": se[j], "n_obs": len(d), "n_rx": G,
         "descriptive_only": int(G < MIN_RX), "p_cluster": np.nan, "p_boot": np.nan}
    if G >= MIN_RX and np.isfinite(se[j]) and se[j] > 0:
        r["p_cluster"] = 2 * stats.t.sf(abs(b[j] / se[j]), G - 1)
        r["p_boot"] = boot_p8(d, ycol, xcols, param, fe, "org_id", REPS, SEED)
    return r


# --------------------------------------------------------------------------- C6a
def long_diff(p: pd.DataFrame, h: int, y: str, k: str, nonoverlap: bool,
              paper: bool) -> pd.DataFrame:
    yl, kl = _sh_log(p, y, -h), _sh_log(p, k, -h)
    d = pd.DataFrame({"org_id": p["org_id"], "date": p["date"], "t": p["t"],
                      "dly": np.log(p[y].where(p[y] > 0)) - yl,
                      "dlk": np.log(p[k].where(p[k] > 0)) - kl})
    keep = (p["flag_no_creation_rx"] == 0) & (p["age_weeks"] >= 52 + h)
    d = d[keep]
    if nonoverlap:
        d = d[(d["t"] % h) == 0]
    if paper:
        d = d[d["date"] <= PAPER_END]
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=["dly", "dlk"]) \
        .reset_index(drop=True)


def _sh_log(p: pd.DataFrame, col: str, k: int) -> pd.Series:
    s = lp._sh(p, col, k)
    return np.log(s.where(s > 0))


def c6a(p: pd.DataFrame) -> list:
    rows = []
    variants = [("baseline", "calls_data", "k52_org", False, False)] + \
        [(f"outcome {o}", o, "k52_org", False, False)
         for o in ("calls_accounts", "calls_cards", "calls_credit_detail", "poll")] + \
        [("k52_nat", "calls_data", "k52_nat", False, False),
         ("non-overlapping", "calls_data", "k52_org", True, False),
         ("paper sample", "calls_data", "k52_org", False, True)]
    for name, y, k, nonov, paper in variants:
        for h in HS:
            d = long_diff(p, h, y, k, nonov, paper)
            for fe_name, fe in (("week", ("date",)), ("week + receiver", ("org_id", "date"))):
                if d.empty:
                    continue
                r = ols_fe(d, "dly", ["dlk"], fe, "dlk")
                rows.append({"spec": "C6a", "variant": name, "fe": fe_name, "outcome": y,
                             "h": h, **r, "note": f"stock {k}; flag_no_creation_rx == 0; "
                             f"age_weeks >= 52 + h"})
        log.info("C6a %s done", name)
    return rows


def national(n: pd.DataFrame) -> list:
    s = n[(n["date"] <= PAPER_END)].set_index("date").sort_index()
    ly, la = np.log(s["calls_data"]), np.log(s["active_client"])
    rows = []
    for h in HS:
        dy, dx = (ly - ly.shift(h)).dropna(), (la - la.shift(h)).dropna()
        z = pd.concat([dy.rename("y"), dx.rename("x")], axis=1).dropna()
        X = np.column_stack([np.ones(len(z)), z["x"].to_numpy()])
        b = np.linalg.lstsq(X, z["y"].to_numpy(), rcond=None)[0]
        u = z["y"].to_numpy() - X @ b
        S = (X * u[:, None]).T @ (X * u[:, None])
        for l in range(1, h + 1):
            G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None])
            S += (1 - l / (h + 1)) * (G + G.T)
        XtXi = np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(XtXi @ S @ XtXi))
        rows.append({"spec": "C6a national", "variant": "national benchmark",
                     "fe": "none (constant)", "outcome": "national calls_data", "h": h,
                     "theta": b[1], "se_cluster": se[1], "n_obs": len(z), "n_rx": np.nan,
                     "descriptive_only": 0,
                     "p_cluster": 2 * stats.norm.sf(abs(b[1] / se[1])), "p_boot": np.nan,
                     "note": "log national data calls on log active consents (client), "
                             "Newey-West SE with h lags (in se_cluster), to 2026-06-26"})
    return rows


# --------------------------------------------------------------------------- C6b, C6c
def c6b(p: pd.DataFrame) -> list:
    rows = []
    for spec in ("H", "L10"):
        for h in range(27, 61):
            d, keep, params, note, nd = lp.frame(p, spec, "log", h, "calls_data")
            for r in lp.estimate(d, keep, params, h):
                rows.append({"spec": f"C6b {spec}", "variant": "log form, h 27-60",
                             "fe": "receiver + week", "outcome": "calls_data", "h": h,
                             "theta": r.get("beta", np.nan),
                             "se_cluster": r.get("se_cluster", np.nan),
                             "p_cluster": r.get("p_cluster", np.nan),
                             "p_boot": r.get("p_boot", np.nan), "n_obs": r["n_obs"],
                             "n_rx": r["n_rx"], "descriptive_only": int(r["n_rx"] < MIN_RX),
                             "note": note + "; theta is beta_h of net_11"})
        log.info("C6b %s done", spec)
    return rows


def c6c(p: pd.DataFrame) -> list:
    rows = []
    q = p[p["flag_no_creation_rx"] == 0].copy()
    q["a_int"] = np.arcsinh(q["intents"])
    d = pd.DataFrame({"org_id": q["org_id"], "date": q["date"], "y": q["a_int"]})
    lags = [1, 2, 3, 4, 52]
    for l in lags:
        d[f"l{l}"] = np.arcsinh(lp._sh(q, "intents", -l))
    d = d.dropna().reset_index(drop=True)
    xs = [f"l{l}" for l in lags]
    for prm in ("l52", "l1"):
        r = ols_fe(d, "y", xs, ("org_id", "date"), prm)
        rows.append({"spec": "C6c expiry (i)", "variant": f"coefficient on {prm}",
                     "fe": "receiver + week", "outcome": "asinh(intents)", "h": np.nan,
                     **r, "note": "asinh creations on lags 1-4 and 52; "
                                  "flag_no_creation_rx == 0"})
    ly = np.log(q["calls_data"].where(q["calls_data"] > 0))
    q = q.assign(_ly=ly)
    d = pd.DataFrame({"org_id": q["org_id"], "date": q["date"],
                      "y": lp._sh(q, "_ly", 56) - lp._sh(q, "_ly", 48),
                      "shock": np.arcsinh(q["new_org"])})
    for l in range(1, 5):
        d[f"new_l{l}"] = np.arcsinh(lp._sh(q, "new_org", -l))
        d[f"dy_l{l}"] = lp._sh(q, "_ly", -l) - lp._sh(q, "_ly", -l - 1)
    d = d[q["rate_rx"].notna().values].replace([np.inf, -np.inf], np.nan).dropna() \
        .reset_index(drop=True)
    xs = ["shock"] + [c for c in d.columns if c.startswith(("new_l", "dy_l"))]
    r = ols_fe(d, "y", xs, ("org_id", "date"), "shock")
    rows.append({"spec": "C6c expiry (ii)", "variant": "log y[t+56] - log y[t+48]",
                 "fe": "receiver + week", "outcome": "calls_data", "h": 52, **r,
                 "note": "on asinh(new_org[t]) with four lags; flag_no_creation_rx == 0"})
    return rows


def renewals(p: pd.DataFrame) -> pd.DataFrame:
    e = pd.read_csv(PROC / "of_endpoint_week.csv")
    e = e[(e["phase"] == "transactional-data") & (e["role"] == "client")
          & (e["endpoint_id"] == 112)]
    e["date"] = pd.to_datetime(e["date"]).dt.strftime("%Y-%m-%d")
    ends = pd.date_range("2023-09-30", "2026-03-31", freq="6ME")
    rows = []
    for end in ends:
        lo, hi = (end - pd.DateOffset(months=6)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        m = (p["date"] > lo) & (p["date"] <= hi)
        rows += [
            {"scope": "national (of_endpoint_week)", "window_end": hi,
             "renewals": float(e.loc[(e["date"] > lo) & (e["date"] <= hi), "total"].sum())},
            {"scope": "all receivers", "window_end": hi,
             "renewals": float(p.loc[m, "renew"].sum())},
            {"scope": "receivers kept (flag_no_creation_rx == 0)", "window_end": hi,
             "renewals": float(p.loc[m & (p["flag_no_creation_rx"] == 0), "renew"].sum())}]
    return pd.DataFrame(rows)


def figure(st: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    a = st[(st["spec"] == "C6a") & (st["variant"] == "baseline")]
    nat = st[st["spec"] == "C6a national"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    xs = {h: i for i, h in enumerate(HS)}
    for off, (fe, col) in zip((-0.15, 0.15), (("week", "#0072B2"),
                                              ("week + receiver", "#D55E00"))):
        r = a[a["fe"] == fe].sort_values("h")
        x = np.array([xs[h] for h in r["h"]]) + off
        crit = stats.t.ppf(0.975, (r["n_rx"] - 1).clip(lower=1))
        inf = r["descriptive_only"] == 0
        ax.errorbar(x[inf], r["theta"][inf], yerr=(crit * r["se_cluster"])[inf], fmt="o",
                    color=col, capsize=3, label=f"Receivers, {fe} effects (95 percent)")
        if (~inf).any():
            ax.plot(x[~inf], r["theta"][~inf], "o", mfc="white", color=col,
                    label=f"Receivers, {fe} effects (under 20 receivers, descriptive)")
    ax.plot([xs[h] for h in nat["h"]], nat["theta"], "s", color="#555555",
            label="National benchmark (active consents)")
    ax.axhline(1, color="#999999", lw=0.8, ls="--")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks(range(len(HS)), [f"{h} weeks" for h in HS])
    ax.set_xlabel("Length of the difference")
    ax.set_ylabel("Elasticity of data calls to the consent stock")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              frameon=False)
    fig.savefig(FIG / "consent_stock_theta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _setup_logging()
    assert net_asof.NET_ASOF == END, f"run with NET_ASOF={END}; got {net_asof.NET_ASOF}"
    p = lp.load_panel()
    n = pd.read_parquet(PROC / "net_consent_national_week.parquet")
    n["date"] = pd.to_datetime(n["date"]).dt.strftime("%Y-%m-%d")
    rows = c6a(p) + national(n) + c6c(p) + c6b(p)
    st = pd.DataFrame(rows)[["spec", "variant", "fe", "outcome", "h", "theta", "se_cluster",
                             "p_cluster", "p_boot", "n_obs", "n_rx", "descriptive_only",
                             "note"]]
    assert st.loc[st["descriptive_only"] == 1, ["p_cluster", "p_boot"]].isna().all().all(), \
        "a descriptive-only cell carries a p-value"
    atomic_write_outputs(st, PROC, "net_consent_stock", ["spec", "variant", "fe", "h"], log)
    atomic_write_outputs(renewals(p), PROC, "net_consent_renewals", ["scope", "window_end"],
                         log)
    figure(st)
    log.info("net_consent_stock: %d rows", len(st))


if __name__ == "__main__":
    main()
