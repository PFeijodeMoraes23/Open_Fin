"""net_14_consent_paper.py — paper-sample runs of the consent analysis (Section 7 of the paper).

Author: Pedro Feijo de Moraes

Round 3 of consent_response_handoff_2026-11-30 (P1, P2, P5; Pedro 2026-12-01). The consent
analysis enters the paper, so everything here runs on the PAPER SAMPLE: weeks to 2026-06-26,
NET_ASOF at its default (this script fixes it to 2026-06-26 before any import, so the
exercise default of net_11/net_12/net_13 cannot leak in). The July extension stays in the
exploratory outputs. Transactional data only.

It reuses the code of the exploratory scripts, so the paper numbers come from the same
estimators: net_11 (local projections H, L10, L9a, L9b), net_12 (panel VAR with bootstrap
bands), net_13 (long differences, national benchmark, expiry test (i)). flag_no_creation_rx
is recomputed on the paper sample (share of a receiver's weeks with data calls in which
intents == 0, above 0.25).

Outputs (csv + parquet, paths.PROCESSED; new names):
    net_consent_paper       long: block, spec, variant, fe, outcome, ordering, impulse,
                            response, h, est, se, p_cluster, p_boot, lo, hi, n_obs, n_rx,
                            descriptive_only, note
    net_consent_paper_keys  key, value, kind, source — registered by make_network_report.py
Figures: figures/n24_consent_response.png (report) and figures/paper/n24_consent_response.png
(paper variant, no title inside the image; sidecar entry via net_paper.prepare).

R2 (2026-12-01): panel (a) draws a 95 percent bootstrap band for Z1 (restricted wild cluster
bootstrap on receivers, percentile-t, 999 draws; rows block "lpz_band"). `--band-only` adds
the band to the stored results and redraws the figure without re-estimating anything else.

B1 (handoff 2026-12-05, Round 2, 2026-12-07): every bootstrap p-value and the band come from
net_boot (through net_7_gravity.boot_p8 and boot_band), which re-projects the bootstrap
outcome on the receiver and week effects. The week effects cross the receiver clusters.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

os.environ["NET_ASOF"] = "2026-06-26"                 # the paper sample (round 3)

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
import net_paper                                      # noqa: E402
import net_11_consent_response as lp                  # noqa: E402
import net_12_consent_pvar as pv                      # noqa: E402
import net_13_consent_stock as st                     # noqa: E402
import net_boot                                       # noqa: E402  (R2 band, B1)

PROC = paths.PROCESSED
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"
PAPER_END = "2026-06-26"
HK = [0, 1, 4, 13, 26]
SH = [4, 13, 26, 52]
FNAME = "n24_consent_response.png"

log = logging.getLogger("net_14_consent_paper")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")


def panel() -> pd.DataFrame:
    p = lp.load_panel()                               # cut to NET_ASOF = 2026-06-26
    assert p["date"].max() <= PAPER_END
    obs = p[~p["flag_no_tensor"].astype(bool) & (p["calls_data"] > 0)]
    sz = (obs["intents"] == 0).groupby(obs["org_id"]).mean()
    p["share_zero_intent"] = p["org_id"].map(sz)
    p["flag_no_creation_rx"] = (p["share_zero_intent"] > 0.25).astype(int)
    return p


def lp_rows(p: pd.DataFrame) -> list:
    rows = []
    for spec, hs in (("H", range(0, 27)), ("L9a", range(-4, 0)), ("L9b", range(0, 27)),
                     ("L10", range(0, 27))):
        for h in hs:
            d, keep, params, note, nd = lp.frame(p, spec, "log", h, "calls_data")
            for r in lp.estimate(d, keep, params, h):
                rows.append({"block": "lp", "spec": spec, "fe": "receiver + week",
                             "outcome": "kcum_org" if spec == "L9b" else "calls_data",
                             "h": h, "est": r.get("beta", np.nan),
                             "se": r.get("se_cluster", np.nan),
                             "p_cluster": r.get("p_cluster", np.nan),
                             "p_boot": r.get("p_boot", np.nan), "n_obs": r["n_obs"],
                             "n_rx": r["n_rx"], "g_clusters": r["g_clusters"],
                             "descriptive_only": 0, "note": note})
        log.info("LP %s done", spec)
    return rows


def _nw_ols(y: np.ndarray, x: np.ndarray, lag: int) -> tuple:
    """OLS of y on (1, x): slope and its Newey-West SE (Bartlett, `lag`)."""
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    s = X * u[:, None]
    S = s.T @ s
    for l in range(1, lag + 1):
        G = s[l:].T @ s[:-l]
        S += (1 - l / (lag + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    return b[1], float(np.sqrt((XtXi @ S @ XtXi)[1, 1]))


def national_mbb(n: pd.DataFrame, h: int, reps: int = 999, seed: int = 42) -> tuple:
    """13.1: national long difference (log data calls on log active consents, h weeks), no
    clusters: moving block bootstrap of the regression observations, blocks of max(13, h)
    weeks, percentile-t with the Newey-West statistic. Returns (p for eta = 0, p for eta = 1)."""
    s = n[n["date"] <= PAPER_END].set_index("date").sort_index()
    ly, la = np.log(s["calls_data"]), np.log(s["active_client"])
    z = pd.concat([(ly - ly.shift(h)).rename("y"), (la - la.shift(h)).rename("x")],
                  axis=1).dropna()
    y, x = z["y"].to_numpy(), z["x"].to_numpy()
    b, se = _nw_ols(y, x, h)
    L, T = max(13, h), len(y)
    rng = np.random.default_rng(seed)
    starts = np.arange(T - L + 1)
    t_star = []
    for _ in range(reps):
        idx = np.concatenate([np.arange(s0, s0 + L) for s0 in
                              rng.choice(starts, size=int(np.ceil(T / L)))])[:T]
        bs, ses = _nw_ols(y[idx], x[idx], h)
        if ses > 0:
            t_star.append((bs - b) / ses)          # centred on the sample estimate
    t_star = np.abs(np.array(t_star))
    out = []
    for b0 in (0.0, 1.0):
        t_obs = abs((b - b0) / se)
        out.append(float((1 + (t_star >= t_obs).sum()) / (1 + len(t_star))))
    return out[0], out[1]


def stock_rows(p: pd.DataFrame) -> list:
    rows = []
    variants = [("data calls", "calls_data", ("date",), "week"),
                ("data calls", "calls_data", ("org_id", "date"), "week + receiver"),
                ("account data", "calls_accounts", ("date",), "week"),
                ("card data", "calls_cards", ("date",), "week"),
                ("consent polling", "poll", ("date",), "week")]
    for name, y, fe, fe_name in variants:
        for h in SH:
            d = st.long_diff(p, h, y, "k52_org", False, False)
            r = st.ols_fe(d, "dly", ["dlk"], fe, "dlk")
            # 13.1: test of proportionality, eta = 1, as a zero coefficient on dlk for the
            # outcome dly - dlk (same restricted wild cluster bootstrap, null imposed)
            p_one = np.nan
            if not r["descriptive_only"]:
                p_one = st.ols_fe(d.assign(dly1=d["dly"] - d["dlk"]), "dly1", ["dlk"], fe,
                                  "dlk")["p_boot"]
            rows.append({"block": "stock", "spec": "C6a", "variant": name, "fe": fe_name,
                         "outcome": y, "h": h, "est": r["theta"], "se": r["se_cluster"],
                         "p_cluster": r["p_cluster"], "p_boot": r["p_boot"],
                         "p_boot_one": p_one, "n_obs": r["n_obs"], "n_rx": r["n_rx"],
                         "descriptive_only": r["descriptive_only"],
                         "note": "flag_no_creation_rx == 0; age_weeks >= 52 + h"})
    n = pd.read_parquet(PROC / "net_consent_national_week.parquet")
    n["date"] = pd.to_datetime(n["date"]).dt.strftime("%Y-%m-%d")
    for r in st.national(n):
        pb0, pb1 = national_mbb(n, int(r["h"]))
        rows.append({"block": "stock", "spec": "C6a national", "variant": "national series",
                     "fe": "none (constant)", "outcome": "national calls_data", "h": r["h"],
                     "est": r["theta"], "se": r["se_cluster"], "p_cluster": r["p_cluster"],
                     "p_boot": pb0, "p_boot_one": pb1, "n_obs": r["n_obs"], "n_rx": np.nan,
                     "descriptive_only": 0,
                     "note": r["note"] + "; p_boot: moving block bootstrap, blocks of "
                             "max(13, h) weeks, percentile-t with the Newey-West statistic"})
    for r in st.c6c(p):
        if r["spec"] == "C6c expiry (i)":
            rows.append({"block": "expiry", "spec": r["spec"], "variant": r["variant"],
                         "fe": r["fe"], "outcome": r["outcome"], "h": np.nan,
                         "est": r["theta"], "se": r["se_cluster"],
                         "p_cluster": r["p_cluster"], "p_boot": r["p_boot"],
                         "n_obs": r["n_obs"], "n_rx": r["n_rx"],
                         "descriptive_only": r["descriptive_only"], "note": r["note"]})
    log.info("stock and expiry done")
    return rows


def var_rows() -> tuple:
    d = pv.build_sample()
    assert d["date"].max() <= PAPER_END
    out, fv, meta = pv.pvar(d)
    rows = [{"block": "var", "spec": "VAR(4)", "ordering": r.ordering, "impulse": r.impulse,
             "response": r.response, "h": r.h, "est": r.irf, "lo": r.lo, "hi": r.hi,
             "n_obs": meta["n_obs"].iloc[0], "n_rx": meta["n_rx"].iloc[0],
             "descriptive_only": 0, "note": meta["note"].iloc[0]}
            for r in out.itertuples(index=False)]
    log.info("VAR done: %d receiver-weeks, %d receivers", meta["n_obs"].iloc[0],
             meta["n_rx"].iloc[0])
    return rows, fv, meta


# --------------------------------------------------------------------------- round 5
# Round 5 (Pedro 2026-12-01): with 20 percent zero-consent weeks, coefficients on asinh(c)
# or log(1 + c) depend on the units of c (Chen and Roth 2024; Bellemare and Wichman 2020).
# The headline separates zero weeks: ell = log c if c > 0 else 0, d = 1{c == 0}.
def _z_frame(p: pd.DataFrame, spec: str, h: int, lags: int = 4) -> pd.DataFrame:
    """Z1 / Z2 / Z1L frames (lhs, shock = ell[t], controls d[t] and lags 1-4 of ell, d and
    dlog y; Z1L uses base t-5 and outcome-change lags 5..8, as L9a)."""
    c = p["new_org"]
    q = p.assign(_ell=np.where(c > 0, np.log(c.where(c > 0)), 0.0),
                 _d=(c == 0).astype(float),
                 _ly=np.log(p["calls_data"].where(p["calls_data"] > 0)))
    q.loc[c.isna(), ["_ell", "_d"]] = np.nan
    base, lag0 = (-5, 5) if spec in ("Z1L", "Z2L") else (-1, 1)
    d = pd.DataFrame({"org_id": q["org_id"], "date": q["date"], "bloc": q["bloc"],
                      "lhs": lp._sh(q, "_ly", h) - lp._sh(q, "_ly", base),
                      "shock": q["_ell"], "d0": q["_d"]})
    for l in range(1, lags + 1):
        d[f"ell_l{l}"] = lp._sh(q, "_ell", -l)
        d[f"d_l{l}"] = lp._sh(q, "_d", -l)
        d[f"dy_l{lag0 + l - 1}"] = (lp._sh(q, "_ly", -(lag0 + l - 1))
                                    - lp._sh(q, "_ly", -(lag0 + l)))
    if spec in ("Z2", "Z2L"):
        d = d[q["flag_no_creation_rx"] == 0]
    return d


def _logc_frame(p: pd.DataFrame, spec: str, h: int, keep_rows: pd.MultiIndex) -> pd.DataFrame:
    """ZV / ZR on the VAR sample: log c[t] (ZV shock) or dlog y[t] (ZR shock); lags 1-4 of
    log c and dlog y. ZR's outcome is log of the sum of c from t to t+h (kcum differences;
    a week with a missing rate adds nothing, as in L9b)."""
    q = p.assign(_lc=np.log(p["new_org"].where(p["new_org"] > 0)),
                 _ly=np.log(p["calls_data"].where(p["calls_data"] > 0)))
    d = pd.DataFrame({"org_id": q["org_id"], "date": q["date"], "bloc": q["bloc"]})
    dly = q["_ly"] - lp._sh(q, "_ly", -1)
    if spec == "ZV":
        d["lhs"] = lp._sh(q, "_ly", h) - lp._sh(q, "_ly", -1)
        d["shock"] = q["_lc"]
    else:
        cum = lp._sh(q, "kcum_org", h) - lp._sh(q, "kcum_org", -1)
        d["lhs"] = np.log(cum.where(cum > 0))
        d["shock"] = dly
    for l in range(1, 5):
        d[f"lc_l{l}"] = lp._sh(q, "_lc", -l)
        d[f"dy_l{l}"] = lp._sh(q, "_ly", -l) - lp._sh(q, "_ly", -l - 1)
    idx = pd.MultiIndex.from_frame(d[["org_id", "date"]])
    return d[idx.isin(keep_rows)]


def _zc_frame(p: pd.DataFrame, form: str, h: int) -> pd.DataFrame:
    """ZC: H with the shock and its lags in asinh(c), asinh(c/100) or log(1+c)."""
    f = {"asinh": np.arcsinh, "asinh_hund": lambda x: np.arcsinh(x / 100.0),
         "log1p": np.log1p}[form]
    q = p.assign(_t=f(p["new_org"]), _ly=np.log(p["calls_data"].where(p["calls_data"] > 0)))
    d = pd.DataFrame({"org_id": q["org_id"], "date": q["date"], "bloc": q["bloc"],
                      "lhs": lp._sh(q, "_ly", h) - lp._sh(q, "_ly", -1), "shock": q["_t"]})
    for l in range(1, 5):
        d[f"s_l{l}"] = lp._sh(q, "_t", -l)
        d[f"dy_l{l}"] = lp._sh(q, "_ly", -l) - lp._sh(q, "_ly", -l - 1)
    return d


def _fit(d: pd.DataFrame, h: int, boot: bool = True) -> dict:
    d = d.replace([np.inf, -np.inf], np.nan)
    keep = ["shock"] + [c for c in d.columns
                        if c not in ("org_id", "date", "bloc", "lhs", "shock")]
    d = d.dropna(subset=["lhs"] + keep).reset_index(drop=True)
    if not boot:                                 # ZC reports b and SE only
        lp.boot_p8 = (lambda *a, **k: np.nan)  # noqa: E731  (restored by round5)
    r = lp.estimate(d, keep, ["shock"], h)[0]
    return {"est": r.get("beta", np.nan), "se": r.get("se_cluster", np.nan),
            "p_cluster": r.get("p_cluster", np.nan), "p_boot": r.get("p_boot", np.nan),
            "n_obs": r["n_obs"], "n_rx": r["n_rx"], "g_clusters": r["g_clusters"]}


def round5(p: pd.DataFrame) -> tuple:
    rows = []
    kept = set(p.loc[p["flag_no_creation_rx"] == 0, "org_id"])
    dv = pv.build_sample(c_form="log", keep_orgs=kept)
    vrows = pd.MultiIndex.from_frame(dv[["org_id", "date"]])
    for spec, hs in (("Z1", range(0, 27)), ("Z2", range(0, 27)), ("Z1L", range(-4, 0)),
                     ("Z2L", range(-4, 0))):
        for h in hs:
            rows.append({"block": "lpz", "spec": spec, "h": h, **_fit(_z_frame(p, spec, h), h),
                         "note": "log c with zero indicator; rate observed; y > 0 at base and t+h"})
    for spec in ("ZV", "ZR"):
        for h in range(0, 27):
            rows.append({"block": "lpz", "spec": spec, "h": h,
                         **_fit(_logc_frame(p, spec, h, vrows), h),
                         "note": "VAR sample: no-creation receivers out; c > 0 in t-4..t; "
                                 "y > 0 in t-5..t"})
    for lags in (2, 8):                          # 13.1: lag robustness of Z1 (reply only)
        for h in HK:
            rows.append({"block": "lpz", "spec": f"Z1 lags{lags}", "h": h,
                         **_fit(_z_frame(p, "Z1", h, lags), h),
                         "note": f"Z1 with {lags} lags of ell, d and dlog y"})
    log.info("round 5 Z, ZV, ZR done")
    boot_saved = lp.boot_p8
    for form in ("asinh", "asinh_hund", "log1p"):
        for h in HK:
            rows.append({"block": "lpc", "spec": f"ZC {form}", "h": h,
                         **_fit(_zc_frame(p, form, h), h, boot=False),
                         "note": "H with the shock and its lags in this transformation"})
    lp.boot_p8 = boot_saved
    out, fv, meta = pv.pvar(dv)
    for r in out.itertuples(index=False):
        rows.append({"block": "varz", "spec": "VZ", "ordering": r.ordering,
                     "impulse": r.impulse, "response": r.response, "h": r.h, "est": r.irf,
                     "lo": r.lo, "hi": r.hi, "n_obs": meta["n_obs"].iloc[0],
                     "n_rx": meta["n_rx"].iloc[0], "note": "z = (log c, dlog y); VAR sample"})
    log.info("round 5 VZ done: %d receiver-weeks, %d receivers", meta["n_obs"].iloc[0],
             meta["n_rx"].iloc[0])
    return rows, fv, meta, dv


def keys5(res: pd.DataFrame, p: pd.DataFrame, fv: pd.DataFrame, meta: pd.DataFrame,
          dv: pd.DataFrame) -> list:
    k, src = [], "net_14_consent_paper round 5 (paper sample, to 2026-06-26)"

    def add(key, value, kind):
        k.append({"key": f"net.consent.td.{key}", "value": float(value), "kind": kind,
                  "source": src})

    def g(block, spec, h, col):
        x = res[(res["block"] == block) & (res["spec"] == spec) & (res["h"] == h)]
        return x[col].iloc[0]
    # share of receiver-weeks with an observed rate that have c == 0 (the brief's 20.5 percent;
    # on the Z1 estimation sample at h = 0 it is lower, reported in the reply)
    o = p[p["rate_rx"].notna()]
    add("lpz.zero_share", (o["new_org"] == 0).mean(), "share")
    o2 = o[o["flag_no_creation_rx"] == 0]
    add("lpz_excl.zero_share", (o2["new_org"] == 0).mean(), "share")
    for pre, spec in (("lpz", "Z1"), ("lpz_excl", "Z2"), ("lpz_var", "ZV"), ("lpz_rev", "ZR")):
        for h in HK:
            add(f"{pre}.h{h}.b", g("lpz", spec, h, "est"), "real")
            add(f"{pre}.h{h}.se", g("lpz", spec, h, "se"), "real")
            add(f"{pre}.h{h}.p_boot", g("lpz", spec, h, "p_boot"), "real")
    add("lpz.n_obs", g("lpz", "Z1", 0, "n_obs"), "count")
    add("lpz.n_rx", g("lpz", "Z1", 0, "n_rx"), "count")
    add("lpz.lead.p_boot_min", res[(res["block"] == "lpz") & (res["spec"] == "Z1L")]["p_boot"]
        .min(), "real")
    for pre, spec in (("lpz", "Z1L"), ("lpz_excl", "Z2L")):   # handoff 2026-12-01, T1
        for h in (-1, -2, -3, -4):
            add(f"{pre}.lead.hm{-h}.b", g("lpz", spec, h, "est"), "real")
            add(f"{pre}.lead.hm{-h}.p_boot", g("lpz", spec, h, "p_boot"), "real")
    for pre, form in (("lp_asinh_hund", "ZC asinh_hund"), ("lp_log1p", "ZC log1p")):
        for h in HK:                             # not in the tables (13.1); the draft cites h0
            add(f"{pre}.h{h}.b", g("lpc", form, h, "est"), "real")
            add(f"{pre}.h{h}.se", g("lpc", form, h, "se"), "real")
    for lags in (2, 8):                          # 13.1: lag robustness (reply only)
        for h in HK:
            add(f"lpz_lag{lags}.h{h}.b", g("lpz", f"Z1 lags{lags}", h, "est"), "real")
            add(f"lpz_lag{lags}.h{h}.p_boot", g("lpz", f"Z1 lags{lags}", h, "p_boot"), "real")
    m = meta.iloc[0]
    add("varz.n_obs", m["n_obs"], "count")
    add("varz.n_rx", m["n_rx"], "count")
    add("varz.weeks_per_rx", m["n_obs"] / m["n_rx"], "real")
    add("varz.stability", m["stability"], "real")
    add("varz.corr_u", m["corr_u"], "real")
    add("varz.persist_c1", m["A1_cc"], "real")
    add("varz.share_kept", m["n_obs"] / g("lpz", "Z2", 0, "n_obs"), "share")
    cross = pd.concat([fv.loc[fv["response"] == "c", "share_calls"],
                       fv.loc[fv["response"] == "g", "share_consents"]])
    add("varz.fevd_max", cross.max(), "share")
    v = res[res["block"] == "varz"]

    def irf(order, imp, resp):
        return v[(v["ordering"] == order) & (v["impulse"] == imp)
                 & (v["response"] == resp)].set_index("h")
    paths = {"c_y": irf("consents first", "c", "logy"), "y_c": irf("calls first", "g", "c"),
             "c_c": irf("consents first", "c", "c")}
    for name, x in paths.items():
        for h in HK:
            add(f"varz.irf.{name}.h{h}.b", x.loc[h, "est"], "real")
            add(f"varz.irf.{name}.h{h}.lo", x.loc[h, "lo"], "real")
            add(f"varz.irf.{name}.h{h}.hi", x.loc[h, "hi"], "real")
    ycf = irf("consents first", "g", "c")
    add("varz.irf.y_c_consfirst.n_excl_zero",
        int(((ycf.loc[1:26, "lo"] > 0) | (ycf.loc[1:26, "hi"] < 0)).sum()), "count")
    yc, cc = paths["y_c"], irf("calls first", "c", "c")
    add("varz.irf.y_c.ratio_check",
        float(((yc.loc[1:26, "est"] - yc.loc[0, "est"] * cc.loc[1:26, "est"]).abs()
               / abs(yc.loc[0, "est"])).max()), "real")
    return k


def keys(res: pd.DataFrame, p: pd.DataFrame, fv: pd.DataFrame, meta: pd.DataFrame) -> list:
    k, src = [], "net_14_consent_paper (paper sample, to 2026-06-26)"

    def add(key, value, kind):
        k.append({"key": f"net.consent.td.{key}", "value": float(value), "kind": kind,
                  "source": src})

    q = pd.read_parquet(PROC / "net_consent_quality.parquet")
    r = q[q["check"] == "1_stock_ratio_k52_org"].set_index("date")["value"].sort_index()
    r = r[r.index <= PAPER_END]
    add("proxy.stock_ratio.median2024", r[r.index >= "2024-01-05"].median(), "real")
    add("proxy.stock_ratio.last", r.loc[PAPER_END], "real")
    add("proxy.no_creation_rx", p.drop_duplicates("org_id")["flag_no_creation_rx"].sum(),
        "count")
    d0 = lp.frame(p, "H", "log", 0, "calls_data")[0]
    klag = lp._sh(p, "k52_org", -1)
    fs = (p["new_org"] / klag).where(klag > 0)
    fs = pd.Series(fs.values, index=pd.MultiIndex.from_frame(p[["org_id", "date"]]))
    add("proxy.flow_share_median",
        fs.reindex(pd.MultiIndex.from_frame(d0[["org_id", "date"]])).median(), "share")

    def one(spec, h, col):
        x = res[(res["block"] == "lp") & (res["spec"] == spec) & (res["h"] == h)]
        return x[col].iloc[0]
    for h in HK:
        add(f"lp.h{h}.b", one("H", h, "est"), "real")
        add(f"lp.h{h}.se", one("H", h, "se"), "real")
        add(f"lp.h{h}.p_boot", one("H", h, "p_boot"), "real")
    add("lp.n_obs", one("H", 0, "n_obs"), "count")
    add("lp.n_rx", one("H", 0, "n_rx"), "count")
    add("lp_excl.h0.b", one("L10", 0, "est"), "real")
    add("lp_excl.h0.p_boot", one("L10", 0, "p_boot"), "real")
    add("lp_rev.h0.b", one("L9b", 0, "est"), "real")
    add("lp_rev.h0.p_boot", one("L9b", 0, "p_boot"), "real")

    m = meta.iloc[0]
    add("var.persist_c1", m["A1_cc"], "real")
    cross = pd.concat([fv.loc[fv["response"] == "c", "share_calls"],
                       fv.loc[fv["response"] == "g", "share_consents"]])
    add("var.fevd_max", cross.max(), "share")
    add("var.weeks_per_rx", m["n_obs"] / m["n_rx"], "real")
    add("var.stability", m["stability"], "real")
    add("var.corr_u", m["corr_u"], "real")
    add("var.n_obs", m["n_obs"], "count")
    add("var.n_rx", m["n_rx"], "count")

    def sv(variant, fe, h, col):
        x = res[(res["block"] == "stock") & (res["variant"] == variant) & (res["fe"] == fe)
                & (res["h"] == h)]
        return x[col].iloc[0]
    for h in SH:
        add(f"stock.h{h}.b", sv("data calls", "week", h, "est"), "real")
        add(f"stock.h{h}.se", sv("data calls", "week", h, "se"), "real")
        if h != 52:
            add(f"stock.h{h}.p_boot", sv("data calls", "week", h, "p_boot"), "real")
        add(f"stock_fe.h{h}.b", sv("data calls", "week + receiver", h, "est"), "real")
        add(f"stock_fe.h{h}.se", sv("data calls", "week + receiver", h, "se"), "real")
    add("stock.h52.rx", sv("data calls", "week", 52, "n_rx"), "count")
    # 13.1 / 13.2: proportionality tests and a bootstrap p beside every printed coefficient
    for pre, variant, fe in (("stock", "data calls", "week"),
                             ("stock_fe", "data calls", "week + receiver"),
                             ("stock_accounts", "account data", "week"),
                             ("stock_cards", "card data", "week")):
        for h in SH:
            if pre in ("stock_accounts", "stock_cards"):
                add(f"{pre}.h{h}.b", sv(variant, fe, h, "est"), "real")                     if h != 26 else None
                if h != 52:
                    add(f"{pre}.h{h}.p_boot", sv(variant, fe, h, "p_boot"), "real")
            if pre == "stock_fe" and h != 52:
                add(f"{pre}.h{h}.p_boot", sv(variant, fe, h, "p_boot"), "real")
            if h != 52:
                add(f"{pre}.h{h}.p_boot_one", sv(variant, fe, h, "p_boot_one"), "real")
    add("stock_nat.h4.b", sv("national series", "none (constant)", 4, "est"), "real")
    for h in SH:
        add(f"stock_nat.h{h}.p_boot", sv("national series", "none (constant)", h, "p_boot"),
            "real")
        add(f"stock_nat.h{h}.p_boot_one",
            sv("national series", "none (constant)", h, "p_boot_one"), "real")
    add("stock_poll.h26.b", sv("consent polling", "week", 26, "est"), "real")
    add("stock_accounts.h26.b", sv("account data", "week", 26, "est"), "real")
    add("stock_cards.h26.b", sv("card data", "week", 26, "est"), "real")
    for h in (13, 26, 52):
        add(f"stock_nat.h{h}.b", sv("national series", "none (constant)", h, "est"), "real")
        add(f"stock_nat.h{h}.se", sv("national series", "none (constant)", h, "se"), "real")
    e = res[(res["block"] == "expiry") & (res["variant"] == "coefficient on l52")].iloc[0]
    add("expiry.lag52.b", e["est"], "real")
    add("expiry.lag52.p_boot", e["p_boot"], "real")
    return k


# --------------------------------------------------------------------------- R2 band
def boot_band(d: pd.DataFrame, reps: int = lp.REPS, seed: int = lp.SEED) -> dict:
    """95 percent band for the shock coefficient of a Z frame: restricted wild cluster
    bootstrap on receivers (Rademacher, null imposed), percentile-t, from
    net_boot.boot_wcr_band (handoff 2026-12-05, Round 2, B1: the bootstrap outcome is
    re-projected on the receiver and week effects, which it was not until 2026-12-07).
    net_7_gravity.boot_p8 delegates to the same scheme with the same seed, so the p-value
    computed here must equal the stored p_boot (checked by the caller). Band: b +/- q * se,
    q the interpolated 95th percentile of |t*|, so the band excludes zero when p_boot <
    0.05, up to ties and the interpolation."""
    d = d.replace([np.inf, -np.inf], np.nan)
    keep = ["shock"] + [c for c in d.columns
                        if c not in ("org_id", "date", "bloc", "lhs", "shock")]
    d = d.dropna(subset=["lhs"] + keep).reset_index(drop=True)
    return net_boot.boot_wcr_band(d, "lhs", keep, "shock", lp.FE, "org_id", reps, seed)


def band_rows(p: pd.DataFrame) -> list:
    rows = []
    for spec, hs in (("Z1", range(0, 27)), ("Z1L", range(-4, 0))):
        for h in hs:
            r = boot_band(_z_frame(p, spec, h))
            rows.append({"block": "lpz_band", "spec": spec, "h": h, **r,
                         "note": "95 percent band: restricted wild cluster bootstrap on "
                                 "receivers, percentile-t, 999 draws"})
    log.info("R2 bootstrap band done (%d horizons)", len(rows))
    return rows


def _check_band(res: pd.DataFrame) -> None:
    """The band's p-value must reproduce the stored bootstrap p (same draws)."""
    z = res[(res["block"] == "lpz") & res["spec"].isin(["Z1", "Z1L"])].set_index(["spec", "h"])
    bd = res[res["block"] == "lpz_band"].set_index(["spec", "h"])
    gap = float((bd["p_boot"] - z.loc[bd.index, "p_boot"]).abs().max())
    gb = float((bd["est"] - z.loc[bd.index, "est"]).abs().max())
    assert gap < 1e-12 and gb < 1e-10, f"band does not reproduce lpz (p gap {gap}, b gap {gb})"
    log.info("check OK: band p-values and coefficients reproduce Z1/Z1L at %d horizons",
             len(bd))


def save_figures(res: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig = draw(res, paper=False)
    fig.savefig(FIG / FNAME, dpi=150, bbox_inches="tight")
    plt.close(fig)
    net_paper.set_paper(True, "net_14_consent_paper.py")
    rx = pd.read_parquet(PROC / "net_consent_rx_week.parquet")
    rx["date"] = pd.to_datetime(rx["date"]).dt.strftime("%Y-%m-%d")
    net_paper.seen(rx[rx["date"] <= PAPER_END], "net_consent_rx_week")
    fig = draw(res, paper=True)
    out = net_paper.prepare(fig, FIG, FNAME, ("net_consent_rx_week",))
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw(res: pd.DataFrame, paper: bool):
    """Round 5 figure n24: (a) Z1 with band and leads, Z2 dashed; (b) VZ in both orderings."""
    z = res[res["block"] == "lpz"]
    a = z[z["spec"].isin(["Z1", "Z1L"])].sort_values("h")
    a2 = z[z["spec"].isin(["Z2", "Z2L"])].sort_values("h")
    v = res[res["block"] == "varz"]
    va = v[(v["ordering"] == "consents first") & (v["impulse"] == "c")
           & (v["response"] == "logy")].sort_values("h")
    vb = v[(v["ordering"] == "calls first") & (v["impulse"] == "g")
           & (v["response"] == "c")].sort_values("h")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    bd = res[(res["block"] == "lpz_band") & res["spec"].isin(["Z1", "Z1L"])].sort_values("h")
    if len(bd):                                  # R2: bootstrap band (bootstrap-only rule)
        assert list(bd["h"]) == list(a["h"]), "band horizons differ from the estimates"
        ax1.fill_between(bd["h"], bd["lo"], bd["hi"], color="#0072B2", alpha=0.18, lw=0,
                         label="95 percent bootstrap band")
    else:                                        # older outputs without the band rows
        crit = stats.t.ppf(0.975, (a["g_clusters"] - 1).clip(lower=1))
        ax1.fill_between(a["h"], a["est"] - crit * a["se"], a["est"] + crit * a["se"],
                         color="#0072B2", alpha=0.18, lw=0,
                         label="95 percent band, clustered by receiver")
    ax1.plot(a["h"], a["est"], color="#0072B2", marker="o", ms=3, lw=1.4,
             label="All receivers")
    ax1.plot(a2["h"], a2["est"], color="#D55E00", lw=1.4, ls="--",
             label="Receivers with their own intents")
    ax1.axvline(-0.5, color="#999999", lw=0.8, ls=":")
    ax1.set_title("(a) Data calls after new consents", fontsize=10)
    ax1.set_ylabel("Response of log data calls")
    ax2.fill_between(va["h"], va["lo"], va["hi"], color="#0072B2", alpha=0.15, lw=0)
    ax2.plot(va["h"], va["est"], color="#0072B2", lw=1.4,
             label="Log data calls to a consent shock, consents first")
    ax2.fill_between(vb["h"], vb["lo"], vb["hi"], color="#009E73", alpha=0.15, lw=0)
    ax2.plot(vb["h"], vb["est"], color="#009E73", lw=1.4,
             label="Log new consents to a call shock, calls first")
    ax2.set_title("(b) Both orderings, weeks with new consents", fontsize=10)
    ax2.set_ylabel("Response (95 percent bootstrap bands)")
    for ax in (ax1, ax2):
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xlabel("Weeks after the shock")
        ax.set_xlim(-4.5, 26.5)
        ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    if not paper:
        fig.suptitle("Consents and data calls: responses on the paper sample (to 2026-06-26)",
                     fontsize=11)
    fig.tight_layout()
    return fig


COLS = ["block", "spec", "variant", "fe", "outcome", "ordering", "impulse", "response",
        "h", "est", "se", "p_cluster", "p_boot", "p_boot_one", "lo", "hi", "n_obs", "n_rx",
        "g_clusters", "descriptive_only", "note"]
SORT = ["block", "spec", "variant", "fe", "ordering", "impulse", "response", "h"]


def main() -> None:
    _setup_logging()
    assert net_asof.NET_ASOF == PAPER_END, f"paper sample expected, got {net_asof.NET_ASOF}"
    if "--band-only" in sys.argv:
        # R2: add the bootstrap band to the STORED results and redraw n24; the keys file
        # and every other row are left as they are
        p = panel()
        res = pd.read_parquet(PROC / "net_consent_paper.parquet")
        res = res[res["block"] != "lpz_band"]
        res = pd.concat([res, pd.DataFrame(band_rows(p))], ignore_index=True)
        res = res.reindex(columns=COLS)
        _check_band(res)
        atomic_write_outputs(res, PROC, "net_consent_paper", SORT, log)
        save_figures(res)
        log.info("net_consent_paper: %d rows (band added); figures %s redrawn", len(res), FNAME)
        return
    p = panel()
    log.info("paper sample: %d receiver-weeks, %d receivers, to %s; no-creation receivers %d",
             len(p), p["org_id"].nunique(), p["date"].max(),
             int(p.drop_duplicates("org_id")["flag_no_creation_rx"].sum()))
    vr, fv, meta = var_rows()
    r5, fv5, meta5, dv5 = round5(p)
    res = pd.DataFrame(lp_rows(p) + stock_rows(p) + vr + r5 + band_rows(p))
    res = res.reindex(columns=COLS)
    assert res.loc[res["descriptive_only"] == 1, ["p_cluster", "p_boot"]].isna().all().all()
    _check_band(res)
    kd = pd.DataFrame(keys(res, p, fv, meta) + keys5(res, p, fv5, meta5, dv5))
    assert not kd["key"].duplicated().any() and kd["value"].notna().all(), "bad key set"
    atomic_write_outputs(res, PROC, "net_consent_paper", SORT, log)
    atomic_write_outputs(kd, PROC, "net_consent_paper_keys", ["key"], log)
    save_figures(res)
    log.info("net_consent_paper: %d rows; %d keys; figures %s (report, paper)", len(res),
             len(kd), FNAME)


if __name__ == "__main__":
    main()
