"""net_7c_gravity_boot.py — bootstrap p-values for every printed gravity coefficient (T3).

Author: Pedro Feijo de Moraes

The paper's gravity tables (net_gravity_extensive, net_gravity_volume, net_gravity_panel)
now show bootstrap p-values only (handoff 2026-12-01, T3). net_7_gravity.py bootstraps the
substantive terms of three specifications (lpm_fe, entry_lpm, entry_lpm_nodefe); every
other printed cell had an analytic p-value alone. This script fills the gap without
re-running net_7_gravity.py: it rebuilds each printed specification from the STORED dyad
panels, asserts that the point estimates reproduce `net_gravity_results`, and bootstraps
each printed term.

    OLS (LPM, entry hazard, OLS on log volume)
        restricted wild cluster bootstrap, net_7_gravity.boot_p8: Rademacher weights, null
        imposed, 999 draws, run on transmitter and on receiver clusters, p_boot is the
        larger of the two. The no-fixed-effect LPM absorbs its intercept as a one-group
        fixed effect. Since 2026-12-07 boot_p8 delegates to net_boot.boot_wcr, which
        re-projects the bootstrap outcome on the absorbed effects (B1 of handoff
        2026-12-05, Round 2).
    PPML
        wild score bootstrap (Kline and Santos 2012) with the null imposed. The model is
        re-fitted without the tested term; its score for that term is orthogonalized
        against the other regressors and the fixed effects with weights mu (the efficient
        score), summed by cluster, and perturbed with Rademacher weights. The statistic
        is |sum_g S_g| / sqrt(sum_g S_g^2); with Rademacher weights the denominator is the
        same in every draw. Run on transmitter and on receiver clusters, p_boot is the
        larger of the two.

A cell the bootstrap cannot reach (the restricted PPML separates more rows than the
unrestricted one, a zero score variance, a term the estimator dropped) stores p_boot NaN
and a reason in `status`; the report prints the coefficient without stars and a dash.

Checks: every refitted coefficient equals the stored beta (relative 1e-6); every p_boot
stored by net_7 is reproduced exactly with the same seed, by the fixed scheme or, for a
net_gravity_results written before 2026-12-07, by the earlier one
(net_boot._boot_p8_legacy), so the frames and the draws are net_7's; the restricted
PPML satisfies its first-order conditions (residuals sum to zero in every fixed-effect
group); the efficient score sums to the raw score.

Output `net_gravity_boot` (spec, sample, term, beta, p_boot, p_boot_tx, p_boot_rx,
method, nobs, status). net_gravity_results is not rewritten.

    python Open_Finance_Competition/net_7c_gravity_boot.py [--boot-reps 999]
"""
from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Open_Finance_Debt"))

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402

import net_7_gravity as g  # noqa: E402
import net_boot  # noqa: E402  (the scheme of before 2026-12-07, for the stored-p check)
from utils import paths  # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402

log = logging.getLogger("net_7c_gravity_boot")

# The terms the three tables print (make_network_report.GRAV_TERMS without the
# Louvain terms, which only the reflection table prints).
PRINTED = ["same_conglomerate", "same_tcb", "both_bank", "both_digital", "same_cohort",
           "mix_cos_loo_z", "mix_cos_raw_z", "size_prod_z", "size_absdiff_z"]
FE2 = "transmitter_id + receiver_id"
OUT_COLS = ["spec", "sample", "term", "beta", "p_boot", "p_boot_tx", "p_boot_rx",
            "method", "nobs", "status"]


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_7c_gravity_boot.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


# --------------------------------------------------------------------------- frames
def frames() -> dict[str, pd.DataFrame]:
    """The estimation frames of net_7_gravity, rebuilt from the stored panels.

    Same construction as cross_section_specs and quarterly_specs; the refit check in
    `main` guards against drift between the two."""
    dyads = g._load("net_dyads")
    dyq = g._load("net_dyads_quarter")
    dyq = dyq[dyq["phase"] == g.TD]
    est = g.make_estimation_frame(dyads, g.TD)
    cc = est[(est["root_miss"] + est["assets_miss"] + est["digital_miss"]
              + est["mix_miss"]) == 0]
    ties = est[est["log_total_adj"].notna()]
    cov_cols = ["transmitter_id", "receiver_id"] + g.DYAD_X + [
        c for c in ("found_tx", "found_rx") if c in est.columns]
    q = dyq[~dyq["self_loop"]].merge(est[cov_cols], on=["transmitter_id", "receiver_id"],
                                     how="inner")
    q["qs"] = q["q"].astype(int).astype(str)
    q["total_adj_m"] = q["total_adj"] / 1e6
    risk = q[q["at_risk"] > 0]
    first_q = int(q["q"].min())
    nc = risk[(risk["q"] > first_q)
              & ~((risk["tie"] > 0) & (risk["entry_q"] == first_q))]
    return {"est": est, "cc": cc, "ties": ties, "q": q, "risk": risk, "nc": nc}


def specs() -> list[dict]:
    """The printed specifications: (spec, sample) as stored, with their design."""
    xq = g.DYAD_X
    mixraw = [c.replace("mix_cos_loo_z", "mix_cos_raw_z") for c in g.DYAD_X]
    s = [
        ("lpm_fe", "td", "ols", "tie", g.DYAD_X, FE2, "est"),
        ("lpm_fe_cc", "td_completecase", "ols", "tie",
         [c for c in g.DYAD_X if not c.endswith("_miss")], FE2, "cc"),
        ("lpm_cov", "td", "ols", "tie", g.NODE_X + g.DYAD_X_NOFE, None, "est"),
        ("ppml_fe", "td", "pois", "total_adj_m", g.DYAD_X, FE2, "est"),
        ("ppml_raw", "td", "pois", "total_m", g.DYAD_X, FE2, "est"),
        ("ppml_mixraw", "td", "pois", "total_adj_m", mixraw, FE2, "est"),
        ("ols_log_fe", "td_ties", "ols", "log_total_adj", g.DYAD_X, FE2, "ties"),
        ("entry_lpm", "td_atrisk", "ols", "entered", xq, "qs", "risk"),
        ("entry_lpm_nodefe", "td_atrisk", "ols", "entered", xq,
         "transmitter_id + receiver_id + qs", "risk"),
        ("entry_lpm", "td_atrisk_nocens", "ols", "entered", xq, "qs", "nc"),
        ("ppml_q", "td_quarter", "pois", "total_adj_m", xq,
         "transmitter_id^qs + receiver_id^qs", "q"),
    ]
    return [dict(spec=a, sample=b, kind=c, y=d, x=e, fe=f, frame=h)
            for a, b, c, d, e, f, h in s]


def _fe_groups(d: pd.DataFrame, fe: str | None) -> list[np.ndarray]:
    """Integer codes of each absorbed dimension; `a^b` is the interacted group."""
    if not fe:
        return [np.zeros(len(d), dtype=int)]          # the intercept as one group
    out = []
    for term in fe.split("+"):
        cols = [c.strip() for c in term.split("^")]
        key = d[cols].astype(str).agg("|".join, axis=1) if len(cols) > 1 else d[cols[0]]
        out.append(pd.factorize(key)[0])
    return out


# --------------------------------------------------------------------------- PPML
def _wdemean(X: np.ndarray, groups: list[np.ndarray], w: np.ndarray,
             tol: float = 1e-11, maxit: int = 5000) -> np.ndarray:
    """Weighted alternating projections: X minus its w-weighted projection on the FE."""
    X = X.astype(float).copy()
    sizes = [int(gr.max()) + 1 for gr in groups]
    wsum = [np.bincount(gr, weights=w, minlength=n) for gr, n in zip(groups, sizes)]
    for _ in range(maxit):
        prev = X.copy()
        for j in range(X.shape[1]):
            for gr, n, ws in zip(groups, sizes, wsum):
                m = np.bincount(gr, weights=w * X[:, j], minlength=n) / np.where(ws > 0, ws, 1)
                X[:, j] -= m[gr]
        if np.max(np.abs(X - prev)) < tol * max(1.0, float(np.max(np.abs(X)))):
            break
    return X


def score_boot_p(d: pd.DataFrame, y: str, keep: list[str], term: str, fe: str | None,
                 reps: int, seed: int) -> tuple[float, float, str]:
    """Kline-Santos wild score bootstrap p for H0: beta_term = 0 in a PPML.

    `d` is the unrestricted estimation sample. Returns (p_tx, p_rx, status)."""
    import pyfixest as pf
    rest = [c for c in keep if c != term]
    fml = f"{y} ~ {' + '.join(rest) if rest else '1'}" + (f" | {fe}" if fe else "")
    try:
        fr = pf.fepois(fml, data=d, vcov="iid", separation_check=["fe", "ir"])
    except Exception as exc:
        return np.nan, np.nan, f"restricted fit failed: {exc}"
    if int(fr._N) != len(d):
        return np.nan, np.nan, (f"restricted fit separates {len(d) - int(fr._N)} more "
                                "rows than the unrestricted one")
    # fitted means of the estimation rows (Fepois.predict refuses fixed effects)
    mu = np.asarray(fr._Y_hat_response, dtype=float).ravel()
    assert len(mu) == len(d), "fitted means do not match the estimation sample"
    yv = d[y].to_numpy(float)
    u = yv - mu
    groups = _fe_groups(d, fe)
    # first-order conditions of the restricted fit: residuals sum to zero by group
    foc = max(float(np.max(np.abs(np.bincount(gr, weights=u)))) for gr in groups)
    scale = max(1.0, float(np.abs(yv).sum()))
    assert foc < 1e-5 * scale, f"restricted PPML FOC violated ({foc:.3g})"
    M = _wdemean(d[[term] + rest].to_numpy(float), groups, mu)
    xk, Xo = M[:, 0], M[:, 1:]
    if Xo.shape[1]:
        WX = Xo * mu[:, None]
        r = xk - Xo @ np.linalg.lstsq(Xo.T @ WX, WX.T @ xk, rcond=None)[0]
    else:
        r = xk
    s = r * u
    raw = float(np.sum(d[term].to_numpy(float) * u))
    assert abs(float(s.sum()) - raw) < 1e-5 * max(1.0, abs(raw), float(np.abs(s).sum())), \
        "efficient score does not sum to the raw score"
    out = []
    for col in ("transmitter_id", "receiver_id"):
        gc = pd.factorize(d[col])[0]
        G = int(gc.max()) + 1
        S = np.bincount(gc, weights=s, minlength=G)
        den = float(np.sqrt(np.sum(S ** 2)))
        if not den > 0:
            out.append(np.nan)
            continue
        t_obs = abs(float(S.sum())) / den
        rng = np.random.default_rng(seed)
        W = rng.choice(np.array([-1.0, 1.0]), size=(reps, G))
        t_star = np.abs(W @ S) / den
        out.append(float((np.sum(t_star >= t_obs - 1e-12) + 1) / (reps + 1)))
    status = "ok" if all(np.isfinite(out)) else "zero score variance on a dimension"
    return out[0], out[1], status


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot-reps", type=int, default=g.BOOT_REPS)
    args = ap.parse_args()
    _setup_logging()
    import pyfixest as pf

    F = frames()
    stored = g._load("net_gravity_results")
    rows: list[dict] = []
    n_rep = {"fixed": 0, "earlier": 0}
    for sp in specs():
        d0 = F[sp["frame"]].reset_index(drop=True)
        x = g._fe_safe_x(sp["x"], sp["fe"])
        fit = g._fit(sp["kind"], sp["y"], x, sp["fe"], d0, "iid")
        coef = fit.coef()
        keep = [str(t) for t in coef.index if str(t) != "Intercept"]
        # estimation sample: the rows the estimator used
        est = getattr(fit, "_data", None)
        if est is None or len(est) != int(fit._N):
            raise RuntimeError(f"{sp['spec']}/{sp['sample']}: estimation sample "
                               "not recoverable")
        est = est.reset_index(drop=True)
        st = stored[(stored["spec"] == sp["spec"]) & (stored["sample"] == sp["sample"])]
        st = st.set_index(st["term"].astype(str))
        assert int(st["nobs"].iloc[0]) == int(fit._N), \
            f"{sp['spec']}/{sp['sample']}: nobs {int(fit._N)} != stored {st['nobs'].iloc[0]}"
        for t in keep:
            b, bs = float(coef[t]), float(st.loc[t, "beta"])
            assert abs(b - bs) <= 1e-6 * max(1.0, abs(bs)), \
                f"{sp['spec']}/{sp['sample']}/{t}: refit {b} != stored {bs}"
        fe_cols = (tuple(c.strip() for c in sp["fe"].split("+")) if sp["fe"]
                   else ("_one",))
        if not sp["fe"]:
            est["_one"] = 0
        for t in [t for t in PRINTED if t in keep]:
            if sp["kind"] == "ols":
                p_tx = g.boot_p8(est, sp["y"], keep, t, fe_cols, "transmitter_id",
                                 reps=args.boot_reps)
                p_rx = g.boot_p8(est, sp["y"], keep, t, fe_cols, "receiver_id",
                                 reps=args.boot_reps)
                status = "ok" if np.isfinite(p_tx) and np.isfinite(p_rx) else \
                    "bootstrap returned no value"
                method = "restricted wild cluster bootstrap"
            else:
                p_tx, p_rx, status = score_boot_p(est, sp["y"], keep, t, sp["fe"],
                                                  args.boot_reps, g.BOOT_SEED)
                method = "wild score bootstrap (Kline-Santos)"
            fin = [v for v in (p_tx, p_rx) if np.isfinite(v)]
            pb = max(fin) if len(fin) == 2 else np.nan
            rows.append({"spec": sp["spec"], "sample": sp["sample"], "term": t,
                         "beta": float(coef[t]), "p_boot": pb, "p_boot_tx": p_tx,
                         "p_boot_rx": p_rx, "method": method, "nobs": int(fit._N),
                         "status": status})
            old = float(st.loc[t, "p_boot"]) if "p_boot" in st.columns else np.nan
            log.info("%-17s %-17s %-18s b=%+.4f p_boot=%.3f (tx %.3f, rx %.3f) "
                     "analytic p=%.3f stored p_boot=%s %s", sp["spec"], sp["sample"], t,
                     coef[t], pb, p_tx, p_rx, float(st.loc[t, "pvalue"]),
                     f"{old:.3f}" if np.isfinite(old) else "-", status)
            # where net_7 already bootstrapped, the same seed must reproduce its stored p, so
            # the frames and the draws are net_7's: with the fixed scheme if
            # net_gravity_results was written after the B1 fix of 2026-12-07, with the
            # earlier one (net_boot._boot_p8_legacy) if before, as the current file was
            if np.isfinite(old) and sp["kind"] == "ols" and args.boot_reps == g.BOOT_REPS:
                if abs(old - pb) < 1e-12:
                    n_rep["fixed"] += 1
                else:
                    p_old = max(net_boot._boot_p8_legacy(est, sp["y"], keep, t, fe_cols, c,
                                                         args.boot_reps, g.BOOT_SEED)
                                for c in ("transmitter_id", "receiver_id"))
                    assert abs(old - p_old) < 1e-12, \
                        f"{sp['spec']}/{t}: neither scheme reproduces stored {old} " \
                        f"(fixed {pb}, earlier {p_old})"
                    n_rep["earlier"] += 1
    res = pd.DataFrame(rows, columns=OUT_COLS)
    log.info("check OK: refits reproduce net_gravity_results; the %d p_boot stored by net_7 "
             "are reproduced exactly, %d by the fixed scheme (the fix leaves them unchanged) "
             "and %d only by the earlier one (stored before the fix)", sum(n_rep.values()),
             n_rep["fixed"], n_rep["earlier"])
    log.info("unreachable cells: %d", int(res["p_boot"].isna().sum()))
    del pf
    atomic_write_outputs(res, g.PROC, "net_gravity_boot",
                         sort_cols=["spec", "sample", "term"], log=log)


if __name__ == "__main__":
    main()
