"""analysis_5_pretrend_sensitivity.py — sensitivity to pre-trend (parallel-trends) violations.

Author: Pedro Feijo de Moraes

A transparent robustness check for the two cross-sectional event studies (institution DiD, municipal
shift-share): how large a differential post-period trend — relative to the observed pre-trend — would
be needed before the estimated effect is no longer distinguishable from zero? Two restrictions are
reported (following the relative-magnitude idea of Rambachan & Roth, 2023, but implemented here
directly in Python — this is NOT their `HonestDiD` package / partial-identification LP):

  • Relative magnitude: post-period bias ≤ M̄ · Δpre, with Δpre = max_{h<0}|β_h|.
    breakdown M̄* = (|θ̂| − 1.96·SE(θ̂)) / Δpre — the M̄ at which the robust 95% CI first hits 0.
  • Linear extrapolation: fit β_h ≈ a+b·h on the leads, extend into the post window, and report the
    post-average net of that extrapolated pre-trend (the effect if the pre-trend simply continued).

θ̂ = average post-period event-study coefficient; SE from the clustered coefficient covariance.

Outputs (Drafts/Open_Fin/Open_Finance_Debt/analysis/): a5_pretrend_sensitivity_results.md, a5_pretrend_sensitivity.png

Usage: python Open_Finance_Debt/analysis_5_pretrend_sensitivity.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    ensure_module("linearmodels", __file__)
except Exception:
    pass
from utils import paths  # noqa: E402
from utils.report_section import update_section  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from linearmodels.panel import PanelOLS  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analysis_3_institution_did as a3  # noqa: E402
import analysis_4_shiftshare as a4  # noqa: E402

OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
log = logging.getLogger("pretrend")


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def fit_institution():
    """Refit the P1a of_participant event study, returning (event-time h, beta, full cov)."""
    d = a3.load(1e8)
    dd = d[(d["evt"] >= -12) & (d["evt"] <= 12)]
    dd = a3._panel(dd, "logcart")
    cols = []
    for h in range(-12, 13):
        if h == -1:
            continue
        c = f"e{h:+d}"
        col = ((dd["evt"] == h) & (dd["of_participant"] == 1)).astype(float)
        if col.sum() > 0:
            dd[c] = col; cols.append(c)
    res = PanelOLS(dd["logcart"], dd[cols], entity_effects=True, time_effects=True,
                   drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    return _extract(res, cols)


def fit_shiftshare():
    """Refit the P1b of_exposure event study (with PIX control), returning (h, beta, cov)."""
    d = a4.load()
    dd = d[(d["evt"] >= -12) & (d["evt"] <= 12)].copy()
    dd = dd.dropna(subset=["of_exposure_mandatory_z", "logcredit", "pix_exposure_mandatory_z"])
    dd = dd.drop_duplicates(["codmun_ibge", "yq"]).set_index(["codmun_ibge", "yq"])
    dd["pix_post"] = dd["pix_exposure_mandatory_z"] * dd["post"]
    cols = ["pix_post"]
    ecols = []
    for h in range(-12, 13):
        if h == -1:
            continue
        c = f"e{h:+d}"
        dd[c] = (dd["evt"] == h).astype(float) * dd["of_exposure_mandatory_z"]
        cols.append(c); ecols.append(c)
    res = PanelOLS(dd["logcredit"], dd[cols], entity_effects=True, time_effects=True,
                   drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    return _extract(res, ecols)


def _extract(res, ecols):
    ecols = [c for c in ecols if c in res.params.index]
    hs = np.array([int(c[1:]) for c in ecols])
    beta = res.params[ecols].values
    cov = res.cov.loc[ecols, ecols].values
    order = np.argsort(hs)
    return hs[order], beta[order], cov[np.ix_(order, order)]


def sensitivity(hs, beta, cov, label):
    post = hs >= 0
    pre = hs < 0
    l = np.zeros(len(hs)); l[post] = 1.0 / post.sum()          # average post-period effect
    theta = float(l @ beta)
    se = float(np.sqrt(l @ cov @ l))
    dpre = float(np.max(np.abs(beta[pre]))) if pre.any() else np.nan
    mbar_star = max(0.0, (abs(theta) - 1.96 * se) / dpre) if dpre and dpre > 0 else 0.0
    b1, b0 = np.polyfit(hs[pre], beta[pre], 1)
    extrap_post = b0 + b1 * hs[post]
    theta_detr = float(np.mean(beta[post] - extrap_post))
    return {"label": label, "theta": theta, "se": se, "dpre": dpre, "mbar_star": mbar_star,
            "pre_slope": float(b1), "theta_detrended": theta_detr}


def main() -> None:
    _setup_logging()
    designs = [("P1a — institution DiD (OF participant)", fit_institution),
               ("P1b — shift-share (OF exposure/SD)", fit_shiftshare)]
    rows = [sensitivity(*fitter(), lab) for lab, fitter in designs]

    lines = ["#### Robustness — pre-trend sensitivity\n",
             "θ̂ = average post-period event-study coefficient; SE from clustered coefficient covariance. "
             "Δpre = max |lead coefficient|. **Breakdown M̄\\*** = the relative-magnitude bound at which the "
             "robust 95% CI first includes 0; M̄\\* < 1 means a post-period trend *smaller* than the observed "
             "pre-trend already nullifies the effect (fragile). *Linear extrapolation* nets out a pre-trend "
             "that simply continues. (Relative-magnitude idea after Rambachan & Roth 2023; Python "
             "re-implementation, not their `HonestDiD` package.)\n",
             "| Design | θ̂ (avg post) | SE | Δpre | breakdown M̄\\* | pre-trend slope | θ̂ net of linear pre-trend |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {r['theta']:+.3f} | {r['se']:.3f} | {r['dpre']:.3f} | "
                     f"{r['mbar_star']:.2f} | {r['pre_slope']:+.4f} | {r['theta_detrended']:+.3f} |")
    lines.append("\n**Reading:** in both designs the average *post-period* event-study effect is already "
                 "near zero (the significant static estimates were pre-trend/level artifacts), so the "
                 "breakdown M̄\\* is small — the estimates do not survive even modest departures from parallel "
                 "trends. Netting out a linearly-continuing pre-trend does not rescue a positive OF effect.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    mgrid = np.linspace(0, 2, 41)
    for ax, r in zip(axes, rows):
        lo = r["theta"] - (mgrid * r["dpre"] + 1.96 * r["se"])
        hi = r["theta"] + (mgrid * r["dpre"] + 1.96 * r["se"])
        ax.fill_between(mgrid, lo, hi, color="#0072B2", alpha=0.2, label="robust 95% CI")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.plot(mgrid, [r["theta"]] * len(mgrid), color="#0072B2", lw=1.5)
        if 0 < r["mbar_star"] <= 2:
            ax.axvline(r["mbar_star"], ls="--", color="#D55E00", lw=1,
                       label=f"breakdown M̄*={r['mbar_star']:.2f}")
        ax.set_title(r["label"], fontsize=9)
        ax.set_xlabel("relative-magnitude bound M̄"); ax.set_ylabel("avg post effect (robust CI)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.suptitle("Pre-trend sensitivity: robust CI for the post-period OF effect")
    fig.tight_layout(); fig.savefig(OUT / "a5_pretrend_sensitivity.png", bbox_inches="tight", dpi=130)

    lines.append("\n![](analysis/a5_pretrend_sensitivity.png)")
    update_section("a05_pretrend", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("updated IDENTIFICATION.md (a05_pretrend)")
    log.info("Done.")


if __name__ == "__main__":
    main()
