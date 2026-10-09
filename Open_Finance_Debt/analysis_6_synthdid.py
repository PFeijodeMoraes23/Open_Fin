"""analysis_6_synthdid.py — synthetic DiD across states (independent check, P0c).

Author: Pedro Feijo de Moraes

An independent geographic cross-check of the OpFin→household-debt question using a DIFFERENT outcome
(the constructed UF endividamento — SCR PF credit ÷ IBGE income, not ESTBAN bank credit) and a
DIFFERENT estimator (synthetic difference-in-differences, Arkhangelsky et al. 2021, implemented in
Python). Since OpFin timing is national, treatment is defined by exposure heterogeneity: states are
split into HIGH vs LOW OpFin exposure (credit-weighted share of the state's bank credit at S1/S2
mandatory-OpFin banks, from panel_9); the middle tercile is dropped. SDID asks whether high-exposure
states' household debt burden diverged from a synthetic control of low-exposure states after 2021.

SDID: unit weights ω make the synthetic control's pre-period path track the treated average
(simplex-constrained ridge, ζ = (N_tr·T_post)^{1/4}·sd(ΔY_control)); time weights λ up-weight the
pre-periods that predict the post; τ is the ω,λ-weighted DiD. SE by leave-one-treated-out jackknife.

CAVEAT: the exposure proxy shares lineage with the shift-share (same S1/S2 mapping); this checks a
different OUTCOME and METHOD, not a fully independent treatment. Small N (≈9 vs 9 states).

Outputs (Drafts/Open_Fin/Open_Finance_Debt/analysis/): a6_synthdid_results.md, a6_synthdid.png

Usage: python Open_Finance_Debt/analysis_6_synthdid.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    ensure_module("scipy", __file__)
except Exception:
    pass
from utils import paths  # noqa: E402
from utils.report_section import update_section  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
TREAT_YEAR = 2021          # OpFin phases launch across 2021
YEARS = list(range(2013, 2025))   # drop 2012 (SCR coverage), cap at 2024 (income coverage)
log = logging.getLogger("synthdid")


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def _simplex_ridge(target, donors, pen):
    """min ||target - w0 - donors@w||^2 + pen·||w||^2  s.t. w>=0, Σw=1  (w0 free)."""
    n = donors.shape[1]
    def obj(x):
        r = target - x[0] - donors @ x[1:]
        return float(r @ r + pen * (x[1:] @ x[1:]))
    cons = [{"type": "eq", "fun": lambda x: x[1:].sum() - 1.0}]
    bnds = [(None, None)] + [(0.0, None)] * n
    x0 = np.r_[0.0, np.full(n, 1.0 / n)]
    r = minimize(obj, x0, method="SLSQP", bounds=bnds, constraints=cons,
                 options={"maxiter": 500, "ftol": 1e-10})
    return r.x[0], r.x[1:]


def sdid_tau(Y_tr, Y_co, pre, post):
    """SDID point estimate. Y_tr:(Ntr,T) Y_co:(Nco,T); pre/post: boolean time masks."""
    tr_bar = Y_tr.mean(0)                                   # treated average per time
    # unit weights ω: synthetic control of treated pre-path from control pre-paths
    zeta = (Y_tr.shape[0] * post.sum()) ** 0.25 * np.std(np.diff(Y_co, axis=1))
    _, omega = _simplex_ridge(tr_bar[pre], Y_co[:, pre].T, zeta ** 2 * pre.sum())
    # time weights λ: pre-periods that predict control post-average
    co_post = Y_co[:, post].mean(1)                        # each control's post-period average
    _, lam = _simplex_ridge(co_post, Y_co[:, pre], 1e-6 * pre.sum())
    # τ = (A−B) − (C−D)
    A = tr_bar[post].mean()
    B = lam @ tr_bar[pre]
    C = omega @ Y_co[:, post].mean(1)
    D = omega @ (Y_co[:, pre] @ lam)
    return (A - B) - (C - D), omega, lam


def run(df, outcome):
    piv = df.pivot(index="uf", columns="year", values=outcome).reindex(columns=YEARS)
    piv = piv.dropna()
    times = np.array(YEARS)
    pre, post = times < TREAT_YEAR, times >= TREAT_YEAR
    tr = piv[piv.index.isin(TREATED)].values
    co = piv[piv.index.isin(CONTROL)].values
    tau, omega, lam = sdid_tau(tr, co, pre, post)
    # leave-one-treated-out jackknife SE
    taus = []
    for i in range(tr.shape[0]):
        t = sdid_tau(np.delete(tr, i, 0), co, pre, post)[0]
        taus.append(t)
    taus = np.array(taus)
    se = np.sqrt((len(taus) - 1) / len(taus) * np.sum((taus - taus.mean()) ** 2)) if len(taus) > 1 else np.nan
    # plain DiD for contrast
    did = (tr[:, post].mean() - tr[:, pre].mean()) - (co[:, post].mean() - co[:, pre].mean())
    return {"tau": tau, "se": se, "did": did, "omega": omega, "lam": lam,
            "piv": piv, "pre": pre, "post": post, "times": times, "tr": tr, "co": co}


def main() -> None:
    _setup_logging()
    exp = pd.read_csv(PROC / "of_exposure_muni.csv", dtype={"codmun_ibge": str})
    ufx = exp.groupby("uf").apply(
        lambda g: np.average(g["of_exposure_mandatory"], weights=g["pre_credit_total"]),
        include_groups=False).rename("exposure").reset_index()
    q1, q2 = ufx["exposure"].quantile([1 / 3, 2 / 3])
    global TREATED, CONTROL
    TREATED = set(ufx[ufx["exposure"] >= q2]["uf"]); CONTROL = set(ufx[ufx["exposure"] <= q1]["uf"])

    d = pd.read_csv(PROC / "constructed_debt_burden_uf.csv")
    lines = ["#### P0c — Synthetic DiD across states\n",
             f"Outcome = constructed UF debt burden (SCR/IBGE), {YEARS[0]}–{YEARS[-1]}, treatment {TREAT_YEAR}. "
             f"HIGH-exposure (treated, n={len(TREATED)}): {sorted(TREATED)}. LOW (control, n={len(CONTROL)}): "
             f"{sorted(CONTROL)}. SDID (Arkhangelsky et al.), jackknife SE.\n",
             "**Caveat:** exposure proxy shares lineage with the shift-share (P1b); this varies the OUTCOME "
             "and METHOD. Small N.\n",
             "| Outcome | SDID τ (p.p.) | jackknife SE | t | plain DiD |", "|---|---|---|---|---|"]
    res_end = None
    for outcome, lab in [("endividamento_pct", "Endividamento (estoque)"),
                         ("comprometimento_total_pct", "Comprometimento (total)")]:
        r = run(d, outcome)
        t = r["tau"] / r["se"] if r["se"] and not np.isnan(r["se"]) else np.nan
        lines.append(f"| {lab} | {r['tau']:+.2f} | {r['se']:.2f} | {t:+.2f} | {r['did']:+.2f} |")
        if outcome == "endividamento_pct":
            res_end = r
    lines.append("\n**Reading:** if OpFin raised household debt, high-exposure states should diverge UPWARD "
                 "post-2021 vs the synthetic control. A τ within ~2 SE of 0 ⇒ no divergence — consistent with "
                 "the null from the other designs.")

    # trajectory figure (endividamento): treated avg vs synthetic control
    r = res_end
    synth = r["omega"] @ r["co"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(r["times"], r["tr"].mean(0), "o-", color="#0072B2", lw=2, label="High-exposure states (avg)")
    ax.plot(r["times"], synth, "s--", color="#D55E00", lw=1.8, label="Synthetic control (ω-weighted low-exp)")
    ax.axvline(TREAT_YEAR - 0.5, ls="--", color="0.5", lw=1)
    ax.set_title(f"Synthetic DiD — UF endividamento (τ={r['tau']:+.2f} p.p., SE {r['se']:.2f})")
    ax.set_xlabel("year"); ax.set_ylabel("endividamento (% renda)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "a6_synthdid.png", bbox_inches="tight", dpi=130)

    lines.append("\n![](analysis/a6_synthdid.png)")
    update_section("a06_synthdid", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("updated IDENTIFICATION.md (a06_synthdid)")
    log.info("Done.")


if __name__ == "__main__":
    main()
