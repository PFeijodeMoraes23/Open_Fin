"""analysis_4_shiftshare.py — municipal shift-share (Bartik) exposure DiD (Phase 1, P1b).

Author: Pedro Feijo de Moraes

The geographic-rescue design (IDENTIFICATION.md §5 P1b). OF has no municipal usage data, so municipal
treatment intensity is a shift-share: each município's pre-2021 bank-credit shares (ESTBAN, panel_7)
weighting institutions' OF data-sharing intensity (panel_8) → of_exposure_muni (panel_9). Outcome =
municipal total bank credit (ESTBAN). Event study around the Fase-2 data-sharing cutoff, with a
parallel PIX-exposure control so the OF term isn't just picking up PIX:

    log(credit)_{m,t} = α_m + λ_t + Σ_h β_h ( OFexposure_m · 1[t=t*+h] ) + η ( PIXexposure_m · post_t ) + ε

Identification = pre-period share exogeneity (Goldsmith-Pinkham-Sorkin-Swift). Time FE absorb national
Selic. β_h leads test parallel trends (the selection check that sank the institution DiD's static β).
Município + quarter FE; SE clustered by município.

CAVEAT: ESTBAN credit is total (PF+PJ), a credit-supply outcome, not household comprometimento.

Outputs (Drafts/Open_Fin/Open_Finance_Debt/analysis/): a4_shiftshare_results.md, a4_shiftshare.png

Usage: python Open_Finance_Debt/analysis_4_shiftshare.py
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

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
CUT_Q = (2021, 3)          # 2021Q3 (Fase 2 = Aug-2021)
log = logging.getLogger("shiftshare")


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def load() -> pd.DataFrame:
    est = pd.read_csv(PROC / "estban_muni_panel.csv", parse_dates=["date"],
                      dtype={"codmun_ibge": str}, usecols=["date", "codmun_ibge", "credit_total"])
    est["yq"] = est["date"].dt.year * 4 + (est["date"].dt.quarter - 1)
    muni = est.groupby(["codmun_ibge", "yq"])["credit_total"].sum().reset_index()
    muni = muni[muni["credit_total"] > 0]
    muni["logcredit"] = np.log(muni["credit_total"])
    cut = CUT_Q[0] * 4 + (CUT_Q[1] - 1)
    muni["evt"] = muni["yq"] - cut
    muni["post"] = (muni["yq"] >= cut).astype(int)

    exp = pd.read_csv(PROC / "of_exposure_muni.csv", dtype={"codmun_ibge": str})
    keep = ["codmun_ibge", "of_exposure_mandatory", "of_exposure_intensity", "pix_exposure_mandatory"]
    m = muni.merge(exp[keep], on="codmun_ibge", how="inner")
    # standardize exposures so β is per-SD (interpretable, comparable to PIX)
    for c in ["of_exposure_mandatory", "of_exposure_intensity", "pix_exposure_mandatory"]:
        m[c + "_z"] = (m[c] - m[c].mean()) / m[c].std()
    return m


def event_study(d, ofcol):
    dd = d[(d["evt"] >= -12) & (d["evt"] <= 12)].copy()
    dd = dd.dropna(subset=[ofcol, "logcredit", "pix_exposure_mandatory_z"])
    dd = dd.drop_duplicates(["codmun_ibge", "yq"]).set_index(["codmun_ibge", "yq"])
    dd["pix_post"] = dd["pix_exposure_mandatory_z"] * dd["post"]
    cols = ["pix_post"]
    for h in range(-12, 13):
        if h == -1:
            continue
        c = f"e{h:+d}"
        dd[c] = (dd["evt"] == h).astype(float) * dd[ofcol]
        cols.append(c)
    res = PanelOLS(dd["logcredit"], dd[cols], entity_effects=True, time_effects=True,
                   drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    return {int(c[1:]): (res.params[c], res.std_errors[c]) for c in cols
            if c.startswith("e") and c in res.params.index}


def static(d, ofcol):
    dd = d.dropna(subset=[ofcol, "logcredit", "pix_exposure_mandatory_z"]).drop_duplicates(
        ["codmun_ibge", "yq"]).set_index(["codmun_ibge", "yq"])
    dd["of_post"] = dd[ofcol] * dd["post"]
    dd["pix_post"] = dd["pix_exposure_mandatory_z"] * dd["post"]
    res = PanelOLS(dd["logcredit"], dd[["of_post", "pix_post"]], entity_effects=True,
                   time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    return res.params["of_post"], res.std_errors["of_post"], res.pvalues["of_post"], int(res.nobs)


def main() -> None:
    _setup_logging()
    d = load()
    n_m = d["codmun_ibge"].nunique()
    lines = ["#### P1b — Municipal shift-share\n",
             f"{n_m} municípios, quarterly. Treatment = OF exposure (pre-2021 bank-credit-share-weighted "
             "OF intensity), standardized. PIX-exposure×post controlled. Município+quarter FE, SE clustered "
             "by município.\n",
             "**Caveat:** ESTBAN credit is total (PF+PJ), a supply outcome.\n"]
    r_ofpix = d[["of_exposure_mandatory", "pix_exposure_mandatory"]].corr().iloc[0, 1]
    lines.append(f"**OF vs PIX exposure:** corr(OF-mandatory, PIX-mandatory) = {r_ofpix:.2f} — separable, "
                 "so PIX-exposure×post is included as a control and the OF term is net of PIX.\n")
    lines += ["## Static DiD (OF exposure × post, per SD)\n",
             "| OF exposure measure | β (per SD) | SE | p | n |", "|---|---|---|---|---|"]
    for ofcol in ["of_exposure_mandatory_z", "of_exposure_intensity_z"]:
        b, se, p, n = static(d, ofcol)
        lines.append(f"| {ofcol.replace('_z','')} | {b:+.4f} | {se:.4f} | {p:.3f} | {n} |")

    ev = event_study(d, "of_exposure_mandatory_z")
    leads = [v[0] for h, v in ev.items() if h < 0]; lags = [v[0] for h, v in ev.items() if h >= 0]
    lines.append(f"\n**Pre-trend diagnostic:** mean lead = {np.mean(leads):+.4f}, mean lag = "
                 f"{np.mean(lags):+.4f}. Flat leads ⇒ parallel trends OK; then lags ≠ 0 ⇒ OF-exposure effect.")

    hs = sorted(ev); b = [ev[h][0] for h in hs]; se = [ev[h][1] for h in hs]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axhline(0, color="0.6", lw=0.8); ax.axvline(-0.5, ls="--", color="0.5", lw=1)
    ax.errorbar(hs, b, yerr=1.96 * np.array(se), fmt="o-", color="#009E73", ms=4, capsize=2)
    ax.set_title("Shift-share event study — municipal log(credit) per SD of OF exposure")
    ax.set_xlabel("quarters relative to Fase 2 (data sharing)")
    ax.set_ylabel("Δ log credit per SD OF exposure"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "a4_shiftshare.png", bbox_inches="tight", dpi=130)
    lines.append(
        "\n*Figure.* Event-study coefficients — municipal Δlog bank credit per SD of OF exposure, by "
        "quarter relative to Fase 2 (normalized to h=−1; 95% CI clustered by município), net of the "
        "PIX-exposure control. Flat, near-zero pre-cutoff leads would support the parallel-trends "
        "identifying assumption; a post-cutoff step would be the OF-exposure effect. Read together "
        "with the pre-trend diagnostic above — the estimate does not survive the sensitivity checks "
        "(§ robustness), so it is reported as suggestive, not identified.")
    lines.append("\n![](analysis/a4_shiftshare.png)")
    update_section("a04_shiftshare", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("updated IDENTIFICATION.md (a04_shiftshare)")
    log.info("Done.")


if __name__ == "__main__":
    main()
