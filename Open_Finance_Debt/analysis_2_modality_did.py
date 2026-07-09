"""analysis_2_modality_did.py — cross-modality DiD (Phase 0, P0b).

Author: Pedro Feijo de Moraes

Uses variation the naïve national series can't: household credit modalities differ in how exposed
they are to Open Finance **data sharing** (IDENTIFICATION.md §5 P0b). Screening-sensitive, fintech-
contested products (cartão, crédito pessoal não-consignado, veículos) should respond more than
information-rigid, rate-capped / payroll-tied products (habitacional, consignado — the control).
A two-group event study / DiD around the Fase-2 data-sharing cutoff:

    y_{k,t} = α_k + λ_t + Σ_h β_h ( high_k · 1[t = t*+h] ) + ε_{k,t}         (event study)
    y_{k,t} = α_k + λ_t + β ( high_k · post_t ) + ε_{k,t}                     (static DiD)

Outcomes: log(carteira ativa) and inadimplência (%). Common timing (all modalities at t*), two
groups → plain TWFE is valid here (no staggered negative-weights issue).

CAVEAT (reported): the high-exposure modalities are also the most Selic-sensitive (revolving),
while the controls are the least — so β conflates OF exposure with differential rate sensitivity.
Rural (business) and 'Outros' are excluded. This is a suggestive Phase-0 cut, not the identified core.

Outputs (Drafts/Open_Finance_Debt/analysis/): a2_modality_did_results.md, a2_modality_did.png

Usage: python Open_Finance_Debt/analysis_2_modality_did.py
"""
from __future__ import annotations

import logging
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    ensure_module("statsmodels", __file__)
except Exception:
    pass
from utils import paths  # noqa: E402
from utils.report_section import update_section  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Finance_Debt" / "analysis"
CUTOFF = pd.Timestamp("2021-08-01")
WIN = (pd.Timestamp("2018-01-01"), pd.Timestamp("2024-12-01"))
log = logging.getLogger("modality_did")


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def exposure_group(mod: str):
    m = _norm(mod)
    if "rural" in m or "outros" in m:
        return None                        # exclude business / ambiguous
    if "cartao" in m or ("sem consigna" in m) or "veic" in m or "culo" in m:
        return 1                           # high OF-data exposure
    if "habitac" in m or "consigna" in m:  # (com consignação falls here; 'sem' caught above)
        return 0                           # rigid control
    return None


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def load() -> pd.DataFrame:
    d = pd.read_csv(PROC / "scr_carteira_by_modalidade.csv", parse_dates=["date"], encoding="utf-8")
    d = d[d["cliente"].astype(str).str.upper() == "PF"].copy()
    d["high"] = d["modalidade"].map(exposure_group)
    d = d.dropna(subset=["high"])
    d = d[(d["date"] >= WIN[0]) & (d["date"] <= WIN[1])]
    d["logcart"] = np.log(d["carteira_ativa"].where(d["carteira_ativa"] > 0))
    d["evt"] = (d["date"].dt.year - CUTOFF.year) * 12 + (d["date"].dt.month - CUTOFF.month)
    d["post"] = (d["date"] >= CUTOFF).astype(int)
    d["mod"] = d["modalidade"].astype(str)
    d["ym"] = d["date"].dt.strftime("%Y-%m")
    return d


def main() -> None:
    _setup_logging()
    d = load()
    highs = sorted(d[d["high"] == 1]["mod"].unique())
    lows = sorted(d[d["high"] == 0]["mod"].unique())
    lines = ["#### P0b — Cross-modality DiD\n",
             f"Cutoff **{CUTOFF.date()}** (Fase 2). High-exposure = {highs}; control = {lows}.\n",
             "**Caveat:** high-exposure modalities are also the most Selic-sensitive — β conflates "
             "OF exposure with rate sensitivity. Suggestive, not identified.\n"]

    # static DiD for both outcomes (TWFE via modality + month dummies)
    for yvar, lab in [("logcart", "log(carteira ativa)"), ("inadimplencia_pct", "inadimplência (%)")]:
        dd = d.dropna(subset=[yvar])
        res = smf.ols(f"{yvar} ~ high:post + C(mod) + C(ym)", data=dd).fit(
            cov_type="cluster", cov_kwds={"groups": dd["mod"]})
        b = res.params.get("high:post", np.nan); se = res.bse.get("high:post", np.nan)
        p = res.pvalues.get("high:post", np.nan)
        lines.append(f"- **{lab}** — DiD (high×post): β = {b:+.3f} (SE {se:.3f}, p {p:.3f}, "
                     f"n {int(res.nobs)}, {dd['mod'].nunique()} modalities clustered)")

    # event study on log carteira (relative to h=-1)
    dd = d.dropna(subset=["logcart"]).copy()
    dd["evtb"] = dd["evt"].clip(-18, 18)
    dd = dd[(dd["evt"] >= -18) & (dd["evt"] <= 18)]
    dd["evtf"] = pd.Categorical(dd["evtb"], categories=sorted(dd["evtb"].unique()))
    res = smf.ols("logcart ~ C(evtf, Treatment(reference=-1)):high + C(mod) + C(ym)", data=dd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["mod"]})
    coefs = {int(re.search(r"\[T\.(-?\d+)\]", k).group(1)): (res.params[k], res.bse[k])
             for k in res.params.index if "evtf" in k and ":high" in k and re.search(r"\[T\.(-?\d+)\]", k)}
    hs = sorted(coefs); b = [coefs[h][0] for h in hs]; se = [coefs[h][1] for h in hs]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axhline(0, color="0.6", lw=0.8); ax.axvline(-0.5, ls="--", color="0.5", lw=1)
    ax.errorbar(hs, b, yerr=1.96 * np.array(se), fmt="o-", color="#0072B2", ms=4, capsize=2)
    ax.set_title("Cross-modality event study: high-exposure vs control, log(carteira PF)")
    ax.set_xlabel("months relative to Fase 2 (data sharing)")
    ax.set_ylabel("differential log carteira (high − control)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "a2_modality_did.png", bbox_inches="tight", dpi=130)
    lines.append("\nEvent-study figure (flat pre-trend = parallel trends hold; "
                 "post-cutoff divergence = differential response):")
    lines.append("\n![](analysis/a2_modality_did.png)")
    update_section("a02_modality", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("updated IDENTIFICATION.md (a02_modality)")
    log.info("Done.")


if __name__ == "__main__":
    main()
