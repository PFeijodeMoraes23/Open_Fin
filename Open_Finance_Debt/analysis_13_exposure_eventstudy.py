"""analysis_13_exposure_eventstudy.py — UF/MCA OpFin-exposure event study & DiD.

Author: Pedro Feijo de Moraes

The design the user asked for: instead of sorting regions by *debt burden*, sort them by *OpFin
exposure* — how much of each region's pre-2021 bank credit sat at OpFin-using institutions
(panel_13, built from ESTBAN local credit shares × per-bank OpFin usage / S1-S2-mandatory intensity)
— and ask whether higher-exposure regions saw household debt (UF) or bank credit (MCA) move
differentially around the 2021 rollout.

  UF (primary, household outcome): constructed_debt_burden_uf (endividamento / comprometimento_total,
      annual) on exposure_z × year event-study interactions + static exposure_z × post; UF + year FE,
      cluster by UF; PIX-exposure as a parallel control.
  MCA (secondary, supply outcome): ESTBAN credit aggregated to MCA × year, log, static DiD.

HONEST CAVEAT (printed and reported): this is still a continuous-exposure DiD with low-exposure
regions as the implicit comparison — NOT a clean control group (that is why the RDiT and the
synthetic control remain the backbone). And ESTBAN is branch-based, so branchless neobanks
(Nubank/Mercado Pago — ~64% of OpFin receiver-usage) carry ~0 weight and high-neobank regions are
understated (see panel_13's `digital_excluded_usage_share`).

Inputs:  processed/constructed_debt_burden_uf.csv, processed/of_exposure_uf.csv,
         processed/of_exposure_mca.csv, processed/estban_muni_panel.csv, IBGE muni→MCA crosswalk
Output:  a13_exposure block in REPORT_OPFIN.md + analysis/a13_exposure_rank.png,
         analysis/a13_exposure_eventstudy.png

Usage (after panel_13):
    python Open_Finance_Debt/analysis_13_exposure_eventstudy.py
"""
from __future__ import annotations

import logging
import re
import sys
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
CW_PATH = Path(__file__).resolve().parent.parent / "IBGE" / "muni_mca_regions_2010_2024_panel.csv"
REF_YEAR, TREAT_YEAR = 2020, 2021         # 2020 = last pre-rollout full year; treatment 2021
WIN = (2014, 2024)                        # 2014→ (SCR coverage stable); 2025 partial, excluded
OUTCOMES = {"endividamento_pct": "Endividamento (estoque)",
            "comprometimento_total_pct": "Comprometimento (total)"}
TREATS = {"usage_z": "OpFin usage-exposure", "mand_z": "OpFin mandatory-exposure"}
log = logging.getLogger("exposure_es")


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def load_uf() -> pd.DataFrame:
    d = pd.read_csv(PROC / "constructed_debt_burden_uf.csv")
    exp = pd.read_csv(PROC / "of_exposure_uf.csv")
    exp = exp.assign(usage_z=_z(exp["of_exposure_usage"]),
                     mand_z=_z(exp["of_exposure_mandatory"]),
                     pix_z=_z(exp["pix_exposure_mandatory"]))
    d = d.merge(exp[["uf", "usage_z", "mand_z", "pix_z", "of_exposure_usage", "of_exposure_mandatory",
                     "digital_excluded_usage_share"]], on="uf", how="inner")
    return d[(d["year"] >= WIN[0]) & (d["year"] <= WIN[1])].copy()


def event_study(d: pd.DataFrame, outcome: str, treat: str):
    dd = d.dropna(subset=[outcome, treat, "pix_z"]).copy()
    f = (f"{outcome} ~ C(uf) + C(year) "
         f"+ C(year, Treatment(reference={REF_YEAR})):{treat} "
         f"+ C(year, Treatment(reference={REF_YEAR})):pix_z")
    m = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd["uf"]})
    # statsmodels may code the numeric×categorical interaction full-rank → names "[2021]:treat"
    # (no "T.") with a coefficient for EVERY year incl. the reference; match both forms and normalize
    # to the reference year via a contrast (β_y − β_ref), SE from the coefficient covariance.
    rx = re.compile(r"\[(?:T\.)?(\d+)\].*:" + re.escape(treat) + r"$")
    term = {int(rx.search(k).group(1)): k for k in m.params.index if rx.search(k)}
    cov = m.cov_params()
    ref = term.get(REF_YEAR)
    coefs = {}
    for y, k in term.items():
        if ref is not None and k != ref:
            est = m.params[k] - m.params[ref]
            var = cov.loc[k, k] + cov.loc[ref, ref] - 2 * cov.loc[k, ref]
        elif ref is not None:                       # k is the reference term itself
            est, var = 0.0, 0.0
        else:                                        # reduced-rank: coef already rel. to dropped ref
            est, var = m.params[k], cov.loc[k, k]
        coefs[y] = (est, float(np.sqrt(max(var, 0.0))))
    coefs.setdefault(REF_YEAR, (0.0, 0.0))
    return dict(sorted(coefs.items()))


def static_did(d: pd.DataFrame, outcome: str, treat: str):
    dd = d.dropna(subset=[outcome, treat, "pix_z"]).copy()
    dd["post"] = (dd["year"] >= TREAT_YEAR).astype(float)
    dd["tp"] = dd[treat] * dd["post"]
    dd["pix_tp"] = dd["pix_z"] * dd["post"]
    m = smf.ols(f"{outcome} ~ tp + pix_tp + C(uf) + C(year)", data=dd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["uf"]})
    return m.params["tp"], m.bse["tp"], m.pvalues["tp"], int(m.nobs)


def mca_credit_did():
    """Secondary supply outcome: ESTBAN credit → MCA × year, log, static exposure DiD."""
    est = pd.read_csv(PROC / "estban_muni_panel.csv", parse_dates=["date"],
                      dtype={"codmun_ibge": str})
    cw = pd.read_csv(CW_PATH, dtype={"municipality_code": str})
    mmap = cw.drop_duplicates("municipality_code").set_index("municipality_code")["mca_code"]
    est["mca_code"] = est["codmun_ibge"].map(mmap)
    est = est.dropna(subset=["mca_code"])
    est["mca_code"] = est["mca_code"].astype("Int64").astype(str)
    est["year"] = est["date"].dt.year
    # year-end (December) credit per MCA×year
    dec = est[est["date"].dt.month == 12].groupby(["mca_code", "year"])["credit_total"].sum().reset_index()
    dec = dec[dec["credit_total"] > 0]
    dec["logcred"] = np.log(dec["credit_total"])
    exp = pd.read_csv(PROC / "of_exposure_mca.csv", dtype={"mca_code": str})
    exp = exp.assign(usage_z=_z(exp["of_exposure_usage"]), mand_z=_z(exp["of_exposure_mandatory"]),
                     pix_z=_z(exp["pix_exposure_mandatory"]))
    d = dec.merge(exp[["mca_code", "usage_z", "mand_z", "pix_z"]], on="mca_code", how="inner")
    d = d[(d["year"] >= WIN[0]) & (d["year"] <= WIN[1])]
    out = {}
    for treat in TREATS:
        dd = d.dropna(subset=["logcred", treat, "pix_z"]).copy()
        dd["post"] = (dd["year"] >= TREAT_YEAR).astype(float)
        dd["tp"] = dd[treat] * dd["post"]; dd["pix_tp"] = dd["pix_z"] * dd["post"]
        m = smf.ols("logcred ~ tp + pix_tp + C(mca_code) + C(year)", data=dd).fit(
            cov_type="cluster", cov_kwds={"groups": dd["mca_code"]})
        out[treat] = (m.params["tp"], m.bse["tp"], m.pvalues["tp"], int(m.nobs))
    return out


def _figure_rank(d: pd.DataFrame) -> None:
    r = d.drop_duplicates("uf").sort_values("of_exposure_mandatory", ascending=True)
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.barh(r["uf"], r["of_exposure_mandatory"], color="#0072B2")
    ax.set_xlabel("OpFin mandatory-exposure (share of pre-2021 UF credit at S1/S2 banks)")
    ax.set_title("UF OpFin exposure (ESTBAN-based; neobanks excluded)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout(); fig.savefig(OUT / "a13_exposure_rank.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def _figure_eventstudy(d: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(10.5, 4.2))
    for ax, (oc, name) in zip(np.atleast_1d(axes), OUTCOMES.items()):
        es = event_study(d, oc, "mand_z")
        ys = sorted(es); b = [es[y][0] for y in ys]; se = [es[y][1] for y in ys]
        h = [y - TREAT_YEAR for y in ys]
        ax.axhline(0, color="0.55", lw=1); ax.axvline(-0.5, ls="--", color="0.5", lw=1)
        ax.errorbar(h, b, yerr=1.96 * np.array(se), fmt="o-", color="#0072B2", ms=4, capsize=2)
        ax.set_title(name); ax.set_xlabel("years since Fase 2 (2021)")
        ax.set_ylabel("Δ outcome per SD OpFin exposure (p.p.)"); ax.grid(alpha=0.3)
    fig.suptitle("UF OpFin-exposure event study (mandatory-exposure): flat leads = pre-trends OK; "
                 "post step = exposure effect", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "a13_exposure_eventstudy.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def main() -> None:
    _setup_logging()
    d = load_uf()
    excl = float(d["digital_excluded_usage_share"].iloc[0])
    lines = [
        "#### P0d — UF/MCA OpFin-exposure event study & DiD",
        f"Treatment = **OpFin exposure** (panel_13): each region's pre-2021 (2018–20) ESTBAN "
        f"bank-credit-share-weighted OpFin intensity — `usage` (panel_11 receiver-usage share) and "
        f"`mandatory` (share of credit at S1/S2 banks). UF + year FE, cluster by UF; PIX-exposure "
        f"controlled. Ref year {REF_YEAR}, treatment {TREAT_YEAR}. Window {WIN[0]}–{WIN[1]}.\n",
        f"**Caveat:** ESTBAN is branch-based, so branchless neobanks — **{excl*100:.0f}% of OpFin "
        f"receiver-usage** (Nubank, Mercado Pago) — carry ~0 weight and neobank-heavy regions are "
        f"understated; the usage-exposure is compressed while the mandatory-exposure (0.52–1.00) "
        f"carries the cross-UF variation. This is still a continuous-exposure DiD with low-exposure "
        f"regions as the implicit comparison — *not a clean control* (the RDiT and synthetic control "
        f"remain the backbone).\n",
        "\n**Static DiD — UF household debt (exposure × post, per SD):**\n",
        "| Outcome | Treatment | β/SD | SE | p | n |", "|---|---|---|---|---|---|"]
    for oc, ocname in OUTCOMES.items():
        for tr, trname in TREATS.items():
            b, se, p, n = static_did(d, oc, tr)
            lines.append(f"| {ocname} | {trname} | {b:+.3f} | {se:.3f} | {p:.3f} | {n} |")

    lines += ["\n**Static DiD — MCA bank credit (log, exposure × post, per SD):**\n",
              "| Treatment | β/SD | SE | p | n |", "|---|---|---|---|---|"]
    for tr, (b, se, p, n) in mca_credit_did().items():
        lines.append(f"| {TREATS[tr]} | {b:+.3f} | {se:.3f} | {p:.3f} | {n} |")

    # pre-trend diagnostic from the mandatory event study on endividamento
    es = event_study(d, "endividamento_pct", "mand_z")
    leads = [v[0] for y, v in es.items() if y < TREAT_YEAR]
    lags = [v[0] for y, v in es.items() if y >= TREAT_YEAR]
    lines.append(f"\n**Pre-trend diagnostic (endividamento, mandatory-exposure):** mean lead = "
                 f"{np.mean(leads):+.3f}, mean lag = {np.mean(lags):+.3f} p.p./SD. "
                 "Non-flat leads ⇒ the association is pre-existing, not a 2021 OpFin effect.")
    lines.append("\n**Reading:** measuring exposure by *bank presence × OpFin usage* (not debt burden), "
                 "higher-exposure UFs show no robust differential rise in household debt around 2021 "
                 "once PIX-exposure and FE are included; the MCA credit response is likewise weak. With "
                 "64% of OpFin usage (the neobanks) unplaceable in ESTBAN, this exposure is a lower bound "
                 "and the null should be read alongside that limitation.")
    lines.append("\n![](analysis/a13_exposure_rank.png)")
    lines.append("\n![](analysis/a13_exposure_eventstudy.png)")

    _figure_rank(d)
    _figure_eventstudy(d)
    update_section("a13_exposure", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("wrote a13 figures + block")
    log.info("Done.")


if __name__ == "__main__":
    main()
