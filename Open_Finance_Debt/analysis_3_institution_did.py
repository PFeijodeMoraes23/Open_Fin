"""analysis_3_institution_did.py — institution-level DiD (Phase 1, P1a — credible core).

Author: Pedro Feijo de Moraes

The design with genuine cross-sectional treatment variation (IDENTIFICATION.md §5 P1a): institution
× quarter PF credit (legacy IF.Data, scrape_18), with treatment = Open Finance mandatory participation
(prudential segments S1/S2 were compulsory under Res. Conjunta 1/2020; S3–S5 voluntary). Event study
around the Fase-2 data-sharing cutoff:

    y_{i,t} = α_i + λ_t + Σ_h β_h ( mandatory_i · 1[t = t*+h] ) + ε_{i,t}

Outcomes: log(PF carteira) and inadimplência (vencido>15d / carteira). Institution + quarter FE,
SE clustered by institution. To make treated (large incumbents) and control comparable, the estimation
universe is restricted to institutions above a PF-carteira floor.

CAVEATS (reported): (i) only ~12 mandatory institutions — large incumbents — vs a fringe of small
voluntary ones, so parallel trends is the key assumption to inspect in the leads; (ii) PIX-mandatory
overlaps the same banks; (iii) the outcome is bank credit SUPPLY, a step from household comprometimento.
A name-matched OF-participant treatment (panel_8) is run as a robustness contrast.

Outputs (Drafts/Open_Fin/Open_Finance_Debt/analysis/): a3_institution_did_results.md, a3_institution_did.png

Usage: python Open_Finance_Debt/analysis_3_institution_did.py [--floor 1e8]
"""
from __future__ import annotations

import argparse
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
from linearmodels.panel import PanelOLS  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
CUTOFF_ANOMES = 202109     # 2021Q3 quarter-end (Fase 2 = Aug-2021, first affected quarter Sep-2021)
log = logging.getLogger("inst_did")


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", str(s))
                  .encode("ascii", "ignore").decode().lower()).strip()


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def load(floor: float) -> pd.DataFrame:
    d = pd.read_csv(PROC / "institution_credit_panel.csv", dtype={"codinst": str})
    inst = d.groupby(["anomes", "codinst"]).agg(
        nome=("nome", "first"), segmento=("segmento", "first"),
        carteira=("carteira_pf", "sum"), vencido=("vencido15", "sum")).reset_index()
    inst["mandatory"] = inst["segmento"].isin(["S1", "S2"]).astype(int)
    inst["inadim"] = 100 * inst["vencido"] / inst["carteira"].where(inst["carteira"] > 0)
    inst["logcart"] = np.log(inst["carteira"].where(inst["carteira"] > 0))
    # quarter index (0.. ) and event time relative to cutoff
    inst["q"] = (inst["anomes"] // 100) * 4 + (inst["anomes"] % 100) // 3
    cut = (CUTOFF_ANOMES // 100) * 4 + (CUTOFF_ANOMES % 100) // 3
    inst["evt"] = inst["q"] - cut
    inst["post"] = (inst["q"] >= cut).astype(int)
    # restrict to institutions whose median carteira clears the floor (comparable universe)
    med = inst.groupby("codinst")["carteira"].median()
    keep = med[med >= floor].index
    inst = inst[inst["codinst"].isin(keep)].copy()
    # name-matched OF participant (panel_8) as robustness treatment
    try:
        part = pd.read_csv(PROC / "of_participation_institution.csv")
        of_names = {_norm(o) for o in part["organisation"].dropna()}
        # match a legacy institution to an OF participant if any OF org name is a token-substring
        def is_of(n):
            nn = _norm(n)
            return int(any(o and (o in nn or nn in o) for o in of_names))
        inst["of_participant"] = inst["nome"].map(is_of)
    except Exception:
        inst["of_participant"] = np.nan
    return inst


def _panel(dd, yvar):
    """Index by (institution, quarter); PanelOLS needs unique entity×time and finite y."""
    dd = dd.dropna(subset=[yvar]).copy()
    dd = dd[np.isfinite(dd[yvar])]
    dd = dd.drop_duplicates(["codinst", "q"]).set_index(["codinst", "q"])
    return dd


def event_study(d, yvar, treat):
    dd = d[(d["evt"] >= -12) & (d["evt"] <= 12)]
    dd = _panel(dd, yvar)
    cols = []
    for h in range(-12, 13):
        if h == -1:
            continue
        c = f"e{h:+d}"
        col = ((dd["evt"] == h) & (dd[treat] == 1)).astype(float)
        if col.sum() > 0:                      # keep only event-times with treated obs
            dd[c] = col; cols.append(c)
    res = PanelOLS(dd[yvar], dd[cols], entity_effects=True, time_effects=True,
                  drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    return {int(c[1:]): (res.params[c], res.std_errors[c]) for c in cols if c in res.params.index}


def static_did(d, yvar, treat):
    dd = _panel(d, yvar)
    dd["treat_post"] = dd[treat] * dd["post"]
    if dd["treat_post"].nunique() < 2:         # degenerate treatment -> skip
        return np.nan, np.nan, np.nan, int(len(dd))
    res = PanelOLS(dd[yvar], dd[["treat_post"]], entity_effects=True, time_effects=True,
                  drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    return res.params["treat_post"], res.std_errors["treat_post"], res.pvalues["treat_post"], int(res.nobs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=float, default=1e8, help="min median PF carteira (R$) to include")
    args = ap.parse_args()
    _setup_logging()
    d = load(args.floor)
    n_treat = d[d["mandatory"] == 1]["codinst"].nunique()
    n_ctrl = d[d["mandatory"] == 0]["codinst"].nunique()
    lines = ["#### P1a — Institution-level DiD\n",
             f"Treatment = mandatory OF (S1/S2). Universe: median PF carteira ≥ R$ {args.floor:,.0f} "
             f"→ {n_treat} treated vs {n_ctrl} control institutions. Inst+quarter FE, SE clustered by inst.\n",
             "**Caveats:** few, large treated units (parallel trends is the assumption to check in leads); "
             "PIX-mandatory overlaps; outcome = credit supply.\n"]
    lines.append("## Static DiD (treatment × post)\n")
    lines.append("| Outcome | Treatment | β | SE | p | n |")
    lines.append("|---|---|---|---|---|---|")
    for yv, ylab in [("logcart", "log(carteira)"), ("inadim", "inadimplência %")]:
        for tr in ["mandatory", "of_participant"]:
            if d[tr].notna().any():
                b, se, p, n = static_did(d, yv, tr)
                lines.append(f"| {ylab} | {tr} | {b:+.3f} | {se:.3f} | {p:.3f} | {n} |")

    # event study figure — OF participant (the treatment with a significant static effect); the
    # leads are the selection test: flat pre-trend ⇒ not driven by pre-existing divergence.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axhline(0, color="0.6", lw=0.8); ax.axvline(-0.5, ls="--", color="0.5", lw=1)
    for treat, col, lab in [("of_participant", "#0072B2", "OF participant"),
                            ("mandatory", "#D55E00", "mandatory S1/S2")]:
        es = event_study(d, "logcart", treat)
        hs = sorted(es); b = [es[h][0] for h in hs]; se = [es[h][1] for h in hs]
        ax.errorbar(hs, b, yerr=1.96 * np.array(se), fmt="o-", color=col, ms=3, capsize=2, label=lab, alpha=0.85)
    ax.legend(fontsize=8)
    ax.set_title("Institution DiD event study — log(PF carteira), treated vs control")
    ax.set_xlabel("quarters relative to Fase 2 (data sharing)"); ax.set_ylabel("differential log carteira")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "a3_institution_did.png", bbox_inches="tight", dpi=130)
    # pre-trend diagnostic: average of the lead (h<0) coefficients for of_participant
    es_op = event_study(d, "logcart", "of_participant")
    leads = [v[0] for h, v in es_op.items() if h < 0]
    lags = [v[0] for h, v in es_op.items() if h >= 0]
    lines.append(f"\n**Pre-trend diagnostic (of_participant):** mean lead (h<0) coef = "
                 f"{np.mean(leads):+.3f}, mean lag (h≥0) = {np.mean(lags):+.3f}. A rising pre-trend "
                 "(negative leads → 0) means the significant static β is driven by pre-existing "
                 "catch-up growth (SELECTION), not a post-cutoff OF effect — parallel trends fails, "
                 "so the +0.20 static estimate is NOT credible as causal.")
    lines.append(
        "\n*Figure.* Event-study coefficients (differential log PF carteira, treated − control) by "
        "quarter relative to Fase 2, normalized to h=−1; whiskers = 95% CI clustered by institution; "
        "blue = OF-participant treatment, orange = mandatory S1/S2. **The leads are the test:** flat "
        "pre-cutoff coefficients would support parallel trends. Instead the OF-participant leads "
        "**rise toward the cutoff** (pre-existing catch-up growth), so the significant static +0.20 "
        "is selection, not a post-cutoff OF effect — why this design is not credibly causal.")
    lines.append("\n![](analysis/a3_institution_did.png)")
    update_section("a03_institution", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("updated IDENTIFICATION.md (a03_institution)")
    log.info("Done.")


if __name__ == "__main__":
    main()
