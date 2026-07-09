"""analysis_1_rdit.py — national RDiT / interrupted-time-series baseline (Phase 0, P0a).

Author: Pedro Feijo de Moraes

The weak-but-necessary baseline (IDENTIFICATION.md §5 P0a): a regression-discontinuity-in-time /
interrupted-time-series estimate of a break in the national household-debt ratios at the Open
Finance **data-sharing** cutoff (Fase 2, 2021-08), and — the point of the exercise — how much of
that break SURVIVES conditioning on the dominant confounders (Selic, PIX, unemployment). A raw
break that vanishes once Selic/PIX enter is reported as such; that is the finding that motivates
the cross-sectional designs.

Model (HAC / Newey-West errors), running variable = months since cutoff c(t):
    y_t = α + τ·post_t + β·c(t) + δ·post_t·c(t) + γ'X_t + ε_t
τ = level break at the cutoff. Specs add controls cumulatively. Placebo cutoffs (2019-08, 2020-08)
must give τ≈0.

Outputs (Drafts/Open_Finance_Debt/analysis/):
    a1_rdit_results.md      spec table (τ, se, p) per outcome × spec + placebos
    a1_rdit.png             the two series with cutoff + fitted pre/post

Usage (from Open-Finance/Code/):
    python Open_Finance_Debt/analysis_1_rdit.py
"""
from __future__ import annotations

import logging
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
import statsmodels.api as sm  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Finance_Debt" / "analysis"
CUTOFF = pd.Timestamp("2021-08-01")       # Fase 2 — consent-based data sharing
WIN = (pd.Timestamp("2016-01-01"), pd.Timestamp("2024-12-01"))
OUTCOMES = {29034: "Comprometimento (serviço)", 29037: "Endividamento (estoque)"}
CONTROLS = {"macro": ["selic_meta_pct", "ipca_12m_pct", "unemployment_pct"],
            "pix": ["pix_payers_pf_natl", "pix_institutions_live"]}
log = logging.getLogger("rdit")


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def load_merged() -> pd.DataFrame:
    sgs = pd.read_csv(PROC / "bcb_sgs_panel.csv", parse_dates=["date"])
    conf = pd.read_csv(PROC / "confounders_panel.csv", parse_dates=["date"])
    wide = sgs[sgs["series_code"].isin(OUTCOMES)].pivot_table(
        index="date", columns="series_code", values="value").rename(columns=OUTCOMES)
    wide = wide.resample("MS").mean()
    df = wide.merge(conf.set_index("date"), left_index=True, right_index=True, how="left")
    return df.loc[(df.index >= WIN[0]) & (df.index <= WIN[1])].reset_index(names="date")


def rdit(df: pd.DataFrame, y: str, cutoff: pd.Timestamp, controls: list[str]) -> dict:
    d = df.dropna(subset=[y]).copy()
    d = d[(d["date"] >= cutoff - pd.DateOffset(months=48)) & (d["date"] <= cutoff + pd.DateOffset(months=40))]
    d["c"] = (d["date"].dt.year - cutoff.year) * 12 + (d["date"].dt.month - cutoff.month)
    d["post"] = (d["date"] >= cutoff).astype(float)
    X = pd.DataFrame({"post": d["post"], "c": d["c"], "post_c": d["post"] * d["c"]})
    for cc in controls:
        if cc in d:
            X[cc] = d[cc]
    X = sm.add_constant(X.dropna(axis=1, how="all"))
    m = sm.OLS(d[y].values, X.values, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": 8})
    i = list(X.columns).index("post")
    return {"tau": m.params[i], "se": m.bse[i], "p": m.pvalues[i], "n": int(m.nobs)}


def main() -> None:
    _setup_logging()
    df = load_merged()
    lines = ["#### P0a — National RDiT (interrupted time series)\n",
             f"Cutoff = **{CUTOFF.date()}** (Fase 2, data sharing). τ = level break; HAC(8) SE. "
             "Window ±4y. *A break that shrinks toward 0 as Selic/PIX enter is not identified as OF.*\n"]
    specs = [("(1) raw ITS", []),
             ("(2) + macro (Selic/IPCA/desemp.)", CONTROLS["macro"]),
             ("(3) + PIX adoption", CONTROLS["macro"] + CONTROLS["pix"])]
    for code, name in OUTCOMES.items():
        lines.append(f"\n## {name}\n")
        lines.append("| Spec | τ (break, p.p.) | SE | p | n |")
        lines.append("|---|---|---|---|---|")
        for label, ctrls in specs:
            r = rdit(df, name, CUTOFF, ctrls)
            lines.append(f"| {label} | {r['tau']:+.2f} | {r['se']:.2f} | {r['p']:.3f} | {r['n']} |")
        # placebos (raw spec, fake pre-period cutoffs)
        for pc in [pd.Timestamp("2019-08-01"), pd.Timestamp("2020-08-01")]:
            r = rdit(df, name, pc, [])
            lines.append(f"| _placebo cutoff {pc.date()}_ | {r['tau']:+.2f} | {r['se']:.2f} | {r['p']:.3f} | {r['n']} |")

    update_section("a01_rdit", "\n".join(lines))
    log.info("updated IDENTIFICATION.md (a01_rdit)")
    for ln in lines:
        log.info(ln)

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (code, name) in zip(axes, OUTCOMES.items()):
        d = df.dropna(subset=[name])
        ax.plot(d["date"], d[name], color="#0072B2", lw=1.8)
        ax.axvline(CUTOFF, ls="--", color="0.5", lw=1)
        ax.text(CUTOFF, ax.get_ylim()[1], " Fase 2", va="top", fontsize=8, color="0.4")
        ax.set_title(name); ax.set_ylabel("% da renda"); ax.grid(alpha=0.3)
    fig.suptitle("RDiT baseline — national household-debt ratios at the OF data-sharing cutoff")
    fig.tight_layout(); fig.savefig(OUT / "a1_rdit.png", bbox_inches="tight", dpi=130)
    log.info("wrote a1_rdit.png")
    log.info("Done.")


if __name__ == "__main__":
    main()
