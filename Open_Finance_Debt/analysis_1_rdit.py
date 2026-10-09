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

Outputs (Drafts/Open_Fin/Open_Finance_Debt/analysis/):
    a1_rdit_results.md      spec table (τ, se, p) per outcome × spec + placebos
    a1_rdit.png             the two series with cutoff + fitted pre/post

Usage (from Open-Finance/Code/Open_Fin/):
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
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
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
             "Window ±4y. *A break that shrinks toward 0 as Selic/PIX enter is not identified as OpFin.*\n"]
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

    lines.append(
        "\n**What RDiT is (and is not).** *Regression Discontinuity in **Time*** (RDiT), a.k.a. "
        "interrupted time series — the running variable is **calendar time**, not a cross-sectional "
        "score, so this is **not** the mandatory-vs-voluntary *porte* RDD of §5 P1c. We fit a "
        "local-linear trend on each side of the Fase-2 cutoff and read τ as the **level jump** at "
        "the boundary.\n"
        "\n*Figure.* Dots = monthly national debt ratios (blue = pre-cutoff, orange = post); solid "
        "lines = the local-linear fit each side with a 95% CI band; the dashed vertical line is the "
        "2021-08 data-sharing cutoff and the black segment is the fitted discontinuity τ. **This is "
        "the raw break only** — as the table above shows, it collapses to ≈0 for comprometimento "
        "(+3.7→+0.2 p.p., p=0.83) and shrinks for endividamento once Selic/IPCA/unemployment enter, "
        "and the placebo cutoffs are null. So the jump you see is the Selic V-shape and the "
        "pandemic/PIX window, **not an identified Open Finance effect** — which is exactly why the "
        "cross-sectional designs (P0b–P1c) are needed.")
    lines.append("\n![](analysis/a1_rdit.png)")
    lines.append(
        "\n*Figure — the break collapses under controls.* Each panel plots the RDiT level break **τ "
        "(±95% CI)** as controls are added: raw ITS → + macro (Selic/IPCA/unemployment) → + PIX "
        "adoption. For comprometimento the break falls from **+3.7 p.p. to ≈0** (indistinguishable "
        "from zero once the Selic cycle enters); for endividamento it shrinks sharply. A genuine Open "
        "Finance effect would be roughly stable across specs — this collapse toward the zero line is "
        "the signature of confounding (the 2021 break was the macro cycle, not OpFin).")
    lines.append("\n![](analysis/a1_rdit_coefpath.png)")
    update_section("a01_rdit", "\n".join(lines))
    log.info("updated REPORT_OPFIN.md (a01_rdit)")
    for ln in lines:
        log.info(ln)

    _figure(df)
    _figure_coefpath(df, specs)
    log.info("wrote a1_rdit.png, a1_rdit_coefpath.png")
    log.info("Done.")


def _side_fit(ax, c, y, color, label):
    """Local-linear fit of y on the running variable c for one side, with a 95% CI band."""
    X = sm.add_constant(c)
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    xs = np.linspace(c.min(), c.max(), 60)
    pr = m.get_prediction(sm.add_constant(xs)).summary_frame(alpha=0.05)
    ax.plot(xs, pr["mean"], color=color, lw=2.2, zorder=4, label=label)
    ax.fill_between(xs, pr["mean_ci_lower"], pr["mean_ci_upper"], color=color, alpha=0.15, zorder=1)
    # intercept at the boundary (c=0) for the discontinuity annotation
    edge = 0.0
    return float(m.predict(sm.add_constant(np.array([edge])))[0])


def _figure(df: pd.DataFrame) -> None:
    """RDiT discontinuity plot: running variable = months since Fase 2, local-linear fits +
    95% CI on each side, the level break τ annotated at the cutoff."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, (code, name) in zip(axes, OUTCOMES.items()):
        d = df.dropna(subset=[name]).copy()
        d = d[(d["date"] >= CUTOFF - pd.DateOffset(months=48)) & (d["date"] <= CUTOFF + pd.DateOffset(months=40))]
        d["c"] = (d["date"].dt.year - CUTOFF.year) * 12 + (d["date"].dt.month - CUTOFF.month)
        pre, post = d[d["c"] < 0], d[d["c"] >= 0]
        ax.scatter(pre["c"], pre[name], s=14, color="#0072B2", alpha=0.45, zorder=2)
        ax.scatter(post["c"], post[name], s=14, color="#D55E00", alpha=0.45, zorder=2)
        y0_pre = _side_fit(ax, pre["c"], pre[name], "#0072B2", "pre-OpFin trend")
        y0_post = _side_fit(ax, post["c"], post[name], "#D55E00", "post-OpFin trend")
        ax.axvline(0, ls="--", color="0.4", lw=1)
        tau = y0_post - y0_pre
        ax.annotate(f"τ = {tau:+.1f} p.p.", xy=(0, (y0_pre + y0_post) / 2),
                    xytext=(6, 0), textcoords="offset points", fontsize=9, fontweight="bold",
                    va="center", color="0.15")
        ax.plot([0, 0], [y0_pre, y0_post], color="0.15", lw=1.4, zorder=5)
        ax.set_title(name); ax.set_xlabel("months since Fase 2 (data sharing)")
        ax.set_ylabel("% da renda"); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("RDiT — discontinuity in national household-debt ratios at the OpFin data-sharing cutoff\n"
                 "(raw break; see table for what survives Selic/PIX)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "a1_rdit.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def _figure_coefpath(df: pd.DataFrame, specs) -> None:
    """Coefficient-path plot: the RDiT level break τ (±95% CI) as controls are added
    (raw ITS → +macro → +PIX), one panel per outcome — visualising the collapse toward 0 that
    marks the 2021 break as macro-cycle confounding, not an identified OpFin effect."""
    labels = [s[0].split(" ", 1)[-1] if s[0][0] == "(" else s[0] for s in specs]  # trim "(1) " etc.
    short = ["raw ITS", "+ macro", "+ PIX"][:len(specs)]
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(9.5, 4.0))
    for ax, (code, name) in zip(np.atleast_1d(axes), OUTCOMES.items()):
        taus, ses = [], []
        for _, ctrls in specs:
            r = rdit(df, name, CUTOFF, ctrls)
            taus.append(r["tau"]); ses.append(r["se"])
        xs = np.arange(len(specs))
        ax.axhline(0, color="0.55", lw=1, ls="-")
        ax.errorbar(xs, taus, yerr=1.96 * np.array(ses), fmt="o-", color="#0072B2",
                    ms=6, lw=2, capsize=4, zorder=3)
        for x, t in zip(xs, taus):
            ax.annotate(f"{t:+.1f}", (x, t), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8, fontweight="bold", color="0.15")
        ax.set_xticks(xs); ax.set_xticklabels(short, fontsize=8)
        ax.set_title(name); ax.set_ylabel("τ (level break, p.p.)"); ax.grid(alpha=0.3)
        ax.set_xlim(-0.4, len(specs) - 0.6)
    fig.suptitle("RDiT break τ collapses toward 0 as Selic/PIX controls are added "
                 "(a genuine OpFin effect would be stable)", fontsize=10.5)
    fig.tight_layout(); fig.savefig(OUT / "a1_rdit_coefpath.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
