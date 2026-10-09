"""analysis_11_comprometimento_state.py — comprometimento de renda: national decomposition + state analysis.

Author: Pedro Feijo de Moraes

Comprometimento de renda (debt-service ÷ income) is only available at the national level (BCB SGS) and
the UF level (our panel_2 construction). This does two things it enables:

  PART A — National juros/amortização decomposition. BCB publishes the identity
      29034 (serviço) = 29033 (juros) + 29036 (amortização), seasonally adjusted, housing-inclusive.
  The **juros** leg is mechanically Selic-driven (a confounder); the **amortização** leg is the real
  principal cash-flow burden. RDiT (as in analysis_1) on each leg at the OpFin data-sharing cutoff shows
  whether the comprometimento move is a rate artifact or a real household squeeze.

  PART B — State-level (UF) comprometimento. Using panel_2's constructed UF measure, run the exposure
  SDID (as in analysis_6) and a continuous-exposure DiD on comprometimento_total, its principal
  (amortização) leg, and the derived juros leg — does OpFin exposure move state comprometimento, and in
  which component?

Logs only (curated into IDENTIFICATION.md §12).

Usage: python Open_Finance_Debt/analysis_11_comprometimento_state.py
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
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analysis_1_rdit as a1  # noqa: E402
import analysis_6_synthdid as a6  # noqa: E402
import analysis_7_falsification as a7  # noqa: E402

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
log = logging.getLogger("comprometimento")
SGS = {29034: "servico", 29033: "juros", 29036: "amortizacao", 29037: "endividamento"}


def _setup_logging() -> None:
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def national_decomposition():
    sgs = pd.read_csv(PROC / "bcb_sgs_panel.csv", parse_dates=["date"])
    wide = sgs[sgs["series_code"].isin(SGS)].pivot_table(
        index="date", columns="series_code", values="value").rename(columns=SGS).resample("MS").mean()
    conf = pd.read_csv(PROC / "confounders_panel.csv", parse_dates=["date"]).set_index("date")
    df = wide.merge(conf, left_index=True, right_index=True, how="left").reset_index(names="date")
    # identity check
    chk = (df["servico"] - (df["juros"] + df["amortizacao"])).abs().mean()
    log.info("identity check |29034 - (29033+29036)| mean = %.3f p.p. (≈0 confirms decomposition)", chk)
    rows = []
    for leg in ["servico", "juros", "amortizacao"]:
        raw = a1.rdit(df, leg, a1.CUTOFF, [])
        mac = a1.rdit(df, leg, a1.CUTOFF, a1.CONTROLS["macro"])
        rows.append((leg, raw["tau"], raw["p"], mac["tau"], mac["p"]))
    return rows


def state_analysis():
    d = pd.read_csv(PROC / "constructed_debt_burden_uf.csv")
    d["juros_pct"] = d["comprometimento_total_pct"] - d["comprometimento_principal_pct"]
    # UF exposure -> treated/control terciles (as in analysis_6)
    exp = pd.read_csv(PROC / "of_exposure_muni.csv", dtype={"codmun_ibge": str})
    ufx = exp.groupby("uf").apply(lambda g: np.average(g["of_exposure_mandatory"], weights=g["pre_credit_total"]),
                                  include_groups=False)
    q1, q2 = ufx.quantile([1 / 3, 2 / 3])
    a6.TREATED = set(ufx[ufx >= q2].index); a6.CONTROL = set(ufx[ufx <= q1].index)
    ufz = ((ufx - ufx.mean()) / ufx.std()).rename("expz")

    sdid_rows, did_rows = [], []
    for col, lab in [("comprometimento_total_pct", "Comprometimento total"),
                     ("comprometimento_principal_pct", "  · amortização (principal)"),
                     ("juros_pct", "  · juros (rate×stock)")]:
        r = a6.run(d, col)
        t = r["tau"] / r["se"] if r["se"] and not np.isnan(r["se"]) else np.nan
        sdid_rows.append((lab, r["tau"], r["se"], t))
        # continuous-exposure DiD (UF×year), 2013-2024
        p = d[(d["year"] >= 2013) & (d["year"] <= 2024)][["uf", "year", col]].dropna().copy()
        p["expz"] = p["uf"].map(ufz)
        p["tp"] = p["expz"] * (p["year"] >= 2021)
        b, se, pv, n = a7.did(p, col, "uf", "year", "tp")
        did_rows.append((lab, b, se, pv, n))
    return sdid_rows, did_rows


def _figure_decomp(rows) -> None:
    """Grouped bars of the RDiT break τ for each comprometimento leg (serviço = juros + amortização),
    raw vs +macro controls — both the interest and the real-amortização legs collapse toward 0."""
    legs = [r[0] for r in rows]
    raw = [r[1] for r in rows]; mac = [r[3] for r in rows]
    x = np.arange(len(legs)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.axhline(0, color="0.55", lw=1)
    ax.bar(x - w / 2, raw, w, color="#D55E00", label="raw τ")
    ax.bar(x + w / 2, mac, w, color="#0072B2", label="+ macro (Selic/IPCA/desemp.) τ")
    for xi, v in zip(x - w / 2, raw):
        ax.annotate(f"{v:+.1f}", (xi, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, mac):
        ax.annotate(f"{v:+.1f}", (xi, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(legs, fontsize=9)
    ax.set_ylabel("τ (level break, p.p.)"); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    ax.set_title("Comprometimento RDiT break by leg — both legs vanish under macro controls")
    fig.tight_layout(); OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "a11_decomp.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def main() -> None:
    _setup_logging()
    lines = ["#### Comprometimento — decomposition & state-level",
             "**Part A — National decomposition** (identity 29034 serviço = 29033 juros + 29036 amortização), "
             "RDiT at the cutoff, raw → +macro controls:\n",
             "| Leg | raw τ | raw p | +macro τ | +macro p |", "|---|---|---|---|---|"]
    decomp = national_decomposition()
    for leg, rt, rp, mt, mp in decomp:
        lines.append(f"| {leg} | {rt:+.2f} | {rp:.3f} | {mt:+.2f} | {mp:.3f} |")
    _figure_decomp(decomp)
    lines.append("\n![](analysis/a11_decomp.png)")
    sdid_rows, did_rows = state_analysis()
    lines += ["\n**Part B — State (UF) comprometimento**, SDID (high vs low OpFin exposure):\n",
              "| Component | SDID τ (p.p.) | SE | t |", "|---|---|---|---|"]
    for lab, tau, se, t in sdid_rows:
        lines.append(f"| {lab} | {tau:+.2f} | {se:.2f} | {t:+.2f} |")
    lines += ["\ncontinuous UF exposure×post DiD (per SD):\n",
              "| Component | β/SD | SE | p | n |", "|---|---|---|---|---|"]
    for lab, b, se, p, n in did_rows:
        lines.append(f"| {lab} | {b:+.3f} | {se:.3f} | {p:.3f} | {n} |")
    lines.append("\n**Reading:** the national comprometimento break vanishes under macro controls in *both* "
                 "the juros (Selic) and the real amortização legs; state comprometimento shows no OpFin-exposure "
                 "effect in any component. A municipal comprometimento is not constructible (ESTBAN has no "
                 "amortization flow); the fine-geo alternative is `panel_10`'s municipal endividamento-to-income.")
    update_section("a11_comprometimento", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("Done.")


if __name__ == "__main__":
    main()
