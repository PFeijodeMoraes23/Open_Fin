"""analysis_12_institution_usage.py — institution-level OF-USAGE design (pooled + B/D split).

Author: Pedro Feijo de Moraes

Replaces the noisy API/participant proxies with the refined **consent-gated receiver-side usage**
measure (`panel_11_of_usage.py`) and runs a POOLED institution regression (one OF effect) plus a
split by the Deposit-Competition **B (brick-and-mortar) vs D (digital)** classification (derived
read-only from `market_panel_with_fees.csv`: D iff CODMUN_IBGE==0).

Unit = institution × quarter; outcome = log PF carteira (IF.Data, `institution_credit_panel`).
Treatment = standardized `usage_receiver_share` (transactional-data client share), a cross-sectional
institution trait mapped to the credit panel by name → `of_usage_institution`/`of_participation`.

Designs:
  - Cross-sectional intensity (pooled one effect): usage_z × 1[t≥cutoff], inst+quarter FE, cluster inst,
    at cutoff 2021Q3 AND (robustness) 2023Q1.
  - B/D heterogeneity: usage_z × post and usage_z × post × 1[D].
  - Within-2023 time-varying: quarterly usage_{i,t} (of_usage_institution_q) on 2023-24 credit.
  - Falsification: placebo 2018Q3 cutoff; PJ is covered in analysis_7 (household-specificity).

CAVEAT (stated in the block): usage is observed 2023→ only — a POST-treatment trait — so the
cross-sectional design is a dose-response/heterogeneity correlation, not clean 2021 identification.

Auto-writes its results into IDENTIFICATION.md §12 (report_section) and saves figures.

Usage: python Open_Finance_Debt/analysis_12_institution_usage.py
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
from matplotlib.patches import Patch  # noqa: E402

import analysis_3_institution_did as a3  # noqa: E402
import analysis_7_falsification as a7  # noqa: E402

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Finance_Debt" / "analysis"
MARKET = paths.OPEN_FINANCE / "BCB" / "Egan_et_al_2025_Rep" / "processed" / "market_panel_with_fees.csv"
# quarter index MUST match analysis_3.load: q = (anomes//100)*4 + (anomes%100)//3
def _qidx(anomes):
    return (anomes // 100) * 4 + (anomes % 100) // 3
CUT21 = _qidx(202109)      # 2021Q3
CUT23 = _qidx(202303)      # 2023Q1
PLACEBO18 = _qidx(201809)  # 2018Q3

# ---- bank-type colors: a cross-paper contract, not a local palette choice ----
# B (brick-and-mortar / incumbent) is BLUE and D (digital) is ORANGE-RED, exactly
# as the sibling papers color them: Egan_et_al_2025_Rep/desc_2.py defines
# B_COLOR = "#1565C0" / D_COLOR = "#E64A19", and Open_Finance_Competition/
# net_4_viz.py carries the same pair as module-level BD_COLOR/BD_NAME. A reader
# holding these papers side by side must never see blue mean "incumbent" in one
# and "digital" in another, so do NOT "fix" these back to the old, reversed
# #D55E00 / #0072B2 pair this file used to carry.
# They are repeated here rather than imported because Open_Finance_Debt has no
# code dependency on Open_Finance_Competition -- the arrow runs the other way
# (net_4_viz.py puts Open_Finance_Debt on sys.path) -- and importing net_4_viz
# would pull pyvis/networkx in, and mutate sys.path, for two dict literals.
BD_COLOR = {"B": "#1565C0", "D": "#E64A19"}
BD_NAME = {"B": "brick-and-mortar", "D": "digital"}
log = logging.getLogger("inst_usage")


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


import re, unicodedata  # noqa: E402


def _norm(s):  # must match panel_12.norm (used to key ifdata_name_cnpj.csv)
    return re.sub(r"[^a-z0-9 ]+", " ", unicodedata.normalize("NFKD", str(s))
                  .encode("ascii", "ignore").decode().lower()).strip()


def bank_type_map():
    """cnpj_root → 'B'/'D' from the Deposit-Competition market panel (read-only)."""
    mp = pd.read_csv(MARKET, usecols=["CNPJ_Lider", "CODMUN_IBGE"], dtype=str)
    dd = mp["CNPJ_Lider"].astype(str).str.split(".").str[0].str.replace(r"\D", "", regex=True)
    mp["cnpj_root"] = dd.where(dd.str.len() <= 8, dd.str[:8]).str.zfill(8)
    mp["is_D"] = mp["CODMUN_IBGE"].astype(str).str.split(".").str[0] == "0"
    return mp.groupby("cnpj_root")["is_D"].max().map({True: "D", False: "B"})


def build():
    """Join on CNPJ root (panel_12 crosswalks), not fuzzy names."""
    d = a3.load(0)                                            # inst × quarter, has nome, q, logcart
    # (1) credit-panel codinst → cnpj_root via IF.Data List CodInst (clean id join, no name fuzzing)
    reg = pd.read_csv(PROC / "ifdata_name_cnpj.csv", dtype={"cnpj_root": str, "codinst": str})
    reg["cnpj_root"] = reg["cnpj_root"].str.zfill(8)
    reg["codinst"] = reg["codinst"].str.replace(r"\D", "", regex=True)
    code2cnpj = reg.dropna(subset=["codinst"]).drop_duplicates("codinst").set_index("codinst")["cnpj_root"]
    name2cnpj = reg.drop_duplicates("norm_name").set_index("norm_name")["cnpj_root"]
    dc = d["codinst"].astype(str).str.replace(r"\D", "", regex=True)
    d["cnpj_root"] = dc.map(code2cnpj)
    # name fallback for any codinst the List doesn't carry
    miss = d["cnpj_root"].isna()
    d.loc[miss, "cnpj_root"] = d.loc[miss, "nome"].map(_norm).map(name2cnpj)
    # (2) usage by cnpj_root (directory-based, panel_11 + panel_12)
    us = pd.read_csv(PROC / "of_usage_institution.csv", dtype={"cnpj_root": str})
    us["cnpj_root"] = us["cnpj_root"].str.replace(r"\D", "", regex=True).str.zfill(8)
    # SUM across dashboard orgs sharing a CNPJ root — with the full roster (scrape_20)
    # conglomerates appear as several entities; keeping only the largest would
    # understate their dose.
    c2u = (us.dropna(subset=["cnpj_root"]).groupby("cnpj_root")["usage_receiver_share"].sum())
    d["usage"] = d["cnpj_root"].map(c2u).fillna(0.0)
    sd = d.loc[d["usage"] > 0, "usage"].std()
    d["usage_z"] = d["usage"] / (sd if sd and sd > 0 else 1.0)
    # (3) bank_type by cnpj_root (Deposit-Competition panel)
    d["bank_type"] = d["cnpj_root"].map(bank_type_map())
    d["D"] = (d["bank_type"] == "D").astype(float)
    # (4) delinquency-DEPTH tiers from the risk-rating table (scrape_18 table 67, TOTAL credit).
    #     BCB Res.2682 ratings are risk-based, so B/C include many current loans — only the deep
    #     tail is reliably arrears-driven: delay_90p = E-H (≈90+ day / problem-loan tail),
    #     delay_H = H (≈>180d, loss). Total-portfolio (not PF-isolated) — stated as a caveat.
    try:
        rr = pd.read_csv(PROC / "institution_risk_rating_panel.csv", dtype={"codinst": str})
        for c in ["total_credit", "e", "f", "g", "h"]:
            rr[c] = pd.to_numeric(rr[c], errors="coerce")
        tc = rr["total_credit"].where(rr["total_credit"] > 0)
        rr["delay_90p"] = 100 * (rr["e"] + rr["f"] + rr["g"] + rr["h"]) / tc
        rr["delay_H"] = 100 * rr["h"] / tc
        rr["codinst"] = rr["codinst"].str.replace(r"\D", "", regex=True)
        rk = rr.dropna(subset=["codinst"]).drop_duplicates(["codinst", "anomes"])
        d["_ck"] = d["codinst"].astype(str).str.replace(r"\D", "", regex=True)
        d = d.merge(rk[["codinst", "anomes", "delay_90p", "delay_H"]],
                    left_on=["_ck", "anomes"], right_on=["codinst", "anomes"],
                    how="left", suffixes=("", "_r")).drop(columns=["_ck", "codinst_r"], errors="ignore")
    except Exception as exc:
        log.warning("rating-tier merge skipped: %s", exc)
        d["delay_90p"] = np.nan; d["delay_H"] = np.nan
    # cluster key = conglomerate (CNPJ root): several codinst share one CNPJ and one usage value,
    # so SEs must be clustered at that level; unmatched institutions are their own singleton cluster.
    d["clus"] = d["cnpj_root"].fillna("i" + d["codinst"].astype(str))
    return d


def did(d, ycol, tp_cols):
    """entity(codinst)+quarter FE, SEs clustered at the CONGLOMERATE (cnpj_root) level."""
    dd = d.dropna(subset=[ycol]).copy(); dd = dd[np.isfinite(dd[ycol])]
    dd = dd.drop_duplicates(["codinst", "q"]).dropna(subset=tp_cols + ["clus"])
    dd = dd.set_index(["codinst", "q"])
    dd["_clus"] = pd.factorize(dd["clus"])[0]
    res = PanelOLS(dd[ycol], dd[tp_cols], entity_effects=True, time_effects=True,
                   drop_absorbed=True).fit(cov_type="clustered", clusters=dd[["_clus"]])
    return res


OUTCOMES = [("logcart", "log PF carteira (credit growth)", "log pts"),
            ("inadim", "inadimplência (default rate)", "p.p.")]


def _outcome_block(d, ycol, ylab, unit):
    """Pooled (2 cutoffs) + 2018 placebo + B/D split for one outcome."""
    ln = [f"\n**Outcome: {ylab}** — β in {unit} per SD of usage.\n",
          "| Spec | β (usage_z × post) | SE | p | n |", "|---|---|---|---|---|"]
    for cut, lab in [(CUT21, "pooled, cutoff 2021Q3"), (CUT23, "pooled, cutoff 2023Q1")]:
        d["tp"] = d["usage_z"] * (d["q"] >= cut)
        r = did(d, ycol, ["tp"])
        ln.append(f"| {lab} | {r.params['tp']:+.3f} | {r.std_errors['tp']:.3f} | "
                  f"{r.pvalues['tp']:.3f} | {int(r.nobs)} |")
    dp = d[d["q"] < CUT21].copy(); dp["tp"] = dp["usage_z"] * (dp["q"] >= PLACEBO18)
    r = did(dp, ycol, ["tp"])
    ln.append(f"| _placebo cutoff 2018Q3 (pre-only)_ | {r.params['tp']:+.3f} | {r.std_errors['tp']:.3f} "
              f"| {r.pvalues['tp']:.3f} | {int(r.nobs)} |")
    d["tp"] = d["usage_z"] * (d["q"] >= CUT21); d["tpD"] = d["tp"] * d["D"]
    r = did(d.dropna(subset=["D"]), ycol, ["tp", "tpD"])
    ln += ["\n_B/D heterogeneity (cutoff 2021Q3):_\n", "| Term | β | SE | p |", "|---|---|---|---|",
           f"| usage_z×post (B baseline) | {r.params['tp']:+.3f} | {r.std_errors['tp']:.3f} | {r.pvalues['tp']:.3f} |",
           f"| + usage_z×post×D (extra for digital) | {r.params['tpD']:+.3f} | {r.std_errors['tpD']:.3f} | {r.pvalues['tpD']:.3f} |"]
    return ln


def _delay_decomp(d, w):
    """Compact table: pooled (2 cutoffs) + 2018 placebo + within-2023 for the delay-depth tiers,
    so we can see whether OF usage shifts the DEEP arrears tail vs mild delinquency."""
    tiers = [("inadim", "PF arrears >15d (table 62)"),
             ("delay_90p", "tail E–H ≈90+ days (total credit)"),
             ("delay_H", "deep H ≈>180 days (total credit)")]
    ln = ["\n**Delinquency-depth decomposition** — β (p.p. per SD usage), p in ( ):\n",
          "| Delay tier | pooled 2021Q3 | pooled 2023Q1 | placebo 2018Q3 | within-2023 |",
          "|---|---|---|---|---|"]

    def cell(res, key):
        return f"{res.params[key]:+.3f} ({res.pvalues[key]:.2f})"
    for ycol, lab in tiers:
        cells = []
        for cut in (CUT21, CUT23):
            d["tp"] = d["usage_z"] * (d["q"] >= cut)
            try:
                cells.append(cell(did(d, ycol, ["tp"]), "tp"))
            except Exception:
                cells.append("—")
        dp = d[d["q"] < CUT21].copy(); dp["tp"] = dp["usage_z"] * (dp["q"] >= PLACEBO18)
        try:
            cells.append(cell(did(dp, ycol, ["tp"]), "tp"))
        except Exception:
            cells.append("—")
        if w is not None:
            try:
                cells.append(cell(did(w, ycol, ["u_z"]), "u_z"))
            except Exception:
                cells.append("—")
        else:
            cells.append("—")
        ln.append(f"| {lab} | " + " | ".join(cells) + " |")
    return ln


def main() -> None:
    _setup_logging()
    d = build()
    n_users = (d.drop_duplicates("codinst")["usage"] > 0).sum()
    bd = d.drop_duplicates("codinst")["bank_type"].value_counts(dropna=False).to_dict()
    n_clus = d.loc[d["usage"] > 0, "clus"].nunique()
    lines = ["#### Institution-level OF *usage* (pooled + B/D split)",
             f"Refined consent-gated **receiver-side** usage (panel_11), mapped to {n_users} credit-panel "
             f"institutions ({n_clus} distinct conglomerates); B/D from the Deposit-Competition panel "
             f"(B={bd.get('B',0)}, D={bd.get('D',0)}, unmatched={bd.get(np.nan,0)}). Two outcomes; inst+quarter "
             "FE; **SEs clustered at the conglomerate (CNPJ root) level** — several `codinst` share one CNPJ and "
             "one usage value. **Caveat:** usage is 2023→ (post-treatment) — a dose-response, not 2021 identification."]
    for ycol, ylab, unit in OUTCOMES:
        lines += _outcome_block(d, ycol, ylab, unit)

    # within-2023 time-varying (both outcomes)
    try:
        q = pd.read_csv(PROC / "of_usage_institution_q.csv", dtype={"cnpj_root": str})
        q["cnpj_root"] = q["cnpj_root"].str.replace(r"\D", "", regex=True).str.zfill(8)
        qg = q.dropna(subset=["cnpj_root"]).groupby(["cnpj_root", "yq"])["usage_receiver_share"].mean().reset_index()
        qg["q"] = qg["yq"] + 1          # align usage yq (Q1=0..) to a3 q (Q1=1..)
        cred = d[["codinst", "cnpj_root", "clus", "q", "logcart", "inadim",
                  "delay_90p", "delay_H"]].dropna(subset=["cnpj_root"]).copy()
        w = cred.merge(qg[["cnpj_root", "q", "usage_receiver_share"]], on=["cnpj_root", "q"], how="inner")
        w = w[w["q"] >= CUT23]
        sd = w["usage_receiver_share"].std()
        w["u_z"] = w["usage_receiver_share"] / (sd if sd else 1)
        wl = ["\n**Within-2023 time-varying** (contemporaneous usage_{i,t} on 2023-24 credit):", ""]
        for ycol, ylab, unit in OUTCOMES:
            rr = did(w, ycol, ["u_z"])
            wl.append(f"- {ylab}: β = {rr.params['u_z']:+.3f} {unit} "
                      f"(SE {rr.std_errors['u_z']:.3f}, p {rr.pvalues['u_z']:.3f}, n {int(rr.nobs)}).")
        lines += wl
    except Exception as exc:
        log.warning("within-2023 skipped: %s", exc); w = None

    # delinquency-DEPTH decomposition: does OF usage move the deep-arrears tail specifically?
    lines += _delay_decomp(d, w)

    lines.append("\n**Reading:** heavier real OF users show faster PF-credit growth post-cutoff (clean 2018 "
                 "placebo), with no significant B-vs-D difference; loan performance — PF arrears (>15d) and the "
                 "risk-rating deep-arrears tail (E–H ≈ 90+ days, H ≈ >180 days, total credit) — tests whether the "
                 "extra credit deteriorated. All subject to the post-2023 measurement caveat, and the delay-depth "
                 "tiers are a **risk-rating proxy on total (not PF) credit** — the finest arrears split IF.Data exposes.")

    # figures
    _figures(d)
    _delay_figure(d)
    lines.append("\n![](analysis/a12_usage_validation.png)\n\n![](analysis/a12_usage_bd.png)"
                 "\n\n![](analysis/a12_delay_depth.png)")

    update_section("a12_usage", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("Done.")


def _delay_figure(d):
    """Deep-arrears vs OF usage, by bank type — does heavier real OF use track worse (or better)
    delinquency depth? Uses the usage-era (2023→) mean of each institution's rating-tail shares."""
    g = d[(d["usage"] > 0) & (d["q"] >= CUT23)].copy()
    agg = g.groupby("codinst").agg(usage=("usage", "first"), bt=("bank_type", "first"),
                                   tail=("delay_90p", "mean"), deep=("delay_H", "mean")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for axi, (ycol, ylab) in zip(ax, [("tail", "E–H tail (≈90+ days), %"),
                                      ("deep", "deep H (≈>180 days), %")]):
        sub = agg.dropna(subset=[ycol, "usage"])
        for bt_lab in ("B", "D"):
            s = sub[sub["bt"] == bt_lab]
            axi.scatter(s["usage"], s[ycol], s=32, color=BD_COLOR[bt_lab], alpha=0.75,
                        label=f"{bt_lab} ({BD_NAME[bt_lab]}, n={len(s)})")
        if len(sub) >= 3:                     # overall linear guide + correlation
            b, a = np.polyfit(sub["usage"], sub[ycol], 1)
            xs = np.linspace(sub["usage"].min(), sub["usage"].max(), 20)
            axi.plot(xs, a + b * xs, color="0.35", lw=1.4, ls="--")
            r = sub["usage"].corr(sub[ycol])
            axi.set_title(f"{ylab.split(',')[0]}  (corr={r:+.2f})")
        axi.set_xlabel("OF receiver-usage share"); axi.set_ylabel(ylab)
        axi.grid(alpha=0.3); axi.legend(fontsize=8)
    fig.suptitle("Delinquency depth vs real OF usage, by bank type (2023→ usage era)")
    fig.tight_layout(); fig.savefig(OUT / "a12_delay_depth.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def _figures(d):
    us = pd.read_csv(PROC / "of_usage_institution.csv")
    ow = pd.read_csv(PROC / "of_org_week.csv")
    raw = ow.groupby("organisation")["total"].sum().rename("raw").reset_index()
    c = us[["organisation", "usage_receiver_share"]].merge(raw, on="organisation", how="left").dropna()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    # neutral gray: this panel pools ALL institutions, so it must not wear a
    # color that means "B" in the bank-type panel beside it.
    ax[0].scatter(c["raw"] / 1e9, c["usage_receiver_share"], s=18, color="#666666", alpha=0.7)
    for _, r in c.nlargest(4, "usage_receiver_share").iterrows():
        ax[0].annotate(str(r["organisation"])[:10], (r["raw"] / 1e9, r["usage_receiver_share"]),
                       fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[0].set_xscale("log"); ax[0].set_xlabel("raw total API calls (bi, log)")
    ax[0].set_ylabel("refined receiver-usage share"); ax[0].set_title("Refined usage vs raw API volume")
    ax[0].grid(alpha=0.3)
    # B/D distribution of usage
    bt = bank_type_map()
    us["cnpj_root"] = us["cnpj_root"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(8).str[:8]
    us["bank_type"] = us["cnpj_root"].map(bt)
    for bt_lab in ("B", "D"):
        v = us[us["bank_type"] == bt_lab]["usage_receiver_share"].dropna()
        if len(v):
            ax[1].hist(v, bins=15, alpha=0.55, color=BD_COLOR[bt_lab],
                       label=f"{bt_lab} ({BD_NAME[bt_lab]}, n={len(v)})")
    ax[1].set_xlabel("receiver-usage share"); ax[1].set_ylabel("institutions")
    ax[1].set_title("OF usage by bank type (B vs D)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "a12_usage_validation.png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    # separate B/D file referenced in the block (reuse the same 2-panel image name split)
    fig2, ax2 = plt.subplots(figsize=(7.5, 4))
    top = us.dropna(subset=["usage_receiver_share"]).nlargest(12, "usage_receiver_share")
    colors = top["bank_type"].map(BD_COLOR).fillna("0.6")
    ax2.barh(top["organisation"].astype(str).str[:18], top["usage_receiver_share"], color=colors)
    ax2.invert_yaxis(); ax2.set_xlabel("receiver-usage share")
    ax2.set_title("Top OF data-receivers by refined usage share")
    # the legend decodes the colors, so the title does not have to
    handles = [Patch(color=BD_COLOR[b], label=f"{b} ({BD_NAME[b]})") for b in ("B", "D")]
    if top["bank_type"].isna().any():
        handles.append(Patch(color="0.6", label="unmatched"))
    ax2.legend(handles=handles, fontsize=8, loc="lower right")
    ax2.grid(alpha=0.3, axis="x")
    fig2.tight_layout(); fig2.savefig(OUT / "a12_usage_bd.png", bbox_inches="tight", dpi=130)
    plt.close(fig2)


if __name__ == "__main__":
    main()
