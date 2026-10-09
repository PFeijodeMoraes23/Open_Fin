"""analysis_7_falsification.py — falsification / placebo checks (group 1).

Author: Pedro Feijo de Moraes

Four falsification tests for the credible cross-sectional designs (should all be ~0 if the null is
genuine and the machinery is not manufacturing effects):

  (a) In-time placebo cutoffs — fake 2018Q3 cutoff on the PRE-2021 sample (P1a institution, P1b
      shift-share). A non-zero "effect" at a fake pre-period date would indict the design.
  (b) Donut — drop the ±1-quarter transition window and re-estimate (anticipation robustness).
  (c) OF-insensitive-modality placebo — rerun the institution DiD on the RIGID modality book
      (habitacional + consignado) vs the SENSITIVE book (cartão + pessoal-não-consignado + veículos).
      OF data sharing should touch the screening-sensitive book more, not the rigid one.
  (d) PJ-credit placebo — OF data sharing is a household (PF) mechanism; at UF level, does OF exposure
      "move" PJ credit like PF? (SCR by cliente). Same movement ⇒ generic bank shock, not OF.

Outcome throughout = credit STOCK (log carteira / log credit) = the endividamento side (comprometimento
de renda is not available below the national/UF level; see IDENTIFICATION.md §12 clarification).

Outputs (Drafts/Open_Fin/Open_Finance_Debt/analysis/): a7_falsification_results.md

Usage: python Open_Finance_Debt/analysis_7_falsification.py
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
    ensure_module("linearmodels", __file__)
except Exception:
    pass
from utils import paths  # noqa: E402
from utils.report_section import update_section  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from linearmodels.panel import PanelOLS  # noqa: E402

import analysis_3_institution_did as a3  # noqa: E402
import analysis_4_shiftshare as a4  # noqa: E402

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
log = logging.getLogger("falsification")


def _norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", unicodedata.normalize("NFKD", str(s))
                  .encode("ascii", "ignore").decode().lower())


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def did(d, y, entity, tcol, tp):
    """Two-way FE DiD on interaction column `tp`, clustered by entity."""
    d = d.dropna(subset=[y]).copy()
    d = d[np.isfinite(d[y])]
    if d[tp].nunique() < 2:
        return np.nan, np.nan, np.nan, len(d)
    d = d.drop_duplicates([entity, tcol]).set_index([entity, tcol])
    r = PanelOLS(d[y], d[[tp]], entity_effects=True, time_effects=True,
                 drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    return r.params[tp], r.std_errors[tp], r.pvalues[tp], int(r.nobs)


def institution_checks():
    d = a3.load(1e8)
    cut = (202109 // 100) * 4 + (202109 % 100) // 3          # real cutoff quarter index
    rows = []
    # baseline (real cutoff)
    d["tp"] = d["of_participant"] * (d["q"] >= cut)
    rows.append(("P1a baseline (real 2021Q3)", *did(d, "logcart", "codinst", "q", "tp")))
    # in-time placebo: fake 2018Q3 cutoff on pre-2021 sample
    fake = (201809 // 100) * 4 + (201809 % 100) // 3
    dp = d[d["q"] < cut].copy()
    dp["tp"] = dp["of_participant"] * (dp["q"] >= fake)
    rows.append(("P1a placebo cutoff 2018Q3 (pre-only)", *did(dp, "logcart", "codinst", "q", "tp")))
    # donut: drop |q-cut|<=1
    dd = d[(d["q"] < cut - 1) | (d["q"] > cut + 1)].copy()
    dd["tp"] = dd["of_participant"] * (dd["q"] >= cut)
    rows.append(("P1a donut (drop +/-1q)", *did(dd, "logcart", "codinst", "q", "tp")))
    return rows


def shiftshare_checks():
    d = a4.load()
    cut = 2021 * 4 + 2                                        # 2021Q3 in yq indexing
    d = d.dropna(subset=["of_exposure_mandatory_z", "logcredit"])
    rows = []
    d["tp"] = d["of_exposure_mandatory_z"] * (d["yq"] >= cut)
    rows.append(("P1b baseline (real 2021Q3)", *did(d, "logcredit", "codmun_ibge", "yq", "tp")))
    fake = 2018 * 4 + 2
    dp = d[d["yq"] < cut].copy()
    dp["tp"] = dp["of_exposure_mandatory_z"] * (dp["yq"] >= fake)
    rows.append(("P1b placebo cutoff 2018Q3 (pre-only)", *did(dp, "logcredit", "codmun_ibge", "yq", "tp")))
    dd = d[(d["yq"] < cut - 1) | (d["yq"] > cut + 1)].copy()
    dd["tp"] = dd["of_exposure_mandatory_z"] * (dd["yq"] >= cut)
    rows.append(("P1b donut (drop +/-1q)", *did(dd, "logcredit", "codmun_ibge", "yq", "tp")))
    return rows


def modality_placebo():
    """Institution DiD on RIGID vs SENSITIVE modality books (OF should hit sensitive more)."""
    raw = pd.read_csv(PROC / "institution_credit_panel.csv", dtype={"codinst": str})
    def grp(m):
        n = _norm(m)
        if "habitac" in n or ("consigna" in n and "sem" not in n):
            return "rigid"
        if "cartao" in n or ("sem consigna" in n) or "veic" in n or "culo" in n:
            return "sensitive"
        return None
    raw["grp"] = raw["modalidade"].map(grp)
    raw = raw.dropna(subset=["grp"])
    raw["q"] = (raw["anomes"] // 100) * 4 + (raw["anomes"] % 100) // 3
    agg = raw.groupby(["codinst", "q", "grp"])["carteira_pf"].sum().reset_index()
    agg["logcart"] = np.log(agg["carteira_pf"].where(agg["carteira_pf"] > 0))
    # of_participant per institution (from a3)
    ofp = a3.load(0).groupby("codinst")["of_participant"].max()
    agg["of_participant"] = agg["codinst"].map(ofp).fillna(0)
    cut = (202109 // 100) * 4 + (202109 % 100) // 3
    rows = []
    for g in ["sensitive", "rigid"]:
        s = agg[agg["grp"] == g].copy()
        s["tp"] = s["of_participant"] * (s["q"] >= cut)
        rows.append((f"P1a modality={g}", *did(s, "logcart", "codinst", "q", "tp")))
    return rows


def pj_placebo():
    """UF-level: does OF exposure move PJ credit like PF? (SCR by cliente)."""
    cl = pd.read_csv(PROC / "scr_carteira_by_uf_cliente.csv", parse_dates=["date"])
    cl["yq"] = cl["date"].dt.year * 4 + (cl["date"].dt.quarter - 1)
    q = cl.groupby(["uf", "yq", "cliente"])["carteira_ativa"].mean().reset_index()
    q["logcart"] = np.log(q["carteira_ativa"].where(q["carteira_ativa"] > 0))
    # UF exposure (credit-weighted from municipal), standardized
    exp = pd.read_csv(PROC / "of_exposure_muni.csv", dtype={"codmun_ibge": str})
    ufx = exp.groupby("uf").apply(
        lambda g: np.average(g["of_exposure_mandatory"], weights=g["pre_credit_total"]),
        include_groups=False).rename("exp")
    ufx = (ufx - ufx.mean()) / ufx.std()
    q["exp"] = q["uf"].map(ufx)
    cut = 2021 * 4 + 2
    rows = []
    for cli in ["PF", "PJ"]:
        s = q[(q["cliente"] == cli) & q["exp"].notna()].copy()
        s["tp"] = s["exp"] * (s["yq"] >= cut)
        rows.append((f"UF exposure DiD, cliente={cli}", *did(s, "logcart", "uf", "yq", "tp")))
    return rows


def main() -> None:
    _setup_logging()
    blocks = [("In-time placebo & donut — institution (P1a)", institution_checks()),
              ("In-time placebo & donut — shift-share (P1b)", shiftshare_checks()),
              ("OF-insensitive-modality placebo (P1a)", modality_placebo()),
              ("PJ-credit placebo (UF level)", pj_placebo())]
    lines = ["#### Falsification / placebo battery\n",
             "Outcome = credit stock (log carteira/credit) = endividamento side. Two-way FE DiD, clustered "
             "by entity. **Placebos and donut should be ≈0; a real OF effect should appear in the SENSITIVE "
             "modality and in PF (not PJ).**\n"]
    for title, rows in blocks:
        lines.append(f"\n## {title}\n")
        lines.append("| Spec | β | SE | p | n |")
        lines.append("|---|---|---|---|---|")
        for name, b, se, p, n in rows:
            lines.append(f"| {name} | {b:+.3f} | {se:.3f} | {p:.3f} | {n} |")
    lines.append("\n**Reading:** placebo-cutoff and donut estimates near 0 ⇒ the design is not manufacturing "
                 "effects; if the (already near-zero) baseline is matched by an equal PJ 'effect' or shows up "
                 "in the rigid book, any apparent signal is a generic credit shock, not OF-specific.")
    update_section("a07_falsification", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("updated IDENTIFICATION.md (a07_falsification)")
    log.info("Done.")


if __name__ == "__main__":
    main()
