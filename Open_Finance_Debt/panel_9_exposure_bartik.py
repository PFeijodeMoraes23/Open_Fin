"""panel_9_exposure_bartik.py — municipal Open-Finance exposure (shift-share) + PIX control.

Author: Pedro Feijo de Moraes

Open Finance has no sub-national usage data, so we manufacture municipal treatment intensity à la
Bartik (IDENTIFICATION.md §5 P1b): weight each institution's OF data-sharing intensity by its
PRE-2021 share of the município's bank credit (ESTBAN), summed over institutions:

    OF_exposure_m = Σ_i  s_{i,m}^{pre}  ·  OFintensity_i ,   s_{i,m}^{pre} = share of m's credit (2018–20)

Because Σ_i s_{i,m} = 1, the exposure is the credit-share-weighted average OF intensity of the
município's banking sector. Three intensity variants: mean transactional-data server share, the
S1/S2-mandatory flag, and a plain OF-participant indicator (panel_8).

PIX enters as a parallel control. Unlike OF, PIX HAS direct municipal data
(shared/PIX/pix_muni_panel.csv, PF payers by município), joined here as pix_adoption; a Bartik
PIX-exposure (mandatory-PIX banks × ESTBAN shares) is also built for symmetry.

Identification rests on pre-period share exogeneity (Goldsmith-Pinkham-Sorkin-Swift). National
shocks (Selic) are absorbed by time FE in the outcome regression; PIX is netted via its own exposure.

Inputs:  processed/estban_muni_panel.csv (panel_7), processed/of_participation_institution.csv (panel_8),
         shared/PIX/pix_muni_panel.csv, shared/PIX/pix_mandatory_institutions.csv
Output:  processed/of_exposure_muni.csv   (one row per município)

Usage (from Open-Finance/Code/Open_Fin/, after panel_7 + panel_8):
    python Open_Finance_Debt/panel_9_exposure_bartik.py [--pre 2018 2020]
"""
from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv
    ensure_project_venv(__file__, quiet=True)
except Exception:
    pass
from utils import paths  # noqa: E402

import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
PIX_DIR = paths.OPEN_FINANCE / "shared" / "PIX"
log = logging.getLogger("exposure")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "exposure.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _root8(s) -> pd.Series:
    """CNPJ root = FIRST 8 digits (of a 14-digit CNPJ); 8-digit roots pass through; short → zero-pad.
    Strips a trailing '.0' first (columns read back from CSV as floats)."""
    d = s.astype(str).str.replace(r"\.0$", "", regex=True).str.replace(r"\D", "", regex=True).fillna("")
    return d.map(lambda x: (x[:8] if len(x) >= 9 else x.zfill(8)) if isinstance(x, str) and x else "")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build municipal OF (Bartik) exposure + PIX control.")
    ap.add_argument("--pre", type=int, nargs=2, default=[2018, 2020], help="pre-period [start end] years")
    args = ap.parse_args()
    _setup_logging()
    y0, y1 = args.pre

    est = pd.read_csv(PROC / "estban_muni_panel.csv", parse_dates=["date"],
                      dtype={"codmun_ibge": str, "cnpj_root": str})
    est = est[(est["date"].dt.year >= y0) & (est["date"].dt.year <= y1)]
    est["cnpj_root"] = _root8(est["cnpj_root"])
    # pre-period average credit by (município, institution) and municipal total -> shares
    g = est.groupby(["codmun_ibge", "uf", "cnpj_root"])["credit_total"].mean().reset_index()
    g = g[g["credit_total"] > 0]
    muni_tot = g.groupby("codmun_ibge")["credit_total"].transform("sum")
    g["share"] = g["credit_total"] / muni_tot

    # institution OF intensity (panel_8)
    part = pd.read_csv(PROC / "of_participation_institution.csv")
    part["cnpj_root"] = _root8(part["cnpj_root"])
    oi = part.groupby("cnpj_root").agg(
        of_intensity=("of_mean_share_server", "max"),
        of_mandatory=("mandatory_s1s2", "max"),
    ).reset_index()
    oi["of_intensity"] = oi["of_intensity"].fillna(0.0)
    oi["of_mandatory"] = oi["of_mandatory"].fillna(False).astype(float)
    oi["of_participant"] = 1.0

    # PIX-mandatory institutions (for a symmetric PIX Bartik)
    pixm = pd.read_csv(PIX_DIR / "pix_mandatory_institutions.csv")
    pixm["cnpj_root"] = _root8(pixm["cnpj"])
    pix_mand_roots = set(pixm["cnpj_root"])

    m = g.merge(oi, on="cnpj_root", how="left")
    for c in ["of_intensity", "of_mandatory", "of_participant"]:
        m[c] = m[c].fillna(0.0)
    m["pix_mandatory"] = m["cnpj_root"].isin(pix_mand_roots).astype(float)

    def wsum(col):
        return (m["share"] * m[col]).groupby(m["codmun_ibge"]).sum()

    exp = pd.DataFrame({
        "of_exposure_intensity": wsum("of_intensity"),
        "of_exposure_mandatory": wsum("of_mandatory"),
        "of_exposure_participant": wsum("of_participant"),
        "pix_exposure_mandatory": wsum("pix_mandatory"),
    }).reset_index()
    exp = exp.merge(g.groupby("codmun_ibge").agg(uf=("uf", "first"),
                    pre_credit_total=("credit_total", "sum"),
                    n_banks=("cnpj_root", "nunique")).reset_index(), on="codmun_ibge")

    # direct municipal PIX adoption (pix_muni_panel: PF payers by município × quarter)
    pmp = pd.read_csv(PIX_DIR / "pix_muni_panel.csv", dtype={"municipality_code": str})
    if {"municipality_code", "year", "QT_PES_PagadorPF"}.issubset(pmp.columns):
        # 7-digit IBGE muni code vs ESTBAN codmun_ibge — align on first 7 digits
        pmp["codmun_ibge"] = pmp["municipality_code"].str[:7]
        exp["codmun7"] = exp["codmun_ibge"].str[:7]
        pix_latest = (pmp.sort_values(["year", "quarter"]).groupby("codmun_ibge")["QT_PES_PagadorPF"]
                      .last().rename("pix_payers_pf_latest").reset_index()
                      .rename(columns={"codmun_ibge": "codmun7"}))
        exp = exp.merge(pix_latest, on="codmun7", how="left").drop(columns="codmun7")

    exp = exp.sort_values("of_exposure_intensity", ascending=False).reset_index(drop=True)
    dst = PROC / "of_exposure_muni.csv"
    exp.to_csv(dst, index=False, encoding="utf-8")
    try:
        exp.to_parquet(dst.with_suffix(".parquet"), index=False)
    except Exception:
        pass
    log.info("wrote of_exposure_muni (%d municípios)", len(exp))
    log.info("OF exposure_intensity: mean=%.4f p10=%.4f p90=%.4f",
             exp["of_exposure_intensity"].mean(), exp["of_exposure_intensity"].quantile(.1),
             exp["of_exposure_intensity"].quantile(.9))
    log.info("OF exposure_mandatory (share of muni credit at S1/S2 banks): mean=%.3f",
             exp["of_exposure_mandatory"].mean())
    log.info("Done.")


if __name__ == "__main__":
    main()
