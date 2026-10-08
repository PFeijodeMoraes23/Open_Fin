"""panel_13_exposure_uf_mca.py — state (UF) and MCA-level Open Finance (OpFin) exposure.

Author: Pedro Feijo de Moraes

Aggregates ESTBAN pre-2021 local bank-credit shares × per-institution OpFin usage intensity to the
UF and the boundary-stable MCA (Área Mínima Comparável) level:

    OpFin_exposure_r = Σ_i  s_{i,r}^{pre}  ·  usage_i ,

where s_{i,r}^{pre} = bank i's share of region r's pre-period (2018–20) ESTBAN credit (Σ_i s = 1, so
the exposure is the credit-share-weighted average OpFin intensity of the region's banking sector) and
usage_i = bank i's OpFin **receiver-usage share** (panel_11 — the de-noised, consent-gated measure
where Nubank / Mercado Pago dominate). Two coarser intensity variants are also carried: the
S1/S2-mandatory flag and a participant flag.

CAVEAT (ESTBAN-only, first pass): ESTBAN is branch-based, so branchless digital banks — Nubank,
Mercado Pago, PagBank, … — the LARGEST OpFin users — carry ~0 local weight. The share of OpFin
receiver-usage that is unplaceable this way is logged (`digital_excluded_usage_share`), and regions
with big neobank footprints are therefore UNDERSTATED. A PIX local footprint could later place them.

PIX-mandatory Bartik exposure is carried as a parallel control.

Inputs:  processed/estban_muni_panel.csv (panel_7), processed/of_usage_institution.csv (panel_11),
         Code/IBGE/muni_mca_regions_2010_2024_panel.csv, shared/PIX/pix_mandatory_institutions.csv
Outputs: processed/of_exposure_uf.csv (27 UFs), processed/of_exposure_mca.csv (≈468 MCAs)

Usage (from Open-Finance/Code/Open_Fin/, after panel_7 + panel_11):
    python Open_Finance_Debt/panel_13_exposure_uf_mca.py [--pre 2018 2020]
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
CW_PATH = paths.OPEN_FINANCE / "IBGE" / "muni_mca_regions_2010_2024_panel.csv"
log = logging.getLogger("exposure_uf_mca")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "exposure.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _root8(s) -> pd.Series:
    """CNPJ root = first 8 digits (strip a trailing '.0' from float-parsed CSV cells)."""
    d = s.astype(str).str.replace(r"\.0$", "", regex=True).str.replace(r"\D", "", regex=True).fillna("")
    return d.map(lambda x: (x[:8] if len(x) >= 9 else x.zfill(8)) if isinstance(x, str) and x else "")


def _region_exposure(g: pd.DataFrame, oi: pd.DataFrame, pix_roots: set, region: str) -> pd.DataFrame:
    """Share-weight the per-institution intensities to `region` (bank credit shares within region)."""
    reg_tot = g.groupby(region)["credit_total"].transform("sum")
    g = g.assign(share=g["credit_total"] / reg_tot)
    m = g.merge(oi, on="cnpj_root", how="left")
    for c in ["usage", "of_mandatory", "of_participant"]:
        m[c] = m[c].fillna(0.0)
    m["pix_mandatory"] = m["cnpj_root"].isin(pix_roots).astype(float)

    def wsum(col):
        return (m["share"] * m[col]).groupby(m[region]).sum()

    exp = pd.DataFrame({
        "of_exposure_usage": wsum("usage"),
        "of_exposure_mandatory": wsum("of_mandatory"),
        "of_exposure_participant": wsum("of_participant"),
        "pix_exposure_mandatory": wsum("pix_mandatory"),
    }).reset_index()
    meta = g.groupby(region).agg(pre_credit_total=("credit_total", "sum"),
                                 n_banks=("cnpj_root", "nunique")).reset_index()
    return exp.merge(meta, on=region)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build UF + MCA OpFin exposure (ESTBAN shares × usage).")
    ap.add_argument("--pre", type=int, nargs=2, default=[2018, 2020], help="pre-period [start end] years")
    args = ap.parse_args()
    _setup_logging()
    y0, y1 = args.pre

    # --- ESTBAN pre-period credit by (município, institution), with UF and MCA keys ------------
    est = pd.read_csv(PROC / "estban_muni_panel.csv", parse_dates=["date"],
                      dtype={"codmun_ibge": str, "cnpj_root": str})
    est = est[(est["date"].dt.year >= y0) & (est["date"].dt.year <= y1)].copy()
    est["cnpj_root"] = _root8(est["cnpj_root"])
    cw = pd.read_csv(CW_PATH, dtype={"municipality_code": str})
    mmap = cw.drop_duplicates("municipality_code").set_index("municipality_code")["mca_code"]
    est["mca_code"] = est["codmun_ibge"].map(mmap)
    n_unmapped = int(est["mca_code"].isna().sum())
    g = (est.groupby(["codmun_ibge", "uf", "mca_code", "cnpj_root"])["credit_total"].mean()
         .reset_index())
    g = g[g["credit_total"] > 0]

    # --- institution OpFin intensity (panel_11 usage; mandatory flag) --------------------------
    usage = pd.read_csv(PROC / "of_usage_institution.csv")
    usage["cnpj_root"] = _root8(usage["cnpj_root"])
    # SUM (not max) across the dashboard orgs sharing one CNPJ root: since scrape_20
    # the panel is the full roster, so conglomerates legitimately appear as several
    # entities and their usage must aggregate, not be represented by the largest.
    oi = usage.groupby("cnpj_root").agg(
        usage=("usage_receiver_share", "sum"),
        of_mandatory=("mandatory_s1s2", "max"),
    ).reset_index()
    oi["usage"] = oi["usage"].fillna(0.0)
    oi["of_mandatory"] = oi["of_mandatory"].fillna(False).astype(float)
    oi["of_participant"] = 1.0

    # --- digital-bank exclusion diagnostic (the ESTBAN gap) ------------------------------------
    est_roots = set(g["cnpj_root"].unique())
    tot_usage = oi["usage"].sum()
    excl = oi[~oi["cnpj_root"].isin(est_roots)]
    excl_share = (excl["usage"].sum() / tot_usage) if tot_usage else 0.0
    top_excl = excl.sort_values("usage", ascending=False).head(4)
    top_names = usage.set_index("cnpj_root")["organisation"].to_dict()
    log.warning("DIGITAL-BANK EXCLUSION: %d of %d OpFin institutions absent from ESTBAN; "
                "%.0f%% of total receiver-usage-share is unplaceable (top: %s). "
                "Neobank-heavy regions are UNDERSTATED.",
                len(excl), len(oi), 100 * excl_share,
                ", ".join(f"{top_names.get(r, r)} {u:.2f}" for r, u in zip(top_excl["cnpj_root"], top_excl["usage"])))

    # --- PIX-mandatory roots (parallel control) -----------------------------------------------
    pixm = pd.read_csv(PIX_DIR / "pix_mandatory_institutions.csv")
    pixm["cnpj_root"] = _root8(pixm["cnpj"])
    pix_roots = set(pixm["cnpj_root"])

    # --- build UF and MCA exposure -------------------------------------------------------------
    uf = _region_exposure(g.rename(columns={"uf": "region"}), oi, pix_roots, "region")
    uf = uf.rename(columns={"region": "uf"})
    uf["digital_excluded_usage_share"] = round(excl_share, 4)
    uf = uf.sort_values("of_exposure_usage", ascending=False).reset_index(drop=True)

    gm = g.dropna(subset=["mca_code"]).copy()
    gm["mca_code"] = gm["mca_code"].astype("Int64").astype(str)
    mca = _region_exposure(gm.rename(columns={"mca_code": "region"}), oi, pix_roots, "region")
    mca = mca.rename(columns={"region": "mca_code"})
    # attach modal UF per MCA for reference
    mca_uf = gm.groupby("mca_code")["uf"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else None)
    mca["uf"] = mca["mca_code"].map(mca_uf)
    mca["digital_excluded_usage_share"] = round(excl_share, 4)
    mca = mca.sort_values("of_exposure_usage", ascending=False).reset_index(drop=True)

    for df, name in [(uf, "of_exposure_uf"), (mca, "of_exposure_mca")]:
        dst = PROC / f"{name}.csv"
        df.to_csv(dst, index=False, encoding="utf-8")
        try:
            df.to_parquet(dst.with_suffix(".parquet"), index=False)
        except Exception:
            pass
        log.info("wrote %s (%d regions)", name, len(df))
    if n_unmapped:
        log.info("note: %d ESTBAN muni-rows had no MCA in the crosswalk (dropped from MCA panel)", n_unmapped)
    log.info("UF OpFin usage-exposure: top=%s", ", ".join(
        f"{r.uf} {r.of_exposure_usage:.4f}" for r in uf.head(5).itertuples()))
    log.info("Done.")


if __name__ == "__main__":
    main()
