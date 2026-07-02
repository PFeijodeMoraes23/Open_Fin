"""panel_4_macro_mca.py — assemble the master macroeconomic panel at MCA × year.

Author: Pedro Feijo de Moraes

Joins every macro source collected for this project onto the IBGE Minimum-Comparable-Area
(MCA / Área Mínima Comparável) grid, using the municipality→MCA crosswalk
`IBGE/muni_mca_regions_2010_2024_panel.csv`. One row per (mca_code, year).

Inputs (processed/, produced by the scrapers):
  * gdp_muni_panel.csv          (scrape_12)  municipal GDP + value-added  -> summed to MCA
  * employment_rais_muni.csv    (scrape_13)  annual formal-job stock      -> summed to MCA
  * employment_caged_muni.csv   (scrape_13)  monthly net hirings          -> annualised, summed to MCA
  * constructed_debt_burden_uf.csv (panel_2) household debt burden by UF   -> broadcast onto MCAs (by UF)
  * bcb_sgs_panel.csv           (scrape_6)   national macro series         -> annual controls, broadcast by year

Geographic notes:
  - Municipal population is backed out of the GDP table (IBGE per-capita = PIB / population),
    so MCA GDP-per-capita is computed without a separate population pull.
  - Each MCA maps to one UF (the modal UF of its municipalities in the crosswalk); UF-level
    debt burden is broadcast onto all MCAs in that UF.

Outputs (processed/):
  * gdp_mca_panel.csv/.parquet          MCA GDP aggregates
  * employment_mca_panel.csv/.parquet   MCA employment aggregates (RAIS stock + CAGED flow)
  * macro_mca_panel.csv/.parquet        the master join (GDP + employment + UF debt + national controls)

Usage (from Open-Finance/Code/, after scrape_6/12/13 + panel_2):
    python Open_Finance_Debt/panel_4_macro_mca.py
"""
from __future__ import annotations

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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
CROSSWALK = paths.OPEN_FINANCE / "Code" / "IBGE" / "muni_mca_regions_2010_2024_panel.csv"
log = logging.getLogger("macro_mca")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "macro_mca.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _load(name: str, **kw) -> pd.DataFrame | None:
    p = PROC / name
    if not p.exists():
        log.warning("missing %s — skipping", name)
        return None
    return pd.read_csv(p, **kw)


def _write(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(PROC / f"{stem}.csv", index=False, encoding="utf-8")
    try:
        df.to_parquet(PROC / f"{stem}.parquet", index=False)
    except Exception as exc:
        log.warning("parquet write failed for %s: %s", stem, exc)


# --------------------------------------------------------------------------- #
# Crosswalk: municipality×year -> mca_code, and mca -> modal UF
# --------------------------------------------------------------------------- #
def load_crosswalk() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not CROSSWALK.exists():
        log.error("crosswalk not found: %s", CROSSWALK)
        raise SystemExit(2)
    cw = pd.read_csv(CROSSWALK, usecols=lambda c: c in {
        "municipality_code", "state_uf", "mca_code", "year",
        "immgr_name", "intgr_name", "meso_name"})
    cw["municipality_code"] = pd.to_numeric(cw["municipality_code"], errors="coerce").astype("Int64")
    cw["mca_code"] = pd.to_numeric(cw["mca_code"], errors="coerce").astype("Int64")
    cw["year"] = pd.to_numeric(cw["year"], errors="coerce").astype("Int64")
    cw = cw.dropna(subset=["municipality_code", "mca_code", "year"])
    # region label: intermediate region (2017+) falling back to mesoregion (pre-2017)
    cw["region"] = cw.get("intgr_name")
    if "meso_name" in cw.columns:
        cw["region"] = cw["region"].fillna(cw["meso_name"])

    # MCA-level skeleton: one row per (mca_code, year) with modal UF + region + n municipalities
    def _modal(s: pd.Series):
        m = s.dropna().mode()
        return m.iloc[0] if len(m) else np.nan
    skel = (cw.groupby(["mca_code", "year"])
              .agg(state_uf=("state_uf", _modal),
                   region=("region", _modal),
                   n_municipios=("municipality_code", "nunique"))
              .reset_index())
    return cw, skel


def muni_to_mca(df: pd.DataFrame, cw: pd.DataFrame) -> pd.DataFrame:
    """Attach mca_code by (municipality_code, year); fall back to per-municipality mca if the
    year isn't in the crosswalk (mca_code is stable per municipality across years)."""
    df = df.copy()
    df["municipality_code"] = pd.to_numeric(df["municipality_code"], errors="coerce").astype("Int64")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    merged = df.merge(cw[["municipality_code", "year", "mca_code"]], on=["municipality_code", "year"], how="left")
    if merged["mca_code"].isna().any():
        stable = cw.dropna(subset=["mca_code"]).groupby("municipality_code")["mca_code"].first()
        fill = merged["municipality_code"].map(stable)
        merged["mca_code"] = merged["mca_code"].fillna(fill)
    return merged.dropna(subset=["mca_code"])


# --------------------------------------------------------------------------- #
# GDP -> MCA
# --------------------------------------------------------------------------- #
def build_gdp_mca(cw: pd.DataFrame) -> pd.DataFrame | None:
    gdp = _load("gdp_muni_panel.csv")
    if gdp is None:
        return None
    gdp = gdp.drop(columns=[c for c in ["gdp_per_capita_brl"] if c in gdp.columns])  # unreliable SIDRA var 543
    # Real municipal population (SIDRA 6579) gives a clean per-capita. For a consistent MCA
    # ratio, the GDP numerator must cover exactly the municipalities whose population is known.
    pop = _load("population_muni_panel.csv")
    if pop is not None:
        pop["municipality_code"] = pd.to_numeric(pop["municipality_code"], errors="coerce").astype("Int64")
        pop["year"] = pd.to_numeric(pop["year"], errors="coerce").astype("Int64")
        gdp = gdp.merge(pop, on=["municipality_code", "year"], how="left")
        gdp["gdp_for_pc_brl1000"] = np.where(gdp["population"].notna(), gdp["gdp_total_brl1000"], np.nan)

    g = muni_to_mca(gdp, cw)
    sum_cols = [c for c in ["gdp_total_brl1000", "vab_agropecuaria_brl1000", "vab_industria_brl1000",
                            "vab_servicos_brl1000", "vab_adm_publica_brl1000", "impostos_brl1000",
                            "population", "gdp_for_pc_brl1000"] if c in g.columns]
    mca = g.groupby(["mca_code", "year"])[sum_cols].sum(min_count=1).reset_index()
    if "population" in mca and "gdp_for_pc_brl1000" in mca:
        with np.errstate(divide="ignore", invalid="ignore"):
            mca["gdp_per_capita_brl"] = np.where(
                mca["population"] > 0,
                mca["gdp_for_pc_brl1000"] * 1000.0 / mca["population"], np.nan)
        mca = mca.drop(columns=["gdp_for_pc_brl1000"])
    log.info("GDP MCA panel: %d rows, %d MCAs, %d-%d",
             len(mca), mca["mca_code"].nunique(), int(mca["year"].min()), int(mca["year"].max()))
    return mca


# --------------------------------------------------------------------------- #
# Employment (RAIS stock + CAGED flow) -> MCA
# --------------------------------------------------------------------------- #
def build_employment_mca(cw: pd.DataFrame) -> pd.DataFrame | None:
    rais = _load("employment_rais_muni.csv")
    caged = _load("employment_caged_muni.csv")
    if rais is None and caged is None:
        return None

    out = None
    if rais is not None:
        r = muni_to_mca(rais, cw)
        agg = r.groupby(["mca_code", "year"]).agg(
            rais_vinculos_ativos=("vinculos_ativos", "sum"),
            rais_vinculos_total=("vinculos_total", "sum"),
            rais_massa_salarial=("massa_salarial_ativos", "sum")).reset_index()
        with np.errstate(divide="ignore", invalid="ignore"):
            agg["rais_remuneracao_media"] = np.where(
                agg["rais_vinculos_ativos"] > 0,
                agg["rais_massa_salarial"] / agg["rais_vinculos_ativos"], np.nan)
        out = agg
        log.info("RAIS MCA: %d rows, %d-%d", len(agg), int(agg["year"].min()), int(agg["year"].max()))

    if caged is not None:
        # annualise monthly net flow, then sum to MCA
        cy = caged.groupby(["municipality_code", "year"]).agg(
            caged_saldo=("saldo", "sum"), caged_movimentacoes=("movimentacoes", "sum")).reset_index()
        c = muni_to_mca(cy, cw)
        cagg = c.groupby(["mca_code", "year"]).agg(
            caged_saldo=("caged_saldo", "sum"),
            caged_movimentacoes=("caged_movimentacoes", "sum")).reset_index()
        log.info("CAGED MCA: %d rows, %d-%d", len(cagg), int(cagg["year"].min()), int(cagg["year"].max()))
        out = cagg if out is None else out.merge(cagg, on=["mca_code", "year"], how="outer")
    return out


# --------------------------------------------------------------------------- #
# National controls from SGS (annual, broadcast by year)
# --------------------------------------------------------------------------- #
def national_controls() -> pd.DataFrame | None:
    sgs = _load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return None
    sgs["year"] = sgs["date"].dt.year
    # (series_code, aggregation, output column)
    dec = lambda s: s.loc[s["date"].idxmax()]["value"] if len(s) else np.nan  # last obs in year
    # 2026-07 fix: 20714 is the avg credit RATE; 20783 is the avg SPREAD (the old
    # mapping had 20783 as the rate and 20786 — the free-resources spread — as spread).
    specs_mean = {24369: "nat_unemployment_pct", 432: "nat_selic_meta_pct",
                  20714: "nat_credit_rate_pct", 20783: "nat_spread_pp"}
    specs_last = {13522: "nat_ipca_12m_pct", 7326: "nat_gdp_real_growth_pct",
                  29037: "nat_endividamento_pct", 29034: "nat_comprometimento_pct",
                  13762: "nat_govt_gross_debt_pct_gdp", 4536: "nat_net_public_debt_pct_gdp",
                  22109: "nat_gdp_12m_brl_mn"}
    frames = []
    for code, col in specs_mean.items():
        s = sgs[sgs["series_code"] == code]
        if not s.empty:
            frames.append(s.groupby("year")["value"].mean().rename(col))
    for code, col in specs_last.items():
        s = sgs[sgs["series_code"] == code]
        if not s.empty:
            frames.append(s.sort_values("date").groupby("year")["value"].last().rename(col))
    if not frames:
        return None
    nat = pd.concat(frames, axis=1).reset_index().rename(columns={"index": "year"})
    nat["year"] = nat["year"].astype("Int64")
    log.info("national controls: %d years, cols=%s", len(nat), [c for c in nat.columns if c != "year"])
    return nat


# --------------------------------------------------------------------------- #
# UF debt burden -> broadcast onto MCA (by modal UF)
# --------------------------------------------------------------------------- #
def uf_debt() -> pd.DataFrame | None:
    bur = _load("constructed_debt_burden_uf.csv")
    if bur is None:
        return None
    keep = {"uf": "state_uf", "year": "year", "endividamento_pct": "uf_endividamento_pct",
            "comprometimento_total_pct": "uf_comprometimento_pct", "credit_per_capita": "uf_credit_per_capita"}
    cols = [c for c in keep if c in bur.columns]
    b = bur[cols].rename(columns={k: v for k, v in keep.items() if k in cols})
    b["year"] = pd.to_numeric(b["year"], errors="coerce").astype("Int64")
    return b


def main() -> None:
    _setup_logging()
    cw, skel = load_crosswalk()
    log.info("crosswalk: %d muni-year rows, %d MCAs, %d-%d",
             len(cw), cw["mca_code"].nunique(), int(cw["year"].min()), int(cw["year"].max()))

    gdp_mca = build_gdp_mca(cw)
    if gdp_mca is not None:
        _write(gdp_mca, "gdp_mca_panel")
    emp_mca = build_employment_mca(cw)
    if emp_mca is not None:
        _write(emp_mca, "employment_mca_panel")

    # Master frame: MCA skeleton left-joined with everything
    master = skel.copy()
    for part, keys in [(gdp_mca, ["mca_code", "year"]), (emp_mca, ["mca_code", "year"])]:
        if part is not None:
            master = master.merge(part, on=keys, how="left")

    nat = national_controls()
    if nat is not None:
        master = master.merge(nat, on="year", how="left")
    dbt = uf_debt()
    if dbt is not None:
        master = master.merge(dbt, on=["state_uf", "year"], how="left")

    master = master.sort_values(["mca_code", "year"]).reset_index(drop=True)
    _write(master, "macro_mca_panel")

    # Coverage report
    log.info("macro_mca_panel: %d rows, %d MCAs, %d-%d",
             len(master), master["mca_code"].nunique(), int(master["year"].min()), int(master["year"].max()))
    dup = master.duplicated(["mca_code", "year"]).sum()
    log.info("duplicate (mca,year) rows: %d (should be 0)", dup)
    cov = (master.notna().mean() * 100).round(1)
    for c in master.columns:
        log.info("  non-null %% %-32s %5.1f", c, cov[c])
    log.info("Done.")


if __name__ == "__main__":
    main()
