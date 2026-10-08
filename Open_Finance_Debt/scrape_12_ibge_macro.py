"""scrape_12_ibge_macro.py — IBGE SIDRA municipal GDP + metro-region inflation.

Author: Pedro Feijo de Moraes

Two public, no-auth IBGE SIDRA pulls that fill the geographic-macro gaps the BCB SGS
series (scrape_6) can't cover:

  1. Municipal GDP — table 5938 "Produto Interno Bruto dos Municípios" (annual, 2010→~2021,
     published with a ~2-3 year lag). Total GDP, GDP per capita and sector value-added, one
     row per (id_municipio, year). Feeds the MCA GDP panel (panel_4).
        -> processed/gdp_muni_panel.csv/.parquet

  2. Metro-region IPCA — table 7060 (IPCA by geographic area). Brazil's consumer-price index
     is only disaggregated to ~16 metropolitan / capital areas; this is the finest sub-national
     inflation published. Monthly, variação + acumulada 12m + índice.
        -> processed/ipca_metro_panel.csv/.parquet

Uses the IBGE "agregados" v3 REST API (same one as Egan_et_al_2025_Rep/scrape_4_ibge_demographics.py):

    GET https://servicodados.ibge.gov.br/api/v3/agregados/{tabela}/periodos/{p}/variaveis/{v}
        ?localidades=N6[all]      (N6 = município; N7 = região metropolitana)

Raw JSON is archived under raw/IBGE_SIDRA/. Variables/levels that error are logged and skipped,
so the pull degrades gracefully.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_12_ibge_macro.py
    python Open_Finance_Debt/scrape_12_ibge_macro.py --gdp-start 2010 --gdp-end 2021
    python Open_Finance_Debt/scrape_12_ibge_macro.py --skip-ipca
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv
    ensure_project_venv(__file__, quiet=True)
except Exception:
    pass
from utils import paths  # noqa: E402

import requests  # noqa: E402
import pandas as pd  # noqa: E402
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type  # noqa: E402

SIDRA_V3 = "https://servicodados.ibge.gov.br/api/v3/agregados"
H = {"user-agent": "Mozilla/5.0 (Open_Finance_Debt research scraper)"}

# --- Municipal GDP: table 5938 variables (PIB dos Municípios) --------------------------- #
# Only 37 (total GDP) and 543 (per capita) are guaranteed for all years; the value-added
# breakdown may vary — each is fetched independently and skipped on failure.
GDP_TABLE = 5938
GDP_VARS = {
    37:   "gdp_total_brl1000",          # PIB a preços correntes (R$ mil)
    513:  "vab_agropecuaria_brl1000",   # VAB agropecuária
    517:  "vab_industria_brl1000",      # VAB indústria
    6575: "vab_servicos_brl1000",       # VAB serviços (exceto adm. pública)
    525:  "impostos_brl1000",           # Impostos sobre produtos líquidos de subsídios
}
# NB: table 5938 var 543 (PIB per capita) is inconsistently scaled across municipalities in the
# SIDRA response, so we do NOT use it. Per-capita GDP is computed downstream (panel_4) from real
# municipal population pulled here from the population-estimates table.
POP_TABLE = 6579
POP_VAR = 9324                          # População residente estimada (pessoas)

# --- Metro-region IPCA: table 7060 ------------------------------------------------------ #
# N7 = região metropolitana (the ~16 IPCA price-collection areas). Variables:
#   63 = variação mensal (%), 69 = variação acumulada 12 meses (%), 2266 = número-índice.
IPCA_TABLE = 7060
IPCA_VARS = {63: "ipca_var_mensal_pct", 69: "ipca_var_12m_pct", 2266: "ipca_indice"}
IPCA_LEVELS = ["N7", "N6"]   # try metro region first, then municipality-of-capital fallback

log = logging.getLogger("ibge_macro")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "ibge_macro.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


@retry(stop=stop_after_attempt(4),
       wait=wait_exponential(multiplier=1, min=2, max=20),
       retry=retry_if_exception_type((requests.RequestException, ValueError)))
def _get(url: str) -> list:
    r = requests.get(url, headers=H, timeout=120)
    if r.status_code in (404, 406):
        return []
    r.raise_for_status()
    try:
        j = r.json()
    except Exception as exc:
        raise ValueError(f"non-JSON SIDRA response: {url}") from exc
    return j if isinstance(j, list) else []


def _raw_dir() -> Path:
    d = paths.RAW / "IBGE_SIDRA"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _parse_localidade_series(data: list, value_name: str) -> list[dict]:
    """Flatten the v3 agregados response into rows of (loc_id, loc_name, period, value)."""
    rows: list[dict] = []
    for obj in data:
        for result in obj.get("resultados", []):
            for item in result.get("series", []):
                loc = item.get("localidade", {})
                loc_id, loc_name = loc.get("id"), loc.get("nome")
                for period, val_str in item.get("serie", {}).items():
                    try:
                        val = float(val_str)
                    except (TypeError, ValueError):
                        continue                       # "-", "...", "..", "X" -> skip
                    rows.append({"loc_id": loc_id, "loc_name": loc_name,
                                 "period": period, value_name: val})
    return rows


# --------------------------------------------------------------------------- #
# 1) Municipal GDP (table 5938)
# --------------------------------------------------------------------------- #
def fetch_gdp(years: list[int]) -> pd.DataFrame:
    frames: dict[int, pd.DataFrame] = {}
    for var, name in GDP_VARS.items():
        all_rows: list[dict] = []
        for i in range(0, len(years), 6):                 # batch years to keep URLs short
            batch = years[i:i + 6]
            periodos = "|".join(str(y) for y in batch)
            url = f"{SIDRA_V3}/{GDP_TABLE}/periodos/{periodos}/variaveis/{var}?localidades=N6[all]"
            try:
                data = _get(url)
            except Exception as exc:
                log.warning("  GDP var %s years %s failed: %s", var, batch, exc)
                continue
            if data:
                (_raw_dir() / f"gdp_5938_v{var}_{batch[0]}_{batch[-1]}.json").write_text(
                    json.dumps(data, ensure_ascii=False), encoding="utf-8")
                all_rows.extend(_parse_localidade_series(data, name))
            time.sleep(1.0)
        if not all_rows:
            log.warning("  GDP var %s (%s) -> no data", var, name); continue
        df = pd.DataFrame(all_rows)
        df["municipality_code"] = pd.to_numeric(df["loc_id"], errors="coerce").astype("Int64")
        df["year"] = pd.to_numeric(df["period"], errors="coerce").astype("Int64")
        df = df.dropna(subset=["municipality_code", "year"]).drop_duplicates(["municipality_code", "year"])
        frames[var] = df[["municipality_code", "year", name]]
        log.info("  GDP var %s (%s) -> %d rows", var, name, len(df))

    if 37 not in frames:
        log.error("GDP total (var 37) missing — aborting GDP pull.")
        return pd.DataFrame()

    out = frames[37]
    for var, df in frames.items():
        if var == 37:
            continue
        out = out.merge(df, on=["municipality_code", "year"], how="left")
    # municipality name for readability (from any variable's raw)
    out = out.sort_values(["municipality_code", "year"]).reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- #
# 1b) Municipal population (table 6579) — for clean per-capita downstream
# --------------------------------------------------------------------------- #
def fetch_population(years: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for i in range(0, len(years), 6):
        batch = years[i:i + 6]
        periodos = "|".join(str(y) for y in batch)
        url = f"{SIDRA_V3}/{POP_TABLE}/periodos/{periodos}/variaveis/{POP_VAR}?localidades=N6[all]"
        try:
            data = _get(url)
        except Exception as exc:
            log.warning("  population years %s failed: %s", batch, exc)
            continue
        if data:
            (_raw_dir() / f"pop_6579_{batch[0]}_{batch[-1]}.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8")
            rows.extend(_parse_localidade_series(data, "population"))
        time.sleep(1.0)
    if not rows:
        log.warning("  population -> no data")
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["municipality_code"] = pd.to_numeric(df["loc_id"], errors="coerce").astype("Int64")
    df["year"] = pd.to_numeric(df["period"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["municipality_code", "year"]).drop_duplicates(["municipality_code", "year"])
    return df[["municipality_code", "year", "population"]].sort_values(["municipality_code", "year"])


# --------------------------------------------------------------------------- #
# 2) Metro-region IPCA (table 7060)
# --------------------------------------------------------------------------- #
def fetch_ipca_metro() -> pd.DataFrame:
    for level in IPCA_LEVELS:
        var_frames: list[pd.DataFrame] = []
        for var, name in IPCA_VARS.items():
            url = f"{SIDRA_V3}/{IPCA_TABLE}/periodos/all/variaveis/{var}?localidades={level}[all]"
            try:
                data = _get(url)
            except Exception as exc:
                log.warning("  IPCA %s var %s failed: %s", level, var, exc)
                data = []
            if not data:
                continue
            (_raw_dir() / f"ipca_7060_{level}_v{var}.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8")
            rows = _parse_localidade_series(data, name)
            if rows:
                var_frames.append(pd.DataFrame(rows))
            time.sleep(1.0)
        if not var_frames:
            log.warning("  IPCA level %s returned nothing — trying next level", level)
            continue
        df = var_frames[0]
        for extra in var_frames[1:]:
            df = df.merge(extra, on=["loc_id", "loc_name", "period"], how="outer")
        df = df.rename(columns={"loc_id": "area_code", "loc_name": "area_name"})
        # period is YYYYMM for IPCA
        df["date"] = pd.to_datetime(df["period"], format="%Y%m", errors="coerce")
        df = df.dropna(subset=["date"]).sort_values(["area_name", "date"]).reset_index(drop=True)
        log.info("  IPCA metro (level %s) -> %d rows, %d areas, %s..%s",
                 level, len(df), df["area_code"].nunique(),
                 df["date"].min().date(), df["date"].max().date())
        value_cols = [c for c in IPCA_VARS.values() if c in df.columns]  # only vars that returned
        return df[["area_code", "area_name", "date"] + value_cols]
    log.error("IPCA metro pull returned no data at any level %s.", IPCA_LEVELS)
    return pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pull IBGE SIDRA municipal GDP + metro-region IPCA.")
    ap.add_argument("--gdp-start", type=int, default=2010)
    ap.add_argument("--gdp-end", type=int, default=dt.date.today().year - 2)  # ~2y publication lag
    ap.add_argument("--skip-gdp", action="store_true")
    ap.add_argument("--skip-pop", action="store_true")
    ap.add_argument("--skip-ipca", action="store_true")
    args = ap.parse_args()

    _setup_logging()

    if not args.skip_gdp:
        years = list(range(args.gdp_start, args.gdp_end + 1))
        log.info("Municipal GDP (table 5938): %d..%d", years[0], years[-1])
        gdp = fetch_gdp(years)
        if not gdp.empty:
            gdp.to_csv(paths.PROCESSED / "gdp_muni_panel.csv", index=False, encoding="utf-8")
            try:
                gdp.to_parquet(paths.PROCESSED / "gdp_muni_panel.parquet", index=False)
            except Exception as exc:
                log.warning("parquet write failed: %s", exc)
            log.info("wrote gdp_muni_panel (%d rows, %d municipalities, %d-%d)",
                     len(gdp), gdp["municipality_code"].nunique(),
                     int(gdp["year"].min()), int(gdp["year"].max()))

    if not args.skip_pop:
        years = list(range(args.gdp_start, dt.date.today().year + 1))
        log.info("Municipal population (table 6579): %d..%d", years[0], years[-1])
        pop = fetch_population(years)
        if not pop.empty:
            pop.to_csv(paths.PROCESSED / "population_muni_panel.csv", index=False, encoding="utf-8")
            try:
                pop.to_parquet(paths.PROCESSED / "population_muni_panel.parquet", index=False)
            except Exception as exc:
                log.warning("parquet write failed: %s", exc)
            log.info("wrote population_muni_panel (%d rows, %d municipalities, %d-%d)",
                     len(pop), pop["municipality_code"].nunique(),
                     int(pop["year"].min()), int(pop["year"].max()))

    if not args.skip_ipca:
        log.info("Metro-region IPCA (table 7060) ...")
        ipca = fetch_ipca_metro()
        if not ipca.empty:
            ipca.to_csv(paths.PROCESSED / "ipca_metro_panel.csv", index=False, encoding="utf-8")
            try:
                ipca.to_parquet(paths.PROCESSED / "ipca_metro_panel.parquet", index=False)
            except Exception as exc:
                log.warning("parquet write failed: %s", exc)
            log.info("wrote ipca_metro_panel (%d rows, %d areas)", len(ipca), ipca["area_code"].nunique())

    log.info("Done.")


if __name__ == "__main__":
    main()
