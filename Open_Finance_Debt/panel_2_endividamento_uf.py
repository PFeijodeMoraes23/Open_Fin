"""panel_2_endividamento_uf.py — constructed household debt burden by UF.

Author: Pedro Feijo de Moraes

BCB publishes comprometimento/endividamento das famílias only at the NATIONAL level
(SGS, in scrape_6). This builds regional (UF) analogues from SCR.data household credit
(panel_1) + PNAD income + population (IBGE SIDRA):

  endividamento (stock / income):
      = carteira_ativa_PF (year-end, R$) / (income_pc_monthly * population * 12)

  comprometimento (debt service / income) — two variants:
      principal = (a_vencer_ate_90 + a_vencer_91_360)            # PF principal due <=12m
      interest  = carteira_ativa_PF * SGS avg PF credit rate (20716)
      comprometimento_principal = principal / aggregate_income
      comprometimento_total     = (principal + interest) / aggregate_income

PROXY CAVEAT: SCR gives portfolio STOCKS + remaining-maturity buckets, not realised cash
flows; the national avg rate is applied to the PF book as an interest approximation. Treat
as regional debt-burden indicators, not exact replicas of SGS 29034/29037.

Inputs:  processed/scr_carteira_by_uf_cliente.csv (panel_1, with a_vencer buckets)
         processed/bcb_sgs_panel.csv (scrape_6, series 20716 avg PF credit rate)
         IBGE SIDRA t/7437 v/10750 (income/person/month), t/6579 v/9324 (population)
Output:  processed/constructed_debt_burden_uf.csv/.parquet

Usage (from Open-Finance/Code/, after panel_1 + scrape_6):
    python Open_Finance_Debt/panel_2_endividamento_uf.py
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

import requests  # noqa: E402
import pandas as pd  # noqa: E402

SIDRA = "https://apisidra.ibge.gov.br/values/t/{t}/n3/all/v/{v}/p/all"
H = {"user-agent": "Mozilla/5.0 (Open_Finance_Debt research scraper)"}
UF_CODE = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
    "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
    "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
    "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF",
}
log = logging.getLogger("debt_burden")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "debt_burden.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def fetch_sidra(t: int, v: int, value_name: str) -> pd.DataFrame:
    j = requests.get(SIDRA.format(t=t, v=v), headers=H, timeout=120).json()
    rows = []
    for rec in j[1:]:
        code, year, val = rec.get("D1C"), rec.get("D3N"), rec.get("V")
        if code not in UF_CODE or val in (None, "...", "-", ".."):
            continue
        try:
            rows.append({"uf": UF_CODE[code], "year": int(year), value_name: float(val)})
        except (TypeError, ValueError):
            continue
    return pd.DataFrame(rows)


def sgs_rate_by_year() -> dict:
    """National avg PF credit rate (% a.a., SGS 20716) averaged per year, from bcb_sgs_panel.

    2026-07 fix: this previously used 20783, which is actually the average credit SPREAD
    (p.p.), not the interest rate — it understated the interest component. 20716 is the
    verified 'Taxa média de juros das operações de crédito - Pessoas físicas - Total'.
    """
    p = paths.PROCESSED / "bcb_sgs_panel.csv"
    if not p.exists():
        log.warning("bcb_sgs_panel.csv missing — interest component will be 0"); return {}
    s = pd.read_csv(p)
    s = s[s["series_code"] == 20716].copy()
    if s.empty:
        return {}
    s["year"] = pd.to_datetime(s["date"]).dt.year
    return s.groupby("year")["value"].mean().to_dict()


def main() -> None:
    _setup_logging()
    src = paths.PROCESSED / "scr_carteira_by_uf_cliente.csv"
    if not src.exists():
        log.error("missing %s — run panel_1 first.", src); raise SystemExit(2)

    scr = pd.read_csv(src, parse_dates=["date"])
    need = {"a_vencer_ate_90_dias", "a_vencer_de_91_ate_360_dias"}
    if not need.issubset(scr.columns):
        log.error("panel_1 output lacks maturity buckets %s — re-run panel_1 (it now sums them).", need)
        raise SystemExit(2)

    pf = scr[scr["cliente"].astype(str).str.upper() == "PF"].copy()
    pf["year"] = pf["date"].dt.year
    idx = pf.groupby(["year", "uf"])["date"].idxmax()        # year-end (latest month in year)
    keep = ["year", "uf", "carteira_ativa", "a_vencer_ate_90_dias", "a_vencer_de_91_ate_360_dias"]
    pf = pf.loc[idx, keep].rename(columns={"carteira_ativa": "carteira_pf"})
    pf["debt_service_principal_12m"] = pf["a_vencer_ate_90_dias"].fillna(0) + pf["a_vencer_de_91_ate_360_dias"].fillna(0)
    log.info("SCR PF: %d (year,uf) cells, %d-%d", len(pf), pf["year"].min(), pf["year"].max())

    income = fetch_sidra(7437, 10750, "income_pc_monthly")
    pop = fetch_sidra(6579, 9324, "population")
    log.info("IBGE income rows=%d (%s-%s), population rows=%d", len(income),
             income["year"].min(), income["year"].max(), len(pop))

    grid = pd.MultiIndex.from_product([sorted(UF_CODE.values()),
                                       range(int(pop["year"].min()), int(pop["year"].max()) + 1)],
                                      names=["uf", "year"]).to_frame(index=False)
    pop = grid.merge(pop, on=["uf", "year"], how="left")
    pop["population"] = pop.groupby("uf")["population"].transform(lambda s: s.interpolate(limit_direction="both"))

    df = pf.merge(income, on=["year", "uf"], how="inner").merge(pop, on=["year", "uf"], how="left")
    df["income_aggregate_annual"] = df["income_pc_monthly"] * df["population"] * 12

    rate = sgs_rate_by_year()
    df["avg_credit_rate_pct"] = df["year"].map(rate)
    df["interest_annual"] = df["carteira_pf"] * df["avg_credit_rate_pct"].fillna(0) / 100

    df["credit_per_capita"] = df["carteira_pf"] / df["population"]
    df["endividamento_pct"] = 100 * df["carteira_pf"] / df["income_aggregate_annual"]
    df["comprometimento_principal_pct"] = 100 * df["debt_service_principal_12m"] / df["income_aggregate_annual"]
    df["comprometimento_total_pct"] = 100 * (df["debt_service_principal_12m"] + df["interest_annual"]) / df["income_aggregate_annual"]
    df = df.sort_values(["year", "uf"]).reset_index(drop=True)

    out = paths.PROCESSED / "constructed_debt_burden_uf.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    try:
        df.to_parquet(paths.PROCESSED / "constructed_debt_burden_uf.parquet", index=False)
    except Exception:
        pass
    log.info("wrote constructed_debt_burden_uf (%d rows, %d-%d)", len(df), df["year"].min(), df["year"].max())

    def _nat(col, num):
        g = df.groupby("year").apply(lambda x: 100 * x[num].sum() / x["income_aggregate_annual"].sum(),
                                     include_groups=False)
        return {int(y): round(v, 1) for y, v in g.tail(5).items()}
    log.info("implied national endividamento %%: %s", _nat("end", "carteira_pf"))
    log.info("implied national comprometimento (principal) %%: %s", _nat("cmp", "debt_service_principal_12m"))
    log.info("Done.")


if __name__ == "__main__":
    main()
