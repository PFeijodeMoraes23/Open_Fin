"""panel_2_endividamento_uf.py — constructed household debt burden by UF.

Author: Pedro Feijo de Moraes

BCB publishes comprometimento/endividamento das famílias only at the NATIONAL level
(SGS, in scrape_6). This builds regional (UF) analogues from SCR.data household credit
(panel_1) + PNAD income + population (IBGE SIDRA).

HEADLINE basis = **household CONSUMPTION credit (PF ex-rural)**. SCR books rural/
agroindustrial credit to individual farmers as PF; that is business credit (up to ~42%
of the "PF" book in agribusiness states like MT), so it is EXCLUDED from the headline
numerator and reported separately. The all-PF ("total") figures are kept alongside for
comparison with BCB, whose famílias series includes rural PF.

  endividamento (stock / income):
      = carteira_consumo_PF (year-end, R$) / (income_pc_monthly * population * 12)

  comprometimento (debt service / income) — two variants:
      principal = Σ_modalidade (a_vencer_ate_90 + a_vencer_91_360)   # ex-rural principal <=12m
      interest  = Σ_modalidade carteira_m * rate_m(year)             # per-modalidade PF rate
      comprometimento_principal = principal / aggregate_income
      comprometimento_total     = (principal + interest) / aggregate_income

  Interest uses the SGS PF stock-representative rate (20716, "Taxa média de juros das
  operações de crédito - PF - Total", ~36% a.a.) applied to the ex-rural book. Per-
  modality "livres PF" rates were investigated and REJECTED: SGS publishes new-operation
  (marginal) rates, not rates on the outstanding stock, and for revolving credit these
  are enormous (cartão rotativo ≈ 452% a.a., cheque especial ≈ 138%) — applying them to
  full carteira balances (much of a card balance is non-interest float) roughly tripled
  the implied debt service to an impossible >70% of income. 20716 is balance-weighted
  across cheap direcionado credit and is the only stock-applicable PF rate. Regional
  variation in comprometimento therefore comes from principal-due and balances (which do
  vary by UF via modality mix), not from a spuriously region-specific rate.

PRICE BASIS (verified 2026-07): both numerator (SCR carteira) and denominator (SIDRA
7437 v10750) are in CURRENT reais — the income series grows with the price level (SP
2012→2025 income ×2.20 vs IPCA ×2.12), i.e. it is effectively nominal despite the "real"
table title ("a preços médios do ano" = each year at its own prices). So NO deflator
reflation is applied; doing so would over-state early-year debt burden.

COVERAGE CAVEAT: SCR's mandatory reporting threshold fell from R$5,000 to R$200 in steps
through ~2012–2016, so the pre-2016 carteira understates household credit and the
2012→2016 growth partly reflects widening coverage, not real deleveraging/leveraging.
Rows carry ``coverage_flag``; regional trend analysis should prefer 2016→.

PROXY CAVEAT: SCR gives portfolio STOCKS + remaining-maturity buckets, not realised cash
flows. Treat as regional debt-burden indicators, not exact replicas of SGS 29034/29037.

Inputs:  processed/scr_carteira_by_uf_modalidade.csv (panel_1, carteira + a_vencer by modality)
         processed/bcb_sgs_panel.csv (scrape_6, per-modalidade PF credit rates)
         IBGE SIDRA t/7437 v/10750 (income/person/month), t/6579 v/9324 (population)
Output:  processed/constructed_debt_burden_uf.csv/.parquet

Usage (from Open-Finance/Code/Open_Fin/, after panel_1 + scrape_6):
    python Open_Finance_Debt/panel_2_endividamento_uf.py
"""
from __future__ import annotations

import logging
import sys
import unicodedata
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


def _norm(s: str) -> str:
    """Lower-case, accent-stripped modality string for robust keyword matching."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return s.lower()


def classify_modalidade(mod: str) -> str:
    """Map an SCR PF modality to a household-credit category (or 'rural' to exclude)."""
    m = _norm(mod)
    if "rural" in m or "agroindustrial" in m:
        return "rural"
    if "cartao" in m:
        return "cartao"
    if "consigna" in m:
        return "nao_consig" if "sem consigna" in m else "consig"
    if "veiculo" in m:
        return "veiculos"
    if "habitacional" in m or "imobiliar" in m:
        return "habitacional"
    return "outros"        # 'Outros créditos' and any unmatched PF modality


def sgs_pf_rate_by_year() -> dict[int, float]:
    """Stock-representative PF credit rate (% a.a., SGS 20716) averaged per year.

    20716 = 'Taxa média de juros das operações de crédito - Pessoas físicas - Total',
    balance-weighted across the whole PF book (incl. cheap direcionado), so it is
    applicable to an outstanding stock — unlike the per-modality *new-operation* rates
    (see module docstring for why those were rejected).
    """
    p = paths.PROCESSED / "bcb_sgs_panel.csv"
    if not p.exists():
        log.warning("bcb_sgs_panel.csv missing — interest component will be 0"); return {}
    s = pd.read_csv(p)
    s = s[s["series_code"] == 20716].copy()
    if s.empty:
        return {}
    s["year"] = pd.to_datetime(s["date"]).dt.year
    return {int(y): float(v) for y, v in s.groupby("year")["value"].mean().items()}


def load_pf_modalidade() -> pd.DataFrame:
    """Year-end PF carteira + a_vencer buckets + category, per (year, uf, modalidade)."""
    src = paths.PROCESSED / "scr_carteira_by_uf_modalidade.csv"
    if not src.exists():
        log.error("missing %s — run panel_1 first.", src); raise SystemExit(2)
    scr = pd.read_csv(src, parse_dates=["date"], encoding="latin-1")
    need = {"a_vencer_ate_90_dias", "a_vencer_de_91_ate_360_dias", "carteira_ativa"}
    if not need.issubset(scr.columns):
        log.error("panel_1 modalidade output lacks %s — re-run panel_1.", need); raise SystemExit(2)
    pf = scr[scr["modalidade"].astype(str).str.startswith("PF")].copy()
    pf["year"] = pf["date"].dt.year
    # year-end snapshot per (year, uf, modalidade): keep the latest month in the year
    idx = pf.groupby(["year", "uf", "modalidade"])["date"].idxmax()
    pf = pf.loc[idx].copy()
    pf["category"] = pf["modalidade"].map(classify_modalidade)
    pf["principal_12m"] = (pf["a_vencer_ate_90_dias"].fillna(0)
                           + pf["a_vencer_de_91_ate_360_dias"].fillna(0))
    return pf


def population_by_uf_year() -> pd.DataFrame:
    """Official IBGE estimate (6579); the 2022–2023 census gap filled log-linearly."""
    pop = fetch_sidra(6579, 9324, "population")
    grid = pd.MultiIndex.from_product(
        [sorted(UF_CODE.values()), range(int(pop["year"].min()), int(pop["year"].max()) + 1)],
        names=["uf", "year"]).to_frame(index=False)
    pop = grid.merge(pop, on=["uf", "year"], how="left").sort_values(["uf", "year"])
    # Population grows geometrically -> interpolate in log space (linear on log(pop)),
    # correct for the 2022–2023 census-estimate gap instead of straight-line interpolation.
    import numpy as np
    pop["population"] = pop.groupby("uf")["population"].transform(
        lambda s: np.exp(np.log(s).interpolate(limit_direction="both")))
    return pop[["uf", "year", "population"]]


def main() -> None:
    _setup_logging()
    pf = load_pf_modalidade()
    log.info("SCR PF modalidade: %d rows, %d-%d, categories=%s",
             len(pf), pf["year"].min(), pf["year"].max(), sorted(pf["category"].unique()))

    # --- split rural vs consumo, collapse to (year, uf) totals ------------------------- #
    pf["is_consumo"] = pf["category"] != "rural"

    def _sum(mask, col):
        return pf[mask].groupby(["year", "uf"])[col].sum()

    agg = pd.DataFrame({
        "carteira_pf":       _sum(pf["is_consumo"], "carteira_ativa"),   # headline = ex-rural
        "carteira_pf_rural": _sum(~pf["is_consumo"], "carteira_ativa"),
        "carteira_pf_total": pf.groupby(["year", "uf"])["carteira_ativa"].sum(),
        "debt_service_principal_12m": _sum(pf["is_consumo"], "principal_12m"),
    }).reset_index()
    agg["carteira_pf_rural"] = agg["carteira_pf_rural"].fillna(0)
    agg["rural_share_pct"] = 100 * agg["carteira_pf_rural"] / agg["carteira_pf_total"]

    # interest = stock-representative PF rate (20716) on the ex-rural book (see docstring)
    rate = sgs_pf_rate_by_year()
    agg["avg_credit_rate_pct"] = agg["year"].map(rate)
    agg["interest_annual"] = agg["carteira_pf"] * agg["avg_credit_rate_pct"].fillna(0) / 100

    # --- income + population denominator ---------------------------------------------- #
    income = fetch_sidra(7437, 10750, "income_pc_monthly")   # current R$ (see PRICE BASIS note)
    pop = population_by_uf_year()
    log.info("IBGE income rows=%d (%s-%s), population rows=%d",
             len(income), income["year"].min(), income["year"].max(), len(pop))

    df = agg.merge(income, on=["year", "uf"], how="inner").merge(pop, on=["year", "uf"], how="left")
    df["income_aggregate_annual"] = df["income_pc_monthly"] * df["population"] * 12

    df["credit_per_capita"] = df["carteira_pf"] / df["population"]

    df["endividamento_pct"] = 100 * df["carteira_pf"] / df["income_aggregate_annual"]
    df["endividamento_total_pct"] = 100 * df["carteira_pf_total"] / df["income_aggregate_annual"]
    df["comprometimento_principal_pct"] = 100 * df["debt_service_principal_12m"] / df["income_aggregate_annual"]
    df["comprometimento_total_pct"] = 100 * (df["debt_service_principal_12m"] + df["interest_annual"]) / df["income_aggregate_annual"]
    df["coverage_flag"] = df["year"].apply(lambda y: "coverage-expansion" if y < 2016 else "stable")
    df = df.sort_values(["year", "uf"]).reset_index(drop=True)

    out = paths.PROCESSED / "constructed_debt_burden_uf.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    try:
        df.to_parquet(paths.PROCESSED / "constructed_debt_burden_uf.parquet", index=False)
    except Exception:
        pass
    log.info("wrote constructed_debt_burden_uf (%d rows, %d-%d)", len(df), df["year"].min(), df["year"].max())

    # --- validation: constructed (consumo & total) national endividamento vs BCB 29037 - #
    sgs_p = paths.PROCESSED / "bcb_sgs_panel.csv"
    bcb = {}
    if sgs_p.exists():
        s = pd.read_csv(sgs_p, parse_dates=["date"]); s["year"] = s["date"].dt.year
        bcb = s[s["series_code"] == 29037].groupby("year")["value"].mean().round(1).to_dict()

    def _nat(num):
        g = df.groupby("year").apply(
            lambda x: 100 * x[num].sum() / x["income_aggregate_annual"].sum(), include_groups=False)
        return {int(y): round(v, 1) for y, v in g.items()}
    end_consumo, end_total = _nat("carteira_pf"), _nat("carteira_pf_total")
    log.info("VALIDATION national endividamento (last 6 yrs):")
    for y in sorted(end_consumo)[-6:]:
        log.info("  %d: consumo=%.1f  total(incl.rural)=%.1f  BCB29037=%s",
                 y, end_consumo[y], end_total[y], bcb.get(y, "—"))
    log.info("national rural share of PF book (latest): %.1f%%",
             100 * df[df["year"] == df["year"].max()]["carteira_pf_rural"].sum()
             / df[df["year"] == df["year"].max()]["carteira_pf_total"].sum())
    log.info("Done.")


if __name__ == "__main__":
    main()
