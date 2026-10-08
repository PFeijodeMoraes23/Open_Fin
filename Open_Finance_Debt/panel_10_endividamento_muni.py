"""panel_10_endividamento_muni.py — municipal debt-to-income (endividamento) ratio.

Author: Pedro Feijo de Moraes

The finest-geography household-debt-BURDEN measure the data honestly supports (a subagent audit
showed a municipal *comprometimento* is not constructible — ESTBAN has only credit stocks, no
maturity/amortization buckets, no PF/PJ split, and a national-only rate, so it would collapse to
endividamento×rate). This builds the defensible alternative: a município-level **endividamento**
(debt stock ÷ income), mirroring panel_2's UF construction one level finer:

    endividamento_muni(m, y) = 100 · credit_ex_rural(m, Dec y) / (massa_salarial_ativos(m, y) · 12)

- Numerator: ESTBAN year-end (December) bank credit, rural stripped (credit_total − credit_rural),
  summed over institutions in the município (panel_7). CAVEAT: ESTBAN cannot split PF/PJ, so this is
  total (household+corporate) credit — a debt-to-wage ratio, not household-only. Reported honestly.
- Denominator: RAIS annual formal wage bill × 12 (employment_rais_muni). CAVEAT: formal wages only.
- Also aggregated to MCA via the muni→MCA crosswalk (boundary-stable geography).

Annual, 2016–2023 (RAIS caps coverage). Enables a município/MCA shift-share on a burden RATIO rather
than raw credit — though the ratio is credit/wage, so interpret as a debt-intensity index.

Output: processed/endividamento_muni_panel.csv/.parquet  (município × year, + mca_code)

Usage (from Open-Finance/Code/Open_Fin/, after panel_7):
    python Open_Finance_Debt/panel_10_endividamento_muni.py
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

import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
CROSSWALK = paths.OPEN_FINANCE / "IBGE" / "muni_mca_regions_2010_2024_panel.csv"
log = logging.getLogger("endiv_muni")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "endiv_muni.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def main() -> None:
    _setup_logging()
    est = pd.read_csv(PROC / "estban_muni_panel.csv", parse_dates=["date"], dtype={"codmun_ibge": str})
    est["year"] = est["date"].dt.year
    # year-end (December) municipal credit, rural stripped, summed over institutions
    dec = est[est["date"].dt.month == 12].copy()
    dec["credit_consumo"] = dec["credit_total"].fillna(0) - dec["credit_rural"].fillna(0)
    muni = dec.groupby(["codmun_ibge", "uf", "year"]).agg(
        credit_total=("credit_total", "sum"), credit_ex_rural=("credit_consumo", "sum")).reset_index()

    rais = pd.read_csv(PROC / "employment_rais_muni.csv", dtype={"municipality_code": str})
    rais = rais.rename(columns={"municipality_code": "codmun_ibge"})[
        ["codmun_ibge", "year", "massa_salarial_ativos"]]
    # ESTBAN codmun_ibge is 7-digit IBGE; RAIS municipality_code is 7-digit — align on 7
    muni["codmun7"] = muni["codmun_ibge"].str[:7]
    rais["codmun7"] = rais["codmun_ibge"].str[:7]
    df = muni.merge(rais[["codmun7", "year", "massa_salarial_ativos"]], on=["codmun7", "year"], how="inner")
    df = df[df["massa_salarial_ativos"] > 0]
    df["income_annual"] = df["massa_salarial_ativos"] * 12
    df["endividamento_muni_pct"] = 100 * df["credit_ex_rural"] / df["income_annual"]
    df["endividamento_total_pct"] = 100 * df["credit_total"] / df["income_annual"]

    # MCA crosswalk (boundary-stable geography)
    if CROSSWALK.exists():
        cw = pd.read_csv(CROSSWALK, dtype={"municipality_code": str})
        cw["codmun7"] = cw["municipality_code"].str[:7]
        cw = cw.dropna(subset=["mca_code"]).drop_duplicates("codmun7")[["codmun7", "mca_code"]]
        df = df.merge(cw, on="codmun7", how="left")
    else:
        log.warning("crosswalk missing at %s — mca_code omitted", CROSSWALK)

    keep = ["codmun_ibge", "uf", "year", "credit_ex_rural", "credit_total", "income_annual",
            "endividamento_muni_pct", "endividamento_total_pct"]
    if "mca_code" in df:
        keep.append("mca_code")
    out = df[keep].sort_values(["year", "codmun_ibge"]).reset_index(drop=True)

    dst = PROC / "endividamento_muni_panel.csv"
    out.to_csv(dst, index=False, encoding="utf-8")
    try:
        out.to_parquet(dst.with_suffix(".parquet"), index=False)
    except Exception:
        pass
    yr = out["year"].max()
    med = out[out["year"] == yr]["endividamento_muni_pct"].median()
    log.info("wrote endividamento_muni_panel (%d rows, %d municípios, %d-%d)",
             len(out), out["codmun_ibge"].nunique(), out["year"].min(), out["year"].max())
    log.info("median municipal endividamento (ex-rural credit / wage-bill) in %d: %.0f%% "
             "(NB: total credit incl. PJ ÷ formal wage bill — a debt-intensity index, not household-only)",
             yr, med)
    log.info("Done.")


if __name__ == "__main__":
    main()
