"""panel_7_estban_muni.py — institution × município bank credit from ESTBAN.

Author: Pedro Feijo de Moraes

ESTBAN (Estatística Bancária Mensal por município, BCB/COSIF) is the one source with BOTH
institution and município granularity for credit balances — the input the shift-share (Bartik)
Open-Finance-exposure design needs (IDENTIFICATION.md §5 P1b). Reads the combined
shared/ESTBAN/ESTBAN.csv (~349 MB) with usecols (memory-light) and tidies the credit verbetes:

    V160 = Operações de Crédito (total)   -> credit_total
    V163 = Financiamentos rurais          -> credit_rural
    V169 = Financiamentos imobiliários    -> credit_imob

One row per (date, município IBGE, institution CNPJ). CNPJ here is the 8-digit root, joinable
to of_participation_institution.cnpj_root (panel_8) and IF.Data.

Output: processed/estban_muni_panel.csv/.parquet   (monthly, institution × município)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/panel_7_estban_muni.py [--since 2016]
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

ESTBAN_CSV = paths.OPEN_FINANCE / "shared" / "ESTBAN" / "ESTBAN.csv"
USE = ["UF", "CODMUN_IBGE", "CNPJ", "NOME_INSTITUICAO", "V160", "V163", "V169", "YEAR", "MONTH"]
VMAP = {"V160": "credit_total", "V163": "credit_rural", "V169": "credit_imob"}
log = logging.getLogger("estban")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "estban.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def main() -> None:
    ap = argparse.ArgumentParser(description="Tidy ESTBAN into institution × município credit.")
    ap.add_argument("--since", type=int, default=2016, help="keep YEAR >= this")
    args = ap.parse_args()
    _setup_logging()
    if not ESTBAN_CSV.exists():
        log.error("missing %s", ESTBAN_CSV); raise SystemExit(2)

    log.info("reading %s (usecols) ...", ESTBAN_CSV.name)
    df = pd.read_csv(ESTBAN_CSV, sep=",", encoding="latin-1", usecols=USE,
                     dtype={"UF": "category", "CNPJ": "string", "NOME_INSTITUICAO": "string",
                            "CODMUN_IBGE": "string"}, low_memory=False)
    for v in VMAP:
        df[v] = pd.to_numeric(df[v], errors="coerce")
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    df["MONTH"] = pd.to_numeric(df["MONTH"], errors="coerce")
    df = df[df["YEAR"] >= args.since].dropna(subset=["YEAR", "MONTH", "CODMUN_IBGE"])
    df["date"] = pd.to_datetime(dict(year=df["YEAR"].astype(int), month=df["MONTH"].astype(int), day=1))
    df["cnpj_root"] = df["CNPJ"].str.replace(r"\D", "", regex=True).str.zfill(8).str[-8:]

    out = df.rename(columns={**VMAP, "UF": "uf", "CODMUN_IBGE": "codmun_ibge",
                             "NOME_INSTITUICAO": "nome"})[
        ["date", "uf", "codmun_ibge", "cnpj_root", "nome", "credit_total", "credit_rural", "credit_imob"]]
    out = out.sort_values(["date", "codmun_ibge", "cnpj_root"]).reset_index(drop=True)

    dst = paths.PROCESSED / "estban_muni_panel.csv"
    out.to_csv(dst, index=False, encoding="utf-8")
    try:
        out.to_parquet(dst.with_suffix(".parquet"), index=False)
    except Exception:
        pass
    log.info("wrote estban_muni_panel (%d rows, %s..%s, %d municípios, %d institutions)",
             len(out), out["date"].min().date(), out["date"].max().date(),
             out["codmun_ibge"].nunique(), out["cnpj_root"].nunique())
    nat = out.groupby("date")["credit_total"].sum().iloc[-1] / 1e12
    log.info("latest-month national credit (sum V160) = R$ %.2f tri", nat)
    log.info("Done.")


if __name__ == "__main__":
    main()
