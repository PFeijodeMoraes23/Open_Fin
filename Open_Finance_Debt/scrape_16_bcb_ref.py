"""scrape_16_bcb_ref.py — BCB Financial Stability Report (REF) statistical annexes.

Author: Pedro Feijo de Moraes

The REF (Relatório de Estabilidade Financeira, semiannual) publishes DISTRIBUTIONAL
household-debt indicators that exist nowhere else in public data — comprometimento de
renda INDIVIDUAL (interquartile range, by modality, by income bracket) and endividamento
individual — i.e. *who* is squeezed, not just the aggregate ratio (SGS 29034/29037).

Each edition ships a statistical annex with one sheet per chart:
    https://www.bcb.gov.br/content/publicacoes/ref/{YYYYMM}/RELESTAB{YYYYMM}-refAnexoEstatistico.xlsx
Sheet layout (verified on 202504): row ~0 chapter, row ~2 "Gráfico X.Y.Z – <title>",
then a header row whose first cell is Data/Trimestre/Mês, dates down column 0, series
across. Sheet NUMBERS shift between editions, so extraction selects by TITLE regex.

Editions are probed per half-year (month 04/05 and 10/11 — the publication month moved
around: 201904, 201910, …, 202504, 202510, 202605) and 404s are skipped.

Outputs:
    raw/BCB_REF/RELESTAB{ed}-refAnexoEstatistico.xlsx
    processed/ref_annex_catalog.csv      (edition, sheet, title) — full chart inventory
    processed/ref_household_debt.csv/.parquet
        (edition, sheet, title, date, series, value) — tidy panel of every sheet whose
        title matches the household comprometimento/endividamento indicators.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_16_bcb_ref.py
    python Open_Finance_Debt/scrape_16_bcb_ref.py --start-year 2019
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    ensure_module("openpyxl", __file__)          # xlsx engine
except Exception:
    pass
from utils import paths  # noqa: E402

import requests  # noqa: E402
import pandas as pd  # noqa: E402

URL = "https://www.bcb.gov.br/content/publicacoes/ref/{ed}/RELESTAB{ed}-refAnexoEstatistico.xlsx"
H = {"user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}

TITLE_RX = re.compile(r"^(Gr[áa]fico|Tabela)\s", re.I)
# Household debt-distribution charts (titles are stable even when numbering shifts).
HOUSEHOLD_RX = re.compile(
    r"comprometimento de renda individual|endividamento individual|endividamento de risco",
    re.I)
DATE_HDR = {"data", "trimestre", "mês", "mes", "ano", "período", "periodo", "data-base"}

log = logging.getLogger("bcb_ref")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "bcb_ref.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def editions(start_year: int) -> list[str]:
    """Candidate YYYYMM editions to probe (publication month varies within the half)."""
    out, this_year = [], dt.date.today().year
    for y in range(start_year, this_year + 1):
        out += [f"{y}04", f"{y}05", f"{y}10", f"{y}11"]
    return out


def download(ed: str, raw_dir: Path) -> Path | None:
    path = raw_dir / f"RELESTAB{ed}-refAnexoEstatistico.xlsx"
    if path.exists() and path.stat().st_size > 50_000:
        return path
    try:
        r = requests.get(URL.format(ed=ed), headers=H, timeout=180)
    except Exception as exc:
        log.warning("[%s] download failed: %s", ed, exc)
        return None
    if r.status_code != 200 or len(r.content) < 50_000:
        return None
    path.write_bytes(r.content)
    log.info("[%s] downloaded annex (%.1f MB)", ed, len(r.content) / 1e6)
    return path


def sheet_title(df: pd.DataFrame) -> str:
    for _, row in df.head(6).iterrows():
        for v in row.dropna().tolist():
            if TITLE_RX.match(str(v)):
                return str(v).strip()
    return ""


def tidy_sheet(df: pd.DataFrame, edition: str, sheet: str, title: str) -> list[dict]:
    """Header row = first row whose col0 is a known date label OR sits right above the
    first date-parsable col0 cell; melt (date × series) below it."""
    col0 = df.iloc[:, 0]
    hdr_idx = None
    for i, v in col0.items():
        if isinstance(v, str) and v.strip().lower() in DATE_HDR:
            hdr_idx = i
            break
    if hdr_idx is None:
        parsed = pd.to_datetime(col0, errors="coerce")
        first_date = parsed.first_valid_index()
        if first_date is None or first_date == 0:
            return []
        hdr_idx = first_date - 1
    header = df.iloc[hdr_idx].tolist()
    names = []
    for j, v in enumerate(header):
        clean = re.sub(r"\s+", " ", str(v)).strip() if pd.notna(v) else ""
        names.append(clean if clean else f"col{j}")
    body = df.iloc[hdr_idx + 1:].copy()
    body.columns = names
    dates = pd.to_datetime(body.iloc[:, 0], errors="coerce")
    body = body[dates.notna()]
    if body.empty:
        return []
    rows = []
    for j, series in enumerate(names[1:], start=1):
        vals = pd.to_numeric(body.iloc[:, j], errors="coerce")
        for d, v in zip(pd.to_datetime(body.iloc[:, 0]), vals):
            if pd.notna(v):
                rows.append({"edition": edition, "sheet": sheet, "title": title,
                             "date": d.date(), "series": series, "value": float(v)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="BCB REF statistical annexes -> household debt distribution.")
    ap.add_argument("--start-year", type=int, default=2019)
    args = ap.parse_args()

    _setup_logging()
    raw_dir = paths.RAW / "BCB_REF"
    raw_dir.mkdir(parents=True, exist_ok=True)

    catalog, tidy = [], []
    found = 0
    for ed in editions(args.start_year):
        path = download(ed, raw_dir)
        if path is None:
            continue
        found += 1
        try:
            xl = pd.ExcelFile(path)
        except Exception as exc:
            log.warning("[%s] unreadable annex: %s", ed, exc)
            continue
        n_house = 0
        for sheet in xl.sheet_names:
            if not re.match(r"(Graf|Tab)", sheet):
                continue
            try:
                df = xl.parse(sheet, header=None)
            except Exception:
                continue
            title = sheet_title(df)
            catalog.append({"edition": ed, "sheet": sheet, "title": title})
            if title and HOUSEHOLD_RX.search(title):
                got = tidy_sheet(df, ed, sheet, title)
                tidy.extend(got)
                n_house += 1 if got else 0
        log.info("[%s] %d sheets cataloged, %d household-debt sheets tidied",
                 ed, len(xl.sheet_names), n_house)

    if not found:
        log.error("no REF annex reachable — check the URL pattern.")
        raise SystemExit(2)

    pd.DataFrame(catalog).to_csv(paths.PROCESSED / "ref_annex_catalog.csv",
                                 index=False, encoding="utf-8")
    td = pd.DataFrame(tidy)
    if td.empty:
        log.warning("household-debt title regex matched nothing — inspect ref_annex_catalog.csv")
    else:
        # later editions revise history: keep the newest edition's reading per (title-ish, date, series)
        td["indicator"] = td["title"].str.replace(r"^(Gr[áa]fico|Tabela)\s[\d.\sA-Za-z]*[–-]\s*",
                                                  "", regex=True).str.strip()
        td = td.sort_values(["indicator", "series", "date", "edition"])
        td.to_csv(paths.PROCESSED / "ref_household_debt.csv", index=False, encoding="utf-8")
        try:
            td.to_parquet(paths.PROCESSED / "ref_household_debt.parquet", index=False)
        except Exception:
            pass
        log.info("wrote ref_household_debt (%d rows, %d indicators, editions %s..%s)",
                 len(td), td["indicator"].nunique(), td["edition"].min(), td["edition"].max())
    log.info("Done (%d editions).", found)


if __name__ == "__main__":
    main()
