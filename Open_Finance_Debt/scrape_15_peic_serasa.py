"""scrape_15_peic_serasa.py — survey/registry indebtedness indicators: CNC PEIC + Serasa.

Author: Pedro Feijo de Moraes

Two standard public complements to the BCB ratio series (SGS 29034/29037) that the
pipeline lacked:

  * PEIC (Pesquisa de Endividamento e Inadimplência do Consumidor, CNC) — monthly
    household survey since Jan/2010: % de famílias endividadas, % com dívidas em atraso,
    % que não terão condições de pagar, and parcela média da renda comprometida com
    dívida. Primary file: the ABINEE/Decon mirror of CNC's série histórica
    (https://www.abinee.org.br/arquivos/decon/dados/shpeiccm.xls — single sheet, two-row
    header, dates from 2010-01, values as fractions; verified 2026-07, updated monthly).
    CNC's own portals (pesquisascnc.com.br, portaldocomercio.org.br) publish the same
    numbers as per-month posts, which is why the consolidated mirror is used.

  * Serasa "Mapa da Inadimplência e Negociação de Dívidas" — monthly count of
    consumers with negativated debts (inadimplentes/negativados) since 2016 + average
    debt. No official time-series download exists; the numbers live in Serasa press
    releases. This scrapes the press-release listing + release pages and regex-extracts
    (month, nº de inadimplentes em milhões, dívida média/total) — BEST EFFORT and
    intentionally conservative: rows carry the source URL for manual audit.

Outputs:
    raw/PEIC_SERASA/shpeiccm.xls + serasa_*.html
    processed/peic_panel.csv/.parquet       (date, endividadas_pct, atraso_pct,
                                             sem_condicoes_pct, renda_comprometida_pct)
    processed/serasa_inadimplencia.csv      (date, negativados_mn, value_text, url)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_15_peic_serasa.py
    python Open_Finance_Debt/scrape_15_peic_serasa.py --skip-serasa
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    ensure_module("xlrd", __file__)          # legacy .xls engine for the PEIC mirror
except Exception:
    pass
from utils import paths  # noqa: E402

import requests  # noqa: E402
import pandas as pd  # noqa: E402

PEIC_URL = "https://www.abinee.org.br/arquivos/decon/dados/shpeiccm.xls"
SERASA_PAGES = [
    # rolling blog page with the latest Mapa numbers + occasional history
    "https://www.serasa.com.br/limpa-nome-online/blog/mapa-da-inadimplencia-e-renogociacao-de-dividas-no-brasil/",
    # press-release listing (paginated) — release pages carry the monthly headline
    "https://www.serasa.com.br/imprensa/",
]
H = {"user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}

MONTHS = {m: i + 1 for i, m in enumerate(
    ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho",
     "agosto", "setembro", "outubro", "novembro", "dezembro"])}
MONTHS["marco"] = 3

# "83,5 milhões de inadimplentes|negativados ... em maio de 2026" (any order nearby).
# Require inadimplente/negativado specifically — "endividados" is a different (larger)
# universe and mixing it in corrupts the delinquency series.
RX_NEG = re.compile(r"([\d]{2,3},?\d?)\s*milh\w+\s+de\s+(?:pessoas\s+)?(?:consumidores\s+)?"
                    r"(?:brasileiros\s+)?(?:inadimplentes|negativad\w+)", re.I)
RX_MONTH = re.compile(r"(janeiro|fevereiro|mar[çc]o|abril|maio|junho|julho|agosto|"
                      r"setembro|outubro|novembro|dezembro)\s+de\s+(20\d\d)", re.I)

log = logging.getLogger("peic_serasa")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "peic_serasa.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


# --------------------------------------------------------------------------- #
# PEIC (CNC, via ABINEE mirror)
# --------------------------------------------------------------------------- #
def pull_peic(raw_dir: Path) -> pd.DataFrame:
    xls_path = raw_dir / "shpeiccm.xls"
    r = requests.get(PEIC_URL, headers=H, timeout=120)
    r.raise_for_status()
    xls_path.write_bytes(r.content)
    raw = pd.read_excel(xls_path, sheet_name=0, header=None)

    # data rows = first column parses as a date (layout: title rows, then a 2-row header)
    dates = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
    data = raw[dates.notna()].copy()
    data.iloc[:, 0] = dates[dates.notna()].values
    df = pd.DataFrame({
        "date": pd.to_datetime(data.iloc[:, 0]).dt.to_period("M").dt.to_timestamp(),
        "endividadas_pct": pd.to_numeric(data.iloc[:, 1], errors="coerce") * 100,
        "atraso_pct": pd.to_numeric(data.iloc[:, 2], errors="coerce") * 100,
        "sem_condicoes_pct": pd.to_numeric(data.iloc[:, 3], errors="coerce") * 100,
        "renda_comprometida_pct": pd.to_numeric(data.iloc[:, 4], errors="coerce") * 100,
    }).dropna(subset=["endividadas_pct"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        raise RuntimeError("PEIC parse produced 0 rows — mirror layout changed?")
    return df


# --------------------------------------------------------------------------- #
# Serasa Mapa da Inadimplência (press releases; best effort)
# --------------------------------------------------------------------------- #
def _harvest_serasa_page(url: str, raw_dir: Path, idx: int) -> list[dict]:
    try:
        r = requests.get(url, headers=H, timeout=120)
        if r.status_code != 200:
            log.warning("serasa %s -> HTTP %s", url[:80], r.status_code)
            return []
        html = r.text
    except Exception as exc:
        log.warning("serasa fetch failed %s: %s", url[:80], exc)
        return []
    (raw_dir / f"serasa_{idx:02d}.html").write_text(html, encoding="utf-8")
    flat = re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I))
    flat = re.sub(r"\s+", " ", flat)
    rows = []
    for m in RX_NEG.finditer(flat):
        # nearest explicit "month de year" within a window around the hit
        s, e = max(0, m.start() - 260), m.end() + 260
        window = flat[s:e]
        mm = RX_MONTH.search(window)
        if not mm:
            continue
        month = MONTHS.get(mm.group(1).lower().replace("ç", "c"), None)
        if month is None:
            continue
        val = float(m.group(1).replace(",", "."))
        rows.append({"date": f"{int(mm.group(2))}-{month:02d}-01", "negativados_mn": val,
                     "value_text": m.group(0).strip(), "url": url})
    return rows


def pull_serasa(raw_dir: Path) -> pd.DataFrame:
    rows, release_urls = [], []
    for i, url in enumerate(SERASA_PAGES):
        rows.extend(_harvest_serasa_page(url, raw_dir, i))
        # follow release links from the listing page(s)
        try:
            html = (raw_dir / f"serasa_{i:02d}.html").read_text(encoding="utf-8", errors="ignore")
            release_urls.extend(re.findall(r'href="(https://www\.serasa\.com\.br/imprensa/[^"]*inadimpl[^"]*)"', html))
        except Exception:
            pass
    for j, url in enumerate(list(dict.fromkeys(release_urls))[:20]):
        rows.extend(_harvest_serasa_page(url, raw_dir, 50 + j))
        time.sleep(0.5)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "negativados_mn", "value_text", "url"])
    # one value per month: keep the modal/most-repeated reading (releases repeat the headline)
    df["date"] = pd.to_datetime(df["date"])
    df = (df.groupby(["date", "negativados_mn"]).first().reset_index()
            .sort_values(["date", "negativados_mn"])
            .drop_duplicates(subset=["date"], keep="last").reset_index(drop=True))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="CNC PEIC + Serasa indebtedness indicators.")
    ap.add_argument("--skip-serasa", action="store_true", help="only pull the PEIC series")
    args = ap.parse_args()

    _setup_logging()
    raw_dir = paths.RAW / "PEIC_SERASA"
    raw_dir.mkdir(parents=True, exist_ok=True)

    peic = pull_peic(raw_dir)
    peic.to_csv(paths.PROCESSED / "peic_panel.csv", index=False, encoding="utf-8")
    try:
        peic.to_parquet(paths.PROCESSED / "peic_panel.parquet", index=False)
    except Exception:
        pass
    log.info("wrote peic_panel (%d months, %s..%s; last endividadas=%.1f%%)",
             len(peic), peic["date"].min().date(), peic["date"].max().date(),
             peic["endividadas_pct"].iloc[-1])

    if not args.skip_serasa:
        ser = pull_serasa(raw_dir)
        ser.to_csv(paths.PROCESSED / "serasa_inadimplencia.csv", index=False, encoding="utf-8")
        if ser.empty:
            log.warning("serasa: no monthly readings extracted (site layout may have changed); "
                        "peic_panel is unaffected.")
        else:
            log.info("wrote serasa_inadimplencia (%d months, %s..%s)", len(ser),
                     ser["date"].min().date(), ser["date"].max().date())
    log.info("Done.")


if __name__ == "__main__":
    main()
