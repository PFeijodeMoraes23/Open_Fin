"""scrape_9_bcb_scr.py — BCB SCR.data (credit registry aggregates) — full public pull.

Author: Pedro Feijo de Moraes

Downloads ALL publicly available SCR.data from the Banco Central do Brasil: the
monthly aggregate credit micro-data (by UF / modalidade / cliente / origem /
indexador / porte / ocupacao / CNAE), plus the official documentation PDFs.

Source (confirmed, no auth):
    Data  (Versão 1): https://www.bcb.gov.br/pda/desig/planilha_{YEAR}.zip
    Data  (Versão 2): https://www.bcb.gov.br/pda/desig/scrdata_{YEAR}.zip
    Docs  + catalog : https://dadosabertos.bcb.gov.br/api/3/action/package_show?id=scr_data
Each annual zip holds 12 monthly CSVs `planilha_YYYYMM.csv` (sep=';', decimal=',',
UTF-8, 23 columns). Files are large (a recent year ≈ 400 MB), so this is incremental:
a year is skipped when its local month files already look complete.

Writes to the repo's existing SCR location (shared/SCR/SCRData), compatible with
SCR_process.R:
    <SCRData>/planilhaYYYY/planilha_YYYYMM.csv
    <SCRData>/docs/*.pdf
    <SCRData>/_scr_download_manifest.csv

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_9_bcb_scr.py --manifest-only      # dry run: sizes + local status
    python Open_Finance_Debt/scrape_9_bcb_scr.py                      # download all missing/incomplete years
    python Open_Finance_Debt/scrape_9_bcb_scr.py --years 2025 2026    # specific years
    python Open_Finance_Debt/scrape_9_bcb_scr.py --version 2 --force  # V2 layout, re-download
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import logging
import sys
import zipfile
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

PDA = "https://www.bcb.gov.br/pda/desig"
URL = {1: PDA + "/planilha_{year}.zip", 2: PDA + "/scrdata_{year}.zip"}
CKAN = "https://dadosabertos.bcb.gov.br/api/3/action/package_show"
FIRST_YEAR = 2012
HEADERS = {"user-agent": "Mozilla/5.0 (Open_Finance_Debt research scraper)"}

SCR_ROOT = (paths._ofp.SCR if getattr(paths, "_ofp", None) else paths.OPEN_FINANCE / "shared" / "SCR") / "SCRData"
log = logging.getLogger("scr")


def _setup_logging() -> None:
    paths.ensure_dirs()
    SCR_ROOT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "scr.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def expected_months(year: int, today: dt.date) -> int:
    if year < FIRST_YEAR:
        return 0
    if year == FIRST_YEAR:
        return 7                       # Jun–Dec 2012
    if year < today.year:
        return 12
    # current year: data lags ~1-2 months; count months up to ~2 months ago
    return max(0, today.month - 2)


def local_complete(year: int, today: dt.date) -> tuple[int, int]:
    """(present, expected) monthly CSVs already on disk for the year."""
    ydir = SCR_ROOT / f"planilha{year}"
    present = len(list(ydir.glob(f"planilha_{year}*.csv"))) if ydir.exists() else 0
    return present, expected_months(year, today)


@retry(stop=stop_after_attempt(3),
       wait=wait_exponential(multiplier=2, min=4, max=60),
       retry=retry_if_exception_type(requests.RequestException))
def head(url: str):
    return requests.head(url, headers=HEADERS, timeout=60, allow_redirects=True)


@retry(stop=stop_after_attempt(3),
       wait=wait_exponential(multiplier=2, min=4, max=60),
       retry=retry_if_exception_type(requests.RequestException))
def download_zip(url: str, tmp: Path) -> int:
    nbytes = 0
    with requests.get(url, headers=HEADERS, timeout=900, stream=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk); nbytes += len(chunk)
    return nbytes


def extract_year(tmp: Path, year: int) -> int:
    ydir = SCR_ROOT / f"planilha{year}"
    ydir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(tmp) as z:
        for member in z.namelist():
            if member.lower().endswith(".csv"):
                data = z.read(member)
                (ydir / Path(member).name).write_bytes(data)
                n += 1
    return n


def fetch_docs() -> int:
    try:
        r = requests.get(CKAN, params={"id": "scr_data"}, headers={**HEADERS, "accept": "application/json"}, timeout=60)
        r.raise_for_status()
        resources = r.json()["result"]["resources"]
    except Exception as exc:
        log.warning("CKAN package_show failed: %s", exc); return 0
    docs = SCR_ROOT / "docs"; docs.mkdir(parents=True, exist_ok=True)
    n = 0
    for res in resources:
        url = res.get("url") or ""
        if url.lower().endswith(".pdf"):
            try:
                pdf = requests.get(url, headers=HEADERS, timeout=120); pdf.raise_for_status()
                (docs / (Path(url).name)).write_bytes(pdf.content); n += 1
            except Exception as exc:
                log.warning("doc download failed (%s): %s", url, exc)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Download all BCB SCR.data aggregates + docs.")
    ap.add_argument("--years", nargs="*", type=int, default=None, help="specific years (default: all 2012..now)")
    ap.add_argument("--version", type=int, choices=[1, 2], default=1, help="1=planilha (repo default), 2=scrdata")
    ap.add_argument("--force", action="store_true", help="re-download even if locally complete")
    ap.add_argument("--manifest-only", action="store_true", help="dry run: HEAD sizes + local status, no download")
    args = ap.parse_args()

    _setup_logging()
    today = dt.date.today()
    years = args.years or list(range(FIRST_YEAR, today.year + 1))
    tmpl = URL[args.version]
    log.info("SCR pull v%d: years %s -> %s", args.version, years[0], years[-1])
    log.info("SCRData root: %s", SCR_ROOT)

    tmp_dir = SCR_ROOT / "_tmp"; tmp_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for year in years:
        url = tmpl.format(year=year)
        present, expected = local_complete(year, today)
        complete = expected > 0 and present >= expected
        size_mb = None
        try:
            h = head(url)
            if h.status_code == 200:
                cl = h.headers.get("content-length")
                size_mb = round(int(cl) / 1e6, 1) if cl else None
            avail = h.status_code == 200
        except Exception as exc:
            log.warning("[%d] HEAD failed: %s", year, exc); avail = False

        action = "skip(local-complete)" if (complete and not args.force) else ("download" if avail else "unavailable")
        if args.manifest_only or action != "download":
            log.info("[%d] avail=%s size=%sMB local=%d/%d -> %s", year, avail, size_mb, present, expected, action)
            manifest.append({"year": year, "version": args.version, "url": url, "available": avail,
                             "size_mb": size_mb, "local_present": present, "expected": expected, "action": action})
            continue

        tmp = tmp_dir / f"v{args.version}_{year}.zip"
        try:
            nb = download_zip(url, tmp)
            ncsv = extract_year(tmp, year)
            tmp.unlink(missing_ok=True)
            log.info("[%d] downloaded %.0f MB -> extracted %d monthly CSVs", year, nb / 1e6, ncsv)
            manifest.append({"year": year, "version": args.version, "url": url, "available": True,
                             "size_mb": round(nb / 1e6, 1), "local_present": ncsv, "expected": expected,
                             "action": "downloaded"})
        except Exception as exc:
            log.error("[%d] download/extract failed: %s", year, exc)
            manifest.append({"year": year, "version": args.version, "url": url, "available": avail,
                             "size_mb": size_mb, "local_present": present, "expected": expected,
                             "action": f"error: {exc!s:.80}"})

    ndocs = 0 if args.manifest_only else fetch_docs()
    if not args.manifest_only:
        log.info("downloaded %d documentation PDF(s)", ndocs)

    mf = pd.DataFrame(manifest)
    mf.to_csv(SCR_ROOT / "_scr_download_manifest.csv", index=False, encoding="utf-8")
    log.info("manifest -> %s", SCR_ROOT / "_scr_download_manifest.csv")
    try:
        (tmp_dir).rmdir()
    except Exception:
        pass
    log.info("Done.")


if __name__ == "__main__":
    main()
