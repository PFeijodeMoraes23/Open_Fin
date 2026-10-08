"""scrape_7_of_portal.py — Open Finance Brasil "Portal de Dados Abertos" catalog.

Author: Pedro Feijo de Moraes

dados.openfinancebrasil.org.br is a Next.js portal (NOT a CKAN). It lists curated
datasets (rankings, consents, services) under /conjuntos-de-dados/<slug>. As of this
build the dataset pages carry metadata but "Nenhum recurso encontrado" (no downloadable
files) — the underlying data is the same rankings/consents already pulled at full weekly
fidelity by scrape_2/scrape_3. This script therefore catalogs every dataset and downloads
any resource files that DO appear (so it self-updates if the portal later attaches files).

Outputs:
    raw/OF_PORTAL/<slug>/<file>                  any resource files found (usually none yet)
    processed/of_portal_catalog.csv               (slug, title, updated, n_resources, urls)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_7_of_portal.py
"""
from __future__ import annotations

import json
import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv
    ensure_project_venv(__file__, quiet=True)
except Exception:
    pass
from utils import paths            # noqa: E402
from utils import dashboard as dh  # noqa: E402

import requests  # noqa: E402
import pandas as pd  # noqa: E402

BASE = "https://dados.openfinancebrasil.org.br"
H = {"user-agent": "Mozilla/5.0 (Open_Finance_Debt research scraper)"}
FILE_RX = re.compile(r'https?://[^"\\ ]+\.(?:csv|xlsx|xls|zip|json|parquet)', re.I)
TITLE_RX = re.compile(r'"(?:text-bold|text-2xl[^"]*)","children":"([^"]{4,80})"')
log = logging.getLogger("of_portal")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "of_portal.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _get_flight(route: str) -> str:
    r = requests.get(BASE + route, headers=H, timeout=60)
    r.raise_for_status()
    return dh.rsc_flight(r.text)


def main() -> None:
    _setup_logging()
    listing = _get_flight("/conjuntos-de-dados")
    slugs = sorted(set(re.findall(r'/conjuntos-de-dados/([a-z0-9][a-z0-9-]+)', listing)))
    log.info("portal datasets: %d (%s)", len(slugs), ", ".join(slugs))

    out_root = paths.RAW / "OF_PORTAL"
    out_root.mkdir(parents=True, exist_ok=True)
    catalog = []
    for slug in slugs:
        try:
            flight = _get_flight(f"/conjuntos-de-dados/{slug}")
        except Exception as exc:
            log.warning("[%s] fetch failed: %s", slug, exc); continue
        title_m = TITLE_RX.search(flight)
        upd_m = re.search(r'(\d{2}/\d{2}/\d{4})', flight)
        files = sorted(set(FILE_RX.findall(flight)))
        empty = "Nenhum recurso encontrado" in flight
        saved = []
        for url in files:
            try:
                ds_dir = out_root / slug; ds_dir.mkdir(parents=True, exist_ok=True)
                dest = ds_dir / Path(url.split("?")[0]).name
                dest.write_bytes(requests.get(url, headers=H, timeout=180).content)
                saved.append(str(dest.relative_to(paths.DATA_ROOT)))
            except Exception as exc:
                log.warning("  [%s] download failed (%s): %s", slug, url, exc)
        catalog.append({"slug": slug, "title": title_m.group(1) if title_m else None,
                        "updated": upd_m.group(1) if upd_m else None,
                        "n_resources": len(files), "no_resources_flag": empty,
                        "resource_urls": "; ".join(files), "saved": "; ".join(saved)})
        log.info("[%s] title=%r resources=%d empty=%s", slug, title_m.group(1) if title_m else None, len(files), empty)

    df = pd.DataFrame(catalog)
    if not df.empty:
        df.to_csv(paths.PROCESSED / "of_portal_catalog.csv", index=False, encoding="utf-8")
        (out_root / "_catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    n_files = int(df["n_resources"].sum()) if not df.empty else 0
    log.info("wrote of_portal_catalog (%d datasets, %d resource files)", len(df), n_files)
    if n_files == 0:
        log.info("NOTE: portal datasets currently expose no files; their data == dashboard rankings/consents (scrape_2/3).")
    log.info("Done.")


if __name__ == "__main__":
    main()
