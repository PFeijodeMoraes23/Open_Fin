"""scrape_8_of_products.py — Open Finance Brasil per-institution open-data products.

Author: Pedro Feijo de Moraes

Pulls the public (Phase-1, no-auth) per-institution open-data product APIs that the
existing fee scraper does NOT cover: CREDIT (loans, financings, invoice-financings,
credit-cards, overdraft), INVESTMENTS, and CHANNELS. Institutions and their exact
endpoint URLs come straight from the participants directory (see DATA_SOURCES.md).

    directory: https://data.directory.openbankingbrasil.org.br/participants
      participant -> AuthorisationServers[] -> ApiResources[] (ApiFamilyType, ApiVersion)
                  -> ApiDiscoveryEndpoints[] (ApiEndpoint = full URL to hit)
    each endpoint: GET <ApiEndpoint>?page=N&page-size=1000
                   -> {"data":[...], "meta":{totalRecords,totalPages}, "links":{next}}

Scale: investments (esp. funds) and channels (branches) can be very large, so the
default group is CREDIT (debt focus); enable others with flags. Raw JSON is archived
per (family, institution); a coverage index is written.

Outputs:
    raw/OF_PRODUCTS/<family>/<org>.json
    processed/of_products_index.csv      (org, cnpj, group, family, version, endpoint, records, pages)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_8_of_products.py                    # credit only
    python Open_Finance_Debt/scrape_8_of_products.py --investments --channels
    python Open_Finance_Debt/scrape_8_of_products.py --all --limit 5    # quick test, 5 institutions
"""
from __future__ import annotations

import argparse
import asyncio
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
from utils import paths  # noqa: E402

import requests   # noqa: E402
import aiohttp     # noqa: E402
import pandas as pd  # noqa: E402

DIRECTORY = "https://data.directory.openbankingbrasil.org.br/participants"
UA = "Mozilla/5.0 (Open_Finance_Debt research scraper)"
GROUPS = {
    "credit": ("opendata-loans", "opendata-financings", "opendata-invoicefinancings",
               "opendata-creditcards", "opendata-unarranged"),
    "investments": ("opendata-investments",),
    "channels": ("channels",),
}
PAGE_SIZE = 1000
CONCURRENCY = 12
log = logging.getLogger("of_products")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "of_products.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s or "").strip("_")[:80] or "org"


def group_of(family: str) -> str | None:
    for g, prefixes in GROUPS.items():
        if any(family.startswith(p) for p in prefixes):
            return g
    return None


def enumerate_endpoints(selected: set[str], limit: int | None) -> list[dict]:
    """Read the directory and return one task per (institution, family, endpoint)."""
    parts = requests.get(DIRECTORY, headers={"user-agent": UA, "accept": "application/json"}, timeout=120).json()
    tasks, seen = [], set()
    for p in parts:
        org = p.get("OrganisationName") or p.get("LegalEntityName") or "?"
        cnpj = p.get("RegistrationNumber") or p.get("RegistrationId") or ""
        for a in p.get("AuthorisationServers", []) or []:
            for res in a.get("ApiResources", []) or []:
                fam = res.get("ApiFamilyType", "") or ""
                g = group_of(fam)
                if not g or g not in selected:
                    continue
                for ep in res.get("ApiDiscoveryEndpoints", []) or []:
                    url = ep.get("ApiEndpoint")
                    if not url or url in seen:
                        continue
                    seen.add(url)
                    tasks.append({"org": org, "cnpj": cnpj, "group": g, "family": fam,
                                  "version": res.get("ApiVersion"), "url": url})
    if limit:
        keep_orgs = []
        for t in tasks:
            if t["org"] not in keep_orgs:
                keep_orgs.append(t["org"])
            if len(keep_orgs) > limit:
                break
        tasks = [t for t in tasks if t["org"] in keep_orgs[:limit]]
    return tasks


async def fetch_endpoint(session: aiohttp.ClientSession, task: dict, max_pages: int) -> dict:
    """Paginate one endpoint, collect all data[] items."""
    items, page, pages = [], 1, 0
    base = task["url"]
    while page <= max_pages:
        sep = "&" if "?" in base else "?"
        url = f"{base}{sep}page={page}&page-size={PAGE_SIZE}"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=90)) as r:
                if r.status != 200:
                    break
                j = await r.json(content_type=None)
        except Exception:
            break
        data = j.get("data") if isinstance(j, dict) else None
        if data is None:
            break
        items.extend(data if isinstance(data, list) else [data])
        pages += 1
        meta = (j.get("meta") or {}) if isinstance(j, dict) else {}
        total_pages = meta.get("totalPages")
        nxt = ((j.get("links") or {}).get("next")) if isinstance(j, dict) else None
        if total_pages and page >= total_pages:
            break
        if not nxt and not total_pages:
            break
        page += 1
    return {**task, "records": len(items), "pages": pages, "items": items}


async def run(tasks: list[dict], max_pages: int) -> list[dict]:
    sem = asyncio.Semaphore(CONCURRENCY)
    out_root = paths.RAW / "OF_PRODUCTS"
    results = []

    async def worker(t):
        async with sem:
            res = await fetch_endpoint(session, t, max_pages)
            if res["records"]:
                fam_dir = out_root / _safe(res["family"]); fam_dir.mkdir(parents=True, exist_ok=True)
                (fam_dir / f"{_safe(res['org'])}.json").write_text(
                    json.dumps(res["items"], ensure_ascii=False), encoding="utf-8")
            log.info("[%s] %s -> %d records (%d pages)", res["family"], res["org"][:30], res["records"], res["pages"])
            res.pop("items", None)
            results.append(res)

    conn = aiohttp.TCPConnector(limit=CONCURRENCY, ssl=False)
    async with aiohttp.ClientSession(connector=conn, headers={"user-agent": UA, "accept": "application/json"}) as session:
        await asyncio.gather(*(worker(t) for t in tasks))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Pull OF per-institution open-data products.")
    ap.add_argument("--credit", action="store_true", help="include credit families (default if no group flag)")
    ap.add_argument("--investments", action="store_true")
    ap.add_argument("--channels", action="store_true")
    ap.add_argument("--all", action="store_true", help="all groups")
    ap.add_argument("--limit", type=int, default=None, help="cap number of institutions (testing)")
    ap.add_argument("--max-pages", type=int, default=100, help="max pages per endpoint")
    args = ap.parse_args()

    _setup_logging()
    selected = set(GROUPS) if args.all else {g for g in ("credit", "investments", "channels")
                                            if getattr(args, g)}
    if not selected:
        selected = {"credit"}
    log.info("OF products pull: groups=%s limit=%s", sorted(selected), args.limit)

    tasks = enumerate_endpoints(selected, args.limit)
    log.info("enumerated %d (institution x family) endpoints", len(tasks))
    results = asyncio.run(run(tasks, args.max_pages))

    df = pd.DataFrame([{k: r[k] for k in ("org", "cnpj", "group", "family", "version", "url", "records", "pages")}
                       for r in results])
    if not df.empty:
        df = df.sort_values(["group", "family", "org"]).reset_index(drop=True)
        df.to_csv(paths.PROCESSED / "of_products_index.csv", index=False, encoding="utf-8")
        tot = int(df["records"].sum())
        log.info("wrote of_products_index (%d endpoints, %d total product records across %d institutions)",
                 len(df), tot, df["org"].nunique())
    log.info("Done.")


if __name__ == "__main__":
    main()
