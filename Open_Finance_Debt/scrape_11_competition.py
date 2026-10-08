"""scrape_11_competition.py — institution×week and API×week panels for competition analysis.

Author: Pedro Feijo de Moraes

DEPRECATED (2026-08) — superseded by scrape_20_of_institution_panel.py.
This script reads the axis=organisation ranking, which the server caps at 20 rows
per request; Phase C (DISCOVERY.md) showed the `transmitters`/`receivers` filters
return each institution's series individually, so the full roster is now pulled
directly and writes the same of_org_week.csv / of_api_week.csv. Kept for
provenance only; it is no longer in the run order and re-running it would
OVERWRITE the untruncated panels with truncated data.

The dashboard's ranking endpoint returns per-institution (and per-API) call volumes for a
single week when given one date. Looping over every weekly Friday builds the time-series
needed for concentration / market-share / competition metrics (panel_3_competition.py).

    POST /api/api-requests {axis:"organisation", dates:[<week>], phase, role}  -> top institutions that week
    POST /api/api-requests {axis:"api",          dates:[<week>], phase}        -> per-API that week

NOTE: the ranking returns the TOP ~20 per week (the long tail is truncated upstream).

Outputs:
    processed/of_org_week.csv      date, phase, role, org_id, organisation, total
    processed/of_api_week.csv      date, phase, api_id, api_name, total

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_11_competition.py
"""
from __future__ import annotations

import asyncio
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
from utils import paths            # noqa: E402
from utils import dashboard as dh  # noqa: E402

import aiohttp     # noqa: E402
import pandas as pd  # noqa: E402

ENDPOINT = dh.ENDPOINT if hasattr(dh, "ENDPOINT") else f"{dh.BASE_URL}/api/api-requests"
PHASES = ["open-data", "transactional-data", "payment-initiation"]
ROLES = ["server", "client"]
CONCURRENCY = 16
log = logging.getLogger("competition")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "competition.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


async def _post(session, sem, payload):
    async with sem:
        try:
            async with session.post(ENDPOINT, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as r:
                if r.status != 200:
                    return None
                return await r.json(content_type=None)
        except Exception:
            return None


async def run(weeks: list[str]):
    sem = asyncio.Semaphore(CONCURRENCY)
    org_rows, api_rows = [], []
    headers = {"content-type": "application/json", "accept": "application/json",
               "origin": dh.BASE_URL, "referer": dh.BASE_URL + "/", "user-agent": dh.HEADERS["user-agent"]}
    conn = aiohttp.TCPConnector(limit=CONCURRENCY, ssl=False)
    async with aiohttp.ClientSession(connector=conn, headers=headers) as session:
        # institution × week (transmitters=server, receivers=client)
        org_tasks = [(ph, role, wk) for ph in PHASES for role in ROLES for wk in weeks]
        api_tasks = [(ph, wk) for ph in PHASES for wk in weeks]
        log.info("org tasks=%d, api tasks=%d (weeks=%d)", len(org_tasks), len(api_tasks), len(weeks))

        async def org_one(ph, role, wk):
            j = await _post(session, sem, {"axis": "organisation", "dates": [wk], "phase": ph, "role": role})
            if isinstance(j, list):
                for o in j:
                    if o.get("_id") is None:
                        continue
                    org_rows.append({"date": wk[:10], "phase": ph, "role": role,
                                     "org_id": o.get("_id"), "organisation": o.get("organisation"),
                                     "total": o.get("total")})

        async def api_one(ph, wk):
            j = await _post(session, sem, {"axis": "api", "dates": [wk], "phase": ph})
            if isinstance(j, list):
                for a in j:
                    if a.get("_id") is None:
                        continue
                    api_rows.append({"date": wk[:10], "phase": ph, "api_id": a.get("_id"),
                                     "api_name": a.get("name") or a.get("api"), "total": a.get("total")})

        await asyncio.gather(*(org_one(*t) for t in org_tasks))
        log.info("org rows: %d", len(org_rows))
        await asyncio.gather(*(api_one(*t) for t in api_tasks))
        log.info("api rows: %d", len(api_rows))
    return org_rows, api_rows


def main() -> None:
    _setup_logging()
    log.warning("DEPRECATED: scrape_11 writes TOP-20-TRUNCATED of_org_week/of_api_week and would "
                "overwrite the full-roster panels from scrape_20_of_institution_panel.py. "
                "Use scrape_20 instead; continuing only because it was invoked explicitly.")
    weeks = dh.weekly_fridays()
    log.info("competition pull: %d weekly dates (%s..%s)", len(weeks), weeks[0][:10], weeks[-1][:10])
    org_rows, api_rows = asyncio.run(run(weeks))

    org = pd.DataFrame(org_rows).sort_values(["phase", "role", "date", "total"], ascending=[True, True, True, False])
    api = pd.DataFrame(api_rows).sort_values(["phase", "date", "total"], ascending=[True, True, False])
    org.to_csv(paths.PROCESSED / "of_org_week.csv", index=False, encoding="utf-8")
    api.to_csv(paths.PROCESSED / "of_api_week.csv", index=False, encoding="utf-8")
    try:
        org.to_parquet(paths.PROCESSED / "of_org_week.parquet", index=False)
        api.to_parquet(paths.PROCESSED / "of_api_week.parquet", index=False)
    except Exception:
        pass
    log.info("wrote of_org_week (%d rows, %d orgs) + of_api_week (%d rows)",
             len(org), org["organisation"].nunique() if len(org) else 0, len(api))
    log.info("Done.")


if __name__ == "__main__":
    main()
