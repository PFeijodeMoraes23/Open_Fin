"""scrape_2_pull_dashboard.py — Phase B: bulk-pull the Open Finance Brasil dashboard.

Author: Pedro Feijo de Moraes

Pulls the full history of the "Chamada de APIs" (API requests) dashboard family —
browser-free — by replaying the metrics endpoint discovered in Phase A
(see DISCOVERY.md):

    POST https://dashboard.openfinancebrasil.org.br/api/api-requests
    body: {"axis": <axis>, "dates": [<weekly Friday ISO timestamps>],
           "phase": <phase>, "role"?: <role>}

`dates` is an explicit list of weekly timestamps (Fridays @ 00:00:00.000Z); the
response returns the points that exist among them. We therefore pass every Friday
from DATA_START to today to retrieve all history in one request per (phase, section).

Sections covered (axis):
    api-requests/evolution   axis=date          -> {_id, total, date}     (weekly series)
    ranking/apis             axis=api           -> {_id, total, api, name}
    ranking/transmitters     axis=organisation  role=server -> {_id, total, organisation}
    ranking/receivers        axis=organisation  role=client -> {_id, total, organisation}

phases: open-data | transactional-data | payment-initiation

Outputs:
    raw/<phase>/<section>.json                      archived raw responses (gitignored)
    processed/api_requests_evolution_panel.csv/.parquet
    processed/api_requests_ranking_apis.csv/.parquet
    processed/api_requests_ranking_organisations.csv/.parquet

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_2_pull_dashboard.py
    python Open_Finance_Debt/scrape_2_pull_dashboard.py --phases open-data
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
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
from utils import dashboard as dh  # noqa: E402

import requests  # noqa: E402
import pandas as pd  # noqa: E402
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type  # noqa: E402

BASE_URL = "https://dashboard.openfinancebrasil.org.br"
ENDPOINT = f"{BASE_URL}/api/api-requests"
HEADERS = {
    "content-type": "application/json",
    "accept": "application/json",
    "origin": BASE_URL,
    "referer": f"{BASE_URL}/open-data/api-requests/evolution",
    "user-agent": "Mozilla/5.0 (Open_Finance_Debt research scraper)",
}

PHASES = ["open-data", "transactional-data", "payment-initiation"]
# (section_label, axis, role)
RANKINGS = [
    ("apis", "api", None),
    ("transmitters", "organisation", "server"),
    ("receivers", "organisation", "client"),
]

DATA_START = dt.date(2022, 1, 1)   # safely before the earliest phase (transactional 2023-01-06)
# Server latency is SUPER-LINEAR in len(dates): the full 239-Friday grid in one request
# takes ~12 s for axis=date and long enough for axis=status to blow the 90 s timeout
# (observed 2026-08-06). Chunking at 60 is ~7x faster overall — see the measurement table
# in utils/dashboard.py, which owns this constant.
MAX_DATES_PER_REQUEST = dh.MAX_DATES_PER_REQUEST

log = logging.getLogger("pull")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "pull.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def weekly_fridays(d0: dt.date, d1: dt.date) -> list[str]:
    """Every Friday in [d0, d1] as 'YYYY-MM-DDT00:00:00.000Z' (the dashboard cadence)."""
    out, d = [], d0
    while d.weekday() != 4:           # 4 = Friday
        d += dt.timedelta(days=1)
    while d <= d1:
        out.append(d.strftime("%Y-%m-%dT00:00:00.000Z"))
        d += dt.timedelta(days=7)
    return out


@retry(stop=stop_after_attempt(4),
       wait=wait_exponential(multiplier=1, min=2, max=20),
       retry=retry_if_exception_type((requests.RequestException, ValueError)))
def _post(payload: dict) -> list[dict]:
    r = requests.post(ENDPOINT, json=payload, headers=HEADERS, timeout=90)
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("application/json"):
        raise ValueError(f"non-JSON response (status {r.status_code}, len {len(r.content)})")
    return r.json()


def fetch(axis: str, phase: str, dates: list[str], role: str | None = None) -> list[dict]:
    """Fetch one (axis, phase[, role]) over `dates`, chunking + merging by _id if needed.

    Totals are counts, so chunked sub-period results are summed per entity; for axis=date
    each date is unique so the merge is just a concatenation.
    """
    merged: dict = {}
    for i in range(0, len(dates), MAX_DATES_PER_REQUEST):
        chunk = dates[i:i + MAX_DATES_PER_REQUEST]
        payload = {"axis": axis, "dates": chunk, "phase": phase}
        if role:
            payload["role"] = role
        rows = _post(payload)
        for row in rows:
            key = row.get("_id")
            if key in merged and isinstance(row.get("total"), (int, float)):
                merged[key]["total"] += row["total"]   # sum counts across chunks
            else:
                merged[key] = dict(row)
    return list(merged.values())


def _archive(phase: str, section: str, rows: list[dict]) -> None:
    out_dir = paths.RAW / phase
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{section}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _to_date(s):
    try:
        return pd.to_datetime(s, utc=True).date()
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Bulk-pull the Open Finance Brasil dashboard (api-requests family).")
    ap.add_argument("--phases", nargs="*", default=PHASES, help="Subset of phases to pull.")
    ap.add_argument("--start", default=DATA_START.isoformat(), help="Earliest date to probe (YYYY-MM-DD).")
    args = ap.parse_args()

    _setup_logging()
    today = dt.date.today()
    dates = weekly_fridays(dt.date.fromisoformat(args.start), today)
    log.info("Pulling phases=%s  weekly candidates=%d (%s .. %s)",
             args.phases, len(dates), dates[0][:10], dates[-1][:10])

    evo_rows, status_rows, apis_rows, org_rows = [], [], [], []

    for phase in args.phases:
        # --- evolution (axis=date) ---
        data = fetch("date", phase, dates)
        _archive(phase, "api-requests-evolution", data)
        for d in data:
            evo_rows.append({"phase": phase, "date": _to_date(d.get("date") or d.get("_id")), "total": d.get("total")})
        log.info("[%s] evolution: %d weekly points", phase, len(data))

        # --- success/failure by HTTP status (axis=status) ---
        sdata = fetch("status", phase, dates)
        _archive(phase, "api-requests-status", sdata)
        n_status = 0
        for d in sdata:
            date = _to_date(d.get("date") or d.get("_id"))
            for s in (d.get("status") or []):
                status_rows.append({"phase": phase, "date": date,
                                    "status_code": s.get("code"), "count": s.get("count")})
                n_status += 1
        log.info("[%s] status: %d weekly points (%d status rows)", phase, len(sdata), n_status)

        # --- rankings (axis=api / organisation) ---
        for label, axis, role in RANKINGS:
            rows = fetch(axis, phase, dates, role=role)
            _archive(phase, f"ranking-{label}", rows)
            kept = 0
            for r in rows:
                if r.get("_id") is None:
                    continue
                if axis == "api":
                    apis_rows.append({"phase": phase, "api_id": r.get("_id"),
                                      "api_name": r.get("name") or r.get("api"), "total": r.get("total")})
                else:
                    org_rows.append({"phase": phase, "role": role, "ranking": label,
                                     "org_id": r.get("_id"), "organisation": r.get("organisation"),
                                     "total": r.get("total")})
                kept += 1
            log.info("[%s] ranking/%s: %d entities", phase, label, kept)

    # --- write tidy panels ---
    def _write(df: pd.DataFrame, name: str, sort_cols: list[str]) -> None:
        if df.empty:
            log.warning("panel %s is empty; skipping", name)
            return
        df = df.sort_values(sort_cols).reset_index(drop=True)
        csv_path = paths.PROCESSED / f"{name}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        try:
            df.to_parquet(paths.PROCESSED / f"{name}.parquet", index=False)
        except Exception as exc:
            log.warning("parquet write failed for %s: %s", name, exc)
        log.info("wrote %s  (%d rows) -> %s", name, len(df), csv_path)

    _write(pd.DataFrame(evo_rows), "api_requests_evolution_panel", ["phase", "date"])
    _write(pd.DataFrame(status_rows), "api_requests_status_panel", ["phase", "date", "status_code"])
    _write(pd.DataFrame(apis_rows), "api_requests_ranking_apis", ["phase", "total"])
    _write(pd.DataFrame(org_rows), "api_requests_ranking_organisations", ["phase", "role", "total"])

    log.info("Done.")


if __name__ == "__main__":
    main()
