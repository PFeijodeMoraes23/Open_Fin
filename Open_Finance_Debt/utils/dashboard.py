"""utils/dashboard.py — shared HTTP client for the Open Finance Brasil dashboard.

Author: Pedro Feijo de Moraes

Centralises the endpoints discovered in Phase A (see DISCOVERY.md) so every
scrape_* script in this subproject talks to the dashboard the same way. All data
is public / no-auth; we only ever issue read requests.

Endpoints
---------
* POST /api/api-requests        {axis, dates[], phase, role?}   (evolution/status/rankings)
* POST /api/consents            {dates[], role}                 (active consents)
* POST /api/unique-consents     {dates[], role}                 (unique consents)
* Server Action <route>         [{phase, api|role, correlations, dates[$D…]}]  (funnels, RSC reply)
* GET  <page>                   server-rendered RSC flight (monitoring snapshot)

`dates` for the JSON endpoints is an explicit list of weekly Fridays as
``YYYY-MM-DDT00:00:00.000Z``; for Server Actions the same dates must carry the RSC
``$D`` Date marker. Passing every Friday from DATA_START to today returns full
history in one request.
"""
from __future__ import annotations

import datetime as dt
import re

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

BASE_URL = "https://dashboard.openfinancebrasil.org.br"
DATA_START = dt.date(2022, 1, 1)        # safely before the earliest phase (2023-01-06)
MAX_DATES_PER_REQUEST = 250             # server rejects very large dates[] payloads

HEADERS = {
    "content-type": "application/json",
    "accept": "application/json",
    "origin": BASE_URL,
    "referer": f"{BASE_URL}/",
    "user-agent": "Mozilla/5.0 (Open_Finance_Debt research scraper)",
}
PHASES = ["open-data", "transactional-data", "payment-initiation"]


def weekly_fridays(d0: dt.date | None = None, d1: dt.date | None = None) -> list[str]:
    """Every Friday in [d0, d1] as 'YYYY-MM-DDT00:00:00.000Z' (the dashboard cadence)."""
    d0 = d0 or DATA_START
    d1 = d1 or dt.date.today()
    out, d = [], d0
    while d.weekday() != 4:              # 4 = Friday
        d += dt.timedelta(days=1)
    while d <= d1:
        out.append(d.strftime("%Y-%m-%dT00:00:00.000Z"))
        d += dt.timedelta(days=7)
    return out


def to_date(s):
    try:
        import pandas as pd
        return pd.to_datetime(s, utc=True).date()
    except Exception:
        return None


@retry(stop=stop_after_attempt(4),
       wait=wait_exponential(multiplier=1, min=2, max=20),
       retry=retry_if_exception_type((requests.RequestException, ValueError)))
def post_json(path: str, payload: dict) -> list | dict:
    """POST a JSON body to a dashboard API route and return parsed JSON."""
    r = requests.post(BASE_URL + path, json=payload, headers=HEADERS, timeout=90)
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("application/json"):
        raise ValueError(f"non-JSON response for {path} (status {r.status_code})")
    return r.json()


def fetch_chunked(path: str, base_payload: dict, dates: list[str], merge_key: str = "_id") -> list[dict]:
    """POST `path` over `dates` in chunks (server caps payload size) and merge rows.

    Totals/counts are summed across chunks per `merge_key`; for per-date series each
    key is unique so the merge is a plain concatenation.
    """
    merged: dict = {}
    for i in range(0, len(dates), MAX_DATES_PER_REQUEST):
        payload = dict(base_payload)
        payload["dates"] = dates[i:i + MAX_DATES_PER_REQUEST]
        rows = post_json(path, payload)
        for row in rows:
            key = row.get(merge_key)
            if key in merged and isinstance(row.get("total"), (int, float)) and isinstance(merged[key].get("total"), (int, float)):
                merged[key]["total"] += row["total"]
            else:
                merged[key] = dict(row)
    return list(merged.values())


def metrics(axis: str, phase: str, dates: list[str], role: str | None = None) -> list[dict]:
    """POST /api/api-requests for evolution (axis=date), status, or rankings (axis=api/organisation)."""
    base = {"axis": axis, "phase": phase}
    if role:
        base["role"] = role
    return fetch_chunked("/api/api-requests", base, dates, merge_key="_id")


# --------------------------------------------------------------------------- #
# Server Actions (funnels) — RSC request/response
# --------------------------------------------------------------------------- #
@retry(stop=stop_after_attempt(4),
       wait=wait_exponential(multiplier=1, min=2, max=20),
       retry=retry_if_exception_type(requests.RequestException))
def post_action(action_route: str, next_action_hash: str, body) -> str:
    """POST a Next.js Server Action; returns the raw RSC (text/x-component) body."""
    import json
    headers = {
        "next-action": next_action_hash,
        "content-type": "text/plain;charset=UTF-8",
        "accept": "text/x-component",
        "origin": BASE_URL,
        "referer": BASE_URL + action_route,
        "user-agent": HEADERS["user-agent"],
    }
    r = requests.post(BASE_URL + action_route, data=json.dumps(body), headers=headers, timeout=90)
    r.raise_for_status()
    return r.text


_RATE_RX = re.compile(r'"date":"\$D([0-9T:.\-Z]+)","rate":([0-9.eE+\-]+)')


def parse_rsc_rates(text: str) -> list[dict]:
    """Extract [{date, rate}] pairs from a funnel Server Action's RSC response."""
    return [{"date": m.group(1), "rate": float(m.group(2))} for m in _RATE_RX.finditer(text)]


def dates_as_rsc(dates: list[str]) -> list[str]:
    """Prefix each ISO date with the RSC '$D' Date marker (Server Actions require it)."""
    return ["$D" + d for d in dates]


# --------------------------------------------------------------------------- #
# RSC flight extraction (monitoring snapshot, server-rendered pages)
# --------------------------------------------------------------------------- #
def fetch_html(route: str) -> str:
    r = requests.get(BASE_URL + route, headers={"user-agent": HEADERS["user-agent"]}, timeout=60)
    r.raise_for_status()
    return r.text


def rsc_flight(html: str) -> str:
    """Concatenate + unescape the self.__next_f.push([1,"…"]) RSC flight chunks."""
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)', html)
    return "".join(chunks).encode("utf-8", "replace").decode("unicode_escape", "replace")
