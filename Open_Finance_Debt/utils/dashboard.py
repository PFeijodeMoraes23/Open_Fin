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
import json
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


# --------------------------------------------------------------------------- #
# Phase C — the FULL /api/api-requests schema (verified live 2026-08-05; see
# DISCOVERY.md §Phase C). The server validates with Zod; rejections come back
# as HTTP 500 with an {"errors":[…]} dict body (not 400).
# --------------------------------------------------------------------------- #
AXES = ("api", "date", "endpoint", "status", "organisation")
COLLECTION_API_REQUESTS = "api_requests_weekly"
_UUID_RX = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F-]{20,30}")


class FatalPayloadError(RuntimeError):
    """The server's Zod validator rejected the body — a payload bug. Never retry."""


def api_requests_payload(axis: str, phase: str, *, dates: list[str] | None = None,
                         role: str | None = None, apis: list[str] | None = None,
                         endpoints: list[int] | None = None,
                         transmitters: list[str] | None = None,
                         receivers: list[str] | None = None,
                         status: int | None = None) -> dict:
    """Canonical /api/api-requests body — the single choke-point for the true schema.

    axis=date returns one row per date in `dates`; axis=api/endpoint/organisation
    AGGREGATE over the passed dates; axis=organisation is hard-capped at 20 rows
    server-side. `status` is a SCALAR literal 200|500 (an array is rejected).
    `role` is optional and irrelevant on bilateral (transmitters+receivers) calls.
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    if status is not None and status not in (200, 500):
        raise ValueError(f"status must be a scalar 200 or 500, got {status!r}")
    if endpoints is not None and not all(isinstance(e, int) for e in endpoints):
        raise ValueError("endpoints must be a list of NUMERIC ids")
    if role is not None and role not in ("client", "server"):
        raise ValueError(f"role must be 'client' or 'server', got {role!r}")
    payload: dict = {"axis": axis, "phase": phase}
    for key, val in (("dates", dates), ("role", role), ("apis", apis),
                     ("endpoints", endpoints), ("transmitters", transmitters),
                     ("receivers", receivers), ("status", status)):
        if val is not None:
            payload[key] = val
    return payload


def list_apis(phase: str) -> list[dict]:
    """POST /api/apis — rows {_id, value, label, name} (api ids for the phase)."""
    return post_json("/api/apis", {"phase": phase})


def list_endpoints(phase: str, apis: list[str] | None = None) -> list[dict]:
    """POST /api/endpoints — rows {_id, value, label, group} (numeric endpoint ids).

    `group` is the API family display name (e.g. 'Empréstimos'). When `apis` is
    omitted, the full catalog for the phase is enumerated via list_apis().
    """
    if apis is None:
        apis = [a["_id"] for a in list_apis(phase)]
    return post_json("/api/endpoints", {"phase": phase, "apis": apis})


def list_organisations(phase: str, role: str,
                       collection: str = COLLECTION_API_REQUESTS) -> list[dict]:
    """POST /api/organisations — normalized to [{org_id, organisation}].

    Rows arrive as {value, label}; org_id falls back to `_id` defensively and a
    non-UUID id fails loudly (the metrics filters take these UUIDs verbatim).
    An empty roster is valid data (open-data has 0 clients).
    """
    rows = post_json("/api/organisations", {"role": role, "phase": phase, "collection": collection})
    out = []
    for r in rows:
        oid = str(r.get("value") or r.get("_id") or "")
        name = str(r.get("label") or r.get("organisation") or r.get("name") or "")
        if not _UUID_RX.fullmatch(oid):
            raise ValueError(f"organisation row without a UUID id ({phase}/{role}): {r!r}")
        out.append({"org_id": oid, "organisation": name})
    return out


def chunk_dates(dates: list[str]) -> list[list[str]]:
    """Split a date grid into server-acceptable chunks (MAX_DATES_PER_REQUEST)."""
    return [dates[i:i + MAX_DATES_PER_REQUEST] for i in range(0, len(dates), MAX_DATES_PER_REQUEST)]


# --------------------------------------------------------------------------- #
# Async client (bulk pulls: scrape_20/21/22)
# --------------------------------------------------------------------------- #
def make_async_session(concurrency: int = 12):
    """House-style aiohttp session: capped connector, dashboard headers."""
    import aiohttp
    conn = aiohttp.TCPConnector(limit=concurrency, ssl=False)
    return aiohttp.ClientSession(connector=conn, headers=HEADERS,
                                 timeout=aiohttp.ClientTimeout(total=90))


def _fatal_body(data) -> bool:
    """True when a JSON response is a Zod rejection dict rather than data rows."""
    return isinstance(data, dict) and "errors" in data


async def apost_json(session, sem, path: str, payload: dict, *,
                     max_attempts: int = 5, backoff: float = 1.5):
    """Async POST with jitter + exponential backoff. Raises — never a silent None.

    FatalPayloadError on a Zod rejection (HTTP 4xx or an {"errors":…} dict body,
    which the server ships with status 500); RuntimeError after exhausting
    retries on transient failures. Honors Retry-After on 429.
    """
    import asyncio
    import random

    import aiohttp
    last: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        delay = 0.0
        try:
            async with sem:
                await asyncio.sleep(random.uniform(0.0, 0.15))       # politeness jitter
                async with session.post(BASE_URL + path, json=payload) as r:
                    if r.status in (400, 422):
                        raise FatalPayloadError(f"{path} HTTP {r.status}: {(await r.text())[:400]}")
                    if r.status == 429:
                        delay = max(float(r.headers.get("retry-after") or 0), backoff ** attempt)
                        last = RuntimeError(f"{path} HTTP 429")
                    elif r.status != 200:
                        body = await r.text()
                        try:
                            data = json.loads(body)
                        except Exception:
                            data = None
                        if _fatal_body(data):                        # Zod ships errors as HTTP 500
                            raise FatalPayloadError(f"{path} Zod rejection: {body[:400]}")
                        last = RuntimeError(f"{path} HTTP {r.status}")
                        delay = backoff ** attempt
                    else:
                        data = await r.json(content_type=None)
                        if _fatal_body(data):
                            raise FatalPayloadError(f"{path} Zod rejection: {str(data)[:400]}")
                        return data
        except FatalPayloadError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            last = exc
            delay = backoff ** attempt
        await asyncio.sleep(delay + random.uniform(0.0, 0.5))        # outside the semaphore
    raise RuntimeError(f"apost_json exhausted {max_attempts} attempts for {path}: {last}")


async def afetch_chunked(session, sem, base_payload: dict, dates: list[str],
                         merge_key: str = "_id") -> list[dict]:
    """Async twin of fetch_chunked(): chunk `dates`, POST each, merge per key.

    Totals are counts, so aggregate axes (api/endpoint/organisation) SUM per key
    across chunks; for axis=date each key is unique so the merge concatenates.
    Callers never see the 250-Friday rollover (~Oct 2026).
    """
    merged: dict = {}
    for chunk in chunk_dates(dates):
        payload = dict(base_payload)
        payload["dates"] = chunk
        rows = await apost_json(session, sem, "/api/api-requests", payload)
        if not isinstance(rows, list):
            raise FatalPayloadError(f"unexpected non-list response: {str(rows)[:300]}")
        for row in rows:
            key = row.get(merge_key)
            if key in merged and isinstance(row.get("total"), (int, float)) \
                    and isinstance(merged[key].get("total"), (int, float)):
                merged[key]["total"] += row["total"]
            else:
                merged[key] = dict(row)
    return list(merged.values())
