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
import threading

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

BASE_URL = "https://dashboard.openfinancebrasil.org.br"
DATA_START = dt.date(2022, 1, 1)        # safely before the earliest phase (2023-01-06)

# Chunk size for dates[]. Server latency is SUPER-LINEAR in the number of dates.
# Measured 2026-08-05 (axis=date, one transmitter, transactional-data):
#
#     dates:    1     25     40     60     80    100    120    239
#     time:  0.30s  0.26s  0.29s  0.41s  0.88s  1.44s  2.23s  11.69s
#
# Chunking small looks like a 7x speedup per entity — BUT the binding constraint is not
# latency, it is the CloudFront WAF in front of the dashboard, whose rate rule counts
# REQUESTS. On 2026-08-06 a run at ~8 req/s (chunk=60, concurrency 12) was blocked with
# HTTP 403 "Request blocked" site-wide for ~4 minutes. Small chunks multiply the request
# count (239 dates -> 4 requests per entity) and are therefore the WRONG trade: they make
# each call cheaper for their servers and much more expensive for their rate limiter.
#
# Default back to one request per entity. Combined with RateLimiter below, total wall
# time is now set by request COUNT / max_rps, so fewer-and-heavier wins outright.
# ...BUT the chunk size cannot be uniform: the aggregate axes do far more server-side work
# per date and time out on a large grid. Measured 2026-08-06 on the full 239-Friday grid:
#     axis=date   -> HTTP 200 in 11.7 s
#     axis=status -> HTTP 504 Gateway Timeout after 30 s   (server gives up)
# So chunk per axis: one request per entity for the cheap axis=date (which is the bulk of
# the work — every per-institution, pair and tensor series), and small chunks for the
# heavy aggregate axes, which are only a few hundred calls in total.
# Server cost scales with the number of DATA-BEARING dates in the request, not the raw
# date count. This bit us on 2026-08-06: an early calibration used Fridays from 2022-01-01,
# almost all of which predate any data and are nearly free to serve, and suggested 100
# dates/request was fine (1.4 s). Once PHASE_DATA_START trimmed the grid to weeks that
# actually contain data, the same 100-date request became a 504.
#
# Controlled test on the real transactional grid (192 data-bearing Fridays, 25 orgs):
#     conc 12, chunk 100 ->  3/25 ok, 22 x HTTP 504
#     conc  4, chunk 100 ->  6/25 ok, 19 x HTTP 504
#     conc  4, chunk  60 -> 25/25 ok,  0 failures
#     conc  2, chunk  60 -> 25/25 ok,  0 failures (and FASTER: 169 s vs 231 s)
# Chunk size is the driver; concurrency is not. 60 is safe for every axis, so there is no
# longer a per-axis split. Do NOT raise this without re-testing on a data-bearing grid.
MAX_DATES_PER_REQUEST = 60
HEAVY_AXIS_MAX_DATES = 60
HEAVY_AXES = ("status", "api", "endpoint", "organisation")

# First week each phase actually has data (DISCOVERY.md), minus a safety margin. Probing
# back to 2022-01-01 added ~50 empty Fridays per entity — enough to push every series
# from 2 chunks to 3, i.e. +50% requests for guaranteed-empty weeks.
PHASE_DATA_START = {"open-data": dt.date(2023, 10, 1),          # data from 2023-11-17
                    "transactional-data": dt.date(2022, 12, 1),  # data from 2023-01-06
                    "payment-initiation": dt.date(2023, 4, 1)}   # data from 2023-05-26


def phase_fridays(phase: str, d1: dt.date | None = None) -> list[str]:
    """Weekly Friday grid trimmed to the phase's own data history."""
    return weekly_fridays(PHASE_DATA_START.get(phase, DATA_START), d1)


def max_dates_for_axis(axis: str) -> int:
    return HEAVY_AXIS_MAX_DATES if axis in HEAVY_AXES else MAX_DATES_PER_REQUEST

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
    """POST a JSON body to a dashboard API route and return parsed JSON.

    A 403 is the CloudFront WAF rate block, not a per-request error: sleep out the
    cooldown rather than letting tenacity retry straight back into it.
    """
    import time
    sync_rate_gate()                     # honour --max-rps / an active WAF cooldown
    r = requests.post(BASE_URL + path, json=payload, headers=HEADERS, timeout=90)
    if r.status_code == 403:
        print(f"WAF BLOCK (HTTP 403) on {path} — sleeping {WAF_COOLDOWN_SECONDS / 60:.0f} min "
              f"before retrying. Lower the request rate.", flush=True)
        time.sleep(WAF_COOLDOWN_SECONDS)
        raise ValueError(f"WAF 403 on {path} (cooled down; retrying)")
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
    for chunk in chunk_dates(dates, base_payload.get("axis", "date")):
        payload = dict(base_payload)
        payload["dates"] = chunk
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
# The Server Action takes the whole date grid in ONE body (there is no axis to
# aggregate over), and the documented payload cap is ~250 dates. Chunk below that
# with a margin; callers merge the per-date rate rows, which are independent
# points, so a chunked pull is equivalent to a single one.
ACTION_MAX_DATES = 220


@retry(stop=stop_after_attempt(4),
       wait=wait_exponential(multiplier=1, min=2, max=20),
       retry=retry_if_exception_type((requests.RequestException, ValueError)))
def post_action(action_route: str, next_action_hash: str, body) -> str:
    """POST a Next.js Server Action; returns the raw RSC (text/x-component) body.

    Three WAF-safety properties, all of which used to be missing here:

    * the process-global request-rate ceiling and 403 cooldown are honoured
      (:func:`sync_rate_gate`) exactly as the async client honours them;
    * a 403 is the CloudFront WAF rate block, not a per-request error. Because
      ``HTTPError`` is a ``RequestException``, ``raise_for_status()`` used to hand
      403s straight back to tenacity, which retried into the block four times in
      ~30 s. It now cools down (:data:`WAF_COOLDOWN_SECONDS`) and halves the rate
      before the retry, like :func:`post_json`;
    * a 4xx that is NOT a rate block is a payload bug, so it raises
      :class:`FatalPayloadError` (never retried) instead of burning four attempts.
    """
    import json
    import time
    headers = {
        "next-action": next_action_hash,
        "content-type": "text/plain;charset=UTF-8",
        "accept": "text/x-component",
        "origin": BASE_URL,
        "referer": BASE_URL + action_route,
        "user-agent": HEADERS["user-agent"],
    }
    sync_rate_gate()
    r = requests.post(BASE_URL + action_route, data=json.dumps(body), headers=headers, timeout=90)
    if r.status_code == 403:
        _note_waf_block()
        time.sleep(WAF_COOLDOWN_SECONDS)
        raise ValueError(f"WAF 403 on {action_route} (cooled down; retrying)")
    if 400 <= r.status_code < 500 and r.status_code != 429:
        raise FatalPayloadError(f"{action_route} HTTP {r.status_code}: {r.text[:400]}")
    r.raise_for_status()
    return r.text


_RATE_RX = re.compile(r'"date":"\$D([0-9T:.\-Z]+)","rate":([0-9.eE+\-]+)')
# One entry per requested correlation: {client, server, clientName, serverName, rates:[…]}.
# The client bundle renders these as "<clientName ?? TODOS> > <serverName ?? TODOS>".
_SERIES_RX = re.compile(r'"client":(null|"[0-9a-fA-F-]+")\s*,\s*"server":(null|"[0-9a-fA-F-]+")')


def parse_rsc_rates(text: str) -> list[dict]:
    """Extract [{date, rate}] pairs from a funnel Server Action's RSC response.

    NOTE: the response carries ONE object per requested ``correlations`` entry,
    each with its own ``rates`` array, and this flattens all of them into a single
    stream. That is correct only for a single-correlation request (the national
    series). For a multi-correlation body use :func:`parse_rsc_series`.
    """
    return [{"date": m.group(1), "rate": float(m.group(2))} for m in _RATE_RX.finditer(text)]


def parse_rsc_series(text: str) -> list[dict]:
    """Split a funnel RSC response into its per-correlation series.

    Returns ``[{client, server, rates:[{date, rate}]}]`` — one entry per
    ``correlations`` slot in the request, in response order. Falls back to a
    single unlabelled series when the response carries no correlation markers.
    """
    marks = [(m.start(), m.group(1), m.group(2)) for m in _SERIES_RX.finditer(text)]
    if not marks:
        return [{"client": None, "server": None, "rates": parse_rsc_rates(text)}]
    out = []
    for i, (pos, client, server) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        out.append({"client": None if client == "null" else client.strip('"'),
                    "server": None if server == "null" else server.strip('"'),
                    "rates": parse_rsc_rates(text[pos:end])})
    return out


def dates_as_rsc(dates: list[str]) -> list[str]:
    """Prefix each ISO date with the RSC '$D' Date marker (Server Actions require it)."""
    return ["$D" + d for d in dates]


# --------------------------------------------------------------------------- #
# RSC flight extraction (monitoring snapshot, server-rendered pages)
# --------------------------------------------------------------------------- #
def fetch_html(route: str) -> str:
    """GET a page (or a static asset) as text, honouring the sync rate gate."""
    sync_rate_gate()
    r = requests.get(BASE_URL + route, headers={"user-agent": HEADERS["user-agent"]}, timeout=60)
    if r.status_code == 403:
        _note_waf_block()
        raise ValueError(f"WAF 403 on GET {route}")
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

# The server caps AGGREGATE axes (organisation, endpoint — and presumably api) at 20
# rows per response, filtered or not. Verified 2026-08-05: axis=endpoint on
# transactional-data returned 20 of 74 endpoints (-10.1% of volume); axis=organisation
# returns exactly 20 of 89. Never treat an aggregate-axis response as exhaustive —
# enumerate the catalog/roster and pull entities explicitly with axis=date filters.
AGGREGATE_AXIS_ROW_CAP = 20

# Observed sizes as of 2026-08-05 (DISCOVERY.md §Phase C). PLANNING ONLY — used by
# --dry-run so it needs no network; the scrapers always enumerate the live rosters
# and catalogs at run time.
ROSTER_SIZES = {("open-data", "server"): 88, ("open-data", "client"): 0,
                ("transactional-data", "server"): 89, ("transactional-data", "client"): 46,
                ("payment-initiation", "server"): 150, ("payment-initiation", "client"): 60}
CATALOG_SIZES = {"open-data": {"apis": 14, "endpoints": 42},
                 "transactional-data": {"apis": 15, "endpoints": 74},
                 "payment-initiation": {"apis": 3, "endpoints": 21}}


class FatalPayloadError(RuntimeError):
    """The server's Zod validator rejected the body — a payload bug. Never retry."""


# --------------------------------------------------------------------------- #
# Rate limiting + WAF-block cooldown
#
# The dashboard sits behind a CloudFront WAF with a rate-based rule. Exceeding it
# returns HTTP 403 "Request blocked" for EVERY path (even the homepage) for a few
# minutes. Observed 2026-08-06: ~8 req/s sustained tripped it; ~1.5 req/s is a safe
# working rate. These two mechanisms are process-global so every scraper in a run
# shares one budget, and one coroutine hitting a 403 parks all the others.
# --------------------------------------------------------------------------- #
DEFAULT_MAX_RPS = 1.5
WAF_COOLDOWN_SECONDS = 420.0        # observed unblock ~4 min; wait longer to be safe


class RateLimiter:
    """Process-global async token bucket: at most `rps` requests per second."""

    def __init__(self, rps: float = 0.0):
        self.rps = rps
        self._next = 0.0
        self._lock = None
        self._loop = None

    def _get_lock(self):
        import asyncio
        loop = asyncio.get_running_loop()
        if self._loop is not loop:          # each asyncio.run() has its own loop
            self._lock = asyncio.Lock()
            self._loop = loop
        return self._lock

    async def acquire(self) -> None:
        if self.rps <= 0:
            return
        import asyncio
        import time
        async with self._get_lock():
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + 1.0 / self.rps
        if wait > 0:
            await asyncio.sleep(wait)


_LIMITER = RateLimiter(0.0)
_WAF_BLOCKED_UNTIL = 0.0
_LOG = None                 # set by set_logger() so warnings reach the scraper's log FILE

_SYNC_NEXT = 0.0                     # next allowed departure time for the sync clients
_SYNC_LOCK = threading.Lock()


def sync_rate_gate() -> None:
    """Blocking twin of ``RateLimiter.acquire()`` + ``_await_waf_cooldown()``.

    :class:`RateLimiter` is async-only, so the SYNC clients (``post_action`` and
    anything else built on :mod:`requests`) used to ignore ``--max-rps``
    completely and departed as fast as the network allowed. This applies the same
    process-global budget with plain sleeps, and parks on an outstanding WAF
    cooldown before departing, so a 403 anywhere quiets the sync path too.
    """
    global _SYNC_NEXT
    import time
    while True:                                   # a 403 anywhere parks everyone
        remaining = _WAF_BLOCKED_UNTIL - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(remaining, 15.0))
    rps = _LIMITER.rps
    if rps <= 0:
        return
    with _SYNC_LOCK:
        now = time.monotonic()
        wait = max(0.0, _SYNC_NEXT - now)
        _SYNC_NEXT = max(now, _SYNC_NEXT) + 1.0 / rps
    if wait > 0:
        time.sleep(wait)


def set_rate_limit(rps: float) -> None:
    """Install the process-global request-rate ceiling (0 disables)."""
    global _LIMITER
    _LIMITER = RateLimiter(rps)


def set_logger(log) -> None:
    """Route this module's warnings into the caller's logger.

    Without this, a WAF block detected inside a detached child process printed to a
    stdout nobody was reading — the failure mode that made a 2026-08-06 stall
    invisible for 25 minutes. Every scraper calls this at startup.
    """
    global _LOG
    _LOG = log


MIN_ADAPTIVE_RPS = 0.5


def _note_waf_block(log=None) -> None:
    """Record a 403, park every in-flight coroutine, and HALVE the rate.

    The cooldown is only EXTENDED by a 403 seen after the current window expires;
    concurrent 403s from the same block must not keep pushing the deadline out (that
    would stall the run indefinitely once a dozen coroutines each hit one).

    The rate cut is what makes an unattended overnight run self-correcting: if the
    chosen --max-rps turns out to be too high for this network, the run backs off on
    its own instead of trading a 7-minute cooldown for every subsequent block. It
    never ratchets back up — a run that has been blocked stays cautious.
    """
    global _WAF_BLOCKED_UNTIL
    import time
    now = time.monotonic()
    if now < _WAF_BLOCKED_UNTIL:
        return                                   # already cooling down for this block
    _WAF_BLOCKED_UNTIL = now + WAF_COOLDOWN_SECONDS
    old = _LIMITER.rps
    if old > 0:
        _LIMITER.rps = max(MIN_ADAPTIVE_RPS, old / 2.0)
    msg = (f"WAF BLOCK (HTTP 403): rate limit tripped — pausing ALL requests for "
           f"{WAF_COOLDOWN_SECONDS / 60:.0f} min and dropping the rate "
           f"{old:.2f} -> {_LIMITER.rps:.2f} req/s for the rest of this run.")
    target = log or _LOG
    if target:
        target.error(msg)
    else:
        print(msg, flush=True)


async def _await_waf_cooldown() -> None:
    import asyncio
    import time
    while True:
        remaining = _WAF_BLOCKED_UNTIL - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(remaining, 15.0))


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


def chunk_dates(dates: list[str], axis: str = "date") -> list[list[str]]:
    """Split a date grid into server-acceptable chunks, sized for the axis."""
    n = max_dates_for_axis(axis)
    return [dates[i:i + n] for i in range(0, len(dates), n)]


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
                     max_attempts: int = 5, backoff: float = 1.5, log=None):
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
            await _await_waf_cooldown()          # a 403 anywhere parks everyone
            await _LIMITER.acquire()             # process-global request-rate ceiling
            async with sem:
                await asyncio.sleep(random.uniform(0.0, 0.15))       # politeness jitter
                async with session.post(BASE_URL + path, json=payload) as r:
                    if r.status in (400, 422):
                        raise FatalPayloadError(f"{path} HTTP {r.status}: {(await r.text())[:400]}")
                    if r.status == 403:
                        # CloudFront WAF rate block — never hammer through it.
                        _note_waf_block(log)
                        last = RuntimeError(f"{path} HTTP 403 (WAF rate block)")
                        delay = 0.0              # the cooldown above does the waiting
                    elif r.status == 429:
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
    for chunk in chunk_dates(dates, base_payload.get("axis", "date")):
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
