"""scrape_22_of_endpoint_tensor.py — per-institution x per-ENDPOINT weekly tensor.

Author: Pedro Feijo de Moraes

The finest usage signal the dashboard exposes: which of the 137 endpoints each
institution actually calls, week by week. Phase C (DISCOVERY.md) showed the
`endpoints` and `transmitters`/`receivers` filters compose, so this replaces the
national-only, transactional-only of_endpoint_week signal from scrape_19 with a
full (institution x endpoint x week) object — the raw material for separating
credit BROWSING (contract lists/identification) from credit DEPTH (parcelas,
pagamentos, garantias) per bank. Categories come from
utils/endpoint_semantics.py via reference/of_endpoint_catalog.csv (scrape_20).

Strategy:
    Stage 0  probe    verify axis=date + transmitters + endpoints (3-way) works
                      by cross-checking one (org, endpoint, week) against
                      axis=endpoint + transmitters for the same week
    Stage 1  discover per (phase, role, org) ONE axis=endpoint call over the full
                      grid -> that org's TOP-20 endpoints by all-time volume
                      (its "most called endpoints" ranking). 433 requests.
    Stage 1b uncatalogued  endpoints the dashboard reports but /api/endpoints does
                      not list (TD 160 from 2026-06-12; PI 159, 161): ids Stage 1 found
                      outside the catalog, plus one national filtered scan per
                      (phase, role). Appended to the catalog; listed in
                      processed/of_endpoint_uncatalogued.csv. --no-uncatalogued skips it.
    Stage 2  series   per (org, endpoint) one axis=date call over the full
                      CATALOG -> 18,096 requests.

IMPORTANT (2026-08-05): aggregate axes are capped at **20 rows** server-side — the
same cap that limited axis=organisation applies to axis=endpoint (verified: 20 of
74 transactional endpoints returned, -10.1% of volume). Stage 1 therefore yields a
per-org TOP-20 ranking, NOT an exhaustive activity list, and must not be used to
prune Stage 2 — doing so would silently drop every endpoint outside an org's top 20,
which is exactly where the low-volume credit-detail calls live. Stage 2 consequently
walks the full catalog per org by default. `--only-discovered` restores the cheap
(incomplete) pruned path when a fast partial refresh is wanted.

If the probe fails, --force-fallback (or automatic fallback) switches Stage 2 to
axis=endpoint + transmitters over MONTH-batched Fridays — but note that path
inherits the 20-row cap too, so it yields the monthly top-20 per org, not the full
tensor; the output carries resolution="month" and rank_capped=True so downstream
never mistakes it for complete weekly data.

Resume: shards per (phase, role, org) under processed/_of22_parts/. Raw responses
append to raw/of_panel/s22_responses.jsonl. Runs at BELOW_NORMAL priority and
pauses whenever the machine's priority jobs need RAM/CPU (utils/resource_guard).

Outputs (processed/):
    of_org_endpoint_alltime.csv     phase, role, org_id, organisation, endpoint_id,
                                    endpoint, total_alltime, rank_in_org
    of_org_endpoint_week.csv/.parquet  date, phase, role, org_id, organisation,
                                    endpoint_id, endpoint, total, resolution

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_22_of_endpoint_tensor.py
    python Open_Finance_Debt/scrape_22_of_endpoint_tensor.py --smoke
    python Open_Finance_Debt/scrape_22_of_endpoint_tensor.py --phases transactional-data --min-alltime 1000
"""
from __future__ import annotations

import argparse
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
from utils import paths                                   # noqa: E402
from utils import dashboard as dh                         # noqa: E402
from utils.of_shards import ShardStore, atomic_write_outputs  # noqa: E402
from utils.resource_guard import add_resource_args, gate_from_args  # noqa: E402

import pandas as pd                                       # noqa: E402

ROLE_SLOTS = [("open-data", "server"),
              ("transactional-data", "server"), ("transactional-data", "client"),
              ("payment-initiation", "server"), ("payment-initiation", "client")]
ALLTIME_COLS = ["phase", "role", "org_id", "organisation", "endpoint_id",
                "endpoint", "total_alltime"]
WEEK_COLS = ["date", "phase", "role", "org_id", "organisation", "endpoint_id",
             "endpoint", "total", "resolution"]
log = logging.getLogger("s22")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "endpoint_tensor.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _org_filter(role: str, org_id: str) -> dict:
    return {"transmitters": [org_id]} if role == "server" else {"receivers": [org_id]}


def _month_batches(dates: list[str], per: int = 5) -> list[list[str]]:
    return [dates[i:i + per] for i in range(0, len(dates), per)]


# --------------------------------------------------------------------------- #
# Stage 0 — 3-way composition probe
# --------------------------------------------------------------------------- #
async def probe_three_way(session, sem, phase: str, role: str,
                          org: dict, week: str) -> bool:
    """True when axis=date + org filter + endpoints:[id] agrees with axis=endpoint."""
    ref = await dh.apost_json(session, sem, "/api/api-requests",
                              dh.api_requests_payload("endpoint", phase, dates=[week], role=role,
                                                      **_org_filter(role, org["org_id"])))
    ref = [r for r in ref if r.get("_id") is not None and r.get("total")]
    if not ref:
        log.warning("[probe] %s/%s %s had no endpoint activity in %s — probe inconclusive, "
                    "assuming 3-way works", phase, role, org["organisation"], week[:10])
        return True
    target = max(ref, key=lambda r: r.get("total") or 0)
    eid, expected = int(target["_id"]), target["total"]
    try:
        got_rows = await dh.apost_json(
            session, sem, "/api/api-requests",
            dh.api_requests_payload("date", phase, dates=[week], role=role,
                                    endpoints=[eid], **_org_filter(role, org["org_id"])))
    except dh.FatalPayloadError as exc:
        log.error("[probe] 3-way payload REJECTED: %s", exc)
        return False
    got = sum(r.get("total") or 0 for r in got_rows)
    if got == expected:
        log.info("[probe] 3-way composition OK (endpoint %d, %s: %d)", eid, week[:10], got)
        return True
    log.error("[probe] 3-way MISMATCH endpoint %d %s: axis=endpoint=%d vs filtered axis=date=%d "
              "-> falling back to month-batched axis=endpoint", eid, week[:10], expected, got)
    return False


# --------------------------------------------------------------------------- #
# Stage 1 — discovery (per-org active endpoints + all-time totals)
# --------------------------------------------------------------------------- #
async def run_discovery(rosters: dict, store: ShardStore, concurrency: int,
                        dates_by_phase: dict, gate=None) -> pd.DataFrame:
    todo = []
    for (phase, role), roster in rosters.items():
        ordered = sorted(roster, key=lambda o: o["org_id"])
        for k in range(0, len(ordered), 25):
            key = f"disc__{phase}__{role}__b{k // 25:02d}"
            if not store.done(key):
                todo.append((key, phase, role, ordered[k:k + 25]))
    if todo:
        log.info("[discover] %d shards (%d requests)", len(todo), sum(len(b[3]) for b in todo))
        sem = asyncio.Semaphore(concurrency)
        async with dh.make_async_session(concurrency) as session:
            for i, (key, phase, role, batch) in enumerate(todo, 1):
                if gate:
                    await gate.await_ok()
                rows, raw, bad = [], [], False

                async def one(org, _p=phase, _r=role, _k=key):
                    nonlocal bad
                    payload = dh.api_requests_payload("endpoint", _p, role=_r,
                                                      **_org_filter(_r, org["org_id"]))
                    try:
                        got = await dh.afetch_chunked(session, sem, payload,
                                                      dates_by_phase[_p])
                    except dh.FatalPayloadError:
                        raise
                    except Exception as exc:
                        store.record_miss(_k, payload, str(exc))
                        bad = True
                        return
                    raw.append({"payload": payload, "org": org, "rows": got})
                    for r in got:
                        if r.get("_id") is not None and r.get("total"):
                            rows.append({"phase": _p, "role": _r, "org_id": org["org_id"],
                                         "organisation": org["organisation"],
                                         "endpoint_id": int(r["_id"]),
                                         "endpoint": r.get("endpoint"),
                                         "total_alltime": r["total"]})

                await asyncio.gather(*(one(o) for o in batch))
                if not bad:
                    store.write(key, pd.DataFrame(rows, columns=ALLTIME_COLS), raw)
                if i % 5 == 0 or i == len(todo):
                    log.info("  [discover] %d/%d shards | %s", i, len(todo),
                             gate.status() if gate else "")
    df = store.load_all("disc__*")
    if df.empty:
        return df
    df["rank_in_org"] = (df.groupby(["phase", "role", "org_id"])["total_alltime"]
                         .rank(ascending=False, method="min").astype(int))
    return df


# --------------------------------------------------------------------------- #
# Stage 2 — weekly series per (org, active endpoint)
# --------------------------------------------------------------------------- #
async def _org_tensor_shard(session, sem, store: ShardStore, key: str, phase: str, role: str,
                            org_id: str, name: str, grp: pd.DataFrame, dates: list[str],
                            three_way: bool) -> bool:
    """Fetch one org's endpoint series. Writes the shard only if EVERY call succeeded."""
    rows: list[dict] = []
    raw: list[dict] = []
    bad = False

    async def one_ep(rec):
        nonlocal bad
        payload = dh.api_requests_payload("date", phase, role=role,
                                          endpoints=[int(rec.endpoint_id)],
                                          **_org_filter(role, org_id))
        try:
            got = await dh.afetch_chunked(session, sem, payload, dates)
        except dh.FatalPayloadError:
            raise
        except Exception as exc:
            store.record_miss(key, payload, str(exc))
            bad = True
            return
        raw.append({"payload": payload, "rows": got})
        for r in got:
            if r.get("total"):
                rows.append({"date": dh.to_date(r.get("date") or r.get("_id")),
                             "phase": phase, "role": role, "org_id": org_id,
                             "organisation": name, "endpoint_id": int(rec.endpoint_id),
                             "endpoint": rec.endpoint, "total": r["total"],
                             "resolution": "week"})

    async def one_batch(batch):
        """Fallback: axis=endpoint per month-batch (temporal aggregation, top-20 capped)."""
        nonlocal bad
        payload = dh.api_requests_payload("endpoint", phase, dates=batch, role=role,
                                          **_org_filter(role, org_id))
        try:
            got = await dh.apost_json(session, sem, "/api/api-requests", payload)
        except dh.FatalPayloadError:
            raise
        except Exception as exc:
            store.record_miss(key, payload, str(exc))
            bad = True
            return
        raw.append({"payload": payload, "rows": got})
        for r in got:
            if r.get("_id") is not None and r.get("total"):
                rows.append({"date": dh.to_date(batch[0]), "phase": phase, "role": role,
                             "org_id": org_id, "organisation": name,
                             "endpoint_id": int(r["_id"]), "endpoint": r.get("endpoint"),
                             "total": r["total"], "resolution": "month"})

    if three_way:
        await asyncio.gather(*(one_ep(rec) for rec in grp.itertuples()))
    else:
        await asyncio.gather(*(one_batch(b) for b in _month_batches(dates)))

    if bad:
        return False
    store.write(key, pd.DataFrame(rows, columns=WEEK_COLS), raw)
    return True


async def run_series(active: pd.DataFrame, store: ShardStore, concurrency: int,
                     dates_by_phase: dict, three_way: bool, gate=None) -> list[str]:
    groups = list(active.groupby(["phase", "role", "org_id"], sort=True))
    todo = [(f"tensor__{p}__{r}__{o[:8]}", p, r, o, g)
            for (p, r, o), g in groups
            if not store.done(f"tensor__{p}__{r}__{o[:8]}")]
    if not todo:
        log.info("[series] nothing to do (all shards present)")
        return []
    n_req = (sum(len(g) * len(dh.chunk_dates(dates_by_phase[p], "date"))
                 for _, p, *_rest, g in todo) if three_way
             else sum(len(_month_batches(dates_by_phase[p])) for _, p, *_rest in todo))
    log.info("[series] %d org shards, ~%d requests (%s path)", len(todo), n_req,
             "3-way" if three_way else "month-batched fallback")

    failed: list[str] = []
    sem = asyncio.Semaphore(concurrency)
    async with dh.make_async_session(concurrency) as session:
        for i, (key, phase, role, org_id, grp) in enumerate(todo, 1):
            if gate:
                await gate.await_ok()
            ok = await _org_tensor_shard(session, sem, store, key, phase, role, org_id,
                                         grp["organisation"].iloc[0], grp,
                                         dates_by_phase[phase], three_way)
            if not ok:
                failed.append(key)
            if i % 10 == 0 or i == len(todo):
                log.info("  [series] %d/%d orgs (%d failed) | %s", i, len(todo), len(failed),
                         gate.status() if gate else "")

        # sequential low-rate retry pass over the failed shards
        if failed:
            log.warning("[series] retry pass over %d failed shards (concurrency 2)", len(failed))
            store.misses = []
            retry_sem = asyncio.Semaphore(2)
            still: list[str] = []
            for key, phase, role, org_id, grp in todo:
                if key not in failed:
                    continue
                ok = await _org_tensor_shard(session, retry_sem, store, key, phase, role, org_id,
                                             grp["organisation"].iloc[0], grp,
                                             dates_by_phase[phase], three_way)
                if not ok:
                    still.append(key)
                else:
                    log.info("  [series] recovered %s on retry", key)
            failed = still
    return failed


# --------------------------------------------------------------------------- #
# Endpoints the dashboard reports but its catalog does not list (Part O, 2026-11-22)
# --------------------------------------------------------------------------- #
# Found 2026-11-22: TD endpoint 160 ('accounts', live from 2026-06-12) is absent from
# /api/endpoints, so a catalog walk never requested it and the tensor fell short of
# of_org_week by exactly its volume (2026-06-12/19/26 flagged in net_1_quality). The
# national scan also found PI endpoints 159 and 161. Two sources, unioned:
#   * discovery — Stage 1 ids missing from the catalog. Each org's list is ALL-TIME
#     top-20 capped, so a recent endpoint can sit outside it;
#   * scan      — ONE national axis=endpoint call per (phase, role) whose endpoints
#     filter is every numeric id 1..UNCAT_SCAN_MAX_ID NOT in the catalog: the server
#     returns only ids with volume (capped at 20 rows; a full page is logged as such).
UNCAT_SCAN_MAX_ID = 400          # catalog max id was 144 (open-data) on 2026-11-22
UNCAT_SCAN_WEEKS = 26            # national scan window (most recent Fridays)
UNCAT_SIDECAR = "of_endpoint_uncatalogued.csv"


def find_uncatalogued(phase: str, roles: list[str], catalog_ids: set[int],
                      dates: list[str], alltime: pd.DataFrame | None) -> list[dict]:
    """[{phase, endpoint_id, api, api_name, source, n_orgs_discovered, national_total}]."""
    found: dict[int, dict] = {}
    if alltime is not None and not alltime.empty:
        d = alltime[(alltime["phase"] == phase) & ~alltime["endpoint_id"].isin(catalog_ids)]
        for eid, g in d.groupby("endpoint_id"):
            found[int(eid)] = {"source": {"discovery"}, "n_orgs_discovered": g["org_id"].nunique(),
                               "national_total": 0}
    top = max(UNCAT_SCAN_MAX_ID, 2 * max(catalog_ids, default=0))
    cand = [i for i in range(1, top + 1) if i not in catalog_ids]
    # axis=endpoint is the heavy axis: over the full grid the filtered call times out
    # (HTTP 504, 2026-11-22), so scan the recent window in 5-week chunks. The scan is
    # for endpoints live NOW; discovery above covers the all-time history.
    recent = dates[-UNCAT_SCAN_WEEKS:]
    for role in roles:
        tot: dict[int, int] = {}
        for k in range(0, len(recent), 5):
            try:
                got = dh.post_json("/api/api-requests",
                                   dh.api_requests_payload("endpoint", phase, role=role,
                                                           dates=recent[k:k + 5],
                                                           endpoints=cand))
            except Exception as exc:
                log.error("[uncatalogued] %s/%s scan chunk %s failed (%s) — relying on "
                          "discovery for these weeks", phase, role, recent[k][:10], exc)
                continue
            for r in got:
                if r.get("_id") is not None and r.get("total"):
                    tot[int(r["_id"])] = tot.get(int(r["_id"]), 0) + int(r["total"])
        rows = [{"_id": e, "total": t} for e, t in tot.items()]
        if len(rows) >= 20:
            log.warning("[uncatalogued] %s/%s scan returned 20 or more ids — a chunk may "
                        "have been capped; more uncatalogued endpoints may exist", phase, role)
        for r in rows:
            rec = found.setdefault(int(r["_id"]), {"source": set(), "n_orgs_discovered": 0,
                                                   "national_total": 0})
            rec["source"].add("scan")
            rec["national_total"] = max(rec["national_total"], int(r["total"]))
    out = []
    for eid, rec in sorted(found.items()):
        try:
            api = dh.post_json("/api/api-requests",
                               dh.api_requests_payload("api", phase, role=roles[0],
                                                       dates=recent[-5:], endpoints=[eid]))
        except Exception as exc:
            log.error("[uncatalogued] API lookup for %s endpoint %d failed: %s", phase, eid, exc)
            api = []
        api = max(api, key=lambda r: r.get("total") or 0) if api else {}
        out.append({"phase": phase, "endpoint_id": eid, "api": api.get("_id"),
                    "api_name": api.get("name") or api.get("api"),
                    "source": "+".join(sorted(rec["source"])),
                    "n_orgs_discovered": rec["n_orgs_discovered"],
                    "national_total": rec["national_total"]})
        log.warning("[uncatalogued] %s endpoint %d (API %s / %s) is not in /api/endpoints — "
                    "found by %s; adding it to the collection", phase, eid, api.get("_id"),
                    api.get("name"), out[-1]["source"])
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Per-institution x endpoint weekly tensor (Phase C).")
    ap.add_argument("--phases", nargs="*", default=list(dh.PHASES))
    ap.add_argument("--orgs", default=None, help="comma list of org UUIDs (subset)")
    ap.add_argument("--only-discovered", action="store_true",
                    help="cover only stage-1 discovered cells (~4x cheaper but INCOMPLETE: "
                         "discovery is capped at each org's top 20 endpoints)")
    ap.add_argument("--min-alltime", type=int, default=1,
                    help="with --only-discovered, skip endpoints below this all-time total")
    ap.add_argument("--concurrency", type=int, default=3,
                    help="in-flight requests. With --max-rps binding, extra concurrency "
                         "buys NO throughput and only raises instantaneous server load; "
                         "conc 2 measured FASTER than 4 (fewer 504 retries).")
    ap.add_argument("--start", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="probe + one org, then exit")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-uncatalogued", action="store_true",
                    help="skip Stage 1b (endpoints the dashboard reports but /api/endpoints "
                         "does not list; see find_uncatalogued)")
    ap.add_argument("--force-fallback", action="store_true",
                    help="skip the probe and use month-batched axis=endpoint")
    ap.add_argument("--max-miss", type=int, default=0)
    ap.add_argument("--max-rps", type=float, default=dh.DEFAULT_MAX_RPS,
                    help="process-wide request-rate ceiling (0 disables). The dashboard's "
                         "CloudFront WAF blocked a ~8 req/s run on 2026-08-06; keep this low.")
    add_resource_args(ap)
    args = ap.parse_args()
    _setup_logging()
    dh.set_logger(log)          # WAF/rate warnings must reach the log FILE
    dh.set_rate_limit(args.max_rps)
    log.info("request-rate ceiling: %s req/s", args.max_rps or "unlimited")

    import datetime as _dt
    d0 = _dt.date.fromisoformat(args.start) if args.start else None
    # Per-phase grids trimmed to each phase's own data history (dh.PHASE_DATA_START).
    dates_by_phase = {p: (dh.weekly_fridays(d0) if d0 else dh.phase_fridays(p))
                      for p in args.phases}

    if args.dry_run:
        # planning only — no network (see dh.ROSTER_SIZES / CATALOG_SIZES)
        n_org = sum(n for (p, r), n in dh.ROSTER_SIZES.items() if p in args.phases)
        bound = sum(n * dh.CATALOG_SIZES[p]["endpoints"]
                    for (p, r), n in dh.ROSTER_SIZES.items() if p in args.phases)
        # requests = entities x chunks, and chunk count differs per phase + axis
        disc = sum(n * len(dh.chunk_dates(dates_by_phase[p], "endpoint"))
                   for (p, r), n in dh.ROSTER_SIZES.items() if p in args.phases)
        series = sum(n * dh.CATALOG_SIZES[p]["endpoints"] *
                     len(dh.chunk_dates(dates_by_phase[p], "date"))
                     for (p, r), n in dh.ROSTER_SIZES.items() if p in args.phases)
        for p in args.phases:
            g = dates_by_phase[p]
            print(f"[dry-run] {p}: {len(g)} Fridays -> "
                  f"{len(dh.chunk_dates(g, 'date'))} date-chunk(s), "
                  f"{len(dh.chunk_dates(g, 'endpoint'))} heavy-chunk(s)")
        print(f"[dry-run] stage 0 probe: 2 requests")
        print(f"[dry-run] stage 1 discovery (top-20 ranking per org): {disc} requests")
        print(f"[dry-run] stage 2 series, FULL catalog ({bound} entity-series): {series} requests")
        print(f"[dry-run] TOTAL default: ~{series + disc + 2} requests")
        return

    rosters: dict = {}
    catalogs: dict = {}
    for phase, role in ROLE_SLOTS:
        if phase not in args.phases:
            continue
        roster = dh.list_organisations(phase, role)
        if args.orgs:
            keep = set(args.orgs.split(","))
            roster = [o for o in roster if o["org_id"] in keep]
        if args.smoke:
            roster = roster[:1]
        if roster:
            rosters[(phase, role)] = roster
            log.info("[roster] %s/%s: %d orgs", phase, role, len(roster))
    for phase in {p for p, _ in rosters}:
        catalogs[phase] = dh.list_endpoints(phase)
        if args.smoke:
            catalogs[phase] = catalogs[phase][:3]
        log.info("[catalog] %s: %d endpoints", phase, len(catalogs[phase]))

    parts = paths.PROCESSED / ("_of22_parts_smoke" if args.smoke else "_of22_parts")
    store = ShardStore(parts, paths.RAW / "of_panel" / "s22_responses.jsonl")
    if args.fresh:
        log.info("--fresh: removed %d shards", store.clear())

    gate = gate_from_args(args, log)
    gate.wait_ok()

    # --- Stage 0: probe --------------------------------------------------- #
    three_way = not args.force_fallback
    if three_way:
        (phase, role), roster = next(iter(rosters.items()))
        week = dates_by_phase[phase][-6]

        async def _probe():
            sem = asyncio.Semaphore(4)
            async with dh.make_async_session(4) as s:
                return await probe_three_way(s, sem, phase, role, roster[0], week)

        three_way = asyncio.run(_probe())
    log.info("stage-2 path: %s", "3-way (weekly)" if three_way else "month-batched fallback")

    # --- Stage 1: discovery ------------------------------------------------ #
    alltime = asyncio.run(run_discovery(rosters, store, args.concurrency, dates_by_phase, gate))
    if alltime.empty:
        log.error("discovery produced no rows")
        raise SystemExit(1)
    log.info("[discover] %d (org, endpoint) active cells across %d orgs",
             len(alltime), alltime["org_id"].nunique())
    if not args.smoke:
        atomic_write_outputs(alltime, paths.PROCESSED, "of_org_endpoint_alltime",
                             ["phase", "role", "org_id", "rank_in_org"], log)

    # --- Stage 1b: endpoints missing from the catalog (Part O) --------------- #
    if not args.no_uncatalogued:
        uncat = []
        for phase in sorted(catalogs):
            ids = {int(ep["_id"]) for ep in catalogs[phase]}
            if args.smoke:      # smoke truncates the catalog; scan against the full one
                ids = {int(ep["_id"]) for ep in dh.list_endpoints(phase)}
            roles = sorted({r for p, r in rosters if p == phase})
            extra = find_uncatalogued(phase, roles, ids, dates_by_phase[phase], alltime)
            catalogs[phase] = catalogs[phase] + [
                {"_id": e["endpoint_id"], "label": f"uncatalogued:{e['endpoint_id']}"}
                for e in extra]
            uncat += extra
        side = (parts if args.smoke else paths.PROCESSED) / UNCAT_SIDECAR
        cols = ["phase", "endpoint_id", "api", "api_name", "source", "n_orgs_discovered",
                "national_total"]
        pd.DataFrame(uncat, columns=cols).assign(run_date=str(_dt.date.today())).to_csv(
            side, index=False)
        log.info("[uncatalogued] %d endpoint(s) added to the collection -> %s",
                 len(uncat), side)

    # --- Stage 2: weekly series -------------------------------------------- #
    if args.only_discovered:
        active = alltime[alltime["total_alltime"] >= args.min_alltime]
        log.warning("[series] --only-discovered: covering %d discovered cells only. Stage 1 is "
                    "TOP-20-capped per org, so endpoints outside each org's top 20 will be "
                    "MISSING from the tensor.", len(active))
    else:
        # full catalog x roster: the only complete option, since discovery is capped at 20
        cat_rows = []
        for (phase, role), roster in rosters.items():
            for ep in catalogs[phase]:
                for org in roster:
                    cat_rows.append({"phase": phase, "role": role, "org_id": org["org_id"],
                                     "organisation": org["organisation"],
                                     "endpoint_id": int(ep["_id"]), "endpoint": ep.get("label")})
        active = pd.DataFrame(cat_rows)
        log.info("[series] full catalog coverage: %d (org, endpoint) cells", len(active))
    failed = asyncio.run(run_series(active, store, args.concurrency, dates_by_phase,
                                    three_way, gate))
    log.info("resource courtesy: %s", gate.summary())

    n_miss = store.flush_misses()
    if failed:
        # A failed shard means part of an institution's tensor is missing, so the
        # assembled panel would silently under-count. Fatal unless --max-miss allows it.
        log.error("FAILED shards after retry (%d): %s ... (%d individual misses -> _misses.json)",
                  len(failed), failed[:5], n_miss)
        if len(failed) > args.max_miss:
            raise SystemExit(2)
        log.warning("continuing despite %d failed shards (--max-miss=%d)", len(failed), args.max_miss)

    df = store.load_all("tensor__*")
    if df.empty:
        log.error("no tensor rows assembled")
        raise SystemExit(1)

    if args.smoke:
        assert set(WEEK_COLS) <= set(df.columns), f"smoke: bad columns {df.columns.tolist()}"
        log.info("[smoke] tensor rows=%d cols ok; alltime rows=%d; path=%s",
                 len(df), len(alltime), "3-way" if three_way else "fallback")
        log.info("SMOKE PASSED (shards in %s; final outputs untouched)", parts)
        return

    atomic_write_outputs(df, paths.PROCESSED, "of_org_endpoint_week",
                         ["phase", "role", "org_id", "endpoint_id", "date"], log)

    # consistency: the full-catalog tensor must RECONSTRUCT each org's weekly total
    # (discovery is top-20 capped, so it is a lower bound, not the reference).
    try:
        ow = pd.read_csv(paths.PROCESSED / "of_org_week.csv")
        ow["date"] = ow["date"].astype(str)
        d2 = df.copy()
        d2["date"] = d2["date"].astype(str)
        a = d2.groupby(["phase", "role", "org_id"])["total"].sum().rename("tensor")
        b = ow.groupby(["phase", "role", "org_id"])["total"].sum().rename("org_week")
        chk = pd.concat([a, b], axis=1).dropna()
        chk["dev_pct"] = 100 * (chk["tensor"] - chk["org_week"]) / chk["org_week"].replace(0, pd.NA)
        off = chk[chk["dev_pct"].abs() > 2]
        if len(off):
            log.warning("%d of %d orgs deviate >2%% between the endpoint tensor and of_org_week "
                        "(a shortfall means catalog endpoints are missing):\n%s",
                        len(off), len(chk), off.head(10).to_string())
        else:
            log.info("consistency OK: all %d orgs' endpoint tensors reconstruct of_org_week "
                     "within 2%%", len(chk))
    except Exception as exc:
        log.warning("could not cross-check against of_org_week (%s) — run scrape_20 first", exc)
    log.info("tensor: %d rows, %d orgs, %d endpoints. Done.",
             len(df), df["org_id"].nunique(), df["endpoint_id"].nunique())


if __name__ == "__main__":
    main()
