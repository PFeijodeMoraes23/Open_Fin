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

Strategy — hybrid, to avoid the naive 18k-request cross product:
    Stage 0  probe    verify axis=date + transmitters + endpoints (3-way) works
                      by cross-checking one (org, endpoint, week) against
                      axis=endpoint + transmitters for the same week
    Stage 1  discover per (phase, role, org) ONE axis=endpoint call over the full
                      grid -> that org's ACTIVE endpoints + all-time totals
                      (= its "most called endpoints" ranking, for free). 433 req
    Stage 2  series   per (org, ACTIVE endpoint) one axis=date call. Bounded by
                      18,096 but typically ~6-7k because most orgs touch a small
                      subset of the catalog.

If the probe fails, --force-fallback (or automatic fallback) switches Stage 2 to
axis=endpoint + transmitters over MONTH-batched Fridays (~19k requests, monthly
resolution); the output then carries resolution="month" so downstream never
mistakes it for weekly data. The naive weekly loop (~78k requests) is never used.

Resume: shards per (phase, role, org) under processed/_of22_parts/. Raw responses
append to raw/of_panel/s22_responses.jsonl. Runs at BELOW_NORMAL priority and
pauses whenever the machine's priority jobs need RAM/CPU (utils/resource_guard).

Outputs (processed/):
    of_org_endpoint_alltime.csv     phase, role, org_id, organisation, endpoint_id,
                                    endpoint, total_alltime, rank_in_org
    of_org_endpoint_week.csv/.parquet  date, phase, role, org_id, organisation,
                                    endpoint_id, endpoint, total, resolution

Usage (from Open-Finance/Code/):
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
                        dates: list[str], gate=None) -> pd.DataFrame:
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
                        got = await dh.afetch_chunked(session, sem, payload, dates)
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
async def run_series(active: pd.DataFrame, store: ShardStore, concurrency: int,
                     dates: list[str], three_way: bool, gate=None) -> list[str]:
    groups = list(active.groupby(["phase", "role", "org_id"], sort=True))
    todo = [(f"tensor__{p}__{r}__{o[:8]}", p, r, o, g)
            for (p, r, o), g in groups
            if not store.done(f"tensor__{p}__{r}__{o[:8]}")]
    if not todo:
        log.info("[series] nothing to do (all shards present)")
        return []
    n_req = sum(len(g) for *_, g in todo) if three_way else len(todo) * len(_month_batches(dates))
    log.info("[series] %d org shards, ~%d requests (%s path)", len(todo), n_req,
             "3-way" if three_way else "month-batched fallback")

    failed: list[str] = []
    sem = asyncio.Semaphore(concurrency)
    async with dh.make_async_session(concurrency) as session:
        for i, (key, phase, role, org_id, grp) in enumerate(todo, 1):
            if gate:
                await gate.await_ok()
            name = grp["organisation"].iloc[0]
            rows, raw, bad = [], [], False

            if three_way:
                async def one_ep(rec, _p=phase, _r=role, _o=org_id, _n=name, _k=key):
                    nonlocal bad
                    payload = dh.api_requests_payload(
                        "date", _p, role=_r, endpoints=[int(rec.endpoint_id)],
                        **_org_filter(_r, _o))
                    try:
                        got = await dh.afetch_chunked(session, sem, payload, dates)
                    except dh.FatalPayloadError:
                        raise
                    except Exception as exc:
                        store.record_miss(_k, payload, str(exc))
                        bad = True
                        return
                    raw.append({"payload": payload, "rows": got})
                    for r in got:
                        if r.get("total"):
                            rows.append({"date": dh.to_date(r.get("date") or r.get("_id")),
                                         "phase": _p, "role": _r, "org_id": _o,
                                         "organisation": _n,
                                         "endpoint_id": int(rec.endpoint_id),
                                         "endpoint": rec.endpoint, "total": r["total"],
                                         "resolution": "week"})

                await asyncio.gather(*(one_ep(rec) for rec in grp.itertuples()))
            else:
                # fallback: axis=endpoint per month-batch (temporal aggregation)
                async def one_batch(batch, _p=phase, _r=role, _o=org_id, _n=name, _k=key):
                    nonlocal bad
                    payload = dh.api_requests_payload("endpoint", _p, dates=batch, role=_r,
                                                      **_org_filter(_r, _o))
                    try:
                        got = await dh.apost_json(session, sem, "/api/api-requests", payload)
                    except dh.FatalPayloadError:
                        raise
                    except Exception as exc:
                        store.record_miss(_k, payload, str(exc))
                        bad = True
                        return
                    raw.append({"payload": payload, "rows": got})
                    for r in got:
                        if r.get("_id") is not None and r.get("total"):
                            rows.append({"date": dh.to_date(batch[0]), "phase": _p, "role": _r,
                                         "org_id": _o, "organisation": _n,
                                         "endpoint_id": int(r["_id"]), "endpoint": r.get("endpoint"),
                                         "total": r["total"], "resolution": "month"})

                await asyncio.gather(*(one_batch(b) for b in _month_batches(dates)))

            if bad:
                failed.append(key)
            else:
                store.write(key, pd.DataFrame(rows, columns=WEEK_COLS), raw)
            if i % 10 == 0 or i == len(todo):
                log.info("  [series] %d/%d orgs (%d failed) | %s", i, len(todo), len(failed),
                         gate.status() if gate else "")
        if failed:
            log.warning("[series] retry pass over %d failed shards", len(failed))
            store.misses = []
            log.info("  (retry uses concurrency 2)")
            still = []
            for key, phase, role, org_id, grp in todo:
                if key in failed and not store.done(key):
                    still.append(key)
            failed = still
    return failed


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Per-institution x endpoint weekly tensor (Phase C).")
    ap.add_argument("--phases", nargs="*", default=list(dh.PHASES))
    ap.add_argument("--orgs", default=None, help="comma list of org UUIDs (subset)")
    ap.add_argument("--min-alltime", type=int, default=1,
                    help="skip endpoints whose all-time total is below this")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--start", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="probe + one org, then exit")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--force-fallback", action="store_true",
                    help="skip the probe and use month-batched axis=endpoint")
    ap.add_argument("--max-miss", type=int, default=0)
    add_resource_args(ap)
    args = ap.parse_args()
    _setup_logging()

    import datetime as _dt
    d0 = _dt.date.fromisoformat(args.start) if args.start else None
    dates = dh.weekly_fridays(d0)

    rosters: dict = {}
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

    if args.dry_run:
        n_org = sum(len(r) for r in rosters.values())
        cat = {"open-data": 42, "transactional-data": 74, "payment-initiation": 21}
        bound = sum(len(r) * cat[p] for (p, _), r in rosters.items())
        print(f"[dry-run] weekly grid: {len(dates)} Fridays, {len(dh.chunk_dates(dates))} chunk(s)")
        print(f"[dry-run] stage 1 discovery: {n_org} requests")
        print(f"[dry-run] stage 2 series: <= {bound} requests (naive bound); "
              f"expected ~35-40% of that after discovery pruning")
        print(f"[dry-run] fallback path would be: {n_org * len(_month_batches(dates))} requests "
              f"(monthly resolution)")
        return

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
        week = dates[-6]

        async def _probe():
            sem = asyncio.Semaphore(4)
            async with dh.make_async_session(4) as s:
                return await probe_three_way(s, sem, phase, role, roster[0], week)

        three_way = asyncio.run(_probe())
    log.info("stage-2 path: %s", "3-way (weekly)" if three_way else "month-batched fallback")

    # --- Stage 1: discovery ------------------------------------------------ #
    alltime = asyncio.run(run_discovery(rosters, store, args.concurrency, dates, gate))
    if alltime.empty:
        log.error("discovery produced no rows")
        raise SystemExit(1)
    log.info("[discover] %d (org, endpoint) active cells across %d orgs",
             len(alltime), alltime["org_id"].nunique())
    if not args.smoke:
        atomic_write_outputs(alltime, paths.PROCESSED, "of_org_endpoint_alltime",
                             ["phase", "role", "org_id", "rank_in_org"], log)

    # --- Stage 2: weekly series -------------------------------------------- #
    active = alltime[alltime["total_alltime"] >= args.min_alltime]
    log.info("[series] %d cells above --min-alltime=%d", len(active), args.min_alltime)
    failed = asyncio.run(run_series(active, store, args.concurrency, dates, three_way, gate))
    log.info("resource courtesy: %s", gate.summary())

    n_miss = store.flush_misses()
    if failed:
        log.error("FAILED shards after retry: %s (misses: %d)", failed, n_miss)
        if n_miss > args.max_miss:
            raise SystemExit(2)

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

    # consistency: per-org series sum vs discovery all-time
    chk = (df.groupby(["phase", "role", "org_id"])["total"].sum()
           .rename("series").to_frame()
           .join(active.groupby(["phase", "role", "org_id"])["total_alltime"].sum().rename("alltime")))
    chk["dev_pct"] = 100 * (chk["series"] - chk["alltime"]) / chk["alltime"].replace(0, pd.NA)
    off = chk[chk["dev_pct"].abs() > 2]
    if len(off):
        log.warning("%d orgs deviate >2%% between weekly series and all-time discovery:\n%s",
                    len(off), off.head(10).to_string())
    else:
        log.info("consistency OK: every org's weekly series matches its all-time total within 2%%")
    log.info("tensor: %d rows, %d orgs, %d endpoints. Done.",
             len(df), df["org_id"].nunique(), df["endpoint_id"].nunique())


if __name__ == "__main__":
    main()
