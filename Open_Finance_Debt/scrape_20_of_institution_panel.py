"""scrape_20_of_institution_panel.py — UNTRUNCATED per-institution dashboard panels.

Author: Pedro Feijo de Moraes

Phase C (DISCOVERY.md) established that /api/api-requests accepts `transmitters`
/ `receivers` (org UUID arrays), `apis`, `endpoints` and scalar `status` filters.
That kills the old top-20 constraint: instead of scraping the capped
axis=organisation ranking week by week (scrape_11, deprecated), we enumerate the
FULL participant roster from /api/organisations and pull each institution's
complete weekly history in one axis=date call.

Stages (--stages, default all):
    meta      rosters + api/endpoint catalogs + national all-time endpoint volumes
    org       per (phase, role, org) weekly totals        -> of_org_week (REPLACES)
    status    per (phase, role, org) weekly 200/500 split -> of_org_status_week (NEW)
    apimix    per (phase, role, org) all-time API mix     -> of_org_api_mix (NEW)
    national  api-filtered weekly series                  -> of_api_week (REPLACES)
              endpoint-filtered weekly series             -> of_endpoint_week (REPLACES;
              supersedes scrape_19: all phases, full history, ~230 requests)
    catalog   offline: endpoint catalog + semantics       -> reference/of_endpoint_catalog.csv

Request arithmetic: meta ~17 · org 433 · status 433 · apimix 433 · national ~264
(~1.6k total, a few minutes at the default concurrency).

Resume: shards under processed/_of20_parts/ (see utils/of_shards.py); a shard
exists only if every request behind it succeeded, so re-runs skip completed
work. Raw responses append to raw/of_panel/*.jsonl. Failed batches retry once
sequentially; leftover misses -> _misses.json + exit 2 if > --max-miss.

Outputs (processed/):
    of_org_week.csv/.parquet         date, phase, role, org_id, organisation, total
    of_org_status_week.csv/.parquet  date, phase, role, org_id, organisation, status_code, count
    of_org_api_mix.csv               phase, role, org_id, organisation, api_id, api_name,
                                     total_alltime, share_within_org
    of_api_week.csv/.parquet         date, phase, api_id, api_name, total
    of_endpoint_week.csv/.parquet    date, phase, role, endpoint_id, endpoint, api_group, total
    reference/of_endpoint_catalog.csv  phase, endpoint_id, endpoint_label, api_id, api_group,
                                     semantic_category, credit_relevant, alltime_total, rank_in_phase

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_20_of_institution_panel.py
    python Open_Finance_Debt/scrape_20_of_institution_panel.py --smoke
    python Open_Finance_Debt/scrape_20_of_institution_panel.py --stages org,status --phases transactional-data
"""
from __future__ import annotations

import argparse
import asyncio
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
from utils import paths                                   # noqa: E402
from utils import dashboard as dh                         # noqa: E402
from utils.of_shards import ShardStore, atomic_write_outputs  # noqa: E402
from utils.endpoint_semantics import classify_endpoint    # noqa: E402
from utils.resource_guard import add_resource_args, gate_from_args  # noqa: E402

import pandas as pd                                       # noqa: E402

ALL_STAGES = ["meta", "org", "status", "apimix", "national", "catalog"]
# (phase, role) slots that have a roster; open-data has no receivers (0 clients).
ROLE_SLOTS = [("open-data", "server"),
              ("transactional-data", "server"), ("transactional-data", "client"),
              ("payment-initiation", "server"), ("payment-initiation", "client")]
BATCH = 25                    # orgs per shard
BACKUP_SUFFIX = "pre_phaseC"  # one-time backup of replaced panels (consistency check)
log = logging.getLogger("s20")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "institution_panel.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _org_filter(role: str, org_id: str) -> dict:
    return {"transmitters": [org_id]} if role == "server" else {"receivers": [org_id]}


# --------------------------------------------------------------------------- #
# meta — rosters + catalogs (sync, ~17 requests)
# --------------------------------------------------------------------------- #
def fetch_meta(phases: list[str], smoke: bool) -> dict:
    meta: dict = {"rosters": {}, "apis": {}, "endpoints": {}, "national_endpoint": {}}
    raw_dir = paths.RAW / "of_panel"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dates = dh.weekly_fridays()

    for phase in phases:
        meta["apis"][phase] = dh.list_apis(phase)
        meta["endpoints"][phase] = dh.list_endpoints(
            phase, [a["_id"] for a in meta["apis"][phase]])
        log.info("[meta] %s: %d APIs, %d endpoints",
                 phase, len(meta["apis"][phase]), len(meta["endpoints"][phase]))

    for phase, role in ROLE_SLOTS:
        if phase not in phases:
            continue
        roster = dh.list_organisations(phase, role)
        if smoke:
            roster = roster[:1]
        meta["rosters"][(phase, role)] = roster
        log.info("[meta] roster %s/%s: %d orgs", phase, role, len(roster))
    # confirm the open-data client roster is still empty (documented asymmetry)
    if "open-data" in phases:
        od_clients = dh.list_organisations("open-data", "client")
        if od_clients:
            log.warning("[meta] open-data now has %d client orgs — roster asymmetry changed!",
                        len(od_clients))
        else:
            log.info("[meta] open-data client roster empty (expected: no receiver identity)")

    # NOTE: we deliberately do NOT use axis=endpoint to measure catalog volumes —
    # aggregate axes are capped at 20 rows (dh.AGGREGATE_AXIS_ROW_CAP), so it would
    # silently miss most of a 74-endpoint catalog. Catalog volumes are summed from
    # the `national` stage instead, which enumerates every endpoint explicitly.

    (raw_dir / "meta_snapshot.json").write_text(
        json.dumps({"apis": meta["apis"],
                    "endpoints": meta["endpoints"],
                    "rosters": {f"{p}/{r}": v for (p, r), v in meta["rosters"].items()}},
                   ensure_ascii=False, indent=1),
        encoding="utf-8")
    return meta


# --------------------------------------------------------------------------- #
# per-institution stages (async)
# --------------------------------------------------------------------------- #
async def _org_batch(session, sem, store: ShardStore, key: str, axis: str,
                     phase: str, role: str, batch: list[dict], dates: list[str]) -> bool:
    """Fetch one axis for a batch of orgs; write the shard only if ALL succeed."""
    rows_out: list[dict] = []
    raw_out: list[dict] = []
    failed = False

    async def one(org: dict):
        nonlocal failed
        payload = dh.api_requests_payload(axis, phase, role=role, **_org_filter(role, org["org_id"]))
        try:
            rows = await dh.afetch_chunked(session, sem, payload, dates)
        except dh.FatalPayloadError:
            raise
        except Exception as exc:
            # Log the FIRST failure of each shard immediately: misses are otherwise only
            # visible in _misses.json at the very end, which made a repeated whole-run
            # failure undiagnosable while it was happening (2026-08-06).
            if not failed:
                log.warning("[%s] first miss (%s): %s: %s", key, org["organisation"][:30],
                            type(exc).__name__, str(exc)[:200])
            store.record_miss(key, {**payload, "org": org}, str(exc))
            failed = True
            return
        raw_out.append({"payload": payload, "org": org, "rows": rows})
        for r in rows:
            if axis == "date":
                if r.get("total"):
                    rows_out.append({"date": dh.to_date(r.get("date") or r.get("_id")),
                                     "phase": phase, "role": role,
                                     "org_id": org["org_id"], "organisation": org["organisation"],
                                     "total": r.get("total")})
            elif axis == "status":
                date = dh.to_date(r.get("date") or r.get("_id"))
                for s in (r.get("status") or []):
                    if s.get("count"):
                        rows_out.append({"date": date, "phase": phase, "role": role,
                                         "org_id": org["org_id"], "organisation": org["organisation"],
                                         "status_code": s.get("code"), "count": s.get("count")})
            elif axis == "api":
                if r.get("total"):
                    rows_out.append({"phase": phase, "role": role,
                                     "org_id": org["org_id"], "organisation": org["organisation"],
                                     "api_id": r.get("_id"),
                                     "api_name": r.get("name") or r.get("api"),
                                     "total_alltime": r.get("total")})

    await asyncio.gather(*(one(o) for o in batch))
    if failed:
        return False
    cols = {"date": ["date", "phase", "role", "org_id", "organisation", "total"],
            "status": ["date", "phase", "role", "org_id", "organisation", "status_code", "count"],
            "api": ["phase", "role", "org_id", "organisation", "api_id", "api_name", "total_alltime"]}[axis]
    store.write(key, pd.DataFrame(rows_out, columns=cols), raw_out)
    return True


async def run_org_stages(meta: dict, stages: list[str], store: ShardStore,
                         concurrency: int, dates_by_phase: dict, gate=None) -> list[str]:
    """org / status / apimix — batched per (phase, role); returns failed shard keys."""
    axis_of = {"org": "date", "status": "status", "apimix": "api"}
    prefix_of = {"org": "org_week", "status": "org_status", "apimix": "org_apimix"}
    todo: list[tuple[str, str, str, str, list[dict]]] = []
    for stage in stages:
        axis = axis_of[stage]
        for (phase, role), roster in meta["rosters"].items():
            ordered = sorted(roster, key=lambda o: o["org_id"])
            for k in range(0, len(ordered), BATCH):
                key = f"{prefix_of[stage]}__{phase}__{role}__b{k // BATCH:02d}"
                if store.done(key):
                    continue
                todo.append((key, axis, phase, role, ordered[k:k + BATCH]))
    if not todo:
        log.info("[org-stages] nothing to do (all shards present)")
        return []
    log.info("[org-stages] %d shards to fetch (%d requests)",
             len(todo), sum(len(b[4]) for b in todo))

    failed_keys: list[str] = []
    sem = asyncio.Semaphore(concurrency)
    async with dh.make_async_session(concurrency) as session:
        for i, (key, axis, phase, role, batch) in enumerate(todo, 1):
            if gate:
                await gate.await_ok()          # yield to the machine's priority jobs
            ok = await _org_batch(session, sem, store, key, axis, phase, role, batch,
                                  dates_by_phase[phase])
            if not ok:
                failed_keys.append(key)
            if i % 5 == 0 or i == len(todo):
                log.info("  [org-stages] %d/%d shards (%d failed) | %s",
                         i, len(todo), len(failed_keys), gate.status() if gate else "")
        # one sequential batch-level retry pass over failures
        if failed_keys:
            log.warning("[org-stages] retry pass over %d failed shards", len(failed_keys))
            store.misses = []
            still: list[str] = []
            retry_sem = asyncio.Semaphore(2)
            for key, axis, phase, role, batch in todo:
                if key not in failed_keys:
                    continue
                ok = await _org_batch(session, retry_sem, store, key, axis, phase, role, batch,
                                      dates_by_phase[phase])
                if not ok:
                    still.append(key)
            failed_keys = still
    return failed_keys


# --------------------------------------------------------------------------- #
# national stage (async): api-filtered + endpoint-filtered weekly series
# --------------------------------------------------------------------------- #
async def run_national(meta: dict, store: ShardStore, concurrency: int,
                       dates_by_phase: dict, smoke: bool, gate=None) -> list[str]:
    failed: list[str] = []
    sem = asyncio.Semaphore(concurrency)
    async with dh.make_async_session(concurrency) as session:
        # --- of_api_week: one axis=date + apis:[id] call per (phase, api) --- #
        for phase, apis in meta["apis"].items():
            use = apis[:1] if smoke else apis
            key = f"api_week__{phase}"
            if store.done(key):
                continue
            if gate:
                await gate.await_ok()
            rows_out, raw_out, bad = [], [], False
            for a in use:
                payload = dh.api_requests_payload("date", phase, apis=[a["_id"]])
                try:
                    rows = await dh.afetch_chunked(session, sem, payload, dates_by_phase[phase])
                except dh.FatalPayloadError:
                    raise
                except Exception as exc:
                    store.record_miss(key, payload, str(exc))
                    bad = True
                    continue
                raw_out.append({"payload": payload, "rows": rows})
                for r in rows:
                    if r.get("total"):
                        rows_out.append({"date": dh.to_date(r.get("date") or r.get("_id")),
                                         "phase": phase, "api_id": a["_id"],
                                         "api_name": a.get("name") or a.get("label"),
                                         "total": r.get("total")})
            if bad:
                failed.append(key)
            else:
                store.write(key, pd.DataFrame(
                    rows_out, columns=["date", "phase", "api_id", "api_name", "total"]), raw_out)
            log.info("[national] %s api panel: %d rows", phase, len(rows_out))

        # --- of_endpoint_week: axis=date + role + endpoints:[eid] ----------- #
        for phase, role in ROLE_SLOTS:
            if phase not in meta["endpoints"]:
                continue
            eps = meta["endpoints"][phase]
            use = eps[:1] if smoke else eps
            for k in range(0, len(use), BATCH):
                key = f"ep_week__{phase}__{role}__b{k // BATCH:02d}"
                if store.done(key):
                    continue
                if gate:
                    await gate.await_ok()
                rows_out, raw_out, bad = [], [], False

                async def one_ep(ep, _phase=phase, _role=role, _key=key):
                    nonlocal bad
                    payload = dh.api_requests_payload("date", _phase, role=_role,
                                                      endpoints=[int(ep["_id"])])
                    try:
                        rows = await dh.afetch_chunked(session, sem, payload,
                                                       dates_by_phase[_phase])
                    except dh.FatalPayloadError:
                        raise
                    except Exception as exc:
                        store.record_miss(_key, payload, str(exc))
                        bad = True
                        return
                    raw_out.append({"payload": payload, "rows": rows})
                    for r in rows:
                        if r.get("total"):
                            rows_out.append({"date": dh.to_date(r.get("date") or r.get("_id")),
                                             "phase": _phase, "role": _role,
                                             "endpoint_id": int(ep["_id"]),
                                             "endpoint": ep.get("label"),
                                             "api_group": ep.get("group"),
                                             "total": r.get("total")})

                await asyncio.gather(*(one_ep(e) for e in use[k:k + BATCH]))
                if bad:
                    failed.append(key)
                else:
                    store.write(key, pd.DataFrame(
                        rows_out, columns=["date", "phase", "role", "endpoint_id",
                                           "endpoint", "api_group", "total"]), raw_out)
            log.info("[national] %s/%s endpoint panel done (%d endpoints)", phase, role, len(use))
    return failed


# --------------------------------------------------------------------------- #
# catalog (offline)
# --------------------------------------------------------------------------- #
def build_catalog(meta: dict, store: ShardStore) -> pd.DataFrame:
    """Endpoint catalog: id, family, semantics, all-time volume, rank.

    Volumes are summed from the `national` stage shards (which enumerate every
    endpoint explicitly), NOT from an axis=endpoint call — that axis is capped at
    20 rows and would leave most of the catalog at zero.
    """
    ep_panel = store.load_all("ep_week__*")
    if ep_panel.empty:
        log.warning("[catalog] no national endpoint panel yet — volumes will be 0 "
                    "(run the 'national' stage first)")
        vols: dict = {}
    else:
        srv = ep_panel[ep_panel["role"] == "server"]
        use = srv if not srv.empty else ep_panel
        vols = (use.groupby(["phase", "endpoint_id"])["total"].sum().to_dict())

    rows = []
    for phase, eps in meta["endpoints"].items():
        vol = {eid: v for (ph, eid), v in vols.items() if ph == phase}
        for ep in eps:
            eid = int(ep["_id"])
            cat, credit = classify_endpoint(ep.get("label", ""), ep.get("group", ""), phase)
            rows.append({"phase": phase, "endpoint_id": eid,
                         "endpoint_label": ep.get("label"), "api_id": ep.get("value"),
                         "api_group": ep.get("group"), "semantic_category": cat,
                         "credit_relevant": credit, "alltime_total": vol.get(eid, 0)})
    df = pd.DataFrame(rows)
    df["rank_in_phase"] = (df.groupby("phase")["alltime_total"]
                           .rank(ascending=False, method="min").astype(int))
    return df.sort_values(["phase", "rank_in_phase"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def assemble(store: ShardStore, stages: list[str]) -> None:
    if "org" in stages:
        df = store.load_all("org_week__*")
        if not df.empty:
            atomic_write_outputs(df, paths.PROCESSED, "of_org_week",
                                 ["phase", "role", "date", "org_id"], log,
                                 backup_suffix=BACKUP_SUFFIX)
    if "status" in stages:
        df = store.load_all("org_status__*")
        if not df.empty:
            atomic_write_outputs(df, paths.PROCESSED, "of_org_status_week",
                                 ["phase", "role", "date", "org_id", "status_code"], log)
    if "apimix" in stages:
        df = store.load_all("org_apimix__*")
        if not df.empty:
            tot = df.groupby(["phase", "role", "org_id"])["total_alltime"].transform("sum")
            df["share_within_org"] = df["total_alltime"] / tot
            atomic_write_outputs(df, paths.PROCESSED, "of_org_api_mix",
                                 ["phase", "role", "org_id", "total_alltime"], log)
    if "national" in stages:
        df = store.load_all("api_week__*")
        if not df.empty:
            atomic_write_outputs(df, paths.PROCESSED, "of_api_week",
                                 ["phase", "date", "api_id"], log, backup_suffix=BACKUP_SUFFIX)
        df = store.load_all("ep_week__*")
        if not df.empty:
            atomic_write_outputs(df, paths.PROCESSED, "of_endpoint_week",
                                 ["phase", "role", "date", "endpoint_id"], log,
                                 backup_suffix=BACKUP_SUFFIX)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Untruncated per-institution dashboard panels (Phase C).")
    ap.add_argument("--phases", nargs="*", default=list(dh.PHASES))
    ap.add_argument("--stages", default=",".join(ALL_STAGES),
                    help=f"comma list among {ALL_STAGES}")
    ap.add_argument("--concurrency", type=int, default=3,
                    help="in-flight requests. With --max-rps binding, extra concurrency "
                         "buys NO throughput and only raises instantaneous server load; "
                         "conc 2 measured FASTER than 4 (fewer 504 retries).")
    ap.add_argument("--start", default=None, help="grid start YYYY-MM-DD (default 2022-01-01)")
    ap.add_argument("--dry-run", action="store_true", help="print the request plan and exit")
    ap.add_argument("--smoke", action="store_true",
                    help="1 org / 1 api / 1 endpoint per slot; separate parts dir; no final outputs")
    ap.add_argument("--fresh", action="store_true", help="discard existing shards first")
    ap.add_argument("--max-miss", type=int, default=0)
    ap.add_argument("--max-rps", type=float, default=dh.DEFAULT_MAX_RPS,
                    help="process-wide request-rate ceiling (0 disables). The dashboard's "
                         "CloudFront WAF blocked a ~8 req/s run on 2026-08-06; keep this low.")
    add_resource_args(ap)
    args = ap.parse_args()
    stages = [s for s in args.stages.split(",") if s]
    bad = set(stages) - set(ALL_STAGES)
    if bad:
        raise SystemExit(f"unknown stages: {sorted(bad)}")

    _setup_logging()
    dh.set_logger(log)          # WAF/rate warnings must reach the log FILE
    dh.set_rate_limit(args.max_rps)
    log.info("request-rate ceiling: %s req/s", args.max_rps or "unlimited")
    import datetime as _dt
    d0 = _dt.date.fromisoformat(args.start) if args.start else None
    # Per-phase grids: probing back to a common 2022-01-01 added ~50 guaranteed-empty
    # Fridays per entity, which pushed every series from 2 chunks to 3 (+50% requests).
    dates_by_phase = {p: (dh.weekly_fridays(d0) if d0 else dh.phase_fridays(p))
                      for p in args.phases}
    dates = dates_by_phase.get(args.phases[0], dh.weekly_fridays(d0))   # dry-run display only
    parts = paths.PROCESSED / ("_of20_parts_smoke" if args.smoke else "_of20_parts")
    store = ShardStore(parts, paths.RAW / "of_panel" / "s20_responses.jsonl")
    if args.fresh:
        n = store.clear()
        log.info("--fresh: removed %d shards", n)

    if args.dry_run:
        # planning only — no network (see dh.ROSTER_SIZES / CATALOG_SIZES)
        n_org = sum(n for (p, r), n in dh.ROSTER_SIZES.items() if p in args.phases)
        api_req = sum(dh.CATALOG_SIZES[p]["apis"] for p in args.phases)
        ep_req = sum(dh.CATALOG_SIZES[p]["endpoints"] *
                     len([1 for pp, rr in ROLE_SLOTS
                          if pp == p and dh.ROSTER_SIZES[(pp, rr)]]) for p in args.phases)
        # requests = entities x chunks; chunk count differs per phase AND per axis
        n_date = {p: len(dh.chunk_dates(dates_by_phase[p], "date")) for p in args.phases}
        n_heavy = {p: len(dh.chunk_dates(dates_by_phase[p], "status")) for p in args.phases}
        for p in args.phases:
            g = dates_by_phase[p]
            print(f"[dry-run] {p}: {len(g)} Fridays ({g[0][:10]}..{g[-1][:10]}) -> "
                  f"{n_date[p]} date-chunk(s), {n_heavy[p]} heavy-chunk(s)")
        org_req = sum(n * (n_date[p] if "org" in stages else 0) +
                      n * (n_heavy[p] if "status" in stages else 0) +
                      n * (n_heavy[p] if "apimix" in stages else 0)
                      for (p, r), n in dh.ROSTER_SIZES.items() if p in args.phases)
        api_r = sum(dh.CATALOG_SIZES[p]["apis"] * n_date[p] for p in args.phases)
        ep_r = sum(dh.CATALOG_SIZES[p]["endpoints"] * n_date[p] *
                   len([1 for pp, rr in ROLE_SLOTS if pp == p and dh.ROSTER_SIZES[(pp, rr)]])
                   for p in args.phases)
        print(f"[dry-run] org/status/apimix: {org_req} requests")
        print(f"[dry-run] national: {api_r} api + {ep_r} endpoint requests")
        print(f"[dry-run] TOTAL ~{org_req + api_r + ep_r + 17} requests "
              f"(~{(org_req + api_r + ep_r + 17) / 3600:.1f} h at 1 req/s)")
        print(f"[dry-run] shards -> {parts}")
        return

    gate = gate_from_args(args, log)
    gate.wait_ok()                              # don't even start under memory pressure

    meta = fetch_meta(args.phases, args.smoke) if any(
        s in stages for s in ("meta", "org", "status", "apimix", "national", "catalog")) else {}

    failed: list[str] = []
    org_stages = [s for s in stages if s in ("org", "status", "apimix")]
    if org_stages:
        failed += asyncio.run(run_org_stages(meta, org_stages, store, args.concurrency,
                                             dates_by_phase, gate))
    if "national" in stages:
        failed += asyncio.run(run_national(meta, store, args.concurrency,
                                           dates_by_phase, args.smoke, gate))
    log.info("resource courtesy: %s", gate.summary())

    n_miss = store.flush_misses()
    if failed:
        log.error("FAILED shards after retry (%d): %s ... (%d individual misses -> _misses.json)",
                  len(failed), failed[:5], n_miss)
        if len(failed) > args.max_miss:
            raise SystemExit(2)
        log.warning("continuing despite %d failed shards (--max-miss=%d)", len(failed), args.max_miss)

    if "catalog" in stages:
        cat = build_catalog(meta, store)
        ref = paths.DATA_ROOT / "reference"
        ref.mkdir(parents=True, exist_ok=True)
        if args.smoke:
            log.info("[catalog] smoke: %d endpoints classified (not written)", len(cat))
        else:
            cat.to_csv(ref / "of_endpoint_catalog.csv", index=False, encoding="utf-8")
            n_misc = int((cat["semantic_category"] == "misc").sum())
            log.info("wrote of_endpoint_catalog (%d endpoints, %d misc, %d credit-relevant)",
                     len(cat), n_misc, int(cat["credit_relevant"].sum()))

    if args.smoke:
        for pat, min_cols in (("org_week__*", 6), ("org_status__*", 7), ("org_apimix__*", 7),
                              ("api_week__*", 5), ("ep_week__*", 7)):
            df = store.load_all(pat)
            assert df.shape[1] >= min_cols or df.empty, f"smoke: bad shape for {pat}: {df.shape}"
            log.info("[smoke] %s -> %d rows, cols ok", pat, len(df))
        log.info("SMOKE PASSED (shards in %s; final outputs untouched)", parts)
        return

    assemble(store, stages)
    log.info("Done.")


if __name__ == "__main__":
    main()
