"""scrape_23_of_pair_api.py — pair x API joint layer: who sends WHAT to whom.

Author: Pedro Feijo de Moraes

scrape_21 measured the bilateral network (who -> whom, weekly); this scraper adds
the missing product dimension by crossing every REALIZED pair from of_pair_totals
with the API axis of /api/api-requests:

    Tier 1  per pair: axis=api + transmitters=[t] + receivers=[r] over the full
            phase grid -> the pair's all-time API mix (~5.0k pairs). The 20-row
            aggregate-axis cap is NOT binding (<= 15 APIs per phase), and
            afetch_chunked SUMS per-api totals across date chunks, so one call
            per pair yields the exact all-time decomposition.
    Tier 2  per NONZERO tier-1 (pair, api) cell: axis=date + apis=[a] +
            transmitters + receivers -> the cell's weekly history (sparse; upper
            bound ~38k requests, realistically far less). Zero rows dropped.

DATE VINTAGE: the request grids are frozen to EXACTLY the dates present in
of_pair_week per phase (TD ends 2026-06-26) — NOT all Fridays to today. The new
panels therefore reconcile exactly with of_pair_week / of_pair_totals (checks
I/J in check_of_consistency.py) instead of drifting with the dashboard's live
tail. open-data has no receiver roster and is skipped, as in scrape_21.

Resume: one shard per (tier, phase, transmitter) under processed/_of23_parts/
(mix__* / week__*); a shard exists only if every request behind it succeeded.
Raw responses append to raw/of_panel/s23_responses.jsonl. Failed shards retry
once sequentially; leftover misses -> _misses.json + exit 2 if > --max-miss.

--smoke (~20 requests, separate _of23_parts_smoke dir, no final outputs): the
highest-volume TD and PI pairs through BOTH tiers, asserting EXACT equality of
(a) each pair's tier-1 API sum vs of_pair_totals.total_alltime and (b) each
pair's largest-API tier-2 weekly sum vs its tier-1 cell. Prints PASS/FAIL.

Outputs (processed/):
    of_pair_api_mix.csv/.parquet    phase, transmitter_id, transmitter,
                                    receiver_id, receiver, api_id, api_name,
                                    total_alltime, share_within_pair
    of_pair_api_week.csv/.parquet   date, phase, transmitter_id, transmitter,
                                    receiver_id, receiver, api_id, api_name, total

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Competition/scrape_23_of_pair_api.py --smoke
    python Open_Finance_Competition/scrape_23_of_pair_api.py --dry-run
    python Open_Finance_Competition/scrape_23_of_pair_api.py
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths                                             # noqa: E402
from utils import dashboard as dh                                   # noqa: E402
from utils.of_shards import ShardStore, atomic_write_outputs        # noqa: E402
from utils.resource_guard import add_resource_args, gate_from_args  # noqa: E402

import pandas as pd                                                 # noqa: E402

PAIR_PHASES = ["transactional-data", "payment-initiation"]   # open-data: no receivers
MIX_COLS = ["phase", "transmitter_id", "transmitter", "receiver_id", "receiver",
            "api_id", "api_name", "total_alltime"]
WEEK_COLS = ["date", "phase", "transmitter_id", "transmitter", "receiver_id", "receiver",
             "api_id", "api_name", "total"]
log = logging.getLogger("s23")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "pair_api.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _load_processed(name: str) -> pd.DataFrame | None:
    """Load a stored panel, normalising `date` to an ISO string (checker convention)."""
    for ext in (".parquet", ".csv"):
        p = paths.PROCESSED / f"{name}{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            return df
    return None


def _vintage_dates(pair_week: pd.DataFrame, phase: str) -> list[str]:
    """The phase's grid FROZEN to of_pair_week's own vintage, in payload format.

    Using the stored panel's exact date set (not weekly_fridays to today) is what
    makes the pair x API layer reconcile EXACTLY with of_pair_week/of_pair_totals.
    """
    ds = sorted(pair_week.loc[pair_week["phase"] == phase, "date"].dropna().unique())
    return [f"{d}T00:00:00.000Z" for d in ds]


# --------------------------------------------------------------------------- #
# tier 1 — per-pair all-time API mix (axis=api, filtered)
# --------------------------------------------------------------------------- #
async def _mix_shard(session, sem, store: ShardStore, key: str, phase: str,
                     trans: dict, pairs: list[dict], dates: list[str]) -> bool:
    rows_out: list[dict] = []
    raw_out: list[dict] = []
    failed = False

    async def one(pair: dict):
        nonlocal failed
        payload = dh.api_requests_payload("api", phase,
                                          transmitters=[trans["org_id"]],
                                          receivers=[pair["receiver_id"]])
        try:
            # afetch_chunked sums per-api totals across date chunks (aggregate axis).
            rows = await dh.afetch_chunked(session, sem, payload, dates)
        except dh.FatalPayloadError:
            raise
        except Exception as exc:
            if not failed:
                log.warning("[%s] first miss (%s): %s: %s", key, str(pair["receiver"])[:30],
                            type(exc).__name__, str(exc)[:200])
            store.record_miss(key, payload, str(exc))
            failed = True
            return
        raw_out.append({"payload": payload, "rows": rows})
        got = 0
        for r in rows:
            if r.get("total"):
                rows_out.append({"phase": phase,
                                 "transmitter_id": trans["org_id"],
                                 "transmitter": trans["organisation"],
                                 "receiver_id": pair["receiver_id"],
                                 "receiver": pair["receiver"],
                                 "api_id": r.get("_id"),
                                 "api_name": r.get("name") or r.get("api"),
                                 "total_alltime": r.get("total")})
                got += 1
        if not got:
            # A realized pair (nonzero in of_pair_totals) should decompose into >=1 API.
            log.warning("[%s] realized pair %s -> %s returned NO api rows (alltime=%s)",
                        key, trans["organisation"][:30], str(pair["receiver"])[:30],
                        pair.get("total_alltime"))

    await asyncio.gather(*(one(p) for p in pairs))
    if failed:
        return False
    store.write(key, pd.DataFrame(rows_out, columns=MIX_COLS), raw_out)
    return True


# --------------------------------------------------------------------------- #
# tier 2 — weekly history per nonzero (pair, api) cell (axis=date, filtered)
# --------------------------------------------------------------------------- #
async def _week_shard(session, sem, store: ShardStore, key: str, phase: str,
                      trans: dict, cells: list[dict], dates: list[str]) -> bool:
    rows_out: list[dict] = []
    raw_out: list[dict] = []
    failed = False

    async def one(cell: dict):
        nonlocal failed
        payload = dh.api_requests_payload("date", phase, apis=[cell["api_id"]],
                                          transmitters=[trans["org_id"]],
                                          receivers=[cell["receiver_id"]])
        try:
            rows = await dh.afetch_chunked(session, sem, payload, dates)
        except dh.FatalPayloadError:
            raise
        except Exception as exc:
            if not failed:
                log.warning("[%s] first miss (%s / %s): %s: %s", key,
                            str(cell["receiver"])[:30], str(cell["api_name"])[:25],
                            type(exc).__name__, str(exc)[:200])
            store.record_miss(key, payload, str(exc))
            failed = True
            return
        raw_out.append({"payload": payload, "rows": rows})
        for r in rows:
            if r.get("total"):                       # zero rows dropped (absence = zero)
                rows_out.append({"date": dh.to_date(r.get("date") or r.get("_id")),
                                 "phase": phase,
                                 "transmitter_id": trans["org_id"],
                                 "transmitter": trans["organisation"],
                                 "receiver_id": cell["receiver_id"],
                                 "receiver": cell["receiver"],
                                 "api_id": cell["api_id"],
                                 "api_name": cell["api_name"],
                                 "total": r.get("total")})

    await asyncio.gather(*(one(c) for c in cells))
    if failed:
        return False
    store.write(key, pd.DataFrame(rows_out, columns=WEEK_COLS), raw_out)
    return True


# --------------------------------------------------------------------------- #
# shard driver — sequential loop + one sequential retry pass (scrape_21 pattern)
# --------------------------------------------------------------------------- #
async def _run_shards(label: str, todo: list[tuple], shard_fn, store: ShardStore,
                      concurrency: int, gate=None) -> list[str]:
    if not todo:
        log.info("[%s] nothing to do (all shards present)", label)
        return []
    total_req = sum(t[-1] for t in todo)
    log.info("[%s] %d transmitter shards to fetch (%d requests)", label, len(todo), total_req)
    failed_keys: list[str] = []
    fetched = 0
    sem = asyncio.Semaphore(concurrency)
    async with dh.make_async_session(concurrency) as session:
        for i, (key, phase, trans, units, dates, n_req) in enumerate(todo, 1):
            if gate:
                await gate.await_ok()          # yield to the machine's priority jobs
            ok = await shard_fn(session, sem, store, key, phase, trans, units, dates)
            if not ok:
                failed_keys.append(key)
            fetched += n_req
            if i % 10 == 0 or i == len(todo):
                log.info("  [%s] %d/%d transmitters (%d/%d requests, %d failed) | %s",
                         label, i, len(todo), fetched, total_req, len(failed_keys),
                         gate.status() if gate else "")
        if failed_keys:
            log.warning("[%s] retry pass over %d failed shards", label, len(failed_keys))
            # keep misses recorded by OTHER shards/tiers; retried keys start clean
            store.misses = [m for m in store.misses if m["key"] not in failed_keys]
            still: list[str] = []
            retry_sem = asyncio.Semaphore(2)
            for key, phase, trans, units, dates, n_req in todo:
                if key not in failed_keys:
                    continue
                ok = await shard_fn(session, retry_sem, store, key, phase, trans, units, dates)
                if not ok:
                    still.append(key)
            failed_keys = still
    return failed_keys


def _tier1_todo(pair_tot: pd.DataFrame, store: ShardStore, dates_by_phase: dict) -> list[tuple]:
    todo = []
    for (phase, tid, tname), grp in pair_tot.groupby(
            ["phase", "transmitter_id", "transmitter"], sort=True):
        key = f"mix__{phase}__{tid}"
        if store.done(key):
            continue
        dates = dates_by_phase[phase]
        n_req = len(grp) * len(dh.chunk_dates(dates, "api"))
        todo.append((key, phase, {"org_id": tid, "organisation": tname},
                     grp[["receiver_id", "receiver", "total_alltime"]].to_dict("records"),
                     dates, n_req))
    return todo


def _tier2_todo(cells: pd.DataFrame, store: ShardStore, dates_by_phase: dict) -> list[tuple]:
    todo = []
    for (phase, tid, tname), grp in cells.groupby(
            ["phase", "transmitter_id", "transmitter"], sort=True):
        if phase not in dates_by_phase:
            continue                       # shard from a phase not selected this run
        key = f"week__{phase}__{tid}"
        if store.done(key):
            continue
        dates = dates_by_phase[phase]
        n_req = len(grp) * len(dh.chunk_dates(dates, "date"))
        todo.append((key, phase, {"org_id": tid, "organisation": tname},
                     grp[["receiver_id", "receiver", "api_id", "api_name",
                          "total_alltime"]].to_dict("records"),
                     dates, n_req))
    return todo


# --------------------------------------------------------------------------- #
# --smoke: top TD + PI pairs through both tiers, EXACT reconciliation
# --------------------------------------------------------------------------- #
async def run_smoke(store: ShardStore, concurrency: int, pair_tot: pd.DataFrame,
                    dates_by_phase: dict) -> int:
    sem = asyncio.Semaphore(concurrency)
    bad = 0
    picks: list[tuple[str, pd.Series]] = []
    for phase in PAIR_PHASES:
        if phase not in dates_by_phase:
            continue
        sub = pair_tot[pair_tot["phase"] == phase]
        if sub.empty:
            log.error("[smoke] no pairs in of_pair_totals for %s", phase)
            return 1
        picks.append((phase, sub.loc[sub["total_alltime"].idxmax()]))
    async with dh.make_async_session(concurrency) as session:
        for phase, top in picks:
            trans = {"org_id": top["transmitter_id"], "organisation": top["transmitter"]}
            key = f"mix__{phase}__{trans['org_id']}"
            ok = await _mix_shard(session, sem, store, key, phase, trans,
                                  [top.to_dict()], dates_by_phase[phase])
            mix = store.load_all(key) if ok else pd.DataFrame()
            got = int(mix["total_alltime"].sum()) if not mix.empty else 0
            want = int(top["total_alltime"])
            if got != want:
                log.error("[smoke] MIX MISMATCH %s %s -> %s: tier-1 api sum=%d vs "
                          "of_pair_totals=%d", phase, top["transmitter"], top["receiver"],
                          got, want)
                bad += 1
            else:
                log.info("[smoke] %s %s -> %s: tier-1 api sum %d == of_pair_totals OK "
                         "(%d APIs)", phase, top["transmitter"], top["receiver"], got, len(mix))
            if mix.empty:
                continue
            cell = mix.loc[mix["total_alltime"].idxmax()]
            wkey = f"week__{phase}__{trans['org_id']}"
            ok = await _week_shard(session, sem, store, wkey, phase, trans,
                                   [cell.to_dict()], dates_by_phase[phase])
            wk = store.load_all(wkey) if ok else pd.DataFrame()
            wgot = int(wk["total"].sum()) if not wk.empty else 0
            wwant = int(cell["total_alltime"])
            if wgot != wwant:
                log.error("[smoke] WEEK MISMATCH %s largest api %s: tier-2 weekly sum=%d "
                          "vs tier-1 cell=%d", phase, cell["api_name"], wgot, wwant)
                bad += 1
            else:
                log.info("[smoke] %s largest api %s: tier-2 weekly sum %d == tier-1 cell OK",
                         phase, cell["api_name"], wgot)
    if bad:
        log.error("[smoke] FAILED with %d exact-reconciliation violations", bad)
        print("SMOKE FAIL")
        return 1
    log.info("[smoke] PASSED — tier-1 sums match of_pair_totals, tier-2 matches tier-1")
    print("SMOKE PASS")
    return 0


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pair x API joint layer over the realized bilateral pairs (Phase C).")
    ap.add_argument("--phases", nargs="*", default=PAIR_PHASES,
                    help=f"subset of {PAIR_PHASES} (open-data has no receivers)")
    ap.add_argument("--transmitters", default=None,
                    help="comma list of transmitter UUIDs (subset)")
    ap.add_argument("--concurrency", type=int, default=3,
                    help="in-flight requests. With --max-rps binding, extra concurrency "
                         "buys NO throughput and only raises instantaneous server load; "
                         "conc 2 measured FASTER than 4 (fewer 504 retries).")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fresh", action="store_true")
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

    pair_week = _load_processed("of_pair_week")
    pair_tot = _load_processed("of_pair_totals")
    if pair_week is None or pair_tot is None:
        log.error("of_pair_week / of_pair_totals not found in %s — run scrape_21 first",
                  paths.PROCESSED)
        raise SystemExit(1)

    phases = [p for p in args.phases if p in PAIR_PHASES]
    for p in args.phases:
        if p not in PAIR_PHASES:
            log.warning("phase %s skipped: no receiver roster (no pairs exist)", p)
    dates_by_phase = {p: _vintage_dates(pair_week, p) for p in phases}
    for p in phases:
        d = dates_by_phase[p]
        log.info("[vintage] %s: %d Fridays %s..%s (frozen to of_pair_week)",
                 p, len(d), d[0][:10], d[-1][:10])

    pair_tot = pair_tot[pair_tot["phase"].isin(phases)]
    if args.transmitters:
        keep = set(args.transmitters.split(","))
        pair_tot = pair_tot[pair_tot["transmitter_id"].isin(keep)]

    # projected tier-1 request count (the pair list is now final)
    n_t1 = sum(int((pair_tot["phase"] == p).sum()) * len(dh.chunk_dates(dates_by_phase[p], "api"))
               for p in phases)
    n_shards = pair_tot.groupby(["phase", "transmitter_id"]).ngroups
    log.info("[plan] tier 1: %d realized pairs -> %d axis=api requests (%d transmitter shards)",
             len(pair_tot), n_t1, n_shards)

    parts = paths.PROCESSED / ("_of23_parts_smoke" if args.smoke else "_of23_parts")
    store = ShardStore(parts, paths.RAW / "of_panel" / "s23_responses.jsonl")

    if args.smoke:
        store.clear()                       # smoke shards are disposable, never resumed
        raise SystemExit(asyncio.run(run_smoke(store, args.concurrency, pair_tot,
                                               dates_by_phase)))
    if args.fresh:
        log.info("--fresh: removed %d shards", store.clear())

    if args.dry_run:
        # planning only — no network. Tier 2 is bounded by pairs x catalog APIs.
        total = 0
        for p in phases:
            n_pairs = int((pair_tot["phase"] == p).sum())
            nc_api = len(dh.chunk_dates(dates_by_phase[p], "api"))
            nc_date = len(dh.chunk_dates(dates_by_phase[p], "date"))
            t2_cap = n_pairs * dh.CATALOG_SIZES[p]["apis"]
            print(f"[dry-run] {p}: {n_pairs} pairs x {nc_api} chunk(s) = {n_pairs * nc_api} "
                  f"tier-1 requests; tier-2 upper bound {t2_cap} cells x {nc_date} "
                  f"chunk(s) = {t2_cap * nc_date}")
            total += n_pairs * nc_api + t2_cap * nc_date
        print(f"[dry-run] TOTAL upper bound {total} requests -> {parts}")
        return

    gate = gate_from_args(args, log)
    gate.wait_ok()                              # don't even start under memory pressure

    failed = asyncio.run(_run_shards("tier1", _tier1_todo(pair_tot, store, dates_by_phase),
                                     _mix_shard, store, args.concurrency, gate))

    mix = store.load_all("mix__*")
    if mix.empty:
        log.error("no tier-1 mix data assembled")
        raise SystemExit(1)
    cells = mix[mix["total_alltime"] > 0]
    n_t2 = sum(int((cells["phase"] == p).sum()) * len(dh.chunk_dates(dates_by_phase[p], "date"))
               for p in phases)
    log.info("[plan] tier 2: %d nonzero (pair, api) cells -> %d axis=date requests",
             len(cells), n_t2)
    failed += asyncio.run(_run_shards("tier2", _tier2_todo(cells, store, dates_by_phase),
                                      _week_shard, store, args.concurrency, gate))
    log.info("resource courtesy: %s", gate.summary())

    n_miss = store.flush_misses()
    if failed:
        log.error("FAILED shards after retry (%d): %s ... (%d individual misses -> _misses.json)",
                  len(failed), failed[:5], n_miss)
        if len(failed) > args.max_miss:
            raise SystemExit(2)
        log.warning("continuing despite %d failed shards (--max-miss=%d)",
                    len(failed), args.max_miss)

    mixdf = store.load_all("mix__*")
    tot = mixdf.groupby(["phase", "transmitter_id", "receiver_id"])["total_alltime"] \
               .transform("sum")
    mixdf["share_within_pair"] = mixdf["total_alltime"] / tot
    atomic_write_outputs(mixdf, paths.PROCESSED, "of_pair_api_mix",
                         ["phase", "transmitter_id", "receiver_id", "total_alltime"], log)
    wk = store.load_all("week__*")
    if wk.empty:
        log.error("no tier-2 weekly data assembled")
        raise SystemExit(1)
    atomic_write_outputs(wk, paths.PROCESSED, "of_pair_api_week",
                         ["phase", "transmitter_id", "receiver_id", "api_id", "date"], log)
    n_pairs = mixdf.groupby(["phase", "transmitter_id", "receiver_id"]).ngroups
    log.info("pair x API: %d mix rows over %d pairs; %d weekly rows. Done.",
             len(mixdf), n_pairs, len(wk))


if __name__ == "__main__":
    main()
