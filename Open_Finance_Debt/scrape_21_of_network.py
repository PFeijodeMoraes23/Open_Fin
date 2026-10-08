"""scrape_21_of_network.py — the BILATERAL data-sharing network, weekly.

Author: Pedro Feijo de Moraes

Phase C (DISCOVERY.md) verified that /api/api-requests accepts `transmitters`
and `receivers` TOGETHER: the response is the directed pair volume — who shares
data with whom. This scraper walks the full transmitter x receiver matrix and
pulls each pair's complete weekly history in one axis=date call (`role` is
irrelevant on pair calls — verified).

Coverage: transactional-data (89 x 46 = 4,094 pairs) + payment-initiation
(150 x 60 = 9,000 pairs) ~= 13.1k requests. open-data has NO receiver roster
(unauthenticated data, no receiver identity) and is skipped. Most pairs are
silent — empty responses are DATA (a zero edge), never failures.

Resume: one shard per (phase, transmitter) under processed/_of21_parts/
(46-60 requests each; a shard exists only if all of them succeeded). Raw
responses append to raw/of_panel/s21_responses.jsonl. Failed shards retry once
sequentially; leftover misses -> _misses.json + exit 2 if > --max-miss.

--smoke (~22 requests) is the ONLY remaining use of the 20-row-capped
axis=organisation ranking: for 3 top transmitters x 1 recent week it fetches
the per-transmitter counterparty ranking and re-derives each cell via filtered
pair calls, asserting exact equality and sum consistency — validating the
filter composition before committing to 13k calls.

Outputs (processed/):
    of_pair_week.csv/.parquet   date, phase, transmitter_id, transmitter,
                                receiver_id, receiver, total
    of_pair_totals.csv          phase, transmitter_id, transmitter, receiver_id,
                                receiver, total_alltime, n_weeks, first_date, last_date

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_21_of_network.py
    python Open_Finance_Debt/scrape_21_of_network.py --smoke
    python Open_Finance_Debt/scrape_21_of_network.py --phases transactional-data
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

PAIR_PHASES = ["transactional-data", "payment-initiation"]   # open-data: no receivers
PAIR_COLS = ["date", "phase", "transmitter_id", "transmitter",
             "receiver_id", "receiver", "total"]
log = logging.getLogger("s21")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "network.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _recent_data_week(phase: str) -> str:
    """A recent Friday that certainly has data: latest date in the evolution
    panel if present, else six Fridays back from today."""
    try:
        evo = pd.read_csv(paths.PROCESSED / "api_requests_evolution_panel.csv")
        d = evo.loc[evo["phase"] == phase, "date"].max()
        if isinstance(d, str) and d:
            return f"{d}T00:00:00.000Z"
    except Exception:
        pass
    return dh.weekly_fridays()[-6]


# --------------------------------------------------------------------------- #
# full matrix
# --------------------------------------------------------------------------- #
async def _transmitter_shard(session, sem, store: ShardStore, key: str, phase: str,
                             trans: dict, receivers: list[dict], dates: list[str]) -> bool:
    rows_out: list[dict] = []
    raw_out: list[dict] = []
    failed = False

    async def one(recv: dict):
        nonlocal failed
        payload = dh.api_requests_payload("date", phase,
                                          transmitters=[trans["org_id"]],
                                          receivers=[recv["org_id"]])
        try:
            rows = await dh.afetch_chunked(session, sem, payload, dates)
        except dh.FatalPayloadError:
            raise
        except Exception as exc:
            store.record_miss(key, payload, str(exc))
            failed = True
            return
        raw_out.append({"payload": payload, "rows": rows})
        for r in rows:
            if r.get("total"):
                rows_out.append({"date": dh.to_date(r.get("date") or r.get("_id")),
                                 "phase": phase,
                                 "transmitter_id": trans["org_id"],
                                 "transmitter": trans["organisation"],
                                 "receiver_id": recv["org_id"],
                                 "receiver": recv["organisation"],
                                 "total": r.get("total")})

    await asyncio.gather(*(one(r) for r in receivers))
    if failed:
        return False
    store.write(key, pd.DataFrame(rows_out, columns=PAIR_COLS), raw_out)
    return True


async def run_matrix(rosters: dict, store: ShardStore, concurrency: int,
                     dates_by_phase: dict, gate=None) -> list[str]:
    todo = []
    for phase, (transmitters, receivers) in rosters.items():
        for t in sorted(transmitters, key=lambda o: o["org_id"]):
            key = f"pairs__{phase}__{t['org_id']}"
            if store.done(key):
                continue
            todo.append((key, phase, t, receivers))
    total_req = sum(len(r) for _, _, _, r in todo)
    if not todo:
        log.info("[matrix] nothing to do (all shards present)")
        return []
    log.info("[matrix] %d transmitter shards to fetch (%d pair requests)", len(todo), total_req)

    failed_keys: list[str] = []
    sem = asyncio.Semaphore(concurrency)
    fetched = 0
    async with dh.make_async_session(concurrency) as session:
        for i, (key, phase, t, receivers) in enumerate(todo, 1):
            if gate:
                await gate.await_ok()          # yield to the machine's priority jobs
            ok = await _transmitter_shard(session, sem, store, key, phase, t, receivers,
                                          dates_by_phase[phase])
            if not ok:
                failed_keys.append(key)
            fetched += len(receivers)
            if i % 10 == 0 or i == len(todo):
                log.info("  [matrix] %d/%d transmitters (%d/%d requests, %d failed) | %s",
                         i, len(todo), fetched, total_req, len(failed_keys),
                         gate.status() if gate else "")
        if failed_keys:
            log.warning("[matrix] retry pass over %d failed shards", len(failed_keys))
            store.misses = []
            still: list[str] = []
            retry_sem = asyncio.Semaphore(2)
            for key, phase, t, receivers in todo:
                if key not in failed_keys:
                    continue
                ok = await _transmitter_shard(session, retry_sem, store, key, phase, t, receivers,
                                              dates_by_phase[phase])
                if not ok:
                    still.append(key)
            failed_keys = still
    return failed_keys


# --------------------------------------------------------------------------- #
# --smoke: capped ranking vs filtered pair calls (composition + sum check)
# --------------------------------------------------------------------------- #
async def run_smoke(concurrency: int) -> int:
    phase = "transactional-data"
    week = _recent_data_week(phase)
    log.info("[smoke] phase=%s week=%s", phase, week[:10])
    sem = asyncio.Semaphore(concurrency)
    bad = 0
    async with dh.make_async_session(concurrency) as session:
        top = await dh.apost_json(session, sem, "/api/api-requests",
                                  dh.api_requests_payload("organisation", phase,
                                                          dates=[week], role="server"))
        top = [r for r in top if r.get("_id")][:3]
        if not top:
            log.error("[smoke] no transmitters in the ranking for %s — cannot validate", week[:10])
            return 1
        for t in top:
            counterparties = await dh.apost_json(
                session, sem, "/api/api-requests",
                dh.api_requests_payload("organisation", phase, dates=[week],
                                        role="client", transmitters=[t["_id"]]))
            counterparties = [c for c in counterparties if c.get("_id")]
            log.info("[smoke] %s: %d ranked counterparties", t.get("organisation"), len(counterparties))
            pair_sum = 0
            for c in counterparties[:5]:
                pair = await dh.apost_json(
                    session, sem, "/api/api-requests",
                    dh.api_requests_payload("date", phase, dates=[week],
                                            transmitters=[t["_id"]], receivers=[c["_id"]]))
                got = sum(r.get("total") or 0 for r in pair)
                if got != c.get("total"):
                    log.error("[smoke] MISMATCH %s -> %s: ranking=%s filtered-pair=%s",
                              t.get("organisation"), c.get("organisation"), c.get("total"), got)
                    bad += 1
                else:
                    log.info("[smoke]   %s -> %s: %d OK",
                             t.get("organisation"), c.get("organisation"), got)
                pair_sum += got
            twk = await dh.apost_json(
                session, sem, "/api/api-requests",
                dh.api_requests_payload("date", phase, dates=[week], transmitters=[t["_id"]]))
            t_total = sum(r.get("total") or 0 for r in twk)
            if pair_sum > t_total:
                log.error("[smoke] SUM VIOLATION for %s: sum(pairs)=%d > transmitter total=%d",
                          t.get("organisation"), pair_sum, t_total)
                bad += 1
            else:
                log.info("[smoke] %s: sum(5 pairs)=%d <= weekly total=%d OK",
                         t.get("organisation"), pair_sum, t_total)
    if bad:
        log.error("[smoke] FAILED with %d inconsistencies", bad)
        return 1
    log.info("[smoke] PASSED — filter composition + sums consistent")
    return 0


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Bilateral transmitter x receiver weekly matrix (Phase C).")
    ap.add_argument("--phases", nargs="*", default=PAIR_PHASES,
                    help=f"subset of {PAIR_PHASES} (open-data has no receivers)")
    ap.add_argument("--transmitters", default=None, help="comma list of transmitter UUIDs (subset)")
    ap.add_argument("--concurrency", type=int, default=3,
                    help="in-flight requests. With --max-rps binding, extra concurrency "
                         "buys NO throughput and only raises instantaneous server load; "
                         "conc 2 measured FASTER than 4 (fewer 504 retries).")
    ap.add_argument("--start", default=None, help="grid start YYYY-MM-DD (default 2022-01-01)")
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

    if args.smoke:
        raise SystemExit(asyncio.run(run_smoke(args.concurrency)))

    import datetime as _dt
    d0 = _dt.date.fromisoformat(args.start) if args.start else None
    phases = [p for p in args.phases if p in PAIR_PHASES]
    for p in args.phases:
        if p not in PAIR_PHASES:
            log.warning("phase %s skipped: no receiver roster (no pairs exist)", p)
    # Per-phase grids trimmed to each phase's own data history (see dh.PHASE_DATA_START).
    dates_by_phase = {p: (dh.weekly_fridays(d0) if d0 else dh.phase_fridays(p)) for p in phases}

    if args.dry_run:
        # planning only — no network (see dh.ROSTER_SIZES)
        total = 0
        for phase in phases:
            nt = dh.ROSTER_SIZES[(phase, "server")]
            nr = dh.ROSTER_SIZES[(phase, "client")]
            nc = len(dh.chunk_dates(dates_by_phase[phase], "date"))
            total += nt * nr * nc
            print(f"[dry-run] {phase}: {nt} x {nr} pairs x {nc} chunk(s) "
                  f"({len(dates_by_phase[phase])} Fridays) = {nt * nr * nc} requests "
                  f"({nt} shards)")
        print(f"[dry-run] TOTAL {total} requests -> processed/_of21_parts/")
        return

    rosters: dict = {}
    for phase in phases:
        trans = dh.list_organisations(phase, "server")
        recv = dh.list_organisations(phase, "client")
        if args.transmitters:
            keep = set(args.transmitters.split(","))
            trans = [t for t in trans if t["org_id"] in keep]
        rosters[phase] = (trans, recv)
        log.info("[roster] %s: %d transmitters x %d receivers = %d pairs",
                 phase, len(trans), len(recv), len(trans) * len(recv))

    store = ShardStore(paths.PROCESSED / "_of21_parts",
                       paths.RAW / "of_panel" / "s21_responses.jsonl")
    if args.fresh:
        log.info("--fresh: removed %d shards", store.clear())

    gate = gate_from_args(args, log)
    gate.wait_ok()                              # don't even start under memory pressure
    failed = asyncio.run(run_matrix(rosters, store, args.concurrency, dates_by_phase, gate))
    log.info("resource courtesy: %s", gate.summary())
    n_miss = store.flush_misses()
    if failed:
        log.error("FAILED shards after retry (%d): %s ... (%d individual misses -> _misses.json)",
                  len(failed), failed[:5], n_miss)
        if len(failed) > args.max_miss:
            raise SystemExit(2)
        log.warning("continuing despite %d failed shards (--max-miss=%d)", len(failed), args.max_miss)

    df = store.load_all("pairs__*")
    if df.empty:
        log.error("no pair data assembled")
        raise SystemExit(1)
    atomic_write_outputs(df, paths.PROCESSED, "of_pair_week",
                         ["phase", "transmitter_id", "receiver_id", "date"], log)
    tot = (df.groupby(["phase", "transmitter_id", "transmitter",
                       "receiver_id", "receiver"], as_index=False)
             .agg(total_alltime=("total", "sum"), n_weeks=("date", "nunique"),
                  first_date=("date", "min"), last_date=("date", "max")))
    atomic_write_outputs(tot, paths.PROCESSED, "of_pair_totals",
                         ["phase", "transmitter_id", "receiver_id"], log)
    log.info("network: %d nonzero pair-weeks, %d distinct pairs. Done.",
             len(df), len(tot))


if __name__ == "__main__":
    main()
