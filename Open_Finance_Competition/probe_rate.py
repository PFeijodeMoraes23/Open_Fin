"""probe_rate.py — find the best sustainable request rate for THIS network/IP.

Author: Pedro Feijo de Moraes

Run this once from a new location (e.g. home vs the Yale IP) before an overnight
scrape. It ramps the request rate and measures what actually comes back, then
writes the recommended rate to logs/recommended_rate.txt, which
run_overnight_home.cmd reads automatically.

Why not just "raise the rate until we get a 403": throughput is not the same as
attempted rate. The dashboard degrades under load — on 2026-08-06 a 25-org batch
at concurrency 4 finished SLOWER than the same batch at concurrency 2, because
failures triggered retry storms. So this probe scores each level on GOODPUT
(successful requests per second) and error rate, not on whether it survived.

What it measures per level: successes, HTTP 403 (CloudFront WAF rate block),
HTTP 504 (server-side query timeout), other errors, mean/p95 latency, goodput.

Safety: the whole probe issues ~300 requests over ~5 minutes (~1 req/s average),
which is far below the ~2000-per-5-min threshold that a ~8 req/s run tripped. It
aborts the moment it sees a 403 and recommends the last clean level.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Competition/probe_rate.py
    python Open_Finance_Competition/probe_rate.py --rates 1,2,3,4 --per-level 60
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))
from utils import dashboard as dh  # noqa: E402

LOGS = Path(__file__).resolve().parent / "logs"
OUT = LOGS / "recommended_rate.txt"
PHASE = "transactional-data"


async def one_level(session, rate: float, payloads: list[dict], conc: int) -> dict:
    """Fire `payloads` at `rate` req/s and score what actually came back.

    Pacing is done here by staggering each task's start (task i departs at i/rate
    seconds) with the shared limiter DISABLED. That is deliberate: if we let the
    limiter pace us, the stopwatch would start while a coroutine is still queued for
    its slot, so "latency" would just report queue position — it would read ~window/2
    at every rate and could never detect the server slowing down, which is the whole
    point of the probe.
    """
    dh.set_rate_limit(0.0)                       # we pace by departure time instead
    sem = asyncio.Semaphore(conc)
    lat: list[float] = []
    res = {"ok": 0, "403": 0, "504": 0, "other": 0}

    async def one(i, p):
        await asyncio.sleep(i / rate)            # scheduled departure
        t0 = time.monotonic()                    # timer starts at SEND, not at enqueue
        try:
            # single attempt: retries would mask the very degradation we measure
            await dh.apost_json(session, sem, "/api/api-requests", p, max_attempts=1)
            res["ok"] += 1
            lat.append(time.monotonic() - t0)
        except Exception as exc:
            s = str(exc)
            res["403" if "403" in s else "504" if "504" in s else "other"] += 1

    t0 = time.monotonic()
    await asyncio.gather(*(one(i, p) for i, p in enumerate(payloads)))
    el = time.monotonic() - t0
    n = len(payloads)
    return {"rate": rate, "n": n, "elapsed": el,
            "goodput": res["ok"] / el if el else 0.0,
            "err_pct": 100.0 * (n - res["ok"]) / n,
            "mean_ms": 1000 * statistics.mean(lat) if lat else float("nan"),
            "p95_ms": 1000 * (statistics.quantiles(lat, n=20)[18] if len(lat) >= 20
                              else max(lat) if lat else float("nan")),
            **res}


async def main() -> None:
    ap = argparse.ArgumentParser(description="Find the best sustainable request rate.")
    ap.add_argument("--rates", default="1,2,3,4,5")
    ap.add_argument("--per-level", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--settle", type=float, default=30.0,
                    help="idle seconds between levels so one level's load does not "
                         "contaminate the next (the WAF window is ~5 min)")
    args = ap.parse_args()
    rates = [float(r) for r in args.rates.split(",")]

    print("Building realistic stage-8 payloads (bilateral pair queries)...", flush=True)
    trans = dh.list_organisations(PHASE, "server")
    recv = dh.list_organisations(PHASE, "client")
    grid = dh.phase_fridays(PHASE)
    chunk = dh.chunk_dates(grid, "date")[0]          # chunk 60 — do NOT change
    payloads = []
    for i in range(args.per_level):
        t = trans[i % len(trans)]
        r = recv[(i * 7) % len(recv)]                 # spread pairs around
        payloads.append(dh.api_requests_payload(
            "date", PHASE, dates=chunk,
            transmitters=[t["org_id"]], receivers=[r["org_id"]]))
    print(f"  {len(trans)} transmitters x {len(recv)} receivers, chunk={len(chunk)} dates\n",
          flush=True)

    print(f"{'rate':>5} {'ok':>4} {'403':>4} {'504':>4} {'oth':>4} "
          f"{'err%':>6} {'goodput':>8} {'mean':>7} {'p95':>7}")
    print("-" * 60)
    rows = []
    async with dh.make_async_session(args.concurrency) as session:
        for i, rate in enumerate(rates):
            r = await one_level(session, rate, payloads, args.concurrency)
            rows.append(r)
            print(f"{r['rate']:5.1f} {r['ok']:4d} {r['403']:4d} {r['504']:4d} {r['other']:4d} "
                  f"{r['err_pct']:5.1f}% {r['goodput']:7.2f}/s {r['mean_ms']:6.0f}ms "
                  f"{r['p95_ms']:6.0f}ms", flush=True)
            if r["403"]:
                print("\n  !! HTTP 403 = CloudFront WAF rate block. Stopping the ramp here.",
                      flush=True)
                break
            if i + 1 < len(rates):
                await asyncio.sleep(args.settle)

    # --- recommendation ------------------------------------------------- #
    # HARD CEILING, set from SUSTAINED observations — not from this probe.
    # This probe measures whether the SERVER strains (latency, 504s); it cannot
    # measure the WAF, whose rule counts over a ~5-minute window, because each level
    # here is only ~50 requests over 10-25 s. It happily reported zero errors and flat
    # ~220 ms latency all the way to 6 req/s.
    #
    # What actually happened when those rates were held for real:
    #     1 req/s (300/window)  - clean for 81 min          (stage 7, 2026-08-06)
    #     2 req/s (600/window)  - clean for 45+ min         (stage 8, 2026-08-07)
    #     4 req/s (1200/window) - HTTP 403 after 5 MINUTES  (stage 8, 2026-08-07)
    #     8 req/s (2400/window) - HTTP 403 after ~55 min    (2026-08-06)
    #
    # 4.0 was my earlier guess and it failed almost immediately. Do not raise this
    # without a SUSTAINED (>30 min) clean run at the higher rate to justify it.
    SAFE_CEILING = 2.0
    clean = [r for r in rows if r["err_pct"] == 0.0]
    if not clean:
        best = min(rows, key=lambda r: r["err_pct"])
        rec = max(0.5, best["rate"] / 2)
        why = f"no level was error-free; halving the least-bad level ({best['rate']}/s)"
    else:
        peak = max(r["goodput"] for r in clean)
        # highest error-free rate whose goodput is within 10% of the best seen —
        # i.e. do not pay in errors or latency for throughput we do not actually get
        viable = [r for r in clean if r["goodput"] >= 0.90 * peak]
        pick = max(viable, key=lambda r: r["rate"])
        rec = min(pick["rate"], SAFE_CEILING)
        why = (f"highest error-free level whose goodput ({pick['goodput']:.2f}/s) is "
               f"within 10% of the best observed ({peak:.2f}/s)")
        if pick["rate"] > SAFE_CEILING:
            why += (f"; CAPPED from {pick['rate']:.1f} to the {SAFE_CEILING:.1f} safety "
                    f"ceiling — short bursts cannot test the WAF's 5-min window")

    LOGS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(f"{rec:.1f}\n", encoding="utf-8")
    print(f"\nRECOMMENDED --max-rps {rec:.1f}\n  reason: {why}")
    print(f"  written to {OUT}")
    est = 109_088 / rec / 3600
    print(f"  at this rate, stages 8+9 (~109k requests) take ~{est:.1f} h")


if __name__ == "__main__":
    asyncio.run(main())
