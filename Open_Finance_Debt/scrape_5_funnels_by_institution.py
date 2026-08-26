"""scrape_5_funnels_by_institution.py — Phase D: PER-INSTITUTION conversion funnels.

Author: Pedro Feijo de Moraes

``scrape_4_funnels`` pulls the four funnel Server Actions with their
``correlations:[{client,server}]`` slot UNSET, i.e. the national series. Phase D
(DISCOVERY.md, verified live 2026-08-26) established that the slot is a real
(receiver, transmitter) filter honoured server-side: fill ``server`` with an
organisation UUID and you get that transmitter's own conversion series, and the
response echoes a ``serverName`` the national reply never carries.

This script pulls the INSTITUTION-LEVEL cut of all four funnels:

    consents / receivers      client slot   each receiver's intent -> consent rate
    consents / transmitters   server slot   each transmitter's conversion
    payment  / payments       server slot   each account holder's payment conversion
    payment  / automatic-payments  server slot   idem, recurring pix

The BILATERAL cut (both slots filled) is deliberately out of scope: it is
thousands of dyads and, more importantly, a bilateral "rate" is not a share —
one probed pair-week came back at 1.5531 because numerator and denominator are
attributed to different weeks. Institution-level rates stay inside [0, 1].

Mechanics that shape the design (all verified live, see DISCOVERY.md §Phase D)
-----------------------------------------------------------------------------
* **Batching.** The client bundle sends up to 5 correlations per body and the
  server answers with one object PER correlation, so institutions are pulled 5 at
  a time: ~88 requests instead of ~436.
* **Response order is NOT request order.** A probe asking for
  99PAY, BRADESCO, MERCADO PAGO, NUBANK answered 99PAY, MERCADO PAGO, BRADESCO,
  NUBANK. Every series is therefore keyed by the UUID the response ECHOES, never
  by position, and an echoed UUID that was not requested aborts the batch.
* **Silent institutions vanish.** An organisation with no funnel activity gets no
  object at all — a 5-org body can come back with 1. That is data (a rostered
  institution that never converted anything), not an error; those orgs are
  reported in ``funnels_org_coverage``.
* **Filtered series drop zero-activity weeks** (181/186 points against a national
  187), so the panel is ragged. Everything joins on ``date``, never on position.

Resume: shards under ``processed/_of5f_parts/`` (utils/of_shards.py); a shard
exists only if the whole batch parsed and validated, so re-runs skip it. Raw
``text/x-component`` bodies are archived per batch under
``raw/<phase>/funnels_by_org/``.

Outputs (processed/):
    funnels_org_week.csv/.parquet      funnel, variant, role, org_id, org_name, date, rate
    funnels_org_coverage.csv           + n_weeks, first_date, last_date, empty  (per rostered org)

Usage (from Open-Finance/Code/):
    python Open_Finance_Debt/scrape_5_funnels_by_institution.py --max-rps 1.0
    python Open_Finance_Debt/scrape_5_funnels_by_institution.py --dry-run
    python Open_Finance_Debt/scrape_5_funnels_by_institution.py --smoke
    python Open_Finance_Debt/scrape_5_funnels_by_institution.py --series consents-transmitters
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv
    ensure_project_venv(__file__, quiet=True)
except Exception:
    pass
from utils import paths                                       # noqa: E402
from utils import dashboard as dh                             # noqa: E402
from utils.of_shards import ShardStore, atomic_write_outputs  # noqa: E402
from utils.resource_guard import add_resource_args, gate_from_args  # noqa: E402

# Hash discovery is scrape_4's, reused verbatim rather than forked: one place to fix
# when the dashboard's build id rolls. Importing it is a no-op (main() is guarded).
import scrape_4_funnels as s4                                 # noqa: E402

import pandas as pd                                           # noqa: E402

# (funnel, variant, action_route, phase, phase_dir, slot, base_body_without_dates)
# `slot` is the correlations key this series filters on AND the /api/organisations
# role whose roster supplies the UUIDs — they are the same word by construction:
# role=server = transmitter/detentor, role=client = receiver/iniciador.
SERIES = [
    ("consents", "receivers", "/transactional-data/consents-funnel/receivers",
     "transactional-data", "transactional-data", "client",
     {"phase": "transactional-data", "role": "client"}),
    ("consents", "transmitters", "/transactional-data/consents-funnel/transmitters",
     "transactional-data", "transactional-data", "server",
     {"phase": "transactional-data", "role": "server"}),
    ("payment", "payments", "/payment-initiation/payment-funnel/payments",
     "payment-initiation", "payment-initiation", "server",
     {"phase": "payment-initiation", "api": "payments"}),
    ("payment", "automatic-payments", "/payment-initiation/payment-funnel/automatic-payments",
     "payment-initiation", "payment-initiation", "server",
     {"phase": "payment-initiation", "api": "automatic-payments"}),
]

PANEL = "funnels_org_week"
COVERAGE = "funnels_org_coverage"
COLS = ["funnel", "variant", "role", "org_id", "org_name", "date", "rate"]
SORT_COLS = ["funnel", "variant", "org_id", "date"]
KEY_COLS = ["funnel", "variant", "org_id", "date"]
BATCH = 5                      # correlations per body — what the client bundle sends

# Head of one response object. dh.parse_rsc_series() owns the authoritative id/rate
# split; these marks exist only to bound each object's NAME field, and the two are
# cross-checked against each other on every response.
_SERIES_HEAD_RX = re.compile(
    r'\{"client":(?:null|"[0-9a-fA-F-]+")\s*,\s*"server":(?:null|"[0-9a-fA-F-]+")\s*,\s*"rates":')
_NAME_RX = re.compile(r'"(client|server)Name":"((?:[^"\\]|\\.)*)"')

log = logging.getLogger("funnels_org")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "funnels_by_institution.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]
    # scrape_4's hash discovery logs to its own logger; give it our handlers so the
    # "which chunk did the action id come from" trail lands in this run's log FILE.
    s4.log.setLevel(logging.INFO)
    s4.log.handlers[:] = [fh, ch]


class BatchIntegrityError(RuntimeError):
    """The response does not correspond to the correlations we asked for."""


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def split_named_series(text: str) -> list[dict]:
    """One entry per response object: ``{client, server, slot, name, rates}``.

    ``dh.parse_rsc_series`` gives the id/rate split; this adds the ``*Name`` the
    server resolves from the UUID (free provenance, and a check that the filter
    was applied at all). Any disagreement between the two scans is fatal — a
    half-understood RSC body must never become panel rows.
    """
    marks = [m.start() for m in _SERIES_HEAD_RX.finditer(text)]
    base = dh.parse_rsc_series(text)
    if not marks:
        # dh falls back to one unlabelled series when the body carries no
        # correlation markers. For a FILTERED request that means the filter was
        # dropped and we are looking at the national series — never store it.
        if base and base[0]["rates"]:
            raise BatchIntegrityError(
                f"response carries {len(base[0]['rates'])} rates but no correlation markers "
                "— the organisation filter was not applied")
        return []
    if len(marks) != len(base):
        raise BatchIntegrityError(
            f"parser disagreement: {len(marks)} object heads vs {len(base)} parsed series")

    names = [(m.start(), m.group(1), m.group(2)) for m in _NAME_RX.finditer(text)]
    out = []
    for i, s in enumerate(base):
        lo = marks[i]
        hi = marks[i + 1] if i + 1 < len(marks) else len(text)
        here = [(slot, val) for pos, slot, val in names if lo <= pos < hi]
        if len(here) > 1:
            raise BatchIntegrityError(f"object {i} carries {len(here)} name fields: {here}")
        slot, raw_name = here[0] if here else (None, None)
        try:
            name = json.loads(f'"{raw_name}"') if raw_name is not None else None
        except Exception:
            name = raw_name
        out.append({"client": s["client"], "server": s["server"],
                    "slot": slot, "name": name, "rates": s["rates"]})
    return out


def validate_batch(series: list[dict], slot: str, requested: dict) -> None:
    """Fail loudly on anything that means the response is not ours.

    ``requested`` maps org_id -> roster label for the orgs in THIS body. The
    dangerous failure is silent cross-contamination between batches, so an id we
    did not ask for, a filled second slot, or a repeated id all abort the batch
    rather than being written.
    """
    other = "server" if slot == "client" else "client"
    seen: set[str] = set()
    for s in series:
        oid = s[slot]
        if oid is None:
            raise BatchIntegrityError(
                f"response object has a null {slot!r} — the filter was not applied "
                f"(client={s['client']}, server={s['server']})")
        if s[other] is not None:
            raise BatchIntegrityError(
                f"response object filled BOTH slots (client={s['client']}, "
                f"server={s['server']}) — this is a bilateral series, not per-institution")
        if oid not in requested:
            raise BatchIntegrityError(
                f"response echoes {slot}={oid} ({s['name']!r}) which this body did NOT "
                f"request — batching bug; requested {sorted(requested)}")
        if oid in seen:
            raise BatchIntegrityError(f"response repeats {slot}={oid} ({s['name']!r})")
        seen.add(oid)
        if s["slot"] is not None and s["slot"] != slot:
            raise BatchIntegrityError(
                f"{oid} came back with a {s['slot']}Name on a {slot}-filtered pull")


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def _archive_rsc(phase_dir: str, key: str, bodies: list[str]) -> Path:
    """Keep the RAW text/x-component body next to the parsed shard, as scrape_4 does."""
    out_dir = paths.RAW / phase_dir / "funnels_by_org"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{key}.rsc.txt"
    body = bodies[0] if len(bodies) == 1 else "".join(
        f"===== chunk {i + 1}/{len(bodies)} =====\n{b}\n" for i, b in enumerate(bodies))
    path.write_text(body, encoding="utf-8")
    return path


def fetch_batch(route: str, action_hash: str, base: dict, slot: str,
                orgs: list[dict], dates: list[str]) -> tuple[dict, list[str]]:
    """POST one batch of <=BATCH organisations; returns ({org_id: series}, raw bodies).

    The date grid is chunked at ``dh.ACTION_MAX_DATES`` (both phase grids fit in one
    body today; this keeps working past the ~250-date cap around 2027). Chunks are
    merged per org on DATE — never by position, because filtered series drop
    zero-activity weeks and no two orgs share a length.
    """
    requested = {o["org_id"]: o["organisation"] for o in orgs}
    corr = [{"client": o["org_id"] if slot == "client" else None,
             "server": o["org_id"] if slot == "server" else None} for o in orgs]
    chunks = [dates[i:i + dh.ACTION_MAX_DATES]
              for i in range(0, len(dates), dh.ACTION_MAX_DATES)] or [[]]

    merged: dict[str, dict] = {}
    bodies: list[str] = []
    for chunk in chunks:
        body = [dict(base, correlations=corr, dates=dh.dates_as_rsc(chunk))]
        text = dh.post_action(route, action_hash, body)
        bodies.append(text)
        series = split_named_series(text)
        validate_batch(series, slot, requested)
        for s in series:
            oid = s[slot]
            slotname = merged.setdefault(oid, {"name": s["name"], "rates": {}})
            if s["name"] and slotname["name"] and s["name"] != slotname["name"]:
                raise BatchIntegrityError(
                    f"{oid} named {slotname['name']!r} in one chunk and {s['name']!r} in another")
            slotname["name"] = slotname["name"] or s["name"]
            for r in s["rates"]:
                slotname["rates"][r["date"]] = r["rate"]
    return merged, bodies


def run_series(action_hash: str, store: ShardStore, rosters: dict, grids: dict,
               selected: list[tuple], batch_size: int, gate=None) -> tuple[list[str], int]:
    """Fetch every selected series, batch by batch. Returns (failed keys, requests made)."""
    todo: list[tuple] = []
    for funnel, variant, route, phase, phase_dir, slot, base in selected:
        roster = rosters[(phase, slot)]
        for k in range(0, len(roster), batch_size):
            key = f"{funnel}__{variant}__b{k // batch_size:02d}"
            if store.done(key):
                continue
            todo.append((key, funnel, variant, route, phase, phase_dir, slot, base,
                         roster[k:k + batch_size]))
    if not todo:
        log.info("nothing to do — every shard is already present")
        return [], 0
    log.info("%d batch(es) to fetch (%d institutions, ~%d request(s))",
             len(todo), sum(len(t[-1]) for t in todo), len(todo))

    failed: list[str] = []
    n_req = 0
    for i, (key, funnel, variant, route, phase, phase_dir, slot, base, orgs) in enumerate(todo, 1):
        if gate:
            gate.wait_ok()
        try:
            merged, bodies = fetch_batch(route, action_hash, base, slot, orgs, grids[phase])
        except BatchIntegrityError:
            raise                                   # never retried: it is a logic bug
        except Exception as exc:
            log.warning("[%s] miss (%s): %s", key, type(exc).__name__, str(exc)[:200])
            store.record_miss(key, {"route": route, "orgs": [o["org_id"] for o in orgs]}, str(exc))
            failed.append(key)
            continue
        n_req += len(bodies)
        rsc_path = _archive_rsc(phase_dir, key, bodies)

        rows = []
        for org in orgs:
            got = merged.get(org["org_id"])
            if not got:
                continue                            # silent institution — real, not an error
            for date, rate in sorted(got["rates"].items()):
                rows.append({"funnel": funnel, "variant": variant, "role": slot,
                             "org_id": org["org_id"],
                             "org_name": got["name"] or org["organisation"],
                             "date": dh.to_date(date), "rate": rate})
        store.write(key, pd.DataFrame(rows, columns=COLS),
                    [{"route": route, "slot": slot,
                      "requested": [o["org_id"] for o in orgs],
                      "returned": sorted(merged), "n_rows": len(rows),
                      "rsc": str(rsc_path.relative_to(paths.RAW))}])
        log.info("  [%d/%d] %s: %d/%d institutions returned a series, %d rows",
                 i, len(todo), key, len(merged), len(orgs), len(rows))
    return failed, n_req


# --------------------------------------------------------------------------- #
# Validation + assembly
# --------------------------------------------------------------------------- #
def panel_complaints(df: pd.DataFrame) -> list[str]:
    """Structural checks. An INSTITUTION-level conversion rate is a share in [0,1].

    (A BILATERAL one is not — one probed pair-week returned 1.5531 — which is why
    that cut is out of scope here rather than clipped into shape.)
    """
    out = []
    if df["rate"].isna().any():
        out.append(f"{int(df['rate'].isna().sum())} NaN rate(s)")
    bad = df[(df["rate"] < 0) | (df["rate"] > 1)]
    if len(bad):
        r = bad.iloc[0]
        out.append(f"{len(bad)} rate(s) outside [0,1] (e.g. {r['org_name']} "
                   f"{r['funnel']}/{r['variant']} {r['date']} = {r['rate']})")
    if df["date"].isna().any():
        out.append(f"{int(df['date'].isna().sum())} unparseable date(s)")
    dups = int(df.duplicated(KEY_COLS).sum())
    if dups:
        out.append(f"{dups} duplicated {tuple(KEY_COLS)} row(s)")
    n_names = int(df["org_name"].isna().sum() | 0)
    if n_names:
        out.append(f"{n_names} row(s) without an org_name")
    return out


def coverage_frame(df: pd.DataFrame, rosters: dict, selected: list[tuple]) -> pd.DataFrame:
    """One row per ROSTERED institution per series, including the silent ones."""
    rows = []
    if df.empty:
        got = {}
    else:
        g = df.groupby(["funnel", "variant", "org_id"])["date"]
        got = {k: (int(v), str(mn), str(mx)) for k, v, mn, mx in
               zip(g.size().index, g.size().values, g.min().values, g.max().values)}
    for funnel, variant, _route, phase, _pd_, slot, _base in selected:
        for org in rosters[(phase, slot)]:
            n, first, last = got.get((funnel, variant, org["org_id"]), (0, None, None))
            rows.append({"funnel": funnel, "variant": variant, "role": slot,
                         "org_id": org["org_id"], "org_name": org["organisation"],
                         "n_weeks": n, "first_date": first, "last_date": last,
                         "empty": n == 0})
    return pd.DataFrame(rows)


def _load_existing() -> pd.DataFrame | None:
    path = paths.PROCESSED / f"{PANEL}.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        log.warning("could not read the existing panel (%s); shrink guard disabled", exc)
        return None


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Per-institution Open Finance Brasil conversion funnels (Phase D).")
    ap.add_argument("--hash", default=None, help="next-action hash (skips discovery)")
    ap.add_argument("--no-http-hash", action="store_true",
                    help="skip plain-HTTP hash discovery and go straight to the browser")
    ap.add_argument("--no-browser", action="store_true",
                    help="never launch Playwright (fail if the HTTP hash path does not work)")
    ap.add_argument("--max-chunk-probes", type=int, default=8,
                    help="how many client chunks the HTTP hash path may GET")
    ap.add_argument("--series", default="",
                    help="comma list of <funnel>-<variant> to pull (default: all four)")
    ap.add_argument("--batch", type=int, default=BATCH,
                    help="institutions per request; the client bundle sends 5")
    ap.add_argument("--smoke", action="store_true",
                    help="2 batches per series into a separate parts dir; no final outputs")
    ap.add_argument("--fresh", action="store_true", help="discard existing shards first")
    ap.add_argument("--max-miss", type=int, default=0,
                    help="tolerated failed batches after the retry pass")
    ap.add_argument("--allow-shrink", action="store_true",
                    help="overwrite the panel even if this run has FEWER rows (dangerous)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no network, no writes")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="accepted for runner compatibility; this scraper is serial by design")
    ap.add_argument("--max-rps", type=float, default=1.0,
                    help="process-wide request-rate ceiling (0 disables). The dashboard's "
                         "CloudFront WAF blocked a ~8 req/s run on 2026-08-06 and this "
                         "machine's IP is SHARED; keep this low.")
    add_resource_args(ap)
    args = ap.parse_args()

    if args.batch < 1:
        raise SystemExit("--batch must be >= 1")
    selected = SERIES
    if args.series:
        want = {s.strip() for s in args.series.split(",") if s.strip()}
        selected = [s for s in SERIES if f"{s[0]}-{s[1]}" in want]
        unknown = want - {f"{s[0]}-{s[1]}" for s in SERIES}
        if unknown:
            raise SystemExit(f"unknown series {sorted(unknown)}; "
                             f"choose from {[f'{s[0]}-{s[1]}' for s in SERIES]}")
    if not selected:
        raise SystemExit("no series selected")

    _setup_logging()
    dh.set_logger(log)              # WAF/rate warnings must reach the log FILE
    dh.set_rate_limit(args.max_rps)
    log.info("request-rate ceiling: %s req/s", args.max_rps or "unlimited")

    grids = {phase: dh.phase_fridays(phase) for _f, _v, _r, phase, *_ in selected}
    for phase, dates in sorted(grids.items()):
        log.info("grid %s: %d Fridays %s..%s", phase, len(dates), dates[0][:10], dates[-1][:10])

    parts = paths.PROCESSED / ("_of5f_parts_smoke" if args.smoke else "_of5f_parts")
    store = ShardStore(parts, paths.RAW / "of_funnels" / "s5_responses.jsonl")

    if args.dry_run:
        total = 0
        for funnel, variant, _route, phase, _pd_, slot, _base in selected:
            n = dh.ROSTER_SIZES.get((phase, slot), 0)
            b = max(1, -(-n // args.batch)) * max(1, -(-len(grids[phase]) // dh.ACTION_MAX_DATES))
            total += b
            log.info("[dry-run] %s/%s: %d institutions (%s/%s) -> %d request(s)",
                     funnel, variant, n, phase, slot, b)
        log.info("[dry-run] %d action request(s) + %d roster + up to %d hash probe(s); "
                 "~%.1f min at %.1f req/s; shards -> %s",
                 total, len({(p, s) for _f, _v, _r, p, _d, s, _b in selected}),
                 1 + args.max_chunk_probes, total / max(args.max_rps, 0.01) / 60,
                 args.max_rps, parts)
        return

    if args.fresh:
        log.info("--fresh: removed %d shards", store.clear())

    gate = gate_from_args(args, log=log)
    gate.wait_ok()                              # don't even start under memory pressure

    action_hash, source = s4.resolve_hash(args)
    if not action_hash:
        log.error("Could not obtain the Server Action hash; aborting.")
        raise SystemExit(2)
    log.info("Using next-action hash: %s (via %s)", action_hash, source)

    rosters: dict = {}
    for _f, _v, _r, phase, _d, slot, _b in selected:
        if (phase, slot) in rosters:
            continue
        roster = sorted(dh.list_organisations(phase, slot), key=lambda o: o["org_id"])
        if args.smoke:
            roster = roster[:2 * args.batch]
        rosters[(phase, slot)] = roster
        log.info("roster %s/%s: %d institutions", phase, slot, len(roster))
    raw_dir = paths.RAW / "of_funnels"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "rosters.json").write_text(
        json.dumps({f"{p}/{s}": v for (p, s), v in rosters.items()}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    t0 = time.perf_counter()
    failed, n_req = run_series(action_hash, store, rosters, grids, selected, args.batch, gate)
    if failed:
        log.warning("retry pass over %d failed batch(es)", len(failed))
        store.misses = []
        failed, extra = run_series(action_hash, store, rosters, grids, selected, args.batch, gate)
        n_req += extra
    wall = time.perf_counter() - t0
    log.info("%d action request(s) in %.1f min (%.2f req/s effective) | resource gate: %s",
             n_req, wall / 60, n_req / wall if wall else 0, gate.summary())

    n_miss = store.flush_misses()
    if failed:
        log.error("FAILED batches after retry (%d): %s (%d misses -> _misses.json)",
                  len(failed), failed[:5], n_miss)
        if len(failed) > args.max_miss:
            raise SystemExit(2)
        log.warning("continuing despite %d failed batch(es) (--max-miss=%d)",
                    len(failed), args.max_miss)

    df = store.load_all()
    if df.empty:
        log.error("no per-institution funnel data parsed — refusing to touch %s.csv", PANEL)
        raise SystemExit(3)
    bad = panel_complaints(df)
    if bad:
        log.error("panel failed validation: %s — refusing to write", "; ".join(bad))
        raise SystemExit(3)

    cov = coverage_frame(df, rosters, selected)
    for (funnel, variant), grp in cov.groupby(["funnel", "variant"]):
        log.info("[%s/%s] %d/%d rostered institutions returned a series (%d silent)",
                 funnel, variant, int((~grp["empty"]).sum()), len(grp), int(grp["empty"].sum()))

    if args.smoke:
        assert list(df.columns) == COLS, f"smoke: unexpected columns {list(df.columns)}"
        log.info("SMOKE PASSED: %d rows, %d institutions (shards in %s; outputs untouched)",
                 len(df), df["org_id"].nunique(), parts)
        return

    old = _load_existing()
    if old is not None and len(df) < len(old) and not args.allow_shrink:
        log.error("REFUSING to overwrite %s.csv — %d rows < the existing %d. Re-run "
                  "(a stale hash or a WAF block truncates a pull); pass --allow-shrink "
                  "only if the shrink is genuinely intended.", PANEL, len(df), len(old))
        raise SystemExit(3)

    atomic_write_outputs(df, paths.PROCESSED, PANEL, SORT_COLS, log=log)
    atomic_write_outputs(cov, paths.PROCESSED, COVERAGE,
                         ["funnel", "variant", "org_name"], log=log)
    log.info("panel: %d rows, %d institution-series, %s..%s",
             len(df), df.groupby(["funnel", "variant", "org_id"]).ngroups,
             df["date"].min(), df["date"].max())
    log.info("Done.")


if __name__ == "__main__":
    main()
