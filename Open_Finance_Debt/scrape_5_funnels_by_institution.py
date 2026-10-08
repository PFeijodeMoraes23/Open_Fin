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
one probed pair-week came back at 1.5531, the narrowest filter producing the
worst version of the population mismatch described below. Do not use bilateral
rates at all.

**Institution-level rates are NOT bounded by 1 either.** DISCOVERY.md §Phase D said
they were, but that rested on ONE probed transmitter; the first full run (2026-08-27,
436 institution-series) found the same unbounded behaviour as the bilateral cut,
just rarely: **95 of 18,393 points (0.52%) exceed 1**, worst
BANCO RIBEIRAO PRETO / automatic-payments / 2025-05-30 = 238.5. What the offenders
actually look like:

* **All four series are affected**, including ``consents/transmitters`` — the very cut
  the probe declared clean (24 points, worst UNICRED DO BRASIL 2024-06-07 = 79.85). The
  probe's (0,1) result was the luck of its sample, not a property of the series.
* **They concentrate in ``automatic-payments``** (62 of 95) — the youngest and thinnest
  series — and in 16 of the 74 institutions that return anything at all.
* **They are low-ABSOLUTE-volume institution-weeks**: median own-week volume 40.7k
  against 555.9k for points inside [0,1], a ~14x gap. They are NOT low relative to the
  institution's own history (median own-history volume percentile 0.50 either way) and
  NOT systematically early in a series (median position 0.46 vs 0.51). A small
  denominator AMPLIFIES the excess without causing it: recovering each rate as an
  exact rational puts 18% of the offenders on a denominator of at least 1,000 (max
  11,316; BTG/payments 25,091/11,316 = 2.22), and corr(log rate, log den) = -0.45, so
  the huge excesses need a tiny denominator while the modest 1.0-2.0 ones sit at
  1e2-1e4.

**WHY they exceed 1 — and why it is NOT cross-week attribution (tested 2026-08-27).**
An earlier version of this docstring blamed a numerator and a denominator landing in
different weeks. That was refuted by three independent tests:

1. **Arithmetic impossibility.** The excesses come in persistent RUNS, not blips:
   69.5% of offending points sit inside a run of >= 3 weeks, and
   RECARGAPAY/automatic-payments is above 1 in **40 of its 42 weeks (39 consecutive)**.
   Under ``r_t = N_t / D_{t-1}`` with a true share <= 1, that run needs the denominator
   to grow by **10^10**; UNICRED needs 4.6e5 over 4 weeks and BELVO 1.8e3 over 11.
2. **No compensating dip.** Neighbour rate / series median is 1.00 at t-1, 1.10 at t+1
   and 1.07 at t+-2 — statistically identical to the 1.00 of a placebo drawn around
   random points. A borrowed numerator has to leave a hole; there is none.
3. **Smoothing makes it worse.** Points above 1 go 95 (weekly) -> 107 (2w) -> 108 (3w)
   -> **112 (4w)** -> 123 (8w). No window washes it out and no lag length fits better
   than another; first-difference AR1 is -0.17..+0.02, ordinary noise rather than the
   ~-0.5 a one-week swap implies.

What the excess actually tracks is **how restrictive the filter is**, i.e. the
numerator and the denominator are drawn from populations the correlation filter splits
unequally: **0 of 659 national weekly rates (0%) -> 95 of 18,393 per-institution
(0.52%) -> 1 of 1 probed bilateral pair-weeks (1.55)**. A time lag would show at EVERY
level of aggregation including national; nationally the max rate is 0.903 and nothing
reaches 0.95. Named mechanisms:

* **UNICRED**: its 79.85 week (2024-06-07) coincides with a **40x spike in its own API
  volume** (152k -> 5,175,130) — bulk onboarding/consent migration, where granted
  consents arrive without matching contemporaneous intents at the same UUID.
* **CLOUDWALK**: five consecutive weeks inside a 1.6% band (1.617-1.678) while the
  underlying counts moved ~8x — a fixed multiplier, i.e. a systematically wider
  numerator population, not noise.
* **automatic-payments** (worst series, 2.09% of its institution-weeks): one recurring
  consent authorises many initiations, so a payments FLOW is divided by a
  new-consents FLOW, which is structurally unbounded.

Only ``payment/payments`` could be reconstructed independently (create-initiation over
create-payment-consent endpoint calls, national corr **0.95**); the two consents
funnels have **no API-side counterpart to their numerator** — a consent authorised in
the customer's browser emits no endpoint call — so they are structurally unverifiable.
And nothing enforces the ceiling: the national ``payment/payments`` rate has drifted
**0.22 (2023-06) -> 0.89 (2026-07)**, so expect MORE institutions above 1 at each
refresh, not fewer.

**How a consumer should use these rates.** As an ORDINAL, slow-moving indicator of
conversion posture — never a bounded share, never at weekly frequency. Prefer MEDIANS
over means and a quarter over a week: excluding the >1 weeks moves a series median by
<= 0.086 in every affected series except RECARGAPAY (where >1 IS the regime), but moves
a mean by up to **3.49**. Never feed the rate to anything where the [0,1] reading is
load-bearing (logit/share transforms, ratio decompositions); use within-institution
changes or ranks instead. Do not use bilateral rates at all. And coverage binds first:
**241 of the 436** rostered (funnel, variant, role, institution) slots return nothing,
and **39 of the 195** that do are more than half exact zeros.

So a per-institution weekly "rate" is not reliably a within-cell share. Rates are stored
**VERBATIM — never clipped, never dropped** — and carry an explicit ``rate_gt_1`` flag
column so a consumer can exclude them deliberately; they are also counted per
institution in ``funnels_org_coverage`` (``n_over_one``/``max_rate``). The run aborts
only if they stop being rare (``--max-over-one-pct``), which would mean the series had
stopped being a conversion share at all. A NEGATIVE rate has no such story and is
always fatal.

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
    funnels_org_week.csv/.parquet      funnel, variant, role, org_id, org_name, date,
                                       rate, rate_gt_1
    funnels_org_coverage.csv           + n_weeks, first_date, last_date, empty,
                                       n_over_one, max_rate  (per rostered org)

Usage (from Open-Finance/Code/Open_Fin/):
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
# ``rate_gt_1`` is redundant with ``rate > 1`` and that is the point: it makes the
# known-bad points impossible to consume by accident, and survives a CSV round-trip
# where a float comparison is one silent dtype change away from being wrong.
COLS = ["funnel", "variant", "role", "org_id", "org_name", "date", "rate", "rate_gt_1"]
SORT_COLS = ["funnel", "variant", "org_id", "date"]
KEY_COLS = ["funnel", "variant", "org_id", "date"]
BATCH = 5                      # correlations per body — what the client bundle sends

# --dry-run planning sizes. dh.ROSTER_SIZES is a 2026-08-05 snapshot whose
# ("transactional-data", "server") entry reads 89; the live roster reads 90. Overridden
# here (utils/dashboard.py is shared with the Phase-C scrapers, whose aggregate-row-cap
# notes quote the same 89) so the printed plan matches what the run will really do. The
# live roster is always enumerated at run time -- these numbers never reach the data --
# and run_series() warns when reality drifts from them again.
ROSTER_SIZES = {**dh.ROSTER_SIZES, ("transactional-data", "server"): 90}

# Head of one response object. dh.parse_rsc_series() owns the authoritative id/rate
# split; these marks exist only to bound each object's NAME field, and the two are
# cross-checked against each other on every response.
#
# This MUST mirror dh._SERIES_RX exactly, so the two scans can only ever disagree
# because dh changed. It used to additionally require a literal `{` before "client"
# AND `,"rates":` straight after "server" -- i.e. it hard-coded a KEY ORDER. The live
# order (verified 2026-08-27 on the raw archives below) happens to be
# {client, server, rates, <slot>Name}, so the stricter pattern did match; but
# DISCOVERY.md documents the object as {client, server, clientName, serverName, rates}
# and nothing makes the server keep names last. Under the documented order the old
# pattern matched NOTHING, and split_named_series would then have raised "the
# organisation filter was not applied" on every batch -- blaming the server for a
# parser assumption. The `,"rates":` requirement is kept, but as a per-object check
# inside the object's own window, where key order cannot break it.
_SERIES_HEAD_RX = re.compile(
    r'"client":(?:null|"[0-9a-fA-F-]+")\s*,\s*"server":(?:null|"[0-9a-fA-F-]+")')
_NAME_RX = re.compile(r'"(client|server)Name":"((?:[^"\\]|\\.)*)"')

log = logging.getLogger("funnels_org")


def _fix_mojibake(name: str | None) -> str | None:
    """Undo the latin-1-decoded-UTF-8 mangling in an echoed ``*Name``.

    The action returns ``text/x-component`` with no charset, so ``requests`` applies the
    RFC default for ``text/*`` (ISO-8859-1) and "ITAU UNIBANCO" with its accent arrives
    as ``'ITA\xc3\x9a UNIBANCO'``. The roster, which comes back as real JSON, is clean.
    Round-tripping through latin-1 recovers the original bytes; if it does not decode as
    UTF-8, the name was never mangled and is returned untouched."""
    if not name:
        return name
    try:
        return name.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def _norm_name(name: str | None) -> str:
    """Accent/case/space-insensitive form, for comparing two spellings of one bank."""
    if not name:
        return ""
    import unicodedata
    flat = unicodedata.normalize("NFKD", str(name))
    flat = "".join(c for c in flat if not unicodedata.combining(c))
    return " ".join(flat.upper().split())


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


class _Counter:
    """Requests actually PUT ON THE WIRE, counted before the response is judged.

    Counting returned bodies instead undercounts every failed batch -- exactly when
    an honest request count matters most (a shared-IP WAF budget)."""

    n = 0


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
        if '"rates":' not in text[lo:hi]:
            raise BatchIntegrityError(
                f"object {i} (client={s['client']}, server={s['server']}) carries no "
                "'rates' key")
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
        _Counter.n += 1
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
               selected: list[tuple], batch_size: int, gate=None,
               check_roster: bool = True) -> tuple[list[str], int]:
    """Fetch every selected series, batch by batch. Returns (failed keys, requests made)."""
    todo: list[tuple] = []
    for funnel, variant, route, phase, phase_dir, slot, base in selected:
        roster = rosters[(phase, slot)]
        expected = ROSTER_SIZES.get((phase, slot)) if check_roster else None
        if expected is not None and len(roster) != expected:
            log.warning("roster %s/%s is %d institutions, planning assumed %d "
                        "-- update ROSTER_SIZES", phase, slot, len(roster), expected)
        # The roster SIZE is part of the shard key on purpose. Batches are cut by
        # POSITION out of a roster sorted by org_id, so one institution joining or
        # leaving reshuffles every batch after it. Without this, a resume across a
        # roster change would keep stale shards whose "b03" covered a different set of
        # institutions, and quietly mix two compositions into one panel.
        for k in range(0, len(roster), batch_size):
            key = f"{funnel}__{variant}__n{len(roster):03d}__b{k // batch_size:02d}"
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
    name_gaps: list[tuple] = []
    n_req0 = _Counter.n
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
        rsc_path = _archive_rsc(phase_dir, key, bodies)

        rows = []
        for org in orgs:
            got = merged.get(org["org_id"])
            if not got:
                continue                            # silent institution — real, not an error
            # The server resolved a NAME from the UUID we sent, and we have our own
            # label for that UUID from the roster. They are two independent paths to the
            # same institution, so a disagreement is the loudest available signal that a
            # series got attached to the wrong bank. Panel rows carry the ROSTER label
            # (clean UTF-8, and the same string of_org_week/net_* use); the echoed name
            # is kept in the shard's raw record for provenance.
            echoed = _fix_mojibake(got["name"])
            if echoed and _norm_name(echoed) != _norm_name(org["organisation"]):
                name_gaps.append((org["org_id"], org["organisation"], echoed))
            for date, rate in sorted(got["rates"].items()):
                rows.append({"funnel": funnel, "variant": variant, "role": slot,
                             "org_id": org["org_id"],
                             # ROSTER label, not the echoed one: see _fix_mojibake.
                             "org_name": org["organisation"],
                             "date": dh.to_date(date), "rate": rate,
                             "rate_gt_1": bool(rate > 1)})
        store.write(key, pd.DataFrame(rows, columns=COLS),
                    [{"route": route, "slot": slot,
                      "requested": [o["org_id"] for o in orgs],
                      "returned": sorted(merged), "n_rows": len(rows),
                      "echoed_names": {k: _fix_mojibake(v["name"])
                                       for k, v in merged.items()},
                      "rsc": str(rsc_path.relative_to(paths.RAW))}])
        log.info("  [%d/%d] %s: %d/%d institutions returned a series, %d rows",
                 i, len(todo), key, len(merged), len(orgs), len(rows))
    if name_gaps:
        log.error("%d institution(s) whose echoed name disagrees with the roster label "
                  "— a series may be attached to the WRONG institution: %s",
                  len(name_gaps), name_gaps[:5])
    else:
        log.info("name cross-check: every returned series' echoed name matches the "
                 "roster label for the UUID it was requested under")
    return failed, _Counter.n - n_req0


# --------------------------------------------------------------------------- #
# Validation + assembly
# --------------------------------------------------------------------------- #
def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Restore dtypes across shards before anything compares or sorts them.

    A batch whose five institutions are ALL silent writes a legitimate zero-row shard
    (a fact of this dataset, not an error). Under pandas 3 that shard's all-object
    columns win the concat, so ``rate`` comes back as ``object`` and ``date`` as a mix
    of ``datetime.date`` (parquet shards) and ``str`` (CSV-fallback shards) -- which
    makes the ``sort_values([..., "date"])`` inside atomic_write_outputs raise on the
    comparison. Normalise once, here, instead of hoping every shard agrees."""
    if df.empty:
        return df
    df = df.copy()
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    df["rate_gt_1"] = df["rate"] > 1          # recomputed, never trusted from disk
    for c in ("funnel", "variant", "role", "org_id", "org_name"):
        df[c] = df[c].astype("string")
    return df


def panel_complaints(df: pd.DataFrame, max_over_one_pct: float = 2.0) -> list[str]:
    """Structural checks; returns the FATAL complaints only.

    The rate bound is asymmetric on purpose:

    * ``rate < 0`` is impossible under any attribution story — always fatal.
    * ``rate == 0.0`` and ``rate == 1.0`` are ordinary data (an institution that
      converted nothing, or everything, that week), so the interval is CLOSED and
      neither endpoint is ever flagged.
    * ``rate > 1`` is a real, rare consequence of the organisation filter splitting
      the numerator's and the denominator's populations unequally — see the module
      docstring, and note it is NOT a cross-week artifact. Clipping it
      would fabricate data and dropping it would bias the low-volume weeks, so it is
      stored, counted, and only fatal once it stops being rare: above
      ``max_over_one_pct`` of points the SEMANTICS have changed and a human should
      look before this becomes a panel.
    """
    out = []
    if df["rate"].isna().any():
        out.append(f"{int(df['rate'].isna().sum())} NaN rate(s)")
    neg = df[df["rate"] < 0]
    if len(neg):
        r = neg.iloc[0]
        out.append(f"{len(neg)} NEGATIVE rate(s) (e.g. {r['org_name']} "
                   f"{r['funnel']}/{r['variant']} {r['date']} = {r['rate']})")
    over = df[df["rate"] > 1]
    if len(over):
        pct = 100.0 * len(over) / len(df)
        top = over.nlargest(1, "rate").iloc[0]
        msg = (f"{len(over)} rate(s) above 1 ({pct:.2f}% of points; worst "
               f"{top['org_name']} {top['funnel']}/{top['variant']} {top['date']} "
               f"= {top['rate']:.4f})")
        if pct > max_over_one_pct:
            out.append(msg + f" — exceeds --max-over-one-pct={max_over_one_pct}")
        else:
            log.warning("filter population-mismatch rates above 1: %s — stored "
                        "verbatim, "
                        "counted in %s", msg, COVERAGE)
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
    got: dict = {}
    if not df.empty:
        agg = (df.groupby(["funnel", "variant", "org_id"])
                 .agg(n_weeks=("date", "size"), first_date=("date", "min"),
                      last_date=("date", "max"), max_rate=("rate", "max"),
                      n_over_one=("rate", lambda r: int((r > 1).sum()))))
        got = {k: v for k, v in agg.iterrows()}
    for funnel, variant, _route, phase, _pd_, slot, _base in selected:
        for org in rosters[(phase, slot)]:
            r = got.get((funnel, variant, org["org_id"]))
            rows.append({"funnel": funnel, "variant": variant, "role": slot,
                         "org_id": org["org_id"], "org_name": org["organisation"],
                         "n_weeks": int(r["n_weeks"]) if r is not None else 0,
                         "first_date": str(r["first_date"]) if r is not None else None,
                         "last_date": str(r["last_date"]) if r is not None else None,
                         "n_over_one": int(r["n_over_one"]) if r is not None else 0,
                         "max_rate": float(r["max_rate"]) if r is not None else None,
                         "empty": r is None})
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
    ap.add_argument("--max-over-one-pct", type=float, default=2.0,
                    help="abort if MORE than this %% of institution-weeks come back above "
                         "1.0. Rates >1 are a known rare consequence of the org filter "
                         "splitting the numerator's and the denominator's populations "
                         "unequally (0.52%% of points on 2026-08-27, against 0%% "
                         "nationally); a large share instead means the series stopped "
                         "being a conversion share.")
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
            n = ROSTER_SIZES.get((phase, slot), 0)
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
    failed, n_req = run_series(action_hash, store, rosters, grids, selected, args.batch,
                               gate, check_roster=not args.smoke)
    if failed:
        log.warning("retry pass over %d failed batch(es)", len(failed))
        store.misses = []
        failed, extra = run_series(action_hash, store, rosters, grids, selected,
                                   args.batch, gate, check_roster=False)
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

    df = coerce(store.load_all())
    if df.empty:
        log.error("no per-institution funnel data parsed — refusing to touch %s.csv", PANEL)
        raise SystemExit(3)
    bad = panel_complaints(df, args.max_over_one_pct)
    if bad:
        log.error("panel failed validation: %s — refusing to write", "; ".join(bad))
        raise SystemExit(3)

    cov = coverage_frame(df, rosters, selected)
    for (funnel, variant), grp in cov.groupby(["funnel", "variant"]):
        log.info("[%s/%s] %d/%d rostered institutions returned a series (%d silent)",
                 funnel, variant, int((~grp["empty"]).sum()), len(grp), int(grp["empty"].sum()))

    if args.smoke:
        assert list(df.columns) == COLS, f"smoke: unexpected columns {list(df.columns)}"
        log.info("SMOKE PASSED: %d rows, %d institutions, %d point(s) >1 "
                 "(shards in %s; outputs untouched)",
                 len(df), df["org_id"].nunique(), int((df["rate"] > 1).sum()), parts)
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
