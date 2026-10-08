"""scrape_4_funnels.py — Phase B: payment + consents conversion funnels.

Author: Pedro Feijo de Moraes

The two funnel pages (Funil de pagamentos / Funil de consentimentos) serve their
weekly conversion-rate series through a Next.js **Server Action** rather than a
JSON API (see DISCOVERY.md). The action is public (no session) but its id is a
per-build hash, so we resolve the live hash first and then replay the action over
HTTP for the full date range across all variants.

    POST <action_route>   header next-action:<hash>
    body [{phase, api|role, correlations:[{client:null,server:null}], dates:[$D…]}]
    -> RSC payload containing  rates:[{date, rate}]

Getting the hash (in order; each step falls back to the next):
    1. ``--hash`` on the command line;
    2. PLAIN HTTP (no browser): GET the funnel page, walk its
       ``/_next/static/chunks/…`` scripts newest-first and read the id out of the
       ``createServerReference("<40 hex>")`` call in the funnel chart's chunk;
    3. a headless-Chromium capture (``--no-browser`` disables it).
    A hash that parses to zero rates is treated as wrong: the run re-acquires via
    the browser and starts over rather than shipping an empty panel.

Variants:
    payment  / payments            /payment-initiation/payment-funnel/payments
    payment  / automatic-payments  /payment-initiation/payment-funnel/automatic-payments
    consents / receivers (client)  /transactional-data/consents-funnel/receivers
    consents / transmitters (server) /transactional-data/consents-funnel/transmitters

Each body's ``correlations:[{client,server}]`` is an UNSET (receiver, transmitter)
filter, i.e. the national series. The slot does accept organisation UUIDs — see
DISCOVERY.md — but per-institution funnels are a separate, gated scrape.

Outputs:
    raw/<phase>/funnel-<funnel>-<variant>.json      (parsed {date, rate} rows)
    raw/<phase>/funnel-<funnel>-<variant>.rsc.txt   (the RAW text/x-component body)
    processed/funnels_panel.csv/.parquet            (funnel, variant, date, rate)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_4_funnels.py
    python Open_Finance_Debt/scrape_4_funnels.py --hash <next-action-hash>  # skip discovery
    python Open_Finance_Debt/scrape_4_funnels.py --dry-run                  # plan, no network
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv
    ensure_project_venv(__file__, quiet=True)
except Exception:
    pass
from utils import paths            # noqa: E402
from utils import dashboard as dh  # noqa: E402
from utils.of_shards import atomic_write_outputs          # noqa: E402
from utils.resource_guard import add_resource_args, gate_from_args  # noqa: E402

import pandas as pd  # noqa: E402

# (funnel, variant, action_route, phase_dir, base_body_without_dates)
FUNNELS = [
    ("payment", "payments", "/payment-initiation/payment-funnel/payments", "payment-initiation",
     {"phase": "payment-initiation", "api": "payments", "correlations": [{"client": None, "server": None}]}),
    ("payment", "automatic-payments", "/payment-initiation/payment-funnel/automatic-payments", "payment-initiation",
     {"phase": "payment-initiation", "api": "automatic-payments", "correlations": [{"client": None, "server": None}]}),
    ("consents", "receivers", "/transactional-data/consents-funnel/receivers", "transactional-data",
     {"phase": "transactional-data", "role": "client", "correlations": [{"client": None, "server": None}]}),
    ("consents", "transmitters", "/transactional-data/consents-funnel/transmitters", "transactional-data",
     {"phase": "transactional-data", "role": "server", "correlations": [{"client": None, "server": None}]}),
]
HASH_PAGE = "/payment-initiation/payment-funnel"
PANEL = "funnels_panel"
SORT_COLS = ["funnel", "variant", "date"]

# Next bundles a Server Action id as createServerReference("<40 hex>") — minified to
# `(0,n(87191).$)("fe5e…")` where module 87191 is the createServerReference wrapper.
# So: find the chunk that MENTIONS createServerReference, then take its 40-hex literal.
_CSR_MARKER = "createServerReference"
_ACTION_ID_RX = re.compile(r'"([0-9a-f]{40})"')
_SCRIPT_SRC_RX = re.compile(r'src="(/_next/static/chunks/[^"]+\.js)"')
_RUNTIME_CHUNKS = ("webpack-", "polyfills-", "main-app-", "framework-")

log = logging.getLogger("funnels")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "funnels.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


# --------------------------------------------------------------------------- #
# Server Action hash discovery
# --------------------------------------------------------------------------- #
def action_hash_from_chunk(js: str) -> str | None:
    """Read the Server Action id out of one client chunk, or None.

    A chunk can register more than one action; the funnel one is the reference the
    chart component passes ``correlations`` to, so when several ids are present we
    take the one nearest a ``correlations`` mention and say so.
    """
    if _CSR_MARKER not in js:
        return None
    ids = [(m.start(), m.group(1)) for m in _ACTION_ID_RX.finditer(js)]
    if not ids:
        return None
    if len(ids) == 1:
        return ids[0][1]
    anchors = [m.start() for m in re.finditer("correlations", js)]
    if not anchors:
        log.warning("chunk registers %d server actions and mentions no correlations; "
                    "taking the first", len(ids))
        return ids[0][1]
    pos, best = min(((abs(p - a), i) for p, i in ids for a in anchors), key=lambda t: t[0])
    log.warning("chunk registers %d server actions; picked %s (nearest 'correlations')",
                len(ids), best)
    return best


def capture_action_hash_http(max_chunks: int = 8) -> str | None:
    """Browser-free hash discovery: page HTML -> client chunks -> action id.

    Costs 1 GET for the page plus (typically 2) GETs for chunks; the funnel chart's
    chunk is emitted late in the document, so candidates are walked in REVERSE
    document order and the runtime chunks are skipped.
    """
    try:
        html = dh.fetch_html(HASH_PAGE)
    except Exception as exc:
        log.warning("plain-HTTP hash: could not GET %s (%s)", HASH_PAGE, exc)
        return None
    srcs = _SCRIPT_SRC_RX.findall(html)
    if not srcs:
        log.warning("plain-HTTP hash: no /_next/static/chunks script tags on %s", HASH_PAGE)
        return None
    cands = [s for s in reversed(srcs)
             if not any(k in s.rsplit("/", 1)[-1] for k in _RUNTIME_CHUNKS)]
    log.info("plain-HTTP hash: %d script chunks on the page, probing up to %d",
             len(srcs), min(max_chunks, len(cands)))
    for url in cands[:max_chunks]:
        try:
            js = dh.fetch_html(url)
        except Exception as exc:
            log.warning("plain-HTTP hash: chunk %s failed (%s)", url.rsplit("/", 1)[-1], exc)
            continue
        found = action_hash_from_chunk(js)
        if found:
            log.info("plain-HTTP hash: %s found in %s", found, url.rsplit("/", 1)[-1])
            return found
    log.warning("plain-HTTP hash: no createServerReference id in the first %d chunks", max_chunks)
    return None


def capture_action_hash() -> str | None:
    """Load a funnel page headless, trigger the action, and read the next-action hash."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        log.error("Playwright unavailable (%s). Pass --hash <hash> to skip the browser step.", exc)
        return None
    holder: dict = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        ctx = b.new_context(locale="pt-BR", viewport={"width": 1400, "height": 1000})
        page = ctx.new_page()
        page.on("request", lambda r: holder.setdefault("h", r.headers.get("next-action"))
                if (r.method == "POST" and r.headers.get("next-action")) else None)
        page.goto(dh.BASE_URL + HASH_PAGE, wait_until="domcontentloaded", timeout=60000)
        try: page.wait_for_load_state("networkidle", timeout=40000)
        except Exception: pass
        page.wait_for_timeout(2000)
        try:
            page.get_by_text("Selecionar Período", exact=False).first.click(timeout=5000)
            page.wait_for_timeout(700)
            for _ in range(6):                       # find a month that has selectable (data) days
                ed = page.query_selector_all("[role=dialog] button[name=day]:not([disabled])")
                if ed:
                    ed[0].click(); break
                btn = page.query_selector("[role=dialog] button[name=previous-month]")
                if not btn or btn.is_disabled(): break
                btn.click(); page.wait_for_timeout(200)
            try: page.keyboard.press("Escape")
            except Exception: pass
            ap = page.get_by_role("button", name=re.compile("Aplicar", re.I))
            if ap.count() > 0:
                ap.first.click(timeout=3000)
            page.wait_for_timeout(3000)
        except Exception as exc:
            log.warning("interaction during hash capture failed: %s", exc)
        ctx.close(); b.close()
    return holder.get("h")


def resolve_hash(args, allow_browser: bool = True) -> tuple[str | None, str]:
    """Return (hash, source) trying --hash, then plain HTTP, then the browser."""
    if args.hash:
        return args.hash, "cli"
    if not args.no_http_hash:
        found = capture_action_hash_http(args.max_chunk_probes)
        if found:
            return found, "http"
        log.warning("plain-HTTP hash discovery failed; falling back to the browser")
    if allow_browser and not args.no_browser:
        return capture_action_hash(), "browser"
    return None, "none"


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def _archive(phase_dir: str, name: str, rows: list, raw_bodies: list[str]) -> None:
    """Persist the parsed rows AND the raw RSC body they were parsed out of.

    The parsed form throws away everything the rate regex does not match — nobody
    could check afterwards whether the payload also carried stage-level counts.
    Keep the original ``text/x-component`` next to it; chunked pulls are joined
    with a delimiter line so each request's body stays identifiable.
    """
    out_dir = paths.RAW / phase_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    body = "\n".join(raw_bodies) if len(raw_bodies) == 1 else "".join(
        f"===== chunk {i + 1}/{len(raw_bodies)} =====\n{b}\n" for i, b in enumerate(raw_bodies))
    (out_dir / f"{name}.rsc.txt").write_text(body, encoding="utf-8")


def fetch_variant(route: str, action_hash: str, base: dict, dates: list[str],
                  gate=None) -> tuple[list[dict], list[str]]:
    """POST one funnel variant over its own phase grid; returns (rates, raw bodies).

    The grid is chunked at dh.ACTION_MAX_DATES so the body never approaches the
    server's ~250-date cap (per-phase grids cross it around 2027). Rate rows are
    independent per date, so chunks merge by concatenation, deduped by date.
    """
    chunks = [dates[i:i + dh.ACTION_MAX_DATES]
              for i in range(0, len(dates), dh.ACTION_MAX_DATES)] or [[]]
    if len(chunks) > 1:
        log.info("  %d dates -> %d chunked requests (cap %d/body)",
                 len(dates), len(chunks), dh.ACTION_MAX_DATES)
    merged: dict = {}
    bodies: list[str] = []
    for chunk in chunks:
        if gate:
            gate.wait_ok()
        text = dh.post_action(route, action_hash, [dict(base, dates=dh.dates_as_rsc(chunk))])
        bodies.append(text)
        for r in dh.parse_rsc_rates(text):
            merged[r["date"]] = r
    return [merged[k] for k in sorted(merged)], bodies


def pull_all(action_hash: str, grids: dict, gate=None) -> tuple[list[dict], list[tuple]]:
    """Fetch every variant. Returns (panel rows, archive jobs) — nothing is written."""
    rows: list[dict] = []
    archives: list[tuple] = []
    for funnel, variant, route, phase_dir, base in FUNNELS:
        rates, bodies = fetch_variant(route, action_hash, base, grids[base["phase"]], gate)
        archives.append((phase_dir, f"funnel-{funnel}-{variant}", rates, bodies))
        for r in rates:
            rows.append({"funnel": funnel, "variant": variant,
                         "date": dh.to_date(r["date"]), "rate": r["rate"]})
        log.info("[%s/%s] %d weekly points%s", funnel, variant, len(rates),
                 f" ({rates[0]['date'][:10]}..{rates[-1]['date'][:10]})" if rates else "")
    return rows, archives


# --------------------------------------------------------------------------- #
# Write guards
# --------------------------------------------------------------------------- #
def rate_complaints(df: pd.DataFrame) -> list[str]:
    """Structural checks on the parsed panel (a conversion rate is a share)."""
    out = []
    if df["rate"].isna().any():
        out.append(f"{int(df['rate'].isna().sum())} NaN rate(s)")
    bad = df[(df["rate"] < 0) | (df["rate"] > 1)]
    if len(bad):
        out.append(f"{len(bad)} rate(s) outside [0,1] (e.g. {bad['rate'].iloc[0]})")
    if df["date"].isna().any():
        out.append(f"{int(df['date'].isna().sum())} unparseable date(s)")
    dups = df.duplicated(SORT_COLS).sum()
    if dups:
        out.append(f"{int(dups)} duplicated (funnel, variant, date) row(s)")
    return out


def shrink_complaints(new: pd.DataFrame, old: pd.DataFrame) -> list[str]:
    """Reasons the new parse must NOT overwrite the panel on disk.

    A partial parse (stale hash, truncated response, a WAF block mid-run) used to
    clobber good data and exit 0. Losing rows overall, losing rows for any single
    series, or a series' coverage moving BACKWARDS are all refusals.
    """
    out = []
    if old is None or old.empty:
        return out
    if len(new) < len(old):
        out.append(f"total rows {len(new)} < existing {len(old)}")
    n_new = new.groupby(SORT_COLS[:2]).size()
    n_old = old.groupby(SORT_COLS[:2]).size()
    for key, cnt_old in n_old.items():
        cnt_new = int(n_new.get(key, 0))
        if cnt_new < cnt_old:
            out.append(f"{key[0]}/{key[1]}: {cnt_new} rows < existing {cnt_old}")
    d_new = new.groupby(SORT_COLS[:2])["date"].max()
    d_old = old.groupby(SORT_COLS[:2])["date"].max()
    for key, last_old in d_old.items():
        last_new = d_new.get(key)
        if last_new is None or str(last_new) < str(last_old):
            out.append(f"{key[0]}/{key[1]}: last date {last_new} earlier than existing {last_old}")
    return out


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
    ap = argparse.ArgumentParser(description="Pull the Open Finance Brasil conversion funnels.")
    ap.add_argument("--hash", default=None, help="next-action hash (skips discovery).")
    ap.add_argument("--no-http-hash", action="store_true",
                    help="skip the plain-HTTP hash discovery and go straight to the browser")
    ap.add_argument("--no-browser", action="store_true",
                    help="never launch Playwright (fail if the HTTP hash path does not work)")
    ap.add_argument("--max-chunk-probes", type=int, default=8,
                    help="how many client chunks the HTTP hash path may GET")
    ap.add_argument("--allow-shrink", action="store_true",
                    help="overwrite the panel even if this parse has FEWER rows (dangerous)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no network, no writes")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="accepted for runner compatibility; this scraper is 4 serial requests")
    ap.add_argument("--max-rps", type=float, default=dh.DEFAULT_MAX_RPS,
                    help="process-wide request-rate ceiling (0 disables). The dashboard's "
                         "CloudFront WAF blocked a ~8 req/s run on 2026-08-06; keep this low.")
    add_resource_args(ap)
    args = ap.parse_args()

    _setup_logging()
    dh.set_logger(log)          # WAF/rate warnings must reach the log FILE
    dh.set_rate_limit(args.max_rps)
    log.info("request-rate ceiling: %s req/s", args.max_rps or "unlimited")

    # Per-phase grids: one body used to carry every Friday since 2022-01-01 (242 today)
    # against a ~250-date cap, which would have started silently truncating ~Oct 2026.
    grids = {phase: dh.phase_fridays(phase) for phase in {b["phase"] for *_r, b in FUNNELS}}
    for phase, dates in sorted(grids.items()):
        log.info("grid %s: %d Fridays %s..%s", phase, len(dates), dates[0][:10], dates[-1][:10])

    if args.dry_run:
        total = 0
        for funnel, variant, _route, _pd_, base in FUNNELS:
            n = len(grids[base["phase"]])
            reqs = max(1, -(-n // dh.ACTION_MAX_DATES))
            total += reqs
            log.info("[dry-run] %s/%s: %d dates -> %d request(s)", funnel, variant, n, reqs)
        log.info("[dry-run] %d action request(s) + up to %d for hash discovery; nothing written",
                 total, 1 + args.max_chunk_probes)
        return

    gate = gate_from_args(args, log=log)

    action_hash, source = resolve_hash(args)
    if not action_hash:
        log.error("Could not obtain the Server Action hash; aborting.")
        raise SystemExit(2)
    log.info("Using next-action hash: %s (via %s)", action_hash, source)

    rows, archives = pull_all(action_hash, grids, gate)
    if not rows and source != "browser" and not args.no_browser:
        # The hash was well-formed but the server did not honour it (a stale build).
        # Re-acquire with the browser and redo the whole pull rather than half-writing.
        log.warning("0 points on every variant with the %s hash — re-acquiring via the browser",
                    source)
        action_hash = capture_action_hash()
        if not action_hash:
            log.error("browser re-acquisition failed; aborting without touching the panel")
            raise SystemExit(2)
        log.info("Using next-action hash: %s (via browser)", action_hash)
        rows, archives = pull_all(action_hash, grids, gate)

    for phase_dir, name, rates, bodies in archives:      # only archive a completed pull
        _archive(phase_dir, name, rates, bodies)

    df = pd.DataFrame(rows)
    if df.empty:
        log.error("no funnel data parsed (stale action hash?) — refusing to touch %s.csv", PANEL)
        raise SystemExit(3)

    bad = rate_complaints(df)
    if bad:
        log.error("parsed panel failed validation: %s — refusing to write", "; ".join(bad))
        raise SystemExit(3)

    old = _load_existing()
    shrank = shrink_complaints(df, old)
    if shrank and not args.allow_shrink:
        log.error("REFUSING to overwrite %s.csv — this parse is smaller than what is on disk:",
                  PANEL)
        for s in shrank:
            log.error("    %s", s)
        log.error("Nothing was written. Re-run (a stale hash or a WAF block truncates a parse); "
                  "pass --allow-shrink only if the shrink is genuinely intended.")
        raise SystemExit(3)
    if shrank:
        log.warning("--allow-shrink: overwriting despite %d shrink complaint(s)", len(shrank))

    atomic_write_outputs(df, paths.PROCESSED, PANEL, SORT_COLS, log=log)
    if old is not None:
        log.info("panel %d -> %d rows (%+d)", len(old), len(df), len(df) - len(old))
    log.info("resource gate: %s", gate.summary())
    log.info("Done.")


if __name__ == "__main__":
    main()
