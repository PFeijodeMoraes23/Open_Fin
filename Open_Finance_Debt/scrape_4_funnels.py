"""scrape_4_funnels.py — Phase B: payment + consents conversion funnels.

Author: Pedro Feijo de Moraes

The two funnel pages (Funil de pagamentos / Funil de consentimentos) serve their
weekly conversion-rate series through a Next.js **Server Action** rather than a
JSON API (see DISCOVERY.md). The action is public (no session) but its id is a
per-build hash, so we grab the live hash with one short headless-browser step and
then replay the action over HTTP for the full date range across all variants.

    POST <action_route>   header next-action:<hash>
    body [{phase, api|role, correlations:[{client:null,server:null}], dates:[$D…]}]
    -> RSC payload containing  rates:[{date, rate}]

Variants:
    payment  / payments            /payment-initiation/payment-funnel/payments
    payment  / automatic-payments  /payment-initiation/payment-funnel/automatic-payments
    consents / receivers (client)  /transactional-data/consents-funnel/receivers
    consents / transmitters (server) /transactional-data/consents-funnel/transmitters

Outputs:
    raw/<phase>/funnel-<funnel>-<variant>.json   (parsed {date, rate} rows)
    processed/funnels_panel.csv/.parquet          (funnel, variant, date, rate)

Usage (from Open-Finance/Code/):
    python Open_Finance_Debt/scrape_4_funnels.py
    python Open_Finance_Debt/scrape_4_funnels.py --hash <next-action-hash>   # skip browser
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


def _archive(phase_dir: str, name: str, rows: list) -> None:
    out_dir = paths.RAW / phase_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pull the Open Finance Brasil conversion funnels.")
    ap.add_argument("--hash", default=None, help="next-action hash (skips the browser capture step).")
    args = ap.parse_args()

    _setup_logging()
    action_hash = args.hash or capture_action_hash()
    if not action_hash:
        log.error("Could not obtain the Server Action hash; aborting.")
        raise SystemExit(2)
    log.info("Using next-action hash: %s", action_hash)

    dates_rsc = dh.dates_as_rsc(dh.weekly_fridays())
    rows = []
    for funnel, variant, route, phase_dir, base in FUNNELS:
        body = [dict(base, dates=dates_rsc)]
        text = dh.post_action(route, action_hash, body)
        rates = dh.parse_rsc_rates(text)
        _archive(phase_dir, f"funnel-{funnel}-{variant}", rates)
        for r in rates:
            rows.append({"funnel": funnel, "variant": variant,
                         "date": dh.to_date(r["date"]), "rate": r["rate"]})
        log.info("[%s/%s] %d weekly points", funnel, variant, len(rates))

    df = pd.DataFrame(rows)
    if df.empty:
        log.warning("no funnel data parsed; the action hash may be stale (re-run without --hash)")
    else:
        df = df.sort_values(["funnel", "variant", "date"]).reset_index(drop=True)
        df.to_csv(paths.PROCESSED / "funnels_panel.csv", index=False, encoding="utf-8")
        try:
            df.to_parquet(paths.PROCESSED / "funnels_panel.parquet", index=False)
        except Exception as exc:
            log.warning("parquet write failed: %s", exc)
        log.info("wrote funnels_panel (%d rows)", len(df))
    log.info("Done.")


if __name__ == "__main__":
    main()
