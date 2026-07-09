"""scrape_19_of_usage_detail.py — finer OF usage signals: national per-ENDPOINT weekly series.

Author: Pedro Feijo de Moraes

Goal was per-institution signal-to-noise (success/failure split and credit-endpoint isolation) to
sharpen the noisy raw API-call measure. PROBE RESULT (2026-07): the dashboard `/api/api-requests`
endpoint **ignores an `organisation` parameter for `axis="status"` and `axis="api"/"endpoint"`** — it
returns those breakdowns NATIONALLY only. So a per-institution status/endpoint split is NOT exposed;
the only per-institution axis is `organisation` (total calls by phase×role×week, already scraped).

What IS available and pulled here: the **national per-endpoint** weekly series (`axis="endpoint"`) by
phase×role — the finest new usage signal — used to compute the national share of (receiver,
transactional-data) traffic that hits **credit-relevant endpoints** (credit operations, credit cards,
invoice financings, loans, financings) vs generic (accounts, transactions). This is a national
"usage-quality" series, applied uniformly in `panel_11_of_usage.py`; it adds no cross-sectional
variation but characterizes how much OF traffic is actually credit-related.

Output: processed/of_endpoint_week.csv   (date, phase, role, endpoint_id, endpoint, total)

Usage (from Open-Finance/Code/):
    python Open_Finance_Debt/scrape_19_of_usage_detail.py [--phase transactional-data]
"""
from __future__ import annotations

import argparse
import logging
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
from utils import paths  # noqa: E402
from utils import dashboard as dh  # noqa: E402

import requests  # noqa: E402
import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
EP = dh.BASE_URL + "/api/api-requests"
ROLES = ["client", "server"]
log = logging.getLogger("usage_detail")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "usage_detail.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _post(payload, retries=3):
    for i in range(retries):
        try:
            r = requests.post(EP, json=payload, headers=dh.HEADERS, timeout=60)
            if r.status_code == 200 and r.text.strip()[:1] == "[":
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1.5 * (i + 1))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="transactional-data")
    args = ap.parse_args()
    _setup_logging()

    # weeks come from the already-scraped per-org panel (same dashboard week grid)
    ow = pd.read_csv(PROC / "of_org_week.csv")
    weeks = sorted(ow["date"].astype(str).unique())
    log.info("pulling per-endpoint national series: %d weeks × %d roles, phase=%s",
             len(weeks), len(ROLES), args.phase)

    rows = []
    for i, wk in enumerate(weeks, 1):
        wkz = f"{wk}T00:00:00.000Z"
        for role in ROLES:
            j = _post({"axis": "endpoint", "dates": [wkz], "phase": args.phase, "role": role})
            if not j:
                continue
            for e in j:
                rows.append({"date": wk, "phase": args.phase, "role": role,
                             "endpoint_id": e.get("_id"), "endpoint": e.get("endpoint"),
                             "total": e.get("total")})
        if i % 25 == 0:
            log.info("  %d/%d weeks", i, len(weeks))
        time.sleep(0.3)

    df = pd.DataFrame(rows)
    if df.empty:
        log.error("no endpoint data pulled"); raise SystemExit(1)
    out = PROC / "of_endpoint_week.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote of_endpoint_week (%d rows, %d endpoints, %s..%s)",
             len(df), df["endpoint"].nunique(), df["date"].min(), df["date"].max())
    log.info("NOTE: per-institution status/endpoint is NOT exposed by the dashboard (organisation param "
             "ignored for axis=status/api/endpoint); per-institution usage must use axis=organisation.")
    log.info("Done.")


if __name__ == "__main__":
    main()
