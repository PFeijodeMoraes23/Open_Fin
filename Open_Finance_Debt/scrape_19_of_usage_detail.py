"""scrape_19_of_usage_detail.py — finer OF usage signals: national per-ENDPOINT weekly series.

Author: Pedro Feijo de Moraes

DEPRECATED (2026-08) — superseded by scrape_20 (stage `national`) and scrape_22.

CORRECTION to this script's 2026-07 probe: it concluded that the dashboard "ignores an
`organisation` parameter for axis=status/api/endpoint" and that per-institution splits are
NOT exposed. That conclusion was wrong — the probe used a field name the API does not have.
Phase C (DISCOVERY.md, verified live 2026-08-05) recovered the real schema from the client
bundle: the institution filters are **`transmitters`** and **`receivers`** (arrays of org
UUIDs), and they compose with every axis, including `status` and `endpoint`. Per-institution
success/failure splits and per-institution endpoint breakdowns therefore DO exist and are
pulled by scrape_20 (status, API mix) and scrape_22 (the institution × endpoint × week tensor).

What this script pulled: the **national per-endpoint** weekly series (`axis="endpoint"`) by
phase×role, transactional-data only, one request per week. scrape_20's `national` stage now
produces the same panel for all three phases over full history in ~230 requests (one per
(phase, role, endpoint) with the whole date grid), so of_endpoint_week.csv comes from there.

Output: processed/of_endpoint_week.csv   (date, phase, role, endpoint_id, endpoint, total)

Usage (from Open-Finance/Code/Open_Fin/):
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
    log.warning("DEPRECATED: superseded by scrape_20 (stage 'national', all phases + full history) "
                "and scrape_22 (per-institution endpoint tensor). Re-running this would overwrite "
                "of_endpoint_week.csv with the narrower transactional-only panel.")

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
    log.info("Done.")


if __name__ == "__main__":
    main()
