"""scrape_5_monitoring.py — Phase B: IT-services uptime (Monitoramento / Serviços de TI).

Author: Pedro Feijo de Moraes

The monitoring page has no JSON API — it server-renders a last-~90-days uptime
strip per IT service into the page's RSC flight payload (see DISCOVERY.md). We
fetch the page and parse the embedded daily uptime out of the RSC markup.

NOTE: unlike the other dashboards this is a rolling 90-day SNAPSHOT, not full
history. Re-run periodically to accumulate a longer record (rows are de-duplicated
by (service, date) on append).

Outputs:
    raw/monitoring/it-services-<today>.json
    processed/it_services_daily_uptime.csv/.parquet   (service, date, uptime_pct)
    processed/it_services_summary.csv                 (service, days, mean/min uptime_pct)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_5_monitoring.py
"""
from __future__ import annotations

import datetime as dt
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

ROUTE = "/monitoring/it-services"
SERVICE_RX = re.compile(r'"color":"#005F78","fontSize":"xl","fontWeight":"semibold","children":"([^"]+)"')
DAILY_RX = re.compile(r'"children":"(\d{2}/\d{2}/\d{4})"\}\],\[[^\]]*?"children":"Tempo de atividade: ([^"%]+)%?"')
log = logging.getLogger("monitoring")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "monitoring.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _pct(raw: str) -> float | None:
    try:
        return float(raw.strip().replace(",", "."))
    except Exception:
        return None


def parse_services(flight: str) -> list[dict]:
    """Split the RSC flight by service header and extract each service's daily uptime."""
    headers = list(SERVICE_RX.finditer(flight))
    rows = []
    for i, h in enumerate(headers):
        name = h.group(1)
        seg = flight[h.end():(headers[i + 1].start() if i + 1 < len(headers) else len(flight))]
        for m in DAILY_RX.finditer(seg):
            d = dt.datetime.strptime(m.group(1), "%d/%m/%Y").date()
            rows.append({"service": name, "date": d, "uptime_pct": _pct(m.group(2))})
    return rows


def main() -> None:
    _setup_logging()
    html = dh.fetch_html(ROUTE)
    flight = dh.rsc_flight(html)
    rows = parse_services(flight)
    if not rows:
        log.error("No uptime rows parsed — the page markup may have changed.")
        raise SystemExit(2)

    today = dt.date.today().isoformat()
    out_dir = paths.RAW / "monitoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"it-services-{today}.json").write_text(
        json.dumps([{**r, "date": r["date"].isoformat()} for r in rows], ensure_ascii=False, indent=2),
        encoding="utf-8")

    df = pd.DataFrame(rows)
    n_services = df["service"].nunique()
    log.info("parsed %d daily rows across %d services (%s .. %s)",
             len(df), n_services, df["date"].min(), df["date"].max())

    # accumulate across runs: merge with any existing panel, de-dup by (service, date)
    daily_path = paths.PROCESSED / "it_services_daily_uptime.csv"
    if daily_path.exists():
        prev = pd.read_csv(daily_path, parse_dates=["date"])
        prev["date"] = prev["date"].dt.date
        df = (pd.concat([prev, df], ignore_index=True)
                .drop_duplicates(subset=["service", "date"], keep="last"))
    df = df.sort_values(["service", "date"]).reset_index(drop=True)
    df.to_csv(daily_path, index=False, encoding="utf-8")
    try:
        df.to_parquet(paths.PROCESSED / "it_services_daily_uptime.parquet", index=False)
    except Exception as exc:
        log.warning("parquet write failed: %s", exc)

    summary = (df.groupby("service")["uptime_pct"]
                 .agg(days="count", mean_uptime_pct="mean", min_uptime_pct="min")
                 .reset_index())
    summary.to_csv(paths.PROCESSED / "it_services_summary.csv", index=False, encoding="utf-8")
    log.info("wrote it_services_daily_uptime (%d rows) + it_services_summary (%d services)",
             len(df), len(summary))
    log.info("Done.")


if __name__ == "__main__":
    main()
