"""scrape_14_of_wayback.py — recover pre-2023 Open Finance adoption metrics from the Wayback Machine.

Author: Pedro Feijo de Moraes

The citizen dashboard's weekly series only start in 2023 (consents 2023-01-06; API-call
evolution 2023-11-17), while the phases launched Feb–Dec 2021. The official report PDFs
(scrape_10) carry period totals; this script harvests whatever else the Internet Archive
holds for the 2021–2022 "unleashing" window:

  1. CDX enumeration of captures for the metric-bearing hosts:
       dashboard.openbankingbrasil.org.br   (old React dashboard — few captures, SPA shell)
       openbankingbrasil.org.br             (institutional site + news posts with numbers)
       openfinancebrasil.org.br             (post-rebrand site)
  2. Downloads each selected capture (``id_`` variant = original bytes, no Wayback banner).
  3. Regex-scans the visible text for headline numbers near the adoption keywords
     (consentimentos, chamadas de APIs, instituições participantes, clientes) and records
     (capture_date, url, metric, value_text, value, context).

Yield is expected to be SPARSE (the old dashboard rendered client-side); every hit is a
dated point for the pre-2023 splice (panel_5_of_prehistory.py). Be polite: capped pages.

Outputs:
    raw/OF_WAYBACK/<timestamp>_<slug>.html
    processed/of_wayback_metrics.csv     (capture_date, url, metric, value_text, value, context)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_14_of_wayback.py
    python Open_Finance_Debt/scrape_14_of_wayback.py --max-pages 200 --to 20230601
"""
from __future__ import annotations

import argparse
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
from utils import paths  # noqa: E402

import requests  # noqa: E402
import pandas as pd  # noqa: E402

CDX = "http://web.archive.org/cdx/search/cdx"
H = {"user-agent": "Mozilla/5.0 (Open_Finance_Debt research scraper; academic use)"}

# (url pattern, collapse, client-side URL filter) — filter keeps only pages likely to carry
# adoption numbers, so we don't pull the whole institutional site.
TARGETS = [
    ("dashboard.openbankingbrasil.org.br/", "timestamp:6", None),          # monthly root captures
    ("dashboard.openfinancebrasil.org.br/", "timestamp:6", None),
    ("openbankingbrasil.org.br/*", "urlkey",
     re.compile(r"consentiment|numero|dados|milh|fase|balan|resultado|indicador", re.I)),
    ("openfinancebrasil.org.br/*", "urlkey",
     re.compile(r"consentiment|numero|dados|milh|fase|balan|resultado|indicador", re.I)),
]

METRIC_RX = {
    "chamadas_apis": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)?\s+(?:de\s+)?chamadas", re.I),
    "consentimentos": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)?\s+(?:de\s+)?consentimentos", re.I),
    "instituicoes": re.compile(r"([\d][\d.,]*)\s+institui\w+\s+participantes", re.I),
    "clientes": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)\s+(?:de\s+)?clientes", re.I),
}
MAG = {"bilh": 1e9, "milh": 1e6, "mil": 1e3}

log = logging.getLogger("of_wayback")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "of_wayback.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def parse_value(num_text: str, magnitude: str | None) -> float | None:
    """'2,7' + 'bilhões' -> 2.7e9; '994' + None -> 994.0 (pt-BR decimals)."""
    t = num_text.strip().replace(".", "").replace(",", ".")
    try:
        v = float(t)
    except ValueError:
        return None
    if magnitude:
        for k, m in MAG.items():
            if magnitude.lower().startswith(k):
                return v * m
    return v


def cdx_captures(pattern: str, collapse: str, frm: str, to: str) -> list[tuple[str, str]]:
    """[(timestamp, original_url)] for 200-status captures of a URL pattern."""
    try:
        r = requests.get(CDX, params={
            "url": pattern, "from": frm, "to": to, "output": "json",
            "filter": "statuscode:200", "collapse": collapse, "limit": 2000,
        }, headers=H, timeout=120)
        rows = r.json()
    except Exception as exc:
        log.warning("CDX failed for %s: %s", pattern, exc)
        return []
    return [(row[1], row[2]) for row in rows[1:]] if rows else []


def fetch_capture(ts: str, original: str) -> str:
    r = requests.get(f"https://web.archive.org/web/{ts}id_/{original}", headers=H, timeout=120)
    r.raise_for_status()
    return r.text


def scan_text(html: str) -> str:
    txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt)


def main() -> None:
    ap = argparse.ArgumentParser(description="Wayback Machine harvest of pre-2023 OF metrics.")
    ap.add_argument("--from", dest="frm", default="20210101", help="CDX from (YYYYMMDD)")
    ap.add_argument("--to", default="20230401", help="CDX to (YYYYMMDD)")
    ap.add_argument("--max-pages", type=int, default=150, help="cap on captures downloaded")
    args = ap.parse_args()

    _setup_logging()
    out_root = paths.RAW / "OF_WAYBACK"
    out_root.mkdir(parents=True, exist_ok=True)

    caps: list[tuple[str, str]] = []
    for pattern, collapse, url_filter in TARGETS:
        got = cdx_captures(pattern, collapse, args.frm, args.to)
        if url_filter is not None:
            got = [(ts, u) for ts, u in got if url_filter.search(u)]
        log.info("CDX %s -> %d captures kept", pattern, len(got))
        caps.extend(got)
    # de-dup (same original URL at same day) and cap politely
    seen, dedup = set(), []
    for ts, u in sorted(caps):
        key = (ts[:8], u)
        if key not in seen:
            seen.add(key)
            dedup.append((ts, u))
    caps = dedup[: args.max_pages]
    log.info("downloading %d captures (cap=%d)", len(caps), args.max_pages)

    rows = []
    for i, (ts, original) in enumerate(caps, 1):
        slug = re.sub(r"[^A-Za-z0-9]+", "_", original)[:80]
        raw_path = out_root / f"{ts}_{slug}.html"
        try:
            if raw_path.exists():
                html = raw_path.read_text(encoding="utf-8", errors="ignore")
            else:
                html = fetch_capture(ts, original)
                raw_path.write_text(html, encoding="utf-8")
                time.sleep(0.7)                       # politeness
        except Exception as exc:
            log.warning("[%d/%d] %s %s -> %s", i, len(caps), ts, original[:70], exc)
            continue
        flat = scan_text(html)
        hits = 0
        for metric, rx in METRIC_RX.items():
            for m in rx.finditer(flat):
                val = parse_value(m.group(1), m.group(2) if m.lastindex and m.lastindex >= 2 else None)
                s = max(0, m.start() - 60)
                rows.append({
                    "capture_date": f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}",
                    "url": original, "metric": metric,
                    "value_text": m.group(0).strip(), "value": val,
                    "context": flat[s:m.end() + 60].strip(),
                })
                hits += 1
        if hits:
            log.info("[%d/%d] %s %s -> %d hits", i, len(caps), ts[:8], original[:70], hits)

    df = pd.DataFrame(rows).drop_duplicates(subset=["capture_date", "metric", "value_text"])
    out = paths.PROCESSED / "of_wayback_metrics.csv"
    if df.empty:
        log.warning("no metrics recovered from Wayback (expected: old dashboard was an SPA); "
                    "the PDF reports (scrape_10) remain the primary pre-2023 source.")
        df = pd.DataFrame(columns=["capture_date", "url", "metric", "value_text", "value", "context"])
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows). Done.", out.name, len(df))


if __name__ == "__main__":
    main()
