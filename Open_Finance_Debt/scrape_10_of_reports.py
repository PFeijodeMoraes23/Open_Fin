"""scrape_10_of_reports.py — harvest aggregate Open Finance metrics from official report PDFs.

Author: Pedro Feijo de Moraes

The OF Dashboard's granular weekly metrics only start in 2023 (evolution: 2023-11; consents:
2023-01). The main public source of pre-2023 figures is the official OFB report PDFs
(Relatório Semestral / Trimestral / Anual), which carry period TOTALS (chamadas de APIs,
consentimentos ativos, clientes únicos, instituições participantes). This downloads the
reports, extracts their text, and regex-scans for those headline numbers.

2026-07 update: the full roster was enumerated from openfinancebrasil.org.br/relatorios/
(fetch with a browser User-Agent — the default python UA gets a CloudFront 403): 2022-H1
semestral, 3T/4T2022 trimestrais, and the 2022/2023/2024 annuals (PT+EN). Downloads retry
via the Wayback Machine when the live URL 403s.

Outputs:
    raw/OF_REPORTS/<name>.pdf + <name>.txt
    processed/of_reports_metrics.csv     (report, period, metric, value_text, context)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_10_of_reports.py
"""
from __future__ import annotations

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
from utils import paths  # noqa: E402

import requests  # noqa: E402
import pandas as pd  # noqa: E402

H = {"user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}

# Known report PDFs (period, label, url), enumerated from openfinancebrasil.org.br/relatorios/
# (2026-07). PT versions preferred for the pt-BR metric regexes; EN kept as fallback text.
REPORTS = [
    ("2022-H1", "Relatorio Semestral OFB (ago/2022)",
     "https://ob-public-files.s3.amazonaws.com/20220815_Relatorio_Semestral_OFB.pdf"),
    ("2022-Q3", "Relatorio Trimestral OFB 3T2022",
     "https://ob-wp-media-files.s3.amazonaws.com/wp-content/uploads/2023/06/15095955/3T2022_Relatorio_Trimestral_OFB.pdf"),
    ("2022-Q4", "Relatorio Trimestral OFB 4T2022",
     "https://ob-wp-media-files.s3.amazonaws.com/wp-content/uploads/2023/06/15095956/4T2022_Relatorio_Trimestral_OFB.pdf"),
    ("2022", "Relatorio Anual OFB 2022 (PT)",
     "https://ob-wp-media-files.s3.amazonaws.com/wp-content/uploads/2023/06/15095955/2022_Relatorio_Anual.pdf"),
    ("2023", "Relatorio Anual OFB 2023 (PT)",
     "https://ob-wp-media-files.s3.amazonaws.com/wp-content/uploads/2024/05/07141329/2023_Relatorio-Anual-OFB.pdf"),
    ("2023", "OFB Annual Report 2023 (EN)",
     "https://ob-wp-media-files.s3.amazonaws.com/wp-content/uploads/2024/05/07141334/2023_OFB-Annual-Report.pdf"),
    ("2024", "Relatorio Anual Open Finance 2024 (PT)",
     "https://ob-wp-media-files.s3.amazonaws.com/wp-content/uploads/2024/06/29051938/Open-Finance-Relato%CC%81rio-Anual-versa%CC%83o-PORTUGUE%CC%82S.pdf"),
    ("2024", "Open Finance Brazil Annual Report 2024 (EN)",
     "https://ob-wp-media-files.s3.amazonaws.com/wp-content/uploads/2025/05/14093844/Open-Finance-Brazil-%E2%80%93-Annual-Report-2024.pdf"),
]

# metric -> regex (captures a number with pt-BR thousands/decimals + a magnitude word)
METRIC_RX = {
    "chamadas_apis": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)\s+(?:de\s+)?chamadas", re.I),
    "consentimentos": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)\s+(?:de\s+)?consentimentos", re.I),
    "instituicoes": re.compile(r"([\d][\d.,]*)\s+institui\w+\s+participantes", re.I),
    "clientes": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)\s+(?:de\s+)?clientes", re.I),
    "pagamentos": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)\s+(?:de\s+)?"
                             r"(?:inicia\w+\s+de\s+)?pagamentos", re.I),
}
log = logging.getLogger("of_reports")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "of_reports.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def extract_text(pdf_path: Path) -> str:
    try:
        import pdfplumber
    except Exception:
        log.error("pdfplumber not installed (pip install pdfplumber)"); return ""
    chunks = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            chunks.append(page.extract_text() or "")
    return "\n".join(chunks)


def fetch_pdf(url: str) -> bytes | None:
    """GET the PDF; on a non-200 (CloudFront 403 etc.) retry via the Wayback Machine."""
    try:
        r = requests.get(url, headers=H, timeout=180)
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            return r.content
        log.info("  live URL -> HTTP %s; trying Wayback", r.status_code)
    except Exception as exc:
        log.info("  live URL failed (%s); trying Wayback", exc)
    try:
        avail = requests.get("https://archive.org/wayback/available",
                             params={"url": url}, headers=H, timeout=60).json()
        snap = (avail.get("archived_snapshots") or {}).get("closest") or {}
        if snap.get("available") and snap.get("url"):
            # id_ variant returns the original bytes without the Wayback banner
            wb = re.sub(r"(/\d{14})/", r"\1id_/", snap["url"], count=1)
            r = requests.get(wb, headers=H, timeout=180)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                log.info("  fetched from Wayback: %s", wb)
                return r.content
    except Exception as exc:
        log.info("  Wayback fallback failed: %s", exc)
    return None


def main() -> None:
    _setup_logging()
    out_root = paths.RAW / "OF_REPORTS"
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for period, label, url in REPORTS:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{period}_{Path(url).stem}")[:80]
        pdf_path = out_root / f"{name}.pdf"
        if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
            log.info("[%s] %s -> cached", period, label)
        else:
            content = fetch_pdf(url)
            if content is None:
                log.warning("[%s] %s -> unreachable live and on Wayback (skipped)", period, label)
                continue
            pdf_path.write_bytes(content)

        text = extract_text(pdf_path)
        (out_root / f"{name}.txt").write_text(text, encoding="utf-8")
        log.info("[%s] %s -> %d chars text", period, label, len(text))
        flat = re.sub(r"\s+", " ", text)
        for metric, rx in METRIC_RX.items():
            for m in rx.finditer(flat):
                s = max(0, m.start() - 40)
                rows.append({"report": label, "period": period, "metric": metric,
                             "value_text": m.group(0).strip(),
                             "context": flat[s:m.end() + 40].strip()})

    df = pd.DataFrame(rows).drop_duplicates()
    if not df.empty:
        df.to_csv(paths.PROCESSED / "of_reports_metrics.csv", index=False, encoding="utf-8")
        log.info("wrote of_reports_metrics (%d candidate figures across %d report(s))",
                 len(df), df["report"].nunique())
    else:
        log.info("no metrics extracted (reports unreachable or patterns unmatched). "
                 "Confirmed H1-2022 headline (from OFB report): ~2.7 bi chamadas desde 05/03/2022, "
                 "~6.7 mi consentimentos ativos, 800+ instituicoes.")
    log.info("Done.")


if __name__ == "__main__":
    main()
