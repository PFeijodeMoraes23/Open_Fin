"""scrape_10_of_reports.py — harvest aggregate Open Finance metrics from official report PDFs.

Author: Pedro Feijo de Moraes

The OF Dashboard's granular weekly metrics only start in 2023. The ONLY public source of
pre-2023 figures is the official OFB report PDFs (Relatório Semestral / Anual), which carry
period TOTALS (chamadas de APIs, consentimentos ativos, instituições participantes). This
downloads the reachable reports, extracts their text, and regex-scans for those headline
numbers. NOTE: as of this build only the 2022-H1 semestral report is publicly reachable;
2023+ reports return 403 (CloudFront) and need an archived/authorised source.

Outputs:
    raw/OF_REPORTS/<name>.pdf + <name>.txt
    processed/of_reports_metrics.csv     (report, period, metric, value_text, context)

Usage (from Open-Finance/Code/):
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

H = {"user-agent": "Mozilla/5.0 (Open_Finance_Debt research scraper)"}

# Known report PDFs (period, label, url). 2022-H1 confirmed reachable; others often 403.
REPORTS = [
    ("2022-H1", "Relatorio Semestral OFB (ago/2022)",
     "https://ob-public-files.s3.amazonaws.com/20220815_Relatorio_Semestral_OFB.pdf"),
    ("2023", "OFB Annual Report 2023",
     "https://ob-wp-media-files.s3.amazonaws.com/wp-content/uploads/2024/05/07141334/2023_OFB-Annual-Report.pdf"),
]

# metric -> regex (captures a number with pt-BR thousands/decimals + a magnitude word)
METRIC_RX = {
    "chamadas_apis": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)\s+(?:de\s+)?chamadas", re.I),
    "consentimentos": re.compile(r"([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil)\s+(?:de\s+)?consentimentos", re.I),
    "instituicoes": re.compile(r"([\d][\d.,]*)\s+institui\w+\s+participantes", re.I),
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


def main() -> None:
    _setup_logging()
    out_root = paths.RAW / "OF_REPORTS"
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for period, label, url in REPORTS:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{period}_{Path(url).stem}")[:80]
        pdf_path = out_root / f"{name}.pdf"
        try:
            r = requests.get(url, headers=H, timeout=180)
            if r.status_code != 200:
                log.warning("[%s] %s -> HTTP %s (skipped)", period, label, r.status_code)
                continue
            pdf_path.write_bytes(r.content)
        except Exception as exc:
            log.warning("[%s] download failed: %s", period, exc); continue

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
