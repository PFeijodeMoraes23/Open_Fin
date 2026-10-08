"""scrape_3_consents.py — Phase B: active + unique consents (transactional-data).

Author: Pedro Feijo de Moraes

Pulls the "Consentimentos ativos" and "Consentimentos únicos" pages (see DISCOVERY.md):

    POST /api/consents          {dates[], role}  -> {date, value}             (active consents)
    POST /api/unique-consents   {dates[], role}  -> {_id, date, cpf, cnpj}    (unique consents)

role = server (Perspectiva do Transmissor) | client (Perspectiva do Receptor).
Consents live only under the transactional-data phase.

Outputs:
    raw/transactional-data/consents-active-<role>.json
    raw/transactional-data/consents-unique-<role>.json
    processed/consents_active_panel.csv/.parquet      (role, date, value)
    processed/consents_unique_panel.csv/.parquet       (role, date, cpf, cnpj)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_3_consents.py
"""
from __future__ import annotations

import json
import logging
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

ROLES = ["server", "client"]
log = logging.getLogger("consents")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "consents.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _archive(section: str, rows: list) -> None:
    out_dir = paths.RAW / "transactional-data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{section}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _write(df: pd.DataFrame, name: str, sort_cols: list) -> None:
    if df.empty:
        log.warning("panel %s is empty; skipping", name)
        return
    df = df.sort_values(sort_cols).reset_index(drop=True)
    df.to_csv(paths.PROCESSED / f"{name}.csv", index=False, encoding="utf-8")
    try:
        df.to_parquet(paths.PROCESSED / f"{name}.parquet", index=False)
    except Exception as exc:
        log.warning("parquet write failed for %s: %s", name, exc)
    log.info("wrote %s  (%d rows)", name, len(df))


def main() -> None:
    _setup_logging()
    dates = dh.weekly_fridays()
    log.info("Consents pull: %d weekly candidates (%s .. %s)", len(dates), dates[0][:10], dates[-1][:10])

    active_rows, unique_rows = [], []
    for role in ROLES:
        active = dh.fetch_chunked("/api/consents", {"role": role}, dates, merge_key="date")
        _archive(f"consents-active-{role}", active)
        for d in active:
            active_rows.append({"role": role, "date": dh.to_date(d.get("date")), "value": d.get("value")})
        log.info("[%s] active consents: %d weekly points", role, len(active))

        unique = dh.fetch_chunked("/api/unique-consents", {"role": role}, dates, merge_key="_id")
        _archive(f"consents-unique-{role}", unique)
        for d in unique:
            unique_rows.append({"role": role, "date": dh.to_date(d.get("date") or d.get("_id")),
                                "cpf": d.get("cpf"), "cnpj": d.get("cnpj")})
        log.info("[%s] unique consents: %d weekly points", role, len(unique))

    _write(pd.DataFrame(active_rows), "consents_active_panel", ["role", "date"])
    _write(pd.DataFrame(unique_rows), "consents_unique_panel", ["role", "date"])
    log.info("Done.")


if __name__ == "__main__":
    main()
