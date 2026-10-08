"""panel_1_scr_aggregates.py — aggregate BCB SCR.data into tidy UF/cliente/modalidade panels.

Author: Pedro Feijo de Moraes

The SCR.data monthly files (shared/SCR/SCRData/planilhaYYYY/planilha_YYYYMM.csv) are
~300 MB each (≈50 GB total, 2012→2026). This streams each file with usecols + a per-file
groupby (memory-light), persists a per-month Parquet "part", then concatenates the parts
into final panels. Per-month parts make it fully resumable (a crash never loses computed
months; a re-run skips months whose part already exists). Foundation for panel_2.

Source columns (sep=';', decimal=','): data_base, uf, tcb, cliente, modalidade, …,
numero_de_operacoes (may be the confidentiality token '<= 15'), vencido_acima_de_15_dias,
carteira_ativa, carteira_inadimplida_arrastada, ativo_problematico.

Outputs (processed/, gitignored):
    scr_carteira_by_uf.csv/.parquet           date, uf, carteira_ativa, ativo_problematico,
                                              vencido15, carteira_inadimplida, n_operacoes,
                                              inadimplencia_pct, ativo_problematico_pct
    scr_carteira_by_uf_cliente.csv/.parquet   + cliente (PF/PJ)
    scr_carteira_by_modalidade.csv/.parquet   date, cliente, modalidade, …
    _scr_parts/<level>__YYYYMM.parquet        per-month parts (resume state)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/panel_1_scr_aggregates.py --limit-files 1   # quick test
    python Open_Finance_Debt/panel_1_scr_aggregates.py                   # full (resumable; ~15-20 min)
    python Open_Finance_Debt/panel_1_scr_aggregates.py --annual          # Dec snapshots only (fast)
    python Open_Finance_Debt/panel_1_scr_aggregates.py --finalize-only   # rebuild CSVs from parts
"""
from __future__ import annotations

import argparse
import datetime as dt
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

import pandas as pd  # noqa: E402

SCR_ROOT = (paths._ofp.SCR if getattr(paths, "_ofp", None) else paths.OPEN_FINANCE / "shared" / "SCR") / "SCRData"
AVENCER = ["a_vencer_ate_90_dias", "a_vencer_de_91_ate_360_dias", "a_vencer_de_361_ate_1080_dias",
           "a_vencer_de_1081_ate_1800_dias", "a_vencer_de_1801_ate_5400_dias", "a_vencer_acima_de_5400_dias"]
VALUE_COLS = AVENCER + ["vencido_acima_de_15_dias", "carteira_ativa",
                        "carteira_inadimplida_arrastada", "ativo_problematico"]
USE = ["uf", "cliente", "modalidade", "numero_de_operacoes"] + VALUE_COLS
PARTS = paths.PROCESSED / "_scr_parts"
# level -> (group keys, output panel name, sort columns)
LEVELS = {
    "by_uf":            (["uf"], "scr_carteira_by_uf", ["date", "uf"]),
    "by_uf_cliente":    (["uf", "cliente"], "scr_carteira_by_uf_cliente", ["date", "uf", "cliente"]),
    "by_modalidade":    (["cliente", "modalidade"], "scr_carteira_by_modalidade", ["date", "cliente", "modalidade"]),
    "by_uf_modalidade": (["uf", "modalidade"], "scr_carteira_by_uf_modalidade", ["date", "uf", "modalidade"]),
}
log = logging.getLogger("scr_agg")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "scr_agg.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def list_files(annual: bool) -> list[Path]:
    files = sorted(SCR_ROOT.glob("planilha20*/planilha_*.csv"))
    return [f for f in files if f.stem.endswith("12")] if annual else files


def month_of(path: Path) -> str:
    m = re.search(r"planilha_(\d{6})", path.stem)
    return m.group(1) if m else path.stem


def aggregate_file(path: Path) -> dict[str, pd.DataFrame]:
    """Per-month groupby for each level; returns DataFrames with raw value-column names + date."""
    df = pd.read_csv(path, sep=";", decimal=",", usecols=USE,
                     dtype={"uf": "category", "cliente": "category", "modalidade": "category",
                            "numero_de_operacoes": "string"},
                     encoding="utf-8", on_bad_lines="skip", low_memory=True)
    df["n_operacoes"] = pd.to_numeric(df["numero_de_operacoes"], errors="coerce")  # '<= 15' -> NaN
    agg = {c: "sum" for c in VALUE_COLS}; agg["n_operacoes"] = "sum"
    ym = month_of(path)
    date = dt.date(int(ym[:4]), int(ym[4:6]), 1)
    out = {}
    for level, (keys, _name, _sort) in LEVELS.items():
        g = df.groupby(keys, observed=True).agg(agg).reset_index()
        g.insert(0, "date", date)
        out[level] = g
    return out


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"vencido_acima_de_15_dias": "vencido15",
                            "carteira_inadimplida_arrastada": "carteira_inadimplida"})
    df["inadimplencia_pct"] = 100 * df["vencido15"] / df["carteira_ativa"]
    df["ativo_problematico_pct"] = 100 * df["ativo_problematico"] / df["carteira_ativa"]
    return df


def finalize_from_parts() -> None:
    for level, (_keys, name, sort) in LEVELS.items():
        parts = sorted(PARTS.glob(f"{level}__*.parquet"))
        if not parts:
            log.warning("no parts for %s", level); continue
        df = pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)
        df = _finalize(df).sort_values(sort).reset_index(drop=True)
        df.to_csv(paths.PROCESSED / f"{name}.csv", index=False, encoding="utf-8")
        try:
            df.to_parquet(paths.PROCESSED / f"{name}.parquet", index=False)
        except Exception:
            pass
        log.info("wrote %s (%d rows, %d months)", name, len(df), df["date"].nunique())


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate SCR.data into UF/cliente/modalidade panels.")
    ap.add_argument("--annual", action="store_true", help="December snapshots only")
    ap.add_argument("--limit-files", type=int, default=None, help="process only first N pending files (test)")
    ap.add_argument("--force", action="store_true", help="reprocess all (ignore existing parts)")
    ap.add_argument("--finalize-only", action="store_true", help="just rebuild CSVs from existing parts")
    args = ap.parse_args()

    _setup_logging()
    PARTS.mkdir(parents=True, exist_ok=True)
    if args.finalize_only:
        finalize_from_parts(); log.info("Done."); return

    files = list_files(args.annual)
    todo = [f for f in files if args.force or not (PARTS / f"by_uf__{month_of(f)}.parquet").exists()]
    if args.limit_files:
        todo = todo[:args.limit_files]
    log.info("SCR aggregate: %d files total, %d to process (annual=%s)", len(files), len(todo), args.annual)

    for i, f in enumerate(todo, 1):
        t0 = dt.datetime.now(dt.timezone.utc)
        try:
            parts = aggregate_file(f)
        except Exception as exc:
            log.error("  %s failed: %s", f.name, exc); continue
        ym = month_of(f)
        for level, g in parts.items():
            g.to_parquet(PARTS / f"{level}__{ym}.parquet", index=False)
        secs = (dt.datetime.now(dt.timezone.utc) - t0).total_seconds()
        log.info("  [%d/%d] %s -> %d UF rows (%.1fs)", i, len(todo), f.name, len(parts["by_uf"]), secs)

    finalize_from_parts()
    log.info("Done.")


if __name__ == "__main__":
    main()
