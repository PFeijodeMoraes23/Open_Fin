"""scrape_17_confounders.py — assemble the national monthly CONFOUNDER / control panel.

Author: Pedro Feijo de Moraes

The identification designs (see Drafts/Open_Fin/Open_Finance_Debt/IDENTIFICATION.md) must condition the
Open-Finance-data-sharing effect on the macro/policy shocks that also span 2020–2023. This
assembles those controls into one monthly national panel:

  - Macro rates/activity — read from processed/bcb_sgs_panel.csv (no re-scrape): Meta Selic (432),
    IPCA 12m (13522), desocupação PNAD (24369), taxa média PF (20716), spread (20783).
  - PIX adoption — national from shared/PIX: quarterly PF-payer counts (pix_muni_panel, summed to
    Brazil) and cumulative live institutions (pix_participant_entry, by entry month). PIX is THE key
    simultaneity threat to the OF story (same regulator/cohort), so it must be a control, not a dummy.
  - Program / policy indicators — documented dates (Auxílio Emergencial, COVID forbearance, consignado
    margin steps, Desenrola, and the OF phase step) encoded as dummies / step variables.

This does not scrape SCR/IF.Data/ESTBAN (already on disk); municipal PIX for the Bartik exposure
(panel_9) is read there directly from shared/PIX/pix_muni_panel.csv.

Output: processed/confounders_panel.csv   (monthly, national, 2019-01 → latest available)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_17_confounders.py
"""
from __future__ import annotations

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
from utils import paths  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
PIX_DIR = paths.OPEN_FINANCE / "shared" / "PIX"
START = "2019-01-01"
log = logging.getLogger("confounders")

# SGS series already in bcb_sgs_panel -> tidy control columns.
SGS_CONTROLS = {432: "selic_meta_pct", 13522: "ipca_12m_pct", 24369: "unemployment_pct",
                20716: "pf_credit_rate_pct", 20783: "credit_spread_pp"}

# Documented policy windows (see IDENTIFICATION.md §4 / Appendix B).
OF_PHASES = [("2021-02-01", 1), ("2021-08-13", 2), ("2021-10-29", 3), ("2021-12-15", 4)]
# Auxílio Emergencial: 2020 rounds (Apr–Dec, ~R$293 bi total) and 2021 rounds (Apr–Oct, ~R$65 bi).
AUXILIO_WINDOWS = [("2020-04-01", "2020-12-31", 293.0 / 9), ("2021-04-01", "2021-10-31", 65.0 / 7)]
FORBEARANCE = ("2020-03-01", "2021-12-31")     # CMN Res. 4.782/4.791 renegotiation window
DESENROLA = ("2023-07-17", "2024-03-31")
CONSIGNADO_MARGIN = [("1900-01-01", 35.0), ("2021-04-01", 40.0), ("2022-03-01", 45.0)]  # % steps


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "confounders.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _read_csv(path: Path, **kw) -> pd.DataFrame | None:
    if not path.exists():
        log.warning("missing %s", path.name); return None
    try:
        return pd.read_csv(path, encoding="utf-8", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", **kw)


def macro_controls(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Monthly macro controls reindexed from bcb_sgs_panel (forward-filled within month)."""
    sgs = _read_csv(PROC / "bcb_sgs_panel.csv", parse_dates=["date"])
    out = pd.DataFrame(index=idx)
    if sgs is None:
        log.warning("bcb_sgs_panel missing — macro controls skipped"); return out
    for code, col in SGS_CONTROLS.items():
        s = sgs[sgs["series_code"] == code][["date", "value"]].dropna().sort_values("date")
        if s.empty:
            continue
        m = (s.set_index("date")["value"].resample("MS").mean().reindex(idx).ffill())
        out[col] = m
    return out


def pix_adoption(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """National PIX adoption: quarterly PF payers (→ monthly ffill) + cumulative live institutions."""
    out = pd.DataFrame(index=idx)
    muni = _read_csv(PIX_DIR / "pix_muni_panel.csv")
    if muni is not None and {"year", "quarter", "QT_PES_PagadorPF"}.issubset(muni.columns):
        q = muni.groupby(["year", "quarter"])["QT_PES_PagadorPF"].sum().reset_index()
        q["date"] = pd.to_datetime(dict(year=q["year"], month=q["quarter"] * 3 - 2, day=1))
        s = q.set_index("date")["QT_PES_PagadorPF"].reindex(idx).ffill()
        out["pix_payers_pf_natl"] = s
    ent = _read_csv(PIX_DIR / "pix_participant_entry.csv")
    if ent is not None and "entry_anomes" in ent.columns:
        e = ent.dropna(subset=["entry_anomes"]).copy()
        e["entry_date"] = pd.to_datetime(e["entry_anomes"].astype(int).astype(str), format="%Y%m", errors="coerce")
        counts = e.dropna(subset=["entry_date"]).groupby("entry_date").size().sort_index().cumsum()
        out["pix_institutions_live"] = counts.reindex(idx).ffill().fillna(0)
    return out


def _step(idx, breaks):
    """Right-continuous step series from (date, value) breakpoints."""
    s = pd.Series(np.nan, index=idx)
    for d, v in breaks:
        s.loc[idx >= pd.Timestamp(d)] = v
    return s


def policy_indicators(idx: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=idx)
    out["of_phase"] = _step(idx, [("1900-01-01", 0)] + OF_PHASES).astype(int)
    aux_active = pd.Series(0, index=idx); aux_disb = pd.Series(0.0, index=idx)
    for a, b, monthly_bi in AUXILIO_WINDOWS:
        m = (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))
        aux_active.loc[m] = 1; aux_disb.loc[m] = monthly_bi
    out["auxilio_active"] = aux_active
    out["auxilio_disb_brl_bi_approx"] = aux_disb
    out["forbearance_active"] = ((idx >= pd.Timestamp(FORBEARANCE[0])) & (idx <= pd.Timestamp(FORBEARANCE[1]))).astype(int)
    out["desenrola_active"] = ((idx >= pd.Timestamp(DESENROLA[0])) & (idx <= pd.Timestamp(DESENROLA[1]))).astype(int)
    out["consignado_margin_pct"] = _step(idx, CONSIGNADO_MARGIN)
    return out


def main() -> None:
    _setup_logging()
    end = pd.Timestamp.today().normalize().replace(day=1)
    idx = pd.date_range(START, end, freq="MS")
    idx.name = "date"
    df = pd.concat([macro_controls(idx), pix_adoption(idx), policy_indicators(idx)], axis=1)
    df = df.reset_index()

    out = PROC / "confounders_panel.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    try:
        df.to_parquet(PROC / "confounders_panel.parquet", index=False)
    except Exception:
        pass
    log.info("wrote confounders_panel (%d months, %s..%s, %d cols)",
             len(df), df["date"].min().date(), df["date"].max().date(), df.shape[1] - 1)
    have = [c for c in df.columns if c != "date" and df[c].notna().any()]
    log.info("columns with data: %s", have)
    log.info("Done.")


if __name__ == "__main__":
    main()
