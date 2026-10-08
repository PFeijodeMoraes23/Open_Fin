"""panel_3_competition.py — concentration / market-share / competition metrics.

Author: Pedro Feijo de Moraes

From of_org_week / of_api_week (scrape_11) builds the competition layer:

  * market shares + rank per institution per week (within the ranked set)
  * concentration per (week, phase, role): HHI, CR4, CR8, top player, coverage vs total
  * API/product concentration per (week, phase)
  * transmitter (server) vs receiver (client) volume over time
  * per-institution growth (first vs last observed week)

NOTE (2026-08, Phase C): `of_org_week` is now the FULL institution universe, pulled
per-institution by scrape_20 via the transmitters/receivers filters — not the old
top-20 ranking. HHI/CR4/CR8 are therefore population values rather than "among the
ranked majors". Expect the LEVELS to move only slightly: measured on the old ranked
panel, `coverage_pct` was already ~100 (median 100.0, min 96.7), i.e. the top-20 carried
essentially all call volume and the ~400-institution tail is numerically negligible for
share-weighted measures. What the full roster does fix is the EXTENSIVE margin —
`n_orgs`, entry/exit composition, and first/last-observed weeks were previously
artefacts of breaking into the ranking (see panel_8). `coverage_pct` is retained purely
as a scraper-integrity check against the evolution panel.

Outputs (processed/):
    competition_concentration.csv      date, phase, role, n_orgs, hhi, cr4, cr8, top_org,
                                       top_share, ranked_total, coverage_pct
    competition_org_shares.csv         date, phase, role, organisation, total, share, rank
    competition_api_concentration.csv  date, phase, n_apis, hhi, cr4, top_api, top_share
    competition_growth.csv             phase, role, organisation, first_date, last_date,
                                       total_first, total_last, growth_x

Usage (from Open-Finance/Code/Open_Fin/, after scrape_11):
    python Open_Finance_Debt/panel_3_competition.py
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

import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
log = logging.getLogger("competition_metrics")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "competition_metrics.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _concentration(df: pd.DataFrame, keys: list[str], label_col: str):
    """shares/rank within each key group + HHI/CR rollup."""
    df = df.copy()
    df["share"] = df["total"] / df.groupby(keys)["total"].transform("sum")
    df["rank"] = df.groupby(keys)["total"].rank(ascending=False, method="first")
    roll = []
    for k, g in df.groupby(keys):
        g = g.sort_values("total", ascending=False)
        sh = g["share"].to_numpy()
        top = g.iloc[0]
        rec = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        rec.update({"n": int(len(g)), "hhi": float((sh ** 2).sum() * 10000),
                    "cr4": float(sh[:4].sum() * 100), "cr8": float(sh[:8].sum() * 100),
                    "top": top[label_col], "top_share": float(top["share"] * 100),
                    "ranked_total": float(g["total"].sum())})
        roll.append(rec)
    return df, pd.DataFrame(roll)


def main() -> None:
    _setup_logging()
    org = pd.read_csv(PROC / "of_org_week.csv", parse_dates=["date"]) if (PROC / "of_org_week.csv").exists() else None
    api = pd.read_csv(PROC / "of_api_week.csv", parse_dates=["date"]) if (PROC / "of_api_week.csv").exists() else None
    if org is None or org.empty:
        log.error("of_org_week.csv missing/empty — run scrape_11 first."); raise SystemExit(2)

    # --- institution concentration ---
    shares, conc = _concentration(org, ["date", "phase", "role"], "organisation")
    shares[["date", "phase", "role", "organisation", "total", "share", "rank"]].to_csv(
        PROC / "competition_org_shares.csv", index=False, encoding="utf-8")

    # coverage vs week total (evolution panel)
    evo = PROC / "api_requests_evolution_panel.csv"
    if evo.exists():
        e = pd.read_csv(evo, parse_dates=["date"])[["phase", "date", "total"]].rename(columns={"total": "week_total"})
        conc = conc.merge(e, on=["phase", "date"], how="left")
        conc["coverage_pct"] = 100 * conc["ranked_total"] / conc["week_total"]
        # Phase C: the panel is the full universe, so this must be ~100. Anything
        # outside [95, 105] means the per-institution pull is incomplete.
        off = conc["coverage_pct"].dropna()
        off = off[(off < 95) | (off > 105)]
        if len(off):
            log.warning("coverage_pct outside [95,105] for %d (week,phase,role) rows "
                        "(min %.1f, max %.1f) — check scrape_20 completeness",
                        len(off), off.min(), off.max())
    conc = conc.rename(columns={"n": "n_orgs", "top": "top_org"}).sort_values(["phase", "role", "date"])
    conc.to_csv(PROC / "competition_concentration.csv", index=False, encoding="utf-8")
    log.info("concentration: %d (week,phase,role) rows", len(conc))

    # --- API concentration ---
    if api is not None and not api.empty:
        _, apiconc = _concentration(api, ["date", "phase"], "api_name")
        apiconc = apiconc.rename(columns={"n": "n_apis", "top": "top_api"}).sort_values(["phase", "date"])
        apiconc.to_csv(PROC / "competition_api_concentration.csv", index=False, encoding="utf-8")
        log.info("api concentration: %d (week,phase) rows", len(apiconc))

    # --- per-institution growth (first vs last observed week) ---
    g = org.sort_values("date")
    first = g.groupby(["phase", "role", "organisation"]).first().reset_index()
    last = g.groupby(["phase", "role", "organisation"]).last().reset_index()
    grow = first.merge(last, on=["phase", "role", "organisation"], suffixes=("_first", "_last"))
    grow["growth_x"] = grow["total_last"] / grow["total_first"]
    grow = grow[["phase", "role", "organisation", "date_first", "date_last",
                 "total_first", "total_last", "growth_x"]].sort_values(["phase", "role", "growth_x"], ascending=False)
    grow.to_csv(PROC / "competition_growth.csv", index=False, encoding="utf-8")

    # quick console read on the headline (transactional transmitters)
    tt = conc[(conc["phase"] == "transactional-data") & (conc["role"] == "server")].sort_values("date")
    if not tt.empty:
        a, b = tt.iloc[0], tt.iloc[-1]
        log.info("transactional transmitters HHI: %.0f (%s) -> %.0f (%s); CR4 %.1f%%->%.1f%%",
                 a["hhi"], a["date"].date(), b["hhi"], b["date"].date(), a["cr4"], b["cr4"])
    log.info("Done.")


if __name__ == "__main__":
    main()
