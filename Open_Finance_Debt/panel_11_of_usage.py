"""panel_11_of_usage.py — refined per-institution Open Finance USAGE measure.

Author: Pedro Feijo de Moraes

Raw API-call volume is a noisy usage proxy (the OF administrator confirmed technical/polling traffic
overshadows real consented information flow). This builds a de-noised per-institution usage measure
that isolates **real consented data flow**, using the only per-institution axis the dashboard exposes
(`organisation`, by phase×role×week — see scrape_19 probe: status/endpoint are NOT per-institution).

Noise-reduction logic:
  - **Phase:** `open-data` is public (no consent) → the polling/heartbeat bulk; `transactional-data`
    calls REQUIRE a live customer consent → the real-usage signal.
  - **Role:** `client` (receiver) = an institution *consuming* others' data to decide credit — the
    credit-mechanism-relevant side; `server` (transmitter) = it provides data to others.

Per-institution measures (from of_org_week.csv, weekly 2023→2026):
  - `usage_receiver_share`  = mean weekly share of national transactional-data *client* traffic  (primary)
  - `usage_receiver_logvol` = log mean weekly transactional-data client call volume
  - `usage_transmitter_share`= same for the *server* side (data provision)
  - `consent_gated_ratio`   = org's transactional-data ÷ (open-data + transactional-data) volume
                              (how consent-gated the org's OF traffic is — high = real use, low = polling)
  - `credit_products` = # distinct credit-group product families the org publishes (of_products_index)
Cross-sectional (mean 2023-26) + quarterly. Mapped to `cnpj_root` (of_participation_institution).

CAVEAT: measured 2023→ only (dashboard history) — post the 2021 rollout; a post-treatment institution trait.

NOTE (2026-08, Phase C): of_org_week is now the FULL institution roster (scrape_20), so the shares
above are genuinely national. The denominator barely moves (the ~20 ranked institutions already
held ~100% of volume), but the panel gains the long tail of small participants — which is what
`consent_gated_ratio` needed: previously an org ranked in one phase but not the other scored a
hard 0 or 1 purely from ranking membership. Orgs are keyed on the dashboard `org_id` UUID, carried
into both outputs, because legal names are not unique across the full roster.

Outputs: processed/of_usage_institution.csv (1 row/org), processed/of_usage_institution_q.csv (org×quarter)

Usage (from Open-Finance/Code/Open_Fin/, after scrape_20 + panel_8):
    python Open_Finance_Debt/panel_11_of_usage.py
"""
from __future__ import annotations

import logging
import re
import sys
import unicodedata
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
log = logging.getLogger("of_usage")


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", str(s))
                  .encode("ascii", "ignore").decode().lower()).strip()


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "of_usage.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def main() -> None:
    _setup_logging()
    ow = pd.read_csv(PROC / "of_org_week.csv", parse_dates=["date"])
    ow["yq"] = ow["date"].dt.year * 4 + (ow["date"].dt.quarter - 1)

    # weekly national totals per (phase, role) → org share
    natl = ow.groupby(["date", "phase", "role"])["total"].sum().rename("natl").reset_index()
    ow = ow.merge(natl, on=["date", "phase", "role"], how="left")
    ow["share"] = ow["total"] / ow["natl"]

    td = ow[ow["phase"] == "transactional-data"]
    # key everything on the dashboard's org_id UUID (stable) and attach the display
    # name once; with the full roster (scrape_20) legal names are not unique.
    names = ow.drop_duplicates("org_id").set_index("org_id")["organisation"]

    def org_agg(df, role, pref):
        g = df[df["role"] == role].groupby("org_id").agg(
            **{f"{pref}_share": ("share", "mean"),
               f"{pref}_vol": ("total", "mean")}).reset_index()
        g[f"{pref}_logvol"] = np.log(g[f"{pref}_vol"].where(g[f"{pref}_vol"] > 0))
        return g.drop(columns=[f"{pref}_vol"])

    recv = org_agg(td, "client", "usage_receiver")
    tran = org_agg(td, "server", "usage_transmitter")

    # consent-gated ratio: transactional-data vs (open-data + transactional-data), both roles pooled
    vol = ow.groupby(["org_id", "phase"])["total"].sum().unstack(fill_value=0)
    cg = pd.DataFrame(index=vol.index)
    tdv = vol.get("transactional-data", 0.0)
    odv = vol.get("open-data", 0.0)
    cg["consent_gated_ratio"] = tdv / (tdv + odv).replace(0, np.nan)
    cg = cg.reset_index()

    cs = recv.merge(tran, on="org_id", how="outer").merge(cg, on="org_id", how="left")
    cs["organisation"] = cs["org_id"].map(names)

    # credit-product breadth (of_products_index, group == credit)
    try:
        prod = pd.read_csv(PROC / "of_products_index.csv")
        cr = prod[prod["group"].astype(str).str.lower().str.contains("credit", na=False)]
        cpc = cr.groupby("org")["family"].nunique().rename("credit_products").reset_index()
        cpc["norm"] = cpc["org"].map(_norm)
        cs["norm"] = cs["organisation"].map(_norm)
        cs = cs.merge(cpc[["norm", "credit_products"]], on="norm", how="left")
        cs["credit_products"] = cs["credit_products"].fillna(0).astype(int)
    except Exception as exc:
        log.warning("credit-product merge skipped: %s", exc)

    # CNPJ from the directory-based crosswalk (panel_12), joined on the dashboard's
    # org_id UUID rather than the display name: since scrape_20 the panel covers the
    # FULL participant roster (~400 orgs), where near-duplicate legal names collide.
    xw = pd.read_csv(PROC / "of_org_cnpj.csv", dtype={"cnpj_root": str})
    id2cnpj = (xw.dropna(subset=["cnpj_root"]).drop_duplicates("org_id")
               .set_index("org_id")["cnpj_root"].str.replace(r"\D", "", regex=True).str.zfill(8))
    cs["cnpj_root"] = cs["org_id"].map(id2cnpj)
    # attributes (segment/mandatory/hq) still from panel_8 by name
    part = pd.read_csv(PROC / "of_participation_institution.csv")
    part["norm"] = part["organisation"].map(_norm)
    cs["norm"] = cs["organisation"].map(_norm)
    attrs = [c for c in ["norm", "segment", "mandatory_s1s2", "hq_uf"] if c in part.columns]
    cs = cs.merge(part[attrs].drop_duplicates("norm"), on="norm", how="left").drop(columns=["norm"])

    cs = cs.sort_values("usage_receiver_share", ascending=False).reset_index(drop=True)
    cs.to_csv(PROC / "of_usage_institution.csv", index=False, encoding="utf-8")

    # quarterly org × quarter (transactional-data client share/vol)
    tdc = td[td["role"] == "client"]
    q = tdc.groupby(["org_id", "yq"]).agg(
        usage_receiver_share=("share", "mean"), vol=("total", "mean")).reset_index()
    q["usage_receiver_logvol"] = np.log(q["vol"].where(q["vol"] > 0))
    q = q.drop(columns="vol")
    q["organisation"] = q["org_id"].map(names)
    q["cnpj_root"] = q["org_id"].map(id2cnpj)
    q.to_csv(PROC / "of_usage_institution_q.csv", index=False, encoding="utf-8")

    log.info("wrote of_usage_institution (%d orgs) + of_usage_institution_q (%d org-quarters)",
             len(cs), len(q))
    top = cs.dropna(subset=["usage_receiver_share"]).head(8)[["organisation", "usage_receiver_share",
                                                              "consent_gated_ratio", "credit_products"]]
    log.info("top receiver-usage orgs:\n%s", top.to_string(index=False))
    log.info("Done.")


if __name__ == "__main__":
    main()
