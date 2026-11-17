"""Sample end of the network build: cut raw scraped panels to the last finished quarter.

The scrapes in `Open_Finance_Debt/processed/` run past a quarter boundary (pair panel to
2026-07-31, endpoint tensor to 2026-08-07). The network sample ends at the last Friday
week of the latest finished quarter, so net_1 and net_2 read every raw input through
`apply()`, which drops rows dated after `NET_ASOF`. The scraped files are never
rewritten: the cut happens in memory, at load time.

`of_pair_totals` is pooled over all weeks and cannot be cut by date. It is rebuilt
from the cut weekly panel instead (an exact identity: verified 2026-11-16 that the
stored file equals sum / distinct weeks / min / max date of `of_pair_week` per pair).

Set NET_ASOF=none to read the panels uncut. VINTAGE_PINS holds the counts the
net_1 / net_2 asserts expect at each sample end.
"""
from __future__ import annotations

import logging
import os

import pandas as pd

_raw = os.environ.get("NET_ASOF", "2026-06-26").strip()
NET_ASOF: str | None = None if _raw.lower() in ("", "none") else _raw

PAIR_KEY = ["phase", "transmitter_id", "receiver_id"]
DATED = ("of_pair_week", "of_org_week", "of_org_status_week", "of_org_endpoint_week",
         "api_requests_evolution_panel", "funnels_panel", "funnels_org_week", "of_pair_api_week")

# Counts asserted by net_1 / net_2, by sample end. 2026-06-26 values are the
# pre-2026-08-29 pins (git 8688d5b); 2026-07-31 values are the pins it introduced.
VINTAGE_PINS = {
    "2026-06-26": {"edges": 240_845, "self_loop_rows": 2_904, "self_loop_pairs": 59,
                   "top100": 90.66,
                   "realized": {"transactional-data": 1943, "payment-initiation": 3105}},
    "2026-07-31": {"edges": 253_319, "self_loop_rows": 3_009, "self_loop_pairs": 60,
                   "top100": 90.04,
                   "realized": {"transactional-data": 1964, "payment-initiation": 3204}},
}


def pins() -> dict:
    """Pins for the active sample end (uncut runs use the latest scrape's pins)."""
    return VINTAGE_PINS[NET_ASOF or "2026-07-31"]


def pair_totals(pair_week: pd.DataFrame) -> pd.DataFrame:
    """Rebuild `of_pair_totals` from a (cut) `of_pair_week`, same columns and order.

    Columns: phase, transmitter_id, transmitter, receiver_id, receiver,
    total_alltime, n_weeks, first_date, last_date (dates as ISO strings).
    """
    names = (pair_week.groupby(PAIR_KEY, as_index=False)[["transmitter", "receiver"]]
             .first())
    agg = (pair_week.groupby(PAIR_KEY, as_index=False)
           .agg(total_alltime=("total", "sum"), n_weeks=("date", "nunique"),
                first_date=("date", "min"), last_date=("date", "max")))
    out = names.merge(agg, on=PAIR_KEY, validate="one_to_one")
    return out[["phase", "transmitter_id", "transmitter", "receiver_id", "receiver",
                "total_alltime", "n_weeks", "first_date", "last_date"]]


def apply(name: str, df: pd.DataFrame, log: logging.Logger | None = None) -> pd.DataFrame:
    """Return `df` cut to NET_ASOF if `name` is a dated raw panel; else unchanged."""
    if NET_ASOF is None or name not in DATED or "date" not in df.columns:
        return df
    n = len(df)
    out = df[df["date"] <= NET_ASOF].reset_index(drop=True)
    if log is not None:
        log.info("NET_ASOF %s: %s cut %d -> %d rows", NET_ASOF, name, n, len(out))
    return out


def funnel_coverage(cov: pd.DataFrame, fow: pd.DataFrame) -> pd.DataFrame:
    """Rebuild `funnels_org_coverage` on the roster of `cov` from a (cut) `funnels_org_week`.

    The roster (one row per funnel, variant, role, org) is kept. The aggregates are the
    ones check_of_consistency P5 verifies: n_weeks = rows, first/last date, n_over_one =
    sum of rate_gt_1, max_rate; a slot with no rows left is silent (empty, n_weeks 0).
    """
    slot = ["funnel", "variant", "role", "org_id"]
    g = (fow.groupby(slot, as_index=False)
         .agg(n_weeks=("date", "size"), first_date=("date", "min"),
              last_date=("date", "max"), n_over_one=("rate_gt_1", "sum"),
              max_rate=("rate", "max")))
    out = cov[slot + ["org_name"]].merge(g, on=slot, how="left")
    out["empty"] = out["n_weeks"].isna()
    out["n_weeks"] = out["n_weeks"].fillna(0).astype("int64")
    out["n_over_one"] = out["n_over_one"].fillna(0).astype("int64")
    return out[list(cov.columns)]


def pair_api_mix(api_week: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Rebuild `of_pair_api_mix` from a (cut) `of_pair_api_week` (exact identity,
    verified 2026-11-16): total_alltime = sum per pair x API, share_within_pair = its
    share of the pair's total."""
    k = PAIR_KEY + ["api_id"]
    out = (api_week.groupby(k, as_index=False)
           .agg(transmitter=("transmitter", "first"), receiver=("receiver", "first"),
                api_name=("api_name", "first"), total_alltime=("total", "sum")))
    out["share_within_pair"] = (out["total_alltime"]
                                / out.groupby(PAIR_KEY)["total_alltime"].transform("sum"))
    return out[cols]


def finish(name: str, df: pd.DataFrame, loader, log: logging.Logger | None = None) -> pd.DataFrame:
    """`apply()`, plus the rebuild of the pooled raw panels from their cut weekly source."""
    if NET_ASOF is None:
        return df
    if name == "of_pair_totals":
        return pair_totals(loader("of_pair_week"))
    if name == "of_pair_api_mix":
        return pair_api_mix(loader("of_pair_api_week"), list(df.columns))
    if name == "funnels_org_coverage":
        return funnel_coverage(df, loader("funnels_org_week"))
    return apply(name, df, log)
