"""Choke edges with a volume floor, read from the stored `net_edge_dependency_quarter`.

`net_3_structure` flags an edge as a choke point when `share_in > 0.5`, with no floor,
so a receiver with one adjusted call a quarter is "100% dependent" on whoever sent it.
This module leaves that panel and its flag untouched and adds, in memory:

- `rx_inflow`: the receiver's adjusted inflow in that quarter and phase. It is the sum
  of `w_adj` over the receiver's edges in the panel (identity verified 2026-11-16:
  `w_adj / rx_inflow == share_in` to machine precision).
- `choke_floored`: `choke_flag` and `rx_inflow >= CHOKE_FLOOR`.

The floor is an absolute 10,000 adjusted calls a quarter (Pedro, Q4, 2026-11-16).
"""
from __future__ import annotations

import pandas as pd

CHOKE_FLOOR = 10_000.0


def add_floor(dep: pd.DataFrame, floor: float = CHOKE_FLOOR) -> pd.DataFrame:
    """`dep` with `rx_inflow` and `choke_floored` added (a copy)."""
    d = dep.copy()
    d["rx_inflow"] = d.groupby(["quarter", "phase", "receiver_id"])["w_adj"].transform("sum")
    d["choke_floored"] = d["choke_flag"].fillna(False).astype(bool) & (d["rx_inflow"] >= floor)
    return d


def counts(dep: pd.DataFrame, quarter: str, floor: float = CHOKE_FLOOR) -> pd.DataFrame:
    """Raw and floored choke counts by phase for one quarter."""
    d = add_floor(dep[dep["quarter"] == quarter], floor)
    return (d.groupby("phase")[["choke_flag", "choke_floored"]].sum().astype(int)
            .rename(columns={"choke_flag": "raw", "choke_floored": "floored"}))
