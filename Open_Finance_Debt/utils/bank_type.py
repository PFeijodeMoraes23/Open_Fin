"""Canonical B/D (brick-and-mortar vs digital) classification.

Single source of truth for the bank-type split used by the network project
(`net_5_attributes.py`, `net_6_outcomes.py`, `net_7_gravity.py`) and by the credit
analysis (`analysis_12_institution_usage.py`).

The classification is NOT derived here. It is read from the Deposit-Competition
panel `market_panel_with_fees.csv` produced by `Egan_et_al_2025_Rep`, which is the
original and authoritative definition; this module only loads it and normalizes the
join key. Nothing downstream may re-derive the split — that is what this module
exists to prevent.

Before this module existed the same recipe was pasted verbatim into three files
(`analysis_12_institution_usage.bank_type_map`, `net_5_attributes.bank_type_map`,
`net_6_outcomes.bank_type_map`). They agreed only because nobody had yet edited one
of them. A correction to how the panel is read now happens in one place.

THE FLAG. The panel carries `is_B`: **1 = brick-and-mortar (B), 0 = digital (D)**.
Note the polarity — it is the inverse of the older `is_D`, so a careless read
silently swaps every institution. This module converts once, here, and everything
downstream consumes the resulting 'B'/'D' strings.

LEGACY FALLBACK. Panels built before `is_B` existed encoded the split implicitly as
`CODMUN_IBGE == 0` (a branchless bank reports no ESTBAN municipality). If `is_B` is
absent this module falls back to that proxy and logs a WARNING, because the proxy is
what the `is_B` rebuild was introduced to correct: it reads the absence of branch
reporting rather than a business model, so an institution that is digital in
substance but reports a municipality comes out "B". Never treat a fallback run as
publishable.

Group level: the flag is taken at the leader CNPJ root (`CNPJ_Lider`, first 8
digits). Rows are aggregated with "any digital row makes the group digital", which
preserves the historical behavior; a root whose rows disagree is logged.

Read-only: this module never writes to the Deposit-Competition project.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import pandas as pd

from . import paths

log = logging.getLogger(__name__)

EGAN = paths.OPEN_FINANCE / "BCB" / "Egan_et_al_2025_Rep" / "processed"
MARKET_CSV = EGAN / "market_panel_with_fees.csv"
MARKET_PQ = EGAN / "market_panel_with_fees.parquet"

KEY_COL = "CNPJ_Lider"
FLAG_COL = "is_B"          # 1 = brick-and-mortar, 0 = digital
LEGACY_FLAG_COL = "CODMUN_IBGE"   # pre-is_B panels: digital iff == 0


def cnpj_root(s: pd.Series) -> pd.Series:
    """CNPJ-ish column -> 8-digit root string; blanks become NA.

    Strips a float-ish tail (``12345678.0``) and any non-digits, truncates to the
    first 8 characters and left-pads. This is the join key every consumer uses.
    """
    x = s.astype("string").str.split(".").str[0].str.replace(r"\D", "", regex=True)
    x = x.where(x.str.len().fillna(0) > 0)
    return x.str[:8].str.zfill(8)


def _read_market(cols: list[str]) -> pd.DataFrame:
    if MARKET_PQ.exists():
        return pd.read_parquet(MARKET_PQ, columns=cols)
    if MARKET_CSV.exists():
        return pd.read_csv(MARKET_CSV, usecols=cols, dtype=str)
    raise FileNotFoundError(
        f"Deposit-Competition market panel not found. Looked for {MARKET_PQ} and "
        f"{MARKET_CSV}. Build it in Egan_et_al_2025_Rep first; the B/D "
        f"classification is read from there and is not derived locally.")


def _available_cols() -> set[str]:
    """Column names of the panel, read without loading the body."""
    if MARKET_PQ.exists():
        import pyarrow.parquet as pq
        return set(pq.ParquetFile(MARKET_PQ).schema.names)
    if MARKET_CSV.exists():
        return set(pd.read_csv(MARKET_CSV, nrows=0).columns)
    return set()


@lru_cache(maxsize=1)
def bank_type_map() -> pd.Series:
    """cnpj_root -> 'B'/'D' from the Deposit-Competition market panel (read-only).

    Prefers the explicit `is_B` flag; falls back to the legacy `CODMUN_IBGE == 0`
    proxy with a warning. Cached — the panel is large and several callers ask for
    this within one run.
    """
    have = _available_cols()
    if KEY_COL not in have:
        raise KeyError(
            f"market panel has no {KEY_COL!r} column, so the B/D map cannot be "
            f"keyed. Update utils/bank_type.py — it is the only place the "
            f"classification is read.")

    if FLAG_COL in have:
        mp = _read_market([KEY_COL, FLAG_COL])
        flag = pd.to_numeric(mp[FLAG_COL], errors="coerce")
        # is_B: 1 -> brick-and-mortar, 0 -> digital. Inverted here, once.
        mp["is_D"] = flag.eq(0)
        mp.loc[flag.isna(), "is_D"] = pd.NA
        source = FLAG_COL
    elif LEGACY_FLAG_COL in have:
        mp = _read_market([KEY_COL, LEGACY_FLAG_COL])
        mp["is_D"] = mp[LEGACY_FLAG_COL].astype(str).str.split(".").str[0] == "0"
        source = f"{LEGACY_FLAG_COL} == 0 (LEGACY PROXY)"
        log.warning(
            "market panel has no %r column; falling back to the legacy %s proxy. "
            "That proxy is what the is_B rebuild exists to correct, so treat this "
            "run as provisional and do not publish from it.", FLAG_COL, LEGACY_FLAG_COL)
    else:
        raise KeyError(
            f"market panel carries neither {FLAG_COL!r} nor {LEGACY_FLAG_COL!r}, so "
            f"B/D cannot be read. If the schema changed, update utils/bank_type.py "
            f"— it is the only place the classification is read.")

    mp["cnpj_root"] = cnpj_root(mp[KEY_COL])
    mp = mp.dropna(subset=["cnpj_root", "is_D"])
    grp = mp.groupby("cnpj_root")["is_D"]

    # A root whose rows disagree is a data question, not something to average away.
    mixed = int((grp.nunique() > 1).sum())
    if mixed:
        log.warning("%d cnpj_root(s) carry mixed B/D rows in the market panel; "
                    "resolving each as digital if ANY row is digital", mixed)

    out = grp.max().map({True: "D", False: "B"})
    if out.empty:
        raise ValueError(
            "market panel yielded an empty bank-type map. An empty map silently "
            "unclassifies every institution downstream, so this raises instead.")
    log.info("bank_type_map: %d cnpj_roots (%d D / %d B) from %s",
             len(out), int((out == "D").sum()), int((out == "B").sum()), source)
    return out


def normalize_bd(s: pd.Series) -> pd.Series:
    """Coerce a mixed B/D column to the canonical 'B'/'D' strings, else NA.

    Accepts the booleans some producers store and the strings others do; anything
    outside {B, D} becomes NA rather than being guessed at.
    """
    raw = s.map({True: "D", False: "B", "D": "D", "B": "B"})
    return raw.where(raw.isin(["B", "D"]))
