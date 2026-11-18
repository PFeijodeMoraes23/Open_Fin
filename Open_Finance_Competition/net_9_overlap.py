"""net_9_overlap.py — customer-overlap covariates for transactional-data dyads (Part E1).

Author: Pedro Feijo de Moraes

For every non-self transactional-data dyad of `net_dyads`, two measures of how much the
two institutions' depositors overlap geographically, from the thesis market panel
(read-only) in the reference quarter 2022Q4:

* expected common customers  C_ij = sum_m N_m * pi_im * pi_jm,  logC = log1p(C)
* footprint overlap          O_ij = sum_m min(s_im, s_jm)

where m runs over minimum comparable areas (MCA), N_m is the area's population
(`pop_total`), pi_im = D_im / sum_k D_km is institution i's deposit market share in m (the
sum over every conglomerate with deposits in m) and s_im = D_im / sum_m D_im is the share
of i's own deposits booked in m, with D_im = `total_deposits`.

Geography exists only for brick-and-mortar conglomerates reported through ESTBAN. Digital
conglomerates and conglomerates known only through IF.Data sit in a single NATIONAL
pseudo-area (reply E0), so overlap is undefined for them, as for payment institutions
(Pedro, 2026-11-18, Q-E1). Rows in `NATIONAL` and in `UNKNOWN_1504752` (a municipality
missing from the MCA crosswalk) are excluded before any share is computed (Q-E4).

Flags, never drop or impute: `overlap_defined`, and `reason_missing` in {no_root,
not_in_panel, digital, no_geography}, one per dyad under its worst end, in that order of
precedence (as in reply E0).

Output: `net_dyad_overlap` (csv and parquet) in paths.PROCESSED. No existing panel is
rewritten. The z-scores are NOT stored: they are computed on the estimation sample in
net_7b_gravity_overlap.py.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
MARKET = paths.OPEN_FINANCE / "BCB" / "Egan_et_al_2025_Rep" / "processed" / "market_panel.parquet"
TD = "transactional-data"
REF_YEAR, REF_QUARTER = 2022, 4
DROP_AREAS = ("NATIONAL", "UNKNOWN_1504752")
REASONS = ("no_root", "not_in_panel", "digital", "no_geography")   # precedence order
E0_DEFINED = 273            # reply E0, column B: the definition must reproduce it
COLS = ["CodConglomeradoPrudencial", "CNPJ_Lider", "mca_code", "year", "quarter",
        "total_deposits", "pop_total", "is_B", "congl_is_digital", "Source"]
OUT_COLS = ["phase", "transmitter_id", "receiver_id", "root_tx", "root_rx",
            "status_tx", "status_rx", "overlap_defined", "reason_missing",
            "C", "logC", "O", "n_areas_tx", "n_areas_rx", "n_common_areas"]

log = logging.getLogger("net_9_overlap")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")


def _load(name: str) -> pd.DataFrame:
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    raise SystemExit(f"required panel {name} missing from {PROC}")


def load_market() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(status per conglomerate root in 2022Q4, deposits by root x real area)."""
    m = pd.read_parquet(MARKET, columns=COLS)
    m = m[(m["year"] == REF_YEAR) & (m["quarter"] == REF_QUARTER)].copy()
    m["root"] = m["CNPJ_Lider"].astype("int64").astype(str).str.zfill(8)
    log.info("market panel %dQ%d: %d rows, %d conglomerates", REF_YEAR, REF_QUARTER,
             len(m), m["CodConglomeradoPrudencial"].nunique())

    unk = m[m["mca_code"] == "UNKNOWN_1504752"]
    for code, g in unk.groupby("CodConglomeradoPrudencial"):
        tot = m.loc[m["CodConglomeradoPrudencial"] == code, "total_deposits"].sum()
        log.info("UNKNOWN_1504752: conglomerate %s (root %s) loses R$%.3gbn, %.2f%% of its "
                 "deposits", code, g["root"].iloc[0], g["total_deposits"].sum() / 1e9,
                 100 * g["total_deposits"].sum() / tot if tot else float("nan"))

    st = (m.groupby("root")
          .agg(source=("Source", lambda s: "ESTBAN" if (s == "ESTBAN").all() else
                       ("IFDATA" if (s == "IFDATA").all() else "MIXED")),
               digital=("congl_is_digital",
                        lambda s: bool(s.fillna(False).astype(bool).any())))
          .reset_index())
    geo = m[~m["mca_code"].isin(DROP_AREAS) & (m["total_deposits"] > 0)]
    has_geo = set(geo["root"])
    st["has_geography"] = st["root"].isin(has_geo)
    dep = (geo.groupby(["root", "mca_code"], as_index=False)
           .agg(D=("total_deposits", "sum"), N=("pop_total", "first")))
    return st, dep


def overlap_matrix(dep: pd.DataFrame, roots: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """C and O for every ordered pair of `roots` that has geography."""
    tot_m = dep.groupby("mca_code")["D"].transform("sum")       # all conglomerates in m
    dep = dep.assign(pi=dep["D"] / tot_m,
                     s=dep["D"] / dep.groupby("root")["D"].transform("sum"))
    d = dep[dep["root"].isin(roots)]
    P = d.pivot_table(index="root", columns="mca_code", values="pi", fill_value=0.0)
    S = d.pivot_table(index="root", columns="mca_code", values="s", fill_value=0.0)
    N = d.groupby("mca_code")["N"].first().reindex(P.columns).to_numpy(float)
    Pm, Sm = P.to_numpy(float), S.reindex(P.index)[P.columns].to_numpy(float)
    C = (Pm * N) @ Pm.T
    O = np.minimum(Sm[:, None, :], Sm[None, :, :]).sum(axis=2)
    idx = list(P.index)
    return (pd.DataFrame(C, index=idx, columns=idx), pd.DataFrame(O, index=idx, columns=idx))


def main() -> None:
    _setup_logging()
    dy = _load("net_dyads")
    at = _load("net_node_attrs")
    d = dy[(dy["phase"] == TD) & (~dy["self_loop"].astype(bool))].copy()
    n_dy = len(d)

    # org -> root: the gravity code's rule (net_7_gravity._node_covariates)
    root = at["lider_root"].fillna(at["cnpj_root"])
    org_root = dict(zip(at["org_id"], root.where(root.notna(), None)))
    st, dep = load_market()
    s_by = st.set_index("root")

    def status(r) -> str:
        if r is None or (isinstance(r, float) and np.isnan(r)):
            return "no_root"
        if r not in s_by.index:
            return "not_in_panel"
        row = s_by.loc[r]
        if bool(row["digital"]):
            return "digital"
        if row["source"] != "ESTBAN" or not bool(row["has_geography"]):
            return "no_geography"
        return "ok"

    d["root_tx"] = d["transmitter_id"].map(org_root)
    d["root_rx"] = d["receiver_id"].map(org_root)
    d["status_tx"] = [status(r) for r in d["root_tx"]]
    d["status_rx"] = [status(r) for r in d["root_rx"]]
    d["overlap_defined"] = (d["status_tx"] == "ok") & (d["status_rx"] == "ok")
    rank = {r: i for i, r in enumerate(REASONS)}
    d["reason_missing"] = [
        "" if a == b == "ok" else
        min((x for x in (a, b) if x != "ok"), key=lambda x: rank[x])
        for a, b in zip(d["status_tx"], d["status_rx"])]

    ok_roots = sorted(set(d.loc[d["overlap_defined"], "root_tx"])
                      | set(d.loc[d["overlap_defined"], "root_rx"]))
    Cm, Om = overlap_matrix(dep, ok_roots)
    areas = dep.groupby("root")["mca_code"].apply(set)
    C, O, n_tx, n_rx, n_com = [], [], [], [], []
    for a, b, okd in zip(d["root_tx"], d["root_rx"], d["overlap_defined"]):
        if okd:
            C.append(float(Cm.loc[a, b]))
            O.append(float(Om.loc[a, b]))
            n_tx.append(len(areas[a]))
            n_rx.append(len(areas[b]))
            n_com.append(len(areas[a] & areas[b]))
        else:
            C.append(np.nan); O.append(np.nan)
            n_tx.append(np.nan); n_rx.append(np.nan); n_com.append(np.nan)
    d["C"], d["O"] = C, O
    d["logC"] = np.log1p(d["C"])
    d["n_areas_tx"], d["n_areas_rx"], d["n_common_areas"] = n_tx, n_rx, n_com

    # asserts (E1)
    o = d.loc[d["overlap_defined"], "O"]
    assert ((o >= -1e-12) & (o <= 1 + 1e-12)).all(), "footprint overlap outside [0, 1]"
    assert (d.loc[d["overlap_defined"], "C"] >= 0).all(), "negative expected common customers"
    assert np.allclose(Cm.to_numpy(), Cm.to_numpy().T), "C is not symmetric"
    assert np.allclose(Om.to_numpy(), Om.to_numpy().T), "O is not symmetric"
    assert len(d) == n_dy == 4050, f"row count {len(d)} != non-self TD dyads 4,050"
    n_def = int(d["overlap_defined"].sum())
    assert n_def == E0_DEFINED, f"overlap_defined {n_def} != {E0_DEFINED} of reply E0"

    bank = d["both_bank"].fillna(0).astype(float) == 1
    log.info("overlap defined for %d of %d dyads (%.1f%%); %d between banks", n_def, n_dy,
             100 * n_def / n_dy, int((d["overlap_defined"] & bank).sum()))
    log.info("reason_missing: %s",
             d.loc[~d["overlap_defined"], "reason_missing"].value_counts().to_dict())
    atomic_write_outputs(d[OUT_COLS], PROC, "net_dyad_overlap",
                         sort_cols=["transmitter_id", "receiver_id"], log=log)


if __name__ == "__main__":
    main()
