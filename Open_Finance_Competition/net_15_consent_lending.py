"""net_15_consent_lending.py — consent response by the receiver's lending profile (T5, exploratory).

Author: Pedro Feijo de Moraes

Handoff 2026-12-01, T5 (Pedro): does a receiver's demand for data per consent depend on its
lending business? Two characteristics, pre-specified, one value per receiver, measured in
2022Q4 (before the sample) at the level of the receiver's prudential conglomerate:

    credit  credit intensity: credit_net / total_assets, Egan et al. bank_chars_panel (the
            IF.Data balance sheet behind log_total_assets in net_node_attrs), 2022Q4.
            credit_net is the net credit portfolio of the conglomerate (operations of credit
            net of provisions); leasing is not added.
    risk    borrower risk: share of credit rated D to H, processed/institution_risk_rating_panel
            (legacy IF.Data, report type 1005: financial conglomerates and independent
            institutions), 202212, summed over the rows of the receiver's prudential
            conglomerate.

Mapping to org_id goes through net_node_attrs (cod_conglom_prud, cnpj_root). Risk rows are
keyed by legacy codes: a 5- or 6-digit code is a financial conglomerate, "C" + 7 digits in the
2022Q4 IF.Data list, which gives its prudential conglomerate and leader CNPJ; a 7- or 8-digit
code is an independent institution's CNPJ root. A receiver takes the rows of its prudential
conglomerate, or, without one, the rows of its own CNPJ root.

Zero against missing (never imputed): a conglomerate that reports and has no credit gets
credit 0 and risk missing; a receiver not in the source gets missing.

Specifications (inference: restricted wild cluster bootstrap on receivers, null imposed on
the interaction; the 20-receiver rule applies):
    Z1 of net_14 plus ell[t] * x_j (lags uninteracted), h in {0, 1, 4, 13, 26}, each
    characteristic alone, then both together at h in {0, 1, 4}.
    The baseline long difference (data calls, week effects, net_13.long_diff) plus
    dlk * x_j, h in {13, 26}.
x_j is standardized across the receivers of each estimation sample (one value per receiver).

Outputs (paths.PROCESSED): net_consent_lending_chars (one row per Z1 receiver),
net_consent_lending (long results), net_consent_lending_keys (key, value, kind, source).
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

os.environ["NET_ASOF"] = "2026-06-26"                 # the paper sample

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Open_Finance_Debt"))
sys.path.insert(0, str(HERE))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from scipy import stats                               # noqa: E402

from utils import paths                               # noqa: E402
from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_5_attributes as n5                         # noqa: E402
import net_11_consent_response as lp                  # noqa: E402
import net_13_consent_stock as st                     # noqa: E402
import net_14_consent_paper as cp                     # noqa: E402

PROC = paths.PROCESSED
IF_LIST = paths.OPEN_FINANCE / "shared" / "IF_DATA" / "List" / "IF_DATA_List_2022_12.csv"
HK = [0, 1, 4, 13, 26]
HB = [0, 1, 4]
HS = [13, 26]
SRC = "net_15_consent_lending (paper sample, to 2026-06-26; exploratory T5)"

log = logging.getLogger("net_15_consent_lending")


# --------------------------------------------------------------------------- characteristics
def credit_intensity() -> pd.DataFrame:
    """credit_net / total_assets per prudential conglomerate, 2022Q4."""
    bc = pd.read_csv(n5.BANK_CHARS, dtype={"CodConglomeradoPrudencial": str},
                     usecols=["CodConglomeradoPrudencial", "year", "quarter", "credit_net",
                              "total_assets"])
    b = bc[(bc["year"] == 2022) & (bc["quarter"] == 4)].copy()
    assert not b["CodConglomeradoPrudencial"].duplicated().any()
    # reports with no credit -> 0; reports without assets -> missing (no ratio)
    b["credit"] = (b["credit_net"].fillna(0.0)
                   / b["total_assets"].where(b["total_assets"] > 0))
    return b.set_index("CodConglomeradoPrudencial")[["credit", "credit_net", "total_assets"]]


def risk_rows() -> pd.DataFrame:
    """202212 rating rows with their prudential conglomerate and CNPJ root."""
    r = pd.read_csv(PROC / "institution_risk_rating_panel.csv", dtype={"codinst": str})
    r = r[r["anomes"] == 202212].copy()
    lst = pd.read_csv(IF_LIST, dtype=str, sep=None, engine="python")
    by_inst = lst.drop_duplicates("CodInst").set_index("CodInst")
    leg = r["codinst"].str.len() < 7
    key = np.where(leg, "C" + r["codinst"].str.zfill(7), r["codinst"].str.zfill(8))
    r["prud"] = pd.Series(key, index=r.index).map(by_inst["CodConglomeradoPrudencial"])
    r["root"] = np.where(leg, pd.Series(key, index=r.index).map(
        by_inst["CnpjInstituicaoLider"]), r["codinst"].str.zfill(8))
    r["root"] = r["root"].where(pd.Series(r["root"]).notna(), None)
    n_leg = int(leg.sum())
    log.info("risk 202212: %d rows (%d legacy conglomerate codes, %d mapped to a prudential "
             "conglomerate)", len(r), n_leg, int(r.loc[leg, "prud"].notna().sum()))
    r["dh"] = r[["d", "e", "f", "g", "h"]].sum(axis=1, min_count=1)
    return r[["codinst", "nome", "prud", "root", "total_credit", "dh"]]


def characteristics(rx: list[str]) -> pd.DataFrame:
    a = pd.read_parquet(PROC / "net_node_attrs.parquet")
    a = a[a["org_id"].isin(rx)][["org_id", "organisation", "cnpj_root", "cod_conglom_prud",
                                 "tcb"]].copy()
    assert len(a) == len(rx), "a Z1 receiver is missing from net_node_attrs"
    ci = credit_intensity()
    a["credit"] = a["cod_conglom_prud"].map(ci["credit"])
    a["in_credit_source"] = a["cod_conglom_prud"].isin(ci.index)
    rr = risk_rows()
    tot, dh, src = [], [], []
    for row in a.itertuples(index=False):
        m = rr[rr["prud"] == row.cod_conglom_prud] if pd.notna(row.cod_conglom_prud) else \
            rr.iloc[0:0]
        how = "prudential conglomerate"
        if not len(m) and pd.notna(row.cnpj_root):
            m, how = rr[rr["root"] == row.cnpj_root], "cnpj root"
        tot.append(m["total_credit"].sum() if len(m) else np.nan)
        dh.append(m["dh"].sum() if len(m) else np.nan)
        src.append(how if len(m) else "not in source")
    a["risk_total_credit"], a["risk_dh"], a["risk_match"] = tot, dh, src
    # reports with no credit: risk missing (a share of nothing is not zero)
    a["risk"] = a["risk_dh"] / a["risk_total_credit"].where(a["risk_total_credit"] > 0)
    assert a["risk"].dropna().between(0, 1).all()
    assert a["credit"].dropna().ge(0).all()
    log.info("characteristics on %d Z1 receivers: credit %d, risk %d, both %d",
             len(a), a["credit"].notna().sum(), a["risk"].notna().sum(),
             (a["credit"].notna() & a["risk"].notna()).sum())
    return a


# --------------------------------------------------------------------------- estimation
def _z(x: pd.Series, d: pd.DataFrame) -> pd.Series:
    """Standardize across the receivers of the estimation sample, one value each."""
    v = x.reindex(d["org_id"].unique())
    return (x - v.mean()) / v.std(ddof=0)


def _ols(d: pd.DataFrame, ycol: str, keep: list[str], fe: tuple, params: list[str]) -> dict:
    """Clustered OLS with absorbed FE; bootstrap p (null imposed) on each param."""
    groups = [pd.factorize(d[c])[0] for c in fe]
    gc = pd.factorize(d["org_id"])[0]
    M = lp._demean_n(d[[ycol] + keep].to_numpy(float), groups)
    b, se = lp._ols_cluster(M[:, 0], M[:, 1:], gc)
    G = int(gc.max()) + 1
    out = {"n_obs": len(d), "n_rx": G, "descriptive_only": int(G < lp.MIN_RX)}
    for prm in params:
        j = keep.index(prm)
        pc = pb = np.nan
        if G >= lp.MIN_RX and np.isfinite(se[j]) and se[j] > 0:
            pc = 2 * stats.t.sf(abs(b[j] / se[j]), G - 1)
            pb = lp.boot_p8(d, ycol, keep, prm, fe, "org_id", lp.REPS, lp.SEED)
        out[prm] = {"b": b[j], "se": se[j], "p_cluster": pc, "p_boot": pb}
    return out


def z1_frame(p: pd.DataFrame, h: int) -> tuple[pd.DataFrame, list[str]]:
    d = cp._z_frame(p, "Z1", h).replace([np.inf, -np.inf], np.nan)
    keep = ["shock"] + [c for c in d.columns
                        if c not in ("org_id", "date", "bloc", "lhs", "shock")]
    return d.dropna(subset=["lhs"] + keep).reset_index(drop=True), keep


def run(p: pd.DataFrame, ch: pd.DataFrame) -> list[dict]:
    x = ch.set_index("org_id")
    rows = []
    for name, cols, hs in (("credit", ["credit"], HK), ("risk", ["risk"], HK),
                           ("both", ["credit", "risk"], HB)):
        for h in hs:
            d, keep = z1_frame(p, h)
            d = d[d["org_id"].map(x[cols].notna().all(axis=1)).fillna(False)]
            d = d.reset_index(drop=True)
            inter = []
            for c in cols:
                d[f"x_{c}"] = d["shock"] * d["org_id"].map(_z(x[c], d))
                inter.append(f"x_{c}")
            r = _ols(d, "lhs", keep + inter, lp.FE, inter)
            for c in cols:
                rows.append({"block": "lpz", "set": name, "char": c, "h": h,
                             **r[f"x_{c}"], "n_obs": r["n_obs"], "n_rx": r["n_rx"],
                             "descriptive_only": r["descriptive_only"],
                             "b_shock": float(np.nan)})
            log.info("Z1 x %s h=%d: %s (n_rx %d)", name, h,
                     ", ".join(f"{c} {r[f'x_{c}']['b']:+.3f} p_boot "
                               f"{r[f'x_{c}']['p_boot']:.3f}" for c in cols), r["n_rx"])
    for c in ("credit", "risk"):
        for h in HS:
            d = st.long_diff(p, h, "calls_data", "k52_org", False, False)
            d = d[d["org_id"].map(x[c]).notna()].reset_index(drop=True)
            d["x_int"] = d["dlk"] * d["org_id"].map(_z(x[c], d))
            r = _ols(d, "dly", ["dlk", "x_int"], ("date",), ["x_int", "dlk"])
            rows.append({"block": "stock", "set": c, "char": c, "h": h, **r["x_int"],
                         "n_obs": r["n_obs"], "n_rx": r["n_rx"],
                         "descriptive_only": r["descriptive_only"],
                         "b_shock": r["dlk"]["b"]})
            log.info("stock x %s h=%d: %+.3f p_boot %.3f (theta at mean %.3f, n_rx %d)",
                     c, h, r["x_int"]["b"], r["x_int"]["p_boot"], r["dlk"]["b"], r["n_rx"])
    return rows


def keys(res: pd.DataFrame) -> list[dict]:
    out = []

    def add(k, v, kind="real"):
        if pd.notna(v):
            out.append({"key": f"net.consent.td.het.{k}", "value": float(v), "kind": kind,
                        "source": SRC})
    for r in res.itertuples(index=False):
        h = int(r.h)
        if r.block == "lpz" and r.set != "both":
            add(f"{r.char}.lpz.h{h}.b", r.b)
            add(f"{r.char}.lpz.h{h}.p_boot", r.p_boot)
            if h == 0:
                add(f"{r.char}.n_rx", r.n_rx, "count")
                add(f"{r.char}.n_obs", r.n_obs, "count")
        elif r.block == "lpz":
            add(f"both.{r.char}.lpz.h{h}.b", r.b)
            add(f"both.{r.char}.lpz.h{h}.p_boot", r.p_boot)
        else:
            add(f"{r.char}.stock.h{h}.b", r.b)
            add(f"{r.char}.stock.h{h}.p_boot", r.p_boot)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    p = cp.panel()
    d0, _ = z1_frame(p, 0)
    rx = sorted(d0["org_id"].unique())
    k = pd.read_parquet(PROC / "net_consent_paper.parquet")
    n_z1 = int(k.loc[(k["block"] == "lpz") & (k["spec"] == "Z1") & (k["h"] == 0), "n_rx"].iloc[0])
    assert len(rx) == n_z1, f"Z1 receivers {len(rx)} != stored {n_z1}"
    ch = characteristics(rx)
    res = pd.DataFrame(run(p, ch))
    kk = pd.DataFrame(keys(res))
    atomic_write_outputs(ch, PROC, "net_consent_lending_chars", sort_cols=["org_id"], log=log)
    atomic_write_outputs(res, PROC, "net_consent_lending",
                         sort_cols=["block", "set", "char", "h"], log=log)
    atomic_write_outputs(kk, PROC, "net_consent_lending_keys", sort_cols=["key"], log=log)
    log.info("net_consent_lending: %d rows, %d keys", len(res), len(kk))


if __name__ == "__main__":
    main()
