"""net_20_demand_taxonomy.py — which institutions collect which data (E2).

Author: Pedro Feijo de Moraes

Handoff 2026-12-08, E2. Exploratory; nothing enters the paper until Pedro decides. Paper
sample (NET_ASOF 2026-06-26), transactional data, receivers with positive data calls in the
four latest complete quarters (2025Q3 to 2026Q2).

Classes (registry net_node_attrs; a receiver without the variable is unclassified, flagged
and kept as its own row, never classified by hand):
    K1  digital (is_digital_D == D); brick-and-mortar (B)
    K2  large (seg_type S1 or S2); small (S3 to S5 and payment institutions, IP)
    K3  lender: positive household credit in institution_credit_panel in 2024-12, through
        the conglomerate map of net_15 (net_22.household_credit); non-lender otherwise
    K4  blocs of make_network_report (five largest banks, two largest digital entrants,
        aggregators, other), as in net_consent_rx_week
Measures by class, over the window: m1 receivers; m2 share of all receivers' data calls;
m3 breadth, median number of the five types of data with positive calls; m4 mix, the share
of each type in the receiver's data calls (median across receivers, and the class's pooled
share); m5 depth, monthly data calls per implied consent, calls_data * 52/12 / k52_org,
mean over the receiver's weeks, median across receivers with their own consent intents;
m6 reach, median number of transmitters; m7 current share, current data over data calls
(net_21 kinds), median across receivers. E3a by class: the pooled shares of the kinds.
M4: net_17's M1 (PPML of calls by pair, type and quarter with pair-by-quarter and
transmitter-by-type-by-quarter effects) with D_j = (digital, large, digital x large) in place
of the blocs, twelve coefficients, score wild bootstrap by receiver (net_7c.score_boot_p),
999 draws; unclassified receivers are left out and counted. Checks (assert): class totals of
data calls add up to all receivers' total; each class indicator shares transmitter-quarters
with its complement (counts logged).

Outputs: processed/net_demand_taxonomy (+ _keys); tables/net_demand_taxonomy.tex (Drafts);
figures/demand_taxonomy_mix.png (report figure).

    python Open_Finance_Competition/net_20_demand_taxonomy.py [--workers 4]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["NET_ASOF"] = "2026-06-26"                 # the paper sample

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Open_Finance_Debt"))
sys.path.insert(0, str(HERE))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from utils import paths                               # noqa: E402
from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_asof                                       # noqa: E402
import net_14_consent_paper as n14                    # noqa: E402
import net_17_demand_mix as d17                       # noqa: E402
import net_21_demand_kinds as k21                     # noqa: E402
import net_22_demand_exposure as k22                  # noqa: E402
from make_network_report import sty_coef, sty_n, sty_p  # noqa: E402

NAME = "net_demand_taxonomy"
SOURCE = "net_20_demand_taxonomy (paper sample, to 2026-06-26; exploratory E2)"
PROC = paths.PROCESSED
WIN = ("2025-07-01", "2026-06-30")                    # 2025Q3 to 2026Q2
CATS, NONBASE = d17.CATS, d17.CATS[1:]
CELLS = {"b_large": "Brick-and-mortar, large", "b_small": "Brick-and-mortar, small",
         "d_large": "Digital, large", "d_small": "Digital, small",
         "unclassified": "Unclassified"}
IND = ["digital", "large", "digital_large"]

log = d17.setup_logging(NAME)


def receivers(pw: pd.DataFrame, p: pd.DataFrame, kw: pd.DataFrame) -> pd.DataFrame:
    """One row per receiver with data calls in the window: classes and measures."""
    w = pw[(pw["date"] >= WIN[0]) & (pw["date"] <= WIN[1])]
    g = w.groupby("receiver_id")
    r = g[[f"y_{c}" for c in CATS] + ["y_data"]].sum()
    r["reach"] = w[w["y_data"] > 0].groupby("receiver_id")["transmitter_id"].nunique()
    r = r[r["y_data"] > 0].copy()
    r["breadth"] = (r[[f"y_{c}" for c in CATS]] > 0).sum(axis=1)
    for c in CATS:
        r[f"mix_{c}"] = r[f"y_{c}"] / r[[f"y_{x}" for x in CATS]].sum(axis=1)
    pw_ = p[(p["date"] >= WIN[0]) & (p["date"] <= WIN[1])]
    dep = (pw_["calls_data"] * 52 / 12 / pw_["k52_org"].where(pw_["k52_org"] > 0))
    own = pw_["flag_no_creation_rx"] == 0
    r["depth"] = dep[own].groupby(pw_.loc[own, "org_id"]).mean()
    kk = kw[(kw["date"] >= WIN[0]) & (kw["date"] <= WIN[1])].groupby("org_id")[
        [f"calls_{k}" for k in k21.KINDS]].sum()
    for k in k21.KINDS:
        r[f"kind_{k}"] = kk[f"calls_{k}"]
    r["current_share"] = r["kind_current"] / r[[f"kind_{k}" for k in k21.KINDS]].sum(axis=1)
    a = pd.read_parquet(PROC / "net_node_attrs.parquet").set_index("org_id")
    a.index = a.index.astype(str)
    r = r.join(a[["organisation", "is_digital_D", "seg_type", "cod_conglom_prud",
                  "cnpj_root"]], how="left")
    r["digital"] = r["is_digital_D"].map({"D": 1.0, "B": 0.0})
    r["large"] = r["seg_type"].map(lambda s: np.nan if pd.isna(s) else
                                   float(s in ("S1", "S2")))
    r["cell"] = np.where(r["digital"].isna() | r["large"].isna(), "unclassified",
                         np.where(r["digital"] == 1, "d_", "b_") + np.where(
                             r["large"] == 1, "large", "small"))
    hc = k22.household_credit(202412, r.reset_index().rename(columns={"receiver_id": "org_id"}))
    r["lender"] = r.index.map(hc.set_index("org_id")["total"].fillna(0) > 0).astype(int)
    r["credit_match"] = r.index.map(hc.set_index("org_id")["match"])
    bloc = p.drop_duplicates("org_id").set_index("org_id")["bloc"]
    r["bloc"] = r.index.map(bloc).fillna("other")
    log.info("receivers with data calls in the window: %d; cells %s; lenders %d; "
             "unclassified: %s", len(r), r["cell"].value_counts().to_dict(),
             int(r["lender"].sum()), sorted(r.loc[r["cell"] == "unclassified",
                                                 "organisation"].astype(str)))
    return r


def measures(r: pd.DataFrame) -> list[dict]:
    rows, tot = [], r["y_data"].sum()
    k3 = r["lender"].map({1: "lender", 0: "nonlender"})
    for cls, col in (("K1xK2", r["cell"]), ("K1", r["digital"].map({1.0: "digital", 0.0:
                                                                     "brick_and_mortar"})
                                              .fillna("unclassified")),
                     ("K2", r["large"].map({1.0: "large", 0.0: "small"})
                      .fillna("unclassified")), ("K3", k3), ("K4", r["bloc"])):
        sums = r.groupby(col)["y_data"].sum()
        assert abs(sums.sum() - tot) <= 1e-9 * tot, f"{cls}: class totals do not add up"
        for c, s in r.groupby(col):
            def add(m, v, t="", note=""):
                rows.append({"classification": cls, "class": c, "measure": m, "type": t,
                             "value": float(v) if pd.notna(v) else np.nan, "n_rx": len(s),
                             "status": note})
            add("m1_receivers", len(s))
            add("m2_vol_share", s["y_data"].sum() / tot)
            add("m3_breadth_median", s["breadth"].median())
            for t in CATS:
                add("m4_mix_median", s[f"mix_{t}"].median(), t)
                add("m4_mix_pooled", s[f"y_{t}"].sum() / s[[f"y_{x}" for x in CATS]]
                    .sum().sum(), t)
            add("m5_depth_median", s["depth"].median(),
                note=f"{int(s['depth'].notna().sum())} receivers with their own intents; "
                     "rests on the consent proxy")
            add("m6_reach_median", s["reach"].median())
            add("m7_current_share_median", s["current_share"].median())
            ksum = s[[f"kind_{k}" for k in k21.KINDS]].sum()
            for k in k21.KINDS:
                add("e3a_kind_share_pooled", ksum[f"kind_{k}"] / ksum.sum(), k)
    return rows


def m4(pw: pd.DataFrame, r_all: pd.DataFrame, reps: int, workers: int) -> list[dict]:
    """M1 of net_17 with class indicators in place of the blocs."""
    long, _ = d17.mix_frame(pw)
    cls = r_all[["digital", "large"]].dropna()
    left = long.loc[~long["receiver_id"].isin(cls.index), "receiver_id"].nunique()
    long = long[long["receiver_id"].isin(cls.index)].copy()
    long["digital"] = long["receiver_id"].map(cls["digital"])
    long["large"] = long["receiver_id"].map(cls["large"])
    long["digital_large"] = long["digital"] * long["large"]
    tq = long["transmitter_id"] + "|" + long["q"]
    for ind in IND:
        a, b = set(tq[long[ind] == 1]), set(tq[long[ind] == 0])
        log.info("dimension check %-13s: %d transmitter-quarters with the class, %d without, "
                 "%d shared", ind, len(a), len(b), len(a & b))
        assert a & b, f"{ind} shares no transmitter-quarter with its complement"
    terms = []
    for ind in IND:
        for g in NONBASE:
            t = f"{ind}_{g}"
            long[t] = long[ind] * (long["cat"] == g)
            terms.append(t)
    fit = d17._fit_pois(f"y ~ {' + '.join(terms)} | {d17.FE_MIX}", long,
                        {"CRV1": "receiver_id"})
    est = fit._data.reset_index(drop=True)
    coef, se = fit.coef(), fit.se()
    keep = [str(t) for t in coef.index]
    assert not [t for t in terms if t not in keep], "M4 dropped a term"
    cnt = d17._sample_counts(est)
    boots = d17.boot_many(est, keep, terms, reps, workers)
    rows = []
    for ind in IND:
        for g in NONBASE:
            t = f"{ind}_{g}"
            desc = int(cnt["n_rx"] < d17.MIN_RX)
            rows.append({"classification": "M4", "class": ind, "measure": "theta", "type": g,
                         "value": float(coef[t]), "se": float(se[t]),
                         "p_boot": np.nan if desc else boots[t][1], "n_rx": cnt["n_rx"],
                         "n_obs": cnt["n_obs"],
                         "status": f"{boots[t][2]}; {left} unclassified receivers left out"})
            log.info("M4 %-13s %-12s b=%+.3f p=%.3f", ind, g, coef[t], boots[t][1])
    return rows


def table(res: pd.DataFrame) -> pd.DataFrame:
    head = {"rx": "Receivers", "vol": "Share of data calls", **{
        c: c.capitalize() for c in CATS}, "depth": "Depth", "cur": "Current share"}
    a = res[res["classification"] == "K1xK2"]
    out = []
    for cell, lab in CELLS.items():
        s = a[a["class"] == cell]
        if not len(s):
            continue

        def v(m, t=""):
            x = s[(s["measure"] == m) & (s["type"] == t)]["value"]
            return x.iloc[0] if len(x) else np.nan
        out.append({"Panel": "Classes by size and type of institution", "Row": lab,
                    "rx": sty_n(v("m1_receivers"), 0), "vol": f"{v('m2_vol_share'):.3f}",
                    **{c: f"{v('m4_mix_median', c):.3f}" for c in CATS},
                    "depth": f"{v('m5_depth_median'):.1f}",
                    "cur": f"{v('m7_current_share_median'):.3f}"})
    m = res[res["classification"] == "M4"]
    for ind, lab in (("digital", "Digital"), ("large", "Large"),
                     ("digital_large", "Digital and large")):
        s = m[m["class"] == ind].set_index("type")
        out.append({"Panel": "Calls on each type relative to account data", "Row": lab,
                    **{c: sty_coef(s.loc[c, "value"], s.loc[c, "p_boot"]) for c in NONBASE}})
        out.append({"Row": "", **{c: sty_p(s.loc[c, "p_boot"]) for c in NONBASE}})
    return pd.DataFrame(out, columns=["Panel", "Row"] + list(head)).fillna(""), head


NOTE = (
    "Receivers with data calls from 2025Q3 to 2026Q2. Digital and brick-and-mortar "
    "institutions follow the registry's classification, and large institutions are those "
    "in prudential segments S1 and S2. Receivers without either are unclassified. Panel A "
    "gives the number of receivers, their share of all receivers' data calls, the median "
    "share of each type of data in a receiver's data calls, the median depth, monthly data "
    "calls per implied consent among receivers that open their own consent intents, and "
    "the median share of current data (balances, limits, recent transactions, bills and "
    "loan payments) in data calls. Depth rests on a proxy for consents whose level is "
    "unreliable. Panel B reports Poisson pseudo-maximum-likelihood estimates "
    "[[pcite:silva2006log]] of calls by pair, type of data and quarter over the paper "
    "sample, with pair-by-quarter and transmitter-by-type-by-quarter effects and the class "
    "indicators interacted with the type, accounts as the base. Unclassified receivers are "
    "left out. Brackets give bootstrap [[math:p]]-values from a score wild bootstrap with "
    "receivers as clusters [[pcite:klinesantos2012]]. Stars mark bootstrap "
    "[[math:p]]-values below 0.10, 0.05 and 0.01. Source: Open Finance Brasil dashboard, "
    "author's calculations.")


def keys(res: pd.DataFrame) -> list[dict]:
    out = []

    def add(k, v, kind="real"):
        if pd.notna(v):
            out.append({"key": f"net.demand.td.tax.{k}", "value": float(v), "kind": kind,
                        "source": SOURCE})
    names = {"m1_receivers": ("n_rx", "count"), "m2_vol_share": ("vol_share", "share"),
             "m3_breadth_median": ("breadth_median", "real"),
             "m5_depth_median": ("depth_median", "real"),
             "m7_current_share_median": ("current_share_median", "share")}
    for r in res.itertuples(index=False):
        if r.classification == "K1xK2" and r.measure in names:
            if r._1 == "unclassified" and r.measure not in ("m1_receivers", "m2_vol_share"):
                continue
            nm, kind = names[r.measure]
            add(f"{r._1}.{nm}", r.value, kind)
        elif r.classification == "K1xK2" and r.measure == "m4_mix_median" and \
                r._1 != "unclassified":
            add(f"{r._1}.mix.{r.type}", r.value, "share")
        elif r.classification == "K3" and r.measure in names and \
                r.measure != "m3_breadth_median":            # F1: breadth for K1xK2 only
            nm, kind = names[r.measure]
            add(f"{r._1}.{nm}", r.value, kind)
        elif r.classification == "M4":
            add(f"theta.{r._1}.{r.type}.b", r.value)
            add(f"theta.{r._1}.{r.type}.p_boot", r.p_boot)
    return out


def draw(res: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = res[(res["classification"] == "K1xK2") & (res["measure"] == "m4_mix_pooled")]
    t = s.pivot_table(index="class", columns="type", values="value").reindex(
        [c for c in CELLS if c in set(s["class"])])[CATS]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    left = np.zeros(len(t))
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]
    for c, col in zip(CATS, colors):
        ax.barh([CELLS[i] for i in t.index], t[c], left=left, color=col, label=c.capitalize(),
                edgecolor="white", linewidth=1.5)
        left += t[c].to_numpy()
    ax.set_xlabel("Share of data calls, 2025Q3 to 2026Q2 (pooled)")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              frameon=False)
    ax.invert_yaxis()
    d17.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(d17.FIG / "demand_taxonomy_mix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--boot-reps", type=int, default=d17.REPS)
    args = ap.parse_args()
    t0 = time.time()
    assert net_asof.NET_ASOF == "2026-06-26", "not the paper sample"
    pw = d17.pair_week()
    p = n14.panel()
    p["org_id"] = p["org_id"].astype(str)
    kinds = pd.read_csv(k21.REF / "of_endpoint_kind.csv", encoding="utf-8")
    kw = k21.kind_week(kinds)
    r = receivers(pw, p, kw)
    res = pd.DataFrame(measures(r) + m4(pw, r, args.boot_reps, args.workers))
    res = res.reindex(columns=["classification", "class", "measure", "type", "value", "se",
                               "p_boot", "n_rx", "n_obs", "status"])
    res["type"] = res["type"].fillna("")
    atomic_write_outputs(res, PROC, NAME, sort_cols=["classification", "class", "measure",
                                                      "type"], log=log)
    d17.write_keys(keys(res), f"{NAME}_keys", log)
    t, head = table(res)
    d17.write_fragment(t, NAME, "Which institutions collect which data", NOTE,
                       {"width": "1.45cm", "landscape": True,   # wide table: Pedro, Q-L
                        # F2: single-word headers keep their width, the row labels get the rest
                        "flex": "Row", "widths": {"rx": "1.7cm", "investments": "1.9cm",
                                                  "registration": "1.9cm"},
                        "header": {"Row": "", **head},
                        "rpad": "1.2em", "panels": [{"cols": ["Panel"],
                                                     "fmt": "\\textit{{Panel {letter}. "
                                                            "{Panel}}}"}]},
                       "net_20_demand_taxonomy.py")
    draw(res)
    log.info("net_demand_taxonomy: %d rows in %.1f min", len(res), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
