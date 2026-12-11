"""
net_23_layer_types.py — Appendix A.3 on the paper's own types and kinds (handoff 2026-12-10)
=========================================================================================

Volume, reach and overlap of the five types of data (accounts, cards, credit,
investments, registration) and of consent management, in transactional data. The
paper sample (net_asof), self pairs out, raw calls: the appendix describes raw volume.
API families are grouped into types as in net_17_demand_mix (FAMILY_CAT); foreign
exchange stays out of the five types; consent management is the consents and resources
families (endpoints 21, 22, 23, 80, 111, 112).

    H1  shares: each type's share of data calls (data calls = the five types plus
        foreign exchange); consent management and foreign exchange as shares of all
        transactional-data calls
    H2  reach: realized pairs with positive calls, transmitters and receivers, per type
        and for consent management
    H3  consent management's share of all transactional-data calls by quarter; pooled
        over the first and the last four quarters; minimum and maximum across quarters
    H4  Jaccard similarity of the realized pair sets of each two of the five types

Outputs: Open_Finance_Debt/processed/net_layer_types.{parquet,csv} and
net_layer_types_keys.parquet (net.layers.td.{type;cm;fx;type_overlap}.*). The two
figures (H5) are drawn by their producers under --paper: n4 in net_1_quality.py, n13 in
net_4_layers.py, through draw_kinds() and draw_types() below.

Usage (from Code/Open_Fin):  python Open_Finance_Competition/net_23_layer_types.py
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

import net_asof                                       # noqa: E402
import net_17_demand_mix as d17                       # noqa: E402
from utils.of_shards import atomic_write_outputs      # noqa: E402

NAME = "net_layer_types"
SOURCE = "net_23_layer_types (paper sample, transactional data, raw calls)"
CATS = d17.CATS
GROUPS = CATS + ["consent", "exchanges"]
OKABE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
CM_COLOR = "#8C8C8C"                                  # consent management: neutral gray
TYPE_COLOR = dict(zip(CATS, OKABE))
KIND_COLOR = {"current": OKABE[0], "history": OKABE[1], "static": OKABE[2]}
TYPE_LABEL = {c: c.capitalize() for c in CATS} | {"consent": "Consent management"}
KIND_LABEL = {"static": "Static data", "history": "History", "current": "Current data",
              "consent_management": "Consent management"}

log = d17.setup_logging("net_23_layer_types")


def pair_totals(pw: pd.DataFrame) -> pd.DataFrame:
    """Whole-sample calls by pair and group."""
    k = ["transmitter_id", "receiver_id"]
    return pw.groupby(k, as_index=False)[[f"y_{g}" for g in GROUPS]].sum()


def measures(pw: pd.DataFrame) -> list[dict]:
    rows = []

    def add(part, group, measure, value, status="", n_obs=np.nan):
        rows.append({"part": part, "group": group, "measure": measure,
                     "value": float(value), "n_obs": n_obs, "status": status})

    tot = {g: float(pw[f"y_{g}"].sum()) for g in GROUPS}
    data = sum(tot[c] for c in CATS) + tot["exchanges"]
    allc = data + tot["consent"]
    # H1
    for c in CATS:
        add("H1", c, "data_share", tot[c] / data, "share of data calls (five types + FX)")
    add("H1", "exchanges", "data_share", tot["exchanges"] / data, "share of data calls")
    add("H1", "consent", "vol_share", tot["consent"] / allc, "share of all TD calls")
    add("H1", "exchanges", "vol_share", tot["exchanges"] / allc, "share of all TD calls")
    add("H1", "all", "calls", allc, "all transactional-data calls")
    s5 = sum(tot[c] for c in CATS) / data
    assert abs(s5 - (1 - tot["exchanges"] / data)) < 1e-12
    # H2
    pt = pair_totals(pw)
    for g in CATS + ["consent"]:
        p = pt[pt[f"y_{g}"] > 0]
        add("H2", g, "pairs", len(p))
        add("H2", g, "transmitters", p["transmitter_id"].nunique())
        add("H2", g, "receivers", p["receiver_id"].nunique())
    # H3
    q = pd.PeriodIndex(pd.to_datetime(pw["date"]), freq="Q").astype(str)
    by_q = pw.assign(q=q).groupby("q")[[f"y_{g}" for g in GROUPS]].sum()
    weeks = pw.assign(q=q).groupby("q")["date"].nunique()
    share_q = by_q["y_consent"] / by_q.sum(axis=1)
    for qq, v in share_q.items():
        add("H3", "consent", f"vol_share.{qq}", v, f"{int(weeks[qq])} weeks",
            int(weeks[qq]))
    qs = list(share_q.index)
    for tag, sel in (("first4q", qs[:4]), ("last4q", qs[-4:])):
        b = by_q.loc[sel]
        add("H3", "consent", f"vol_share.{tag}", b["y_consent"].sum() / b.to_numpy().sum(),
            f"pooled over {sel[0]} to {sel[-1]}")
    add("H3", "consent", "vol_share.min_q", share_q.min(), f"quarter {share_q.idxmin()}")
    add("H3", "consent", "vol_share.max_q", share_q.max(), f"quarter {share_q.idxmax()}")
    # H4
    sets = {c: set(map(tuple, pt.loc[pt[f"y_{c}"] > 0,
                                     ["transmitter_id", "receiver_id"]].to_numpy()))
            for c in CATS}
    jac = {}
    for a, b in itertools.combinations(CATS, 2):
        jac[(a, b)] = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
        add("H4", f"{a}|{b}", "jaccard", jac[(a, b)],
            f"intersection {len(sets[a] & sets[b])}, union {len(sets[a] | sets[b])}")
    lo, hi = min(jac, key=jac.get), max(jac, key=jac.get)
    add("H4", "|".join(lo), "type_overlap.min", jac[lo])
    add("H4", "|".join(hi), "type_overlap.max", jac[hi])
    return rows


def keys(res: pd.DataFrame) -> list[dict]:
    out = []

    def add(k, v, kind):
        out.append({"key": f"net.layers.td.{k}", "value": float(v), "kind": kind,
                    "source": SOURCE})
    for r in res.itertuples(index=False):
        if r.part == "H1" and r.measure == "data_share" and r.group in CATS:
            add(f"type.{r.group}.data_share", r.value, "share")
        elif r.part == "H1" and r.measure == "vol_share":
            add(f"{'cm' if r.group == 'consent' else 'fx'}.vol_share", r.value, "share")
        elif r.part == "H2":
            add(f"{'cm' if r.group == 'consent' else 'type.' + r.group}.{r.measure}",
                r.value, "count")
        elif r.part == "H3" and r.measure.split(".")[-1] in ("first4q", "last4q",
                                                              "min_q", "max_q"):
            add(f"cm.{r.measure}", r.value, "share")
        elif r.part == "H4" and r.measure.startswith("type_overlap"):
            add(r.measure, r.value, "real")
    return out


# --------------------------------------------------------------------------- figures (H5)
def _stack(ax, x, series: list[tuple[str, np.ndarray, str]]) -> None:
    ax.stackplot(x, [v / 1e9 for _, v, _ in series], labels=[s for s, _, _ in series],
                 colors=[c for _, _, c in series], edgecolor="white", linewidth=0.4)
    ax.set_ylabel("Billions of calls per week")
    ax.set_xlabel("Week")
    ax.margins(x=0)


def legend(ax, n_stack: int) -> None:
    """Stack entries top band first, then any overlay (hatched weeks)."""
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[:n_stack][::-1] + h[n_stack:], lab[:n_stack][::-1] + lab[n_stack:],
              fontsize=8, loc="upper left", framealpha=0.9)


def draw_types(ax, pw: pd.DataFrame) -> None:
    """n13 (paper): weekly calls by type of data and consent management, stacked."""
    w = pw.groupby("date")[[f"y_{g}" for g in GROUPS]].sum().sort_index()
    x = pd.to_datetime(w.index)
    _stack(ax, x, [(TYPE_LABEL["consent"], w["y_consent"].to_numpy(), CM_COLOR)]
           + [(TYPE_LABEL[c], w[f"y_{c}"].to_numpy(), TYPE_COLOR[c]) for c in CATS])
    legend(ax, 1 + len(CATS))


def draw_kinds(ax, tensor: pd.DataFrame, kinds: pd.DataFrame) -> pd.DataFrame:
    """n4 (paper): national weekly calls by kind and consent management, stacked.

    The endpoint panel, role client (as net_21), transactional data; endpoints outside
    the catalog (endpoint 160 from 2026-06-12) are outside every kind and not drawn."""
    e = tensor[(tensor["phase"] == d17.TD) & (tensor["role"] == "client")].copy()
    e["kind"] = e["endpoint_id"].map(kinds.set_index("endpoint_id")["kind"])
    e["kind"] = e["kind"].str.replace(" ", "_")
    w = e.dropna(subset=["kind"]).pivot_table(index="date", columns="kind",
                                              values="total", aggfunc="sum",
                                              fill_value=0.0).sort_index()
    x = pd.to_datetime(pd.Series(w.index.astype(str)))
    _stack(ax, x, [(KIND_LABEL["consent_management"], w["consent_management"].to_numpy(),
                    CM_COLOR)]
           + [(KIND_LABEL[k], w[k].to_numpy(), KIND_COLOR[k])
              for k in ("static", "history", "current")])
    return w


def main() -> None:
    t0 = time.time()
    assert net_asof.NET_ASOF == "2026-06-26", "not the paper sample"
    pw = d17.pair_week()
    res = pd.DataFrame(measures(pw))
    atomic_write_outputs(res, d17.PROC, NAME, sort_cols=["part", "group", "measure"],
                         log=log)
    kk = pd.DataFrame(keys(res), columns=d17.KEY_COLS)   # d17.write_keys is demand-only
    assert kk["key"].is_unique and kk["key"].str.startswith("net.layers.td.").all()
    assert np.isfinite(kk["value"].astype(float)).all(), "a key has no finite value"
    atomic_write_outputs(kk, d17.PROC, f"{NAME}_keys", sort_cols=["key"], log=log)
    for r in res.itertuples(index=False):
        log.info("%s %-24s %-22s %.6g %s", r.part, r.group, r.measure, r.value, r.status)
    log.info("net_layer_types: %d rows in %.1f min", len(res), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
