"""net_22_demand_exposure.py — data demand and the composition of lending (E4).

Author: Pedro Feijo de Moraes

Handoff 2026-12-08, E4. Exploratory; nothing enters the paper until Pedro decides. Paper
sample (NET_ASOF 2026-06-26), transactional data, receivers. The outputs describe which data
institutions demand; nothing here says that institutions monitor borrowers or that moral
hazard explains anything.

Exposure (institution_credit_panel, household credit by modality, 2022-12, by institution):
    enforced   Emprestimo com Consignacao em Folha; Habitacao; Veiculos
    unsecured  Cartao de Credito; Emprestimo sem Consignacao em Folha
    neither    Rural e Agroindustrial; Outros Creditos (their share is reported)
    u_j = unsecured / (enforced + unsecured); payroll_j = Consignacao / (enforced + unsecured)
The panel's institution codes map to receivers as in net_15 (risk_rows): a code of fewer
than seven digits is a financial conglomerate ("C" + seven digits, IF.data list of 2022-12,
to its prudential conglomerate and leader CNPJ root), a longer one is a CNPJ root; a
receiver takes the rows of its prudential conglomerate, else of its CNPJ root. A receiver
with no household credit there is a non-lender, left out of E4 and counted. u_j and the
payroll share are standardized across the receivers of each estimation sample (net_15._z).

Specifications (receiver-week panel, the last 104 weeks of the paper sample, week effects,
receivers as clusters, net_boot):
    X1  log(current / (static + history)) calls          u_j, log_total_assets, digital
    X2  log monthly data calls per implied consent        same
    X3  log (static + history) calls per implied new consent, four-week sums   same
    X4  X1 and X2 with the payroll share in place of u_j
u_j does not vary over time and is collinear with receiver effects, which are left out;
identification is across receivers. Fewer than 20 lender receivers: descriptive only. Kinds
of data from net_21 (reference/of_endpoint_kind.csv).

Outputs: processed/net_demand_exposure (+ _keys); tables/net_demand_exposure.tex (Drafts);
figures/demand_exposure_scatter.png (report figure).

    python Open_Finance_Competition/net_22_demand_exposure.py
"""
from __future__ import annotations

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
import net_boot                                       # noqa: E402
import net_14_consent_paper as n14                    # noqa: E402
import net_17_demand_mix as d17                       # noqa: E402
import net_21_demand_kinds as k21                     # noqa: E402
from make_network_report import sty_coef, sty_n, sty_p  # noqa: E402

NAME = "net_demand_exposure"
SOURCE = "net_22_demand_exposure (paper sample, to 2026-06-26; exploratory E4)"
PROC = paths.PROCESSED
IF_LIST = paths.OPEN_FINANCE / "shared" / "IF_DATA" / "List" / "IF_DATA_List_2022_12.csv"
ENFORCED = ["emprestimo com consignacao em folha", "habitacao", "veiculos"]
UNSECURED = ["cartao de credito", "emprestimo sem consignacao em folha"]
PAYROLL = "emprestimo com consignacao em folha"
WEEKS, MIN_RX = 104, 20

log = d17.setup_logging(NAME)


def household_credit(anomes: int, rx: pd.DataFrame) -> pd.DataFrame:
    """Household credit by modality for each receiver in `rx` (org_id, cod_conglom_prud,
    cnpj_root): columns of carteira_pf by plain modality name, total, and the match route."""
    c = pd.read_parquet(PROC / "institution_credit_panel.parquet")
    c = c[c["anomes"] == anomes].copy()
    c["codinst"] = c["codinst"].astype(str)
    c["mod"] = c["modalidade"].map(k21._plain)
    lst = pd.read_csv(IF_LIST, dtype=str, sep=None, engine="python")
    by = lst.drop_duplicates("CodInst").set_index("CodInst")
    leg = c["codinst"].str.len() < 7
    key = pd.Series(np.where(leg, "C" + c["codinst"].str.zfill(7), c["codinst"].str.zfill(8)),
                    index=c.index)
    c["prud"] = key.map(by["CodConglomeradoPrudencial"])
    c["root"] = np.where(leg, key.map(by["CnpjInstituicaoLider"]), c["codinst"].str.zfill(8))
    wide = c.pivot_table(index=["codinst", "prud", "root"], columns="mod", values="carteira_pf",
                         aggfunc="sum", fill_value=0.0, dropna=False).reset_index()
    mods = [m for m in wide.columns if m not in ("codinst", "prud", "root")]
    out = []
    for r in rx.itertuples(index=False):
        m = wide[wide["prud"] == r.cod_conglom_prud] if pd.notna(r.cod_conglom_prud) else \
            wide.iloc[0:0]
        how = "prudential conglomerate"
        if not len(m) and pd.notna(r.cnpj_root):
            m, how = wide[wide["root"] == r.cnpj_root], "cnpj root"
        row = {"org_id": r.org_id, "match": how if len(m) else "not in source"}
        row.update({mo: float(m[mo].sum()) if len(m) else np.nan for mo in mods})
        out.append(row)
    h = pd.DataFrame(out)
    h["total"] = h[mods].sum(axis=1, min_count=1)
    log.info("household credit %d: %d receivers matched (%s)", anomes,
             int((h["match"] != "not in source").sum()), h["match"].value_counts().to_dict())
    return h


def exposure(rx: pd.DataFrame) -> pd.DataFrame:
    h = household_credit(202212, rx)
    enf = h[[m for m in ENFORCED if m in h.columns]].sum(axis=1, min_count=1)
    uns = h[[m for m in UNSECURED if m in h.columns]].sum(axis=1, min_count=1)
    base = (enf + uns).where(enf + uns > 0)
    h["u"] = uns / base
    h["payroll"] = h.get(PAYROLL, np.nan) / base
    h["neither_share"] = 1 - (enf + uns) / h["total"].where(h["total"] > 0)
    h["lender"] = (h["total"] > 0).astype(int)
    assert h["u"].dropna().between(0, 1).all() and h["payroll"].dropna().between(0, 1).all()
    return h


def panel(kinds: pd.DataFrame) -> pd.DataFrame:
    """Receiver-week panel of the paper sample with the calls by kind (net_21)."""
    p = n14.panel()
    p["org_id"] = p["org_id"].astype(str)
    p = p.merge(k21.kind_week(kinds), on=["org_id", "date"], how="left",
                validate="one_to_one")
    for k in k21.KINDS:
        p[f"calls_{k}"] = p[f"calls_{k}"].fillna(0.0)
    p["sh"] = p["calls_static"] + p["calls_history"]
    p["sh4"] = sum(n14.lp._sh(p, "sh", -l) for l in range(4))
    p["new4"] = sum(n14.lp._sh(p, "new_org", -l) for l in range(4))
    dates = sorted(p["date"].unique())[-WEEKS:]
    return p[p["date"].isin(dates)].copy()


def outcome(p: pd.DataFrame, x: str) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore"):
        if x == "x1":
            v = p["calls_current"] / p["sh"]
        elif x == "x2":
            v = p["calls_data"] * 52 / 12 / p["k52_org"]
        else:
            v = p["sh4"] / p["new4"]
    return np.log(v.where(v > 0))


def estimate(p: pd.DataFrame, x: str, reg: str) -> dict:
    """One regression: outcome x on the exposure measure reg, log assets and digital, week
    effects, receivers as clusters (net_boot)."""
    d = pd.DataFrame({"org_id": p["org_id"], "date": p["date"], "y": outcome(p, x),
                      reg: p[reg], "log_assets": p["log_total_assets"],
                      "digital": p["digital"]}).replace([np.inf, -np.inf], np.nan).dropna()
    d = d.reset_index(drop=True)
    rx = d.drop_duplicates("org_id")
    d[reg] = (d[reg] - rx[reg].mean()) / rx[reg].std()       # standardized across receivers
    keep = [reg, "log_assets", "digital"]
    y, X, gc, groups = net_boot.prep(d, "y", keep, ("date",), "org_id")
    b, se = net_boot._ols_cluster(y, X, gc)
    n_rx = d["org_id"].nunique()
    desc = int(n_rx < MIN_RX)
    pb = np.nan if desc else net_boot.boot_wcr(d, "y", keep, reg, ("date",), "org_id")
    log.info("%s on %s: b=%+.3f se=%.3f p=%.3f n=%d rx=%d", x, reg, b[0], se[0], pb, len(d),
             n_rx)
    return {"spec": x, "term": reg, "b": float(b[0]), "se": float(se[0]), "p_boot": pb,
            "n_obs": len(d), "n_rx": n_rx, "descriptive_only": desc,
            "status": "ok" if not desc else f"descriptive only: fewer than {MIN_RX} receivers"}


NOTE = (
    "Each column regresses a receiver's weekly calls on the composition of its household "
    "lending in December 2022, with week effects, over the last 104 weeks of the sample. "
    "The unsecured share is card credit and personal loans without payroll deduction over "
    "these plus payroll loans, housing and vehicle loans. The payroll share is payroll "
    "loans over the same total. Both are standardized across the receivers of each sample, "
    "and each regression controls for log total assets and an indicator of digital "
    "institutions. The outcome is the log of calls on current data over calls on static "
    "data and history in the first column, the log of monthly data calls per implied "
    "consent in the second, and the log of calls on static data and history per implied new "
    "consent, over four weeks, in the third. Identification is across receivers, which differ in "
    "more than their lending. Brackets give [[math:p]]-values from a restricted wild "
    "cluster bootstrap by receiver [[pcite:cameron2008bootstrap]]. Stars mark bootstrap "
    "[[math:p]]-values below 0.10, 0.05 and 0.01. Source: Open Finance Brasil dashboard, "
    "Central Bank of Brazil credit data, author's calculations.")


def main() -> None:
    t0 = time.time()
    assert net_asof.NET_ASOF == "2026-06-26", "not the paper sample"
    kinds = pd.read_csv(k21.REF / "of_endpoint_kind.csv", encoding="utf-8")
    p = panel(kinds)
    a = pd.read_parquet(PROC / "net_node_attrs.parquet")
    a["org_id"] = a["org_id"].astype(str)
    rx = a[a["org_id"].isin(p["org_id"].unique())][["org_id", "organisation",
                                                    "cod_conglom_prud", "cnpj_root",
                                                    "log_total_assets", "is_digital_D"]]
    ex = exposure(rx)
    rx = rx.merge(ex[["org_id", "u", "payroll", "neither_share", "lender", "match"]],
                  on="org_id", how="left")
    p = p.merge(rx[["org_id", "log_total_assets", "u", "payroll", "lender"]], on="org_id",
                how="left")
    p["digital"] = p["org_id"].map(rx.set_index("org_id")["is_digital_D"]).map(
        {"D": 1.0, "B": 0.0})
    n_non = int((rx["lender"].fillna(0) == 0).sum())
    log.info("receivers: %d; lenders %d; non-lenders or not in the credit data %d", len(rx),
             int(rx["lender"].fillna(0).sum()), n_non)
    pl = p[p["lender"] == 1]
    rows = [estimate(pl, x, "u") for x in ("x1", "x2", "x3")]
    rows += [estimate(pl, x, "payroll") for x in ("x1", "x2")]
    res = pd.DataFrame(rows)
    res = pd.concat([res, pd.DataFrame([{"spec": "sample", "term": "n_nonlender",
                                         "n_rx": n_non, "status": "left out of E4"}])],
                    ignore_index=True)
    atomic_write_outputs(res, PROC, NAME, sort_cols=["spec", "term"], log=log)
    keys = []
    for r in rows:
        nm = "unsecured" if r["term"] == "u" else "payroll"
        keys += [{"key": f"net.demand.td.mh.{r['spec']}.{nm}.b", "value": r["b"]},
                 {"key": f"net.demand.td.mh.{r['spec']}.{nm}.p_boot", "value": r["p_boot"]}]
    x1 = rows[0]
    keys += [{"key": "net.demand.td.mh.n_rx", "value": x1["n_rx"], "kind": "count"},
             {"key": "net.demand.td.mh.n_obs", "value": x1["n_obs"], "kind": "count"},
             {"key": "net.demand.td.mh.n_nonlender", "value": n_non, "kind": "count"}]
    keys = [{"kind": "real", "source": SOURCE, **k} for k in keys if pd.notna(k["value"])]
    d17.write_keys(keys, f"{NAME}_keys", log)
    t = []
    by = {(r["spec"], r["term"]): r for r in rows}
    for term, lab in (("u", "Unsecured share"), ("payroll", "Payroll share")):
        t.append({"Row": lab, **{c: sty_coef(by[(c, term)]["b"], by[(c, term)]["p_boot"])
                                 if (c, term) in by else "" for c in ("x1", "x2", "x3")}})
        t.append({"Row": "", **{c: sty_p(by[(c, term)]["p_boot"]) if (c, term) in by
                                else "" for c in ("x1", "x2", "x3")}})
    t.append({"Row": "Observations", **{c: sty_n(by[(c, "u")]["n_obs"])
                                        for c in ("x1", "x2", "x3")}})
    t.append({"Row": "Receivers", **{c: sty_n(by[(c, "u")]["n_rx"])
                                     for c in ("x1", "x2", "x3")}})
    d17.write_fragment(pd.DataFrame(t), NAME, "Data demand and the composition of lending",
                       NOTE, {"width": "2.6cm", "header": {
                           "Row": "", "x1": "Current over static data and history",
                           "x2": "Data calls per consent",
                           "x3": "Static data and history per new consent"},
                           "rpad": "1.2em"}, "net_22_demand_exposure.py")
    _scatter(p, rx)
    log.info("net_demand_exposure done in %.1f min", (time.time() - t0) / 60)


def _scatter(p: pd.DataFrame, rx: pd.DataFrame) -> None:
    """Report figure: current share of data calls against u_j, one point per lender."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = p.groupby("org_id")[["calls_current", "calls_data"]].sum()
    s["cur"] = s["calls_current"] / s["calls_data"].where(s["calls_data"] > 0)
    d = rx.set_index("org_id").join(s["cur"]).dropna(subset=["u", "cur"])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(d["u"], d["cur"], s=22, color="#0072B2")
    for name, r in d.iterrows():
        ax.annotate(str(r["organisation"])[:18], (r["u"], r["cur"]), fontsize=5.5,
                    xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("Unsecured share of household lending, December 2022")
    ax.set_ylabel("Current data, share of data calls (last 104 weeks)")
    d17.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(d17.FIG / "demand_exposure_scatter.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s (%d lenders)", d17.FIG / "demand_exposure_scatter.png", len(d))


if __name__ == "__main__":
    main()
