"""net_21_demand_kinds.py — static and current data (E3 of handoff 2026-12-08).

Author: Pedro Feijo de Moraes

Exploratory; nothing enters the paper until Pedro decides. Paper sample (NET_ASOF
2026-06-26, pinned here before any import), transactional data, receiver side.

Classification (reference/of_endpoint_kind.csv, new; no scraped file changes). One row per
transactional-data endpoint of reference/of_endpoint_catalog.csv, by its label (accents
ignored, lower case), in this order:
    consent management  semantic_category == consent-mgmt (21, 22, 23, 80, 111, 112)
    current             label contains saldo, limites, recentes, fatura de, pagamentos do
                        contrato, parcelas do contrato, or posicao
    history             label contains transacoes or movimentacoes
    static              every other data endpoint
The headline split is static plus history against current; history is also reported.

E3a. Shares of data calls by kind: overall, by quarter, and over the first and the last four
    quarters of the sample, from of_org_endpoint_week (role client). The weeks from
    2026-06-12 miss endpoint 160 (not in the catalog): they are flagged, and its volume is
    the uncatalogued rest of the receiver's total. Shares by the classes of E2 are in
    net_20_demand_taxonomy.
E3b. net_14's local projection Z1 (log new consents with the indicator for weeks without
    consents, four lags, receiver and week effects) with the log of the receiver's calls of
    one kind as the outcome, horizons 0, 1, 4, 13, 26. Receiver-weeks whose calls of the
    kind are zero at the base or at t + h are left out and counted.
E3c. net_13's long differences (week effects) of the calls of one kind on the implied
    stock, at 4, 13 and 26 weeks; bootstrap p against zero and against one.
E3d. log(y_k / K) = a_j + tau_t + lambda_k R + e, R = new consents over the last 4 (13)
    weeks over the implied 52-week stock K; receivers with their own intents and a complete
    52-week window. lambda_k > 0 means front-loaded calls.
Inference: restricted wild cluster bootstrap on receivers (net_boot, through net_14 and
net_13 for E3b and E3c), 999 draws, seed 42; cells with fewer than 20 receivers are
descriptive only.

Checks (assert): the kinds partition the 74 transactional-data endpoints and the consent-
management set is the six above; the three data kinds add up to the panel's calls_data in
every receiver-week before 2026-06-12; R has within-receiver variance.

Outputs: reference/of_endpoint_kind.csv; processed/net_demand_kinds (+ _keys);
tables/net_demand_kinds.tex (Drafts).

    python Open_Finance_Competition/net_21_demand_kinds.py
"""
from __future__ import annotations

import os
import sys
import time
import unicodedata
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
from make_network_report import sty_coef, sty_n, sty_p  # noqa: E402

NAME = "net_demand_kinds"
SOURCE = "net_21_demand_kinds (paper sample, to 2026-06-26; exploratory E3)"
REF = paths.DATA_ROOT / "reference"
PROC = paths.PROCESSED
TD = "transactional-data"
KINDS = ["static", "history", "current"]
CURRENT = ["saldo", "limites", "recentes", "fatura de", "pagamentos do contrato",
           "parcelas do contrato", "posicao"]
HISTORY = ["transacoes", "movimentacoes"]
CONSENT_EPS = {21, 22, 23, 80, 111, 112}
EP160_FROM = "2026-06-12"
HS, SH = (0, 1, 4, 13, 26), (4, 13, 26)
MIN_RX = 20

log = d17.setup_logging(NAME)


def _plain(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", str(s).lower())
                   if not unicodedata.combining(ch))


def classify() -> pd.DataFrame:
    """One row per transactional-data endpoint with its kind and the rule that set it."""
    c = pd.read_csv(REF / "of_endpoint_catalog.csv", encoding="utf-8")
    c = c[c["phase"] == TD].copy()
    rows = []
    for r in c.itertuples(index=False):
        lab = _plain(r.endpoint_label)
        if r.semantic_category == "consent-mgmt":
            kind, rule = "consent management", "semantic_category consent-mgmt"
        elif any(w in lab for w in CURRENT):
            kind, rule = "current", "label: " + next(w for w in CURRENT if w in lab)
        elif any(w in lab for w in HISTORY):
            kind, rule = "history", "label: " + next(w for w in HISTORY if w in lab)
        else:
            kind, rule = "static", "every other data endpoint"
        rows.append({"endpoint_id": int(r.endpoint_id), "endpoint_label": r.endpoint_label,
                     "api_group": r.api_group, "kind": kind, "rule": rule})
    k = pd.DataFrame(rows).sort_values("endpoint_id").reset_index(drop=True)
    assert k["endpoint_id"].is_unique and len(k) == len(c), "the kinds do not partition"
    assert set(k.loc[k["kind"] == "consent management", "endpoint_id"]) == CONSENT_EPS
    out = REF / "of_endpoint_kind.csv"
    tmp = out.with_suffix(".csv.tmp")
    k.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, out)
    log.info("wrote %s: %s", out, k["kind"].value_counts().to_dict())
    return k


def kind_week(kinds: pd.DataFrame) -> pd.DataFrame:
    """Receiver-week calls by kind (role client), paper sample; uncat = endpoints outside
    the catalog (endpoint 160 from 2026-06-12)."""
    e = pd.read_parquet(PROC / "of_org_endpoint_week.parquet")
    e = e[(e["phase"] == TD) & (e["role"] == "client")].copy()
    e["date"] = pd.to_datetime(e["date"]).dt.strftime("%Y-%m-%d")
    e = net_asof.apply("of_org_endpoint_week", e, log)
    e["kind"] = e["endpoint_id"].map(kinds.set_index("endpoint_id")["kind"]).fillna("uncat")
    w = e.pivot_table(index=["org_id", "date"], columns="kind", values="total",
                      aggfunc="sum", fill_value=0.0)
    w.columns = [f"calls_{c.replace(' ', '_')}" for c in w.columns]
    w = w.reset_index()
    w["org_id"] = w["org_id"].astype(str)
    n_unc = float(w["calls_uncat"].sum()) if "calls_uncat" in w.columns else 0.0
    log.info("endpoint tensor rows outside the catalog: %.0f calls (endpoint 160 is not in "
             "the tensor at all; its volume is the panel's calls_uncat, organisation total "
             "minus the tensor)", n_unc)
    return w.drop(columns=["calls_uncat"], errors="ignore")


def shares(p: pd.DataFrame) -> list[dict]:
    """E3a: shares of data calls by kind, overall, by quarter, first and last four quarters."""
    rows = []
    q = pd.PeriodIndex(pd.to_datetime(p["date"]), freq="Q").astype(str)
    qs = sorted(q.unique())
    groups = {"overall": slice(None), "first": q.isin(qs[:4]), "last": q.isin(qs[-4:])}
    groups.update({f"q{x}": q == x for x in qs})
    for g, m in groups.items():
        s = p.loc[m, [f"calls_{k}" for k in KINDS]].sum()
        for k in KINDS:
            rows.append({"part": "E3a", "kind": k, "group": g, "b": float(s[f"calls_{k}"]
                                                                          / s.sum()),
                         "n_obs": int(np.asarray(m).sum()) if g != "overall" else len(p),
                         "status": "share of data calls"})
    fl = p["date"] >= EP160_FROM
    rows.append({"part": "E3a", "kind": "uncat", "group": "flag_ep160",
                 "b": float(p.loc[fl, "calls_uncat"].sum()), "n_obs": int(fl.sum()),
                 "status": f"weeks from {EP160_FROM}: endpoint 160 missing from the "
                           "catalog; its calls (here) are outside every kind"})
    return rows


def lp_rows(p: pd.DataFrame) -> list[dict]:
    """E3b: Z1 with the calls of one kind as the outcome."""
    rows = []
    for k in KINDS:
        pk = p.assign(calls_data=p[f"calls_{k}"])
        for h in HS:
            d0 = n14._z_frame(p, "Z1", h)
            dk = n14._z_frame(pk, "Z1", h)
            out = int((dk["lhs"].isna() & d0["lhs"].notna()).sum())
            r = n14._fit(dk, h)
            desc = int(r["n_rx"] < MIN_RX) if np.isfinite(r["n_rx"]) else 1
            rows.append({"part": "E3b", "kind": k, "h": h, "b": r["est"], "se": r["se"],
                         "p_boot": np.nan if desc else r["p_boot"], "n_obs": r["n_obs"],
                         "n_rx": r["n_rx"], "descriptive_only": desc,
                         "status": f"{out} receiver-weeks with zero calls of the kind left "
                                   "out"})
            log.info("E3b %-8s h=%2d b=%+.3f p=%.3f n=%d", k, h, r["est"], r["p_boot"],
                     r["n_obs"])
    return rows


def stock_rows(p: pd.DataFrame) -> list[dict]:
    """E3c: long differences on the implied stock, week effects, p against 0 and 1."""
    rows = []
    for k in KINDS:
        for h in SH:
            d = n14.st.long_diff(p, h, f"calls_{k}", "k52_org", False, False)
            r = n14.st.ols_fe(d, "dly", ["dlk"], ("date",), "dlk")
            one = (n14.st.ols_fe(d.assign(dly1=d["dly"] - d["dlk"]), "dly1", ["dlk"],
                                 ("date",), "dlk")["p_boot"]
                   if not r["descriptive_only"] else np.nan)
            rows.append({"part": "E3c", "kind": k, "h": h, "b": r["theta"],
                         "se": r["se_cluster"], "p_boot": r["p_boot"], "p_boot_one": one,
                         "n_obs": r["n_obs"], "n_rx": r["n_rx"],
                         "descriptive_only": r["descriptive_only"], "status": "ok"})
            log.info("E3c %-8s h=%2d b=%+.3f p0=%.3f p1=%.3f", k, h, r["theta"],
                     r["p_boot"], one)
    return rows


def age_rows(p: pd.DataFrame) -> list[dict]:
    """E3d: calls per consent on the share of the stock obtained in the last 4 (13) weeks."""
    rows = []
    s = p[(p["flag_no_creation_rx"] == 0) & (p["age_weeks"] >= 52)].copy()
    for w, tag in ((4, ""), (13, ".w13")):
        new = sum(n14.lp._sh(p, "new_org", -l) for l in range(w)).loc[s.index]
        s["R"] = new / s["k52_org"].where(s["k52_org"] > 0)
        for k in KINDS:
            y = s[f"calls_{k}"] / s["k52_org"]
            d = s.assign(ly=np.log(y.where(y > 0)))[["org_id", "date", "ly", "R"]]
            d = d.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
            within = d.groupby("org_id")["R"].transform(lambda v: v - v.mean())
            assert float((within ** 2).sum()) > 0, "R has no within-receiver variance"
            yy, X, gc, groups = net_boot.prep(d, "ly", ["R"], ("org_id", "date"), "org_id")
            b, se = net_boot._ols_cluster(yy, X, gc)
            n_rx = d["org_id"].nunique()
            desc = int(n_rx < MIN_RX)
            pb = (np.nan if desc else
                  net_boot.boot_wcr(d, "ly", ["R"], "R", ("org_id", "date"), "org_id"))
            rows.append({"part": "E3d", "kind": k, "group": f"w{w}", "b": float(b[0]),
                         "se": float(se[0]), "p_boot": pb, "n_obs": len(d), "n_rx": n_rx,
                         "descriptive_only": desc,
                         "status": f"R over the last {w} weeks; within-receiver SD of R "
                                   f"{float(within.std()):.4f}"})
            log.info("E3d %-8s w=%2d lambda=%+.3f se=%.3f p=%.3f n=%d rx=%d", k, w, b[0],
                     se[0], pb, len(d), n_rx)
    return rows


def level_rows(p: pd.DataFrame) -> list[dict]:
    """E3d, level form (the framework's y_jgt = q_new_g c_jt + q_jg K_jt): y_k / K on c / K
    with receiver and week effects, same sample as the log form. q_new_k is the number of
    calls of a first reading; the mean of q_j (net of week effects) is mean(y/K) -
    q_new mean(c/K); the share of first readings is q_new mean(c/K) / mean(y_k/K)."""
    rows = []
    s = p[(p["flag_no_creation_rx"] == 0) & (p["age_weeks"] >= 52)
          & (p["k52_org"] > 0)].copy()
    s["x"] = s["new_org"] / s["k52_org"]
    for k in KINDS:
        d = s.assign(z=s[f"calls_{k}"] / s["k52_org"])[["org_id", "date", "z", "x",
                                                         "new_org", f"calls_{k}"]]
        d = d.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        within = d.groupby("org_id")["x"].transform(lambda v: v - v.mean())
        assert float((within ** 2).sum()) > 0, "c/K has no within-receiver variance"
        yy, X, gc, _ = net_boot.prep(d, "z", ["x"], ("org_id", "date"), "org_id")
        b, se = net_boot._ols_cluster(yy, X, gc)
        n_rx = d["org_id"].nunique()
        desc = int(n_rx < MIN_RX)
        pb = (np.nan if desc else
              net_boot.boot_wcr(d, "z", ["x"], "x", ("org_id", "date"), "org_id"))
        q_mean = float(d["z"].mean() - b[0] * d["x"].mean())
        # in the regression's units (per implied consent), so share + holding = 1 at the
        # means; the same ratio in raw levels weights large receivers and can pass one
        share = float(b[0] * d["x"].mean() / d["z"].mean())
        share_lev = float(b[0] * d["new_org"].mean() / d[f"calls_{k}"].mean())
        rows.append({"part": "E3d_level", "kind": k, "group": "q_new", "b": float(b[0]),
                     "se": float(se[0]), "p_boot": pb, "n_obs": len(d), "n_rx": n_rx,
                     "descriptive_only": desc,
                     "status": f"q_mean {q_mean:.4f} (weekly calls per consent held, net of "
                               f"first readings); share_first {share:.4f}"})
        rows.append({"part": "E3d_level", "kind": k, "group": "q_mean", "b": q_mean,
                     "n_obs": len(d), "n_rx": n_rx, "status": "mean of q_j + tau_t"})
        rows.append({"part": "E3d_level", "kind": k, "group": "share_first", "b": share,
                     "n_obs": len(d), "n_rx": n_rx,
                     "status": f"q_new mean(c/K) / mean(y_k/K); in raw levels {share_lev:.4f}; compare "
                               "the E3b elasticity at h=0"})
        log.info("E3d level %-8s q_new=%.2f se=%.2f p=%.3f q_mean=%.3f share_first=%.3f "
                 "n=%d rx=%d", k, b[0], se[0], pb, q_mean, share, len(d), n_rx)
    return rows


def table(res: pd.DataFrame) -> pd.DataFrame:
    head = {"static": "Static data", "history": "History", "current": "Current data"}
    r = []

    def get(part, k, **kw):
        m = (res["part"] == part) & (res["kind"] == k)
        for c, v in kw.items():
            m &= res[c] == v
        return res[m].iloc[0]
    for g, lab in (("overall", "Whole sample"), ("first", "First four quarters"),
                   ("last", "Last four quarters")):
        r.append({"Panel": "Share of data calls", "Row": lab,
                  **{head[k]: f"{get('E3a', k, group=g)['b']:.3f}" for k in KINDS}})
    for h in (0, 4, 13):
        x = {k: get("E3b", k, h=h) for k in KINDS}
        r.append({"Panel": "Response to new consents", "Row": f"{h} weeks",
                  **{head[k]: sty_coef(x[k]["b"], x[k]["p_boot"]) for k in KINDS}})
        r.append({"Row": "", **{head[k]: sty_p(x[k]["p_boot"]) for k in KINDS}})
    for h in (13, 26):
        x = {k: get("E3c", k, h=h) for k in KINDS}
        r.append({"Panel": "Stock elasticity", "Row": f"{h} weeks",
                  **{head[k]: sty_coef(x[k]["b"], x[k]["p_boot"]) for k in KINDS}})
        r.append({"Row": "", **{head[k]: sty_p(x[k]["p_boot"]) for k in KINDS}})
        r.append({"Row": "", **{head[k]: sty_p(x[k]["p_boot_one"], open_="{",
                                               close="[[rc]]") for k in KINDS}})
    x = {k: get("E3d", k, group="w4") for k in KINDS}
    r.append({"Panel": "Share of the stock obtained in the last four weeks",
              "Row": "Coefficient", **{head[k]: sty_coef(x[k]["b"], x[k]["p_boot"])
                                       for k in KINDS}})
    r.append({"Row": "", **{head[k]: sty_p(x[k]["p_boot"]) for k in KINDS}})
    r.append({"Row": "Observations", **{head[k]: sty_n(x[k]["n_obs"]) for k in KINDS}})
    r.append({"Row": "Receivers", **{head[k]: sty_n(x[k]["n_rx"]) for k in KINDS}})
    q = {k: get("E3d_level", k, group="q_new") for k in KINDS}
    r.append({"Panel": "First readings, level form", "Row": "Calls of a first reading",
              **{head[k]: sty_coef(q[k]["b"], q[k]["p_boot"], 2) for k in KINDS}})
    r.append({"Row": "", **{head[k]: sty_p(q[k]["p_boot"]) for k in KINDS}})
    r.append({"Row": "Weekly calls per consent held", **{
        head[k]: f"{get('E3d_level', k, group='q_mean')['b']:.3f}" for k in KINDS}})
    r.append({"Row": "Share of first readings in a week's calls", **{
        head[k]: f"{get('E3d_level', k, group='share_first')['b']:.3f}" for k in KINDS}})
    return pd.DataFrame(r, columns=["Panel", "Row"] + list(head.values())).fillna("")


NOTE = (
    "Each endpoint of the transactional-data APIs is classified by its label: current data "
    "are balances, limits, recent transactions, card bills and loan payments and "
    "installments. History is the full transaction record. Static data are every other "
    "data endpoint, such as identification, account lists and contract terms. Panel A gives "
    "each kind's share of data calls over the paper sample and its first and last four "
    "quarters. Panel B reports local projections [[pcite:jorda2005estimation]] of the log "
    "of the receiver's calls of each kind on log implied new consents, with an indicator "
    "for weeks without new consents, four lags, and receiver and week effects. Panel C "
    "reports long differences of the log calls of each kind on the log implied stock of "
    "consents, with week effects. Panel D regresses the "
    "log calls of each kind per implied consent on the share of the implied stock obtained "
    "in the last four weeks, with receiver and week effects, on the receivers that open "
    "their own consent intents. Panel E regresses the calls of each kind per implied "
    "consent on implied new consents per implied consent, in levels, with the same effects "
    "and sample: the coefficient is the number of calls of a first reading of a new "
    "consent, the second row the mean weekly calls per consent held net of first readings, "
    "and the third the implied share of first readings in a week's calls at the sample "
    "means. Brackets give [[math:p]]-values against zero and braces "
    "against one, from a restricted wild cluster bootstrap by receiver "
    "[[pcite:cameron2008bootstrap]]. Stars mark bootstrap [[math:p]]-values below 0.10, "
    "0.05 and 0.01. The implied consents rest on a proxy whose level is unreliable. "
    "Source: Open Finance Brasil dashboard, author's calculations.")
LAYOUT = {"width": "2.2cm", "header": {"Row": ""}, "rpad": "1.2em",
          "panels": [{"cols": ["Panel"], "fmt": "\\textit{{Panel {letter}. {Panel}}}"}]}


def keys(res: pd.DataFrame) -> list[dict]:
    out = []

    def add(k, v, kind="real"):
        if pd.notna(v):
            out.append({"key": f"net.demand.td.kind.{k}", "value": float(v), "kind": kind,
                        "source": SOURCE})
    for r in res.itertuples(index=False):
        if r.part == "E3a" and r.group in ("overall", "first", "last"):
            add(f"share.{r.kind}" + ("" if r.group == "overall" else f".{r.group}"), r.b,
                "share")
        elif r.part == "E3b":
            add(f"lp.{r.kind}.h{int(r.h)}.b", r.b)
            add(f"lp.{r.kind}.h{int(r.h)}.p_boot", r.p_boot)
        elif r.part == "E3c":
            add(f"stock.{r.kind}.h{int(r.h)}.b", r.b)
            add(f"stock.{r.kind}.h{int(r.h)}.p_boot", r.p_boot)
            add(f"stock.{r.kind}.h{int(r.h)}.p_boot_one", r.p_boot_one)
        elif r.part == "E3d":
            tag = "" if r.group == "w4" else ".w13"
            add(f"age.{r.kind}.b{tag}", r.b)
            add(f"age.{r.kind}.p_boot{tag}", r.p_boot)
        elif r.part == "E3d_level" and r.group == "q_new":     # Section 8: q_new, not xi
            add(f"first.{r.kind}.q_new", r.b)
            add(f"first.{r.kind}.p_boot", r.p_boot)
        elif r.part == "E3d_level" and r.group == "q_mean":    # F1
            add(f"first.{r.kind}.q_mean", r.b)
        elif r.part == "E3d_level" and r.group == "share_first":
            add(f"first.{r.kind}.share_first", r.b, "share")
    return out


def main() -> None:
    t0 = time.time()
    assert net_asof.NET_ASOF == "2026-06-26", "not the paper sample"
    kinds = classify()
    p = n14.panel()
    p["org_id"] = p["org_id"].astype(str)
    kw = kind_week(kinds)
    p = p.merge(kw, on=["org_id", "date"], how="left", validate="one_to_one")
    for c in [f"calls_{k}" for k in KINDS] + ["calls_uncat", "calls_consent_management"]:
        p[c] = p.get(c, pd.Series(0.0, index=p.index)).fillna(0.0)
    gap = (p[[f"calls_{k}" for k in KINDS]].sum(axis=1) - p["calls_data"]).abs()
    pre = p["date"] < EP160_FROM
    log.info("data kinds vs calls_data: max |gap| %.1f before %s, %.1f after", gap[pre].max(),
             EP160_FROM, gap[~pre].max())
    assert gap[pre].max() < 0.5, "the data kinds do not add up to calls_data"
    res = pd.DataFrame(shares(p) + lp_rows(p) + stock_rows(p) + age_rows(p)
                       + level_rows(p))
    res = res.reindex(columns=["part", "kind", "group", "h", "b", "se", "p_boot",
                               "p_boot_one", "n_obs", "n_rx", "descriptive_only", "status"])
    atomic_write_outputs(res, PROC, NAME, sort_cols=["part", "kind", "group", "h"], log=log)
    d17.write_keys(keys(res), f"{NAME}_keys", log)
    d17.write_fragment(table(res), NAME, "Static and current data", NOTE, LAYOUT,
                       "net_21_demand_kinds.py")
    log.info("net_demand_kinds: %d rows in %.1f min", len(res), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
