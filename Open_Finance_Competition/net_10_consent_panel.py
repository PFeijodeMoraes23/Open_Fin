"""net_10_consent_panel.py — receiver-by-week panel of implied new consents and data calls.

Author: Pedro Feijo de Moraes

Consent-response exercise (consent_response_handoff_2026-11-30, tasks C1 and C2). Exploratory:
no paper table, figure or \\pn key. Sample end 2026-07-31 FOR THIS EXERCISE ONLY: the script
sets NET_ASOF=2026-07-31 in its own process (unless the caller set it) and reads every dated
input through net_asof.apply(); net_asof.py and the outputs of net_1 to net_9 are untouched.

Definitions (transactional data, role client = the receiver's perspective):
* intents        endpoint 21 "Criar novo pedido de consentimento" — consent REQUESTS, not
                 granted consents (flag F1);
* poll_consent   endpoints 22 + 80, summed: the dashboard cannot tell detail reads from
                 revocations apart (flag F2); poll_resources = endpoint 23;
* renew / extensions  endpoints 112 / 111;
* calls_data     every TD endpoint whose semantic_category is not consent-mgmt, PLUS the
                 uncatalogued accounts endpoint 160 (live from 2026-06-12, reply L3), which
                 is also added to calls_accounts; `calls_uncat` keeps it visible on its own;
* rate_rx        the receiver's own consent conversion rate (funnels_org_week, consents /
                 receivers / client); rate_rx_nat the national one (funnels_panel);
* new_org = intents * rate_rx and new_nat = intents * rate_rx_nat, never combined;
* k52_*          trailing 52-week sum of new_* up to and including t (a consent lives at most
                 twelve months, no early revocation: flag F2); kcum_org the running sum. Weeks
                 where new_org is NaN add nothing and are COUNTED in k52_org_nmiss /
                 kcum_org_nmiss — flagged, not imputed.

Inputs (paths.PROCESSED): of_org_endpoint_week (stored tensor, TD client ends 2026-06-26) and
of_org_endpoint_week_tdclient_tail_20261130 (scrape_22c: every receiver x endpoint incl.
endpoint 160, 2026-06-12 to 2026-07-31); of_org_week; of_org_status_week; of_endpoint_week;
funnels_org_week; funnels_panel; consents_active_panel; consents_unique_panel;
net_node_attrs; net_quality_flags; reference/of_endpoint_catalog.csv. The stored tensor is
used up to 2026-06-26 and the tail from 2026-07-03; endpoint 160 comes from the tail for all
eight tail weeks. The three overlapping weeks are compared (quality check `tail_overlap`).

Outputs (csv + parquet, new names, nothing rewritten):
    net_consent_rx_week        one row per (org_id, date), receiver's entry week to 2026-07-31
    net_consent_national_week  one row per date
    net_consent_quality        long: check, date, org_id, item, value (C2 checks 1-6, plus the
                               probe reproduction and the C1 assert results)
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("NET_ASOF", "2026-07-31")       # this exercise only (Pedro, 2026-11-30)

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))
sys.path.insert(0, str(HERE))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from utils import paths                               # noqa: E402
from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_asof                                       # noqa: E402
from make_network_report import AGGREGATORS, BIG5, DIGITAL2  # noqa: E402

PROC = paths.PROCESSED
CATALOG = CODE / "Open_Finance_Debt" / "reference" / "of_endpoint_catalog.csv"
TAIL = "of_org_endpoint_week_tdclient_tail_20261130"
END = "2026-07-31"
PAPER_END = "2026-06-26"
STORED_END = "2026-06-26"           # last week of the stored TD tensor
TD, RX = "transactional-data", "client"
EP_INTENT, EP_POLL, EP_RES, EP_RENEW, EP_EXT = 21, (22, 80), 23, 112, 111
UNCAT_CATEGORY = {160: "accounts"}  # API "accounts" / Contas (reply L3, reply O)
CATS = ["accounts", "cards", "credit-detail", "credit-browsing", "identity",
        "investments", "misc"]
JUMPS = ["2023-01-27", "2023-12-22", "2024-06-21", "2025-02-28", "2025-10-03", "2026-03-06"]
PROBE = {"intents_2023-01-06": 3_205_523, "active_client_2023-01-06": 21_206_242,
         "active_client_2026-01-02": 155_636_379}

log = logging.getLogger("net_10_consent_panel")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")


def _iso(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def _load(name: str) -> pd.DataFrame:
    """Processed panel (parquet preferred), dates as ISO strings, cut by net_asof.apply() and,
    for the panels net_asof does not list, to NET_ASOF directly (same rule)."""
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            d = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            break
    else:
        raise SystemExit(f"required panel {name} missing from {PROC}")
    if "date" in d.columns:
        d["date"] = _iso(d["date"])
        d = net_asof.apply(name, d, log)
        d = d[d["date"] <= (net_asof.NET_ASOF or END)].reset_index(drop=True)
    return d


def _half(d: pd.Series) -> pd.Series:
    t = pd.to_datetime(d)
    return t.dt.year.astype(str) + np.where(t.dt.month <= 6, "H1", "H2")


# --------------------------------------------------------------------------- tensor
def load_tensor(q: list) -> pd.DataFrame:
    """TD client endpoint tensor: stored to 2026-06-26, tail from 2026-07-03, endpoint 160
    from the tail. Records the overlap comparison in `q`."""
    st = _load("of_org_endpoint_week")
    st = st[(st["phase"] == TD) & (st["role"] == RX)]
    tl = _load(TAIL)
    tl["uncatalogued"] = tl["uncatalogued"].astype(bool)
    cat_tl = tl[~tl["uncatalogued"]]
    # overlap: the catalog endpoints of the tail against the stored tensor, 06-12 to 06-26
    k = ["org_id", "date", "endpoint_id"]
    ov_s = st[st["date"] >= cat_tl["date"].min()].set_index(k)["total"]
    ov_t = cat_tl[cat_tl["date"] <= STORED_END].set_index(k)["total"]
    both = pd.concat([ov_s.rename("stored"), ov_t.rename("tail")], axis=1).fillna(0)
    diff = (both["tail"] - both["stored"]).abs()
    q.append({"check": "tail_overlap", "item": "cells_compared", "value": len(both)})
    q.append({"check": "tail_overlap", "item": "cells_different", "value": int((diff > 0).sum())})
    q.append({"check": "tail_overlap", "item": "max_abs_diff", "value": float(diff.max())})
    log.info("tail overlap 2026-06-12..%s: %d cells, %d differ (max |diff| %s)", STORED_END,
             len(both), int((diff > 0).sum()), f"{diff.max():,.0f}")
    t = pd.concat([st[st["date"] <= STORED_END],
                   cat_tl[cat_tl["date"] > STORED_END],
                   tl[tl["uncatalogued"]]], ignore_index=True)
    return t[["org_id", "date", "endpoint_id", "total"]]


def tensor_wide(t: pd.DataFrame) -> pd.DataFrame:
    """Per (org_id, date): the consent endpoints, calls by category, calls_data, the
    uncatalogued volume and the sum over every endpoint."""
    cat = pd.read_csv(CATALOG)
    cat = cat[cat["phase"] == TD].set_index("endpoint_id")["semantic_category"].to_dict()
    cat.update(UNCAT_CATEGORY)
    unknown = sorted(set(t["endpoint_id"]) - set(cat))
    assert not unknown, f"endpoints without a category: {unknown}"
    t = t.assign(cat=t["endpoint_id"].map(cat))
    key = ["org_id", "date"]
    g = t.groupby(key)

    def ep(ids) -> pd.Series:
        ids = ids if isinstance(ids, tuple) else (ids,)
        return t[t["endpoint_id"].isin(ids)].groupby(key)["total"].sum()

    w = pd.DataFrame({"ep_sum": g["total"].sum()})
    w["intents"] = ep(EP_INTENT)
    w["poll_consent"] = ep(EP_POLL)
    w["poll_22"], w["poll_80"] = ep(22), ep(80)
    w["poll_resources"] = ep(EP_RES)
    w["renew"], w["extensions"] = ep(EP_RENEW), ep(EP_EXT)
    w["calls_uncat"] = ep(tuple(UNCAT_CATEGORY))
    data = t[t["cat"] != "consent-mgmt"]
    w["calls_data"] = data.groupby(key)["total"].sum()
    for c in CATS:
        w[f"calls_{c.replace('-', '_')}"] = data[data["cat"] == c].groupby(key)["total"].sum()
    return w.fillna(0.0).reset_index()


# --------------------------------------------------------------------------- receiver panel
def build_rx(q: list) -> pd.DataFrame:
    org = _load("of_org_week")
    org = org[(org["phase"] == TD) & (org["role"] == RX)]
    # of_org_week ends on 2026-06-26 for TD receivers: the tail scrape supplies the later
    # totals; the three overlapping weeks are compared (check `tail_org_overlap`).
    tor = _load(TAIL.replace("endpoint_week", "week"))
    k2 = ["org_id", "date"]
    a = org[org["date"] >= tor["date"].min()].groupby(k2)["total"].sum()
    b = tor[tor["date"] <= STORED_END].groupby(k2)["total"].sum()
    both = pd.concat([a.rename("stored"), b.rename("tail")], axis=1).fillna(0)
    dd = (both["tail"] - both["stored"]).abs()
    q.append({"check": "tail_org_overlap", "item": "cells_compared", "value": len(both)})
    q.append({"check": "tail_org_overlap", "item": "cells_different",
              "value": int((dd > 0).sum())})
    org = pd.concat([org[org["date"] <= STORED_END],
                     tor[tor["date"] > STORED_END]], ignore_index=True)
    totals = org.groupby(["org_id", "date"])["total"].sum().rename("calls_total_org")
    names = org.drop_duplicates("org_id").set_index("org_id")["organisation"]
    pos = totals[totals > 0].reset_index()
    entry = pos.groupby("org_id")["date"].min().rename("entry_week")
    grid_dates = sorted(org["date"].unique())
    assert all(pd.Timestamp(d).weekday() == 4 for d in grid_dates), "non-Friday week"
    rows = [(o, d) for o, e in entry.items() for d in grid_dates if d >= e]
    p = pd.DataFrame(rows, columns=["org_id", "date"])
    p = p.merge(totals.reset_index(), on=["org_id", "date"], how="left")
    p["calls_total_org"] = p["calls_total_org"].fillna(0.0)
    p = p.merge(entry.reset_index(), on="org_id", how="left")
    p["org_name"] = p["org_id"].map(names)
    p["age_weeks"] = ((pd.to_datetime(p["date"]) - pd.to_datetime(p["entry_week"]))
                      .dt.days // 7).astype(int)

    w = tensor_wide(load_tensor(q))
    p = p.merge(w, on=["org_id", "date"], how="left")
    covered = set(w["org_id"].unique())
    tail_orgs = set(_load(TAIL)["org_id"].unique()) | set(
        _load(TAIL.replace("endpoint_week", "week")).query("total > 0")["org_id"])
    # A receiver-week with no tensor row has zero endpoint calls ONLY if the tensor was
    # collected for it; otherwise the breakdown is missing (flag_no_tensor), not zero.
    p["flag_no_tensor"] = ((p["date"] > STORED_END) & ~p["org_id"].isin(tail_orgs)) | \
        ~p["org_id"].isin(covered)
    fill = [c for c in w.columns if c not in ("org_id", "date")]
    p.loc[~p["flag_no_tensor"], fill] = p.loc[~p["flag_no_tensor"], fill].fillna(0.0)
    p["ep_cov"] = p["ep_sum"] / p["calls_total_org"].replace(0, np.nan)

    st = _load("of_org_status_week")
    st = st[(st["phase"] == TD) & (st["role"] == RX)]
    q.append({"check": "succ_share", "item": "client_rows_in_status_panel",
              "value": len(st)})
    s = st.pivot_table(index=["org_id", "date"], columns="status_code", values="count",
                       aggfunc="sum").fillna(0.0)
    s.columns = [int(c) for c in s.columns]
    s = (s.get(200, 0) / (s.get(200, 0) + s.get(500, 0)).replace(0, np.nan)) \
        .rename("succ_share").reset_index()
    p = p.merge(s, on=["org_id", "date"], how="left")
    p["calls_data_adj"] = p["calls_data"] * p["succ_share"]

    fo = _load("funnels_org_week")
    fo = fo[(fo["funnel"] == "consents") & (fo["variant"] == "receivers")
            & (fo["role"] == RX)]
    fo = fo.groupby(["org_id", "date"], as_index=False)["rate"].mean() \
        .rename(columns={"rate": "rate_rx"})
    p = p.merge(fo, on=["org_id", "date"], how="left")
    fp = _load("funnels_panel")
    fp = fp[(fp["funnel"] == "consents") & (fp["variant"] == "receivers")]
    p = p.merge(fp[["date", "rate"]].rename(columns={"rate": "rate_rx_nat"}), on="date",
                how="left")
    p["new_org"] = p["intents"] * p["rate_rx"]
    p["new_nat"] = p["intents"] * p["rate_rx_nat"]

    p = p.sort_values(["org_id", "date"]).reset_index(drop=True)
    g = p.groupby("org_id")
    for src, dst in (("new_org", "k52_org"), ("new_nat", "k52_nat")):
        p[dst] = g[src].transform(lambda x: x.fillna(0).rolling(52, min_periods=1).sum())
        p[f"{dst}_nmiss"] = g[src].transform(
            lambda x: x.isna().astype(int).rolling(52, min_periods=1).sum()).astype(int)
    p["kcum_org"] = g["new_org"].transform(lambda x: x.fillna(0).cumsum())
    p["kcum_org_nmiss"] = g["new_org"].transform(lambda x: x.isna().cumsum()).astype(int)

    up = p["org_name"].str.upper()
    p["bloc"] = np.select([up.isin(BIG5), up.isin(DIGITAL2),
                           up.str.contains("|".join(AGGREGATORS), na=False)],
                          ["big5", "digital2", "agg"], default="other")
    attrs = _load("net_node_attrs")[["org_id", "seg_type", "tcb"]]
    p = p.merge(attrs, on="org_id", how="left")

    qf = _load("net_quality_flags")
    bad = set(qf.loc[qf["flag"] == "endpoint_tensor_incomplete", "date"])
    # every later week to END with the same shortfall: weeks in which the catalog-only
    # breakdown misses the uncatalogued endpoint (it is live from 2026-06-12)
    unc = p.groupby("date")["calls_uncat"].sum()
    bad |= set(unc[unc > 0].index)
    p["flag_tensor_bad"] = p["date"].isin(bad)
    p["flag_rate_missing"] = p["rate_rx"].isna()
    p["flag_rate_gt1"] = p["rate_rx"] > 1          # in funnels_org_week (rate_gt_1): kept
    # A5 (2026-12-01): receivers already active in the first panel week have that week as
    # entry_week by construction (left-censored); age_weeks stays as computed, but the
    # first-eight-week flag does not apply to them.
    p["entry_censored"] = (p["entry_week"] == min(grid_dates)).astype(int)
    p["flag_first8"] = (p["age_weeks"] < 8) & (p["entry_censored"] == 0)
    # A3 (2026-12-01): receivers whose data calls come without own consent creations
    obs = p[~p["flag_no_tensor"] & (p["calls_data"] > 0)]
    sz = (obs["intents"] == 0).groupby(obs["org_id"]).mean().rename("share_zero_intent")
    p = p.merge(sz.reset_index(), on="org_id", how="left")
    p["flag_no_creation_rx"] = (p["share_zero_intent"] > 0.25).astype(int)
    p["in_paper_sample"] = (p["date"] <= PAPER_END).astype(int)
    log.info("flag_tensor_bad weeks: %s", sorted(bad))
    return p


# --------------------------------------------------------------------------- national panel
def build_national(p: pd.DataFrame) -> pd.DataFrame:
    e = _load("of_endpoint_week")
    e = e[(e["phase"] == TD) & (e["role"] == RX)]
    cat = pd.read_csv(CATALOG)
    cat = cat[cat["phase"] == TD].set_index("endpoint_id")["semantic_category"]
    e = e.assign(cat=e["endpoint_id"].map(cat))
    piv = lambda m: e[m].groupby("date")["total"].sum()  # noqa: E731
    n = pd.DataFrame({"intents": piv(e["endpoint_id"] == EP_INTENT)})
    n["calls_data"] = piv(e["cat"] != "consent-mgmt")
    n["poll_consent"] = piv(e["endpoint_id"].isin(EP_POLL))
    n["poll_22"] = piv(e["endpoint_id"] == 22)
    n["poll_80"] = piv(e["endpoint_id"] == 80)
    n["poll_resources"] = piv(e["endpoint_id"] == EP_RES)
    n["ep_sum"] = piv(e["endpoint_id"].notna())
    n = n.fillna(0.0)          # zero within the weeks the national endpoint file covers
    allw = sorted(set(n.index) | set(p["date"]) | set(_load("consents_active_panel")["date"]))
    n = n.reindex(allw)        # later weeks (to END): NaN, flagged below
    n["flag_national_endpoint_missing"] = n["intents"].isna()
    fp = _load("funnels_panel")
    fp = fp[fp["funnel"] == "consents"].pivot_table(index="date", columns="variant",
                                                   values="rate")
    n["rate_rx_nat"] = fp["receivers"]
    n["rate_tx_nat"] = fp["transmitters"]
    n["new_nat"] = n["intents"] * n["rate_rx_nat"]
    ac = _load("consents_active_panel").pivot_table(index="date", columns="role",
                                                    values="value")
    n["active_client"], n["active_server"] = ac["client"], ac["server"]
    un = _load("consents_unique_panel")
    un = un[un["role"] == "client"].set_index("date")
    n["cpf_client"], n["cnpj_client"] = un["cpf"], un["cnpj"]
    org = _load("of_org_week")
    org = org[(org["phase"] == TD) & (org["role"] == RX)]
    n["org_week_total"] = org.groupby("date")["total"].sum()
    n["n_receivers"] = p[p["calls_total_org"] > 0].groupby("date")["org_id"].nunique()
    for c in ("intents", "new_org", "new_nat", "k52_org", "k52_nat", "calls_data",
              "calls_uncat"):
        n[f"sum_rx_{c}"] = p.groupby("date")[c].sum(min_count=1)
    n["in_paper_sample"] = (n.index <= PAPER_END).astype(int)
    return n.reset_index().rename(columns={"index": "date"})


# --------------------------------------------------------------------------- probe + asserts
def probe(n: pd.DataFrame, q: list) -> None:
    """Section 3 of the brief: rows 1-3 asserted exactly; the others recomputed on the
    paper sample and recorded (not asserted: the brief gives them rounded)."""
    nn = n.set_index("date")
    got = {"intents_2023-01-06": nn.loc["2023-01-06", "intents"],
           "active_client_2023-01-06": nn.loc["2023-01-06", "active_client"],
           "active_client_2026-01-02": nn.loc["2026-01-02", "active_client"]}
    for k, v in got.items():
        q.append({"check": "probe", "item": k, "value": float(v)})
        assert v == PROBE[k], f"probe {k}: {v} != {PROBE[k]}"
    s = n[n["in_paper_sample"] == 1].copy()
    cov = s["ep_sum"] / s["org_week_total"]
    rows = {"endpoint_sum_over_org_week_min": cov.min(),
            "endpoint_sum_over_org_week_median": cov.median()}
    s["half"] = _half(s["date"])
    for h, lab in (("2023H1", "2023-03-31"), ("2025H1", "2025-03-31"), ("2026H1", "2026-03-31")):
        win = s[(s["date"] <= lab) & (pd.to_datetime(s["date"]) >
                                      pd.Timestamp(lab) - pd.DateOffset(months=6))]
        rows[f"data_calls_per_active_consent_6m_to_{lab}"] = \
            (win["calls_data"] / win["active_client"]).mean()
        rows[f"implied_new_per_week_M_6m_to_{lab}"] = win["new_nat"].mean() / 1e6
    d_act = s["active_client"].diff()
    rows["weeks_new_below_dactive"] = int((s["new_nat"] < d_act).sum())
    rows["weeks_in_sample"] = len(s)
    dl_a = np.log(s["active_client"]).diff()
    dl_c = np.log(s["calls_data"]).diff()
    rows["sd_dlog_active"], rows["sd_dlog_calls_data"] = dl_a.std(), dl_c.std()
    rows["corr_dlog_active_calls"] = dl_a.corr(dl_c)
    for k, v in rows.items():
        q.append({"check": "probe", "item": k, "value": float(v)})
        log.info("probe %s = %.4f", k, v)


def asserts(p: pd.DataFrame, n: pd.DataFrame, q: list) -> None:
    assert not p.duplicated(["org_id", "date"]).any(), "duplicate (org_id, date)"
    assert (pd.to_datetime(p["date"]).dt.weekday == 4).all(), "non-Friday date"
    assert p["date"].max() <= END, "date after the sample end"
    r = p.loc[~p["flag_rate_gt1"], "rate_rx"].dropna()
    assert ((r >= 0) & (r <= 1)).all(), "rate_rx outside [0, 1] beyond the flagged weeks"
    q.append({"check": "assert_rate_rx", "item": "weeks_above_one_flagged",
              "value": int(p["flag_rate_gt1"].sum())})
    m = n.set_index("date")
    flagged = set(p.loc[p["flag_tensor_bad"], "date"])
    ok = m[~m.index.isin(flagged)]
    gap = (ok["sum_rx_intents"] / ok["intents"] - 1).abs().dropna()
    worst = gap.idxmax()
    q.append({"check": "assert_intents_sum", "date": worst, "item": "worst_abs_gap",
              "value": float(gap.max())})
    allw = (m["sum_rx_intents"] / m["intents"] - 1).abs()
    for d in sorted(flagged):
        q.append({"check": "assert_intents_sum", "date": d, "item": "flagged_week_abs_gap",
                  "value": float(allw.get(d, np.nan))})
    log.info("sum of receiver intents vs national endpoint 21: worst unflagged gap %.4f%% "
             "on %s", 100 * gap.max(), worst)
    assert gap.max() <= 0.02, f"receiver intents miss the national series by {gap.max():.3%}"


# --------------------------------------------------------------------------- C2 checks
def quality(p: pd.DataFrame, n: pd.DataFrame, q: list) -> None:
    m = n.set_index("date")
    # 1 stock validation
    for src in ("k52_org", "k52_nat"):
        r = (m[f"sum_rx_{src}"] / m["active_client"]).dropna()
        for d, v in r.items():
            q.append({"check": f"1_stock_ratio_{src}", "date": d, "value": float(v)})
    # 2 flow validation
    d_act = m["active_client"].diff()
    below = m.index[(m["new_nat"] < d_act)]
    for d in below:
        q.append({"check": "2_flow_new_below_dactive", "date": d,
                  "value": float(m.loc[d, "new_nat"] - d_act[d])})
    # 3 endpoints 22 and 80
    code = lambda a, b: np.where((a > 0) & (b > 0), 3, np.where(a > 0, 1,  # noqa: E731
                                                                np.where(b > 0, 2, 0)))
    mm = m[~m["flag_national_endpoint_missing"].astype(bool)]   # NaN weeks are not "neither"
    for d, v in zip(mm.index, code(mm["poll_22"], mm["poll_80"])):
        q.append({"check": "3_poll_national_code", "date": d, "value": int(v)})
    pc = p[~p["flag_no_tensor"]]
    both = pc[(pc["poll_22"] > 0) & (pc["poll_80"] > 0)]
    q.append({"check": "3_poll_rx_weeks", "item": "both_positive", "value": len(both)})
    q.append({"check": "3_poll_rx_weeks", "item": "only_22",
              "value": int(((pc["poll_22"] > 0) & (pc["poll_80"] == 0)).sum())})
    q.append({"check": "3_poll_rx_weeks", "item": "only_80",
              "value": int(((pc["poll_80"] > 0) & (pc["poll_22"] == 0)).sum())})
    q.append({"check": "3_poll_rx_weeks", "item": "neither",
              "value": int(((pc["poll_80"] == 0) & (pc["poll_22"] == 0)).sum())})
    # 4 jumps in the stock
    # the brief's six weeks are the six largest RISES (signed, not absolute: the absolute
    # ranking would bring in the fall of 2023-12-15 and drop 2023-01-27)
    dl = np.log(m["active_client"]).diff().sort_values(ascending=False)
    for d, v in dl.head(6).items():
        q.append({"check": "4_jump_top6", "date": d, "value": float(v)})
    assert set(dl.head(6).index) == set(JUMPS), f"top-6 rises {list(dl.head(6).index)}"
    q.append({"check": "4_jump_largest_fall", "date": dl.idxmin(), "value": float(dl.min())})
    pp = p.sort_values(["org_id", "date"]).copy()
    for c in ("intents", "calls_data"):
        pp[f"pch_{c}"] = pp.groupby("org_id")[c].pct_change(fill_method=None)
    for d in JUMPS:
        x = pp[pp["date"] == d]
        for c in ("intents", "calls_data"):
            mv = x[x[f"pch_{c}"].abs() > 0.25]
            for o, v in zip(mv["org_id"], mv[f"pch_{c}"]):
                q.append({"check": "4_jump_movers", "date": d, "org_id": o,
                          "item": f"pct_change_{c}", "value": float(v)})
        ent = p.drop_duplicates("org_id")
        lag = (pd.to_datetime(d) - pd.to_datetime(ent["entry_week"])).dt.days // 7
        for o, v in zip(ent["org_id"], lag):
            if 0 <= v <= 4:
                q.append({"check": "4_jump_entrants", "date": d, "org_id": o,
                          "item": "weeks_since_entry", "value": int(v)})
    # 5 coverage
    for o, g in p.groupby("org_id"):
        q.append({"check": "5_rate_missing_weeks", "org_id": o,
                  "value": int(g["flag_rate_missing"].sum())})
        q.append({"check": "5_intents0_calls_pos_weeks", "org_id": o,
                  "value": int(((g["intents"] == 0) & (g["calls_data"] > 0)).sum())})
    # 6 calls per implied active consent
    c6 = p[p["k52_org"] > 0].assign(half=lambda x: _half(x["date"]),
                                    cpk=lambda x: x["calls_data"] / x["k52_org"])
    for (o, h), g in c6.groupby(["org_id", "half"]):
        q.append({"check": "6_calls_per_k52_org", "org_id": o, "item": h,
                  "value": float(g["cpk"].mean())})
    by_rx = c6.groupby(["bloc", "org_id"])["cpk"].median().groupby("bloc").median()
    for b, v in by_rx.items():
        q.append({"check": "6_calls_per_k52_org_bloc_median", "item": b, "value": float(v)})
    c6x = c6[c6["flag_no_creation_rx"] == 0]                       # A3: without them
    by_rx = c6x.groupby(["bloc", "org_id"])["cpk"].median().groupby("bloc").median()
    for b, v in by_rx.items():
        q.append({"check": "6_calls_per_k52_org_bloc_median_excl_no_creation", "item": b,
                  "value": float(v)})


def main() -> None:
    _setup_logging()
    assert net_asof.NET_ASOF == END, (f"run with NET_ASOF={END} (this exercise only); "
                                      f"got {net_asof.NET_ASOF}")
    q: list[dict] = []
    p = build_rx(q)
    n = build_national(p)
    probe(n, q)
    asserts(p, n, q)
    quality(p, n, q)
    cols = ["org_id", "org_name", "date", "intents", "poll_consent", "poll_22", "poll_80",
            "poll_resources", "renew", "extensions", "calls_data"] + \
        [f"calls_{c.replace('-', '_')}" for c in CATS] + \
        ["calls_uncat", "calls_total_org", "ep_sum", "ep_cov", "succ_share", "calls_data_adj",
         "rate_rx", "rate_rx_nat", "new_org", "new_nat", "k52_org", "k52_org_nmiss",
         "k52_nat", "k52_nat_nmiss", "kcum_org", "kcum_org_nmiss", "entry_week",
         "age_weeks", "entry_censored", "share_zero_intent",
         "flag_no_creation_rx", "bloc", "seg_type", "tcb", "flag_tensor_bad", "flag_rate_missing",
         "flag_first8", "flag_no_tensor", "flag_rate_gt1", "in_paper_sample"]
    atomic_write_outputs(p[cols], PROC, "net_consent_rx_week", ["org_id", "date"], log)
    atomic_write_outputs(n, PROC, "net_consent_national_week", ["date"], log)
    qd = pd.DataFrame(q).reindex(columns=["check", "date", "org_id", "item", "value"])
    atomic_write_outputs(qd, PROC, "net_consent_quality", ["check", "date", "org_id", "item"],
                         log)
    log.info("net_consent_rx_week: %d rows, %d receivers, %s to %s", len(p),
             p["org_id"].nunique(), p["date"].min(), p["date"].max())


if __name__ == "__main__":
    main()
