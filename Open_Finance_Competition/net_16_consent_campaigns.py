"""net_16_consent_campaigns.py — campaign detection in new consents (T6, exploratory).

Author: Pedro Feijo de Moraes

Handoff 2026-12-01, T6 (Pedro). The rules order a consent before its own calls, but calls
under consents a receiver already holds have no legal order relative to the week's new
consents, so a campaign can move both in the same week. Expected consents are modeled and
sustained departures from them are treated as campaigns.

1. Expected consents, receivers with their own intents (flag_no_creation_rx == 0): ell[t]
   (log implied new consents, 0 in zero weeks) on d[t] = 1{c == 0}, ell and d at lags 1 to
   13, receiver and week effects. The surprise s[t] is the residual.
2. Episodes: a run of at least 3 consecutive weeks with s[t] above one within-receiver
   standard deviation of s. Receiver, onset, length, mean surprise. Sensitivity grid: runs of
   2, 3, 4 weeks and thresholds of 0.5, 1, 1.5 standard deviations.
3. Tests (receiver and week effects, standard errors and restricted wild cluster bootstrap by
   receiver, the 20-receiver rule):
   (a) Z1 with s[t] as the shock in place of ell[t];
   (b) Z1 plus ell[t] x 1{week inside an episode} (and the indicator itself);
   (c) event study of log data calls around episode onsets, h = -8..12 (h = -1 omitted),
       event-time counts so that overlapping windows add.
4. Outputs (paths.PROCESSED): net_consent_campaigns (episodes, long, baseline rule),
   net_consent_campaigns_tests (long), net_consent_campaigns_grid (sensitivity). Figure
   figures/consent_campaigns_event.png (report only, not figures/paper/). No paper keys.

This finds bursts, not their causes, and the threshold is a choice.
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

import matplotlib                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from scipy import stats                               # noqa: E402

from utils import paths                               # noqa: E402
from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_10_consent_panel as cpanel                 # noqa: E402
import net_11_consent_response as lp                  # noqa: E402
import net_14_consent_paper as cp                     # noqa: E402

PROC = paths.PROCESSED
FIG = cp.FIG
HK = [0, 1, 4, 13, 26]
NLAG = 13
RUN, THR = 3, 1.0
ES = [h for h in range(-8, 13) if h != -1]
ENTRANTS = {"BANCO INTER", "RECARGAPAY"}
ENTRY_DATE = "2025-10-03"

log = logging.getLogger("net_16_consent_campaigns")


def _ols(d: pd.DataFrame, ycol: str, keep: list[str], params: list[str]) -> dict:
    groups = [pd.factorize(d[c])[0] for c in lp.FE]
    gc = pd.factorize(d["org_id"])[0]
    M = lp._demean_n(d[[ycol] + keep].to_numpy(float), groups)
    b, se = lp._ols_cluster(M[:, 0], M[:, 1:], gc)
    G = int(gc.max()) + 1
    out = {"n_obs": len(d), "n_rx": G}
    for prm in params:
        j = keep.index(prm)
        pc = pb = np.nan
        if G >= lp.MIN_RX and np.isfinite(se[j]) and se[j] > 0:
            pc = 2 * stats.t.sf(abs(b[j] / se[j]), G - 1)
            pb = lp.boot_p8(d, ycol, keep, prm, lp.FE, "org_id", lp.REPS, lp.SEED)
        out[prm] = {"b": b[j], "se": se[j], "p_cluster": pc, "p_boot": pb}
    return out


# --------------------------------------------------------------------------- 1. surprise
def surprise(p: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    q = p[p["flag_no_creation_rx"] == 0].copy()
    c = q["new_org"]
    q["_ell"] = np.where(c > 0, np.log(c.where(c > 0)), 0.0)
    q["_d"] = (c == 0).astype(float)
    q.loc[c.isna(), ["_ell", "_d"]] = np.nan
    d = q[["org_id", "date", "t", "_ell", "_d"]].copy()
    keep = ["_d"]
    for l in range(1, NLAG + 1):
        d[f"ell_l{l}"] = lp._sh(q, "_ell", -l)
        d[f"d_l{l}"] = lp._sh(q, "_d", -l)
        keep += [f"ell_l{l}", f"d_l{l}"]
    d = d.dropna(subset=["_ell"] + keep).reset_index(drop=True)
    groups = [pd.factorize(d[c])[0] for c in lp.FE]
    M = lp._demean_n(d[["_ell"] + keep].to_numpy(float), groups)
    b = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
    d["s"] = M[:, 0] - M[:, 1:] @ b
    yt = d["_ell"].to_numpy()
    r2_within = 1 - float(np.sum(d["s"] ** 2) / np.sum(M[:, 0] ** 2))
    r2_total = 1 - float(np.sum(d["s"] ** 2) / np.sum((yt - yt.mean()) ** 2))
    meta = {"n_obs": len(d), "n_rx": d["org_id"].nunique(), "r2_within": r2_within,
            "r2_total": r2_total}
    log.info("expected consents: %d receiver-weeks, %d receivers, R2 within %.3f, total %.3f",
             meta["n_obs"], meta["n_rx"], r2_within, r2_total)
    return d[["org_id", "date", "t", "s"]], meta


# --------------------------------------------------------------------------- 2. episodes
def episodes(s: pd.DataFrame, run: int, thr: float) -> pd.DataFrame:
    s = s.sort_values(["org_id", "t"]).copy()
    s["sd"] = s.groupby("org_id")["s"].transform(lambda v: v.std(ddof=0))
    s["hi"] = s["s"] > thr * s["sd"]
    # a new block starts at a high week whose predecessor is not a high week one week back
    prev_t = s.groupby("org_id")["t"].shift(1)
    prev_hi = s.groupby("org_id")["hi"].shift(1, fill_value=False)
    start = s["hi"] & ~((prev_t == s["t"] - 1) & prev_hi)
    s["blk"] = start.cumsum().where(s["hi"])
    e = (s.dropna(subset=["blk"]).groupby("blk")
         .agg(org_id=("org_id", "first"), onset=("date", "first"), onset_t=("t", "first"),
              length=("t", "size"), mean_surprise=("s", "mean"),
              mean_surprise_sd=("sd", "first")))
    e = e[e["length"] >= run].reset_index(drop=True)
    e["mean_surprise_in_sd"] = e["mean_surprise"] / e["mean_surprise_sd"]
    return e.drop(columns="mean_surprise_sd")


def near_jump(e: pd.DataFrame, weeks: int = 4) -> pd.Series:
    on = pd.to_datetime(e["onset"])
    jd = [pd.Timestamp(j) for j in cpanel.JUMPS]
    gap = np.min(np.abs(np.subtract.outer(on.values, np.array(jd, dtype="datetime64[ns]"))
                        .astype("timedelta64[D]").astype(int)), axis=1) / 7
    return pd.Series(gap <= weeks, index=e.index)


# --------------------------------------------------------------------------- 3. tests
def tests(p: pd.DataFrame, s: pd.DataFrame, e: pd.DataFrame) -> list[dict]:
    rows = []
    s_idx = s.set_index(["org_id", "date"])["s"]
    # episode weeks
    inside = set()
    tmap = p.set_index(["org_id", "t"])["date"]
    for r in e.itertuples(index=False):
        for k in range(r.length):
            dt = tmap.get((r.org_id, r.onset_t + k))
            if dt is not None:
                inside.add((r.org_id, dt))
    for h in HK:
        d = cp._z_frame(p, "Z1", h).replace([np.inf, -np.inf], np.nan)
        keep = ["shock"] + [c for c in d.columns
                            if c not in ("org_id", "date", "bloc", "lhs", "shock")]
        # (a) the surprise as the shock, on receivers with their own intents
        da = d.copy()
        da["shock"] = s_idx.reindex(pd.MultiIndex.from_frame(da[["org_id", "date"]])).values
        da = da.dropna(subset=["lhs"] + keep).reset_index(drop=True)
        r = _ols(da, "lhs", keep, ["shock"])
        rows.append({"test": "a: surprise as shock", "term": "s", "h": h, **r["shock"],
                     "n_obs": r["n_obs"], "n_rx": r["n_rx"]})
        # (b) ell x inside an episode
        db = d.dropna(subset=["lhs"] + keep).reset_index(drop=True)
        db = db[db["org_id"].isin(s["org_id"].unique())].reset_index(drop=True)
        ins = np.array([(o, t) in inside for o, t in zip(db["org_id"], db["date"])], float)
        db["camp"] = ins
        db["shock_camp"] = db["shock"] * ins
        r = _ols(db, "lhs", keep + ["camp", "shock_camp"], ["shock_camp", "shock"])
        rows.append({"test": "b: ell x episode", "term": "ell x episode", "h": h,
                     **r["shock_camp"], "n_obs": r["n_obs"], "n_rx": r["n_rx"]})
        rows.append({"test": "b: ell x episode", "term": "ell (outside episodes)", "h": h,
                     **r["shock"], "n_obs": r["n_obs"], "n_rx": r["n_rx"]})
        log.info("h=%d (a) s %+.3f p_boot %.3f | (b) ell x episode %+.3f p_boot %.3f",
                 h, rows[-3]["b"], rows[-3]["p_boot"], rows[-2]["b"], rows[-2]["p_boot"])
    # (c) event study of log data calls around onsets
    q = p[p["org_id"].isin(s["org_id"].unique())].copy()
    q = q[q["calls_data"] > 0]
    q["ly"] = np.log(q["calls_data"])
    for k in ES:
        q[f"ev_{k}"] = 0.0
    on = e.groupby("org_id")["onset_t"].apply(list).to_dict()
    tt, oo = q["t"].to_numpy(), q["org_id"].to_numpy()
    for k in ES:
        col = np.zeros(len(q))
        for i, (o, t) in enumerate(zip(oo, tt)):
            col[i] = sum(1 for t0 in on.get(o, ()) if t - t0 == k)
        q[f"ev_{k}"] = col
    keep = [f"ev_{k}" for k in ES]
    q = q.reset_index(drop=True)
    r = _ols(q, "ly", keep, keep)
    for k in ES:
        rows.append({"test": "c: event study", "term": "log data calls", "h": k,
                     **r[f"ev_{k}"], "n_obs": r["n_obs"], "n_rx": r["n_rx"]})
    log.info("event study: %d receiver-weeks, %d receivers, %d onsets", r["n_obs"], r["n_rx"],
             len(e))
    return rows


def draw(t: pd.DataFrame, n_ep: int) -> None:
    c = t[t["test"] == "c: event study"].sort_values("h")
    hs = list(c["h"]) + [-1]
    b = list(c["b"]) + [0.0]
    se = list(c["se"]) + [0.0]
    o = np.argsort(hs)
    hs, b, se = np.array(hs)[o], np.array(b)[o], np.array(se)[o]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axvline(-0.5, color="0.6", lw=0.8, ls=":")
    ax.fill_between(hs, b - 1.96 * se, b + 1.96 * se, color="#0072B2", alpha=0.2, lw=0)
    ax.plot(hs, b, color="#0072B2", marker="o", ms=3)
    ax.set_xlabel("Weeks from episode onset")
    ax.set_ylabel("Log data calls, relative to week -1")
    ax.set_title(f"Data calls around consent campaigns ({n_ep} episodes)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "consent_campaigns_event.png", dpi=200)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    p = cp.panel()
    s, meta = surprise(p)
    names = pd.read_parquet(PROC / "net_node_attrs.parquet").set_index("org_id")["organisation"]
    grid = []
    for run in (2, 3, 4):
        for thr in (0.5, 1.0, 1.5):
            e = episodes(s, run, thr)
            grid.append({"run_weeks": run, "threshold_sd": thr, "episodes": len(e),
                         "receivers": e["org_id"].nunique(),
                         "near_jump": int(near_jump(e).sum()) if len(e) else 0})
    grid = pd.DataFrame(grid)
    log.info("sensitivity grid:\n%s", grid.to_string(index=False))
    e = episodes(s, RUN, THR)
    e["organisation"] = e["org_id"].map(names)
    e["near_jump_4w"] = near_jump(e).astype(int)
    e["run_weeks"], e["threshold_sd"] = RUN, THR
    e["r2_within"], e["r2_total"] = meta["r2_within"], meta["r2_total"]
    ent = e[e["organisation"].isin(ENTRANTS)].copy()
    ent["weeks_from_entry"] = (pd.to_datetime(ent["onset"])
                               - pd.Timestamp(ENTRY_DATE)).dt.days // 7
    log.info("baseline: %d episodes on %d receivers, %d within 4 weeks of a jump week",
             len(e), e["org_id"].nunique(), int(e["near_jump_4w"].sum()))
    ids = names[names.isin(ENTRANTS)]
    for o, nm in ids.items():
        first = s.loc[s["org_id"] == o, "date"].min()
        x = ent[ent["org_id"] == o]
        log.info("%s: first week with a surprise %s; episodes %s", nm, first,
                 x[["onset", "length", "weeks_from_entry"]].to_dict("records"))
    t = pd.DataFrame(tests(p, s, e))
    draw(t, len(e))
    e["onset"] = e["onset"].astype(str)
    atomic_write_outputs(e, PROC, "net_consent_campaigns", sort_cols=["org_id", "onset"],
                         log=log)
    atomic_write_outputs(t, PROC, "net_consent_campaigns_tests", sort_cols=["test", "term", "h"],
                         log=log)
    atomic_write_outputs(grid, PROC, "net_consent_campaigns_grid",
                         sort_cols=["run_weeks", "threshold_sd"], log=log)


if __name__ == "__main__":
    main()
