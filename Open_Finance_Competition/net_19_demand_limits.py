"""net_19_demand_limits.py — do the regulatory limits bind? (D3, exploratory)

Author: Pedro Feijo de Moraes

Handoff 2026-12-05 (demand for information), D3. Exploratory; nothing enters the paper
until Pedro decides.

Data. Pair-week data calls from net_17_demand_mix.pair_week (processed/of_pair_api_week,
transactional data, paper sample to 2026-06-26, self pairs out; raw calls, failed calls
included; y_data = the 13 families other than consent management, y_accounts = the
accounts family, which holds endpoints 39 and 42 of the 420 rule). A pair-week with no
row has zero calls. D3c reads net_consent_national_week, net_consent_rx_week,
of_org_endpoint_week and of_endpoint_week (cut in memory to the paper sample).

D3a. Traffic limit by origin, in force 2025-09-01 (IN BCB 615/2025).
    Sample: pairs with positive calls in each of March, April and May 2025 (a week
        belongs to the month of its date; a month is active when its calls sum to more
        than zero). Size bin from mean weekly calls over the 13 weeks dated March to May
        2025, weeks without a row counted as zero: bin 1 below 1 million (reference),
        bin 2 from 1 to below 10 million, bin 3 from 10 to below 50 million, bin 4 from
        50 million. The bins are fixed in advance (handoff).
    Event time: week 0 is the first week dated on or after 2025-09-01 (2025-09-05).
        Window: weeks -24 to +35. Blocks of four weeks, block k = floor(week / 4), k from
        -6 to 8; block -1 (weeks -4 to -1, dated 2025-08-08 to 2025-08-29) is the
        reference.
    Specification:
        log y_ijt = mu_ij + gamma_jt + sum_k sum_s beta_ks 1{t in k} 1{ij in s} + e,
        k the 14 non-reference blocks, s the bins 2 to 4 (42 coefficients). gamma_jt
        (receiver by week) absorbs the receiver's consents; identification is within
        receiver, between its large and its small links. Robustness: plus transmitter by
        week effects. Both are repeated for the accounts family alone, with pairs and
        bins defined on y_accounts in the same way.
    Pair-weeks of the window with zero or no calls cannot enter the log. They are
        counted by bin (no row, and row with zero calls), never imputed.
    Post means: the mean of beta_ks over the post blocks to 12, 24 and 36 weeks (3, 6
        and 9 blocks), by bin. The regressors are reparametrized so that the mean is one
        coefficient (the first block's column becomes the sum of the columns, the others
        become differences from the first), and that coefficient is bootstrapped.
    Placebo: the pre-period coefficients (blocks -6 to -2); the smallest p is reported.
    Caveat kept in the output: the bins are measured in March to May 2025, which
        overlaps blocks -6, -5 and -4 (weeks dated to 2025-05-30). Mean reversion can
        show in those blocks.

    Inference: restricted wild cluster bootstrap on receivers (Rademacher weights, null
    imposed, 999 draws, seed 42), the algorithm and the draws of net_7_gravity.boot_p8.
    Here it runs on cluster-level cross products (X_g'X_g, X_g'y), which is the same
    arithmetic; boot_p8 itself is run on two coefficients and must give the same p. The
    95 percent band is percentile-t from the same draws (b +/- q * se, q the 95th
    percentile of |t*|, as net_14_consent_paper.boot_band). q is taken as an order
    statistic (the 49th largest of the 999 |t*|) where net_14 interpolates, so that the
    band excludes zero exactly when p < 0.05 (asserted).
    That scheme regresses fit_r + w*u_r without re-projecting it on the absorbed effects,
    which is exact only when every absorbed effect lies within one cluster. It does in the
    main specification (pair and receiver-by-week effects, asserted). The transmitter-by-
    week effects of the robustness specification cross the receiver clusters, so its rows
    use net_boot (B1 of handoff 2026-12-05, Round 2, 2026-12-07): the same draws, with the
    bootstrap outcome re-projected on the absorbed effects, and the same order-statistic
    band. Until 2026-12-07 they used the fast scheme and carried a flag in their status.
    A specification with fewer than 20 receivers in the estimation sample (n_rx) is
    descriptive only (no p, no band): the handoff rule. Thin identification is
    flagged next to it, not used to drop anything: a receiver whose pairs all sit in one
    bin has regressors that are zero after the receiver-by-week effects and adds nothing
    to the score. n_rx_mixed counts the receivers that do add to it: on a coefficient
    row, those with a pair in that bin and a pair in another bin; on the pre_p_boot_min
    row, those with pairs in two or more bins. When n_rx_mixed is below 20 the status
    says so, and the p-value rests on that many effective clusters.

D3b. Operational limit, 2025-07-01. Blocked: the frequency class by endpoint is not in
    the files. One status row, nothing is run, no class is assigned.

D3c. Calls per consent against the reimbursement floor (descriptive).
    National: monthly data calls per active consent, calls_data * 52/12 / active_client
        by week, paper sample; mean of the weekly ratio over the first 26 and the last 26
        weeks; share of the paper-sample weeks above 120.
    By bloc: calls_data * 52/12 / k52_org, receivers with flag_no_creation_rx == 0, last
        26 weeks; mean over the receiver's weeks, then the median across the receivers of
        the bloc. Weeks with a zero or missing implied stock have no ratio; they are
        counted and left out of the receiver's mean. The level of the implied stock is
        unreliable.
    By endpoint: monthly calls to endpoint 39 (balances) and to endpoint 42 (limits) per
        active consent, last 26 weeks, against 420. The series is of_org_endpoint_week
        summed over receivers (role client), checked against of_endpoint_week.
    The floor is per customer and participant and for transaction data; the series are
    per consent and for all data endpoints. The comparison is rough (stored in the note);
    the endpoint rows carry their own note (the 420 limit, one endpoint).
    Endpoint 160 (accounts) is live from 2026-06-12 but not in the dashboard's endpoint
    catalog, so calls_data misses it in the last three weeks of the paper sample. Its
    volume (organisation totals minus the endpoint tensor, equal to the national file's
    sum_rx_calls_uncat: asserted) is measured, put in the national rows' note and in an
    information row with it added; the main value is not changed.

Checks: the 182 weeks are consecutive Fridays and week 0 is 2025-09-05; the window has 60
weeks and the design 42 coefficients of full rank; the fixed effects are absorbed (group
means of the demeaned data below 1e-8); pyfixest reproduces the coefficients; each post
mean equals the mean of the block coefficients; boot_p8 reproduces the fast bootstrap p;
every band excludes zero exactly when p < 0.05; the main specification's effects are
nested in the receiver clusters; the endpoint series by organisation sum to the national
ones; the endpoint-160 gap is zero before 2026-06-12 and equals the national file's
sum_rx_calls_uncat.

Outputs (paths.PROCESSED): net_demand_limits (long: part, outcome, spec, term, size_bin,
block, week_from, week_to, period, overlaps_bin_window, b, se, p_boot, lo, hi, q_star,
n_obs, n_pairs, n_rx, n_rx_mixed, n_tx, n_zero, descriptive_only, status, note),
net_demand_limits_keys (key, value, kind, source; the traffic keys are the data-calls
specification with receiver-by-week effects); figures/demand_limits_traffic.png (report
figure, not figures/paper/). No paper table.

    python Open_Finance_Competition/net_19_demand_limits.py [--boot-reps 999]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["NET_ASOF"] = "2026-06-26"                 # the paper sample (as net_17)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Open_Finance_Debt"))
sys.path.insert(0, str(HERE))

import matplotlib                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_asof                                       # noqa: E402
import net_7_gravity as grav                          # noqa: E402
import net_boot                                       # noqa: E402  (B1, 2026-12-07)
import net_17_demand_mix as d17                       # noqa: E402
from net_17_demand_mix import FIG, MIN_RX, PROC, REPS, SEED, TD  # noqa: E402
from net_6_outcomes import OKABE                      # noqa: E402

NAME = "net_19_demand_limits"
SOURCE = "net_19_demand_limits (paper sample, to 2026-06-26; exploratory D3)"
EVENT = "2025-09-01"                                  # traffic limit in force
WEEK0 = "2025-09-05"                                  # first week dated on or after EVENT
E_MIN, E_MAX, BLOCK = -24, 35, 4
REF_BLOCK = -1                                        # weeks -4 to -1, ends in August
BIN_FROM, BIN_TO = "2025-03-01", "2025-05-31"
BIN_MONTHS = ("2025-03", "2025-04", "2025-05")
BIN_EDGES = [0.0, 1e6, 1e7, 5e7, np.inf]
BIN_LABEL = {1: "Below 1 million", 2: "1 to 10 million", 3: "10 to 50 million",
             4: "Above 50 million"}
HORIZONS = (12, 24, 36)
FLOOR, LIMIT_420, LAST = 120.0, 420.0, 26
EP = {39: "balances", 42: "limits"}
OUTCOMES = {"data": ("y_data", "Data calls"),
            "accounts": ("y_accounts", "Accounts family")}
SPECS = {"rx_week": ("pair", "rxw"), "rx_week_tx_week": ("pair", "rxw", "txw")}
NOTE_BINS = ("size bins are measured in March to May 2025, which overlaps blocks -6, -5 "
             "and -4: mean reversion can show there")
NOTE_NULL = ("a null does not show that demand is unconstrained: a transmitter may allow "
             "more than the minimum, and refused calls are not in the public data")
NOTE_FLOOR = ("the floor is per customer and participant and for transaction data; the "
              "series are per consent and for all data endpoints: the comparison is rough")
NOTE_420 = ("the limit of 420 a month is per endpoint, customer and receiver and counts only "
            "2XX calls, not pagination; the series is all calls to that one endpoint, failed "
            "calls included, summed over receivers, per active consent: the comparison is "
            "rough")
NOTE_K52 = "the level of the implied 52-week stock is unreliable"
EP160, EP160_FROM = 160, "2026-06-12"                 # uncatalogued accounts endpoint, live from
COLS = ["row", "part", "outcome", "spec", "term", "size_bin", "block", "week_from",
        "week_to", "period", "overlaps_bin_window", "b", "se", "p_boot", "lo", "hi",
        "q_star", "n_obs", "n_pairs", "n_rx", "n_rx_mixed", "n_tx", "n_zero",
        "descriptive_only", "status", "note"]

log = d17.setup_logging(NAME)


# --------------------------------------------------------------------------- D3a sample
def event_weeks(pw: pd.DataFrame) -> pd.DataFrame:
    """date -> event week e (0 at WEEK0) and block, for the weeks of the window."""
    dates = pd.Series(sorted(pw["date"].unique()), name="date")
    gaps = pd.to_datetime(dates).diff().dropna().dt.days
    assert (gaps == 7).all(), "the weeks of the pair panel are not consecutive"
    assert dates[dates >= EVENT].iloc[0] == WEEK0, "week 0 is not 2025-09-05"
    cal = pd.DataFrame({"date": dates, "e": np.arange(len(dates))
                        - int(dates[dates == WEEK0].index[0])})
    cal = cal[cal["e"].between(E_MIN, E_MAX)].reset_index(drop=True)
    cal["block"] = np.floor_divide(cal["e"], BLOCK)
    assert len(cal) == E_MAX - E_MIN + 1 == 60, "the window is not complete"
    ref = cal.loc[cal["block"] == REF_BLOCK, "date"]
    assert (ref.min(), ref.max()) == ("2025-08-08", "2025-08-29"), "reference block moved"
    return cal


def build_sample(pw: pd.DataFrame, ycol: str, cal: pd.DataFrame) -> tuple[pd.DataFrame,
                                                                          pd.DataFrame, dict]:
    """Active pairs with their size bin, and the estimation frame (positive weeks).

    Returns (est, bins, info): est has one row per pair-week of the window with positive
    calls; bins one row per size bin with the counts; info the exclusions."""
    pw = pw.assign(pair=pw["transmitter_id"] + "|" + pw["receiver_id"])
    m = pw[pw["date"].between(BIN_FROM, BIN_TO)]
    n_bin_weeks = m["date"].nunique()
    assert n_bin_weeks == 13, "March to May 2025 does not hold 13 weeks"
    by_month = (m.assign(month=m["date"].str[:7]).groupby(["pair", "month"])[ycol].sum()
                .unstack("month", fill_value=0).reindex(columns=list(BIN_MONTHS),
                                                        fill_value=0))
    active = by_month[(by_month > 0).all(axis=1)].index
    mean_w = m.groupby("pair")[ycol].sum().reindex(active) / n_bin_weeks
    sbin = pd.Series(np.digitize(mean_w.to_numpy(float), BIN_EDGES[1:-1]) + 1, index=active)
    in_win = pw[pw["date"].isin(cal["date"]) & (pw[ycol] > 0)]
    info = {"pairs_positive_in_window": int(in_win["pair"].nunique()),
            "pairs_active": int(len(active)),
            "pairs_not_active_mar_may": int(in_win.loc[~in_win["pair"].isin(active),
                                                       "pair"].nunique())}
    ids = pw.drop_duplicates("pair").set_index("pair")[["transmitter_id", "receiver_id"]]
    grid = (pd.MultiIndex.from_product([active, cal["date"]], names=["pair", "date"])
            .to_frame(index=False).merge(cal, on="date", validate="many_to_one"))
    grid = grid.merge(pw[["pair", "date", ycol]], on=["pair", "date"], how="left",
                      validate="one_to_one")
    grid["size_bin"] = grid["pair"].map(sbin).astype(int)
    grid["transmitter_id"] = grid["pair"].map(ids["transmitter_id"])
    grid["receiver_id"] = grid["pair"].map(ids["receiver_id"])
    grid["no_row"] = grid[ycol].isna()
    grid["zero_row"] = grid[ycol].eq(0)
    est = grid[grid[ycol] > 0].copy()
    est["ly"] = np.log(est[ycol].astype(float))
    est["rxw"] = est["receiver_id"] + "|" + est["date"]
    est["txw"] = est["transmitter_id"] + "|" + est["date"]
    g = grid.groupby("size_bin")
    bins = pd.DataFrame({
        "n_pairs": g["pair"].nunique(), "n_rx": g["receiver_id"].nunique(),
        "n_tx": g["transmitter_id"].nunique(), "n_grid": g.size(),
        "n_no_row": g["no_row"].sum(), "n_zero_row": g["zero_row"].sum(),
        "n_obs": est.groupby("size_bin").size(),
        "mean_weekly_calls": mean_w.groupby(sbin).mean(),
    }).reindex(range(1, 5)).fillna(0).rename_axis("size_bin").reset_index()
    assert int(bins["n_grid"].sum()) == len(active) * len(cal)
    assert int((bins["n_no_row"] + bins["n_zero_row"] + bins["n_obs"]).sum()) == len(grid)
    return est.reset_index(drop=True), bins, info


def add_design(est: pd.DataFrame) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Block-by-bin indicators (42 columns) and their description."""
    est = est.copy()
    terms = []
    for s in (2, 3, 4):
        for k in sorted(set(est["block"]) | set(range(E_MIN // BLOCK, E_MAX // BLOCK + 1))):
            if k == REF_BLOCK:
                continue
            name = f"b{s}_k{k:+d}"
            est[name] = ((est["block"] == k) & (est["size_bin"] == s)).astype(float)
            terms.append({"col": name, "size_bin": s, "block": k,
                          "week_from": k * BLOCK, "week_to": k * BLOCK + BLOCK - 1,
                          "period": "pre" if k < 0 else "post"})
    terms = pd.DataFrame(terms)
    assert len(terms) == 42, "the design does not have 42 coefficients"
    return est, list(terms["col"]), terms


# --------------------------------------------------------------------------- estimation
def demean(est: pd.DataFrame, cols: list[str], fe: tuple[str, ...]) -> tuple:
    """FWL: absorb the fixed effects from log calls and the regressors (grav._prep8)."""
    y, X, gc = grav._prep8(est, "ly", cols, fe, "receiver_id")
    for c in fe:
        g = pd.factorize(est[c])[0]
        cnt = np.bincount(g)
        worst = max(float(np.max(np.abs(np.bincount(g, weights=v) / cnt)))
                    for v in [y] + [X[:, j] for j in range(X.shape[1])])
        assert worst < 1e-8, f"fixed effect {c} is not absorbed (max group mean {worst:.1e})"
    return y, X, gc


def cluster_products(y: np.ndarray, X: np.ndarray, gc: np.ndarray) -> tuple:
    """X_g'X_g (G, K, K) and X_g'y (G, K) by cluster."""
    G, K = int(gc.max()) + 1, X.shape[1]
    order = np.argsort(gc, kind="stable")
    cuts = np.searchsorted(gc[order], np.arange(G + 1))
    C, Xy = np.zeros((G, K, K)), np.zeros((G, K))
    for g in range(G):
        idx = order[cuts[g]:cuts[g + 1]]
        C[g] = X[idx].T @ X[idx]
        Xy[g] = X[idx].T @ y[idx]
    return C, Xy


def reparam(M: np.ndarray, idx: list[int]) -> np.ndarray:
    """Columns idx of M rewritten so that the coefficient on idx[0] is the mean of the
    original coefficients on idx: first column = their sum, the others = differences from
    the first."""
    out = M.copy()
    out[:, idx[0]] = M[:, idx].sum(axis=1)
    for j in idx[1:]:
        out[:, j] = M[:, j] - M[:, idx[0]]
    return out


def boot_fast(C: np.ndarray, Xy: np.ndarray, k: int, reps: int, seed: int) -> dict:
    """Restricted wild cluster bootstrap for coefficient k from cluster cross products.

    Same algorithm and same draws as net_7_gravity.boot_p8 (Rademacher, null imposed,
    cluster-robust t with the G/(G-1) factor); returns the p and the percentile-t
    multiplier q (95th percentile of |t*|, as an order statistic)."""
    G, K = Xy.shape
    XtX, Xty = C.sum(axis=0), Xy.sum(axis=0)
    inv = np.linalg.pinv(XtX)
    adj = G / max(G - 1, 1)

    def tstat(xy_g: np.ndarray, b: np.ndarray) -> np.ndarray:
        S = xy_g - np.einsum("gkl,...l->...gk", C, b)
        v = S @ inv[k]
        return np.sqrt(np.maximum((v ** 2).sum(axis=-1) * adj, 0.0))

    b = inv @ Xty
    se = float(tstat(Xy, b))
    if not np.isfinite(se) or se <= 0:
        return {"b": b[k], "se": se, "p_boot": np.nan, "q_star": np.nan}
    t_obs = b[k] / se
    rest = [j for j in range(K) if j != k]
    br = np.linalg.pinv(XtX[np.ix_(rest, rest)]) @ Xty[rest]
    A = C[:, :, rest] @ br                               # X_g' fitted (restricted)
    B = Xy - A                                           # X_g' residual (restricted)
    rng = np.random.default_rng(seed)
    W = np.stack([rng.choice(np.array([-1.0, 1.0]), size=G) for _ in range(reps)])
    xy_star = A[None, :, :] + W[:, :, None] * B[None, :, :]        # (reps, G, K)
    b_star = xy_star.sum(axis=1) @ inv.T
    se_star = tstat(xy_star, b_star)
    ok = (se_star > 0) & np.isfinite(se_star)
    t_star = np.where(ok, b_star[:, k] / np.where(ok, se_star, 1.0), np.nan)
    hits = int(np.nansum(np.abs(t_star) >= abs(t_obs) - 1e-12))
    # q as an order statistic: p < 0.05 means at most m - 2 draws reach |t|, m = 0.05 *
    # (reps + 1), so the band must exclude zero exactly when |t| is above the (m - 1)-th
    # largest |t*| (the 49th of 999). An interpolated quantile breaks this at the margin.
    m = int(np.ceil(0.05 * (reps + 1)))
    top = np.sort(np.abs(t_star[ok]))[::-1]
    q = float(top[m - 2]) if ok.all() and m >= 2 else np.nan
    return {"b": float(b[k]), "se": se, "p_boot": (hits + 1) / (reps + 1), "q_star": q}


def check_pyfixest(est: pd.DataFrame, cols: list[str], fe: tuple[str, ...],
                   b: np.ndarray, label: str) -> None:
    """pyfixest must give the same coefficients (the cross_library_check pattern)."""
    import pyfixest as pf
    d = est[["ly", "receiver_id"] + cols + list(fe)].rename(
        columns={c: c.replace("+", "p").replace("-", "m") for c in cols})
    safe = [c.replace("+", "p").replace("-", "m") for c in cols]
    fit = pf.feols(f"ly ~ {' + '.join(safe)} | {' + '.join(fe)}", data=d,
                   vcov={"CRV1": "receiver_id"})
    gap = float(np.max(np.abs(fit.coef().reindex(safe).to_numpy() - b)))
    assert gap < 1e-6, f"{label}: pyfixest coefficients differ by {gap:.2e}"
    log.info("check OK: %s pyfixest reproduces the 42 coefficients (max |diff| %.1e)",
             label, gap)


def event_study(est: pd.DataFrame, outcome: str, spec: str, reps: int,
                verify: bool) -> tuple[list[dict], dict]:
    """One specification: 42 event coefficients and 9 post means, with bootstrap."""
    fe = SPECS[spec]
    est, cols, terms = add_design(est)
    # The fast scheme (cluster cross products, bootstrap outcome not re-projected) is
    # exact only when every absorbed effect lies within one cluster. Otherwise the rows
    # use net_boot, which re-projects the bootstrap outcome on the absorbed effects.
    exact = all(int(est.groupby(c)["receiver_id"].nunique().max()) == 1 for c in fe)
    assert exact or spec != "rx_week", "the main specification must nest in the clusters"
    log.info("%s/%s: absorbed effects nested in the receiver clusters: %s", outcome, spec,
             "yes (fast bootstrap, exact)" if exact else
             "no (net_boot, bootstrap outcome re-projected)")
    y, X, gc = demean(est, cols, fe)
    assert np.linalg.matrix_rank(X) == len(cols), f"{outcome}/{spec}: design is rank deficient"
    b0, se0 = grav._ols_cluster(y, X, gc)
    check_pyfixest(est, cols, fe, b0, f"{outcome}/{spec}")
    C, Xy = cluster_products(y, X, gc)
    groups = net_boot.groups_of(est, fe)

    def boot(k: int, idx: list[int] | None = None) -> dict:
        """b, se, p and band multiplier of coefficient k, of the design with the columns
        idx reparametrized when idx is given (the post means)."""
        if exact:
            if idx is None:
                return boot_fast(C, Xy, k, reps, SEED)
            return boot_fast(_reparam_products(C, idx), reparam(Xy, idx), k, reps, SEED)
        Xk = X if idx is None else reparam(X, idx)
        bd = net_boot.band(net_boot.wcr_arrays(y, Xk, gc, k, groups, reps, SEED),
                           rule="order")
        return {"b": bd["est"], "se": bd["se"], "p_boot": bd["p_boot"],
                "q_star": bd["q_star"]}
    nb = est.groupby("receiver_id")["size_bin"].nunique()
    mixed = {s: int((nb[est.loc[est["size_bin"] == s, "receiver_id"].unique()] >= 2).sum())
             for s in (2, 3, 4)}
    meta = {"n_obs": len(est), "n_pairs": est["pair"].nunique(),
            "n_rx": est["receiver_id"].nunique(), "n_rx_mixed": int((nb >= 2).sum()),
            "n_tx": est["transmitter_id"].nunique()}
    assert meta["n_rx"] == int(gc.max()) + 1
    desc = meta["n_rx"] < MIN_RX
    base = {"part": "D3a", "outcome": outcome, "spec": spec, **meta,
            "descriptive_only": int(desc)}

    def status(n: int) -> str:
        return "ok" if n >= MIN_RX else (f"ok; thin: {n} receivers identify this "
                                         f"coefficient (fewer than {MIN_RX})")

    def finish(r: dict) -> dict:
        r["lo"], r["hi"] = r["b"] - r["q_star"] * r["se"], r["b"] + r["q_star"] * r["se"]
        if desc:
            r.update(p_boot=np.nan, lo=np.nan, hi=np.nan, q_star=np.nan)
        elif np.isfinite(r["q_star"]) and abs(abs(r["b"] / r["se"]) - r["q_star"]) > 1e-9:
            assert (r["lo"] > 0 or r["hi"] < 0) == (r["p_boot"] < 0.05 - 1e-12), \
                "a band and its bootstrap p disagree"
        return r

    rows = []
    for j, t in terms.iterrows():
        r = boot(j)
        assert abs(r["b"] - b0[j]) < 1e-8 and abs(r["se"] - se0[j]) < 1e-8 * max(1, se0[j]), \
            "the bootstrap does not reproduce grav._ols_cluster"
        over = t["period"] == "pre" and t["block"] <= -4
        rows.append(finish({**base, "n_rx_mixed": mixed[t["size_bin"]],
                            "status": status(mixed[t["size_bin"]]),
                            "term": "event", "size_bin": t["size_bin"],
                            "block": t["block"], "week_from": t["week_from"],
                            "week_to": t["week_to"], "period": t["period"],
                            "overlaps_bin_window": int(over), **r,
                            "note": NOTE_BINS if over else ""}))
    for s in (2, 3, 4):
        for h in HORIZONS:
            idx = list(terms.index[(terms["size_bin"] == s) & terms["block"].between(
                0, h // BLOCK - 1)])
            assert len(idx) == h // BLOCK
            r = boot(idx[0], idx)
            assert abs(r["b"] - b0[idx].mean()) < 1e-8, "post mean is not the block mean"
            rows.append(finish({**base, "n_rx_mixed": mixed[s], "status": status(mixed[s]),
                                "term": f"post{h}", "size_bin": s,
                                "week_from": 0, "week_to": h - 1, "period": "post",
                                "overlaps_bin_window": 0, **r, "note": NOTE_NULL}))
    if verify and not desc:
        _verify_boot_p8(est, cols, terms, fe, rows, reps)
    if not exact and not desc:
        _verify_net_boot(est, cols, terms, fe, rows, reps)
    pre = [r["p_boot"] for r in rows if r["term"] == "event" and r["period"] == "pre"
           and np.isfinite(r["p_boot"])]
    meta["pre_p_min"] = min(pre) if pre else np.nan
    meta["descriptive_only"] = int(desc)
    meta["status"] = ("ok" if meta["n_rx_mixed"] >= MIN_RX else
                      f"ok; thin: {meta['n_rx_mixed']} receivers have pairs in two or more "
                      f"bins (fewer than {MIN_RX})")
    log.info("%s/%s: %d pair-weeks, %d pairs, %d receivers (%d with two or more bins; "
             "identifying bins 2, 3, 4: %d, %d, %d), %d transmitters%s; smallest "
             "pre-period p %.3f", outcome, spec, meta["n_obs"], meta["n_pairs"],
             meta["n_rx"], meta["n_rx_mixed"], mixed[2], mixed[3], mixed[4], meta["n_tx"],
             " [descriptive only]" if desc else "", meta["pre_p_min"])
    for r in rows:
        if r["term"].startswith("post"):
            log.info("  %s bin %d: b %.3f, se %.3f, p %.3f, band [%.3f, %.3f]", r["term"],
                     r["size_bin"], r["b"], r["se"], r["p_boot"], r["lo"], r["hi"])
    ev = pd.DataFrame([r for r in rows if r["term"] == "event"])
    log.info("  event coefficients (b, then p):\n%s\n%s",
             ev.pivot(index="block", columns="size_bin", values="b").round(3).to_string(),
             ev.pivot(index="block", columns="size_bin", values="p_boot").round(3)
             .to_string())
    return rows, meta


def _reparam_products(C: np.ndarray, idx: list[int]) -> np.ndarray:
    """X_g'X_g after reparam of the columns idx of X: T' C_g T, applied on both sides."""
    half = np.stack([reparam(c, idx) for c in C])                  # columns
    return np.stack([reparam(h.T, idx).T for h in half])           # rows


def _verify_boot_p8(est: pd.DataFrame, cols: list[str], terms: pd.DataFrame,
                    fe: tuple[str, ...], rows: list[dict], reps: int) -> None:
    """net_7_gravity.boot_p8 on the observations must give the fast bootstrap's p: one
    event coefficient (bin 4, first post block) and one post mean (bin 4, 12 weeks).
    boot_p8 re-projects the bootstrap outcome (net_boot), which changes nothing here
    because the effects are nested in the clusters."""
    j = int(terms.index[(terms["size_bin"] == 4) & (terms["block"] == 0)][0])
    p_ref = grav.boot_p8(est, "ly", cols, cols[j], fe, "receiver_id", reps, SEED)
    p_new = next(r["p_boot"] for r in rows if r["term"] == "event"
                 and r["size_bin"] == 4 and r["block"] == 0)
    assert abs(p_ref - p_new) < 1e-12, f"boot_p8 {p_ref} against fast bootstrap {p_new}"
    idx = list(terms.index[(terms["size_bin"] == 4) & terms["block"].between(0, 2)])
    d = est.copy()
    d[cols] = reparam(est[cols].to_numpy(float), idx)
    p_ref2 = grav.boot_p8(d, "ly", cols, cols[idx[0]], fe, "receiver_id", reps, SEED)
    p_new2 = next(r["p_boot"] for r in rows if r["term"] == "post12" and r["size_bin"] == 4)
    assert abs(p_ref2 - p_new2) < 1e-12, f"boot_p8 {p_ref2} against fast bootstrap {p_new2}"
    log.info("check OK: net_7_gravity.boot_p8 reproduces the fast bootstrap p "
             "(event %.3f, post mean %.3f)", p_ref, p_ref2)


def _verify_net_boot(est: pd.DataFrame, cols: list[str], terms: pd.DataFrame,
                     fe: tuple[str, ...], rows: list[dict], reps: int) -> None:
    """Robustness rows (effects that cross the clusters): net_boot.boot_wcr on the
    observations, which demeans them itself, must give the p of the rows, which reuse
    the demeaned design: one event coefficient (bin 4, first post block) and one post
    mean (bin 4, 12 weeks)."""
    j = int(terms.index[(terms["size_bin"] == 4) & (terms["block"] == 0)][0])
    p_ref = net_boot.boot_wcr(est, "ly", cols, cols[j], fe, "receiver_id", reps, SEED)
    p_new = next(r["p_boot"] for r in rows if r["term"] == "event"
                 and r["size_bin"] == 4 and r["block"] == 0)
    assert abs(p_ref - p_new) < 1e-12, f"net_boot {p_ref} against the rows {p_new}"
    idx = list(terms.index[(terms["size_bin"] == 4) & terms["block"].between(0, 2)])
    d = est.copy()
    d[cols] = reparam(est[cols].to_numpy(float), idx)
    p_ref2 = net_boot.boot_wcr(d, "ly", cols, cols[idx[0]], fe, "receiver_id", reps, SEED)
    p_new2 = next(r["p_boot"] for r in rows if r["term"] == "post12" and r["size_bin"] == 4)
    assert abs(p_ref2 - p_new2) < 1e-12, f"net_boot {p_ref2} against the rows {p_new2}"
    log.info("check OK: net_boot.boot_wcr on the observations reproduces the robustness "
             "rows (event %.3f, post mean %.3f)", p_ref, p_ref2)


# --------------------------------------------------------------------------- D3c
def endpoint_series() -> pd.DataFrame:
    """National weekly calls to endpoints 39 and 42: of_org_endpoint_week summed over
    receivers (role client), checked against of_endpoint_week."""
    out = {}
    for name in ("of_org_endpoint_week", "of_endpoint_week"):
        d = pd.read_parquet(PROC / f"{name}.parquet")
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        d = d[d["date"] <= net_asof.NET_ASOF]              # of_endpoint_week: cut here
        if "resolution" in d.columns:
            assert (d["resolution"] == "week").all(), "a non-weekly row in the tensor"
        d = d[(d["phase"] == TD) & (d["role"] == "client") & d["endpoint_id"].isin(list(EP))]
        out[name] = d.groupby(["endpoint_id", "date"])["total"].sum()
    c = pd.concat([out["of_org_endpoint_week"].rename("org"),
                   out["of_endpoint_week"].rename("nat")], axis=1)
    assert c.notna().all().all(), "endpoint weeks differ between the two files"
    gap = float((c["org"] - c["nat"]).abs().max())
    log.info("check %s: endpoints 39 and 42, receivers summed against the national "
             "series, %d endpoint-weeks, max |gap| %.0f calls",
             "OK" if gap == 0 else "FAILED", len(c), gap)
    assert gap <= 1e-9 * float(c["nat"].sum()), "organisation series miss the national one"
    return c["org"].unstack("endpoint_id")


def endpoint160_calls(dates: pd.Series) -> pd.Series:
    """Weekly calls to endpoint 160 (accounts), which the dashboard's endpoint catalog does
    not list, so the endpoint tensors miss it: transactional-data client totals of
    of_org_week minus those of of_org_endpoint_week (the gap equals the endpoint's volume
    to the call, reply_L3_2026-11-22). Zero before the endpoint went live (asserted)."""
    tot = {}
    for name in ("of_org_week", "of_org_endpoint_week"):
        d = pd.read_parquet(PROC / f"{name}.parquet", columns=["date", "phase", "role", "total"])
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        d = d[(d["phase"] == TD) & (d["role"] == "client")]
        tot[name] = d.groupby("date")["total"].sum()
    gap = (tot["of_org_week"] - tot["of_org_endpoint_week"]).reindex(dates.to_numpy())
    assert gap.notna().all(), "a paper-sample week is missing from the organisation files"
    assert (gap >= 0).all(), "the endpoint tensor exceeds the organisation totals"
    assert (gap[gap.index < EP160_FROM] == 0).all(), "a gap before endpoint 160 went live"
    return gap.astype(float)


def floor_rows() -> tuple[list[dict], dict]:
    """D3c: calls per consent against the reimbursement floor (descriptive)."""
    rows, val = [], {}
    base = {"part": "D3c", "outcome": "data", "spec": "descriptive",
            "descriptive_only": 1, "status": "ok"}
    n = pd.read_parquet(PROC / "net_consent_national_week.parquet")
    n = n[n["in_paper_sample"] == 1].sort_values("date").reset_index(drop=True)
    assert len(n) == 182 and n["date"].max() == net_asof.NET_ASOF
    assert (n["active_client"] > 0).all() and n["calls_data"].notna().all()
    n["cpc"] = n["calls_data"] * 52 / 12 / n["active_client"]
    val["first26"] = float(n["cpc"].head(LAST).mean())
    val["last26"] = float(n["cpc"].tail(LAST).mean())
    val["share_above_120"] = float((n["cpc"] > FLOOR).mean())
    # calls_data misses endpoint 160 in its first weeks: measured and flagged, not added
    e160 = endpoint160_calls(n["date"]).to_numpy()
    assert np.array_equal(e160, n["sum_rx_calls_uncat"].fillna(0).to_numpy(float)), \
        "endpoint 160 gap differs from the national file's uncatalogued calls"
    pos = e160 > 0
    note = NOTE_FLOOR
    if pos.any():
        share = e160[pos] / (n["calls_data"].to_numpy(float)[pos] + e160[pos])
        val["last26_with_endpoint160"] = float(
            ((n["calls_data"] + e160) * 52 / 12 / n["active_client"]).tail(LAST).mean())
        note = (f"{NOTE_FLOOR}; calls_data leaves out endpoint {EP160} (accounts), live from "
                f"{EP160_FROM} but not in the dashboard's endpoint catalog: in the "
                f"{int(pos.sum())} weeks from {n['date'][pos].min()} to {n['date'][pos].max()} "
                f"it carries {100 * share.min():.1f} to {100 * share.max():.1f} percent of the "
                f"data calls, and with it the last-26-week mean is "
                f"{val['last26_with_endpoint160']:.1f}")
        log.info("D3c endpoint %d: %d weeks, %.1f to %.1f percent of data calls; last-26-week "
                 "mean %.2f with it, %.2f without", EP160, int(pos.sum()), 100 * share.min(),
                 100 * share.max(), val["last26_with_endpoint160"], val["last26"])
    for t, w in (("first26", LAST), ("last26", LAST), ("share_above_120", len(n))):
        rows.append({**base, "term": f"national.calls_per_consent_month.{t}",
                     "b": val[t], "n_obs": w, "note": note})
    if pos.any():
        rows.append({**base, "term": "national.calls_per_consent_month.last26_with_endpoint160",
                     "b": val["last26_with_endpoint160"], "n_obs": LAST, "note": note,
                     "status": "information: adds the calls to endpoint 160 (organisation "
                               "totals minus the endpoint tensor)"})
    log.info("D3c national: monthly data calls per active consent %.1f (first 26 weeks), "
             "%.1f (last 26); %.3f of %d weeks above %d", val["first26"], val["last26"],
             val["share_above_120"], len(n), FLOOR)

    ep = endpoint_series().reindex(n["date"])
    assert ep.notna().all().all(), "an endpoint week is missing in the paper sample"
    for e, lab in EP.items():
        s = ep[e].to_numpy(float) * 52 / 12 / n["active_client"].to_numpy(float)
        val[lab] = float(s[-LAST:].mean())
        rows.append({**base, "outcome": f"endpoint_{e}",
                     "term": f"national.{lab}_per_consent_month.last26", "b": val[lab],
                     "n_obs": LAST,
                     "note": NOTE_420})
        log.info("D3c endpoint %d (%s): %.1f monthly calls per active consent, last 26 "
                 "weeks (limit %d)", e, lab, val[lab], LIMIT_420)

    r = pd.read_parquet(PROC / "net_consent_rx_week.parquet")
    r = r[r["in_paper_sample"] == 1]
    last = sorted(r["date"].unique())[-LAST:]
    assert last == list(n["date"].tail(LAST)), "last 26 weeks differ between the panels"
    r = r[r["date"].isin(last)]
    n_flag = r.loc[r["flag_no_creation_rx"] != 0, "org_id"].nunique()
    r = r[r["flag_no_creation_rx"] == 0].copy()
    bad = ~(r["k52_org"] > 0) | r["calls_data"].isna()
    r["cpc"] = np.where(bad, np.nan, r["calls_data"] * 52 / 12 / r["k52_org"].where(~bad))
    per = r.groupby(["bloc", "org_id"]).agg(cpc=("cpc", "mean"), weeks=("cpc", "count"),
                                            no_stock=("cpc", lambda s: int(s.isna().sum())))
    log.info("D3c by bloc: %d receivers flagged no creation left out; %d receiver-weeks "
             "with a zero or missing implied stock have no ratio (%d receivers with none)",
             n_flag, int(bad.sum()), int((per["weeks"] == 0).sum()))
    for bloc in ("big5", "digital2", "agg", "other"):
        p = per.loc[bloc] if bloc in per.index.get_level_values(0) else per.iloc[:0]
        ok = p[p["weeks"] > 0]
        med = float(ok["cpc"].median()) if len(ok) else np.nan
        rows.append({**base, "term": f"bloc.{bloc}.calls_per_implied_consent_month.last26",
                     "b": med, "n_rx": len(ok), "n_obs": int(ok["weeks"].sum()),
                     "n_zero": int(p["no_stock"].sum()),
                     "status": "ok" if len(ok) else "no receiver with a ratio",
                     "note": f"median across receivers of the receiver's mean; n_zero = "
                             f"receiver-weeks without a positive implied stock (flagged, "
                             f"not in the mean); {len(p) - len(ok)} receivers with no "
                             f"ratio; {NOTE_K52}; {NOTE_FLOOR}"})
        log.info("D3c bloc %-8s: median %.1f across %d receivers (%d receiver-weeks "
                 "without a stock)", bloc, med, len(ok), int(p["no_stock"].sum()))
    return rows, val


# --------------------------------------------------------------------------- figure
def draw(res: pd.DataFrame) -> None:
    """Event coefficients by size bin with the 95 percent bootstrap bands."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (outcome, (_, title)) in zip(axes, OUTCOMES.items()):
        d = res[(res["part"] == "D3a") & (res["outcome"] == outcome)
                & (res["spec"] == "rx_week") & (res["term"] == "event")]
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(-0.5, color="0.6", lw=0.8, ls=":")
        ax.axvspan(REF_BLOCK * BLOCK - 0.5, -0.5, color="0.9", lw=0)
        desc = bool(len(d)) and bool(d["descriptive_only"].max())
        for i, s in enumerate((2, 3, 4)):
            c = d[d["size_bin"] == s].sort_values("block")
            if c.empty:
                continue
            x = np.append(c["week_from"].to_numpy(float) + 1.5, REF_BLOCK * BLOCK + 1.5)
            b = np.append(c["b"].to_numpy(float), 0.0)
            lo = np.append(c["lo"].to_numpy(float), 0.0)
            hi = np.append(c["hi"].to_numpy(float), 0.0)
            o = np.argsort(x)
            x, b, lo, hi = x[o] + (i - 1) * 0.7, b[o], lo[o], hi[o]
            ax.plot(x, b, color=OKABE[i], marker="osD"[i], ms=3.5, lw=1.2,
                    label=f"{BIN_LABEL[s]} ({int(c['n_pairs_bin'].iloc[0])} pairs)")
            if not desc:
                ax.errorbar(x, b, yerr=[b - lo, hi - b], fmt="none", ecolor=OKABE[i],
                            elinewidth=1.0, capsize=2, alpha=0.8)
        ax.set_title(title + (" (descriptive: fewer than 20 receivers)" if desc else ""),
                     fontsize=10)
        ax.set_xlabel("Weeks from 1 September 2025 (blocks of four weeks)")
        ax.set_xticks(range(E_MIN, E_MAX + 2, 8))
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="best",
                  title="Mean weekly calls, March to May 2025", title_fontsize=8)
        ax.annotate("Reference block", (REF_BLOCK * BLOCK + 1.5, ax.get_ylim()[0]),
                    xytext=(0, 4), textcoords="offset points", fontsize=7, ha="center",
                    rotation=90, va="bottom", color="0.35")
    axes[0].set_ylabel("Log calls, relative to pairs below 1 million\n"
                       "and to the four weeks of August 2025")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "demand_limits_traffic.png", dpi=200)
    plt.close(fig)
    log.info("wrote %s", FIG / "demand_limits_traffic.png")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot-reps", type=int, default=REPS)
    reps = ap.parse_args().boot_reps
    t0 = time.time()
    assert net_asof.NET_ASOF == "2026-06-26", "not the paper sample"
    pw = d17.pair_week()
    assert pw["date"].nunique() == 182 and pw["date"].max() == net_asof.NET_ASOF
    cal = event_weeks(pw)
    log.info("window: weeks %d to %d, %s to %s; reference block weeks -4 to -1",
             E_MIN, E_MAX, cal["date"].min(), cal["date"].max())

    rows, metas = [], {}
    for outcome, (ycol, _) in OUTCOMES.items():
        est, bins, info = build_sample(pw, ycol, cal)
        log.info("%s: %d pairs with positive calls in the window, %d active in each of "
                 "March, April and May 2025 (%d not active, left out and counted)",
                 outcome, info["pairs_positive_in_window"], info["pairs_active"],
                 info["pairs_not_active_mar_may"])
        log.info("%s sample by size bin:\n%s", outcome, bins.to_string(index=False))
        rows.append({"part": "D3a", "outcome": outcome, "spec": "sample",
                     "term": "pairs_not_active_mar_may",
                     "n_pairs": info["pairs_not_active_mar_may"], "status": "excluded",
                     "note": "pairs with positive calls in the window but not in each of "
                             "March, April and May 2025; outside the design"})
        for _, r in bins.iterrows():
            rows.append({"part": "D3a", "outcome": outcome, "spec": "sample",
                         "term": "size_bin", "size_bin": int(r["size_bin"]),
                         "b": float(r["mean_weekly_calls"]), "n_obs": int(r["n_obs"]),
                         "n_pairs": int(r["n_pairs"]), "n_rx": int(r["n_rx"]),
                         "n_tx": int(r["n_tx"]),
                         "n_zero": int(r["n_no_row"] + r["n_zero_row"]), "status": "ok",
                         "note": f"{BIN_LABEL[int(r['size_bin'])]}; b = mean weekly calls, "
                                 f"March to May 2025; n_zero = pair-weeks of the window "
                                 f"out of the log ({int(r['n_no_row'])} with no row, "
                                 f"{int(r['n_zero_row'])} with a row and zero calls); "
                                 f"{NOTE_BINS}"})
        for spec in SPECS:
            rr, meta = event_study(est, outcome, spec, reps, verify=spec == "rx_week")
            npb = bins.set_index("size_bin")["n_pairs"]
            for r in rr:
                r["n_pairs_bin"] = int(npb[r["size_bin"]])
            rows += rr
            metas[(outcome, spec)] = meta
            rows.append({"part": "D3a", "outcome": outcome, "spec": spec,
                         "term": "pre_p_boot_min", "period": "pre",
                         "p_boot": meta["pre_p_min"], "n_obs": meta["n_obs"],
                         "n_pairs": meta["n_pairs"], "n_rx": meta["n_rx"],
                         "n_rx_mixed": meta["n_rx_mixed"], "n_tx": meta["n_tx"],
                         "descriptive_only": meta["descriptive_only"],
                         "status": meta["status"],
                         "note": f"smallest of the 15 pre-period p-values (placebo), not "
                                 f"adjusted for multiple testing; {NOTE_BINS}"})

    rows.append({"part": "D3b", "outcome": "endpoints", "spec": "not run",
                 "term": "operational_limit_2025-07-01",
                 "status": "blocked: frequency class by endpoint is not in the files; "
                           "needs Pedro (OFB portal)", "note": ""})
    frows, fval = floor_rows()
    rows += frows

    res = pd.DataFrame(rows)
    res["row"] = np.arange(len(res))
    draw(res)
    res = res.reindex(columns=COLS)
    atomic_write_outputs(res, PROC, "net_demand_limits", sort_cols=["row"], log=log)

    keys = []

    def key(k: str, v: float, kind: str) -> None:
        if v is not None and np.isfinite(v):
            keys.append({"key": f"net.demand.td.{k}", "value": float(v), "kind": kind,
                         "source": SOURCE})
        else:
            log.warning("key net.demand.td.%s has no finite value: omitted", k)

    main_rows = res[(res["part"] == "D3a") & (res["outcome"] == "data")
                    & (res["spec"] == "rx_week")]
    for s in (2, 3, 4):
        for h in HORIZONS:
            r = main_rows[(main_rows["term"] == f"post{h}")
                          & (main_rows["size_bin"] == s)].iloc[0]
            key(f"limit.traffic.bin{s}.post{h}.b", r["b"], "real")
            key(f"limit.traffic.bin{s}.post{h}.p_boot", r["p_boot"], "real")
    key("limit.traffic.pre_p_boot_min", metas[("data", "rx_week")]["pre_p_min"], "real")
    key("floor.calls_per_consent_month.first26", fval["first26"], "real")
    key("floor.calls_per_consent_month.last26", fval["last26"], "real")
    key("floor.calls_per_consent_month.share_above_120", fval["share_above_120"], "share")
    key("floor.balances_per_consent_month.last26", fval["balances"], "real")
    key("floor.limits_per_consent_month.last26", fval["limits"], "real")
    kk = d17.write_keys(keys, "net_demand_limits_keys", log)
    log.info("keys:\n%s", kk[["key", "value"]].to_string(index=False))
    log.info("done in %.0f s: %d rows, %d keys", time.time() - t0, len(res), len(kk))


if __name__ == "__main__":
    main()
