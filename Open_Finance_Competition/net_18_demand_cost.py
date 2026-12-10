"""net_18_demand_cost.py — data calls and the effective cost of a call (D2, exploratory).

Author: Pedro Feijo de Moraes

Handoff 2026-12-05 (demand for information), D2. A failed call must be repeated to obtain
the datum, so a transmitter whose failure share is f raises the effective cost of a
successful call by 1/(1 - f). If demand for successful calls has elasticity e in that
cost, successful calls scale as (1 - f)^e and attempted calls as (1 - f)^(e - 1). With
x = -log(1 - f), log attempted calls move by theta x with theta = 1 - e: theta = 0 is a
fixed schedule of calls (e = 1), 0.5 the square-root rule, 1 retrying until success
(e = 0). Exploratory; nothing enters the paper until Pedro decides.

Kept visible (handoff Section 6): heavy demand can itself cause failures, which biases
theta toward one; the content of the 500 bucket is unknown and may include refusals for
exceeding a limit. The paper's elasticity of one half is an assumption of its quadratic
loss, and this script is its only estimate: weak evidence.

Data (paper sample: NET_ASOF 2026-06-26, weeks 2023-01-06 to 2026-06-26).
    of_org_status_week, role server. Codes 200 and 500 only, labelled "Sucesso" and
    "Falha" on the dashboard page "Chamadas com sucesso e falha"; no documentation says
    which HTTP codes each bucket holds, and the 500 bucket may contain refusals for
    exceeding a limit (handoff Section 6). A code without a row is zero calls (the scrape
    stores no zero counts). For organisation i in week t: S = calls answered 200, A = S +
    calls answered 500 (A equals of_org_week.total, D0), f = (A - S) / A, x = -log(1 - f).
    f is undefined when A <= 0 or a count is negative (flagged, counted).
    Size rule: transactional-data transmitter-weeks with A >= 100,000. Weeks with
    f >= 0.9 are flagged: kept in C1, left out of C1 trim. f = 1 would make x infinite;
    such weeks are counted and kept out (none on the paper sample).
    Pair data calls y_ijt: net_17_demand_mix.pair_week(), raw calls (failed calls
    included) on the 13 families other than consent management, self pairs out. A
    pair-week with no data calls (consent-management calls only) has no log and is out,
    counted.
    Instrument (C5): z_it, the same measure on the transmitter's open-data server calls
    in the same week, on every open-data week with positive calls. One open-data row has
    a negative count (-1 calls answered 200, CAIXA ECONOMICA FEDERAL, 2023-11-17), which
    leaves A = 0 and z undefined (counted).

Failure distribution. Over the transmitter-weeks that pass the size rule: the 10th,
50th and 90th percentiles of f, and the within-transmitter standard deviation, defined
as the MEDIAN, across the transmitters with 26 or more such weeks, of each transmitter's
standard deviation of f (ddof 1). That is the definition that reproduces the handoff's
0.086. The pooled within standard deviation (f minus its transmitter mean, same
transmitters, ddof 1) and the mean of the per-transmitter standard deviations are
stored as rows (sd_within_pooled, sd_within_mean). The handoff's figures (4,516
transmitter-weeks of 44 transmitters, 0.014, 0.050, 0.192, 0.086, 39 transmitters)
are asserted to three decimals.

Specifications (OLS with absorbed effects):
    C1       pair-week: log y_ijt = mu_ij + gamma_jt + theta x_it + e, pair effects and
             receiver-by-week effects, pair-weeks with y > 0 whose transmitter-week
             passes the size rule. x varies by transmitter-week only, so
             transmitter-by-week effects would absorb it; they are not used.
    C1 trim  C1 without the flagged weeks.
    C2       transmitter-week: log S_it = a_i + tau_t + b_S x_it + e, b_S = -e.
    C3       transmitter-week: log A_it = a_i + tau_t + b_A x_it + e, b_A = theta.
             log A = log S + x, so b_A - b_S = 1 on the common sample (asserted).
    C4       C1 with x at weeks t-4 to t+4. Lag k (k = 1..4) is x of week t - k, the
             deferred calls; lead k is x of week t + k, a placebo. A window week must be
             the transmitter's week exactly 7k days away and pass the size rule with a
             finite x; pair-weeks with any undefined lead or lag are out, counted by
             reason (window past the sample end, before the first week, or a gap).
             Reported: each coefficient, the sum of lags 1 to 4 and the sum of leads 1
             to 4.
    C5       C1 with x instrumented by z. First stage at the pair-week level with the C1
             effects; F is the squared cluster-robust t (clusters: transmitters,
             pyfixest CRV1, fixest small-sample convention). If F < 10 the second stage
             is not estimated and no C5 theta is reported. Stored for information: the
             F with the instrument restricted to open-data weeks with 100,000 calls or
             more (descriptive only below 20 transmitters).
    C1 agg   acceptance: y of the C1 sample summed over receivers by transmitter-week,
             transmitter and week effects. Must match C3 in sign (recorded, not
             asserted: a mismatch is a finding, not a bug). On the same
             transmitter-weeks log A = log Y + log(A / Y), so C3's coefficient splits
             exactly into the aggregated C1 coefficient and that of log(A / Y), the
             calls outside the pair data calls (consent management, self pairs). Both
             are stored as information rows and the split is asserted.
Singletons of the absorbed effects (a level with a single observation, removed
iteratively) carry no information on the slopes. They are removed before each fit and
counted, so n_obs is pyfixest's estimation sample exactly (asserted).

Inference: restricted wild cluster bootstrap with transmitters as clusters (Cameron,
Gelbach and Miller 2008), Rademacher weights, null imposed, 999 draws, seed 42:
net_boot.boot_wcr, the shared module of B1 (handoff 2026-12-05, Round 2; until 2026-12-07
this script held its own copy, with the same arithmetic). It keeps the algorithm and draws
of the earlier net_7_gravity.boot_p8 and re-projects the bootstrap outcome on the absorbed
effects. The earlier scheme skipped that step, which is harmless only when every absorbed
effect is nested in the clusters; the receiver-by-week and week effects here are not, and
without it the bootstrap residuals keep the projection of w*u_r on those effects, the
bootstrap standard errors are too large and the p-values too small (review of
2026-12-06). theta = c is tested by running it on lhs - c x (the
coefficient on x is then theta - c). C2 is tested against b_S = -1, -0.5 and 0, which
are theta = 0, 0.5 and 1; by the identity its p-values equal C3's (asserted). The sums
in C4 are tested by reparametrizing the lags as x_{t-1} and x_{t-k} - x_{t-1}, k = 2..4,
so that the sum is the coefficient on x_{t-1}, and likewise the leads. Had C5 passed
F >= 10, theta = c would have been tested by the bootstrap Anderson-Rubin test (lhs -
c x on z). The p columns refer to the nulls named in the `nulls` column. Analytic
standard errors (se) are pyfixest CRV1 on transmitters. Rows with fewer than 20
transmitters are descriptive only (the 20-cluster rule of handoff 2026-12-01).

Checks (assert): the handoff's distribution figures; pair_week() has 121,685 rows and
19,440 with no data calls; 42 of the 89 transactional-data transmitters are open-data
servers; the non-self pair calls of a transmitter-week never exceed its server total;
pyfixest reproduces the in-repo FWL estimator behind the bootstrap to 1e-6 (coefficients
and, with the same small-sample factor, standard errors); with transmitter effects only
(nested in the clusters) the bootstrap reproduces the earlier scheme
(net_boot._boot_p8_legacy) on the C3 sample; b_A - b_S = 1 to
machine precision
(1e-10 on one joint demeaning, 1e-8 in pyfixest); C2's p-values equal C3's; the
reparametrized sums equal the sums of the C4 coefficients; every bootstrap p is finite.

Choices made without the author (reported in the reply):
    - sd_within is the median of per-transmitter standard deviations (the definition that
      reproduces 0.086); the pooled definition is stored beside it.
    - The instrument has no size rule: open-data volumes are small (median about 7,700
      calls a week), and only 7 transmitters reach 100,000 in a week used by C1.
    - Observations and transmitters of C5 are those of its first stage.
    - Singletons are removed before estimation (counted), as fixest and pyfixest do.

Outputs (paths.PROCESSED): net_demand_cost (long: spec, term, b, se, p_boot,
p_boot_half, p_boot_one, nulls, n_obs, n_pairs, n_rx, n_tx, sample, status,
descriptive_only; also the failure distribution, the sample accounting and the checks),
net_demand_cost_keys (key, value, kind, source); Drafts tables/net_demand_cost.tex, the
paper version (Round 2, B2, 2026-12-07): C1, C1 without the flagged weeks, and the
distributed lag C4. C3 and C5 are in net_demand_cost and its keys only.

    python Open_Finance_Competition/net_18_demand_cost.py [--boot-reps 999]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ["NET_ASOF"] = "2026-06-26"                 # the paper sample (as net_15, net_17)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Open_Finance_Debt"))
sys.path.insert(0, str(HERE))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import pyfixest as pf                                 # noqa: E402

from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_asof                                       # noqa: E402
from net_17_demand_mix import (MIN_RX, PROC, REPS, SEED, TD,  # noqa: E402
                               pair_week, setup_logging, write_fragment, write_keys)
from net_7_gravity import (BOOT_REPS, BOOT_SEED, _demean_n,  # noqa: E402
                           _ols_cluster, _prep8)
import net_boot                                       # noqa: E402  (B1, 2026-12-07)
from make_network_report import sty_coef, sty_n, sty_p  # noqa: E402

OD = "open-data"
NAME = "net_demand_cost"
SOURCE = "net_18_demand_cost (paper sample, to 2026-06-26; exploratory D2)"
TX = "transmitter_id"
PAIR_FE = ("pair", "rx_week")                         # C1, C4, C5
TW_FE = (TX, "date")                                  # C2, C3, C1 agg
MIN_CALLS = 100_000                                   # size rule, server calls a week
FLAG_F = 0.9                                          # flagged failure share
MIN_WEEKS_SD = 26                                     # transmitters in sd_within
MAX_LAG = 4                                           # C4 window t-4 .. t+4
F_MIN = 10.0                                          # first stage below: stop C5
NULLS = {"p_boot": 0.0, "p_boot_half": 0.5, "p_boot_one": 1.0}   # theta under H0
FIT_TOL = 1e-6                                        # pyfixest against the FWL path
# Handoff 2026-12-05 D2 figures on the paper sample (asserted to three decimals)
HANDOFF = {"n": 4516, "n_tx": 44, "p10": 0.014, "p50": 0.050, "p90": 0.192,
           "sd_within": 0.086, "n_tx26": 39}
N_PAIR_WEEK, N_NO_DATA = 121_685, 19_440              # pair_week() (D0, the lead)
N_TD_TX, N_TD_TX_OD = 89, 42                          # TD transmitters, of them OD servers
OUT_COLS = ["spec", "term", "b", "se", "p_boot", "p_boot_half", "p_boot_one", "nulls",
            "n_obs", "n_pairs", "n_rx", "n_tx", "sample", "status", "descriptive_only"]
LAG_COLS = ([f"x_lead{k}" for k in range(MAX_LAG, 0, -1)] + ["x"]
            + [f"x_lag{k}" for k in range(1, MAX_LAG + 1)])

TITLE = "Data calls and the effective cost of a call"
# The paper version (handoff 2026-12-05, Round 2, B2, 2026-12-07): C1, C1 without the
# flagged weeks, and the distributed lag C4. C3 and C5 stay in net_demand_cost and its
# keys; the report has no D2 table, so no fragment carries them.
# T1 (section 9 of the handoff): the paper's success share sigma = 1 - f; "failure share
# below 0.9" is "success share above 0.1"
HEAD = {"Row": "", "c1": "Pair-weeks", "c1t": "Pair-weeks, success share above 0.1",
        "c4": "Distributed lag"}
ROW_CUR = "Current week"
ROW_P = {"p_boot": "Against 0, a fixed schedule of calls",
         "p_boot_half": "Against 0.5, the square-root rule re-optimized every week",
         "p_boot_one": "Against 1, retrying until success"}
ROW_SUM = {"lag_sum": "Sum of lags 1 to 4", "lead_sum": "Sum of leads 1 to 4"}
NOTE = (
    "The success share [[math:\\varsigma_{{it}}]] is the share of a transmitter's "
    "transactional-data calls in a week that the dashboard records as successful, and the "
    "regressor is [[math:-\\log\\varsigma_{{it}}]], the log of the effective cost of a "
    "successful call. Transmitter-weeks "
    "with fewer than 100,000 calls are left out. The coefficient on the current week is the "
    "elasticity of calls to the effective cost of a successful call, which equals one plus "
    "the elasticity of successful calls to that cost. A value of 0 means a fixed schedule "
    "of calls, 0.5 is the square-root rule re-optimized every week, and 1 means retrying "
    "until success. The unit is the pair-week, the outcome is the log of the pair's data "
    "calls, and the regressions have pair effects and receiver-by-week effects. The second "
    "column leaves out transmitter-weeks with a success share of 0.1 or less. The third "
    "column has the coefficients on the current week and on four leads and four lags of "
    "the regressor, with the same effects, on the pair-weeks with the regressor observed in "
    "all nine weeks. Brackets give "
    "[[math:p]]-values against the value named in the row, and against 0 under the sums, "
    "from a restricted wild cluster bootstrap with transmitters as clusters "
    "[[pcite:cameron2008bootstrap]], with the null imposed and {reps} draws. Stars mark "
    "bootstrap [[math:p]]-values against 0 below 0.10, 0.05 and 0.01. Source: Open Finance "
    "Brasil dashboard, author's calculations.")

log = logging.getLogger("net_18_demand_cost")


def route_logs(lg: logging.Logger) -> None:
    """Send the helper modules' lines (net_17's NET_ASOF cut, net_7's bootstrap warnings,
    the fragment writer) to this script's log instead of losing them."""
    for name in ("net_17_demand_mix", "net_7_gravity", "net_boot", "network_report"):
        o = logging.getLogger(name)
        o.handlers[:] = lg.handlers
        o.setLevel(logging.INFO)
        o.propagate = False


# --------------------------------------------------------------------------- data
def status_panel(phase: str) -> pd.DataFrame:
    """Server calls by status for one phase, one row per organisation and week.

    Columns: transmitter_id (the organisation), organisation, date (ISO string), S (code
    200), F (code 500), A = S + F, neg (a negative count), f = F / A (NaN when A <= 0 or a
    count is negative), f_one (f == 1), x = -log(1 - f) (NaN when f is NaN or 1)."""
    d = pd.read_parquet(PROC / "of_org_status_week.parquet")
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d = net_asof.apply("of_org_status_week", d, log)
    assert d["date"].max() <= net_asof.NET_ASOF
    d = d[(d["phase"] == phase) & (d["role"] == "server")]
    codes = set(d["status_code"].unique())
    assert codes <= {200, 500}, f"unexpected status codes {sorted(codes)}"
    assert not d.duplicated(["org_id", "date", "status_code"]).any()
    w = (d.pivot_table(index=["org_id", "date"], columns="status_code", values="count",
                       aggfunc="sum", fill_value=0)
         .reindex(columns=[200, 500], fill_value=0).reset_index())
    w.columns.name = None
    w = w.rename(columns={"org_id": TX, 200: "S", 500: "F"})
    assert int(w[["S", "F"]].to_numpy().sum()) == int(d["count"].sum())
    w["organisation"] = w[TX].map(d.groupby("org_id")["organisation"].first())
    w["A"] = w["S"] + w["F"]
    w["neg"] = (w["S"] < 0) | (w["F"] < 0)
    w["f"] = (w["F"] / w["A"]).where((w["A"] > 0) & ~w["neg"])
    w["f_one"] = w["f"] == 1
    w["x"] = -np.log1p(-w["f"].where(w["f"] < 1))
    bad = w[w["neg"] | (w["A"] <= 0)]
    for r in bad.itertuples(index=False):
        log.info("flag: %s server %s %s has S=%d F=%d, f undefined", phase,
                 r.organisation, r.date, r.S, r.F)
    log.info("%s server panel: %d organisation-weeks, %d organisations, %d with f "
             "undefined, %d with f = 1", phase, len(w), w[TX].nunique(),
             int(w["f"].isna().sum()), int(w["f_one"].sum()))
    return w


def check_pair_sum(pw: pd.DataFrame, td: pd.DataFrame) -> int:
    """The non-self pair calls of a transmitter-week cannot exceed its server total (pair
    totals are raw and sum, with self pairs, to of_org_week). Returns the violations."""
    ps = (pw.assign(t=pw["y_data"] + pw["y_consent"]).groupby([TX, "date"])["t"].sum()
          .rename("pairs").reset_index())
    j = ps.merge(td[[TX, "date", "A"]], on=[TX, "date"], how="left", validate="one_to_one")
    no_row = int((j["A"].isna() & (j["pairs"] > 0)).sum())
    over = int((j["pairs"] > j["A"]).sum())
    assert no_row == 0, f"{no_row} transmitter-weeks with pair calls have no status row"
    assert over == 0, f"{over} transmitter-weeks: pair calls exceed the server total"
    log.info("check OK: pair calls <= server total on all %d transmitter-weeks (median "
             "share %.3f)", len(j), float((j["pairs"] / j["A"]).median()))
    return over


def fail_dist(td: pd.DataFrame) -> dict:
    """Failure share across the transmitter-weeks that pass the size rule."""
    k = td[td["A"] >= MIN_CALLS]
    f = k["f"]
    assert f.notna().all(), "a size-rule week has an undefined failure share"
    nw = k.groupby(TX)["f"].transform("size")
    k26 = k[nw >= MIN_WEEKS_SD]
    per = k26.groupby(TX)["f"].std(ddof=1)
    dev = k26["f"] - k26.groupby(TX)["f"].transform("mean")
    v = {"n": len(k), "n_tx": int(k[TX].nunique()), "mean": float(f.mean()),
         "p10": float(f.quantile(0.10)), "p50": float(f.quantile(0.50)),
         "p90": float(f.quantile(0.90)), "sd_within": float(per.median()),
         "sd_within_pooled": float(dev.std(ddof=1)), "sd_within_mean": float(per.mean()),
         "n_tx26": int(k26[TX].nunique()), "n26": len(k26),
         "n_flagged": int((f >= FLAG_F).sum()),
         "n_flagged_tx": int(k.loc[f >= FLAG_F, TX].nunique()),
         "n_f_one": int(k["f_one"].sum())}
    log.info("failure share, %d transmitter-weeks of %d transmitters: p10 %.5f p50 %.5f "
             "p90 %.5f mean %.5f", v["n"], v["n_tx"], v["p10"], v["p50"], v["p90"], v["mean"])
    log.info("within-transmitter sd (%d transmitters with %d+ weeks, %d weeks): median of "
             "per-transmitter sds %.5f, pooled %.5f, mean of per-transmitter sds %.5f",
             v["n_tx26"], MIN_WEEKS_SD, v["n26"], v["sd_within"], v["sd_within_pooled"],
             v["sd_within_mean"])
    log.info("flagged (f >= %.1f): %d transmitter-weeks of %d transmitters; f = 1: %d",
             FLAG_F, v["n_flagged"], v["n_flagged_tx"], v["n_f_one"])
    for key, ref in HANDOFF.items():
        got = v[key]
        ok = got == ref if isinstance(ref, int) else round(got, 3) == ref
        assert ok, f"handoff figure {key} = {ref} not reproduced ({got})"
    log.info("check OK: the handoff's failure figures reproduce (sd_within is the median "
             "of per-transmitter sds; the pooled within sd is %.3f)", v["sd_within_pooled"])
    return v


def drop_singletons(d: pd.DataFrame, fe: tuple[str, ...]) -> tuple[pd.DataFrame, int]:
    """Remove, iteratively, observations alone in a level of any absorbed effect."""
    n0 = len(d)
    while True:
        keep = np.ones(len(d), dtype=bool)
        for c in fe:
            keep &= (d.groupby(c)[c].transform("size") > 1).to_numpy()
        if keep.all():
            break
        d = d[keep]
    return d.reset_index(drop=True), n0 - len(d)


def c1_base(pw: pd.DataFrame, td: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Pair-weeks with data calls whose transmitter-week passes the size rule with a
    finite x, and the sequential exclusion counts (flag, never drop silently)."""
    assert (pw["y_data"] >= 0).all()
    m = pw.merge(td[[TX, "date", "A", "f", "x", "f_one"]], on=[TX, "date"], how="left",
                 validate="many_to_one")
    acc = [{"spec": "c1", "term": "input.pair_weeks", "n_obs": len(m),
            "sample": "pair-weeks of net_17 pair_week(), paper sample, self pairs out"}]
    steps = (("no_data_calls", lambda d: d["y_data"] <= 0,
              "no data calls (consent-management calls only)"),
             ("no_status_row", lambda d: d["A"].isna(),
              "transmitter-week without a transactional-data server row"),
             ("below_size_rule", lambda d: d["A"] < MIN_CALLS,
              "transmitter-week below 100,000 server calls"),
             ("f_undefined", lambda d: d["f"].isna(),
              "failure share undefined (no calls or a negative count)"),
             ("f_one", lambda d: d["f_one"].astype(bool),
              "failure share 1, x infinite"))
    cur = m
    for term, fn, what in steps:
        bad = fn(cur).to_numpy()
        acc.append({"spec": "c1", "term": f"excluded.{term}", "n_obs": int(bad.sum()),
                    "sample": what})
        log.info("C1 sample: %-16s %7d pair-weeks out (%s)", term, int(bad.sum()), what)
        cur = cur[~bad]
    cur = cur.assign(ly=np.log(cur["y_data"].astype(float)),
                     flag=(cur["f"] >= FLAG_F).astype(bool),
                     pair=cur[TX] + "|" + cur["receiver_id"],
                     rx_week=cur["receiver_id"] + "|" + cur["date"]).reset_index(drop=True)
    assert np.isfinite(cur[["ly", "x"]].to_numpy()).all()
    log.info("C1 base: %d pair-weeks, %d pairs, %d transmitters, %d receivers; %d "
             "pair-weeks in flagged transmitter-weeks", len(cur), cur["pair"].nunique(),
             cur[TX].nunique(), cur["receiver_id"].nunique(), int(cur["flag"].sum()))
    return cur, acc


# --------------------------------------------------------------------------- estimation
def counts(d: pd.DataFrame) -> dict:
    return {"n_obs": len(d),
            "n_pairs": d["pair"].nunique() if "pair" in d else np.nan,
            "n_rx": d["receiver_id"].nunique() if "receiver_id" in d else np.nan,
            "n_tx": d[TX].nunique()}


def fit(d: pd.DataFrame, y: str, xs: list[str], fe: tuple[str, ...], label: str,
        tol: float = 1e-10, check: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """pyfixest OLS with absorbed effects and CRV1 on transmitters; with `check`, the
    in-repo FWL estimator behind the bootstrap must reproduce it (coefficients, and the
    standard errors under the same G/(G-1) small-sample factor)."""
    fml = f"{y} ~ {' + '.join(xs)} | {' + '.join(fe)}"
    m = pf.feols(fml, data=d, vcov={"CRV1": TX}, fixef_tol=tol)
    assert m._N == len(d), f"{label}: pyfixest dropped {len(d) - m._N} rows"
    b = m.coef()[xs].to_numpy(float)
    se = m.se()[xs].to_numpy(float)
    if check:
        m0 = pf.feols(fml, data=d, vcov={"CRV1": TX}, fixef_tol=tol,
                      ssc=pf.ssc(k_adj=False, G_adj=True))
        yy, X, gc = _prep8(d, y, xs, fe, TX)
        b1, se1 = _ols_cluster(yy, X, gc)
        se0 = m0.se()[xs].to_numpy(float)
        gap = max(float(np.max(np.abs(b1 - b) / np.maximum(1.0, np.abs(b)))),
                  float(np.max(np.abs(se1 - se0) / np.maximum(1e-3, se0))))
        assert gap < FIT_TOL, f"{label}: pyfixest and the FWL path differ by {gap:.2e}"
        log.info("check OK: %s, pyfixest = in-repo FWL estimator (max rel gap %.1e)",
                 label, gap)
    return b, se


def nested_check(d: pd.DataFrame, y: str, x: str, reps: int) -> None:
    """With transmitter effects only (nested in the transmitter clusters) the re-projected
    bootstrap must reproduce the earlier scheme (net_boot._boot_p8_legacy), within one
    draw."""
    p0 = net_boot._boot_p8_legacy(d, y, [x], x, (TX,), TX, reps, BOOT_SEED)
    p1 = net_boot.boot_wcr(d, y, [x], x, (TX,), TX, reps, BOOT_SEED)
    assert np.isfinite(p0) and abs(p0 - p1) <= 1.0 / (reps + 1) + 1e-12, \
        f"re-projected bootstrap {p1} differs from the earlier scheme {p0} with nested effects"
    log.info("check OK: with nested effects the re-projected bootstrap equals the earlier "
             "scheme (p %.4f and %.4f)", p0, p1)


def boot(d: pd.DataFrame, lhs: pd.Series, keep: list[str], param: str,
         fe: tuple[str, ...], reps: int, label: str) -> float:
    """net_boot.boot_wcr on a transformed outcome, transmitter clusters; a failed bootstrap
    stops the run."""
    frame = d.assign(_lhs=lhs.to_numpy(float))
    t0 = time.time()
    p = net_boot.boot_wcr(frame, "_lhs", keep, param, fe, TX, reps, BOOT_SEED)
    assert np.isfinite(p), f"bootstrap failed: {label}"
    log.info("bootstrap %-38s p = %.4f (%.0fs)", label, p, time.time() - t0)
    return p


def theta_ps(d: pd.DataFrame, y: str, x: str, keep: list[str], fe: tuple[str, ...],
             reps: int, label: str, shift: float = 0.0, z: str | None = None) -> dict:
    """p-values of theta = 0, 0.5, 1: the bootstrap on y - (c + shift) x with x as the
    tested term, or, with an instrument z, on z (the bootstrap Anderson-Rubin test)."""
    return {pc: boot(d, d[y] - (c + shift) * d[x], keep, z or x, fe, reps,
                     f"{label} theta={c:g}") for pc, c in NULLS.items()}


def row(spec: str, term: str, b=np.nan, se=np.nan, ps: dict | None = None, nulls: str = "",
        d: pd.DataFrame | None = None, sample: str = "", status: str = "ok") -> dict:
    r = {"spec": spec, "term": term, "b": b, "se": se, "nulls": nulls, "sample": sample,
         "status": status, **{pc: (ps or {}).get(pc, np.nan) for pc in NULLS}}
    if d is not None:
        r.update(counts(d))
        r["descriptive_only"] = int(r["n_tx"] < MIN_RX)
        if r["descriptive_only"] and status == "ok":
            r["status"] = f"descriptive only: fewer than {MIN_RX} transmitters"
    return r


def pair_spec(spec: str, d: pd.DataFrame, reps: int, sample: str) -> tuple[list[dict], dict]:
    """C1 and C1 trim: log y on x, pair and receiver-by-week effects."""
    d, n1 = drop_singletons(d, PAIR_FE)
    b, se = fit(d, "ly", ["x"], PAIR_FE, spec)
    ps = theta_ps(d, "ly", "x", ["x"], PAIR_FE, reps, spec)
    r = row(spec, "theta", b[0], se[0], ps, "theta=0,0.5,1", d, sample)
    log.info("%s: theta %.4f (se %.4f), p %.4f / %.4f / %.4f; %d obs, %d pairs, %d tx, "
             "%d singletons out", spec, b[0], se[0], ps["p_boot"], ps["p_boot_half"],
             ps["p_boot_one"], r["n_obs"], r["n_pairs"], r["n_tx"], n1)
    return [r, {"spec": spec, "term": "excluded.singletons", "n_obs": n1,
                "sample": "singletons of the pair or receiver-by-week effects"}], r


def tw_specs(td: pd.DataFrame, reps: int) -> tuple[list[dict], dict]:
    """C2 and C3 on the common sample, with the identity b_A - b_S = 1."""
    tw = td[(td["A"] >= MIN_CALLS) & td["x"].notna()].copy()
    assert (tw["S"] > 0).all()
    tw["lS"], tw["lA"] = np.log(tw["S"].astype(float)), np.log(tw["A"].astype(float))
    tw, n1 = drop_singletons(tw, TW_FE)
    bS, seS = fit(tw, "lS", ["x"], TW_FE, "C2", tol=1e-12)
    bA, seA = fit(tw, "lA", ["x"], TW_FE, "C3", tol=1e-12)
    gap_pf = abs(float(bA[0] - bS[0]) - 1.0)
    M = _demean_n(tw[["lA", "lS", "x"]].to_numpy(float),
                  [pd.factorize(tw[c])[0] for c in TW_FE])
    gap_fwl = abs(float(M[:, 2] @ (M[:, 0] - M[:, 1]) / (M[:, 2] @ M[:, 2])) - 1.0)
    assert gap_fwl < 1e-10 and gap_pf < 1e-8, \
        f"b_A - b_S = 1 fails: FWL gap {gap_fwl:.1e}, pyfixest gap {gap_pf:.1e}"
    log.info("check OK: b_A - b_S - 1 = %.1e (one joint demeaning), %.1e (pyfixest)",
             gap_fwl, gap_pf)
    s = "transmitter-weeks: size rule, finite x"
    nested_check(tw, "lA", "x", reps)
    p3 = theta_ps(tw, "lA", "x", ["x"], TW_FE, reps, "C3")
    p2 = theta_ps(tw, "lS", "x", ["x"], TW_FE, reps, "C2", shift=-1.0)
    gap_p = max(abs(p2[k] - p3[k]) for k in NULLS)
    assert gap_p <= 1.0 / (reps + 1) + 1e-12, f"C2 and C3 p-values differ by {gap_p}"
    log.info("check OK: C2 and C3 bootstrap p-values agree (max gap %.4f)", gap_p)
    rows = [row("c2", "b_S", bS[0], seS[0], p2, "b_S=-1,-0.5,0 (theta=0,0.5,1)", tw, s),
            row("c3", "theta", bA[0], seA[0], p3, "theta=0,0.5,1", tw, s),
            {"spec": "c3", "term": "excluded.singletons", "n_obs": n1,
             "sample": "singletons of the transmitter or week effects"},
            {"spec": "check", "term": "bA_minus_bS_minus_1.fwl", "b": gap_fwl,
             "sample": "C2 and C3 common sample, one joint demeaning",
             "status": "ok: identity holds"},
            {"spec": "check", "term": "bA_minus_bS_minus_1.pyfixest", "b": gap_pf,
             "sample": "C2 and C3 common sample, two pyfixest fits",
             "status": "ok: identity holds"}]
    log.info("C2: b_S %.4f (se %.4f); C3: b_A %.4f (se %.4f), p %.4f / %.4f / %.4f; "
             "%d transmitter-weeks, %d transmitters", bS[0], seS[0], bA[0], seA[0],
             p3["p_boot"], p3["p_boot_half"], p3["p_boot_one"], len(tw), tw[TX].nunique())
    return rows, rows[1]


def agg_spec(base: pd.DataFrame, reps: int, c3: dict) -> list[dict]:
    """Acceptance: C1 summed over receivers by transmitter-week, against C3 in sign.

    On the same transmitter-weeks log A = log Y + log(A / Y), so C3's coefficient is the
    aggregated C1 coefficient plus that of log(A / Y), the calls outside the pair data
    calls (consent management, self pairs). Both are stored, with the identity asserted,
    so that a sign difference can be traced to the outcome rather than to aggregation."""
    a = base.groupby([TX, "date"], as_index=False).agg(
        Y=("y_data", "sum"), A=("A", "first"), x=("x", "first"))
    a["lY"] = np.log(a["Y"].astype(float))
    a["lA"] = np.log(a["A"].astype(float))
    a["lAY"] = a["lA"] - a["lY"]
    a, n1 = drop_singletons(a, TW_FE)
    b, se = fit(a, "lY", ["x"], TW_FE, "C1 agg")
    ps = theta_ps(a, "lY", "x", ["x"], TW_FE, reps, "C1 agg")
    same = bool(np.sign(b[0]) == np.sign(c3["b"]))
    status = ("ok: same sign as C3" if same else "CHECK FAILED: sign differs from C3")
    (log.info if same else log.warning)(
        "acceptance %s: aggregated C1 %.4f (se %.4f) against C3 %.4f",
        "OK" if same else "FAILED", b[0], se[0], c3["b"])
    bA, _ = fit(a, "lA", ["x"], TW_FE, "C3 on the C1 agg sample", tol=1e-12)
    bR, seR = fit(a, "lAY", ["x"], TW_FE, "log(A/Y) on the C1 agg sample", tol=1e-12)
    gap = abs(float(bA[0] - b[0] - bR[0]))
    assert gap < 1e-8, f"log A = log Y + log(A/Y) decomposition fails by {gap:.1e}"
    pR = boot(a, a["lAY"], ["x"], "x", TW_FE, reps, "C1 agg log(A/Y)")
    log.info("decomposition on the %d C1 agg transmitter-weeks: C3 outcome %.4f = data "
             "calls %.4f + log(A/Y) %.4f (se %.4f, p %.4f); C3 sample %d weeks, b %.4f",
             len(a), bA[0], b[0], bR[0], seR[0], pR, c3["n_obs"], c3["b"])
    s = "C1 pair-weeks summed over receivers by transmitter-week"
    return [row("c1_agg", "theta", b[0], se[0], ps, "theta=0,0.5,1", a, s, status),
            row("c1_agg", "log_all_over_data", bR[0], seR[0], {"p_boot": pR}, "coef=0", a,
                "same transmitter-weeks, outcome log(all calls / pair data calls): "
                "consent management and self pairs", "information: C3 = C1 agg + this"),
            row("c1_agg", "c3_same_sample", bA[0], np.nan, None, "", a,
                "same transmitter-weeks, outcome log(all calls) as in C3",
                "information: equals C3 when the samples coincide"),
            {"spec": "c1_agg", "term": "excluded.singletons", "n_obs": n1,
             "sample": "singletons of the transmitter or week effects"}]


def c4_spec(base: pd.DataFrame, td: pd.DataFrame, reps: int) -> list[dict]:
    """C1 with x at t-4 .. t+4; the sums of the lags and of the leads."""
    xs = td.loc[(td["A"] >= MIN_CALLS) & td["x"].notna(), [TX, "date", "x"]]
    lo, hi = td["date"].min(), td["date"].max()
    d = base.copy()
    t = pd.to_datetime(d["date"])
    for k in range(1, MAX_LAG + 1):
        for sign, nm in ((-1, f"x_lag{k}"), (1, f"x_lead{k}")):
            dk = (t + pd.Timedelta(weeks=sign * k)).dt.strftime("%Y-%m-%d").to_numpy()
            d[nm] = (d[[TX]].assign(date=dk)
                     .merge(xs, on=[TX, "date"], how="left", validate="many_to_one")["x"]
                     .to_numpy())
    undef = d[LAG_COLS].isna().any(axis=1).to_numpy()
    past = (t + pd.Timedelta(weeks=MAX_LAG)).dt.strftime("%Y-%m-%d").to_numpy() > hi
    before = (t - pd.Timedelta(weeks=MAX_LAG)).dt.strftime("%Y-%m-%d").to_numpy() < lo
    reasons = {"window_past_end": undef & past,
               "window_before_start": undef & ~past & before,
               "window_gap": undef & ~past & ~before}
    acc = [{"spec": "c4", "term": "input.c1_pair_weeks", "n_obs": len(d),
            "sample": "C1 pair-weeks before singletons"}]
    what = {"window_past_end": "a lead runs past the paper-sample end",
            "window_before_start": "a lag runs before the first week of the status file",
            "window_gap": "a window week is missing or below the size rule"}
    for k, v in reasons.items():
        acc.append({"spec": "c4", "term": f"excluded.{k}", "n_obs": int(v.sum()),
                    "sample": what[k]})
        log.info("C4 sample: %-20s %7d pair-weeks out", k, int(v.sum()))
    d = d[~undef].reset_index(drop=True)
    d, n1 = drop_singletons(d, PAIR_FE)
    acc.append({"spec": "c4", "term": "excluded.singletons", "n_obs": n1,
                "sample": "singletons of the pair or receiver-by-week effects"})
    b, se = fit(d, "ly", LAG_COLS, PAIR_FE, "C4")
    # reparametrized: the coefficient on x_lag1 (x_lead1) becomes the sum of lags (leads)
    rp = d.copy()
    for side in ("lag", "lead"):
        for k in range(2, MAX_LAG + 1):
            rp[f"x_{side}{k}"] = d[f"x_{side}{k}"] - d[f"x_{side}1"]
    br, ser = fit(rp, "ly", LAG_COLS, PAIR_FE, "C4 sums", check=False)
    bb = dict(zip(LAG_COLS, b))
    sums = {"lag": sum(bb[f"x_lag{k}"] for k in range(1, MAX_LAG + 1)),
            "lead": sum(bb[f"x_lead{k}"] for k in range(1, MAX_LAG + 1))}
    for side in ("lag", "lead"):
        got = float(br[LAG_COLS.index(f"x_{side}1")])
        assert abs(got - sums[side]) < 1e-6 * max(1.0, abs(sums[side])), \
            f"C4: reparametrized {side} sum {got} != {sums[side]}"
    log.info("check OK: C4 reparametrized sums equal the sums of the coefficients")
    s = "C1 pair-weeks with x defined at t-4 .. t+4"
    rows = []
    for j, c in enumerate(LAG_COLS):
        ps = None
        if c == "x":
            ps = {"p_boot": boot(rp, rp["ly"], LAG_COLS, "x", PAIR_FE, reps, "C4 x(t)")}
        rows.append(row("c4", c, b[j], se[j], ps, "coef=0" if c == "x" else "", d, s))
    for side, term in (("lag", "lag_sum"), ("lead", "lead_sum")):
        j = LAG_COLS.index(f"x_{side}1")
        p = boot(rp, rp["ly"], LAG_COLS, f"x_{side}1", PAIR_FE, reps, f"C4 {term}")
        rows.append(row("c4", term, br[j], ser[j], {"p_boot": p}, "sum=0", d, s))
    log.info("C4: x(t) %.4f, lag sum %.4f (p %.4f), lead sum %.4f (p %.4f); %d obs, %d tx",
             bb["x"], rows[-2]["b"], rows[-2]["p_boot"], rows[-1]["b"], rows[-1]["p_boot"],
             len(d), d[TX].nunique())
    return rows + acc


def c5_spec(base: pd.DataFrame, td: pd.DataFrame, od: pd.DataFrame,
            reps: int) -> tuple[list[dict], dict]:
    """C1 by 2SLS with the open-data failure measure as instrument; the first stage F
    decides whether a second stage is estimated."""
    td_tx, od_tx = set(td[TX]), set(od[TX])
    size_tx = set(td.loc[td["A"] >= MIN_CALLS, TX])
    size_wk = td.loc[td["A"] >= MIN_CALLS, [TX, "date"]]
    od_in_size = size_wk.merge(od[[TX, "date"]], on=[TX, "date"])
    cov = {"td_tx": len(td_tx), "td_tx_with_od": len(td_tx & od_tx),
           "size_tx": len(size_tx), "size_tx_with_od": len(size_tx & od_tx),
           "size_tx_with_od_same_week": od_in_size[TX].nunique(),
           "size_weeks_with_od": len(od_in_size)}
    assert (cov["td_tx"], cov["td_tx_with_od"]) == (N_TD_TX, N_TD_TX_OD), cov
    log.info("C5 instrument coverage: %s", cov)
    o = od[[TX, "date", "x", "A"]].rename(columns={"x": "z", "A": "A_od"})
    m = base.merge(o, on=[TX, "date"], how="left", validate="many_to_one", indicator=True)
    no_row = (m["_merge"] == "left_only").to_numpy()
    undef = (~no_row) & m["z"].isna().to_numpy()
    acc = [{"spec": "c5", "term": "input.c1_pair_weeks", "n_obs": len(m),
            "sample": "C1 pair-weeks before singletons"},
           {"spec": "c5", "term": "excluded.no_open_data_row", "n_obs": int(no_row.sum()),
            "sample": "transmitter without open-data server calls in the week"},
           {"spec": "c5", "term": "excluded.instrument_undefined", "n_obs": int(undef.sum()),
            "sample": "open-data failure share undefined or 1"}]
    acc += [{"spec": "c5", "term": f"coverage.{k}", "n_obs": v,
             "sample": "transmitters (or transmitter-weeks) with the instrument"}
            for k, v in cov.items()]
    log.info("C5 sample: %d pair-weeks without an open-data row, %d with z undefined",
             int(no_row.sum()), int(undef.sum()))
    d = m[~no_row & ~undef].drop(columns="_merge").reset_index(drop=True)
    d, n1 = drop_singletons(d, PAIR_FE)
    acc.append({"spec": "c5", "term": "excluded.singletons", "n_obs": n1,
                "sample": "singletons of the pair or receiver-by-week effects"})
    b, se = fit(d, "x", ["z"], PAIR_FE, "C5 first stage")
    F = float((b[0] / se[0]) ** 2)
    yy, X, gc = _prep8(d, "x", ["z"], PAIR_FE, TX)
    b1, se1 = _ols_cluster(yy, X, gc)
    log.info("C5 first stage: coef %.4f (se %.4f), F %.3f (G/(G-1) only: %.3f); %d obs, "
             "%d pairs, %d tx", b[0], se[0], F, float((b1[0] / se1[0]) ** 2), len(d),
             d["pair"].nunique(), d[TX].nunique())
    s = "C1 pair-weeks with the open-data instrument (first stage)"
    stop = F < F_MIN
    st = f"stopped: first-stage F below {F_MIN:g}, no second stage" if stop else "ok"
    rows = [row("c5", "first_stage_coef", b[0], se[0], None, "", d, s, st),
            row("c5", "first_stage_f", F, np.nan, None, "", d, s, st)]
    # for information: the instrument from open-data weeks with 100,000 calls or more
    dl, _ = drop_singletons(d[d["A_od"] >= MIN_CALLS], PAIR_FE)
    if len(dl) and dl[TX].nunique() > 1:
        bl, sel = fit(dl, "x", ["z"], PAIR_FE, "C5 first stage, large open-data weeks")
        rows.append(row("c5", "first_stage_f_od_size", float((bl[0] / sel[0]) ** 2), np.nan,
                        None, "", dl, "as C5, open-data weeks with 100,000 calls or more",
                        "information only"))
        log.info("C5 first stage on open-data weeks >= 100,000 calls: F %.3f, %d obs, %d tx",
                 rows[-1]["b"], len(dl), dl[TX].nunique())
    if stop:
        log.info("C5 stops: first-stage F %.3f < %g, no second stage, no C5 theta keys",
                 F, F_MIN)
        return rows + acc, rows[1]
    iv = pf.feols(f"ly ~ 1 | {' + '.join(PAIR_FE)} | x ~ z", data=d, vcov={"CRV1": TX})
    assert iv._N == len(d)
    ps = theta_ps(d, "ly", "x", ["z"], PAIR_FE, reps, "C5 (Anderson-Rubin)", z="z")
    rows.append(row("c5", "theta", float(iv.coef()["x"]), float(iv.se()["x"]), ps,
                    "theta=0,0.5,1 (bootstrap Anderson-Rubin)", d, s))
    log.info("C5: theta %.4f, AR p %.4f / %.4f / %.4f", rows[-1]["b"], ps["p_boot"],
             ps["p_boot_half"], ps["p_boot_one"])
    return rows + acc, rows[1]


# --------------------------------------------------------------------------- outputs
def dist_rows(v: dict) -> list[dict]:
    s = (f"transmitter-weeks with at least {MIN_CALLS:,} transactional-data server calls")
    out = []
    for term in ("p10", "p50", "p90", "mean", "sd_within", "sd_within_pooled",
                 "sd_within_mean"):
        n, ntx = (v["n26"], v["n_tx26"]) if term.startswith("sd") else (v["n"], v["n_tx"])
        out.append({"spec": "fail", "term": term, "b": v[term], "n_obs": n, "n_tx": ntx,
                    "sample": s + (f", transmitters with {MIN_WEEKS_SD}+ such weeks"
                                   if term.startswith("sd") else "")})
    out.append({"spec": "fail", "term": "n_flagged", "b": v["n_flagged"],
                "n_obs": v["n"], "n_tx": v["n_flagged_tx"], "sample": s + ", f >= 0.9"})
    out.append({"spec": "fail", "term": "n_f_one", "b": v["n_f_one"], "n_obs": v["n"],
                "sample": s + ", f = 1"})
    return out


def finish_frame(rows: list[dict]) -> pd.DataFrame:
    res = pd.DataFrame(rows).reindex(columns=OUT_COLS)
    for c in ("n_obs", "n_pairs", "n_rx", "n_tx", "descriptive_only"):
        res[c] = pd.to_numeric(res[c]).round().astype("Int64")
    for c in ("b", "se", "p_boot", "p_boot_half", "p_boot_one"):
        res[c] = res[c].astype(float)
    for c in ("nulls", "sample", "status"):
        res[c] = res[c].fillna("").astype(str)
    assert not res.duplicated(["spec", "term"]).any(), "duplicate result rows"
    return res


def pick(res: pd.DataFrame, spec: str, term: str) -> pd.Series | None:
    r = res[(res["spec"] == spec) & (res["term"] == term)]
    return None if r.empty else r.iloc[0]


def table(res: pd.DataFrame, reps: int) -> tuple[pd.DataFrame, str]:
    """The paper fragment (B2): C1 and C1 trim (theta with stars, p-values against 0, 0.5
    and 1) and C4 (current week, sum of lags 1 to 4 and sum of leads 1 to 4, each with
    stars and its p-value against 0), then observations, pairs, receivers, transmitters."""
    cols = {"c1": pick(res, "c1", "theta"), "c1t": pick(res, "c1_trim", "theta"),
            "c4": pick(res, "c4", "x")}
    assert all(r is not None for r in cols.values()), "a column of the D2 table is missing"
    blank = {k: "" for k in cols}
    rows = [{"Row": ROW_CUR, **{k: sty_coef(r["b"], r["p_boot"]) for k, r in cols.items()}}]
    for pc, lab in ROW_P.items():
        rows.append({"Row": lab, **{k: sty_p(r[pc]) if k != "c4" or pc == "p_boot" else ""
                                    for k, r in cols.items()}})
    for term, lab in ROW_SUM.items():
        r = pick(res, "c4", term)
        rows.append({"Row": lab, **blank, "c4": sty_coef(r["b"], r["p_boot"])})
        rows.append({"Row": "", **blank, "c4": sty_p(r["p_boot"])})
    for lab, k in (("Observations", "n_obs"), ("Pairs", "n_pairs"), ("Receivers", "n_rx"),
                   ("Transmitters", "n_tx")):
        rows.append({"Row": lab, **{c: sty_n(r[k]) for c, r in cols.items()}})
    return (pd.DataFrame(rows, columns=["Row", "c1", "c1t", "c4"]),
            NOTE.format(reps=f"{reps:,}"))


def key_rows(res: pd.DataFrame, v: dict) -> list[dict]:
    out = []

    def add(k, val, kind):
        if val is not None and pd.notna(val) and np.isfinite(float(val)):
            out.append({"key": f"net.demand.td.cost.{k}", "value": float(val), "kind": kind,
                        "source": SOURCE})

    for tag, spec in (("c1", "c1"), ("c1_trim", "c1_trim"), ("c3", "c3"), ("c5", "c5")):
        r = pick(res, spec, "theta")
        if r is None:
            continue
        add(f"{tag}.theta.b", r["b"], "real")
        for pc in NULLS:
            add(f"{tag}.theta.{pc}", r[pc], "real")
    add("c5.first_stage_f", pick(res, "c5", "first_stage_f")["b"], "real")
    for tag, term in (("cur", "x"), ("lag_sum", "lag_sum"), ("lead_sum", "lead_sum")):
        r = pick(res, "c4", term)                     # B2: the distributed lag (C4)
        add(f"c4.{tag}.b", r["b"], "real")
        add(f"c4.{tag}.p_boot", r["p_boot"], "real")
    for q in ("p10", "p50", "p90", "sd_within"):
        add(f"fail.{q}", v[q], "share")
    c1 = pick(res, "c1", "theta")
    for k in ("n_obs", "n_tx", "n_pairs", "n_rx"):
        add(k, c1[k], "count")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot-reps", type=int, default=REPS,
                    help=f"wild cluster bootstrap draws (default {REPS})")
    args = ap.parse_args()
    lg = setup_logging("net_18_demand_cost")
    route_logs(lg)
    assert (REPS, SEED) == (BOOT_REPS, BOOT_SEED) == (999, 42)
    assert net_asof.NET_ASOF == "2026-06-26"
    t0 = time.time()
    log.info("net_18_demand_cost: start (NET_ASOF %s, %d bootstrap draws, seed %d)",
             net_asof.NET_ASOF, args.boot_reps, BOOT_SEED)

    td, od = status_panel(TD), status_panel(OD)
    assert not td["neg"].any(), "negative transactional-data status count"
    v = fail_dist(td)
    pw = pair_week()
    assert len(pw) == N_PAIR_WEEK and int((pw["y_data"] == 0).sum()) == N_NO_DATA, \
        f"pair_week() changed: {len(pw)} rows, {int((pw['y_data'] == 0).sum())} with y 0"
    check_pair_sum(pw, td)
    base, acc = c1_base(pw, td)

    rows = dist_rows(v) + acc
    r, c1 = pair_spec("c1", base, args.boot_reps,
                      "pair-weeks: data calls > 0, size rule, finite x")
    rows += r
    trim = base[~base["flag"]]
    rows.append({"spec": "c1_trim", "term": "excluded.flagged", "n_obs": len(base) - len(trim),
                 "sample": f"pair-weeks in transmitter-weeks with f >= {FLAG_F}"})
    r, _ = pair_spec("c1_trim", trim, args.boot_reps, "C1 without transmitter-weeks with "
                     f"f >= {FLAG_F}")
    rows += r
    r, c3 = tw_specs(td, args.boot_reps)
    rows += r
    rows += agg_spec(base, args.boot_reps, c3)
    rows += c4_spec(base, td, args.boot_reps)
    r, _ = c5_spec(base, td, od, args.boot_reps)
    rows += r

    res = finish_frame(rows)
    boot_cols = res.loc[res["nulls"] != "", ["p_boot"]]
    assert np.isfinite(boot_cols.to_numpy(float)).all(), "a tested row has no bootstrap p"
    atomic_write_outputs(res, PROC, NAME, sort_cols=["spec", "term"], log=log)
    kk = write_keys(key_rows(res, v), f"{NAME}_keys", log)
    for k in kk.itertuples(index=False):
        log.info("key %-45s %12.6g %s", k.key, k.value, k.kind)
    t, note = table(res, args.boot_reps)
    write_fragment(t, NAME, TITLE, note,          # float: make_network_report.TABLE_FLOAT
                   {"width": "2.3cm", "header": HEAD, "rpad": "0.8em"},
                   "net_18_demand_cost.py")
    log.info("net_18_demand_cost: done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
