"""net_17_demand_mix.py — information mix by receiver (D1, exploratory), and the pair-week
data calls that D2 and D3 use.

Author: Pedro Feijo de Moraes

Handoff 2026-12-05 (demand for information), D1: at the same transmitter in the same
quarter, do receivers ask for different data? Exploratory; nothing enters the paper until
Pedro decides.

What the mix is (handoff Section 6, kept visible): it combines how often a receiver calls
each data type with which permissions its consents carry. Both are choices of the
receiver, and they are not separated here. theta assumes that the customers who consent at
a transmitter hold the same products whatever the receiver; selection of customers by
receiver is in theta.

Data. processed/of_pair_api_week, transactional data, paper sample (NET_ASOF 2026-06-26),
self pairs out. Pair calls are raw: failed calls are included (checked in D0: the pair
panel sums to of_org_week, which is the 200 plus 500 total of of_org_status_week). The
consent-management families (consents, resources) are not data calls. The other 13
families are, and their sum by pair and week is the pair's data calls y_ijt (D2, D3).
Twelve of them map to five categories; exchanges (0.03 percent of calls) is in y_ijt but
in no category:

    accounts      accounts
    cards         credit-cards-accounts
    credit        loans, financings, unarranged-accounts-overdraft, invoice-financings
    investments   bank-fixed-incomes, credit-fixed-incomes, variable-incomes,
                  treasure-titles, funds
    registration  customers

y_ijgq is the pair's calls on category g in quarter q (a week belongs to the quarter of
its date). Pair-quarters with positive calls in at least two categories are kept, with
all five category rows (zeros inside a pair-quarter are kept).

Specifications (PPML, Santos Silva and Tenreyro 2006):
    M1  E[y_ijgq] = exp(mu_ijq + alpha_igq + sum_b sum_g theta_bg 1{j in b} 1{g}).
        mu_ijq (pair by quarter) absorbs the unobserved consents on the pair; with it the
        Poisson likelihood is the multinomial likelihood of category shares within the
        pair-quarter. alpha_igq (transmitter by category by quarter) absorbs what the
        customers of i hold and any limit i applies. theta_bg: bloc b (big five, the two
        digital entrants, aggregators; make_network_report BIG5, DIGITAL2, AGGREGATORS by
        the name rule of net_10) against the other receivers, category g against
        accounts. Twelve coefficients.
    M2  receiver by category effects delta_jg instead of the bloc terms (accounts the
        base category), normalized to mean zero across receivers within each category,
        standard errors clustered on transmitters. Descriptive, no stars.
    M3  M1 plus credit intensity of j (net_15_consent_lending: credit_net / total_assets
        of the prudential conglomerate, 2022Q4) times the credit and the cards category,
        on the receivers with a credit value, standardized across the receivers of the
        estimation sample (one value each, net_15._z). Descriptive only below 20 receivers.
    Decomposition: s_ijgq = log(y_ijgq / y_ij,accounts,q) on pair-quarters where both are
        positive; shares of variance explained by transmitter-category-quarter effects
        alone, receiver-category effects alone, and both.

Inference: the wild score bootstrap of Kline and Santos (2012) with receivers as
clusters, null imposed, Rademacher weights, 999 draws, seed 42:
net_7c_gravity_boot.score_boot_p, whose receiver-clustered value is used.

Checks: the M1 dimensions (rows = 5 x pair-quarters, one mu level per pair-quarter, at
most 89 x 5 x 14 alpha levels, 3 x 4 theta); each bloc shares transmitter-quarters with
the base group; the PPML converges; the fitted pair-quarter totals equal the observed ones
and the implied shares sum to one; scikit-learn's Poisson regression (Newton-Cholesky,
explicit sparse dummies) reproduces M1 on a 10 percent sample of pairs to four decimals
(the cross_library_check pattern of net_7_gravity). For the second fit, rows alone in a
fixed-effect cell are dropped iteratively from that sample before both fits (they are
fitted exactly by their own dummy and carry no information on theta), and one
transmitter-category-quarter dummy per connected component of the fixed-effect graph is
dropped so that the design has full rank. (statsmodels' GLM was tried first: on an
earlier design it failed with an overflow in exp and NaN weights, and on this design,
3,457 rows by 1,532 columns, it had not finished when it was stopped.)

The bootstrap jobs run in --workers processes (default 4); each job seeds its own
generator, so the p-values do not depend on the number of workers.

Outputs (paths.PROCESSED): net_demand_mix (long: spec, term, group, group_name, category,
b, se, p_boot, n_obs, n_pairs, n_rx, n_tx, descriptive_only, status), net_demand_mix_keys
(key, value, kind, source); Drafts tables/net_demand_mix.tex, the appendix table (Round 2,
B3, 2026-12-07: Panel A the M1 bloc coefficients, Panel B the decomposition, pooled over the
four categories, in percent, with the number of log ratios); figures/demand_mix_delta.png
(report figure, not figures/paper/).

    python Open_Finance_Competition/net_17_demand_mix.py [--boot-reps 999]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from logging.handlers import RotatingFileHandler
from pathlib import Path

os.environ["NET_ASOF"] = "2026-06-26"                 # the paper sample (as net_15)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Open_Finance_Debt"))
sys.path.insert(0, str(HERE))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from utils import paths                               # noqa: E402
from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_asof                                       # noqa: E402

PROC = paths.PROCESSED
DRAFTS = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition"
TABLES = DRAFTS / "tables"
FIG = DRAFTS / "figures"
TD = "transactional-data"
REPS, SEED, MIN_RX = 999, 42, 20
KEY_COLS = ["key", "value", "kind", "source"]

CATS = ["accounts", "cards", "credit", "investments", "registration"]
NONBASE = CATS[1:]
FAMILY_CAT = {
    "accounts": "accounts",
    "credit-cards-accounts": "cards",
    "loans": "credit", "financings": "credit", "unarranged-accounts-overdraft": "credit",
    "invoice-financings": "credit",
    "bank-fixed-incomes": "investments", "credit-fixed-incomes": "investments",
    "variable-incomes": "investments", "treasure-titles": "investments",
    "funds": "investments",
    "customers": "registration",
}
CONSENT_MGMT = ("consents", "resources")              # not data calls
OUTSIDE = ("exchanges",)                              # data calls in no category
BLOCS = ["big5", "digital2", "agg"]
BLOC_LABEL = {"big5": "Big five banks", "digital2": "Two digital entrants",
              "agg": "Aggregators", "other": "Other receivers"}

log = logging.getLogger("net_17_demand_mix")


def setup_logging(name: str) -> logging.Logger:
    """File and console logging in the net_7c style; returns the named logger."""
    paths.ensure_dirs()
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / f"{name}.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    lg.handlers[:] = [fh, ch]
    return lg


# --------------------------------------------------------------------------- shared data
def load_pair_api() -> pd.DataFrame:
    """of_pair_api_week: transactional data, paper sample, self pairs out.

    Dates become ISO strings so that net_asof.apply can cut them (the parquet stores
    datetime.date objects)."""
    d = pd.read_parquet(PROC / "of_pair_api_week.parquet")
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d = net_asof.apply("of_pair_api_week", d, log)
    d = d[(d["phase"] == TD) & (d["transmitter_id"] != d["receiver_id"])].copy()
    fam = set(d["api_id"].unique())
    known = set(FAMILY_CAT) | set(CONSENT_MGMT) | set(OUTSIDE)
    assert fam == known, f"transactional API families changed: {sorted(fam ^ known)}"
    assert d["date"].max() <= net_asof.NET_ASOF
    return d


def pair_week(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per pair and week with a row in of_pair_api_week.

    Columns: transmitter_id, transmitter, receiver_id, receiver, date, y_<category> for
    the five categories, y_exchanges, y_consent (consent management), y_data (the 13
    data families: the five categories plus exchanges). Raw calls. A pair-week with
    consent-management calls only stays in, with y_data 0 (flagged, never dropped)."""
    if d is None:
        d = load_pair_api()
    col = d["api_id"].map(FAMILY_CAT).radd("y_")
    col = col.where(~d["api_id"].isin(CONSENT_MGMT), "y_consent")
    col = col.where(~d["api_id"].isin(OUTSIDE), "y_exchanges")
    assert col.notna().all()
    k = ["transmitter_id", "receiver_id", "date"]
    w = (d.assign(col=col).pivot_table(index=k, columns="col", values="total",
                                       aggfunc="sum", fill_value=0)
         .reset_index())
    w.columns.name = None
    ycols = [f"y_{c}" for c in CATS] + ["y_exchanges", "y_consent"]
    for c in ycols:
        if c not in w.columns:
            w[c] = 0
    w["y_data"] = w[[f"y_{c}" for c in CATS] + ["y_exchanges"]].sum(axis=1)
    names = d.groupby(["transmitter_id", "receiver_id"], as_index=False)[
        ["transmitter", "receiver"]].first()
    w = w.merge(names, on=["transmitter_id", "receiver_id"], how="left",
                validate="many_to_one")
    tot = float(d["total"].sum())
    assert abs(float(w[ycols].to_numpy().sum()) - tot) <= 1e-9 * tot, \
        "pair-week columns do not add up to the pair-API total"
    return w[["transmitter_id", "transmitter", "receiver_id", "receiver", "date"]
             + [f"y_{c}" for c in CATS] + ["y_exchanges", "y_consent", "y_data"]]


def bloc_of(names: pd.Series) -> pd.Series:
    """Receiver bloc by the name rule of net_10_consent_panel (make_network_report lists)."""
    from make_network_report import AGGREGATORS, BIG5, DIGITAL2
    up = names.astype(str).str.upper()
    out = np.select([up.isin(BIG5), up.isin(DIGITAL2),
                     up.str.contains("|".join(AGGREGATORS), na=False)],
                    ["big5", "digital2", "agg"], default="other")
    return pd.Series(out, index=names.index)


def check_blocs(rx: pd.DataFrame) -> None:
    """The name rule must give net_consent_rx_week's bloc for every receiver in both."""
    p = pd.read_parquet(PROC / "net_consent_rx_week.parquet", columns=["org_id", "bloc"])
    ref = p.drop_duplicates("org_id").set_index("org_id")["bloc"]
    m = rx.set_index("receiver_id")["bloc"]
    both = m.index.intersection(ref.index)
    bad = [o for o in both if m[o] != ref[o]]
    assert not bad, f"bloc rule disagrees with net_consent_rx_week for {bad}"
    log.info("check OK: blocs agree with net_consent_rx_week on %d receivers", len(both))


# --------------------------------------------------------------------------- shared output
def write_fragment(df: pd.DataFrame, name: str, caption: str, note: str, layout: dict,
                   producer: str) -> Path:
    """Write Drafts tables/<name>.tex with make_network_report's writer, so the fragment
    follows the global table style and the citation rule (R1: no plain author-year
    citation, every key in References.bib). Only the first header line changes, to
    name the script that produced it, and rows marked with SPAN print one cell across the
    numeric columns (span_cells). The report's own table list is left untouched."""
    import make_network_report as mnr
    saved = list(mnr.TEX_TABLES)
    mnr.TEX_TABLES[:] = []
    try:
        mnr.register_tex(df, name, caption, note, layout)
        with tempfile.TemporaryDirectory() as tmp:
            mnr.write_tex_tables(Path(tmp))
            tex = (Path(tmp) / f"{name}.tex").read_text(encoding="utf-8")
    finally:
        mnr.TEX_TABLES[:] = saved
    head = "% Generated by Open_Finance_Competition/make_network_report.py --tex\n"
    assert tex.startswith(head), "the report's fragment header changed"
    tex = f"% Generated by Open_Finance_Competition/{producer}\n" + span_cells(tex[len(head):])
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / f"{name}.tex"
    tmp_path = TABLES / f"{name}.tex.tmp"
    tmp_path.write_text(tex, encoding="utf-8")
    os.replace(tmp_path, out)
    log.info("wrote %s", out)
    return out


def write_keys(rows: list[dict], name: str, lg: logging.Logger | None = None) -> pd.DataFrame:
    """Key file (key, value, kind, source) for make_network_report's demand block."""
    kk = pd.DataFrame(rows, columns=KEY_COLS)
    assert kk["key"].is_unique, "duplicate paper-number keys"
    assert kk["key"].str.startswith("net.demand.td.").all()
    assert np.isfinite(kk["value"].astype(float)).all(), "a key has no finite value"
    atomic_write_outputs(kk, PROC, name, sort_cols=["key"], log=lg or log)
    return kk


# --------------------------------------------------------------------------- D1 frame
def quarter_of(date: pd.Series) -> pd.Series:
    """'2023Q1' labels: a week belongs to the quarter that contains its date."""
    return pd.PeriodIndex(pd.to_datetime(date), freq="Q").astype(str)


def mix_frame(pw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Long pair x category x quarter frame of M1 (zeros kept inside a pair-quarter)."""
    pw = pw.assign(q=quarter_of(pw["date"]))
    ycols = [f"y_{c}" for c in CATS]
    a = pw.groupby(["transmitter_id", "receiver_id", "q"], as_index=False)[ycols].sum()
    npos = (a[ycols] > 0).sum(axis=1)
    info = {"pq_all": len(a), "pq_kept": int((npos >= 2).sum()),
            "pq_one_category": int((npos == 1).sum()), "pq_none": int((npos == 0).sum())}
    a = a[npos >= 2].reset_index(drop=True)
    long = a.melt(id_vars=["transmitter_id", "receiver_id", "q"], value_vars=ycols,
                  var_name="cat", value_name="y")
    long["cat"] = long["cat"].str[2:]
    names = pw.groupby("receiver_id")["receiver"].first()
    long["receiver"] = long["receiver_id"].map(names)
    long["bloc"] = bloc_of(long["receiver"])
    long["pq"] = pd.factorize(long["transmitter_id"] + "|" + long["receiver_id"] + "|"
                              + long["q"])[0]
    long["tgq"] = pd.factorize(long["transmitter_id"] + "|" + long["cat"] + "|"
                               + long["q"])[0]
    long["pair"] = long["transmitter_id"] + "|" + long["receiver_id"]
    long["y"] = long["y"].astype(float)
    return long.sort_values(["pq", "cat"]).reset_index(drop=True), info


FE_MIX = "pq + tgq"
SRC = "net_17_demand_mix (paper sample, to 2026-06-26; exploratory D1)"
OUT_COLS = ["spec", "term", "group", "group_name", "category", "b", "se", "p_boot",
            "n_obs", "n_pairs", "n_rx", "n_tx", "descriptive_only", "status"]


def theta_name(b: str, g: str) -> str:
    return f"th_{b}_{g}"


def add_theta(long: pd.DataFrame) -> list[str]:
    """Bloc by category indicators (base: other receivers, accounts)."""
    terms = []
    for b in BLOCS:
        for g in NONBASE:
            t = theta_name(b, g)
            long[t] = ((long["bloc"] == b) & (long["cat"] == g)).astype(float)
            terms.append(t)
    return terms


def check_dimensions(long: pd.DataFrame, n_pq: int) -> dict:
    """The handoff's dimension check, before estimating."""
    n_tx = long["transmitter_id"].nunique()
    n_q = long["q"].nunique()
    assert len(long) == len(CATS) * n_pq, "rows are not 5 x pair-quarters"
    assert long.groupby("pq")["cat"].nunique().eq(len(CATS)).all()
    assert long["pq"].nunique() == n_pq, "mu does not have one level per pair-quarter"
    n_alpha = long["tgq"].nunique()
    assert n_alpha <= 89 * len(CATS) * 14 and n_alpha <= n_tx * len(CATS) * n_q
    # theta_bg is identified only if each bloc shares transmitter-quarters with the base
    tq = long.drop_duplicates(["transmitter_id", "q", "receiver_id"])
    has = tq.groupby(["transmitter_id", "q"])["bloc"].agg(set)
    share = {b: int(has.map(lambda s, b=b: b in s and "other" in s).sum()) for b in BLOCS}
    for b, n in share.items():
        assert n > 0, f"bloc {b} shares no transmitter-quarter with the other receivers"
    log.info("M1 dimensions: %d rows = 5 x %d pair-quarters; mu %d levels; alpha %d levels "
             "(bound %d); theta 3 x 4; transmitter-quarters shared with the base group: %s",
             len(long), n_pq, n_pq, n_alpha, 89 * 5 * 14, share)
    return {"n_alpha": n_alpha, "shared_tq": share}


def _fit_pois(fml: str, data: pd.DataFrame, vcov):
    """pyfixest PPML with both separation checks; refuses a fit that did not converge.

    pyfixest stops IRLS when the deviance changes by less than iwls_tol relative to its
    level (default 1e-8). The deviance here is dominated by pairs with billions of calls,
    so at the defaults pair-quarters of a few calls end up to 9 percent off their
    first-order condition (theta moves by less than 1e-12). The tolerances below make the
    condition hold in every pair-quarter (check_fitted)."""
    import pyfixest as pf
    fit = pf.fepois(fml, data=data, vcov=vcov, separation_check=["fe", "ir"],
                    iwls_tol=1e-14, iwls_maxiter=1000, fixef_tol=1e-13)
    # pyfixest 0.40.1 sets _convergence only on fits that converged (convergence, without
    # the underscore, stays False): a missing attribute means no convergence
    assert bool(getattr(fit, "_convergence", False)), f"PPML did not converge: {fml[:80]}"
    return fit


def _sample_counts(est: pd.DataFrame) -> dict:
    return {"n_obs": len(est), "n_pairs": est["pair"].nunique(),
            "n_rx": est["receiver_id"].nunique(), "n_tx": est["transmitter_id"].nunique()}


def check_fitted(fit, est: pd.DataFrame) -> None:
    """PPML first-order condition for mu_ijq: fitted pair-quarter totals equal the observed
    ones, so the implied category shares sum to one in every pair-quarter."""
    mu = np.asarray(fit._Y_hat_response, dtype=float).ravel()
    assert len(mu) == len(est)
    g = est.assign(mu=mu).groupby("pq")
    tot_y, tot_mu = g["y"].sum(), g["mu"].sum()
    rel = float(np.max(np.abs(tot_mu - tot_y) / tot_y.clip(lower=1.0)))
    assert rel < 1e-6, f"fitted pair-quarter totals miss the observed ones by {rel:.2e}"
    shares = est.assign(s=mu / g["mu"].transform("sum")).groupby("pq")["s"].sum()
    assert np.allclose(shares, 1.0, atol=1e-10)
    log.info("check OK: fitted pair-quarter totals equal observed (max rel %.1e); implied "
             "shares sum to one in %d pair-quarters", rel, len(shares))


def _boot_job(job: tuple) -> tuple[str, tuple[float, float, str]]:
    """One wild score bootstrap (module level so worker processes can run it). Each job
    seeds its own generator, so the result does not depend on the number of workers."""
    est, keep, term, reps = job
    import net_7c_gravity_boot as gb
    return term, gb.score_boot_p(est, "y", keep, term, FE_MIX, reps, SEED)


def boot_many(est: pd.DataFrame, keep: list[str], terms: list[str], reps: int,
              workers: int) -> dict[str, tuple[float, float, str]]:
    """score_boot_p for several terms, in worker processes when workers > 1."""
    jobs = [(est, keep, t, reps) for t in terms]
    if workers <= 1 or len(jobs) == 1:
        return dict(map(_boot_job, jobs))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        return dict(ex.map(_boot_job, jobs))


def m1(long: pd.DataFrame, reps: int, workers: int = 1) -> tuple[list[dict], dict]:
    """Blocs (M1): PPML with pair-quarter and transmitter-category-quarter effects; wild
    score bootstrap on receivers for each theta_bg."""
    terms = add_theta(long)
    fit = _fit_pois(f"y ~ {' + '.join(terms)} | {FE_MIX}", long, {"CRV1": "receiver_id"})
    est = fit._data.reset_index(drop=True)
    assert len(est) == int(fit._N)
    coef, se = fit.coef(), fit.se()
    keep = [str(t) for t in coef.index]
    missing = [t for t in terms if t not in keep]
    assert not missing, f"M1 dropped terms {missing}"
    check_fitted(fit, est)
    cnt = _sample_counts(est)
    log.info("M1: %d of %d rows kept by the separation checks; %s", len(est), len(long), cnt)
    boots = boot_many(est, keep, terms, reps, workers)
    rows = []
    for b in BLOCS:
        n_b = est.loc[est["bloc"] == b, "receiver_id"].nunique()
        for g in NONBASE:
            t = theta_name(b, g)
            p_tx, p_rx, status = boots[t]
            desc = int(cnt["n_rx"] < MIN_RX)
            rows.append({"spec": "M1", "term": "theta", "group": b,
                         "group_name": BLOC_LABEL[b], "category": g,
                         "b": float(coef[t]), "se": float(se[t]),
                         "p_boot": np.nan if desc else p_rx, **cnt,
                         "descriptive_only": desc,
                         "status": f"{status}; {n_b} receivers in the bloc"})
            log.info("M1 theta %-8s %-12s b=%+.4f se=%.4f p_boot(rx)=%.3f [tx %.3f] %s",
                     b, g, coef[t], se[t], p_rx, p_tx, status)
    return rows, cnt


def m2(long: pd.DataFrame) -> list[dict]:
    """Receiver by category effects (M2), normalized to mean zero across receivers within
    each category; standard errors clustered on transmitters. Descriptive.

    A receiver with no calls on a category anywhere in the sample has delta = minus
    infinity: the cell is separated. pyfixest's iterative-rectifier check does not converge
    on this design and leaves such cells in, where the estimate stops between -13 and -25
    with a meaningless standard error. Their rows (all zero) are left out before the fit,
    the usual treatment of separated observations, which leaves the other estimates
    unchanged; the cells are flagged as not identified and stay out of the normalization
    and of delta_sd."""
    rx = long.groupby("receiver_id").agg(n=("pq", "nunique"), name=("receiver", "first"),
                                         bloc=("bloc", "first"))
    pos = long[long["y"] > 0].groupby("receiver_id")["cat"].nunique()
    full = rx[pos.reindex(rx.index).fillna(0).eq(len(CATS))]
    ref = full["n"].idxmax()                     # reference: calls on every category
    others = [j for j in rx.index if j != ref]
    idx = {j: k for k, j in enumerate(rx.index)}
    tot = long.groupby(["receiver_id", "cat"])["y"].sum()
    sep = {(j, g) for j in others for g in NONBASE if float(tot.get((j, g), 0.0)) == 0.0}
    out_rows = pd.MultiIndex.from_arrays([long["receiver_id"], long["cat"]]).isin(list(sep))
    base = long.loc[~out_rows]
    assert float(long.loc[out_rows, "y"].sum()) == 0.0
    log.info("M2: %d separated receiver-category cells (no calls in the sample); %d zero "
             "rows left out", len(sep), int(out_rows.sum()))
    cols = {}
    for j in others:
        for g in NONBASE:
            if (j, g) not in sep:
                c = f"d{idx[j]}_{g}"
                cols[c] = ((base["receiver_id"] == j) & (base["cat"] == g)).astype(float)
    d = pd.concat([base, pd.DataFrame(cols, index=base.index)], axis=1)
    fit = _fit_pois(f"y ~ {' + '.join(cols)} | {FE_MIX}", d, {"CRV1": "transmitter_id"})
    names = [str(c) for c in fit._coefnames]
    V = np.asarray(fit._vcov, dtype=float)
    b = np.asarray(fit.coef().reindex(names), dtype=float)
    est = fit._data
    cnt = _sample_counts(est)
    rows = []
    for g in NONBASE:
        ident = [ref] + [j for j in others if f"d{idx[j]}_{g}" in names]
        n = len(ident)
        A = np.zeros((n, len(names)))
        for r, j in enumerate(ident):
            if j != ref:
                A[r, names.index(f"d{idx[j]}_{g}")] += 1.0
            for k in ident:
                if k != ref:
                    A[r, names.index(f"d{idx[k]}_{g}")] -= 1.0 / n
        dn = A @ b
        sn = np.sqrt(np.maximum(np.diag(A @ V @ A.T), 0.0))
        assert abs(float(dn.mean())) < 1e-9
        for r, j in enumerate(ident):
            rows.append({"spec": "M2", "term": "delta", "group": j,
                         "group_name": rx.loc[j, "name"], "category": g,
                         "b": float(dn[r]), "se": float(sn[r]), "p_boot": np.nan, **cnt,
                         "descriptive_only": 1,
                         "status": f"bloc {rx.loc[j, 'bloc']}"
                                   + ("; reference receiver of the fit" if j == ref else "")})
        for j in others:
            if j not in ident:
                why = ("no calls on the category in the sample: separated, delta is minus "
                       "infinity" if (j, g) in sep else "dropped by the estimator")
                rows.append({"spec": "M2", "term": "delta", "group": j,
                             "group_name": rx.loc[j, "name"], "category": g, "b": np.nan,
                             "se": np.nan, "p_boot": np.nan, **cnt, "descriptive_only": 1,
                             "status": f"bloc {rx.loc[j, 'bloc']}; not identified ({why})"})
        log.info("M2 %-12s %d receivers identified, sd %.3f", g, n, float(np.std(dn)))
    return rows


def m3(long: pd.DataFrame, reps: int, workers: int = 1) -> list[dict]:
    """M1 plus credit intensity x {credit, cards}, receivers with a credit value."""
    ch = pd.read_parquet(PROC / "net_consent_lending_chars.parquet")
    credit = ch.set_index("org_id")["credit"].dropna()
    d = long[long["receiver_id"].isin(credit.index)].copy()
    v = credit.reindex(d["receiver_id"].unique())
    z = (credit - v.mean()) / v.std(ddof=0)           # net_15._z: one value per receiver
    terms = [t for t in add_theta(d) if d[t].any()]
    inter = []
    for g in ("credit", "cards"):
        c = f"cx_{g}"
        d[c] = d["receiver_id"].map(z) * (d["cat"] == g)
        inter.append(c)
    fit = _fit_pois(f"y ~ {' + '.join(terms + inter)} | {FE_MIX}", d,
                    {"CRV1": "receiver_id"})
    est = fit._data.reset_index(drop=True)
    coef, se = fit.coef(), fit.se()
    keep = [str(t) for t in coef.index]
    cnt = _sample_counts(est)
    desc = int(cnt["n_rx"] < MIN_RX)
    boots = {} if desc else boot_many(est, keep, inter, reps, workers)
    rows = []
    for c, g in zip(inter, ("credit", "cards")):
        p_rx, status = np.nan, "descriptive only (fewer than 20 receivers)"
        if not desc:
            _, p_rx, status = boots[c]
        rows.append({"spec": "M3", "term": "credit_x", "group": "all", "group_name":
                     "credit intensity (standardized)", "category": g,
                     "b": float(coef[c]), "se": float(se[c]), "p_boot": p_rx, **cnt,
                     "descriptive_only": desc,
                     "status": f"{status}; {len(credit)} receivers with a credit value, "
                               f"{cnt['n_rx']} in the estimation sample"})
        log.info("M3 credit x %-7s b=%+.4f se=%.4f p_boot=%.3f (%d receivers)", g, coef[c],
                 se[c], p_rx, cnt["n_rx"])
    return rows


def decomposition(long: pd.DataFrame) -> list[dict]:
    """Variance shares of s_ijgq = log(y_g / y_accounts) explained by transmitter-category-
    quarter effects, receiver-category effects, and both (R-squared of each projection)."""
    from net_7_gravity import _demean_n
    w = long.pivot_table(index=["pq", "transmitter_id", "receiver_id", "q"],
                         columns="cat", values="y").reset_index()
    parts = []
    for g in NONBASE:
        ok = (w[g] > 0) & (w["accounts"] > 0)
        parts.append(pd.DataFrame({
            "s": np.log(w.loc[ok, g]) - np.log(w.loc[ok, "accounts"]),
            "tgq": w.loc[ok, "transmitter_id"] + "|" + g + "|" + w.loc[ok, "q"],
            "rg": w.loc[ok, "receiver_id"] + "|" + g}))
    s = pd.concat(parts, ignore_index=True)
    y = s[["s"]].to_numpy(float)
    sst = float(np.sum((y - y.mean()) ** 2))
    gt, gr = pd.factorize(s["tgq"])[0], pd.factorize(s["rg"])[0]
    single = int((np.bincount(gt)[gt] == 1).sum())
    out = []
    for key, groups in (("tx", [gt]), ("rx", [gr]), ("both", [gt, gr])):
        r = _demean_n(y, groups)
        r2 = 1.0 - float(np.sum(r ** 2)) / sst
        out.append({"spec": "decomp", "term": "var_share", "group": key,
                    "group_name": {"tx": "transmitter-category-quarter effects",
                                   "rx": "receiver-category effects",
                                   "both": "both sets of effects"}[key],
                    "category": "all", "b": r2, "se": np.nan, "p_boot": np.nan,
                    "n_obs": len(s), "n_pairs": int((s["tgq"].str.split("|").str[0] + "|"
                                                     + s["rg"].str.split("|").str[0])
                                                    .nunique()),
                    "n_rx": int(s["rg"].str.split("|").str[0].nunique()),
                    "n_tx": int(s["tgq"].str.split("|").str[0].nunique()),
                    "descriptive_only": 1,
                    "status": f"{int(gt.max()) + 1} transmitter-category-quarter cells "
                              f"({single} rows in single-row cells), {int(gr.max()) + 1} "
                              "receiver-category cells"})
        log.info("decomposition %-4s R2 %.3f", key, r2)
    assert out[2]["b"] >= max(out[0]["b"], out[1]["b"]) - 1e-9
    return out


def _full_rank_dummies(a: np.ndarray, b: np.ndarray):
    """Sparse dummies of two crossed effects with one level of `b` dropped per connected
    component of the a-b graph: the two-way design then has full column rank
    (rank = levels of a + levels of b - components)."""
    from scipy.sparse import coo_matrix, csr_matrix, hstack
    from scipy.sparse.csgraph import connected_components
    n, na, nb = len(a), int(a.max()) + 1, int(b.max()) + 1
    g = coo_matrix((np.ones(n), (a, na + b)), shape=(na + nb, na + nb))
    _, comp = connected_components(g, directed=False)
    drop = pd.Series(np.arange(nb)).groupby(comp[na:]).first().to_numpy()
    col = np.full(nb, -1)
    kept = np.setdiff1d(np.arange(nb), drop)
    col[kept] = np.arange(len(kept))
    rows, cb = np.arange(n), col[b]
    Da = csr_matrix((np.ones(n), (rows, a)), shape=(n, na))
    Db = csr_matrix((np.ones(int((cb >= 0).sum())), (rows[cb >= 0], cb[cb >= 0])),
                    shape=(n, len(kept)))
    return hstack([Da, Db], format="csr")


def cross_library(long: pd.DataFrame) -> float:
    """scikit-learn's Poisson regression (Newton-Cholesky, explicit dummies) reproduces M1
    on a 10 percent sample of pairs.

    Same estimation rows as pyfixest (after its separation checks); calls are scaled to
    millions for the second fit, which leaves the theta coefficients unchanged (the
    pair-quarter effects absorb the scale)."""
    import warnings
    from scipy.sparse import csr_matrix, hstack
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import PoissonRegressor
    rng = np.random.default_rng(SEED)
    pairs = long["pair"].unique()
    pick = set(rng.choice(pairs, size=max(1, len(pairs) // 10), replace=False))
    sub = long[long["pair"].isin(pick)].copy()
    # rows alone in a fixed-effect cell are fitted exactly by their own dummy and carry no
    # information on theta: drop them iteratively (as fixest does) so the dense design of
    # the second library stays small; both libraries then fit the same rows
    n_sub = len(sub)
    while True:
        n0 = len(sub)
        for c in ("pq", "tgq"):
            sub = sub[sub.groupby(c)[c].transform("size") > 1]
        if len(sub) == n0:
            break
    log.info("cross-library sample: %d rows, %d after dropping single-row cells",
             n_sub, len(sub))
    terms = [t for t in add_theta(sub) if sub[t].any()]
    fit = _fit_pois(f"y ~ {' + '.join(terms)} | {FE_MIX}", sub, "iid")
    keep = [str(t) for t in fit.coef().index]
    est = fit._data.reset_index(drop=True)
    assert len(est) == fit._N, "pyfixest estimation rows differ from its data frame"
    D = _full_rank_dummies(pd.factorize(est["pq"])[0], pd.factorize(est["tgq"])[0])
    X = hstack([csr_matrix(est[keep].to_numpy(float)), D], format="csr")
    # unpenalized; stops when the largest gradient component of the mean half deviance
    # is below 1e-10
    reg = PoissonRegressor(alpha=0.0, fit_intercept=False, solver="newton-cholesky",
                           tol=1e-10, max_iter=500)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        reg.fit(X, est["y"].to_numpy(float) / 1e6)
    assert np.all(np.isfinite(reg.coef_)), "scikit-learn returned non-finite coefficients"
    b_sk = pd.Series(reg.coef_[:len(keep)], index=keep)
    gap = float((fit.coef()[keep] - b_sk).abs().max())
    log.info("cross-library check: %d pairs, %d rows, %d terms, %d dummies, %d Newton "
             "iterations; max |pyfixest - scikit-learn| = %.2e", len(pick), len(est),
             len(keep), D.shape[1], reg.n_iter_, gap)
    assert gap < 5e-5, f"pyfixest and scikit-learn disagree on M1 by {gap}"
    return gap


# --------------------------------------------------------------------------- outputs
def keys(res: pd.DataFrame, cnt: dict) -> list[dict]:
    out = []

    def add(k, v, kind="real"):
        if pd.notna(v):
            out.append({"key": f"net.demand.td.mix.{k}", "value": float(v), "kind": kind,
                        "source": SRC})
    for r in res[res["spec"] == "M1"].itertuples(index=False):
        add(f"theta.{r.group}.{r.category}.b", r.b)
        add(f"theta.{r.group}.{r.category}.p_boot", r.p_boot)
    for r in res[res["spec"] == "M3"].itertuples(index=False):
        add(f"credit_x.{r.category}.b", r.b)
        add(f"credit_x.{r.category}.p_boot", r.p_boot)
    dec = res[res["spec"] == "decomp"]
    for r in dec.itertuples(index=False):
        add(f"var_share.{r.group}", r.b, "share")
    assert dec["n_obs"].nunique() == 1, "the decomposition rows differ in their sample"
    add("decomp.n_cells", int(dec["n_obs"].iloc[0]), "count")
    for k in ("n_obs", "n_pairs", "n_rx", "n_tx"):
        add(k, cnt[k], "count")
    m2r = res[(res["spec"] == "M2") & res["b"].notna()]
    for g in NONBASE:
        add(f"delta_sd.{g}", float(np.std(m2r.loc[m2r["category"] == g, "b"], ddof=0)))
    return out


MIX_NOTE = (                   # B3 and T2 (the paper's terms: "type of data", blocs)
    "Panel A reports Poisson pseudo-maximum-likelihood estimates [[pcite:silva2006log]] of "
    "calls by pair, type of data, and quarter, with pair-by-quarter and "
    "transmitter-by-type-by-quarter effects. Each cell is the log difference between the "
    "bloc and the other receivers in calls on the type of data relative to account data. "
    "The blocs are the five largest banks, the two largest digital entrants, and the "
    "aggregators, and the base group is the other receivers. The cells of the two largest "
    "digital entrants rest on two receivers. Brackets give bootstrap [[math:p]]-values from "
    "a score wild bootstrap with receivers as clusters [[pcite:klinesantos2012]]. In Panel "
    "B the outcome is the log ratio of calls on a type of data to account calls within a "
    "pair-quarter, where both are positive, pooled over the four types. Each row gives the "
    "percent of its variance that the effects named explain, and the last row the number of "
    "log ratios. The mix combines how often a receiver calls each type of data with the "
    "permissions that its consents carry. Stars mark bootstrap [[math:p]]-values below "
    "0.10, 0.05 and 0.01. Source: Open Finance Brasil dashboard, author's calculations.")
# B3 (2026-12-07): the header was overfull at 1.75cm in the paper (Investments by 1.2pt,
# Registration by 2.7pt), so the columns are 2cm. T5: the float specifier comes from
# make_network_report.TABLE_FLOAT (a main-text table).
MIX_LAYOUT = {"width": "2cm", "header": {"Row": ""}, "rpad": "1.2em",
              "group": [("Type of data relative to account data", "Cards",
                         "Registration")],
              "panels": [{"cols": ["Panel"], "fmt": "\\textit{{Panel {letter}. {Panel}}}"}]}
TABLE_BLOC = {"big5": "Five largest banks", "digital2": "Two largest digital entrants",
              "agg": "Aggregators"}      # T2: the table's labels; BLOC_LABEL stays for the data
MIX_PANELS = {"A": "Log difference from the other receivers",
              "B": "Variance explained, in percent"}
SPAN = "[[span]]"          # a pooled cell, printed across the four category columns


def mix_table(res: pd.DataFrame, cnt: dict) -> pd.DataFrame:
    from make_network_report import sty_coef, sty_n, sty_p
    m = res[res["spec"] == "M1"].set_index(["group", "category"])
    heads = {"cards": "Cards", "credit": "Credit", "investments": "Investments",
             "registration": "Registration"}
    rows = []
    for b in BLOCS:
        rows.append({"Panel": MIX_PANELS["A"], "Row": TABLE_BLOC[b],
                     **{heads[g]: sty_coef(m.loc[(b, g), "b"], m.loc[(b, g), "p_boot"])
                        for g in NONBASE}})
        rows.append({"Row": "", **{heads[g]: sty_p(m.loc[(b, g), "p_boot"])
                                   for g in NONBASE}})
    for lab, k in (("Observations", "n_obs"), ("Pairs", "n_pairs"),
                   ("Receivers", "n_rx")):
        rows.append({"Row": lab, **{heads[g]: sty_n(cnt[k]) for g in NONBASE}})
    dec = res[res["spec"] == "decomp"].set_index("group")
    first = heads[NONBASE[0]]
    for i, (k, lab) in enumerate((("tx", "Transmitter-by-type-by-quarter effects alone"),
                                  ("rx", "Receiver-by-type effects alone"),
                                  ("both", "Both sets of effects"))):
        rows.append({"Panel": MIX_PANELS["B"] if i == 0 else "", "Row": lab,
                     first: f"{SPAN}{100 * dec.loc[k, 'b']:.1f}"})
    rows.append({"Row": "Log ratios", first: f"{SPAN}{int(dec['n_obs'].iloc[0]):,}"})
    t = pd.DataFrame(rows, columns=["Panel", "Row"] + [heads[g] for g in NONBASE])
    return t.fillna("")


def span_cells(tex: str) -> str:
    """Body rows whose first numeric cell starts with SPAN print that cell once, centered
    across all numeric columns (a pooled statistic in a table whose columns are the
    categories). The other numeric cells of such a row must be empty."""
    out = []
    for line in tex.split("\n"):
        if SPAN not in line:
            out.append(line)
            continue
        body = line.rstrip()
        assert body.endswith(r"\\") and r"\&" not in body, f"unexpected span row: {line}"
        cells = [c.strip() for c in body[:-2].split("&")]
        assert cells[1].startswith(SPAN) and not any(cells[2:]), f"bad span row: {line}"
        val = cells[1][len(SPAN):]
        out.append(f"    {cells[0]} & \\multicolumn{{{len(cells) - 1}}}{{c}}{{{val}}} \\\\")
    return "\n".join(out)


def draw_delta(res: pd.DataFrame) -> None:
    """Report figure: heat map of the normalized delta_jg, receivers ordered by bloc.

    Diverging blue-gray-red scale, symmetric, capped at the 95th percentile of |delta| so
    that a few extreme mixes do not wash out the rest; cells beyond the cap print their
    value, and cells that are not identified are gray and marked n.i."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    m = res[(res["spec"] == "M2")].copy()
    m["bloc"] = m["status"].str.extract(r"bloc (\w+)")[0]
    order = {b: k for k, b in enumerate(BLOCS + ["other"])}
    rk = (m.groupby(["group", "group_name", "bloc"], as_index=False)["b"].first()
          .assign(o=lambda x: x["bloc"].map(order))
          .sort_values(["o", "group_name"]))
    vals = (m.pivot_table(index="group", columns="category", values="b")
            .reindex(index=rk["group"], columns=NONBASE).to_numpy(float))
    lim = float(np.ceil(np.nanpercentile(np.abs(vals), 95)))
    cmap = LinearSegmentedColormap.from_list("blue_gray_red",
                                             ["#2166ac", "#efefef", "#b2182b"])
    cmap.set_bad("#d0d0d0")
    fig, ax = plt.subplots(figsize=(6.4, 0.2 * len(vals) + 1.5))
    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=-lim, vmax=lim,
                   aspect="auto", interpolation="nearest")
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(NONBASE)), [g.capitalize() for g in NONBASE], fontsize=7)
    ax.set_yticks(range(len(vals)), [n[:34] for n in rk["group_name"]], fontsize=6)
    ax.set_xticks(np.arange(-0.5, len(NONBASE)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(vals)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    sizes = rk.groupby("o", sort=True).size().to_numpy()
    for k in np.cumsum(sizes)[:-1]:
        ax.axhline(k - 0.5, color="#333333", lw=1.0)
    for y0, (_, grp) in zip(np.r_[0, np.cumsum(sizes)[:-1]], rk.groupby("o", sort=True)):
        ax.text(len(NONBASE) - 0.35, y0 + len(grp) / 2 - 0.5,
                BLOC_LABEL[grp["bloc"].iloc[0]], fontsize=7, va="center", ha="left",
                color="#333333")
    for (i, j), v in np.ndenumerate(vals):
        if not np.isfinite(v):
            ax.text(j, i, "n.i.", ha="center", va="center", fontsize=5.5, color="#333333")
        elif abs(v) > lim:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.5,
                    color="white")
    cb = fig.colorbar(im, ax=ax, shrink=0.45, pad=0.34, extend="both")
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Log calls on the category relative to account data,\n"
                 "difference from the mean receiver", fontsize=6.5)
    ax.set_title("Receiver by category effects (M2), PPML with pair-quarter and\n"
                 "transmitter-category-quarter effects; n.i. = not identified",
                 fontsize=8, pad=16)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "demand_mix_delta.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s (color scale capped at +/-%.0f)", FIG / "demand_mix_delta.png", lim)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot-reps", type=int, default=REPS)
    ap.add_argument("--workers", type=int, default=4,
                    help="processes for the bootstrap jobs (results do not depend on it)")
    args = ap.parse_args()
    setup_logging("net_17_demand_mix")
    pw = pair_week()
    long, info = mix_frame(pw)
    log.info("pair-quarters: %s", info)
    check_blocs(long.drop_duplicates("receiver_id")[["receiver_id", "bloc"]])
    check_dimensions(long, info["pq_kept"])
    gap = cross_library(long)
    rows, cnt = m1(long, args.boot_reps, args.workers)
    rows += m3(long, args.boot_reps, args.workers)
    rows += m2(long)
    rows += decomposition(long)
    res = pd.DataFrame(rows, columns=OUT_COLS)
    res["status"] = np.where(res["spec"] == "M1",
                             res["status"] + f"; cross-library gap {gap:.1e}",
                             res["status"])
    kk = write_keys(keys(res, cnt), "net_demand_mix_keys")
    atomic_write_outputs(res, PROC, "net_demand_mix",
                         sort_cols=["spec", "term", "group", "category"], log=log)
    write_fragment(mix_table(res, cnt), "net_demand_mix", "Information mix by receiver bloc",
                   MIX_NOTE, MIX_LAYOUT, "net_17_demand_mix.py")
    draw_delta(res)
    log.info("net_demand_mix: %d rows, %d keys", len(res), len(kk))


if __name__ == "__main__":
    main()
