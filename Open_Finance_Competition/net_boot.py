"""net_boot.py — restricted wild cluster bootstrap with absorbed effects (shared module).

Author: Pedro Feijo de Moraes

Handoff 2026-12-05, Round 2, B1. One implementation of the restricted wild cluster
bootstrap behind every OLS bootstrap p-value and band of the network scripts:
net_6_outcomes.boot_p, net_7_gravity.boot_p8 (and through it net_7b, the OLS rows of
net_7c, net_11, net_13, net_15 and net_16), net_14_consent_paper.boot_band,
net_18_demand_cost and the robustness rows of net_19_demand_limits.

Model: y = X b + D a + e. The effects D (one or more one-way groupings) are absorbed,
the coefficient b_k is tested against `null`, and the errors are clustered by `gc_col`.

    1. Absorb D from y and X by alternating projections (Frisch-Waugh-Lovell).
    2. OLS on the demeaned data with CRV1 standard errors, factor G / (G - 1);
       t = (b_k - null) / se_k.
    3. Restricted fit: regress M_D y - null x_k on the other demeaned regressors, which
       gives the fit fit_r and the residual u_r.
    4. Each replication draws one Rademacher weight w_g per cluster and refits on
       y* = fit_r + M_D(w * u_r); t* = b*_k / se*_k.
    5. p = (1 + #{|t*| >= |t|}) / (reps + 1). The percentile-t band is b_k +/- q se_k,
       with q the 95th percentile of |t*|.

Step 4 is the fix. The scheme used until 2026-12-07 refitted on fit_r + w * u_r, without
M_D. It is kept below as `_boot_p8_legacy`, for the regression tests and two self-checks:
net_18's nested check, and net_7c's check of the p-values net_7 stored before the fix. It
produces no reported number. The slopes
are the same either way, because X is already demeaned, but the residuals are not.
When every absorbed effect is nested in the clusters, w is constant within each of its
groups and M_D(w * u_r) = w * u_r, so the two schemes coincide. When an effect crosses
the clusters (week effects with receiver clusters, transmitter effects with receiver
clusters, quarter effects with firm clusters), P_D(w * u_r) is not zero. It stays in the
bootstrap residuals, inflates se*, and on average pushes the p-values down.

By linearity, M_D(w * u_r) = Q w with Q = M_D(U) and U[i, g] = u_r[i] 1{cluster(i) = g}.
U is demeaned once (G columns), not once per draw.

Draws: numpy default_rng(seed), one rng.choice([-1, 1], size=G) per replication, the
sequence of the legacy scheme. With nested effects the two schemes give the same t*,
draw for draw (asserted by `selftest`).

The demeaning and the cluster-robust OLS are copies of net_7_gravity._demean_n,
net_7_gravity._prep8, net_6_outcomes._ols_cluster and net_7_gravity._ols_cluster_pre,
because net_6 and net_7 import this module and it imports no estimation script.
`net_boot_tests.py` asserts that the copies agree with the originals bit for bit. Q is
demeaned column-major for speed, which leaves every value unchanged: each column goes
through the same element-wise operations in the same order.

    python Open_Finance_Competition/net_boot.py        # synthetic self-test, no data
"""
from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd

REPS, SEED = 999, 42
TIE = 1e-12                       # |t*| >= |t| - TIE counts as a hit (as boot_p8)

log = logging.getLogger("net_boot")


# --------------------------------------------------------------------------- numerics
def _demean_n(X: np.ndarray, groups: list[np.ndarray], tol: float = 1e-11,
              maxit: int = 5000, order: str = "C") -> np.ndarray:
    """Absorb one-way effects by alternating projections (net_7_gravity._demean_n).

    `order` only sets the memory layout of the working copy. Column-major ("F") is
    faster for wide matrices and gives identical values."""
    X = np.array(X, dtype=float, order=order, copy=True)
    sizes = [int(g.max()) + 1 for g in groups]
    counts = [np.bincount(g, minlength=n) for g, n in zip(groups, sizes)]
    for _ in range(maxit):
        prev = X.copy(order="K")
        for j in range(X.shape[1]):
            for g, n, c in zip(groups, sizes, counts):
                X[:, j] -= (np.bincount(g, weights=X[:, j], minlength=n) / c)[g]
        if np.max(np.abs(X - prev)) < tol:
            break
    return X


def _ols_cluster(y: np.ndarray, X: np.ndarray, gc: np.ndarray):
    """OLS with CRV1 cluster-robust SEs (net_6_outcomes._ols_cluster)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    u = y - X @ b
    G = int(gc.max()) + 1
    S = np.empty((G, X.shape[1]))
    for j in range(X.shape[1]):
        S[:, j] = np.bincount(gc, weights=X[:, j] * u, minlength=G)
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / max(G - 1, 1))
    return b, np.sqrt(np.maximum(np.diag(V), 0.0))


def _ols_cluster_pre(y: np.ndarray, X: np.ndarray, gc: np.ndarray, G: int,
                     XtX_inv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """_ols_cluster with pinv(X'X) and G supplied (net_7_gravity._ols_cluster_pre)."""
    b = XtX_inv @ (X.T @ y)
    u = y - X @ b
    S = np.empty((G, X.shape[1]))
    for j in range(X.shape[1]):
        S[:, j] = np.bincount(gc, weights=X[:, j] * u, minlength=G)
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / max(G - 1, 1))
    return b, np.sqrt(np.maximum(np.diag(V), 0.0))


def groups_of(frame: pd.DataFrame, fe_cols: tuple[str, ...]) -> list[np.ndarray]:
    """Integer codes of each absorbed effect."""
    return [pd.factorize(frame[c])[0] for c in fe_cols]


def prep(frame: pd.DataFrame, ycol: str, keep: list[str], fe_cols: tuple[str, ...],
         gc_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Demeaned outcome and regressors, cluster codes, effect codes (net_7._prep8)."""
    groups = groups_of(frame, fe_cols)
    gc = pd.factorize(frame[gc_col])[0]
    M = _demean_n(frame[[ycol] + keep].to_numpy(float), groups)
    return M[:, 0], M[:, 1:], gc, groups


# --------------------------------------------------------------------------- the bootstrap
def _restricted(y: np.ndarray, X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit and residual of y on the regressors other than k (the null imposed)."""
    rest = [j for j in range(X.shape[1]) if j != k]
    if rest:
        Xr = X[:, rest]
        br = np.linalg.pinv(Xr.T @ Xr) @ (Xr.T @ y)
        return Xr @ br, y - Xr @ br
    return np.zeros_like(y), y.copy()


def reprojected(u_r: np.ndarray, gc: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Q = M_D(U), U[i, g] = u_r[i] 1{gc[i] = g}, so that M_D(w[gc] * u_r) = Q @ w."""
    n, G = len(u_r), int(gc.max()) + 1
    U = np.zeros((n, G), order="F")
    U[np.arange(n), gc] = u_r
    return np.ascontiguousarray(_demean_n(U, groups, order="F"))


def wcr_arrays(y: np.ndarray, X: np.ndarray, gc: np.ndarray, k: int,
               groups: list[np.ndarray], reps: int = REPS, seed: int = SEED,
               null: float = 0.0) -> dict:
    """The bootstrap on data already demeaned by `groups`.

    Returns b and se of coefficient k, t = (b - null) / se, G, and the reps draws of t*
    (NaN where a draw has no positive standard error). t* is None when se is not
    positive, and then every p and band is NaN."""
    b, se = _ols_cluster(y, X, gc)
    G = int(gc.max()) + 1
    out = {"b": float(b[k]), "se": float(se[k]), "G": G, "t": float("nan"), "t_star": None}
    if not np.isfinite(se[k]) or se[k] <= 0:
        return out
    out["t"] = float((b[k] - null) / se[k])
    yr = y if null == 0 else y - null * X[:, k]
    fit_r, u_r = _restricted(yr, X, k)
    Q = reprojected(u_r, gc, groups)
    rng = np.random.default_rng(seed)
    XtX_inv = np.linalg.pinv(X.T @ X)           # loop invariant: only y is resampled
    t_star = np.full(reps, np.nan)
    for r in range(reps):
        wg = rng.choice(np.array([-1.0, 1.0]), size=G)
        bs, ses = _ols_cluster_pre(fit_r + Q @ wg, X, gc, G, XtX_inv)
        if ses[k] > 0 and np.isfinite(ses[k]):
            t_star[r] = bs[k] / ses[k]
    out["t_star"] = t_star
    return out


def p_value(r: dict) -> float:
    """(1 + hits) / (reps + 1) from a wcr_arrays result."""
    if r["t_star"] is None:
        return float("nan")
    hits = int(np.sum(np.abs(r["t_star"]) >= abs(r["t"]) - TIE))
    return (hits + 1) / (len(r["t_star"]) + 1)


def q_star(t_star: np.ndarray, alpha: float = 0.05, rule: str = "interpolate") -> float:
    """Percentile-t multiplier from the draws.

    rule "interpolate": numpy's interpolated (1 - alpha) quantile of |t*|, the rule of
    figure n24 (net_14_consent_paper).
    rule "order": the order statistic that makes the band exclude zero exactly when
    p < alpha. With m = ceil(alpha (reps + 1)), p < alpha means at most m - 2 draws reach
    |t|, so q is the (m - 1)-th largest |t*| (the 49th of 999); net_19_demand_limits."""
    a = np.abs(t_star)
    if rule == "interpolate":
        return float(np.nanquantile(a, 1.0 - alpha))
    if rule == "order":
        m = int(np.ceil(alpha * (len(a) + 1)))
        ok = np.isfinite(a)
        return float(np.sort(a[ok])[::-1][m - 2]) if ok.all() and m >= 2 else float("nan")
    raise ValueError(f"unknown rule {rule!r}")


def boot_wcr(frame: pd.DataFrame, ycol: str, keep: list[str], param: str,
             fe_cols: tuple[str, ...], gc_col: str, reps: int = REPS, seed: int = SEED,
             null: float = 0.0) -> float:
    """Restricted wild cluster bootstrap p of `param` against `null`.

    `frame` holds the estimation sample (no missing values in ycol, keep, fe_cols,
    gc_col). The absorbed effects are `fe_cols`, the clusters `gc_col`. Raises
    ValueError when `param` is not in `keep`; callers that must never stop a run catch
    it, as net_7_gravity.boot_p8 does."""
    k = keep.index(param)
    y, X, gc, groups = prep(frame, ycol, keep, fe_cols, gc_col)
    return p_value(wcr_arrays(y, X, gc, k, groups, reps, seed, null))


def boot_wcr_band(frame: pd.DataFrame, ycol: str, keep: list[str], param: str,
                  fe_cols: tuple[str, ...], gc_col: str, reps: int = REPS,
                  seed: int = SEED, alpha: float = 0.05, rule: str = "interpolate",
                  null: float = 0.0) -> dict:
    """boot_wcr and the percentile-t band b +/- q se from the same draws.

    Returns est, se, lo, hi, p_boot and q_star. See `q_star` for the two rules."""
    k = keep.index(param)
    y, X, gc, groups = prep(frame, ycol, keep, fe_cols, gc_col)
    return band(wcr_arrays(y, X, gc, k, groups, reps, seed, null), alpha, rule)


def band(r: dict, alpha: float = 0.05, rule: str = "interpolate") -> dict:
    """est, se, lo, hi, p_boot and q_star of a wcr_arrays result."""
    out = {"est": r["b"], "se": r["se"], "lo": float("nan"), "hi": float("nan"),
           "p_boot": p_value(r), "q_star": float("nan")}
    if r["t_star"] is not None:
        q = q_star(r["t_star"], alpha, rule)
        out.update(lo=r["b"] - q * r["se"], hi=r["b"] + q * r["se"], q_star=q)
    return out


# --------------------------------------------------------------------------- legacy (tests)
def _legacy_tstar(y: np.ndarray, X: np.ndarray, gc: np.ndarray, k: int,
                  reps: int = REPS, seed: int = SEED) -> tuple[float, np.ndarray]:
    """The scheme of net_7_gravity.boot_p8 before 2026-12-07: bootstrap outcome
    fit_r + w * u_r, not re-projected. Returns t and the t* draws. Tests only."""
    b, se = _ols_cluster(y, X, gc)
    t_obs = b[k] / se[k]
    fit_r, u_r = _restricted(y, X, k)
    rng = np.random.default_rng(seed)
    G = int(gc.max()) + 1
    XtX_inv = np.linalg.pinv(X.T @ X)
    t_star = np.full(reps, np.nan)
    for r in range(reps):
        w = rng.choice(np.array([-1.0, 1.0]), size=G)[gc]
        bs, ses = _ols_cluster_pre(fit_r + w * u_r, X, gc, G, XtX_inv)
        if ses[k] > 0 and np.isfinite(ses[k]):
            t_star[r] = bs[k] / ses[k]
    return float(t_obs), t_star


def _boot_p8_legacy(frame: pd.DataFrame, ycol: str, keep: list[str], param: str,
                    fe_cols: tuple[str, ...], gc_col: str, reps: int = REPS,
                    seed: int = SEED) -> float:
    """p of the pre-2026-12-07 boot_p8 (tests only)."""
    y, X, gc, _ = prep(frame, ycol, keep, fe_cols, gc_col)
    t_obs, t_star = _legacy_tstar(y, X, gc, keep.index(param), reps, seed)
    return p_value({"t": t_obs, "t_star": t_star})


# --------------------------------------------------------------------------- self-test
def _toy(n_g: int = 30, n_t: int = 12, seed: int = 7) -> pd.DataFrame:
    """A cluster-by-period panel with a cluster-level shock and a period shock, so that
    period effects cross the clusters; about 10 percent of the cells are missing."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(g, t) for g in range(n_g) for t in range(n_t)], columns=["g", "t"])
    d = d[rng.random(len(d)) > 0.1].reset_index(drop=True)
    a = rng.normal(size=n_g)[d["g"]]
    tau = rng.normal(size=n_t)[d["t"]]
    d["x1"] = rng.normal(size=len(d)) + 0.5 * a + 0.3 * tau
    d["x2"] = rng.normal(size=len(d)) + rng.normal(size=n_g)[d["g"]]
    e = rng.normal(size=len(d)) * (1 + 0.5 * np.abs(a)) + rng.normal(size=n_g)[d["g"]]
    d["y"] = 0.15 * d["x1"] - 0.4 * d["x2"] + a + tau + e
    return d


def selftest(reps: int = 199) -> None:
    """Synthetic checks of the scheme; asserts, logs one line per check."""
    d = _toy()
    keep = ["x1", "x2"]
    # 1. nested effects (cluster effects only): the two schemes agree draw for draw
    y, X, gc, groups = prep(d, "y", keep, ("g",), "g")
    new = wcr_arrays(y, X, gc, 0, groups, reps, SEED)
    t_old, ts_old = _legacy_tstar(y, X, gc, 0, reps, SEED)
    gap = float(np.max(np.abs(new["t_star"] - ts_old)))
    p_new, p_old = p_value(new), p_value({"t": t_old, "t_star": ts_old})
    assert gap < 1e-9 and abs(p_new - p_old) <= 1.0 / (reps + 1) + 1e-12, \
        f"nested: t* gap {gap:.1e}, p {p_new} against legacy {p_old}"
    log.info("check OK: nested effects, the scheme equals the legacy one (p %.4f and %.4f, "
             "max |t* gap| %.1e)", p_new, p_old, gap)
    # 2. crossing effects (cluster and period): t* equals a brute-force re-estimation that
    #    demeans every bootstrap outcome directly, and differs from the legacy scheme
    y, X, gc, groups = prep(d, "y", keep, ("g", "t"), "g")
    k, few = 0, 49
    new = wcr_arrays(y, X, gc, k, groups, few, SEED)
    fit_r, u_r = _restricted(y, X, k)
    rng = np.random.default_rng(SEED)
    G = int(gc.max()) + 1
    brute = np.empty(few)
    for r in range(few):
        w = rng.choice(np.array([-1.0, 1.0]), size=G)[gc]
        ys = _demean_n((fit_r + w * u_r)[:, None], groups)[:, 0]
        bs, ses = _ols_cluster(ys, X, gc)
        brute[r] = bs[k] / ses[k]
    gap = float(np.max(np.abs(new["t_star"] - brute)))
    _, ts_old = _legacy_tstar(y, X, gc, k, few, SEED)
    moved = float(np.max(np.abs(new["t_star"] - ts_old)))
    assert gap < 1e-8, f"crossing: t* differs from brute force by {gap:.1e}"
    assert moved > 1e-3, "crossing: the legacy scheme should differ here"
    log.info("check OK: crossing effects, t* equals the brute-force re-estimation (max gap "
             "%.1e); the legacy t* differs by up to %.3f", gap, moved)
    # 3. a null other than zero equals the zero null on y - null x_k
    c = 0.4
    p_a = boot_wcr(d, "y", keep, "x1", ("g", "t"), "g", reps, SEED, null=c)
    p_b = boot_wcr(d.assign(yc=d["y"] - c * d["x1"]), "yc", keep, "x1", ("g", "t"), "g",
                   reps, SEED)
    assert abs(p_a - p_b) <= 1.0 / (reps + 1) + 1e-12, f"null {c}: p {p_a} against {p_b}"
    log.info("check OK: null %.1f equals the zero null on the shifted outcome (p %.4f, %.4f)",
             c, p_a, p_b)
    # 4. the band uses the same draws as the p-value; with the order rule it excludes zero
    #    exactly when p < 0.05
    for x in keep:
        p = boot_wcr(d, "y", keep, x, ("g", "t"), "g", reps, SEED)
        for rule in ("interpolate", "order"):
            bd = boot_wcr_band(d, "y", keep, x, ("g", "t"), "g", reps, SEED, rule=rule)
            assert bd["p_boot"] == p and bd["lo"] < bd["est"] < bd["hi"], f"band {x} {rule}"
            if rule == "order":
                assert (bd["lo"] > 0 or bd["hi"] < 0) == (p < 0.05), f"order band {x}"
    log.info("check OK: bands share the draws of the p-value; the order rule excludes zero "
             "exactly when p < 0.05")
    # 5. one regressor only (no restricted regressors) runs and agrees with the legacy
    #    scheme under nested effects
    y, X, gc, groups = prep(d, "y", ["x1"], ("g",), "g")
    new = wcr_arrays(y, X, gc, 0, groups, reps, SEED)
    t_old, ts_old = _legacy_tstar(y, X, gc, 0, reps, SEED)
    assert float(np.max(np.abs(new["t_star"] - ts_old))) < 1e-9
    log.info("check OK: a single regressor runs (p %.4f)", p_value(new))
    # 6. the order rule, pinned on 999 known draws |t*| = 1, ..., 999: q is the 49th
    #    largest, 951. Just above it, 48 draws reach |t|, p = 0.049 and the band excludes
    #    zero; just below it, 49 draws do, p = 0.050 and the band includes zero.
    ts = np.arange(1.0, 1000.0)
    assert q_star(ts, rule="order") == 951.0, q_star(ts, rule="order")
    for t, p_want, excl in ((951.5, 0.049, True), (950.5, 0.050, False)):
        bd = band({"b": t, "se": 1.0, "t": t, "t_star": ts}, rule="order")
        assert abs(bd["p_boot"] - p_want) < 1e-12 and (bd["lo"] > 0) == excl, (t, bd)
    assert np.isnan(q_star(np.r_[ts[:-1], np.nan], rule="order"))
    log.info("check OK: the order rule takes the 49th largest of 999 |t*| and excludes zero "
             "exactly when p < 0.05 at the boundary")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        stream=sys.stdout)
    selftest()
