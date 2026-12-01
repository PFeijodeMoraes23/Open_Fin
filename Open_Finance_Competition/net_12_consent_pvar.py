"""net_12_consent_pvar.py — panel VAR of implied new consents and data calls (exploratory).

Author: Pedro Feijo de Moraes

Requested by Pedro on 2026-12-01 as an impulse-response complement to the local projections
of net_11 (the form Genaro Lins suggested). Transactional data only; reads
net_consent_rx_week (net_10). Sample end 2026-07-31 for this exercise only (NET_ASOF set in
this process, as in net_10 and net_11). No paper table, no \\pn key.

Model. For receiver j and week t, the vector z = (c, g) with
    c[j,t] = asinh(new_org[j,t])                         implied new consents
    g[j,t] = log calls_data[j,t] - log calls_data[j,t-1]  growth of data calls
follows a VAR(4) with receiver and week fixed effects:
    z[j,t] = sum_{l=1..4} A_l z[j,t-l] + a_j + w_t + u[j,t].
Each equation is estimated by OLS after absorbing both fixed effects (alternating
projections, net_7_gravity._demean_n). Nickell bias is of order 1/T with about 140 weeks per
receiver. Sample as for H in net_11: rate_rx observed and calls_data > 0 in every week used.

Identification: recursive (Cholesky), both orderings. "consents first" lets a consent shock
move calls in the same week and not the reverse; "calls first" the opposite. Shocks are
normalized to one unit of the impulse variable (unit-effect normalization), so the
cumulated response of g — the response of log calls — to a unit consent shock is on the
scale of H's elasticity in net_11. The orderings are identifying ASSUMPTIONS about
same-week timing; the VAR identifies nothing the local projections do not.

Inference: pairs cluster bootstrap over receivers (resampled with replacement, relabelled),
B = 400, percentile 95 percent bands. Stability: largest modulus of the companion matrix.
Forecast-error variance decomposition (one-standard-deviation shocks) at 1, 4, 13, 26 weeks.

Outputs (csv + parquet, paths.PROCESSED):
    net_consent_pvar       ordering, impulse, response, h, irf, lo, hi (response of c, of g,
                           and of log calls = cumulated g)
    net_consent_pvar_fevd  ordering, response, h, share_consents, share_calls
    net_consent_pvar_meta  coefficients, n_obs, n_rx, stability, sample note
Figure: figures/consent_pvar_irf.png (2 x 2: each impulse on each response, both orderings).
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

import matplotlib                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from utils import paths                               # noqa: E402
from utils.of_shards import atomic_write_outputs      # noqa: E402
import net_asof                                       # noqa: E402
from net_7_gravity import _demean_n                   # noqa: E402

PROC = paths.PROCESSED
FIG = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Competition" / "figures"
END = "2026-07-31"
P_LAGS = 4
HMAX = 26
B, SEED = 400, 42
VARS = ["c", "g"]                       # c = asinh(new_org), g = dlog calls_data
LABEL = {"c": "implied new consents", "g": "data calls (growth)", "logy": "log data calls"}

log = logging.getLogger("net_12_consent_pvar")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")


def build_sample(c_form: str = "asinh", keep_orgs: set | None = None) -> pd.DataFrame:
    """VAR sample. c_form "asinh" (default, round 1-3) or "log" (round 5: log c, so every
    row needs c > 0 in t-4..t); keep_orgs restricts the receivers (round 5: without the
    no-creation receivers)."""
    p = pd.read_parquet(PROC / "net_consent_rx_week.parquet")
    p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
    p = p[p["date"] <= (net_asof.NET_ASOF or END)].sort_values(["org_id", "date"])
    p["t"] = (pd.to_datetime(p["date"]) - pd.Timestamp("2023-01-06")).dt.days // 7
    ly = np.log(p["calls_data"].where(p["calls_data"] > 0))
    if keep_orgs is not None:
        p = p[p["org_id"].isin(keep_orgs)]
    p["c"] = (np.arcsinh(p["new_org"]) if c_form == "asinh"     # NaN where rate_rx missing
              else np.log(p["new_org"].where(p["new_org"] > 0)))
    gp = p.groupby("org_id")
    p["g"] = ly - gp["calls_data"].shift(1).pipe(lambda s: np.log(s.where(s > 0)))
    p.loc[gp["t"].diff() != 1, "g"] = np.nan
    gp = p.groupby("org_id")                          # rebuilt: sees the new column g
    cols = {}
    for l in range(1, P_LAGS + 1):
        for v in VARS:
            s = gp[v].shift(l)
            s[gp["t"].shift(l) != p["t"] - l] = np.nan
            cols[f"{v}_l{l}"] = s
    d = pd.concat([p[["org_id", "date", "c", "g"]], pd.DataFrame(cols, index=p.index)],
                  axis=1)
    return d.dropna().reset_index(drop=True)


def fit(d: pd.DataFrame) -> tuple:
    """Reduced-form VAR(4) with receiver and week FE: (A list, Sigma, residuals)."""
    groups = [pd.factorize(d["org_id"])[0], pd.factorize(d["date"])[0]]
    rhs = [f"{v}_l{l}" for l in range(1, P_LAGS + 1) for v in VARS]
    M = _demean_n(d[VARS + rhs].to_numpy(float), groups)
    Y, X = M[:, :2], M[:, 2:]
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]        # (2P) x 2
    U = Y - X @ coef
    A = [coef[2 * (l - 1):2 * l, :].T for l in range(1, P_LAGS + 1)]   # A_l: 2 x 2
    dof = len(d) - X.shape[1] - d["org_id"].nunique() - d["date"].nunique() + 1
    Sigma = U.T @ U / max(dof, 1)
    return A, Sigma, U


def stability(A: list) -> float:
    k = A[0].shape[0]
    C = np.zeros((k * P_LAGS, k * P_LAGS))
    C[:k, :] = np.hstack(A)
    C[k:, :-k] = np.eye(k * (P_LAGS - 1))
    return float(np.max(np.abs(np.linalg.eigvals(C))))


def ma(A: list, hmax: int) -> list:
    k = A[0].shape[0]
    psi = [np.eye(k)]
    for h in range(1, hmax + 1):
        psi.append(sum(A[l - 1] @ psi[h - l] for l in range(1, min(h, P_LAGS) + 1)))
    return psi


def irf(A: list, Sigma: np.ndarray, order: list) -> dict:
    """Unit-effect structural IRFs for a recursive `order` (list of VARS names)."""
    idx = [VARS.index(v) for v in order]
    S = Sigma[np.ix_(idx, idx)]
    Pc = np.linalg.cholesky(S)
    Pu = Pc / np.diag(Pc)                               # unit effect on own variable
    Pn = np.zeros_like(Pu)
    Pn[np.ix_(idx, idx)] = Pu                           # back to VARS order
    psi = ma(A, HMAX)
    out = {}
    for j, imp in enumerate(VARS):
        col = idx.index(j)                              # position of impulse in `order`
        shock = np.zeros(2)
        shock[col] = 1.0
        resp = np.array([psi[h] @ (Pn[:, [idx[i] for i in range(2)]] @ shock)
                         for h in range(HMAX + 1)])
        out[imp] = {"c": resp[:, 0], "g": resp[:, 1], "logy": np.cumsum(resp[:, 1])}
    return out


def fevd(A: list, Sigma: np.ndarray, order: list, hs: list) -> list:
    idx = [VARS.index(v) for v in order]
    Pc = np.linalg.cholesky(Sigma[np.ix_(idx, idx)])
    Pn = np.zeros_like(Pc)
    Pn[np.ix_(idx, idx)] = Pc
    psi = ma(A, max(hs))
    rows = []
    for h in hs:
        th = [psi[s] @ Pn for s in range(h)]           # responses to 1-sd shocks
        tot = sum(t ** 2 for t in th)                   # elementwise: [response, shock]
        for r, v in enumerate(VARS):
            share = tot[r, :] / tot[r, :].sum()
            # Pn[ix_(idx, idx)] = Pc puts the shock of variable VARS[k] in column k
            sh = {VARS[i]: share[i] for i in range(2)}
            rows.append({"ordering": "-".join(order), "response": v, "h": h,
                         "share_consents": float(sh["c"]), "share_calls": float(sh["g"])})
    return rows


def main() -> None:
    _setup_logging()
    assert net_asof.NET_ASOF == END, f"run with NET_ASOF={END}; got {net_asof.NET_ASOF}"
    out, fv, meta = pvar(build_sample())
    atomic_write_outputs(out, PROC, "net_consent_pvar",
                         ["ordering", "impulse", "response", "h"], log)
    atomic_write_outputs(fv, PROC, "net_consent_pvar_fevd", ["ordering", "response", "h"], log)
    atomic_write_outputs(meta, PROC, "net_consent_pvar_meta", ["n_obs"], log)
    figure(out)
    log.info("panel VAR done: residual correlation %.3f", meta["corr_u"].iloc[0])


def pvar(d: pd.DataFrame) -> tuple:
    """Point IRFs, bootstrap bands, FEVD and metadata for sample `d` (also used by
    net_14_consent_paper on the paper sample)."""
    n_rx = d["org_id"].nunique()
    log.info("panel VAR sample: %d receiver-weeks, %d receivers, %s to %s", len(d), n_rx,
             d["date"].min(), d["date"].max())
    A, Sigma, _ = fit(d)
    stab = stability(A)
    log.info("stability: largest companion modulus %.3f", stab)
    assert stab < 1, f"VAR not stable (modulus {stab:.3f})"
    orders = {"consents first": ["c", "g"], "calls first": ["g", "c"]}
    point = {k: irf(A, Sigma, o) for k, o in orders.items()}

    rng = np.random.default_rng(SEED)
    rx = d["org_id"].unique()
    groups = {o: g for o, g in d.groupby("org_id")}
    draws = {k: {imp: {r: [] for r in ("c", "g", "logy")} for imp in VARS} for k in orders}
    for b in range(B):
        pick = rng.choice(rx, size=len(rx), replace=True)
        db = pd.concat([groups[o].assign(org_id=f"{o}#{i}") for i, o in enumerate(pick)],
                       ignore_index=True)
        Ab, Sb, _ = fit(db)
        if stability(Ab) >= 1:
            continue
        for k, o in orders.items():
            ir = irf(Ab, Sb, o)
            for imp in VARS:
                for r in ("c", "g", "logy"):
                    draws[k][imp][r].append(ir[imp][r])
        if (b + 1) % 100 == 0:
            log.info("bootstrap %d/%d", b + 1, B)
    rows = []
    for k in orders:
        for imp in VARS:
            for r in ("c", "g", "logy"):
                D = np.array(draws[k][imp][r])
                lo, hi = np.percentile(D, [2.5, 97.5], axis=0)
                for h in range(HMAX + 1):
                    rows.append({"ordering": k, "impulse": imp, "response": r, "h": h,
                                 "irf": float(point[k][imp][r][h]), "lo": float(lo[h]),
                                 "hi": float(hi[h]), "n_boot": len(D)})
    out = pd.DataFrame(rows)
    fv = pd.DataFrame(sum((fevd(A, Sigma, o, [1, 4, 13, 26]) for o in orders.values()), []))
    meta = pd.DataFrame([{"n_obs": len(d), "n_rx": n_rx, "lags": P_LAGS, "stability": stab,
                          "sigma_cc": Sigma[0, 0], "sigma_gg": Sigma[1, 1],
                          "corr_u": Sigma[0, 1] / np.sqrt(Sigma[0, 0] * Sigma[1, 1]),
                          **{f"A{l}_{a}{b}": A[l - 1][i, j] for l in range(1, P_LAGS + 1)
                             for i, a in enumerate(VARS) for j, b in enumerate(VARS)},
                          "note": f"NET_ASOF {net_asof.NET_ASOF}; TD only; receiver and week "
                                  "FE; rate_rx observed; calls_data > 0"}])
    return out, fv, meta


def figure(out: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    cells = [("c", "logy", "Consent shock: log data calls"),
             ("c", "c", "Consent shock: implied new consents"),
             ("g", "c", "Calls shock: implied new consents"),
             ("g", "logy", "Calls shock: log data calls")]
    style = {"consents first": ("#0072B2", "-"), "calls first": ("#D55E00", "--")}
    for ax, (imp, resp, title) in zip(axes.flat, cells):
        for k, (col, ls) in style.items():
            r = out[(out["ordering"] == k) & (out["impulse"] == imp)
                    & (out["response"] == resp)].sort_values("h")
            ax.fill_between(r["h"], r["lo"], r["hi"], color=col, alpha=0.12, lw=0)
            ax.plot(r["h"], r["irf"], color=col, ls=ls, lw=1.4,
                    label=f"{k.capitalize()} ordering")
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_title(title, fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Weeks after the shock")
    axes[0, 0].legend(fontsize=8, loc="upper right", frameon=False)
    fig.text(0.0, 0.5, "Response to a unit shock (95 percent bootstrap band)",
             rotation=90, va="center", fontsize=9)
    fig.tight_layout(rect=(0.02, 0, 1, 1))
    fig.savefig(FIG / "consent_pvar_irf.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
