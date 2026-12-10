"""net_boot_tests.py — regression tests of the shared bootstrap (B1, handoff 2026-12-05 R2).

Author: Pedro Feijo de Moraes

The default run executes the checks below in order and stops at the first failure. It
reads the paper sample (net_14 pins NET_ASOF = 2026-06-26 at import) and writes nothing but
its log.

  1. net_boot.selftest(), on synthetic data. With nested effects, the scheme equals the
     legacy one draw for draw. With crossing effects, it equals a brute-force
     re-estimation. A nonzero null equals the zero null on the shifted outcome. Bands use
     the same draws.
  2. The module's copies of the numerics equal the originals bit for bit
     (net_7_gravity._demean_n and _prep8, net_6_outcomes._ols_cluster,
     net_7_gravity._ols_cluster_pre).
  3. The nested case on the paper's data. In figure n24's frame at h = 0, with receiver
     effects only and receiver clusters, the legacy and the new scheme agree within one
     draw.
  4. Rows 7, 8, 12, 24 and 29 of claude/reply_2026-12-05_bootstrap_impact.md. The new
     scheme gives 0.017, 0.014, 0.060, 0.050 and 0.018, and the lead's band
     [-0.002, 0.120]. The legacy scheme gives the values stored before the fix: 0.009,
     0.008, 0.050, 0.033 and 0.009. The coefficients and observation counts equal the
     stored ones.
  5. The wrappers return the module's values: net_7_gravity.boot_p8,
     net_14_consent_paper.boot_band, and net_6_outcomes.boot_p on a toy panel with
     conglomerate and quarter effects.

--compare SNAP compares the outputs in processed/ with copies taken before the B1 reruns
and before B2 (SNAP holds <name>.parquet). Outside the bootstrap cells, every value must
be unchanged: no point estimate, standard error or count may move. The bootstrap cells
are the p-value columns, the bands of figure n24 (rows lpz_band), and the p-values, bands
and status of net_19's robustness rows, whose status may only lose its old flag. Outputs
the fix must leave alone (STRICT, net_18's above all) may not change at all. A bootstrap
cell may not turn into NaN or back. Every output in EXPECT_CHANGE must show at least one
changed bootstrap cell, so a rerun that reused stored results is caught. Key files are
aligned on the key: no key may disappear, and the only keys that may appear are the seven
that B2 adds to net_demand_cost_keys. A missing file on either side fails the comparison.
The script writes every changed bootstrap value to --out.

    python Open_Finance_Competition/net_boot_tests.py
    python Open_Finance_Competition/net_boot_tests.py --compare <dir> --out <csv>
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Open_Finance_Debt"))
sys.path.insert(0, str(HERE))

import net_14_consent_paper as n14                    # noqa: E402  (pins NET_ASOF first)
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

from utils import paths                               # noqa: E402
import net_asof                                       # noqa: E402
import net_boot                                       # noqa: E402
import net_6_outcomes as n6                           # noqa: E402
import net_7_gravity as grav                          # noqa: E402

PROC = paths.PROCESSED
REPS, SEED = net_boot.REPS, net_boot.SEED
# rows of the impact table: (row, kind, spec or variant, h, test, new p, legacy p)
IMPACT = [(7, "lpz", "ZV", 1, "eta=0", 0.017, 0.009),
          (8, "lpz", "ZV", 4, "eta=0", 0.014, 0.008),
          (12, "lpz", "Z1L", -1, "eta=0", 0.060, 0.050),
          (24, "stock", "card data", 4, "eta=0", 0.050, 0.033),
          (29, "stock", "card data", 26, "eta=1", 0.018, 0.009)]
# the lead's band (row 12) from the impact probe, full precision
LEAD_BAND = {"lo": -0.0021371369241253227, "hi": 0.11989557532148779,
             "q_star": 2.5237052144725993}
# outputs of the B1 reruns: name -> producing script
OUTPUTS = {
    "net_outcome_results": "net_6", "net_outcome_panel": "net_6", "net_outcome_entry": "net_6",
    "net_dyads": "net_7", "net_dyads_quarter": "net_7", "net_gravity_results": "net_7",
    "net_gravity_nodefit": "net_7", "net_gravity_boot": "net_7c",
    "net_gravity_overlap_results": "net_7b",
    "net_consent_lp": "net_11", "net_consent_stock": "net_13", "net_consent_renewals": "net_13",
    "net_consent_paper": "net_14", "net_consent_paper_keys": "net_14",
    "net_consent_lending": "net_15", "net_consent_lending_chars": "net_15",
    "net_consent_lending_keys": "net_15", "net_consent_campaigns": "net_16",
    "net_consent_campaigns_grid": "net_16", "net_consent_campaigns_tests": "net_16",
    "net_demand_cost": "net_18", "net_demand_cost_keys": "net_18",
    "net_demand_limits": "net_19", "net_demand_limits_keys": "net_19",
}
# outputs the fix must leave unchanged: net_7 is not rerun (see the reply), net_18 already
# had the re-projected bootstrap, net_19's keys come from its exact main specification, and
# the rest carry no bootstrap p
STRICT = {"net_outcome_panel", "net_outcome_entry", "net_dyads", "net_dyads_quarter",
          "net_gravity_results", "net_gravity_nodefit", "net_consent_renewals",
          "net_consent_lending_chars", "net_consent_campaigns", "net_consent_campaigns_grid",
          "net_demand_cost", "net_demand_cost_keys", "net_demand_limits_keys"}
# outputs where the fix must move at least one bootstrap cell (week, quarter or
# cross-dimension effects that are not nested in the clusters)
EXPECT_CHANGE = {"net_outcome_results", "net_gravity_boot", "net_gravity_overlap_results",
                 "net_consent_lp",
                 "net_consent_stock", "net_consent_paper", "net_consent_paper_keys",
                 "net_consent_lending", "net_consent_lending_keys",
                 "net_consent_campaigns_tests", "net_demand_limits"}
assert STRICT | EXPECT_CHANGE == set(OUTPUTS) and not STRICT & EXPECT_CHANGE
# keys that B2 adds to net_demand_cost_keys (handoff 2026-12-05, Round 2); no other key may
# appear or disappear
NEW_KEYS = {"net_demand_cost_keys": {f"net.demand.td.cost.c4.{t}.{s}"
                                     for t in ("cur", "lag_sum", "lead_sum")
                                     for s in ("b", "p_boot")} | {"net.demand.td.cost.n_rx"}}
BOOT_KEY = re.compile(r"\.p_boot(_one|_min)?$")
TOL = 1e-9

log = logging.getLogger("net_boot_tests")


def setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_boot_tests.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]
    for name in ("net_boot",):
        o = logging.getLogger(name)
        o.handlers[:] = log.handlers
        o.setLevel(logging.INFO)
        o.propagate = False


# --------------------------------------------------------------------------- 2. copies
def check_copies() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    X = rng.normal(size=(n, 4))
    g = [rng.integers(0, 40, n), rng.integers(0, 15, n), rng.integers(0, 7, n)]
    a = grav._demean_n(X, g)
    assert np.array_equal(a, net_boot._demean_n(X, g)), "_demean_n differs from net_7"
    assert np.array_equal(a, net_boot._demean_n(X, g, order="F")), "column-major differs"
    gc = rng.integers(0, 25, n)
    y = rng.normal(size=n)
    assert all(np.array_equal(u, v) for u, v in zip(n6._ols_cluster(y, X, gc),
                                                     net_boot._ols_cluster(y, X, gc)))
    inv = np.linalg.pinv(X.T @ X)
    assert all(np.array_equal(u, v) for u, v in zip(grav._ols_cluster_pre(y, X, gc, 25, inv),
                                                     net_boot._ols_cluster_pre(y, X, gc, 25,
                                                                               inv)))
    d = pd.DataFrame(X, columns=["a", "b", "c", "d"]).assign(
        y=y, f1=g[0], f2=g[1], cl=gc)
    p8 = grav._prep8(d, "y", ["a", "b"], ("f1", "f2"), "cl")
    pb = net_boot.prep(d, "y", ["a", "b"], ("f1", "f2"), "cl")
    assert all(np.array_equal(u, v) for u, v in zip(p8, pb[:3])), "prep differs from _prep8"
    log.info("check OK: the module's demeaning, OLS and preparation equal net_6/net_7's bit "
             "for bit (row-major and column-major)")


# --------------------------------------------------------------------------- 3-5. data
def fit_frame(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """net_14._fit's preparation of a local-projection frame."""
    d = d.replace([np.inf, -np.inf], np.nan)
    keep = ["shock"] + [c for c in d.columns
                        if c not in ("org_id", "date", "bloc", "lhs", "shock")]
    return d.dropna(subset=["lhs"] + keep).reset_index(drop=True), keep


def impact_frame(p: pd.DataFrame, vrows, kind: str, spec: str, h: int, test: str):
    """(frame, ycol, keep, fe) of one impact-table row, as net_14 builds it."""
    if kind == "lpz":
        d0 = n14._logc_frame(p, spec, h, vrows) if spec in ("ZV", "ZR") else \
            n14._z_frame(p, spec, h)
        d, keep = fit_frame(d0)
        return d, "lhs", keep, n14.lp.FE
    d = n14.st.long_diff(p, h, "calls_cards", "k52_org", False, False)
    if test == "eta=1":
        return d.assign(dly1=d["dly"] - d["dlk"]), "dly1", ["dlk"], ("date",)
    return d, "dly", ["dlk"], ("date",)


def check_paper() -> None:
    assert net_asof.NET_ASOF == "2026-06-26", f"paper sample expected, got {net_asof.NET_ASOF}"
    res = pd.read_parquet(PROC / "net_consent_paper.parquet")
    p = n14.panel()
    kept = set(p.loc[p["flag_no_creation_rx"] == 0, "org_id"])
    dv = n14.pv.build_sample(c_form="log", keep_orgs=kept)
    vrows = pd.MultiIndex.from_frame(dv[["org_id", "date"]])
    # 3. nested case on the paper's data
    d, keep = fit_frame(n14._z_frame(p, "Z1", 0))
    y, X, gc, groups = net_boot.prep(d, "lhs", keep, ("org_id",), "org_id")
    new = net_boot.wcr_arrays(y, X, gc, 0, groups, REPS, SEED)
    t_old, ts_old = net_boot._legacy_tstar(y, X, gc, 0, REPS, SEED)
    p_new, p_old = net_boot.p_value(new), net_boot.p_value({"t": t_old, "t_star": ts_old})
    gap = float(np.nanmax(np.abs(new["t_star"] - ts_old)))
    assert abs(p_new - p_old) <= 1.0 / (REPS + 1) + 1e-12 and gap < 1e-9, \
        f"nested, paper data: p {p_new} against {p_old}, t* gap {gap:.1e}"
    log.info("check OK: nested case on the paper's data (Z1, h = 0, receiver effects only, "
             "%d receivers): p %.3f new, %.3f legacy, max |t* gap| %.1e", new["G"], p_new,
             p_old, gap)
    # 4. the five rows of the impact table
    for row, kind, spec, h, test, want_new, want_old in IMPACT:
        t0 = time.time()
        frame, ycol, keep, fe = impact_frame(p, vrows, kind, spec, h, test)
        param = keep[0]
        k = 0
        y, X, gc, groups = net_boot.prep(frame, ycol, keep, fe, "org_id")
        r = net_boot.wcr_arrays(y, X, gc, k, groups, REPS, SEED)
        p_new = net_boot.p_value(r)
        p_old = net_boot._boot_p8_legacy(frame, ycol, keep, param, fe, "org_id", REPS, SEED)
        if kind == "lpz":
            s = res[(res["block"] == "lpz") & (res["spec"] == spec) & (res["h"] == h)].iloc[0]
            b_stored = float(s["est"])
        else:
            s = res[(res["block"] == "stock") & (res["variant"] == spec)
                    & (res["fe"] == "week") & (res["h"] == h)].iloc[0]
            b_stored = float(s["est"]) - (1.0 if test == "eta=1" else 0.0)
        assert abs(p_new - want_new) < 1e-12, f"row {row}: new p {p_new}, expected {want_new}"
        assert abs(p_old - want_old) < 1e-12, f"row {row}: legacy p {p_old}, expected {want_old}"
        assert abs(r["b"] - b_stored) < 1e-10 and len(frame) == int(s["n_obs"]), \
            f"row {row}: coefficient {r['b']} or n {len(frame)} differs from the stored row"
        near = float(np.nanmin(np.abs(np.abs(r["t_star"]) - abs(r["t"]))))
        log.info("check OK: impact row %d (%s %s h=%d %s, %d clusters, n %d): p %.3f "
                 "(legacy %.3f), b %.6f as stored; nearest |t*| to |t| %.1e (%.0fs)", row,
                 kind, spec, h, test, r["G"], len(frame), p_new, p_old, r["b"], near,
                 time.time() - t0)
        if row == 12:
            bd = net_boot.band(r)
            for key, v in LEAD_BAND.items():
                assert abs(bd[key] - v) < 1e-10, f"lead band {key} {bd[key]}, expected {v}"
            assert (round(bd["lo"], 3), round(bd["hi"], 3)) == (-0.002, 0.120)
            log.info("check OK: lead band [%.3f, %.3f], q* %.4f, as in the impact table",
                     bd["lo"], bd["hi"], bd["q_star"])
    # 5. wrappers
    frame, ycol, keep, fe = impact_frame(p, vrows, "lpz", "ZV", 1, "eta=0")
    assert grav.boot_p8(frame, ycol, keep, "shock", fe, "org_id", REPS, SEED) == 0.017
    bd = n14.boot_band(n14._z_frame(p, "Z1L", -1))
    assert abs(bd["lo"] - LEAD_BAND["lo"]) < 1e-10 and abs(bd["hi"] - LEAD_BAND["hi"]) < 1e-10
    assert bd["p_boot"] == 0.06
    toy = net_boot._toy().rename(columns={"g": "cnpj_root", "t": "q"})
    toy["cnpj_root"] = "r" + toy["cnpj_root"].astype(str)
    p6 = n6.boot_p(toy, "y", ["x1", "x2"], "x1", REPS, SEED)
    pm = net_boot.boot_wcr(toy, "y", ["x1", "x2"], "x1", ("cnpj_root", "q"), "cnpj_root",
                           REPS, SEED)
    assert p6 == pm and np.isfinite(p6), f"net_6.boot_p {p6} against net_boot {pm}"
    log.info("check OK: net_7_gravity.boot_p8 (0.017), net_14.boot_band (lead band) and "
             "net_6_outcomes.boot_p (toy panel, p %.3f) return the module's values", p6)


# --------------------------------------------------------------------------- compare
def _boot_cell(name: str, col: str, row: pd.Series, old, new) -> bool:
    """May the fix change this cell of `name` from `old` to `new`?"""
    if name in STRICT:
        return False
    if isinstance(old, (float, np.floating)) or isinstance(new, (float, np.floating)):
        if pd.isna(old) != pd.isna(new):
            return False                        # a bootstrap that newly fails, or the reverse
    if name == "net_demand_limits":
        robust = row.get("part") == "D3a" and row.get("spec") == "rx_week_tx_week"
        if col == "status":                     # only the old flag may go
            o, n = str(old), str(new)
            return robust and o.startswith(n) and "re-project" in o[len(n):]
        return robust and col in ("p_boot", "lo", "hi", "q_star")
    if name == "net_consent_paper" and col in ("lo", "hi"):
        return row.get("block") == "lpz_band"
    if name.endswith("_keys"):
        return col == "value" and bool(BOOT_KEY.search(str(row.get("key", ""))))
    return "p_boot" in col


def _same(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    if isinstance(a, (int, float, np.integer, np.floating)) and \
            isinstance(b, (int, float, np.integer, np.floating)):
        return abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(b)))
    return str(a) == str(b)


def compare(snap: Path, out: Path | None) -> None:
    """No value outside the bootstrap cells may change, STRICT outputs not at all, and every
    EXPECT_CHANGE output must show a changed bootstrap cell; list the cells that changed."""
    changed, bad = [], []
    for name in OUTPUTS:
        f0, f1 = snap / f"{name}.parquet", PROC / f"{name}.parquet"
        if not f0.exists() or not f1.exists():
            bad.append((name, "file", str(f0 if not f0.exists() else f1), "missing", "", ""))
            continue
        a, b = pd.read_parquet(f0), pd.read_parquet(f1)
        if name.endswith("_keys") and list(a.columns) == list(b.columns):
            # align on the key: B2 may add its listed keys, nothing may be removed
            ka, kb = set(a["key"]), set(b["key"])
            extra, gone = kb - ka, ka - kb
            if gone or not extra <= NEW_KEYS.get(name, set()):
                bad.append((name, "keys", -1, sorted(gone), sorted(extra - NEW_KEYS.get(
                    name, set())), ""))
                continue
            if extra:
                log.info("compare %s: %d keys added by B2: %s", name, len(extra),
                         ", ".join(sorted(extra)))
            b = b.set_index("key").loc[a["key"]].reset_index()[list(a.columns)]
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            bad.append((name, "shape", -1, a.shape, b.shape, ""))
            continue
        maxdev, n0 = 0.0, len(changed)
        for c in a.columns:
            x, y = a[c].to_numpy(), b[c].to_numpy()
            for i in range(len(a)):
                if _same(x[i], y[i]):
                    if isinstance(x[i], (float, np.floating)) and np.isfinite(x[i]) and \
                            np.isfinite(y[i]):
                        maxdev = max(maxdev, abs(float(x[i]) - float(y[i])))
                    continue
                row = a.iloc[i]
                rec = (name, c, i, x[i], y[i], row.get("key", ""))
                (changed if _boot_cell(name, c, row, x[i], y[i]) else bad).append(rec)
        n = len(changed) - n0
        if name in EXPECT_CHANGE and n == 0:
            bad.append((name, "stale", -1, "no bootstrap cell changed",
                        "the rerun may have reused stored results", ""))
        log.info("compare %-30s %6d rows: %4d bootstrap cells changed; max deviation of "
                 "unchanged numeric cells %.1e%s", name, len(a), n, maxdev,
                 " (strict: nothing may change)" if name in STRICT else "")
    if out is not None:
        pd.DataFrame(changed, columns=["output", "column", "row", "before", "after", "key"]) \
            .to_csv(out, index=False)
        log.info("compare: %d changed bootstrap cells written to %s", len(changed), out)
    for r in bad[:40]:
        log.error("compare: NOT allowed: %s", r)
    assert not bad, f"{len(bad)} changes outside the bootstrap cells, missing or stale outputs"
    log.info("check OK: %d outputs compared (%d strict); outside the bootstrap cells nothing "
             "moved (numeric tolerance %.0e relative); every output the fix should move moved",
             len(OUTPUTS), len(STRICT), TOL)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compare", type=Path, help="snapshot directory of the outputs")
    ap.add_argument("--out", type=Path, help="CSV of the changed bootstrap cells")
    args = ap.parse_args()
    setup_logging()
    t0 = time.time()
    if args.compare:
        compare(args.compare, args.out)
    else:
        net_boot.selftest()
        check_copies()
        check_paper()
    log.info("all checks passed (%.0fs)", time.time() - t0)


if __name__ == "__main__":
    main()
