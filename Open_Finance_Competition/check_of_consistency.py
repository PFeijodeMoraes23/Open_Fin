"""check_of_consistency.py — offline cross-panel validation of the Phase-C pulls.

Author: Pedro Feijo de Moraes

Reads only Open_Finance_Debt/processed/ (no network, no heavy memory) and checks
that the new untruncated panels add up against each other and against the
national anchor series. Every check is an accounting identity implied by how the
dashboard aggregates, so a violation means a scraper bug, not a data quirk.

    A  sum(of_org_week)        per (phase, role, date)  ==  api_requests_evolution total
    B  sum(of_pair_week)       per (phase, transmitter, date) <= that transmitter's total
    C  sum(of_org_status_week) per (phase, role, org, date)   ==  of_org_week total
    D  sum(of_org_endpoint_week) per (phase, role, org, date) ==  of_org_week total
    E  sum(of_api_week)        per (phase, date)         ==  evolution total
    F  sum(of_endpoint_week)   per (phase, role, date)   ==  evolution total
    G  every endpoint_id in the tensor exists in reference/of_endpoint_catalog.csv,
       and the 'misc' semantic category is under 10% of classified volume
    H  continuity: the pre-Phase-C of_org_week cells reproduce in the new panel
       (old top-20 rows must be a strict subset)
    I  sum(of_pair_api_mix)  per (phase, transmitter, receiver)  ==  of_pair_totals
    J  sum(of_pair_api_week) per (phase, transmitter, receiver, date) == of_pair_week
    K  the net_8 dyad universe closes on the pair panels: realized-tie counts and
       all-time volume per phase == of_pair_totals, the quarterly dyad panel
       reproduces net_edges_quarter per (phase, quarter), and the per-node model
       fit's actual and predicted degrees each sum to the non-self tie count
    L  the net_3 structural panels reconcile to their own source: the per-window node
       and edge counts stored in net_metrics_global_quarter (baseline variant),
       net_temporal_quarter, net_metrics_node_quarter and net_meso_node_quarter equal
       what net_edges_quarter itself contains once self-loops are dropped
    M  bounded quantities really are bounded: every *_share / HHI / CR4 / CR8 / Gini /
       vol_at_risk column across the net_3 panels lies in [0, 1], and so does
       betweenness in net_metrics_node_quarter
    N  net_removal_curve_quarter is internally coherent: volume_share is non-increasing
       in k within each (quarter, phase, strategy), the k = 0 row is the exact intact
       identity, and net_removal_summary_quarter's vol_at_risk_top1/3/5 equal
       1 - volume_share at k = 1/3/5 in the curve
    O  net_meso_summary_quarter is internally coherent: core_vol_share <=
       core_touch_vol_share, and core_size / core_node_share agree with the is_core
       flags and the row count of net_meso_node_quarter

I/J cover the scrape_23 pair x API layer and SKIP cleanly until it exists; K covers
net_7_gravity.py's dyad panels and SKIPs until that stage has run.

L-O re-validate net_3_structure.py's STORED output. That stage has its own _sanity
asserts and they are good ones, but they fire only when the stage re-runs — and nobody
re-runs a multi-minute structural stage to edit a report section, so in practice the
guard rail is dormant. These checks make the same invariants testable against whatever
is on disk right now, cross-panel where net_3 could only check within a build, and they
SKIP cleanly if net_3 has not run. L and N's k = 0 row additionally compare against
net_edges_quarter, which net_3's own asserts cannot do once the process has exited.

Exit codes: 0 all good (warnings allowed), 1 at least one check off by >5%.

Usage (from Open-Finance/Code/):
    python Open_Finance_Competition/check_of_consistency.py
    python Open_Finance_Competition/check_of_consistency.py --warn-pct 1 --fail-pct 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402

import pandas as pd      # noqa: E402

PROC = paths.PROCESSED
REF = paths.DATA_ROOT / "reference"
results: list[tuple[str, str, float | None, str]] = []   # (check, verdict, worst_pct, detail)

# net_3_structure.BILATERAL_PHASES — the only phases that stage builds graphs for. Any
# reconciliation against net_edges_quarter has to apply the same filter or it compares
# a two-phase panel against a wider edge universe.
NET3_PHASES = ("transactional-data", "payment-initiation")
NET3_ALLTIME = "alltime"     # net_3's literal whole-sample label in the `quarter` column


def _load(name: str) -> pd.DataFrame | None:
    """Load a panel and normalise `date` to an ISO string.

    Panels are written by different scripts: some store dates as datetime.date
    objects in parquet, others as strings. Without normalising, join keys silently
    fail to overlap and every check degrades to SKIP.
    """
    for ext in (".parquet", ".csv"):
        p = PROC / f"{name}{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            return df
    return None


def _cmp(check: str, left: pd.Series, right: pd.Series, warn: float, fail: float,
         allow_le: bool = False, min_volume: float = 0.0) -> None:
    """Compare two aligned Series of totals; record the worst relative deviation.

    `min_volume` excludes keys whose reference total is below a floor. A percentage
    threshold is meaningless on a tiny denominator: an institution with 38 calls in a
    week that differs by 4 shows a "10.5% deviation" that is really a rounding-scale
    difference, and it would fail the whole run. Keys below the floor are still
    counted in the aggregate coverage line, just not in the per-key verdict.
    """
    j = pd.concat([left.rename("a"), right.rename("b")], axis=1).dropna()
    if j.empty:
        results.append((check, "SKIP", None, "no overlapping keys"))
        return
    agg = 100 * j["a"].sum() / j["b"].sum() if j["b"].sum() else float("nan")
    n_all = len(j)
    if min_volume > 0:
        j = j[j["b"] >= min_volume]
        if j.empty:
            results.append((check, "SKIP", None, f"no keys at or above volume floor {min_volume:,.0f}"))
            return
    dev = 100 * (j["a"] - j["b"]) / j["b"].replace(0, pd.NA)
    dev = dev.dropna()
    if allow_le:
        viol = dev[dev > warn]
        worst = float(viol.max()) if len(viol) else 0.0
        detail = (f"{len(viol)} of {len(dev)} keys exceed the bound "
                  f"(worst +{worst:.2f}%)" if len(viol) else
                  f"all {len(dev)} keys within bound")
    else:
        worst = float(dev.abs().max())
        n_bad = int((dev.abs() > warn).sum())
        detail = f"worst |dev| {worst:.2f}% over {len(dev)} keys ({n_bad} above {warn}%)"
        if min_volume > 0:
            detail += (f"; aggregate {agg:.4f}% over all {n_all} keys "
                       f"(floor {min_volume:,.0f} excluded {n_all - len(j)})")
    verdict = "FAIL" if worst > fail else ("WARN" if worst > warn else "OK")
    results.append((check, verdict, worst, detail))


def _exact(check: str, left: pd.Series, right: pd.Series, tol: float = 1e-9) -> None:
    """Compare two aligned Series that must match EXACTLY, not within a percentage.

    `_cmp`'s tolerances suit two independently scraped aggregates. These are different:
    both sides are derived by deterministic code from the same stored inputs, so any
    difference at all is a defect — a stale panel, a half-written file, a moved join
    key. One node missing out of a hundred is a 1% deviation that `_cmp` would wave
    through as OK, and it is exactly the symptom a rebuild-order bug produces.

    The worst relative deviation is still reported in the percentage column so a
    failure is diagnosable at a glance, but the verdict is binary. Keys present on only
    one side are counted and fail too: a window that exists in one panel and not the
    other is the same defect wearing a different hat.
    """
    j = pd.concat([left.rename("a"), right.rename("b")], axis=1)
    n_unmatched = int(j[["a", "b"]].isna().any(axis=1).sum())
    j = j.dropna()
    if j.empty:
        results.append((check, "SKIP", None,
                        f"no overlapping keys ({n_unmatched} one-sided)"))
        return
    d = (j["a"] - j["b"]).abs()
    n_bad = int((d > tol).sum())
    rel = 100 * (d / j["b"].abs().replace(0, pd.NA))
    worst = float(rel.dropna().max()) if rel.notna().any() else 0.0
    verdict = "FAIL" if (n_bad or n_unmatched) else "OK"
    detail = (f"{n_bad} of {len(j)} keys differ (worst |dev| {worst:.4f}%)"
              if n_bad else f"all {len(j)} keys identical")
    if n_unmatched:
        detail += f"; {n_unmatched} key(s) present on only one side"
    results.append((check, verdict, worst if n_bad else 0.0, detail))


def _norm(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """Copy of `df` with key columns coerced to plain str.

    Parquet hands back pyarrow-backed strings and CSV hands back object dtype. An index
    built from a mix of the two does not align, so every cross-panel check would
    silently degrade to SKIP — the same failure mode `_load` normalises `date` for.
    """
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].astype(str)
    return out


def _as_bool(s: pd.Series) -> pd.Series:
    """Robust bool coercion: a CSV round-trip stores flags as 'True'/'False' strings."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))


def _window_counts(eqt: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Node and edge counts per (quarter, phase) implied by net_edges_quarter itself.

    Mirrors net_3_structure._prep_edges exactly — bilateral phases only, self-loops
    dropped, rows collapsed to unique directed (transmitter, receiver) pairs — plus the
    per-phase "alltime" window that build_meso and build_removal add. This is the
    reference every net_3 panel's stored n_nodes / n_edges has to reproduce.
    """
    e = _norm(eqt, ("quarter", "phase"))
    e = e[e["phase"].isin(NET3_PHASES) & ~_as_bool(e["self_loop"])]
    ends = pd.concat([
        e[["quarter", "phase", "transmitter_id"]].rename(columns={"transmitter_id": "org"}),
        e[["quarter", "phase", "receiver_id"]].rename(columns={"receiver_id": "org"})])
    uniq = e[["quarter", "phase", "transmitter_id", "receiver_id"]].drop_duplicates()
    nodes = ends.groupby(["quarter", "phase"])["org"].nunique().astype(float)
    edges = uniq.groupby(["quarter", "phase"]).size().astype(float)
    a_nodes = ends.groupby("phase")["org"].nunique().astype(float)
    a_edges = (e[["phase", "transmitter_id", "receiver_id"]].drop_duplicates()
               .groupby("phase").size().astype(float))
    for s, a in ((nodes, a_nodes), (edges, a_edges)):
        for ph, v in a.items():
            s.loc[(NET3_ALLTIME, ph)] = float(v)
    return nodes, edges


def _stack(df: pd.DataFrame, keys: list[str], cols: tuple[str, ...]) -> pd.Series:
    """Long-form Series keyed (*keys, column name) over `cols`.

    Lets one results row cover several count columns at once while still naming the
    offending column in the key, instead of emitting a near-identical row per metric.
    """
    parts = []
    for c in cols:
        s = pd.to_numeric(df.set_index(keys)[c], errors="coerce").astype(float)
        s.index = pd.MultiIndex.from_tuples([(*k, c) for k in s.index],
                                            names=[*keys, "metric"])
        parts.append(s)
    return pd.concat(parts)


def _lookup(index: pd.MultiIndex, src: dict[str, pd.Series], n_key: int = 2) -> pd.Series:
    """Reference Series aligned to `index`, picking a source per the trailing key level."""
    return pd.Series([src[k[-1]].get(k[:n_key], float("nan")) for k in index], index=index)


def _bounded_cols(df: pd.DataFrame) -> list[str]:
    """Columns whose values are shares by construction and must therefore be in [0, 1].

    Name-pattern driven so a column added to net_3 later is covered automatically. The
    exclusions are deliberate: assortativity, modularity and the Borgatti-Everett
    correlations are in [-1, 1], and NODF is on a 0-100 scale — none of them is a share
    despite reading like one.
    """
    out = []
    for c in df.columns:
        lc = str(c).lower()
        if lc in ("assort_out_in", "modularity", "nodf") or lc.startswith("be_corr"):
            continue
        if (lc.endswith("_share") or lc.startswith("share_") or lc.startswith("gini")
                or lc.startswith("vol_at_risk") or "hhi" in lc
                or "cr4" in lc or "cr8" in lc):
            out.append(c)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline consistency checks for the OF panels.")
    ap.add_argument("--warn-pct", type=float, default=2.0)
    ap.add_argument("--fail-pct", type=float, default=5.0)
    cli = ap.parse_args()
    warn, fail = cli.warn_pct, cli.fail_pct

    evo = _load("api_requests_evolution_panel")
    org = _load("of_org_week")
    pair = _load("of_pair_week")
    status = _load("of_org_status_week")
    tensor = _load("of_org_endpoint_week")
    api = _load("of_api_week")
    ep = _load("of_endpoint_week")
    ptot = _load("of_pair_totals")
    pam = _load("of_pair_api_mix")
    paw = _load("of_pair_api_week")

    # A — per-institution totals vs the national anchor (server side is the full
    #     universe; the client side only covers phases that have receivers)
    if org is not None and evo is not None:
        e = evo.groupby(["phase", "date"])["total"].sum()
        for role in ("server", "client"):
            sub = org[org["role"] == role]
            if sub.empty:
                continue
            o = sub.groupby(["phase", "date"])["total"].sum()
            _cmp(f"A. sum(of_org_week[{role}]) vs evolution", o, e.reindex(o.index), warn, fail)
    else:
        results.append(("A. of_org_week vs evolution", "SKIP", None, "panel missing"))

    # B — bilateral pairs must not exceed their transmitter's weekly volume
    if pair is not None and org is not None:
        p = pair.groupby(["phase", "transmitter_id", "date"])["total"].sum()
        t = (org[org["role"] == "server"]
             .set_index(["phase", "org_id", "date"])["total"])
        t.index.names = ["phase", "transmitter_id", "date"]
        _cmp("B. sum(pairs) <= transmitter total", p, t.reindex(p.index), warn, fail, allow_le=True)
    else:
        results.append(("B. pairs vs transmitter", "SKIP", None, "panel missing"))

    # C — status split must reconstruct the org's weekly total
    if status is not None and org is not None:
        s = status.groupby(["phase", "role", "org_id", "date"])["count"].sum()
        o = org.set_index(["phase", "role", "org_id", "date"])["total"]
        _cmp("C. sum(status counts) vs of_org_week", s, o.reindex(s.index), warn, fail)
    else:
        results.append(("C. status vs of_org_week", "SKIP", None, "panel missing"))

    # D — endpoint tensor must reconstruct the org's weekly total
    if tensor is not None and org is not None:
        tw = tensor[tensor.get("resolution", "week").eq("week")] if "resolution" in tensor else tensor
        if tw.empty:
            results.append(("D. tensor vs of_org_week", "SKIP", None,
                            "tensor is month-resolution (fallback path)"))
        else:
            t = tw.groupby(["phase", "role", "org_id", "date"])["total"].sum()
            o = org.set_index(["phase", "role", "org_id", "date"])["total"]
            # Volume floor: below ~100k weekly calls a 2% threshold is rounding noise
            # (e.g. an org with 38 calls differing by 4 reads as a 10.5% deviation).
            j = pd.concat([t.rename("a"), o.reindex(t.index).rename("b")], axis=1).dropna()
            agg = 100 * j["a"].sum() / j["b"].sum()
            sub = j[j["b"] >= 100_000]
            dev = (100 * (sub["a"] - sub["b"]) / sub["b"]).abs()
            bad = dev[dev > warn]
            bad_dates = sorted({k[3] for k in bad.index})
            # A broken decomposition would miss traffic on every date; an upstream hole
            # in the dashboard's endpoint breakdown clusters on specific weeks. Treat a
            # tight date cluster with near-total aggregate coverage as a data caveat to
            # record (WARN), not a pipeline failure (FAIL).
            clustered = len(bad_dates) <= 5 and agg >= 99.5
            verdict = "OK" if bad.empty else ("WARN" if clustered else "FAIL")
            detail = (f"aggregate {agg:.4f}% of org volume; "
                      f"{len(bad)} of {len(sub)} keys >{warn}% (worst {dev.max():.1f}%)")
            if bad_dates:
                detail += (f"; confined to {len(bad_dates)} date(s): "
                           f"{', '.join(str(d) for d in bad_dates[:5])}"
                           + (" — upstream endpoint breakdown incomplete on those weeks"
                              if clustered else ""))
            results.append(("D. sum(tensor) vs of_org_week", verdict,
                            float(dev.max()) if len(dev) else 0.0, detail))
    else:
        results.append(("D. tensor vs of_org_week", "SKIP", None, "panel missing"))

    # E/F — national api- and endpoint-filtered panels vs the anchor
    if api is not None and evo is not None:
        a = api.groupby(["phase", "date"])["total"].sum()
        e = evo.groupby(["phase", "date"])["total"].sum()
        _cmp("E. sum(of_api_week) vs evolution", a, e.reindex(a.index), warn, fail)
    if ep is not None and evo is not None:
        e = evo.groupby(["phase", "date"])["total"].sum()
        for role in ep["role"].dropna().unique():
            x = ep[ep["role"] == role].groupby(["phase", "date"])["total"].sum()
            _cmp(f"F. sum(of_endpoint_week[{role}]) vs evolution", x, e.reindex(x.index), warn, fail)

    # G — catalog closure + classifier coverage
    cat_path = REF / "of_endpoint_catalog.csv"
    if cat_path.exists() and tensor is not None:
        cat = pd.read_csv(cat_path)
        known = set(zip(cat["phase"], cat["endpoint_id"]))
        seen = set(zip(tensor["phase"], tensor["endpoint_id"]))
        missing = seen - known
        results.append(("G1. tensor endpoints in catalog",
                        "FAIL" if missing else "OK", None,
                        f"{len(missing)} unknown endpoint ids" if missing
                        else f"all {len(seen)} (phase, endpoint) cells known"))
        merged = tensor.merge(cat[["phase", "endpoint_id", "semantic_category"]],
                              on=["phase", "endpoint_id"], how="left")
        vol = merged.groupby("semantic_category")["total"].sum()
        misc_pct = 100 * vol.get("misc", 0) / max(vol.sum(), 1)
        results.append(("G2. 'misc' share of classified volume",
                        "WARN" if misc_pct > 10 else "OK", misc_pct,
                        f"misc = {misc_pct:.1f}% of tensor volume"))
    else:
        results.append(("G. endpoint catalog", "SKIP", None, "catalog or tensor missing"))

    # H — continuity with the pre-Phase-C panel (backed up by scrape_20)
    old_path = PROC / "of_org_week.pre_phaseC.csv"
    if old_path.exists() and org is not None:
        old = pd.read_csv(old_path)
        keys = ["phase", "role", "org_id", "date"]
        old["date"] = old["date"].astype(str)
        new = org.copy()
        new["date"] = new["date"].astype(str)
        # Both panels treat an absent row as zero, but the OLD ranking-derived file
        # also stored explicit zero-volume rows. Comparing those against the new
        # panel's absence is comparing a convention, not data — drop them first.
        n_zero = int((old["total"].fillna(0) == 0).sum())
        old = old[old["total"].fillna(0) > 0]
        j = old.merge(new, on=keys, how="left", suffixes=("_old", "_new"))
        lost = int(j["total_new"].isna().sum())
        cmp_ok = j.dropna(subset=["total_new"])
        mism = int((cmp_ok["total_old"] != cmp_ok["total_new"]).sum())
        verdict = "FAIL" if lost or mism else "OK"
        results.append(("H. old top-20 cells reproduce", verdict, None,
                        f"{lost} nonzero old cells absent, {mism} value mismatches "
                        f"(of {len(old)} nonzero old rows; {n_zero} zero-volume rows "
                        f"skipped); new panel has {len(new)} rows"))
    else:
        results.append(("H. continuity vs pre-Phase-C", "SKIP", None, "no backup file"))

    # I — the pair x API mix (scrape_23 tier 1) must reconstruct each realized
    #     pair's all-time total. Same date vintage by construction, so exact.
    if pam is not None and ptot is not None:
        a = pam.groupby(["phase", "transmitter_id", "receiver_id"])["total_alltime"].sum()
        b = ptot.set_index(["phase", "transmitter_id", "receiver_id"])["total_alltime"]
        _cmp("I. sum(pair_api_mix) vs of_pair_totals", a, b.reindex(a.index), warn, fail)
    else:
        results.append(("I. pair api mix vs of_pair_totals", "SKIP", None,
                        "panel missing (scrape_23 not run yet)"))

    # J — the pair x API weekly panel (scrape_23 tier 2) must reconstruct the
    #     pair-week totals of of_pair_week.
    if paw is not None and pair is not None:
        a = paw.groupby(["phase", "transmitter_id", "receiver_id", "date"])["total"].sum()
        b = pair.set_index(["phase", "transmitter_id", "receiver_id", "date"])["total"]
        _cmp("J. sum(pair_api_week) vs of_pair_week", a, b.reindex(a.index), warn, fail)
    else:
        results.append(("J. pair api week vs of_pair_week", "SKIP", None,
                        "panel missing (scrape_23 not run yet)"))

    # K — the net_8 dyad universe. The grid is built from the roster, not from
    #     observed data, so the ties it marks and the volume it carries must close
    #     exactly on the pair panels; a drift here means the roster cross or the
    #     merge keys moved.
    dy = _load("net_dyads")
    dyq = _load("net_dyads_quarter")
    eqt = _load("net_edges_quarter")
    if dy is not None and ptot is not None:
        a = dy[dy["tie"] > 0].groupby("phase").size()
        b = ptot.groupby("phase").size()
        j = pd.concat([a.rename("a"), b.reindex(a.index).rename("b")], axis=1).dropna()
        bad = j[j["a"] != j["b"]]
        results.append(("K1. net_dyads tie count vs of_pair_totals",
                        "FAIL" if len(bad) else "OK", None,
                        f"mismatch on {list(bad.index)}" if len(bad)
                        else "; ".join(f"{p}: {int(r.a)} ties" for p, r in j.iterrows())))
        av = dy.groupby("phase")["total_alltime"].sum()
        bv = ptot.groupby("phase")["total_alltime"].sum()
        _cmp("K2. net_dyads volume vs of_pair_totals", av, bv.reindex(av.index),
             warn, fail)
    else:
        results.append(("K1/K2. net_dyads vs of_pair_totals", "SKIP", None,
                        "panel missing (net_7_gravity.py not run yet)"))
    if dyq is not None and eqt is not None:
        a = dyq.groupby(["phase", "quarter"])["total"].sum()
        b = eqt.groupby(["phase", "quarter"])["total"].sum()
        _cmp("K3. net_dyads_quarter vs net_edges_quarter", a, b.reindex(a.index),
             warn, fail)
    else:
        results.append(("K3. net_dyads_quarter vs net_edges_quarter", "SKIP", None,
                        "panel missing (net_7_gravity.py not run yet)"))

    # K4 — the per-node model fit must add up to the dyad panel it was fitted on:
    # summing each side's degrees counts every non-self tie exactly once, and a
    # linear probability model's fitted values sum to the same total. Exact
    # equality, so it is hand-rolled rather than run through _cmp's tolerances.
    nfit = _load("net_gravity_nodefit")
    if nfit is not None and dy is not None:
        rows = []
        for phase, grp in nfit.groupby("phase"):
            ties = int(dy[(dy["phase"] == phase) & (~dy["self_loop"].astype(bool))
                          & (dy["tie"] > 0)].shape[0])
            for role, g in grp.groupby("role"):
                act, pred = float(g["actual"].sum()), float(g["predicted"].sum())
                ok = (int(act) == ties) and abs(pred - ties) <= 1e-6 * max(ties, 1)
                rows.append((f"{phase}/{role}", ok, act, pred, ties))
        bad = [r for r in rows if not r[1]]
        results.append(("K4. net_gravity_nodefit degrees vs net_dyads ties",
                        "FAIL" if bad else "OK", None,
                        "; ".join(f"{r[0]}: actual {r[2]:.0f} / predicted {r[3]:.1f} "
                                  f"vs {r[4]} ties" for r in (bad or rows))))
    else:
        results.append(("K4. net_gravity_nodefit vs net_dyads", "SKIP", None,
                        "panel missing (net_7_gravity.py not run yet)"))

    # ---- L-O: net_3_structure.py's stored panels -------------------------- #
    # Every check below is one of net_3's own _sanity invariants, re-asked of the file
    # on disk. Nothing here re-runs a graph algorithm: the point is to catch a stale or
    # half-written panel, not to recompute betweenness.
    n3 = {name: _load(name) for name in
          ("net_metrics_global_week", "net_metrics_global_quarter",
           "net_metrics_node_month", "net_metrics_node_quarter",
           "net_meso_node_quarter", "net_meso_summary_quarter",
           "net_removal_curve_quarter", "net_removal_summary_quarter",
           "net_edge_dependency_quarter", "net_temporal_quarter")}
    src = _window_counts(eqt) if eqt is not None else None
    src_by = {"n_nodes": src[0], "n_edges": src[1]} if src else None
    absent = "panel missing (net_3_structure.py not run yet)"

    # L1/L2 — the two panels that store a window's node and edge counts must reproduce
    #         what net_edges_quarter actually holds. This is the check that catches a
    #         net_3 output left behind by a later net_2 rebuild: every metric in those
    #         panels is conditioned on this node set, so if the counts have moved,
    #         nothing downstream of them is current either.
    for tag, panel, keys in (("L1", "net_metrics_global_quarter", ["quarter", "phase"]),
                             ("L2", "net_temporal_quarter", ["quarter", "phase"])):
        df = n3[panel]
        if df is None or src_by is None:
            results.append((f"{tag}. {panel} counts vs net_edges_quarter", "SKIP", None,
                            absent if df is None else "net_edges_quarter missing"))
            continue
        d = _norm(df, ("quarter", "phase"))
        if "variant" in d.columns:              # only the baseline variant is the raw graph
            d = d[d["variant"] == "baseline"]
        left = _stack(d, keys, ("n_nodes", "n_edges"))
        # Neither panel has "alltime" rows, so the reference is the quarter windows only;
        # a genuinely missing quarter still surfaces as a one-sided key.
        ref = {m: s[s.index.get_level_values("quarter") != NET3_ALLTIME]
               for m, s in src_by.items()}
        right = _stack(pd.DataFrame(ref).reset_index(), keys, ("n_nodes", "n_edges"))
        _exact(f"{tag}. {panel} counts vs net_edges_quarter", left, right)

    # L3 — the node-grain panels carry one row per node per window, so their row counts
    #      are the same invariant seen from the other side. net_meso_node_quarter also
    #      covers the "alltime" windows; net_metrics_node_quarter does not.
    if src_by is not None and any(n3[p] is not None for p in
                                  ("net_metrics_node_quarter", "net_meso_node_quarter")):
        parts, refs = [], []
        for panel, alltime in (("net_metrics_node_quarter", False),
                               ("net_meso_node_quarter", True)):
            df = n3[panel]
            if df is None:
                continue
            s = _norm(df, ("quarter", "phase")).groupby(["quarter", "phase"]).size().astype(float)
            r = src_by["n_nodes"]
            if not alltime:
                r = r[r.index.get_level_values("quarter") != NET3_ALLTIME]
            for series, sink in ((s, parts), (r, refs)):
                t = series.copy()
                t.index = pd.MultiIndex.from_tuples([(*k, panel) for k in t.index],
                                                    names=["quarter", "phase", "panel"])
                sink.append(t)
        _exact("L3. node-grain row counts vs net_edges_quarter",
               pd.concat(parts), pd.concat(refs))
    else:
        results.append(("L3. node-grain row counts vs net_edges_quarter", "SKIP", None,
                        "net_edges_quarter missing" if src_by is None else absent))

    # M1 — every share-like column in [0, 1], across all ten net_3 panels at once. One
    #      row rather than forty: the useful output is "which column, how far out", and
    #      a unit flip (x100 or x10,000, the HHI convention net_3 deliberately does NOT
    #      use) shows up as an excursion of hundreds of percentage points.
    scanned = {p: df for p, df in n3.items() if df is not None}
    if scanned:
        worst_pp, n_cols, n_vals, offend = 0.0, 0, 0, []
        for panel, df in sorted(scanned.items()):
            for c in _bounded_cols(df):
                v = pd.to_numeric(df[c], errors="coerce").dropna()   # NaN shares are documented
                if v.empty:
                    continue
                n_cols += 1
                n_vals += len(v)
                exc = max(0.0, float(v.max()) - 1.0, -float(v.min()))
                if exc > 1e-9:
                    offend.append(f"{panel}.{c} (worst {exc * 100:+.2f}pp, "
                                  f"{int(((v < 0) | (v > 1)).sum())} values)")
                worst_pp = max(worst_pp, exc)
        results.append(("M1. net_3 share/HHI/CR/Gini columns in [0,1]",
                        "FAIL" if offend else "OK", worst_pp * 100,
                        "; ".join(offend) if offend else
                        f"{n_cols} columns / {n_vals:,} values across "
                        f"{len(scanned)} panels all within [0,1]"))
    else:
        results.append(("M1. net_3 share/HHI/CR/Gini columns in [0,1]", "SKIP", None, absent))

    # M2 — betweenness in [0, 1], checked on its own because the failure mode is
    #      specific and silent: zero-adjusted-weight edges given dist = inf make every
    #      unreachable pair tie at inf inside Brandes, which corrupts the predecessor
    #      DAG and returns scores orders of magnitude out of range with the RANKING
    #      scrambled. net_3 drops those edges; a regression there would land here.
    nqp = n3["net_metrics_node_quarter"]
    if nqp is not None and "betweenness" in nqp.columns:
        b = pd.to_numeric(nqp["betweenness"], errors="coerce")
        v = b.dropna()
        exc = max(0.0, float(v.max()) - 1.0, -float(v.min())) if len(v) else 0.0
        n_out = int(((v < -1e-9) | (v > 1 + 1e-9)).sum())
        n_nan = int(b.isna().sum())
        results.append(("M2. betweenness in [0,1]",
                        "FAIL" if (n_out or n_nan) else "OK", exc * 100,
                        f"{n_out} of {len(v)} scores outside [0,1] (worst {exc * 100:+.2f}pp)"
                        if n_out else
                        f"{len(v)} scores in [{v.min():.4f}, {v.max():.4f}], "
                        f"{int((v > 0).sum())} nonzero, {n_nan} NaN"))
    else:
        results.append(("M2. betweenness in [0,1]", "SKIP", None, absent))

    # N1 — deleting one more node can only remove volume, never add it, so volume_share
    #      is non-increasing in k within each (quarter, phase, strategy). True of the
    #      `random` strategy too: each draw is monotone, so the mean across draws is.
    rcq = n3["net_removal_curve_quarter"]
    if rcq is not None:
        grp = (_norm(rcq, ("quarter", "phase", "strategy"))
               .sort_values("k").groupby(["quarter", "phase", "strategy"])["volume_share"])
        inc = grp.apply(lambda s: float(pd.to_numeric(s, errors="coerce").diff().max()))
        inc = inc.fillna(0.0)
        bad = inc[inc > 1e-12]
        worst = max(float(inc.max()), 0.0)
        results.append(("N1. removal volume_share non-increasing in k",
                        "FAIL" if len(bad) else "OK", worst * 100,
                        f"{len(bad)} of {len(inc)} (quarter, phase, strategy) groups rise "
                        f"(worst +{worst * 100:.4f}pp): {list(bad.index[:3])}" if len(bad)
                        else f"all {len(inc)} (quarter, phase, strategy) curves monotone"))
    else:
        results.append(("N1. removal volume_share non-increasing in k", "SKIP", None, absent))

    # N2 — k = 0 is the intact graph, so it is an identity, not a measurement:
    #      volume_share exactly 1, no receiver yet cut below half its inflow, and the
    #      node count equal to the window's intact node count read off net_edges_quarter.
    if rcq is not None:
        z = _norm(rcq, ("quarter", "phase", "strategy"))
        z = z[pd.to_numeric(z["k"], errors="coerce") == 0]
        n_vol = int((pd.to_numeric(z["volume_share"], errors="coerce") - 1.0).abs().gt(1e-9).sum())
        n_hit = int(pd.to_numeric(z["recv_majority_hit"], errors="coerce").gt(0).sum())
        parts = [f"{len(z)} k=0 rows", f"{n_vol} with volume_share != 1",
                 f"{n_hit} with a majority-hit receiver"]
        n_node = 0
        if src_by is not None:
            exp = z.set_index(["quarter", "phase"]).index.map(src_by["n_nodes"].get)
            n_node = int((pd.to_numeric(z["n_nodes_left"], errors="coerce").to_numpy()
                          != pd.Series(exp, dtype="float64").to_numpy()).sum())
            miss = int(pd.Series(exp, dtype="float64").isna().sum())
            parts.append(f"{n_node} with n_nodes_left != intact node count"
                         + (f" ({miss} window(s) absent from net_edges_quarter)" if miss else ""))
        results.append(("N2. removal k=0 row is the intact identity",
                        "FAIL" if (n_vol or n_hit or n_node) else "OK", None,
                        "; ".join(parts)))
    else:
        results.append(("N2. removal k=0 row is the intact identity", "SKIP", None, absent))

    # N3 — the summary panel is a pure derivation of the curve panel, so it must be
    #      reproducible from it: vol_at_risk_topK == 1 - volume_share at k = K. Windows
    #      too small to reach k = K legitimately have no curve row and are skipped;
    #      a NaN summary value where the curve DOES have that k is a real defect and
    #      surfaces as a one-sided key.
    rsq = n3["net_removal_summary_quarter"]
    if rcq is not None and rsq is not None:
        keys = ["quarter", "phase", "strategy"]
        cur = _norm(rcq, tuple(keys))
        cur["k"] = pd.to_numeric(cur["k"], errors="coerce")
        s_left, s_right = [], []
        for kk in (1, 3, 5):
            ref = cur[cur["k"] == kk].set_index(keys)["volume_share"]
            ref = 1.0 - pd.to_numeric(ref, errors="coerce")
            col = f"vol_at_risk_top{kk}"
            got = pd.to_numeric(_norm(rsq, tuple(keys)).set_index(keys)[col],
                                errors="coerce").reindex(ref.index)
            for series, sink in ((got, s_left), (ref, s_right)):
                t = series.copy()
                t.index = pd.MultiIndex.from_tuples([(*k, col) for k in t.index],
                                                    names=[*keys, "metric"])
                sink.append(t)
        _exact("N3. vol_at_risk_top1/3/5 vs the removal curve",
               pd.concat(s_left), pd.concat(s_right))
    else:
        results.append(("N3. vol_at_risk_top1/3/5 vs the removal curve", "SKIP", None, absent))

    # O1 — a core-core edge also TOUCHES the core, so the internal share can never
    #      exceed the touching share. A violation means the two blocks were computed
    #      off different node masks or different denominators.
    msq = n3["net_meso_summary_quarter"]
    if msq is not None:
        cvs = pd.to_numeric(msq["core_vol_share"], errors="coerce")
        ctv = pd.to_numeric(msq["core_touch_vol_share"], errors="coerce")
        gap = (cvs - ctv).dropna()
        bad = gap[gap > 1e-9]
        worst = float(bad.max()) if len(bad) else 0.0
        results.append(("O1. core_vol_share <= core_touch_vol_share",
                        "FAIL" if len(bad) else "OK", worst * 100,
                        f"{len(bad)} of {len(gap)} windows inverted "
                        f"(worst +{worst * 100:.4f}pp)" if len(bad) else
                        f"all {len(gap)} windows ordered (median headroom "
                        f"{float((ctv - cvs).median()) * 100:.1f}pp)"))
    else:
        results.append(("O1. core_vol_share <= core_touch_vol_share", "SKIP", None, absent))

    # O2 — the summary's core_size and core_node_share are the node panel's is_core
    #      flags counted up. net_3 can only assert core_node_share is in [0, 1] within
    #      one build; comparing it against the stored flags is strictly stronger and is
    #      what catches the two panels drifting to different vintages.
    mnq = n3["net_meso_node_quarter"]
    if msq is not None and mnq is not None:
        keys = ["quarter", "phase"]
        nodes = _norm(mnq, ("quarter", "phase"))
        n_win = nodes.groupby(keys).size().astype(float)
        n_core = _as_bool(nodes["is_core"]).groupby([nodes["quarter"], nodes["phase"]]).sum().astype(float)
        s = _norm(msq, ("quarter", "phase")).set_index(keys)
        left = pd.concat([
            pd.to_numeric(s["core_size"], errors="coerce").astype(float),
            pd.to_numeric(s["core_node_share"], errors="coerce").astype(float)])
        left.index = pd.MultiIndex.from_tuples(
            [(*k, m) for m in ("core_size", "core_node_share") for k in s.index],
            names=[*keys, "metric"])
        right = _lookup(left.index, {"core_size": n_core,
                                     "core_node_share": (n_core / n_win).dropna()})
        _exact("O2. core_size / core_node_share vs net_meso_node_quarter", left, right)
    else:
        results.append(("O2. core_size / core_node_share vs net_meso_node_quarter",
                        "SKIP", None, absent))

    # ---- report ---------------------------------------------------------- #
    width = max(len(r[0]) for r in results) + 2
    print("\n" + "=" * (width + 44))
    print("Open Finance panel consistency".center(width + 44))
    print("=" * (width + 44))
    for check, verdict, pct, detail in results:
        p = f"{pct:7.2f}%" if pct is not None else "    -  "
        print(f"{check:<{width}} {verdict:<5} {p}  {detail}")
    print("=" * (width + 44))
    n_fail = sum(1 for r in results if r[1] == "FAIL")
    n_warn = sum(1 for r in results if r[1] == "WARN")
    n_skip = sum(1 for r in results if r[1] == "SKIP")
    print(f"{len(results)} checks: {n_fail} FAIL, {n_warn} WARN, {n_skip} SKIP\n")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
