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
    P  the dashboard conversion funnels hold their shape and their derivations: the
       national rates are shares on a Friday grid with one row per (funnel, variant,
       week) and the funnel/phase crosswalk intact, net_funnel_quarter and
       net_funnel_org_quarter reproduce from their weekly sources, in_network_week
       agrees with of_pair_week, funnels_org_week's rate_gt_1 flag agrees with a
       recomputation, and funnels_org_coverage accounts for every rostered slot
    Q  the payment-initiation panels close: net_pi_usage_quarter's shares sum to 1
       within each (quarter, side, class_scheme) and its volume reconciles to
       net_edges_quarter, net_pi_institutions' shares sum to 1 within (window, side)
       with out_in_ratio defined exactly on the two-sided institutions, and
       net_pi_summary's pi_share_of_td and node-set counts reproduce from
       net_edges_quarter and net_nodes

I/J cover the scrape_23 pair x API layer and SKIP cleanly until it exists; K covers
net_7_gravity.py's dyad panels and SKIPs until that stage has run.

L-O re-validate net_3_structure.py's STORED output. That stage has its own _sanity
asserts and they are good ones, but they fire only when the stage re-runs — and nobody
re-runs a multi-minute structural stage to edit a report section, so in practice the
guard rail is dormant. These checks make the same invariants testable against whatever
is on disk right now, cross-panel where net_3 could only check within a build, and they
SKIP cleanly if net_3 has not run. L and N's k = 0 row additionally compare against
net_edges_quarter, which net_3's own asserts cannot do once the process has exited.

P does the same for net_1_quality.py's funnel panels and Q for net_5_attributes.py's
payment-initiation panels. The SKIP-on-missing rule matters more here than anywhere
else in the file: the funnel scrape (scrape_4_funnels, and scrape_5_funnels_by_institution
on top of it) is OPT-IN, so a machine that has never run it holds none of the five P
panels and must see six clean SKIPs rather than six failures. Every P and Q row degrades
independently — funnels_org_week absent still leaves the national funnel checks live,
and net_edges_quarter absent still leaves the PI panels' internal checks live.

Two of these re-ask an assert the producing stage already makes (net_1's funnel shape
contract, net_5's share closure) and the rest are strictly stronger than anything those
stages can assert, because they compare panels written by DIFFERENT stages at different
times — which is exactly the drift an in-stage assert cannot see.

Exit codes: 0 all good (warnings allowed), 1 at least one check off by >5%.

Usage (from Open-Finance/Code/Open_Fin/):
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
import net_asof  # noqa: E402

import pandas as pd      # noqa: E402

PROC = paths.PROCESSED
REF = paths.DATA_ROOT / "reference"
results: list[tuple[str, str, float | None, str]] = []   # (check, verdict, worst_pct, detail)

# net_3_structure.BILATERAL_PHASES — the only phases that stage builds graphs for. Any
# reconciliation against net_edges_quarter has to apply the same filter or it compares
# a two-phase panel against a wider edge universe.
NET3_PHASES = ("transactional-data", "payment-initiation")
TD_PHASE, PI_PHASE = NET3_PHASES
NET3_ALLTIME = "alltime"     # net_3's literal whole-sample label in the `quarter` column
PH_ABBR = {TD_PHASE: "TD", PI_PHASE: "PI"}

# net_1_quality.FUNNEL_PHASE — the funnel IS the phase: the consents funnel is the
# transactional-data journey and the payment funnel the payment-initiation one. Copied
# rather than imported because importing net_1 pulls in matplotlib, and this file is
# meant to run anywhere the parquet files do.
FUNNEL_PHASE = {"consents": TD_PHASE, "payment": PI_PHASE}

# net_5_attributes._phase_membership's closed vocabulary. `td_only` cannot occur inside
# net_pi_institutions (that panel lists PI participants only) but is legal in the
# vocabulary, so it is accepted there and counted in net_pi_summary instead.
PI_MEMBERSHIP = {"pi_only", "td_only", "both"}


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
            return net_asof.finish(name, df, _load)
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

    DELIBERATELY NOT WIDENED for P and Q. The patterns match neither a bare `share` (the
    PI panels' column) nor a bare `rate` (the funnel panels'), and adding `rate` would
    sweep in funnels_org_week.rate — which is legitimately ABOVE 1 on 95 rows and must
    never fail a bound check (see P4). `_share_cols` extends the list for the PI panels
    instead, and the funnel range checks are written self-contained on `_range`.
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


def _share_cols(df: pd.DataFrame) -> list[str]:
    """`_bounded_cols` plus the bare `share` column the PI panels carry.

    A one-line widening kept OUT of `_bounded_cols` on purpose: that helper is scanned
    across all ten net_3 panels at once (M1), and a pattern loose enough to catch a bare
    name would eventually catch something that is not a share. This wrapper is applied
    only where the panel is known to have one.
    """
    bare = [c for c in df.columns if str(c).lower() == "share"]
    return list(dict.fromkeys(bare + _bounded_cols(df)))


def _range(s: pd.Series, lo: float = 0.0, hi: float = 1.0,
           tol: float = 1e-9) -> tuple[int, float, float]:
    """(count outside [lo, hi], observed min, observed max) for one numeric column.

    Self-contained rather than routed through `_bounded_cols`, because two of the three
    columns P and Q need to bound are named `rate` and `share` and neither matches that
    helper's patterns — and the third, funnels_org_week.rate, must NOT be bounded at all.
    Returning the observed range as well as the violation count lets one results row say
    both "nothing is out of range" and "here is how close it came".
    """
    v = s.dropna()
    if v.empty:
        return 0, float("nan"), float("nan")
    n_out = int(((v < lo - tol) | (v > hi + tol)).sum())
    return n_out, float(v.min()), float(v.max())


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

    # ---- P: the dashboard conversion funnels ------------------------------ #
    # OPT-IN scrape, so every row here SKIPs on a machine that never ran it, and each
    # row degrades independently of the others.
    fw = _load("net_funnel_week")
    fq = _load("net_funnel_quarter")
    foq = _load("net_funnel_org_quarter")
    fow = _load("funnels_org_week")
    fcv = _load("funnels_org_coverage")
    no_fun = "panel missing (the funnel scrape is opt-in and has not run)"

    # P1 — the national panel's shape in one row: a conversion rate really is a share,
    #      the grain really is one row per (funnel, variant, week), every week really is
    #      the Friday anchor everything else joins on, and the funnel/phase crosswalk
    #      really holds. The crosswalk is the load-bearing part — `funnel` IS the phase,
    #      so a wrong mapping would silently plot the payments funnel against the
    #      transactional-data network in every figure downstream, with no other symptom.
    if fw is not None:
        f = _norm(fw, ("phase", "funnel", "variant", "date"))
        r = pd.to_numeric(f["rate"], errors="coerce")
        n_out, lo, hi = _range(r)
        n_nan = int(r.isna().sum())
        n_dup = int(f.duplicated(["funnel", "variant", "date"]).sum())
        n_dow = int((pd.to_datetime(f["date"], errors="coerce").dt.dayofweek != 4).sum())
        bad_xw = sorted({(fn, ph) for fn, ph in
                         f[["funnel", "phase"]].drop_duplicates()
                         .itertuples(index=False, name=None)
                         if FUNNEL_PHASE.get(fn) != ph})
        n_bad = n_out + n_nan + n_dup + n_dow + len(bad_xw)
        results.append(("P1. net_funnel_week national shape",
                        "FAIL" if n_bad else "OK", max(0.0, hi - 1.0, -lo) * 100,
                        f"{len(f)} rows, rate in [{lo:.4f}, {hi:.4f}] "
                        f"({n_out} outside [0,1], {n_nan} NaN); {n_dup} duplicate "
                        f"(funnel, variant, date) keys; {n_dow} non-Friday weeks; "
                        + (f"crosswalk BROKEN: {bad_xw}" if bad_xw else
                           "crosswalk holds ("
                           + ", ".join(f"{k} -> {v}"
                                       for k, v in sorted(FUNNEL_PHASE.items())) + ")")))
    else:
        results.append(("P1. net_funnel_week national shape", "SKIP", None, no_fun))

    # P2 — net_funnel_quarter is a pure derivation of net_funnel_week, so it must
    #      reproduce from it exactly: rate_mean is that quarter's mean weekly rate,
    #      rate_end its last, n_weeks its count. n_weeks is what keeps a partial quarter
    #      (2026Q3 is the funnel's live edge) readable instead of misleading, so a stale
    #      quarter panel sitting beside a refreshed weekly one is precisely the defect
    #      worth catching — and it surfaces here as a moved mean or a one-sided key.
    if fw is not None and fq is not None:
        keys = ["quarter", "phase", "funnel", "variant"]
        w = _norm(fw, ("phase", "funnel", "variant", "date")).copy()
        w["rate"] = pd.to_numeric(w["rate"], errors="coerce")
        w["quarter"] = pd.PeriodIndex(pd.to_datetime(w["date"], errors="coerce"),
                                      freq="Q").astype(str)
        g = (w.sort_values("date").groupby(keys, as_index=False)
             .agg(rate_mean=("rate", "mean"), rate_end=("rate", "last"),
                  n_weeks=("rate", "size")))
        cols = ("rate_mean", "rate_end", "n_weeks")
        _exact("P2. net_funnel_quarter vs net_funnel_week",
               _stack(_norm(fq, tuple(keys)), keys, cols), _stack(g, keys, cols))
    else:
        results.append(("P2. net_funnel_quarter vs net_funnel_week", "SKIP", None, no_fun))

    # P3 — funnel coverage of the network's weeks. DIRECTIONAL BY DESIGN and therefore
    #      never judged: the dashboard funnel now runs PAST the network (2026-07-31
    #      against the pair panel's 2026-06-26, five weeks) because the two endpoints
    #      have different vintages. Failing on that would fail on a fact about the
    #      source, so the counts are reported in BOTH directions and stay out of the
    #      verdict entirely.
    #      What IS judged is the stored `in_network_week` flag, which carries no
    #      direction: it must be true exactly when that (phase, week) appears in
    #      of_pair_week. Every figure that shades the out-of-network span reads it, so a
    #      flag that has drifted from the pair panel mislabels the chart silently.
    if fw is not None and pair is not None:
        f = _norm(fw, ("phase", "date"))
        p = _norm(pair, ("phase", "date"))
        have = set(zip(p["phase"], p["date"]))
        exp = pd.Series([(ph, d) in have for ph, d in zip(f["phase"], f["date"])],
                        index=f.index)
        n_bad = int((_as_bool(f["in_network_week"]) != exp).sum())
        span = []
        for ph in sorted(set(f["phase"])):
            fd = set(f.loc[f["phase"] == ph, "date"])
            nd = {d for q, d in have if q == ph}
            if not nd:
                continue
            span.append(f"{PH_ABBR.get(ph, ph)} {len(fd - nd)} funnel week(s) outside "
                        f"the network / {len(nd - fd)} network week(s) with no funnel")
        results.append(("P3. funnel weeks vs the network's weeks",
                        "FAIL" if n_bad else "OK", None,
                        f"in_network_week reproduces from of_pair_week on "
                        f"{len(f) - n_bad} of {len(f)} rows"
                        + (f" ({n_bad} WRONG)" if n_bad
                           else f" ({int(exp.sum())} in network)")
                        + "; span, reported not judged: " + "; ".join(span)))
    else:
        results.append(("P3. funnel weeks vs the network's weeks", "SKIP", None,
                        no_fun if fw is None else "of_pair_week missing"))

    # P4 — funnels_org_week rates. A rate ABOVE 1 is NOT a defect here and must never
    #      fail: the organisation filter splits the numerator's and the denominator's
    #      POPULATIONS unequally — it keeps, on each side of the ratio, only what the
    #      dashboard can attribute to the named institution, and the two sides are
    #      attributable to different degrees — so a filtered numerator counts
    #      conversions whose matching denominator events were already cut away. 95 of
    #      18,393 rows land above 1 (max 238.5) on the 2026-08-27 panel.
    #      This comment used to blame cross-week attribution. That was TESTED on
    #      2026-08-27 and REFUTED: the excursions come in RUNS rather than blips (69.5%
    #      of them inside a run of >= 3 weeks; one series above 1 in 40 of its 42 weeks,
    #      39 consecutive), which a one-week lag could produce only with 10^10 growth in
    #      the denominator; there is no compensating dip beside them (neighbour/median
    #      1.00 at t-1, 1.10 at t+1, against a 1.00 placebo); and smoothing RAISES the
    #      count (95 weekly -> 112 on a four-week mean) instead of washing it out. What
    #      the excursion tracks is the FILTER: 0 of 659 national weekly rates exceed 1,
    #      0.52% of institution-weeks do, and the one bilateral pair-week ever probed
    #      came back at 1.55. A timing defect would appear at every level of
    #      aggregation, the national one included; it appears at none.
    #      The CONTRACT is unchanged by the correction. scrape_5 stores them verbatim
    #      and flags them, net_1 excludes them from its means (see P6), and this row's
    #      job is to keep that contract honest rather than to relitigate it: the stored
    #      `rate_gt_1` flag has to agree with a recomputation from `rate` — it is
    #      redundant on purpose, so it survives a CSV round-trip where a float
    #      comparison would not — and the count/max/share are reported so the excursion
    #      staying RARE stays visible, and so does the national count it is judged
    #      against.
    #      A NEGATIVE rate has no such story and is always fatal, as are a NaN rate, a
    #      duplicate key and a non-Friday week.
    if fow is not None:
        o = _norm(fow, ("funnel", "variant", "role", "org_id", "date"))
        r = pd.to_numeric(o["rate"], errors="coerce")
        gt1 = r > 1
        n_gt1 = int(gt1.sum())
        mx = float(r.max()) if r.notna().any() else float("nan")
        n_neg = int((r < -1e-12).sum())
        n_nan = int(r.isna().sum())
        n_flag = int((_as_bool(o["rate_gt_1"]) != gt1).sum())
        n_dup = int(o.duplicated(["funnel", "variant", "org_id", "date"]).sum())
        n_dow = int((pd.to_datetime(o["date"], errors="coerce").dt.dayofweek != 4).sum())
        n_bad = n_neg + n_nan + n_flag + n_dup + n_dow
        nat = ""
        if fw is not None and "rate" in fw.columns:
            nr = pd.to_numeric(fw["rate"], errors="coerce").dropna()
            if len(nr):
                nat = f" against {int((nr > 1).sum())} of {len(nr)} nationally"
        results.append(("P4. funnels_org_week rates and rate_gt_1 flag",
                        "FAIL" if n_bad else "OK", None,
                        f"{n_gt1} of {len(o)} rows "
                        f"({100 * n_gt1 / max(len(o), 1):.2f}%) exceed 1 (max {mx:.1f})"
                        f"{nat} — EXPECTED, not judged: the org filter splits the "
                        f"numerator's and the denominator's populations unequally; the "
                        f"cross-week story was refuted 2026-08-27; rate_gt_1 disagrees "
                        f"with rate > 1 on {n_flag} row(s); {n_neg} negative, {n_nan} "
                        f"NaN, {n_dup} duplicate keys, {n_dow} non-Friday weeks"))
    else:
        results.append(("P4. funnels_org_week rates and rate_gt_1 flag", "SKIP", None,
                        no_fun))

    # P5 — funnels_org_coverage is the ROSTER: one row per (funnel, variant, role, org)
    #      the dashboard was asked about, INCLUDING the institutions that answered with
    #      nothing. A silent institution vanishes from the response entirely, so without
    #      this panel "returned no weeks" and "was never asked" are indistinguishable —
    #      which is the whole reason it exists, and the reason `empty` has to agree with
    #      whether the slot actually appears in funnels_org_week. Its per-slot
    #      aggregates are a derivation of that panel and are checked against it too, so
    #      a coverage file left behind by a partial re-scrape cannot pass.
    if fcv is not None:
        slot = ["funnel", "variant", "role", "org_id"]
        c = _norm(fcv, tuple(slot))
        n_dup = int(c.duplicated(slot).sum())
        empty = _as_bool(c["empty"])
        n_bad = n_dup
        parts = [f"{len(c)} rostered (funnel, variant, role, org) slots = "
                 f"{int((~empty).sum())} with data + {int(empty.sum())} silent",
                 f"{n_dup} duplicate slots"]
        if fow is not None:
            o = _norm(fow, ("funnel", "variant", "role", "org_id", "date"))
            o["rate"] = pd.to_numeric(o["rate"], errors="coerce")
            seen = set(map(tuple, o[slot].drop_duplicates().to_numpy()))
            keyed = list(map(tuple, c[slot].to_numpy()))
            n_flag = int((empty != ~pd.Series([k in seen for k in keyed],
                                              index=c.index)).sum())
            n_orph = len(seen - set(keyed))
            g = o.groupby(slot).agg(n_obs=("date", "size"), fd=("date", "min"),
                                    ld=("date", "max"), n1=("rate_gt_1", "sum"),
                                    mx=("rate", "max"))
            k = c.set_index(slot).join(g)
            liv, sil = k[~_as_bool(k["empty"])], k[_as_bool(k["empty"])]
            n_agg = (int((pd.to_numeric(liv["n_weeks"], errors="coerce")
                          != liv["n_obs"]).sum())
                     + int((liv["first_date"].astype(str) != liv["fd"].astype(str)).sum())
                     + int((liv["last_date"].astype(str) != liv["ld"].astype(str)).sum())
                     + int((pd.to_numeric(liv["n_over_one"], errors="coerce")
                            != pd.to_numeric(liv["n1"], errors="coerce")).sum())
                     + int((pd.to_numeric(liv["max_rate"], errors="coerce") - liv["mx"])
                           .abs().gt(1e-12).sum()))
            n_sil = int((pd.to_numeric(sil["n_weeks"], errors="coerce") != 0).sum())
            n_bad += n_flag + n_orph + n_agg + n_sil
            parts += [f"{n_flag} `empty` flag(s) disagree with presence in "
                      f"funnels_org_week",
                      f"{n_orph} orphan series (in the panel, not on the roster)",
                      f"{n_agg} stored aggregate(s) "
                      f"(n_weeks/first/last/n_over_one/max_rate) do not reproduce",
                      f"{n_sil} silent slot(s) with n_weeks != 0"]
        else:
            parts.append("funnels_org_week absent — flag agreement not checked")
        results.append(("P5. funnels_org_coverage vs funnels_org_week",
                        "FAIL" if n_bad else "OK", None, "; ".join(parts)))
    else:
        results.append(("P5. funnels_org_coverage vs funnels_org_week", "SKIP", None,
                        no_fun))

    # P6 — the per-institution twin of P2, with one extra rule that has to be replicated
    #      exactly or the CHECK is wrong rather than the panel: net_1 EXCLUDES the
    #      out-of-[0,1] rows from its means (P4's 95 rows), because a ratio above 1 is a
    #      numerator and a denominator over unequally filtered populations (P4) and
    #      cannot enter a mean. So
    #      the reference aggregates only rows with rate in [0, 1]. Reproducing the panel
    #      from the unfiltered series would fail, and that failure would be this file's
    #      bug, not net_1's.
    if foq is not None and fow is not None:
        keys = ["org_id", "quarter", "funnel", "variant"]
        o = _norm(fow, ("funnel", "variant", "org_id", "date")).copy()
        o["rate"] = pd.to_numeric(o["rate"], errors="coerce")
        o = o[o["rate"].between(0, 1)]
        o["quarter"] = pd.PeriodIndex(pd.to_datetime(o["date"], errors="coerce"),
                                      freq="Q").astype(str)
        g = (o.groupby(keys, as_index=False)
             .agg(rate_mean=("rate", "mean"), n_weeks=("rate", "size")))
        cols = ("rate_mean", "n_weeks")
        _exact("P6. net_funnel_org_quarter vs funnels_org_week",
               _stack(_norm(foq, tuple(keys)), keys, cols), _stack(g, keys, cols))
    else:
        results.append(("P6. net_funnel_org_quarter vs funnels_org_week", "SKIP", None,
                        no_fun))

    # ---- Q: payment initiation -------------------------------------------- #
    # net_5_attributes builds these three from net_edges_quarter plus the node attrs.
    # Its share-closure assert is a good one, re-asked here for the usual reason: it
    # fires only when net_5 re-runs, and net_5 sits downstream of a CNPJ crosswalk
    # refresh that nobody re-runs to edit a report section.
    piu = _load("net_pi_usage_quarter")
    pii = _load("net_pi_institutions")
    pis = _load("net_pi_summary")
    nodes = _load("net_nodes")
    no_pi = "panel missing (net_5_attributes.py not run yet)"

    # Q1 — every class scheme PARTITIONS the PI roster (an unclassifiable institution
    #      goes to "unmapped", never to a dropped row), so its shares close on 1 inside
    #      every (quarter, side, scheme) that carries volume. A share that does not
    #      close means a class value was dropped or double-counted, and the report reads
    #      those shares straight out of this panel with no further arithmetic.
    if piu is not None:
        keys = ["quarter", "side", "class_scheme"]
        u = _norm(piu, ("quarter", "side", "class_scheme", "class_value"))
        sh = pd.to_numeric(u["share"], errors="coerce")
        vol = pd.to_numeric(u["total_adj"], errors="coerce")
        grp = [u[k] for k in keys]
        live = vol.groupby(grp).sum() > 0
        dev = (sh.groupby(grp).sum()[live] - 1.0).abs()
        worst = float(dev.max()) if len(dev) else 0.0
        n_sum = int((dev > 1e-9).sum())
        cols = _share_cols(u)
        n_out, lo, hi = 0, float("inf"), float("-inf")
        for c in cols:
            e, l2, h2 = _range(pd.to_numeric(u[c], errors="coerce"))
            n_out, lo, hi = n_out + e, min(lo, l2), max(hi, h2)
        ni = pd.to_numeric(u["n_institutions"], errors="coerce")
        n_cnt = int((ni.isna() | (ni < 0) | (ni % 1 != 0)).sum())
        n_neg = int((vol < 0).sum())
        # A NaN share is the documented encoding for a group with no volume at all;
        # on a LIVE group it is a division that went missing.
        n_nan = int((sh.isna().groupby(grp).sum()[live] > 0).sum())
        n_dup = int(u.duplicated([*keys, "class_value"]).sum())
        n_bad = n_sum + n_out + n_cnt + n_neg + n_nan + n_dup
        results.append(("Q1. net_pi_usage_quarter shares close on 1",
                        "FAIL" if n_bad else "OK", worst * 100,
                        f"{len(dev)} live (quarter, side, scheme) group(s), worst "
                        f"|sum(share) - 1| {worst:.2e} ({n_sum} above 1e-9); "
                        f"{len(cols)} share-like column(s) in [{lo:.4f}, {hi:.4f}] "
                        f"({n_out} outside [0,1], {n_nan} live group(s) with a NaN "
                        f"share); {n_cnt} bad n_institutions, {n_neg} negative volumes, "
                        f"{n_dup} duplicate keys"))
    else:
        results.append(("Q1. net_pi_usage_quarter shares close on 1", "SKIP", None, no_pi))

    # Q2 — the institution panel is EVERY PI participant, not a top-N, so its shares
    #      close on 1 within (window, side) by construction. `out_in_ratio` is the
    #      delicate column: it is defined ONLY for institutions with volume on BOTH
    #      sides in that window, because a one-sided institution's ratio is 0 or
    #      infinite and either would poison an average taken over the column. So the
    #      NULL PATTERN is itself the invariant — non-null exactly on the two-sided
    #      institutions — and where it is non-null the stored value must equal tx/rx in
    #      the same window. `phase_membership` is a closed vocabulary; td_only cannot
    #      occur here at all, but a value outside the three means a broken map.
    if pii is not None:
        d = _norm(pii, ("window", "org_id", "side"))
        sh = pd.to_numeric(d["share"], errors="coerce")
        dev = (sh.groupby([d["window"], d["side"]]).sum() - 1.0).abs()
        worst = float(dev.max()) if len(dev) else 0.0
        n_sum = int((dev > 1e-9).sum())
        n_out, lo, hi = 0, float("inf"), float("-inf")
        for c in _share_cols(d):
            e, l2, h2 = _range(pd.to_numeric(d[c], errors="coerce"))
            n_out, lo, hi = n_out + e, min(lo, l2), max(hi, h2)
        v = pd.to_numeric(d["total_adj"], errors="coerce")
        wide = d.assign(_v=v).pivot_table(index=["window", "org_id"], columns="side",
                                          values="_v", aggfunc="sum")
        for s in ("tx", "rx"):
            if s not in wide.columns:
                wide[s] = float("nan")
        two = (wide["tx"] > 0) & (wide["rx"] > 0)
        ref = (wide["tx"] / wide["rx"]).where(two)
        key = pd.MultiIndex.from_arrays([d["window"], d["org_id"]])
        ratio = pd.to_numeric(d["out_in_ratio"], errors="coerce")
        n_def = int((ratio.notna().to_numpy()
                     != two.reindex(key).fillna(False).to_numpy()).sum())
        n_inf = int(ratio.isin([float("inf"), float("-inf")]).sum())
        gap = (ratio.to_numpy() - ref.reindex(key).to_numpy())
        n_val = int((pd.Series(gap).abs() > 1e-9).sum())
        mem = pii["phase_membership"]
        seen = set(mem.dropna().astype(str))
        bad_mem = sorted(seen - PI_MEMBERSHIP)
        n_null = int(mem.isna().sum())
        n_bad = n_sum + n_out + n_def + n_inf + n_val + len(bad_mem) + n_null
        results.append(("Q2. net_pi_institutions shares and attributes",
                        "FAIL" if n_bad else "OK", worst * 100,
                        f"{len(dev)} (window, side) group(s), worst |sum(share) - 1| "
                        f"{worst:.2e}; share in [{lo:.4f}, {hi:.4f}] ({n_out} outside "
                        f"[0,1]); out_in_ratio non-null on {int(ratio.notna().sum())} "
                        f"row(s), {n_def} disagree with two-sidedness, {n_val} with "
                        f"tx/rx, {n_inf} infinite; phase_membership {sorted(seen)}"
                        + (f" — OUTSIDE the vocabulary: {bad_mem}" if bad_mem else "")
                        + (f", {n_null} null" if n_null else "")))
    else:
        results.append(("Q2. net_pi_institutions shares and attributes", "SKIP", None,
                        no_pi))

    # Q3 — cross-panel, and the row that actually anchors the PI section to the network:
    #      each scheme's volume inside a (quarter, side) is the WHOLE of that quarter's
    #      payment-initiation traffic, so it has to reconcile to net_edges_quarter under
    #      net_5's own filter — PI phase, self-loops dropped. A tolerance check rather
    #      than an identity because the two sides sum ~1e10 of volume in different
    #      orders; anything above the tolerance is a real leak, not float noise.
    if piu is not None and eqt is not None:
        e = _norm(eqt, ("quarter", "phase"))
        e = e[(e["phase"] == PI_PHASE) & ~_as_bool(e["self_loop"])]
        ev = pd.to_numeric(e["total_adj"], errors="coerce").fillna(0.0)
        ref = ev.groupby(e["quarter"]).sum()
        ref.loc[NET3_ALLTIME] = float(ev.sum())
        u = _norm(piu, ("quarter", "side", "class_scheme"))
        got = (pd.to_numeric(u["total_adj"], errors="coerce")
               .groupby([u["quarter"], u["side"], u["class_scheme"]]).sum())
        got.index.names = ["quarter", "side", "class_scheme"]
        _cmp("Q3. net_pi_usage_quarter volume vs net_edges_quarter", got,
             pd.Series([ref.get(k[0], float("nan")) for k in got.index],
                       index=got.index), warn, fail)
    else:
        results.append(("Q3. net_pi_usage_quarter volume vs net_edges_quarter", "SKIP",
                        None, no_pi if piu is None else "net_edges_quarter missing"))

    # Q4 — pi_share_of_td is the PI section's headline number and a pure derivation of
    #      net_edges_quarter, so it is an identity, not a measurement. Checking the
    #      RATIO rather than the two volumes it divides is deliberate twice over: a
    #      ratio moves if EITHER leg is wrong, and its scale (a few percent) is where
    #      _exact's absolute tolerance means something, which it would not on a 1e10
    #      volume. A quarter present in one panel and not the other fails as well.
    if pis is not None and eqt is not None:
        e = _norm(eqt, ("quarter", "phase"))
        e = e[~_as_bool(e["self_loop"])]
        ev = pd.to_numeric(e["total_adj"], errors="coerce").fillna(0.0)
        pq = ev[e["phase"] == PI_PHASE].groupby(e["quarter"]).sum()
        tq = ev[e["phase"] == TD_PHASE].groupby(e["quarter"]).sum()
        ref = {q: (float(pq.get(q, 0.0)) / float(tq[q])
                   if float(tq.get(q, 0.0)) > 0 else float("nan"))
               for q in sorted(set(pq.index) | set(tq.index))}
        t_all = float(ev[e["phase"] == TD_PHASE].sum())
        ref[NET3_ALLTIME] = (float(ev[e["phase"] == PI_PHASE].sum()) / t_all
                             if t_all > 0 else float("nan"))
        s = _norm(pis, ("metric", "window"))
        val = pd.to_numeric(s["value"], errors="coerce")
        got = val[s["metric"] == "pi_share_of_td"].groupby(s["window"]).first()
        idx = sorted(set(got.index) | set(ref))
        _exact("Q4. net_pi_summary pi_share_of_td vs net_edges_quarter",
               got.reindex(idx),
               pd.Series([ref.get(q, float("nan")) for q in idx], index=idx))
    else:
        results.append(("Q4. net_pi_summary pi_share_of_td vs net_edges_quarter", "SKIP",
                        None, no_pi if pis is None else "net_edges_quarter missing"))

    # Q5 — the node-set counts. net_pi_summary derives them from net_edges_quarter's
    #      phase membership; net_nodes carries the same fact as per-node is_tx/is_rx
    #      flags written by a DIFFERENT stage. So this is a genuine cross-panel identity
    #      rather than a restatement, and pi_only + td_only + both is the whole roster —
    #      the number the report's "PI is a different network" claim rests on.
    #      One caveat worth knowing if it ever fires: net_nodes' flags include self-loop
    #      participation and net_5 drops self-loops, so an institution that had ever
    #      appeared ONLY as a self-loop would show up here as a convention difference
    #      rather than a corruption. There is none today (verified: 0 such orgs).
    if pis is not None and nodes is not None:
        b = {c: _as_bool(nodes[c]) for c in
             ("is_tx_td", "is_rx_td", "is_tx_pi", "is_rx_pi") if c in nodes.columns}
        if len(b) == 4:
            pi_a, td_a = b["is_tx_pi"] | b["is_rx_pi"], b["is_tx_td"] | b["is_rx_td"]
            ref = {"n_pi_only": float((pi_a & ~td_a).sum()),
                   "n_td_only": float((td_a & ~pi_a).sum()),
                   "n_both": float((pi_a & td_a).sum()),
                   "n_pi_active": float(pi_a.sum()),
                   "n_td_active": float(td_a.sum()),
                   "n_nodes_total": float(len(nodes)),
                   "n_pi_transmitters": float(b["is_tx_pi"].sum()),
                   "n_pi_receivers": float(b["is_rx_pi"].sum()),
                   "n_pi_two_sided": float((b["is_tx_pi"] & b["is_rx_pi"]).sum())}
            s = _norm(pis, ("metric", "window"))
            got = (pd.to_numeric(s["value"], errors="coerce")
                   .groupby([s["metric"], s["window"]]).first())
            idx = pd.MultiIndex.from_tuples([(m, NET3_ALLTIME) for m in ref],
                                            names=["metric", "window"])
            _exact("Q5. net_pi_summary node sets vs net_nodes", got.reindex(idx),
                   pd.Series([ref[m] for m, _ in idx], index=idx))
        else:
            results.append(("Q5. net_pi_summary node sets vs net_nodes", "SKIP", None,
                            "net_nodes has no is_tx/is_rx phase flags"))
    else:
        results.append(("Q5. net_pi_summary node sets vs net_nodes", "SKIP", None,
                        no_pi if pis is None else "net_nodes missing"))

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
