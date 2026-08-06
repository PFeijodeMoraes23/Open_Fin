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
         allow_le: bool = False) -> None:
    """Compare two aligned Series of totals; record the worst relative deviation."""
    j = pd.concat([left.rename("a"), right.rename("b")], axis=1).dropna()
    if j.empty:
        results.append((check, "SKIP", None, "no overlapping keys"))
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
    verdict = "FAIL" if worst > fail else ("WARN" if worst > warn else "OK")
    results.append((check, verdict, worst, detail))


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
            _cmp("D. sum(tensor) vs of_org_week", t, o.reindex(t.index), warn, fail)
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
        j = old.merge(new, on=keys, how="left", suffixes=("_old", "_new"))
        lost = int(j["total_new"].isna().sum())
        cmp_ok = j.dropna(subset=["total_new"])
        mism = int((cmp_ok["total_old"] != cmp_ok["total_new"]).sum())
        verdict = "FAIL" if lost or mism else "OK"
        results.append(("H. old top-20 cells reproduce", verdict, None,
                        f"{lost} old cells absent, {mism} value mismatches "
                        f"(of {len(old)} old rows); new panel has {len(new)} rows"))
    else:
        results.append(("H. continuity vs pre-Phase-C", "SKIP", None, "no backup file"))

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
