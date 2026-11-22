"""scrape_22b_endpoint_requery.py — re-query the endpoint breakdown of flagged org-weeks.

Author: Pedro Feijo de Moraes

Why (coding handoff Part L3, 2026-11-20): net_1_quality flags 2026-06-12/19/26 as
`endpoint_tensor_incomplete` — for some institutions the per-endpoint counts collected
in August 2026 (scrape_22) sum to less than 98% of the institution's own weekly total
(of_org_week). The paper conjectured a publication lag. This module re-asks the
dashboard, now, for exactly the cells that decide it:

  * units  = every (phase, role, org) with at least one flagged cell, found with
             net_1's rule (coverage < 98% on an org-week of at least 100,000 calls);
  * weeks  = the three flagged Fridays plus the three Fridays before them (control);
  * calls  = per unit, ONE axis=date request without an endpoint filter (the org's
             weekly total now) and, per endpoint of the phase's FULL catalog, ONE
             axis=date request with endpoints=[id] (the same 3-way call scrape_22
             made in August, so the two collections differ only in their date).

Nothing stored is rewritten. Outputs, beside the August panels:
    raw/of_panel/s22b_requery_<stamp>.jsonl          every payload and reply, verbatim
    processed/_of22b_parts/<unit>.parquet              resume shards
    processed/of_org_endpoint_week_requery_<stamp>.{csv,parquet}
        date, phase, role, org_id, organisation, endpoint_id, endpoint, total
    processed/of_org_week_requery_<stamp>.{csv,parquet}
        date, phase, role, org_id, organisation, total
    processed/of_endpoint_requery_compare_<stamp>.csv
        one row per (unit, week): August org total, tensor sum and coverage, the same
        three now, and the verdict (closed / unchanged / revised)

Rate: min(logs/recommended_rate.txt from probe_rate.py, dashboard default 1.5 req/s),
sequential. No credentials: the dashboard API is public.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_22b_endpoint_requery.py --dry-run
    python Open_Finance_Debt/scrape_22b_endpoint_requery.py
    python Open_Finance_Debt/scrape_22b_endpoint_requery.py --compare-only
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import paths            # noqa: E402
from utils import dashboard as dh  # noqa: E402

import pandas as pd                # noqa: E402

STAMP = "20261122"
FLAGGED = ["2026-06-12", "2026-06-19", "2026-06-26"]
CONTROL = ["2026-05-22", "2026-05-29", "2026-06-05"]
WEEKS = CONTROL + FLAGGED
FLOOR_PCT, MIN_VOLUME = 98.0, 100_000.0          # net_1_quality.tensor_flags
REVISION_TOL = 0.001                               # |Δ org total| / August total
RATE_FILE = Path(__file__).resolve().parent.parent / "Open_Finance_Competition" / "logs" \
    / "recommended_rate.txt"

PROC, RAW = paths.PROCESSED, paths.RAW
PARTS = PROC / "_of22b_parts"
RAW_LOG = RAW / "of_panel" / f"s22b_requery_{STAMP}.jsonl"
OUT_TENSOR = PROC / f"of_org_endpoint_week_requery_{STAMP}"
OUT_ORG = PROC / f"of_org_week_requery_{STAMP}"
OUT_CMP = PROC / f"of_endpoint_requery_compare_{STAMP}.csv"
OUT_EXTRA = PROC / f"of_org_endpoint_week_requery_uncatalogued_{STAMP}"

log = logging.getLogger("s22b")


def _iso(d) -> str:
    return str(pd.to_datetime(d).date())


def _org_filter(role: str, org_id: str) -> dict:          # same as scrape_22
    return {"transmitters": [org_id]} if role == "server" else {"receivers": [org_id]}


def august() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stored August collection, restricted to the six weeks (read-only)."""
    org = pd.read_parquet(PROC / "of_org_week.parquet")
    ten = pd.read_parquet(PROC / "of_org_endpoint_week.parquet")
    for d in (org, ten):
        d["date"] = d["date"].map(_iso)
    return org[org["date"].isin(WEEKS)], ten[ten["date"].isin(WEEKS)]


def coverage(org: pd.DataFrame, ten: pd.DataFrame) -> pd.DataFrame:
    """net_1's coverage per (phase, role, org, week), without its volume screen."""
    key = ["phase", "role", "org_id", "date"]
    o = org.groupby(key, as_index=False)["total"].sum().rename(columns={"total": "org_total"})
    t = ten.groupby(key, as_index=False)["total"].sum().rename(columns={"total": "tensor_total"})
    c = o.merge(t, on=key, how="left").fillna({"tensor_total": 0})
    c["coverage_pct"] = 100 * c["tensor_total"] / c["org_total"]
    return c


def flagged_units(org: pd.DataFrame, ten: pd.DataFrame) -> pd.DataFrame:
    c = coverage(org, ten)
    bad = c[(c["org_total"] >= MIN_VOLUME) & (c["coverage_pct"] < FLOOR_PCT)
            & c["date"].isin(FLAGGED)]
    names = org.drop_duplicates(["phase", "role", "org_id"])[
        ["phase", "role", "org_id", "organisation"]]
    return (bad[["phase", "role", "org_id"]].drop_duplicates()
            .merge(names, on=["phase", "role", "org_id"], how="left")
            .sort_values(["phase", "role", "org_id"]).reset_index(drop=True))


def _post(payload: dict, raw) -> list:
    rows = dh.post_json("/api/api-requests", payload)
    raw.write(json.dumps({"payload": payload, "rows": rows}, ensure_ascii=False) + "\n")
    return rows


def fetch_unit(u, catalog: list[dict], dates: list[str], raw) -> tuple[list, list]:
    f = _org_filter(u.role, u.org_id)
    org_rows = [{"date": _iso(r.get("date") or r.get("_id")), "phase": u.phase,
                 "role": u.role, "org_id": u.org_id, "organisation": u.organisation,
                 "total": r.get("total") or 0}
                for r in _post(dh.api_requests_payload("date", u.phase, dates=dates,
                                                       role=u.role, **f), raw)]
    ten_rows = []
    for ep in catalog:
        eid = int(ep["_id"] if ep.get("_id") is not None else ep["value"])
        for r in _post(dh.api_requests_payload("date", u.phase, dates=dates, role=u.role,
                                               endpoints=[eid], **f), raw):
            if r.get("total"):
                ten_rows.append({"date": _iso(r.get("date") or r.get("_id")),
                                 "phase": u.phase, "role": u.role, "org_id": u.org_id,
                                 "organisation": u.organisation, "endpoint_id": eid,
                                 "endpoint": ep.get("label") or ep.get("value"),
                                 "total": r["total"]})
    return org_rows, ten_rows


def collect(units: pd.DataFrame) -> None:
    dates = [f"{d}T00:00:00.000Z" for d in WEEKS]
    PARTS.mkdir(parents=True, exist_ok=True)
    RAW_LOG.parent.mkdir(parents=True, exist_ok=True)
    catalogs = {p: dh.list_endpoints(p) for p in units["phase"].unique()}
    for p, c in catalogs.items():
        log.info("[catalog] %s: %d endpoints", p, len(c))
    with open(RAW_LOG, "a", encoding="utf-8") as raw:
        for i, u in enumerate(units.itertuples(index=False), 1):
            shard = PARTS / f"{u.phase}__{u.role}__{u.org_id[:8]}"
            if (shard.with_suffix(".org.parquet")).exists():
                continue
            org_rows, ten_rows = fetch_unit(u, catalogs[u.phase], dates, raw)
            pd.DataFrame(ten_rows).to_parquet(shard.with_suffix(".ten.parquet"))
            pd.DataFrame(org_rows).to_parquet(shard.with_suffix(".org.parquet"))  # last = done
            log.info("[%d/%d] %s/%s %s: %d endpoint-week rows", i, len(units), u.phase,
                     u.role, u.organisation, len(ten_rows))
    org = pd.concat([pd.read_parquet(p) for p in sorted(PARTS.glob("*.org.parquet"))])
    ten = pd.concat([pd.read_parquet(p) for p in sorted(PARTS.glob("*.ten.parquet"))])
    for df, out in ((ten, OUT_TENSOR), (org, OUT_ORG)):
        df.to_csv(out.with_suffix(".csv"), index=False)
        df.to_parquet(out.with_suffix(".parquet"), index=False)
    log.info("wrote %s (%d rows) and %s (%d rows)", OUT_TENSOR.name, len(ten),
             OUT_ORG.name, len(org))


def collect_extra(units: pd.DataFrame, ids: list[int]) -> None:
    """Endpoint ids the /api/endpoints catalog does not list (found 2026-11-22: id 160,
    API 'accounts', live from 2026-06-12). Same 3-way call as the catalog walk."""
    dates = [f"{d}T00:00:00.000Z" for d in WEEKS]
    rows = []
    with open(RAW_LOG, "a", encoding="utf-8") as raw:
        for u in units.itertuples(index=False):
            f = _org_filter(u.role, u.org_id)
            for eid in ids:
                for r in _post(dh.api_requests_payload("date", u.phase, dates=dates,
                                                       role=u.role, endpoints=[eid], **f), raw):
                    if r.get("total"):
                        rows.append({"date": _iso(r.get("date") or r.get("_id")),
                                     "phase": u.phase, "role": u.role, "org_id": u.org_id,
                                     "organisation": u.organisation, "endpoint_id": eid,
                                     "endpoint": f"uncatalogued:{eid}", "total": r["total"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_EXTRA.with_suffix(".csv"), index=False)
    df.to_parquet(OUT_EXTRA.with_suffix(".parquet"), index=False)
    log.info("wrote %s (%d rows)", OUT_EXTRA.name, len(df))


def compare(units: pd.DataFrame, org_a: pd.DataFrame, ten_a: pd.DataFrame) -> pd.DataFrame:
    org_n = pd.read_parquet(OUT_ORG.with_suffix(".parquet"))
    ten_n = pd.read_parquet(OUT_TENSOR.with_suffix(".parquet"))
    extra = OUT_EXTRA.with_suffix(".parquet")
    ten_x = pd.read_parquet(extra) if extra.exists() else ten_n.iloc[0:0]
    key = ["phase", "role", "org_id", "date"]
    keep = units[["phase", "role", "org_id"]]
    a = coverage(org_a, ten_a).merge(keep, on=keep.columns.tolist())
    n = coverage(org_n, ten_n)
    c = a.merge(n, on=key, how="outer", suffixes=("_aug", "_now"))
    c = c.merge(units, on=["phase", "role", "org_id"], how="left")
    c["week"] = c["date"].map(lambda d: "flagged" if d in FLAGGED else "control")
    c["org_rev_pct"] = 100 * (c["org_total_now"] / c["org_total_aug"] - 1)
    c["tensor_change_pct"] = 100 * (c["tensor_total_now"] / c["tensor_total_aug"] - 1)
    c["flagged_aug"] = (c["org_total_aug"] >= MIN_VOLUME) & (c["coverage_pct_aug"] < FLOOR_PCT)
    x = (ten_x.groupby(key, as_index=False)["total"].sum()
         .rename(columns={"total": "uncatalogued_total"}))
    c = c.merge(x, on=key, how="left").fillna({"uncatalogued_total": 0})
    c["coverage_pct_with_uncatalogued"] = (100 * (c["tensor_total_now"] + c["uncatalogued_total"])
                                           / c["org_total_now"])

    def verdict(r) -> str:
        if not r.flagged_aug:
            return "not flagged in August"
        if abs(r.org_rev_pct) > 100 * REVISION_TOL:
            return "revised (org total changed)"
        if r.coverage_pct_now >= FLOOR_PCT:
            return "closed (detail filled in)"
        if abs(r.tensor_change_pct) <= 100 * REVISION_TOL:
            return "unchanged"
        return "partly closed"

    c["verdict"] = c.apply(verdict, axis=1)
    cols = ["date", "week", "phase", "role", "org_id", "organisation", "org_total_aug",
            "tensor_total_aug", "coverage_pct_aug", "org_total_now", "tensor_total_now",
            "coverage_pct_now", "org_rev_pct", "tensor_change_pct", "uncatalogued_total",
            "coverage_pct_with_uncatalogued", "flagged_aug", "verdict"]
    c = c[cols].sort_values(["date", "role", "organisation"])
    c.to_csv(OUT_CMP, index=False)
    log.info("wrote %s (%d rows)", OUT_CMP.name, len(c))
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="list units and request count")
    ap.add_argument("--compare-only", action="store_true", help="skip the network")
    ap.add_argument("--extra-endpoints", type=int, nargs="*", default=None,
                    help="uncatalogued endpoint ids to query for the units (e.g. 160); "
                         "skips the catalog walk")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    dh.set_logger(log)
    org_a, ten_a = august()
    units = flagged_units(org_a, ten_a)
    n_req = len(units) * (1 + sum(dh.CATALOG_SIZES[p]["endpoints"] for p in units["phase"]) /
                          max(len(units), 1))
    log.info("%d flagged units; ~%d requests over %d weeks", len(units), n_req, len(WEEKS))
    if args.dry_run:
        print(units.to_string())
        return
    if not args.compare_only:
        rec = float(RATE_FILE.read_text().strip()) if RATE_FILE.exists() else dh.DEFAULT_MAX_RPS
        rps = min(rec, dh.DEFAULT_MAX_RPS)
        dh.set_rate_limit(rps)
        log.info("request rate %.2f req/s (probe_rate recommends %.2f)", rps, rec)
        if args.extra_endpoints:
            collect_extra(units, args.extra_endpoints)
        else:
            collect(units)
    c = compare(units, org_a, ten_a)
    s = (c[c["week"] == "flagged"].groupby(["date", "verdict"]).size())
    print(s.to_string())


if __name__ == "__main__":
    main()
