"""scrape_22c_td_client_tail.py — TD receiver x endpoint tensor for 2026-06-12 to 2026-07-31.

Author: Pedro Feijo de Moraes

Why (consent_response_handoff_2026-11-30, Pedro 2026-11-30): the consent-response
exercise runs to 2026-07-31, but the stored tensor `of_org_endpoint_week` ends on
2026-06-26 for transactional data (both roles), and it lacks the uncatalogued accounts
endpoint 160 that is live from 2026-06-12 (reply L3). This module collects, for the
transactional-data RECEIVERS only (role client):

  * weeks  = the eight Fridays 2026-06-12 to 2026-07-31. The first three overlap the
             stored tensor and are compared with it (they should agree to the call);
  * units  = every receiver with positive client calls in `of_org_week` up to 2026-07-31;
  * calls  = per receiver, one axis=date call without an endpoint filter (its total) and
             one axis=date call per endpoint of the full TD catalog plus the uncatalogued
             ids that scrape_22's national filtered scan finds (find_uncatalogued). These
             are the same three-way calls scrape_22 makes, so the files are comparable.

Nothing stored is rewritten. Outputs (paths.PROCESSED):
    of_org_endpoint_week_tdclient_tail_20261130.{csv,parquet}
        date, phase, role, org_id, organisation, endpoint_id, endpoint, total, uncatalogued
    of_org_week_tdclient_tail_20261130.{csv,parquet}
        date, phase, role, org_id, organisation, total
    of_endpoint_tdclient_tail_uncatalogued_20261130.csv   ids added, API, source
    raw/of_panel/s22c_tdclient_tail_20261130.jsonl          every payload and reply

Rate: min(logs/recommended_rate.txt, dashboard default 1.5 req/s), sequential, with
resume shards in processed/_of22c_parts/. No credentials: the API is public.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_22c_td_client_tail.py --dry-run
    python Open_Finance_Debt/scrape_22c_td_client_tail.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import os

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Re-launch THIS script under the project venv first. scrape_22 calls the same guard at
# import time with ITS OWN path; without this, importing it would re-exec scrape_22 with
# our command line (a full 70k-request scrape). After our guard, the variable below makes
# its guard a no-op.
try:
    from utils.venv_guard import ensure_project_venv
    ensure_project_venv(__file__, quiet=True)
except ImportError:
    pass
os.environ["OPEN_FINANCE_VENV_ENFORCED"] = "1"
from utils import paths                       # noqa: E402
from utils import dashboard as dh             # noqa: E402
import scrape_22_of_endpoint_tensor as s22    # noqa: E402  (find_uncatalogued, Part O)

import pandas as pd                           # noqa: E402

STAMP = "20261130"
PHASE, ROLE = "transactional-data", "client"
WEEKS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-06-12", "2026-07-31",
                                                        freq="7D")]
RATE_FILE = Path(__file__).resolve().parent.parent / "Open_Finance_Competition" / "logs" \
    / "recommended_rate.txt"
PROC, RAW = paths.PROCESSED, paths.RAW
PARTS = PROC / "_of22c_parts"
RAW_LOG = RAW / "of_panel" / f"s22c_tdclient_tail_{STAMP}.jsonl"
OUT_TENSOR = PROC / f"of_org_endpoint_week_tdclient_tail_{STAMP}"
OUT_ORG = PROC / f"of_org_week_tdclient_tail_{STAMP}"
OUT_UNCAT = PROC / f"of_endpoint_tdclient_tail_uncatalogued_{STAMP}.csv"

log = logging.getLogger("s22c")


def _iso(d) -> str:
    return str(pd.to_datetime(d).date())


def receivers() -> pd.DataFrame:
    """Receivers with positive TD client calls in of_org_week up to the last week."""
    o = pd.read_parquet(PROC / "of_org_week.parquet")
    o["date"] = o["date"].map(_iso)
    o = o[(o["phase"] == PHASE) & (o["role"] == ROLE) & (o["date"] <= WEEKS[-1])]
    pos = o.groupby(["org_id", "organisation"], as_index=False)["total"].sum()
    return pos[pos["total"] > 0][["org_id", "organisation"]].sort_values("org_id") \
        .reset_index(drop=True)


def _post(payload: dict, raw) -> list:
    rows = dh.post_json("/api/api-requests", payload)
    raw.write(json.dumps({"payload": payload, "rows": rows}, ensure_ascii=False) + "\n")
    return rows


def collect(units: pd.DataFrame, catalog: list[dict]) -> None:
    dates = [f"{d}T00:00:00.000Z" for d in WEEKS]
    PARTS.mkdir(parents=True, exist_ok=True)
    RAW_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_LOG, "a", encoding="utf-8") as raw:
        for i, u in enumerate(units.itertuples(index=False), 1):
            shard = PARTS / u.org_id[:8]
            if shard.with_suffix(".org.parquet").exists():
                continue
            f = {"receivers": [u.org_id]}
            org_rows = [{"date": _iso(r.get("date") or r.get("_id")), "phase": PHASE,
                         "role": ROLE, "org_id": u.org_id, "organisation": u.organisation,
                         "total": r.get("total") or 0}
                        for r in _post(dh.api_requests_payload("date", PHASE, dates=dates,
                                                               role=ROLE, **f), raw)]
            ten = []
            for ep in catalog:
                for r in _post(dh.api_requests_payload("date", PHASE, dates=dates, role=ROLE,
                                                       endpoints=[int(ep["_id"])], **f), raw):
                    if r.get("total"):
                        ten.append({"date": _iso(r.get("date") or r.get("_id")),
                                    "phase": PHASE, "role": ROLE, "org_id": u.org_id,
                                    "organisation": u.organisation,
                                    "endpoint_id": int(ep["_id"]), "endpoint": ep["label"],
                                    "total": r["total"],
                                    "uncatalogued": bool(ep.get("uncatalogued", False))})
            pd.DataFrame(ten, columns=["date", "phase", "role", "org_id", "organisation",
                                       "endpoint_id", "endpoint", "total", "uncatalogued"]) \
                .to_parquet(shard.with_suffix(".ten.parquet"), index=False)
            pd.DataFrame(org_rows).to_parquet(shard.with_suffix(".org.parquet"), index=False)
            log.info("[%d/%d] %s: %d endpoint-week rows", i, len(units), u.organisation,
                     len(ten))


def assemble() -> None:
    org = pd.concat([pd.read_parquet(p) for p in sorted(PARTS.glob("*.org.parquet"))])
    ten = pd.concat([pd.read_parquet(p) for p in sorted(PARTS.glob("*.ten.parquet"))])
    for df, out in ((ten, OUT_TENSOR), (org, OUT_ORG)):
        df.to_csv(out.with_suffix(".csv"), index=False)
        df.to_parquet(out.with_suffix(".parquet"), index=False)
    log.info("wrote %s (%d rows) and %s (%d rows)", OUT_TENSOR.name, len(ten),
             OUT_ORG.name, len(org))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    dh.set_logger(log)
    s22.log = log
    units = receivers()
    n_req = len(units) * (1 + dh.CATALOG_SIZES[PHASE]["endpoints"] + 1)
    log.info("%d receivers x (%d catalog endpoints + uncatalogued + total) over %d weeks: "
             "~%d requests", len(units), dh.CATALOG_SIZES[PHASE]["endpoints"], len(WEEKS),
             n_req)
    if args.dry_run:
        print(units.to_string())
        return
    rec = float(RATE_FILE.read_text().strip()) if RATE_FILE.exists() else dh.DEFAULT_MAX_RPS
    dh.set_rate_limit(min(rec, dh.DEFAULT_MAX_RPS))
    cat = [{"_id": int(e["_id"]), "label": e.get("label")} for e in dh.list_endpoints(PHASE)]
    ids = {e["_id"] for e in cat}
    grid = [f"{d}T00:00:00.000Z" for d in WEEKS]
    extra = s22.find_uncatalogued(PHASE, [ROLE], ids, grid, None)
    pd.DataFrame(extra).assign(run_date=str(dt.date.today())).to_csv(OUT_UNCAT, index=False)
    cat += [{"_id": e["endpoint_id"], "label": f"uncatalogued:{e['endpoint_id']}",
             "uncatalogued": True} for e in extra]
    log.info("catalog: %d endpoints (%d uncatalogued: %s)", len(cat), len(extra),
             [e["endpoint_id"] for e in extra])
    collect(units, cat)
    assemble()


if __name__ == "__main__":
    main()
