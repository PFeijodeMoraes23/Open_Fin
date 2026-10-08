"""scrape_1_discover_endpoints.py — Phase A: discover the dashboard's data endpoints.

Author: Pedro Feijo de Moraes

The Open Finance Brasil citizen dashboard (https://dashboard.openfinancebrasil.org.br)
is a Next.js SPA. Its filter/metadata routes are public and known
(/api/apis, /api/endpoints, /api/organisations, /api/updated-at), but the endpoint
that returns the actual time-series metrics behind each chart is NOT discoverable
by static bundle analysis — it most likely arrives via a Next.js Server Action /
RSC payload.

This script loads each dashboard route in headless Chromium (Playwright), records
EVERY network request (method, URL, POST body, status, content-type, response
sample), exercises the on-page filters to force the chart-data request to fire,
and writes:

    raw/_manifest/endpoint_manifest.json   one entry per distinct endpoint
    raw/_manifest/session.har              full network capture (bodies embedded)

Inspect endpoint_manifest.json to confirm the real metrics endpoint + payload
before building Phase B (scrape_2_pull_dashboard.py).

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_1_discover_endpoints.py
    python Open_Finance_Debt/scrape_1_discover_endpoints.py --headed
    python Open_Finance_Debt/scrape_1_discover_endpoints.py --routes /open-data/api-requests/evolution
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# --- project bootstrap (path anchor + optional venv re-exec) -----------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv
    ensure_project_venv(__file__, quiet=True)
except Exception:
    pass
from utils import paths  # noqa: E402

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_URL = "https://dashboard.openfinancebrasil.org.br"

# The three operational "phases" the dashboard segments data by.
PHASES = ["open-data", "transactional-data", "payment-initiation"]

# Candidate section paths under each phase. Not every section exists for every
# phase; routes that 404 simply yield nothing and are skipped. Discovery confirms
# the real set.
SECTIONS = [
    "api-requests/evolution",
    "ranking/apis",
    "ranking/transmitters",
    "ranking/receivers",
    "consents",
    "availability",
    "performance",
]

# Known public metadata routes — actively probed so their request/response schema
# is always captured even if the page doesn't call them on load.
METADATA_PROBES = [
    ("/api/apis", lambda phase: {"phase": phase}),
    ("/api/organisations", lambda phase: {"role": "client", "phase": phase, "collection": "opendata"}),
    ("/api/organisations", lambda phase: {"role": "server", "phase": phase, "collection": "opendata"}),
    ("/api/updated-at", lambda phase: {"pathname": f"/{phase}/api-requests/evolution"}),
]

SAMPLE_CHARS = 6000          # max chars of a response body kept in the manifest
NAV_TIMEOUT_MS = 45_000
SETTLE_MS = 3_500            # extra wait after networkidle for lazy XHRs
APPLY_BUTTON_RX = r"(?i)aplicar|filtrar|buscar|atualizar|consultar|pesquisar|apply|search"

log = logging.getLogger("discover")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "discover.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _all_routes() -> list[str]:
    return [f"/{p}/{s}" for p in PHASES for s in SECTIONS]


def _is_interesting(url: str, method: str, resource_type: str) -> bool:
    return ("/api/" in url) or (resource_type in ("xhr", "fetch")) or (method == "POST")


def _endpoint_key(method: str, url: str) -> str:
    # Group by method + path (drop query string and host) so repeated calls with
    # different params collapse into one endpoint entry.
    path = url.split(BASE_URL, 1)[-1].split("?", 1)[0]
    return f"{method} {path}"


def _merge_into_manifest(manifest: dict, *, method: str, url: str, status: int,
                         req_payload, req_ct, resp_ct, sample, route: str,
                         source: str) -> None:
    key = _endpoint_key(method, url)
    ep = manifest["endpoints"].setdefault(key, {
        "method": method,
        "example_url": url,
        "statuses": [],
        "request_content_types": [],
        "response_content_types": [],
        "request_payloads": [],
        "response_sample": None,
        "seen_on_routes": [],
        "sources": [],
    })
    if status not in ep["statuses"]:
        ep["statuses"].append(status)
    if req_ct and req_ct not in ep["request_content_types"]:
        ep["request_content_types"].append(req_ct)
    if resp_ct and resp_ct not in ep["response_content_types"]:
        ep["response_content_types"].append(resp_ct)
    if req_payload:
        payload_str = req_payload if isinstance(req_payload, str) else json.dumps(req_payload, ensure_ascii=False)
        if payload_str not in ep["request_payloads"]:
            ep["request_payloads"].append(payload_str[:2000])
    if sample and not ep["response_sample"]:
        ep["response_sample"] = sample
    if route and route not in ep["seen_on_routes"]:
        ep["seen_on_routes"].append(route)
    if source not in ep["sources"]:
        ep["sources"].append(source)


def _read_body_sample(response, resp_ct: str) -> str | None:
    try:
        ct = (resp_ct or "").lower()
        if "json" in ct or "text" in ct or "javascript" in ct or ct == "":
            return response.text()[:SAMPLE_CHARS]
    except Exception:
        return None
    return None


def _try_apply_filters(page) -> None:
    """Best-effort: click any apply/search button to force the chart data to load."""
    try:
        btn = page.get_by_role("button", name=__import__("re").compile(APPLY_BUTTON_RX))
        if btn.count() > 0:
            btn.first.click(timeout=4000)
            page.wait_for_load_state("networkidle", timeout=NAV_TIMEOUT_MS)
    except Exception:
        pass


def discover(routes: list[str], headed: bool) -> dict:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # pragma: no cover
        log.error("Playwright not installed: %s", exc)
        log.error("Run:  pip install -r Open_Finance_Debt/requirements.txt && playwright install chromium")
        raise SystemExit(2)

    manifest = {
        "base_url": BASE_URL,
        "captured_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "routes_requested": routes,
        "routes_loaded": [],
        "endpoints": {},
    }

    captured: list[dict] = []  # per-route response metadata (filled by event handler)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not headed)
        context = browser.new_context(
            record_har_path=str(paths.MANIFEST_DIR / "session.har"),
            record_har_content="embed",
            locale="pt-BR",
        )
        context.set_default_navigation_timeout(NAV_TIMEOUT_MS)
        page = context.new_page()

        def on_response(response):
            try:
                req = response.request
                if _is_interesting(response.url, req.method, req.resource_type):
                    captured.append({
                        "url": response.url,
                        "method": req.method,
                        "status": response.status,
                        "req_payload": req.post_data,
                        "req_ct": req.headers.get("content-type"),
                        "resp_ct": response.headers.get("content-type"),
                        "_response": response,
                    })
            except Exception:
                pass

        page.on("response", on_response)

        # --- 1) Visit each route and harvest its network traffic ---
        for route in routes:
            url = BASE_URL + route
            captured.clear()
            log.info("Visiting %s", url)
            try:
                resp = page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
                top_status = resp.status if resp else None
            except Exception as exc:
                log.warning("  goto failed: %s", exc)
                continue
            try:
                page.wait_for_load_state("networkidle", timeout=NAV_TIMEOUT_MS)
            except Exception:
                pass
            _try_apply_filters(page)
            page.wait_for_timeout(SETTLE_MS)

            if top_status and top_status < 400:
                manifest["routes_loaded"].append({"route": route, "status": top_status})

            n = 0
            for c in list(captured):
                resp_obj = c.pop("_response", None)
                sample = _read_body_sample(resp_obj, c["resp_ct"]) if resp_obj else None
                _merge_into_manifest(
                    manifest, method=c["method"], url=c["url"], status=c["status"],
                    req_payload=c["req_payload"], req_ct=c["req_ct"], resp_ct=c["resp_ct"],
                    sample=sample, route=route, source="page",
                )
                n += 1
            log.info("  route status=%s, captured %d interesting requests", top_status, n)

        # --- 2) Actively probe the known metadata routes across all phases ---
        log.info("Active-probing known metadata routes ...")
        for path_, payload_fn in METADATA_PROBES:
            for phase in PHASES:
                payload = payload_fn(phase)
                url = BASE_URL + path_
                try:
                    api_resp = context.request.post(
                        url, data=payload,
                        headers={"content-type": "application/json", "accept": "application/json"},
                        timeout=NAV_TIMEOUT_MS,
                    )
                    sample = None
                    try:
                        sample = api_resp.text()[:SAMPLE_CHARS]
                    except Exception:
                        pass
                    _merge_into_manifest(
                        manifest, method="POST", url=url, status=api_resp.status,
                        req_payload=payload, req_ct="application/json",
                        resp_ct=api_resp.headers.get("content-type"),
                        sample=sample, route=f"probe:{phase}", source="probe",
                    )
                    log.info("  probe POST %s %s -> %s", path_, payload, api_resp.status)
                except Exception as exc:
                    log.warning("  probe POST %s failed: %s", path_, exc)

        context.close()   # flushes the HAR
        browser.close()

    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Discover Open Finance Brasil dashboard data endpoints.")
    ap.add_argument("--routes", nargs="*", default=None,
                    help="Specific route paths to visit (default: all phases x sections).")
    ap.add_argument("--headed", action="store_true", help="Run with a visible browser window.")
    args = ap.parse_args()

    _setup_logging()
    routes = args.routes if args.routes else _all_routes()
    log.info("Discovery starting: %d route(s)", len(routes))

    manifest = discover(routes, headed=args.headed)

    out = paths.MANIFEST_DIR / "endpoint_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    eps = manifest["endpoints"]
    log.info("Done. %d distinct endpoint(s) across %d loaded route(s).",
             len(eps), len(manifest["routes_loaded"]))
    log.info("Manifest: %s", out)
    log.info("HAR:      %s", paths.MANIFEST_DIR / "session.har")
    # Quick console summary of what we found.
    for key, ep in sorted(eps.items()):
        log.info("  %-45s statuses=%s payloads=%d", key, ep["statuses"], len(ep["request_payloads"]))


if __name__ == "__main__":
    main()
