# Open_Finance_Debt

Scrape **all available data** from the Open Finance Brasil citizen dashboard
([dashboard.openfinancebrasil.org.br](https://dashboard.openfinancebrasil.org.br)),
starting from the *API requests evolution* view, and normalize it into tidy panels
for debt / credit-market research.

Part of the `Open_Fin` repo (`Open-Finance/Code/Open_Fin`). Follows the `Open-Finance/Code` conventions: an
`OPEN_FINANCE` path anchor (`of_paths.py` + per-project [`utils/paths.py`](utils/paths.py)),
a `raw/` (archived downloads) + `processed/` (panels) split, and `scrape_*.py`
scripts with rotating-file logging and exponential-backoff retry.

---

## What the dashboard is (and how it serves data)

The dashboard is a **Next.js (React) single-page app**. It exposes **public,
no-auth API routes on its own host** under `https://dashboard.openfinancebrasil.org.br/api/`.
Confirmed working (HTTP `200`, `POST`, JSON):

| Endpoint | Request body (example) | Returns |
| --- | --- | --- |
| `/api/apis` | `{"phase":"open-data"}` | list of APIs for a phase (`_id, value, label, name`) |
| `/api/endpoints` | `{"phase":"open-data","apis":["opendata-accounts"]}` | endpoints grouped by API |
| `/api/organisations` | `{"role":"client","phase":"open-data","collection":"opendata"}` | participants (role = `client` or `server`) |
| `/api/updated-at` | `{"pathname":"/open-data/api-requests/evolution"}` | last-updated timestamp |

Those are the **filter / metadata** routes. The **time-series metrics** come from
`POST /api/api-requests`, which is public and no-auth like the rest. It fires only
on interaction (the first paint is server-rendered into the Next.js RSC flight),
which is why Phase-A's initial-load capture missed it — but everything is pullable
browser-free by replaying it.

Its full request body (recovered from the client bundle and the server's Zod
validator) is `{axis, phase, dates, role, apis, endpoints, transmitters,
receivers, status}`. The `transmitters` / `receivers` filters are the important
ones: they return any single institution's series, which is how the per-institution
panels, the bilateral network and the endpoint tensor are built. See
**[DISCOVERY.md](DISCOVERY.md)** — Phase A/B for the route inventory, **Phase C**
for the complete schema, verified compositions, and roster/catalog sizes.

---

## Architecture: two phases

### Phase A — Endpoint discovery (one-time) → [`scrape_1_discover_endpoints.py`](scrape_1_discover_endpoints.py)

A headless **Playwright (Chromium)** session loads each dashboard route and
records **every network request** (method, URL, POST body, status, content-type,
and a truncated response sample), plus a full **HAR** for fidelity. It exercises
the on-page filters to force the chart-data request to fire.

Output (gitignored, under `raw/_manifest/`):

- `endpoint_manifest.json` — one entry per distinct endpoint: URL, method,
  observed request payload(s), response-shape sketch.
- `*.har` — full network capture per route.

The deliverable of Phase A is the **confirmed data location, schema, and route
inventory** — see [DISCOVERY.md](DISCOVERY.md). The chart data is in the page's RSC
flight payload, not a separate endpoint; one open item remains (the date-range URL
param keys), to be resolved with a single browser interaction before the bulk pull.

### Phase B — Bulk pull → [`scrape_2_pull_dashboard.py`](scrape_2_pull_dashboard.py) … [`scrape_5`](scrape_5_monitoring.py)

Replay the metrics endpoints browser-free over the full weekly grid (every Friday
since the data start, passed as an explicit `dates` list), archive each raw
response under `raw/<phase>/`, and normalize into tidy panels in `processed/` as
CSV + Parquet. Covers api-requests (evolution / status / rankings), consents,
funnels (one Playwright step for the Server-Action hash) and the monitoring
snapshot. All dashboard pages are covered.

### Phase C — Full-filter pull → [`scrape_20`](scrape_20_of_institution_panel.py) · [`scrape_21`](scrape_21_of_network.py) · [`scrape_22`](scrape_22_of_endpoint_tensor.py)

Phase B used `{axis, dates, phase, role}` and read institution volumes off the
`axis=organisation` ranking — which the server caps at **20 rows per week**. Phase C
(2026-08) recovered the rest of the schema and removes that ceiling:

1. **Enumerate the roster** from `/api/organisations` (88/89/150 transmitters,
   0/46/60 receivers by phase) and the catalogs from `/api/apis` + `/api/endpoints`
   (32 APIs, 137 endpoints).
2. **Pull each institution individually** with a `transmitters`/`receivers` filter —
   full weekly history in one request per institution (`scrape_20`).
3. **Cross the two org filters** for the directed bilateral network — who shares
   data with whom, weekly (`scrape_21`).
4. **Cross org × `endpoints`** for the institution × endpoint × week tensor,
   classified into credit-browsing vs credit-detail vs consent/identity/... by
   [`utils/endpoint_semantics.py`](utils/endpoint_semantics.py) (`scrape_22`).

All three checkpoint into shards (resumable), archive raw JSONL, retry and report
misses rather than dropping them, and run at low process priority with a RAM-aware
pause gate ([`utils/resource_guard.py`](utils/resource_guard.py)).

---

## Layout

```text
Open_Finance_Debt/
├── utils/
│   ├── paths.py          # OPEN_FINANCE anchor + RAW/PROCESSED/LOGS/MANIFEST_DIR
│   ├── dashboard.py      # shared HTTP client (sync + async, Phase-C payload builder, RSC)
│   ├── of_shards.py      # shard checkpoint/resume, raw JSONL, atomic output writes
│   ├── endpoint_semantics.py  # endpoint -> semantic category / credit-relevance (--self-test)
│   ├── resource_guard.py # low priority + RAM-aware pause gate (yield to priority jobs)
│   └── venv_guard.py     # re-exec under project .venv if present
├── reference/            # COMMITTED — of_timeline.csv, of_endpoint_catalog.csv
├── raw/                  # gitignored — archived API responses + _manifest/ + of_panel/
├── processed/            # gitignored — tidy CSV/Parquet panels + _ofNN_parts/ shards
├── logs/                 # gitignored — rotating run logs
├── scrape_1_discover_endpoints.py   # Phase A — endpoint discovery (Playwright)
├── scrape_2_pull_dashboard.py       # dashboard api-requests: evolution, status, rankings
├── scrape_3_consents.py             # dashboard active + unique consents
├── scrape_4_funnels.py              # dashboard payment + consents funnels (Server Action)
├── scrape_5_monitoring.py           # dashboard IT-services uptime snapshot
├── scrape_6_bcb_sgs.py              # BCB SGS macro/credit time series
├── scrape_7_of_portal.py            # OF "Portal de Dados Abertos" catalog (currently empty)
├── scrape_8_of_products.py          # OF per-institution credit/investments/channels APIs
├── scrape_9_bcb_scr.py              # BCB SCR.data full credit-registry download
├── scrape_10_of_reports.py          # pre-2023 aggregate metrics from OF report PDFs
├── scrape_11_competition.py         # DEPRECATED (top-20 capped) -> scrape_20
├── scrape_20_of_institution_panel.py # full-roster per-institution volumes/status/API mix + catalog
├── scrape_21_of_network.py          # bilateral transmitter × receiver weekly matrix
├── scrape_22_of_endpoint_tensor.py  # institution × endpoint × week tensor
├── scrape_12_ibge_macro.py          # IBGE SIDRA: municipal GDP (5938) + metro-region IPCA (7060)
├── scrape_13_employment.py          # BigQuery/Base dos Dados: municipal RAIS + CAGED employment
├── panel_1_scr_aggregates.py        # SCR.data -> carteira/inadimplência by UF/cliente/modalidade
├── panel_2_endividamento_uf.py      # constructed household debt burden by UF (SCR + IBGE)
├── panel_3_competition.py           # HHI / CR4-CR8 / market share / rank / growth
├── panel_4_macro_mca.py             # master macro panel at MCA×year (GDP+employment+debt+controls)
├── make_report.py                   # figures + stats -> merged REPORT_OPFIN.md/.pdf (Part I descriptive + Part II identification, in Drafts/)
├── requirements.txt
├── README.md · DISCOVERY.md · DATA_SOURCES.md
```

See **[DATA_SOURCES.md](DATA_SOURCES.md)** for the full source map, coverage audit, and
the SCR / OF-product API specs.

## Setup

```bash
pip install -r requirements.txt
playwright install chromium       # one-time (discovery + funnel hash capture)
```

## Run

```bash
# from Open-Finance/Code/Open_Fin/  — pull every dashboard page
python Open_Finance_Debt/scrape_2_pull_dashboard.py   # api-requests: evolution, status, rankings
python Open_Finance_Debt/scrape_3_consents.py         # active + unique consents
python Open_Finance_Debt/scrape_4_funnels.py          # payment + consents funnels
python Open_Finance_Debt/scrape_5_monitoring.py       # IT-services uptime
# (re-)run discovery only if the dashboard changes:
python Open_Finance_Debt/scrape_1_discover_endpoints.py

# beyond the dashboard — BCB + per-institution open data
python Open_Finance_Debt/scrape_6_bcb_sgs.py                # BCB macro/credit/GDP/emprego/debt series
python Open_Finance_Debt/scrape_8_of_products.py --all      # per-institution products
python Open_Finance_Debt/scrape_9_bcb_scr.py --manifest-only  # SCR: see plan/sizes first
python Open_Finance_Debt/scrape_9_bcb_scr.py                # SCR: download missing years (~GB)
python Open_Finance_Debt/scrape_7_of_portal.py             # OF portal catalog (no files yet)
python Open_Finance_Debt/scrape_10_of_reports.py          # pre-2023 aggregates from OF report PDFs (Wayback fallback)

# since-2020 gap-fill: survey/registry debt indicators, distributional debt, OF prehistory
python Open_Finance_Debt/scrape_15_peic_serasa.py         # CNC PEIC (% famílias) + Serasa negativados
python Open_Finance_Debt/scrape_16_bcb_ref.py            # BCB REF annexes -> distributional comprometimento
python Open_Finance_Debt/scrape_14_of_wayback.py         # Wayback harvest of pre-2023 OF pages (sparse)
python Open_Finance_Debt/panel_5_of_prehistory.py        # splice report totals + dashboard -> of_prehistory_panel

# general macro (employment / inflation / GDP / debt) -> geographic panel
python Open_Finance_Debt/scrape_12_ibge_macro.py           # IBGE SIDRA municipal GDP + population + metro IPCA
python Open_Finance_Debt/scrape_13_employment.py --include-old-caged  # RAIS+CAGED (auto-relaunches under a Python w/ BigQuery)

# constructed regional debt-burden (after SCR is downloaded)
python Open_Finance_Debt/panel_1_scr_aggregates.py        # SCR -> carteira/inadimplência by UF (~15 min)
python Open_Finance_Debt/panel_2_endividamento_uf.py      # constructed debt-to-income by UF

# assemble the master macro panel at MCA×year (after scrape_6/12/13 + panel_2)
python Open_Finance_Debt/panel_4_macro_mca.py             # GDP + employment + UF debt + national controls

# --- the whole dashboard chain, orchestrated (preferred) --------------------
# Timed start + RAM watchdog: runs at BELOW_NORMAL priority and pauses itself
# whenever free RAM drops, so the machine's priority jobs are never squeezed.
python Open_Finance_Competition/run_of_dashboard_scrapes.py --list
python Open_Finance_Competition/run_of_dashboard_scrapes.py --not-before 2026-08-06T01:00
python Open_Finance_Competition/run_of_dashboard_scrapes.py --from 7   # resume mid-pipeline

# --- or the Phase-C scrapers individually -----------------------------------
python Open_Finance_Debt/scrape_20_of_institution_panel.py   # full-roster institution panels (~1.6k req)
python Open_Finance_Debt/scrape_21_of_network.py             # bilateral network (~13.1k req)
python Open_Finance_Debt/scrape_22_of_endpoint_tensor.py     # endpoint tensor (~7k req)
# each supports --smoke, --dry-run, --fresh and resumes from shards on re-run

# competition / market structure (from the full per-institution panel)
python Open_Finance_Debt/panel_3_competition.py           # HHI / CR4-CR8 / shares / ranks / growth

# single self-contained report — writes to  ../../Drafts/Open_Fin/Open_Finance_Debt/  (OUTSIDE the Code repo)
# make_report owns Part I + appendices (updated in place); analysis_1..12 write Part II blocks into
# the same REPORT_OPFIN.md. Bootstrapped once, it is independent of the retired REPORT/IDENTIFICATION.
python Open_Finance_Debt/make_report.py                   # -> REPORT_OPFIN.md + REPORT_OPFIN.pdf (single deliverable)
```

## Status — all pages covered

- [x] Subproject scaffold + path anchor + shared HTTP client (`utils/dashboard.py`)
- [x] Phase A — full-dashboard endpoint discovery (see [DISCOVERY.md](DISCOVERY.md))
- [x] Phase B — every page pulled into tidy panels, browser-free except a one-shot
      funnel hash capture

### Phase B outputs (`processed/`, gitignored)

| Panel | Rows | Columns | Page(s) |
| --- | --- | --- | --- |
| `api_requests_evolution_panel` | 466 | phase, date, total | Chamada de APIs → Evolução |
| `api_requests_status_panel` | 932 | phase, date, status_code, count | Chamada de APIs → Sucesso/falha |
| `api_requests_ranking_apis` | 34 | phase, api_id, api_name, total | Ranking → APIs |
| `api_requests_ranking_organisations` | 100 | phase, role, ranking, org_id, organisation, total | Ranking → Transmissores/Receptores |
| `consents_active_panel` | 356 | role, date, value | Consentimentos ativos |
| `consents_unique_panel` | 356 | role, date, cpf, cnpj | Consentimentos únicos |
| `funnels_panel` | 623 | funnel, variant, date, rate | Funil de pagamentos / consentimentos |
| `it_services_daily_uptime` | 623 | service, date, uptime_pct | Monitoramento → Serviços de TI |
| `it_services_summary` | 7 | service, days, mean/min uptime_pct | (derived) |

Weekly history coverage: open-data 2023-11-17→2026-06-26, transactional-data
2023-01-06→2026-05-29, payment-initiation 2023-05-26→2026-05-29. IT-services is a rolling
~90-day snapshot (rows accumulate across re-runs).

### Phase C outputs (`processed/`, gitignored — see DISCOVERY.md §Phase C)

| Panel | Grain | Columns | Source |
| --- | --- | --- | --- |
| `of_org_week` *(replaces the truncated version)* | institution × week | phase, role, org_id, organisation, date, total | scrape_20 |
| `of_org_status_week` | institution × week × status | + status_code, count | scrape_20 |
| `of_org_api_mix` | institution × API (all-time) | + api_id, api_name, total_alltime, share_within_org | scrape_20 |
| `of_api_week` *(replaces)* | API × week | phase, date, api_id, api_name, total | scrape_20 |
| `of_endpoint_week` *(replaces)* | endpoint × role × week, all phases | + endpoint_id, endpoint, api_group | scrape_20 |
| `of_pair_week` / `of_pair_totals` | **transmitter × receiver × week** | transmitter_id/name, receiver_id/name, total | scrape_21 |
| `of_org_endpoint_week` / `_alltime` | institution × endpoint × week | + endpoint_id, endpoint, total, resolution | scrape_22 |
| `reference/of_endpoint_catalog.csv` *(committed)* | endpoint | semantic_category, credit_relevant, alltime_total, rank_in_phase | scrape_20 |

Institution coverage: 88 (open-data) / 89+46 (transactional) / 150+60 (payment-initiation)
organisations, versus the ~20 per week the ranking exposed. Note the ranked top-20 already
carried ~100% of call *volume* (`coverage_pct` median 100.0 on the old panel), so
share-weighted indices (HHI, CR4) move little; the gain is on the **extensive margin** —
genuine participation and onboarding dates, per-institution reliability, the bilateral
network, and endpoint-level intensity — none of which existed before.

### Beyond the dashboard (BCB + per-institution open data)

| Output | What | Source |
| --- | --- | --- |
| `bcb_sgs_panel` | macro/credit series (Selic, CDI, IPCA, credit aggregates, spread, inadimplência) | BCB SGS API |
| `of_products_index` + `raw/OF_PRODUCTS/` | 84k product records / 618 endpoints / 58 institutions (credit, investments, channels) | OF per-institution open-data APIs |
| `of_portal_catalog` | OF "Portal de Dados Abertos" dataset catalog (no files yet; data == dashboard) | dados.openfinancebrasil.org.br |
| `shared/SCR/SCRData/planilhaYYYY/` | full SCR.data credit registry, monthly, 2012→2026 | BCB SCR.data (pda/desig) |
| `of_reports_metrics` | pre-2023 aggregate figures (2.7 bi calls, 6.7 mi consents, H1-2022) | OF report PDFs |

### Household debt burden (national + constructed regional)

| Output | What |
| --- | --- |
| `bcb_sgs_panel` (series 29033–29038, 29264–29266) | national comprometimento de renda + endividamento das famílias (monthly, from 2005) |
| `scr_carteira_by_uf` / `_uf_cliente` / `_modalidade` | SCR carteira_ativa, inadimplência by UF × cliente × modalidade (172 months, 2012→2026) |
| `constructed_endividamento_uf` | constructed household debt-to-income by UF (SCR PF carteira ÷ IBGE income×pop); implied national ≈ 50–52% vs BCB ~48–50% |

See [DATA_SOURCES.md](DATA_SOURCES.md) for the coverage audit and endpoint specs.

## Notes

- Public open-data dashboard; no authentication required for the routes above.
- Be polite: the discovery script throttles navigation and the bulk pull (Phase B)
  will use backoff + a modest concurrency cap.
- `git` is slow on the OneDrive path this repo lives under; data dirs are
  gitignored so they never enter version control.
