# Open_Finance_Debt

Scrape **all available data** from the Open Finance Brasil citizen dashboard
([dashboard.openfinancebrasil.org.br](https://dashboard.openfinancebrasil.org.br)),
starting from the *API requests evolution* view, and normalize it into tidy panels
for debt / credit-market research.

Part of the `Open-Finance/Code` repo. Follows the repo conventions: an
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

These are **filter / metadata** routes. The actual **time-series metrics** behind
each chart are **not** served by a separate JSON endpoint — Phase A discovery
confirmed they are **server-rendered into the page's Next.js RSC flight payload**
(`self.__next_f.push([1,"…"])`). See **[DISCOVERY.md](DISCOVERY.md)** for the
confirmed data location, schema, route inventory, and the exact filter payloads.
Scraping is split into two phases accordingly.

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

### Phase B — Bulk pull → [`scrape_2_pull_dashboard.py`](scrape_2_pull_dashboard.py) *(stub; built next round)*

Pull each `(phase, section)` page over the full date range with `requests`/`aiohttp`
(no browser), extract the embedded RSC `{"data":[…]}` array, and normalize it:

1. **Enumerate filters** from the metadata routes:
   `/api/apis` (per phase) → `/api/endpoints` (per phase+api) →
   `/api/organisations` (per phase+role).
2. **Walk the full surface** — the Cartesian product of:
   - **phases:** `open-data`, `transactional-data`, `payment-initiation`
   - **sections:** `api-requests/evolution`, `ranking/apis`,
     `ranking/transmitters`, `ranking/receivers`, `consents`,
     `availability/performance` *(actual set per phase comes from discovery)*
   - **APIs / endpoints / organisations / roles**, and the **full date range**
     (windowed / paginated).
3. **Archive** each raw response to `raw/<phase>/<section>/<filter-hash>.json`.
4. **Normalize** into tidy panels in `processed/` as CSV (repo default) + Parquet.

---

## Layout

```text
Open_Finance_Debt/
├── utils/
│   ├── paths.py          # OPEN_FINANCE anchor + RAW/PROCESSED/LOGS/MANIFEST_DIR
│   ├── dashboard.py      # shared HTTP client (endpoints, fridays, action replay, RSC)
│   └── venv_guard.py     # re-exec under project .venv if present
├── raw/                  # gitignored — archived API responses + _manifest/
├── processed/            # gitignored — tidy CSV/Parquet panels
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
├── scrape_11_competition.py         # institution×week + api×week volumes (for competition metrics)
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
# from Open-Finance/Code/  — pull every dashboard page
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

# competition / market structure (from the dashboard rankings)
python Open_Finance_Debt/scrape_11_competition.py         # institution×week + api×week volumes
python Open_Finance_Debt/panel_3_competition.py           # HHI / CR4-CR8 / shares / ranks / growth

# single self-contained report — writes to  ../Drafts/Open_Finance_Debt/  (OUTSIDE the Code repo)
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
