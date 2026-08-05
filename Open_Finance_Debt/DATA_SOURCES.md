# Open_Finance_Debt — Data Sources & Project Summary

**What we are doing:** building a complete, reproducible scraping layer for **Open Finance
Brasil** and **Banco Central do Brasil (BCB)** public data, to support debt / credit-market
research. This file is the living map of every source, the scrapers that pull it, and the
detailed endpoint specs discovered along the way.

Companion docs: [README.md](README.md) (how to run) · [DISCOVERY.md](DISCOVERY.md) (the OF
citizen-dashboard reverse-engineering) · [DATA_GAPS.md](DATA_GAPS.md) (since-2020 coverage audit).

---

## 1. Scrapers in this subproject

| Script | Source | Pulls | Output | Status |
| --- | --- | --- | --- | --- |
| `scrape_1_discover_endpoints.py` | OF citizen dashboard | Playwright endpoint discovery (recon) | `raw/_manifest/` | ✅ |
| `scrape_2_pull_dashboard.py` | OF dashboard `/api/api-requests` | API-call evolution + success/failure + rankings (apis/orgs), all phases | `processed/api_requests_*` | ✅ |
| `scrape_20_of_institution_panel.py` | OF dashboard (Phase C filters) | **Full-roster** per-institution weekly volumes, 200/500 splits, API mix; national api-/endpoint-filtered series; endpoint catalog | `processed/of_org_week` (replaces), `of_org_status_week`, `of_org_api_mix`, `of_api_week`, `of_endpoint_week`, `reference/of_endpoint_catalog.csv` | ✅ |
| `scrape_21_of_network.py` | OF dashboard (`transmitters`+`receivers`) | **Bilateral network**: directed pair volumes, weekly (4,094 + 9,000 pairs) | `processed/of_pair_week`, `of_pair_totals` | ✅ |
| `scrape_22_of_endpoint_tensor.py` | OF dashboard (org × `endpoints`) | Institution × endpoint × week tensor + per-org endpoint rankings | `processed/of_org_endpoint_week`, `of_org_endpoint_alltime` | ✅ |
| `scrape_3_consents.py` | OF dashboard `/api/consents`, `/api/unique-consents` | Active + unique consents by role | `processed/consents_*` | ✅ |
| `scrape_4_funnels.py` | OF dashboard Server Actions | Payment + consents conversion funnels | `processed/funnels_panel` | ✅ |
| `scrape_5_monitoring.py` | OF dashboard `/monitoring/it-services` | IT-services uptime (rolling 90-day) | `processed/it_services_*` | ✅ |
| `scrape_6_bcb_sgs.py` | BCB SGS API | Macro/credit time series (Selic, CDI, IPCA, credit aggregates, spread, inadimplência) | `processed/bcb_sgs_panel` | ✅ |
| `scrape_7_of_portal.py` | OF "Portal de Dados Abertos" | Dataset catalog (currently no downloadable files; data == dashboard) | `processed/of_portal_catalog` | ✅ |
| `scrape_8_of_products.py` | OF per-institution open-data APIs | Credit / investments / channels product terms, rates, fees | `processed/of_products_*` | ✅ |
| `scrape_9_bcb_scr.py` | BCB SCR.data | Full credit-registry aggregates (all years) + docs | `shared/SCR/SCRData/` | ✅ |
| `scrape_12_ibge_macro.py` | IBGE SIDRA | Municipal GDP (table 5938) + metro-region IPCA (table 7060) | `processed/gdp_muni_panel`, `processed/ipca_metro_panel` | ✅ |
| `scrape_13_employment.py` | Base dos Dados (BigQuery) | Municipal RAIS (annual job stock, →2024) + CAGED (monthly net flow) | `processed/employment_rais_muni`, `processed/employment_caged_muni` | ✅ |
| `scrape_14_of_wayback.py` | Internet Archive (CDX) | Pre-2023 OF metrics from Wayback captures (SPA — yields little; PDFs are primary) | `processed/of_wayback_metrics` | ✅ |
| `scrape_15_peic_serasa.py` | CNC (via ABINEE) + Serasa | PEIC monthly % famílias endividadas/atraso (2010→); Serasa negativados | `processed/peic_panel`, `processed/serasa_inadimplencia` | ✅ |
| `scrape_16_bcb_ref.py` | BCB REF annexes | Distributional comprometimento/endividamento **individual** (by income bracket, IQR) | `processed/ref_household_debt`, `processed/ref_annex_catalog` | ✅ |
| `panel_4_macro_mca.py` | (derived) | Master macro panel at MCA×year: GDP + employment + UF debt + national controls | `processed/macro_mca_panel` (+ `gdp_mca_panel`, `employment_mca_panel`) | ✅ |
| `panel_5_of_prehistory.py` | (derived) | Splice pre-2023 OF report totals + dashboard anchor into one adoption panel | `processed/of_prehistory_panel` (+ seeds `of_timeline.csv`) | ✅ |

Deprecated by the Phase-C scrapers above (kept for provenance, out of the run order, both warn
loudly at startup): `scrape_11_competition.py` (the `axis=organisation` ranking is capped at 20
rows/week server-side) and `scrape_19_of_usage_detail.py` (national + transactional-data only).

All raw/processed outputs are gitignored *except* `reference/of_endpoint_catalog.csv`, which is
small, stable and committed. Run order + commands are in the README; the whole dashboard chain is
orchestrated by `Open_Finance_Competition/run_of_dashboard_scrapes.py`.

---

## 2. Coverage audit (2026-06-30)

A multi-agent audit inventoried ~28 sources across 45+ existing repo scripts and mapped
Open Finance + BCB coverage. Headlines:

- **Already scraped (BCB):** IF.Data, ESTBAN, COSIF fees/deposits, Tarifas, Financial
  Inclusion, PIX (transactions + keys + roster), banked fraction; FGC + account counts
  are *partial* (JS/PDF).
- **Already scraped (OF / disclosures):** all 6 dashboard pages (this subproject),
  per-institution accounts/fees for 30+ banks (`scrape_19_openfinance_fees.py`),
  participants directory, SEC/CVM/EDGAR disclosures, deposit-rate pipeline.
- **Legacy/misfiled:** `SCR/openbanking_4.py` is a legacy OF *dashboard consent* scraper
  (NOT SCR) — superseded by `scrape_3_consents.py`. Real SCR was a manual download.

**Gaps being closed now:** BCB **SGS** (was zero) → `scrape_6`; OF **CKAN portal** (turned
out empty/duplicate) → `scrape_7`; OF per-institution **credit/investments/channels** →
`scrape_8`; **SCR** automation (was manual) → `scrape_9`.

---

## 3. Spec — BCB SCR.data (`scrape_9_bcb_scr.py`)

Public, no auth. The complete aggregate credit-registry dataset.

- **Data (V1, repo default):** `https://www.bcb.gov.br/pda/desig/planilha_{YEAR}.zip`
- **Data (V2 layout):** `https://www.bcb.gov.br/pda/desig/scrdata_{YEAR}.zip`
- **Catalog + docs:** `https://dadosabertos.bcb.gov.br/api/3/action/package_show?id=scr_data`
- Annual zips (≈200–414 MB/yr, larger over time) holding monthly `planilha_YYYYMM.csv`.
- **CSV:** `sep=';'`, `decimal=','`, UTF-8, 23 columns — `data_base, uf, tcb, sr, cliente,
  ocupacao, cnae_secao, cnae_subclasse, porte, modalidade, origem, indexador,
  numero_de_operacoes` (may be the confidentiality token `<= 15`), then carteira buckets
  (`a_vencer_*`, `vencido_acima_de_15_dias`, `carteira_ativa`,
  `carteira_inadimplida_arrastada`, `ativo_problematico`).
- **Coverage:** Jun 2012 → present, monthly. Dimensions: PF/PJ × UF × modalidade × origem
  (directed/free) × indexador × porte/income × ocupação × CNAE.
- **Local convention:** `shared/SCR/SCRData/planilhaYYYY/planilha_YYYYMM.csv` (+ `docs/`,
  `_scr_download_manifest.csv`). 2012–2023 already present; scraper fills 2024–2026
  incrementally (skips complete years). Lookups already local:
  `CNAE_Subclasses_*.xlsx`, `Equivalencia_Modalidades.xlsx`.

---

## 4. Spec — OF per-institution open-data APIs (`scrape_8_of_products.py`)

Public **Phase-1 open data, no auth**. Enumerate institutions from the participants
directory, then hit each institution's discovery endpoint for the target families.

**Directory:** `https://data.directory.openbankingbrasil.org.br/participants`
Walk: `participant → AuthorisationServers[] → ApiResources[] (ApiFamilyType, ApiVersion)
→ ApiDiscoveryEndpoints[] (ApiEndpoint = URL to hit)`. ~107 active participants.

**Response shape (all opendata families):** `{ "data": [ … ], "meta": {totalRecords,
totalPages}, "links": {…} }`. Pagination: `?page=N&pageSize=100`.

| Group | ApiFamilyType (≈) | Resource | Data |
| --- | --- | --- | --- |
| **Credit** | opendata-loans | `personal-loans`, `business-loans` | rates, fees, warranties, terms |
| Credit | opendata-financings | `personal-financings`, `business-financings` | rates, fees, terms |
| Credit | opendata-invoice-financings | `personal-invoice-financings`, `business-invoice-financings` | rates, fees |
| Credit | opendata-credit-cards | `personal-credit-cards`, `business-credit-cards` | fees, interest, limits, rewards |
| Credit | opendata-unarranged-overdraft | `personal-/business-unarranged-account-overdraft` | overdraft rates, fees |
| **Investments** | opendata-investments | `bank-fixed-incomes`, `credit-fixed-incomes`, `funds`, `variable-incomes`, `treasure-titles` | rates, fees, min, liquidity, ANBIMA cat. |
| **Channels** | channels (v2.x) | `branches`, `electronic-channels`, `phone-channels`, `banking-agents`, `shared-automated-teller-machines` | locations, hours, services |

Confirmed live (HTTP 200, Nubank): `…/open-banking/opendata-loans/v1/personal-loans`,
`…/opendata-investments/v1/bank-fixed-incomes`, `…/opendata-investments/v1/funds`.
Coverage varies by institution (e.g. ~54 publish personal-loans, ~50 bank-fixed-incomes,
~53 branches). **Scale note:** investments (esp. `funds`) and channels (`branches`) can be
very large per institution, so `scrape_8` defaults to the **credit** group (debt focus) and
exposes `--investments` / `--channels` / `--all` flags; raw JSON is archived per
(institution, family) and a coverage index is written.

---

## 5. Other notable BCB/OF sources (context)

- **BCB SGS** (`api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados`) — any macro series by
  code (now in `scrape_6`).
- **BCB open data (CKAN)** `dadosabertos.bcb.gov.br/api/3/action/*` — real CKAN; hosts
  `scr_data` and many other datasets (future expansion).
- **OF participants directory** — institution registry/metadata (also used by `scrape_19`).
- Authenticated **transactional / payment-initiation** customer data (accounts, credit,
  investments per-customer) is gated behind OAuth2 + per-customer consent — not scrapable.

---

## 6. Household debt burden — measures & construction

**National (directly published, SGS, monthly from 2005)** — pulled by `scrape_6`:

- Comprometimento de renda (debt-service ÷ income): 29034/29035 (c/ ajuste, incl/excl
  housing), 29033/29036 (juros/amortização), 29264–29266 (s/ ajuste).
- Endividamento das famílias (debt stock ÷ 12-mo income): 29037 (incl), 29038 (excl).

**Regional / institutional — NOT published; constructed here:**

- `panel_1_scr_aggregates.py` → `scr_carteira_by_uf` / `_uf_cliente` / `_modalidade`
  (172 months 2012→2026, 27 UFs): carteira_ativa, ativo_problemático, vencido>15d,
  n_operações, inadimplência_pct, by UF × cliente (PF/PJ) × modalidade.
- `panel_2_endividamento_uf.py` → `constructed_endividamento_uf` (27 UF × 2012–2025):
  household debt-to-income proxy = SCR PF year-end carteira ÷ (IBGE SIDRA 7437 income/capita
  × SIDRA 6579 population × 12). Validates well — implied national ≈ **50–52%** (2021–25) vs
  BCB's official ~48–50%. Agro states (MT, MS, GO) highest (rural-producer credit is PF).
- Institution-level burden isn't in public SCR (no bank id; only segment via `tcb`); use
  IF.Data (`scrape_1` in Egan) for per-institution carteira/inadimplência.

## 6b. General macro data — employment, inflation, GDP, public debt (geographic panel)

Added to give the debt work its macro backdrop and a **cross-MCA geographic panel**. Coverage
audit (2026-07-01) found inflation + household-debt already covered nationally (SGS) and by UF
(SCR); the gaps were GDP, employment, sub-national inflation, and public debt. Filled as:

**National series — BCB SGS (`scrape_6_bcb_sgs.py`, added codes):**

- GDP / activity: 4380 (PIB mensal), 22109 (PIB acum. 12m), 22099 (PIB trim. dessaz. índice),
  7326 (PIB variação real anual %), 24363/24364 (IBC-Br).
- Labour market (PNAD Contínua, monthly from 2012): 24369 (taxa de desocupação), 28763/28764
  (população desocupada/ocupada), 24382 (rendimento médio real).
- Public-sector debt: 13762 (dívida bruta gov. geral % PIB), 4536 (dívida líquida setor público
  % PIB), 4513 (idem R$ mn), 4467 (resultado primário % PIB).

**Municipal GDP — IBGE SIDRA table 5938 "PIB dos Municípios" (`scrape_12`):** total GDP (var 37,
R$ mil) and value-added by sector (513 agro, 517 indústria, 6575 serviços, 525 impostos). Annual,
5 570 municipalities, 2010→2021 (published with a ~2-3y lag; later years absent). One row per
(municipality_code, year). *(Var 543 "PIB per capita" is inconsistently scaled in the SIDRA
response and is not used.)* Municipal **population** comes separately from SIDRA table 6579 var
9324 (`population_muni_panel.csv`); GDP-per-capita is computed from it downstream (panel_4).

**Metro-region inflation — IBGE SIDRA table 7060 (`scrape_12`):** IPCA monthly variation +
12-month accumulated for the ~10-16 metropolitan/capital price-collection areas (N7), from
2020. This is the finest sub-national inflation IBGE publishes (national IPCA/IGP-M remain in
SGS). Kept as a companion file — metro areas ≠ MCAs, so it is **not** force-joined to the panel.

**Municipal employment — Base dos Dados / BigQuery (`scrape_13`):**

- **RAIS** `basedosdados.br_me_rais.microdados_vinculos` — annual formal-job STOCK on 31 Dec by
  municipality: `vinculos_ativos`, `vinculos_total`, `remuneracao_media`, `massa_salarial_ativos`.
  2010-2023, 5 571 municipalities. (~26 GB scanned.)
- **CAGED** `basedosdados.br_me_caged.microdados_movimentacao` (Novo CAGED, 2020→) +
  `microdados_antigos` (old CAGED, 2007-2019, `regime` flag) — monthly net formal hirings
  (`saldo`) by municipality. **Methodology breaks at 2020** (old→Novo CAGED); the `regime`
  column marks it — do not splice blindly.
- Auth: public tables billed to the existing RAIS service account
  (`shared/RAIS/RAIS Publica/rais-publica-*.json`, project `rais-publica-460719`). Requires a
  Python with `google-cloud-bigquery` (the repo's `py -3.11`), not the Egan `.venv`.

**Master geographic panel — `panel_4_macro_mca.py`:** joins the above onto the IBGE Minimum
Comparable Area grid via `IBGE/muni_mca_regions_2010_2024_panel.csv`. One row per (mca_code,
year); **468 MCAs × 2010-2024 = 7 000 rows.** Municipal GDP + RAIS + CAGED are summed to MCA
(GDP-per-capita recomputed from summed pop); UF-level SCR debt burden (panel_2) is broadcast onto
MCAs by modal UF; SGS national controls (IPCA 12m, Selic, GDP growth, unemployment, endividamento,
public debt) are collapsed to annual and broadcast by year. Companion outputs `gdp_mca_panel`,
`employment_mca_panel`.

## 7. Pre-2023 Open Finance metrics — `scrape_10_of_reports.py`

Granular weekly dashboard metrics only start in 2023 (API-call counting began 05/03/2022;
the public dashboard is a 2023+ initiative; no Wayback snapshots pre-2023). The only public
pre-2023 figures are period TOTALS in the official report PDFs. `scrape_10` extracts them:
the **2022-H1 semestral report** yields *2.7 bi chamadas de APIs* (desde 05/03/2022), *6.7 mi
consentimentos*, *1.87 bi* em Contas/Cartões, etc. (2023+ report PDFs are 403/English.)

## 8. Status

- [x] All dashboard pages (scrape_1–5); BCB SGS incl. comprometimento/endividamento (scrape_6);
      OF portal catalog (scrape_7); OF per-institution products (scrape_8); SCR full 2012–2026
      (scrape_9); pre-2023 report aggregates (scrape_10).
- [x] Constructed regional debt-burden panels (panel_1, panel_2).
- Note: commits/version control are handled by the user, not by the tooling.
