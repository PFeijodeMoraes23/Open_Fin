# Phase A — discovery results (CONFIRMED)

Captured 2026-06-30 by [`scrape_1_discover_endpoints.py`](scrape_1_discover_endpoints.py)
(Playwright/Chromium, full network HAR + `endpoint_manifest.json` under
`raw/_manifest/`, both gitignored). This file is the committed summary of what was
found, so the knowledge survives even though the raw capture isn't versioned.

## TL;DR

- The dashboard is a **Next.js App Router** app (parallel route slots `@filters`,
  `@chart`, `@tabs`, `layout`).
- **The metrics data endpoint is `POST /api/api-requests`** — public, no-auth, JSON.
  It fires only on **interaction** (changing the period/filters), which is why it
  isn't visible in the page's static bundle or initial-load capture. On first load
  the chart's default **last-90-days** window is server-rendered into the RSC flight
  payload instead.
- Three more public `POST` routes feed the **filter dropdowns**: `/api/apis`,
  `/api/endpoints`, `/api/organisations` (plus `/api/updated-at` for the timestamp).
- **Everything is pullable browser-free** by replaying `POST /api/api-requests`.

## THE data endpoint — `POST /api/api-requests`

Request body: `{"axis": <axis>, "dates": [<ISO week timestamps>], "phase": <phase>, "role"?: <role>}`

- **`dates`** is an *explicit list* of weekly timestamps (Fridays at `00:00:00.000Z`),
  **not** a `[start, end]` range. The response contains the points matching those
  dates. Omitting `dates` returns the default 90-day window. So **all history =
  pass every weekly Friday** from data-start to today in one request (≈287 dates;
  the server accepts the full list in a single call — but rejects ~2000+ all-days).
- **`phase`**: `open-data` | `transactional-data` | `payment-initiation`

| Dashboard section | `axis` | extra | response row shape |
| --- | --- | --- | --- |
| api-requests/evolution | `date` | — | `{_id, total, date}` (weekly series) |
| ranking/apis | `api` | — | `{_id, total, api, name}` |
| ranking/transmitters | `organisation` | `role:"server"` | `{_id, total, organisation}` |
| ranking/receivers | `organisation` | `role:"client"` | `{_id, total, organisation}` |

Confirmed full-history coverage (weekly, browser-free):

| phase | weekly points | range |
| --- | --- | --- |
| open-data | 130 | 2023-11-17 → 2026-06-26 |
| transactional-data | 178 | 2023-01-06 → 2026-05-29 |
| payment-initiation | 158 | 2023-05-26 → 2026-05-29 |

The UI's "Selecionar Período" picker only enables the actual weekly data dates and is
bounded to [data-start, latest]; the right-side dropdowns (Transmissores / APIs /
Endpoints / Status) filter *what* is counted, not the time span. An **"Exportar"**
button also produces an XLSX of the currently-selected data (same `{_id,total,date}`
rows) client-side — handy for manual checks, but the API replay above is the scraper path.

## The data (evolution chart)

Embedded array, decoded from the RSC flight of
`GET /open-data/api-requests/evolution`:

```json
[
  {"_id":"$D2026-04-03T00:00:00.000Z","total":404542,"date":"$D2026-04-03T00:00:00.000Z"},
  {"_id":"$D2026-04-10T00:00:00.000Z","total":382976,"date":"$D2026-04-10T00:00:00.000Z"},
  ...
  {"_id":"$D2026-06-26T00:00:00.000Z","total":290727,"date":"$D2026-06-26T00:00:00.000Z"}
]
```

- **Granularity:** weekly points. **Fields:** `_id`, `total`, `date` (`$D` = RSC Date marker).
- Default load = 13 weekly points (Apr–Jun 2026) = the 90-day window.

### How to extract it (no browser needed for the pull)

1. `GET` the page URL (optionally with the RSC header / `?_rsc=` to get just the flight).
2. Concatenate the `self.__next_f.push([1,"<escaped>"])` chunks.
3. `unicode_escape`-decode, then parse the `{"data":[ … ]}` array (and convert `$D…` → ISO date).

## Filter-option endpoints (public, no auth, POST JSON)

Exact payloads, read straight from the minified `@filters` source:

| Endpoint | Request body | Populates |
| --- | --- | --- |
| `POST /api/apis` | `{"phase": <phase>}` | API dropdown |
| `POST /api/endpoints` | `{"phase": <phase>, "apis": [<api>...]}` | endpoint dropdown |
| `POST /api/organisations` | `{"role": <role>, "phase": <phase>, "collection": <collection>}` | organisation dropdown |
| `POST /api/updated-at` | `{"pathname": <route>}` | "last updated" label |

- **phases:** `open-data`, `transactional-data`, `payment-initiation`
- **roles:** `client`, `server`
- **collection:** `opendata` for open-data (per-phase value still to confirm for the other two)

## Route inventory (live, HTTP 200)

Loaded successfully during discovery:

```text
/open-data/api-requests/evolution        /transactional-data/api-requests/evolution
/open-data/ranking/apis                   /transactional-data/ranking/apis
/open-data/ranking/transmitters           /transactional-data/ranking/transmitters
/payment-initiation/api-requests/evolution /transactional-data/ranking/receivers
```

Additional real routes surfaced via in-page prefetch links (seen in the HAR; not all
guessed paths exist — e.g. `open-data` has no `ranking/receivers`):

```text
/open-data/api-requests/status                 /transactional-data/api-requests/status
/payment-initiation/api-requests/status        /transactional-data/active-consents/receivers
/payment-initiation/payment-funnel             /transactional-data/consents-funnel/receivers
/payment-initiation/ranking/endpoints          /transactional-data/unique-consents/receivers
/monitoring/it-services
```

> The dashboard's section set differs per phase. Phase B should enumerate routes from
> these confirmed paths rather than assume a uniform phase×section grid.

## Full page → endpoint catalog (ALL pages)

Every dashboard page was mapped. Three mechanisms in total:

**A. JSON API (`POST`, public, no-auth)** — pass all weekly Fridays in `dates`:

| Page(s) | Endpoint | Body | Response row |
| --- | --- | --- | --- |
| api-requests/evolution | `/api/api-requests` | `{axis:"date", dates[], phase}` | `{_id, total, date}` |
| api-requests/status (success/failure) | `/api/api-requests` | `{axis:"status", dates[], phase}` | `{_id, date, total, status:[{code,count}]}` |
| ranking/apis | `/api/api-requests` | `{axis:"api", dates[], phase}` | `{_id, total, api, name}` |
| ranking/transmitters | `/api/api-requests` | `{axis:"organisation", dates[], phase, role:"server"}` | `{_id, total, organisation}` |
| ranking/receivers · ranking/endpoints | `/api/api-requests` | `{axis:"organisation", dates[], phase, role:"client"}` | `{_id, total, organisation}` |
| active-consents | `/api/consents` | `{dates[], role}` | `{date, value}` |
| unique-consents | `/api/unique-consents` | `{dates[], role}` | `{_id, date, cpf, cnpj}` |

(`role`: `server` = Perspectiva do Transmissor, `client` = Perspectiva do Receptor. Consents are transactional-data only.)

**B. Server Action (funnels)** — `POST <route>`, header `next-action:<per-build hash>`,
`content-type: text/plain`, body `[{phase, api|role, correlations:[{client:null,server:null}], dates:[$D…]}]`,
RSC reply containing `rates:[{date, rate}]`. The hash is shared across all funnel variants
and is grabbed live with one headless-browser step (no session/cookies needed):

| Funnel variant | action route | distinguishing field |
| --- | --- | --- |
| payment / payments | `/payment-initiation/payment-funnel/payments` | `api:"payments"` |
| payment / automatic-payments | `/payment-initiation/payment-funnel/automatic-payments` | `api:"automatic-payments"` |
| consents / receivers | `/transactional-data/consents-funnel/receivers` | `role:"client"` |
| consents / transmitters | `/transactional-data/consents-funnel/transmitters` | `role:"server"` |

**C. RSC-embedded snapshot (monitoring)** — `/monitoring/it-services` has no API; the
last-~90-days uptime per IT service is server-rendered into the page RSC and parsed out
(7 services × ~89 daily points). This is a rolling snapshot, not full history.

Confirmed data-start per phase (weekly Fridays): open-data 2023-11-17, transactional-data
2023-01-06, payment-initiation 2023-05-26; automatic-payments funnel begins mid-2024.

> Resolved earlier open questions: the date range is **not** a URL search param — date
> changes POST to the data endpoints above with an explicit `dates` list; `dates` is an
> explicit week list (not `[start,end]`); the `collection` field only scopes the filter
> dropdowns (`api_requests_weekly` / `consents_weekly` / `unique_consents_weekly`) and is
> not needed to pull the series.

---

# Phase C — the FULL `/api/api-requests` schema (2026-08-05, verified live)

Phases A/B used only `{axis, dates, phase, role}`. The complete body was recovered from
the minified `@chart` client chunk, which builds the request literally as:

```js
JSON.stringify({apis, axis, dates, endpoints, phase, receivers, transmitters, role, status})
```

and confirmed against the server's Zod validator, which reports the accepted enums when a
body is rejected. **Zod rejections come back as HTTP `500` with an `{"errors":[…]}` JSON
body** (not 400) — scrapers must treat that shape as a fatal payload bug, never retry it.

## The schema

| Field | Type | Values / notes |
| --- | --- | --- |
| `axis` **(required)** | enum | `api` · `date` · `endpoint` · `status` · `organisation` |
| `phase` **(required)** | enum | `open-data` · `transactional-data` · `payment-initiation` |
| `dates` | array | ISO Friday timestamps; ≤250 per request (chunk + merge beyond that) |
| `role` | enum | `client` (Receptor) · `server` (Transmissor) |
| `apis` | array | api ids from `POST /api/apis {phase}` |
| `endpoints` | array | **numeric** ids from `POST /api/endpoints {phase, apis}` |
| `transmitters` | array | organisation UUIDs (data providers) |
| `receivers` | array | organisation UUIDs (data consumers) |
| `status` | **scalar** | literal `200` or `500` — an array is rejected |

**Aggregation semantics.** `axis=date` returns one row per date in `dates`. `axis=api`,
`endpoint` and `organisation` **aggregate over all passed dates** — so a weekly series per
entity comes from `axis=date` *filtered* to that entity, not from looping the aggregate axes.

## Verified compositions (week 2026-05-29, transactional-data; national total 7,069,680,326)

| Request | Result |
| --- | --- |
| `transmitters:[99PAY]` | 10,571,512 |
| `receivers:[BANCO BMG]` | 135,500 |
| `transmitters:[99PAY]` + `receivers:[BANCO BMG]` | **180** — bilateral pair volume |
| `apis:["loans"]` | 879,392,259 |
| `endpoints:[43]` | 47,676,981 |
| `status:500` | 265,891,319 (3.76% failure rate) |
| `axis=status` + `transmitters:[99PAY]` | `{200: 10,015,056, 500: 556,456}` |
| `axis=endpoint` + `transmitters:[99PAY]` | per-endpoint breakdown for that institution |
| `axis=date` + `transmitters` + `endpoints:[37]` | 103,663 — matches the `axis=endpoint` cell exactly (3-way composition works) |

`role` is **optional and irrelevant on bilateral calls**: pair volume is identical with
`role` absent, `client`, or `server` (the two org filters already pin the direction).

## The real "top-20 truncation" — it applies to EVERY aggregate axis

The server caps **aggregate-axis responses at 20 rows**, filtered or not. Measured
2026-05-29, transactional-data:

| Axis | Universe | Rows returned | Volume captured |
| --- | --- | --- | --- |
| `organisation` (role=server) | 89 orgs | **20** | — |
| `organisation` + a transmitter filter | 46 counterparties | **20** | — |
| `endpoint` (role=client *and* role=server) | 74 endpoints | **20** | 6,357,601,623 of 7,069,680,326 = **−10.1%** |

This is a *response-size* cap, not a missing capability, and it is the single most
important gotcha in the whole API:

- It is what limited `scrape_11` (and it was never about `axis=organisation` specifically).
- **An aggregate-axis response must never be treated as exhaustive.** Anything that needs
  totality — a per-institution panel, a per-endpoint panel, the endpoint catalog's volumes —
  has to enumerate the roster/catalog from the metadata routes and issue one `axis=date`
  call per entity, which is uncapped because each response is a single series.
- `axis=api` is not observably capped only because no phase publishes more than 15 APIs;
  assume the same cap applies.

Aggregate axes remain useful for *rankings* (top-20 by construction) and for cheap
discovery, and Phase C keeps exactly two such uses: `scrape_21 --smoke` cross-checks the
capped counterparty ranking against individually filtered pair calls, and `scrape_22`
stage 1 records each institution's top-20 endpoints as a "most called" ranking — explicitly
NOT as a pruning list for the tensor.

`utils/dashboard.py` records this as `AGGREGATE_AXIS_ROW_CAP = 20`.

## Rosters and catalogs (`collection: "api_requests_weekly"`)

| Phase | transmitters | receivers | APIs | endpoints |
| --- | --- | --- | --- | --- |
| open-data | 88 | **0** | 14 | 42 |
| transactional-data | 89 | 46 | 15 | 74 |
| payment-initiation | 150 | 60 | 3 | 21 |

open-data has no receiver roster — unconsented data carries no receiver identity, so no
bilateral pairs exist for that phase (an open-data transmitter call with no `receivers`
filter returns its total; `scrape_21` skips the phase). `/api/endpoints` rows carry a
`group` field naming the API family (e.g. `Empréstimos`), which drives the semantic
classifier in `utils/endpoint_semantics.py`.

## Corrections to earlier phases

- `scrape_19`'s 2026-07 probe concluded that per-institution `status`/`endpoint` splits are
  "NOT exposed" because an `organisation` parameter was ignored. **Wrong field name** — the
  filters are `transmitters`/`receivers`, and both splits exist. `DATA_GAPS.md` §3 carried
  the same claim and is corrected.
- `README.md`'s "the metrics are **not** served by a separate JSON endpoint / are only in the
  RSC flight" is obsolete (already contradicted by Phase B's working `scrape_2`).

## Route inventory additions

Live (HTTP 200) but absent from the Phase-A list: `/transactional-data/active-consents/transmitters`
and `/payment-initiation/ranking/endpoints`. Confirmed 404: `/open-data/ranking/endpoints`,
`/open-data/ranking/receivers`, `/payment-initiation/ranking/{apis,transmitters,receivers}`.
The per-phase section set remains non-uniform, as Phase A warned.

# Phase D — the funnel Server Action takes a per-institution filter (2026-08-26, verified live)

The funnel action's `correlations: [{client, server}]` slot — which `scrape_4_funnels`
has always sent UNSET — is a real (receiver, transmitter) filter, honoured server-side.
Settled with 3 requests against `/transactional-data/consents-funnel/transmitters`, over
the same 195-Friday grid as the national pull, so nothing but the filter differs.

| request | correlations | response |
|---|---|---|
| national | `[{client:null, server:null}]` | 187 weekly rates, no name fields |
| per-institution | `[{client:null, server:"e5a1c7ad-…"}]` | 181 rates + `"serverName":"MERCADO PAGO"` |
| bilateral | `[{client:"926e3037-…", server:"e5a1c7ad-…"}]` | 180 rates + `"clientName":"NUBANK","serverName":"MERCADO PAGO"` |

Evidence it is not an ignored filter: the series differ (MERCADO PAGO as transmitter runs
~0.79 in 2026-07 against a national ~0.61; corr with national 0.76 per-institution, 0.66
bilateral), and the server RESOLVES the UUIDs to names it was never sent.

Notes for the (still gated) per-institution scraper:

- UUIDs are the ordinary `/api/organisations` roster ids (`role=server` = transmitter =
  "Transmissor"/"Detentor"; `role=client` = receiver = "Receptor"/"Iniciador").
- The client bundle sends up to **5 correlations in one body**, and the response is one
  object PER correlation, each with its own `rates` array. `dh.parse_rsc_rates` flattens
  all of them — use `dh.parse_rsc_series` for multi-correlation bodies.
- Filtered series DROP weeks with no activity (181/180 points vs the national 187), so the
  grid is not dense; join on date, never on position.
- **A bilateral rate is not bounded by 1**: 2026-03-06 for NUBANK←MERCADO PAGO came back at
  1.5531. The cause is NOT cross-week/cross-pair attribution: that story was tested on
  2026-08-27 and REFUTED (the excesses come in runs, not blips; there is no compensating
  dip; smoothing raises the count). Numerator and denominator are drawn from populations
  the correlation filter splits unequally, and the excess scales with how restrictive the
  filter is — 0 of 659 national weekly rates above 1, 95 of 18,393 per-institution
  (0.52%), 1 of 1 probed bilateral pair-weeks. So the pair-level "conversion rate" is not
  a within-cell share and bilateral rates should not be used at all. The NATIONAL series
  stays inside (0,1) (max 0.903); the per-transmitter series does NOT — see
  `scrape_5_funnels_by_institution.py`'s module docstring for the full test.
- The RSC body carries ONLY `{client, server, clientName, serverName, rates:[{date, rate}]}`
  — there are no stage-level counts hiding behind the rate regex (checked on the raw
  `raw/<phase>/funnel-*.rsc.txt` archives now kept by `scrape_4_funnels`).
- The action id lives in a client chunk as `createServerReference("<40 hex>")`; on
  2026-08-26 it was `fe5e21e0…` in `/_next/static/chunks/45448-*.js`, reachable with 3 plain
  GETs and no browser (`scrape_4_funnels.capture_action_hash_http`).
