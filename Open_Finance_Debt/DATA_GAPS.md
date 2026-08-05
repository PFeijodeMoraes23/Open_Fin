# Open_Finance_Debt — Data-Gap Assessment (2026-07)

An audit of whether the collected data can paint the **since-2020** evolution of (a)
comprometimento de renda, (b) household debt / indebtedness, and (c) the unleashing and
usage of Open Finance in Brazil. Structured as **covered / gap-and-fill / accepted limit**.
The gaps flagged here have been filled in this round (see the ✅ items and DATA_SOURCES.md).

---

## 1. Well covered — no action needed

| Thread | Where |
| --- | --- |
| **Comprometimento de renda** (national, monthly from 2005) | SGS 29033–29036, 29264–29266 → `bcb_sgs_panel` (scrape_6) |
| **Endividamento das famílias** (national) + **UF construction** | SGS 29037/29038; `constructed_debt_burden_uf` 2012–2025 (panel_2), validated vs national |
| **Debt stocks & delinquency** by UF × cliente × modalidade | SCR.data monthly 2012→2026 → `scr_carteira_by_*` (panel_1) |
| **OF usage from 2023 on** | weekly API calls, consents, funnels, rankings, HHI/CR (scrape_2/3/4/11, panel_3) |
| **Macro backdrop** | GDP, unemployment, IPCA, public debt, RAIS/CAGED, MCA×year panel (scrape_6/12/13, panel_4) |

## 2. Gaps found — and filled this round

1. ✅ **The "unleashing" (2021–2022) was a blind spot.** Phases launched Feb–Dec 2021 but the
   dashboard series start 2023-01 (consents) / 2023-11 (API calls). **Fill:** `scrape_10`
   extended to all OFB report PDFs (2022-H1 → 2024 annuals, Wayback fallback); `scrape_14`
   Wayback harvest (yielded nothing usable — old dashboard was an SPA); `panel_5` splices the
   report totals + dashboard anchor into `of_prehistory_panel` (API calls 2.7 bi→102 bi; consents
   6.7 mi→60 mi). Curated `processed/of_timeline.csv` supplies phase/rollout event markers.
2. ✅ **No survey/registry indebtedness indicators.** **Fill:** `scrape_15` pulls CNC **PEIC**
   (monthly 2010→, % famílias endividadas/atraso/sem-condições + renda comprometida) and **Serasa**
   negativados (press-release extraction). → `peic_panel`, `serasa_inadimplencia`.
3. ✅ **No distributional dimension (who is squeezed).** **Fill:** `scrape_16` digitizes BCB **REF**
   statistical-annex chart sheets — comprometimento **individual** by income bracket + interquartile
   range, endividamento individual (2018→2026, 15 editions). → `ref_household_debt`.
4. ✅ **Cost-of-debt too thin** (only avg-rate + spread). **Fill:** `scrape_6` extended with
   modality-level PF rates (cheque especial, rotativo, consignado, veículos…: 20740–22023) and PF
   inadimplência by modality (21112–21129).
5. ✅ **Mislabeled SGS codes** (found during the audit): the old dict had 20749 (a veículos rate)
   as "inadimplência total", 20783/20786 (both **spreads**) as the avg rate, 21082 (inadimplência)
   as "concessões", and a PF/PJ swap on 20541/20542. Corrected to verified codes (avg rate = 20714,
   PF rate = 20716, inadimplência total = 21082, concessões = 20631); `panel_2` interest component
   now uses the PF **rate** (20716) not the spread; `panel_4` national controls fixed likewise.
6. ✅ **Freshness.** PIX fetchers rewritten from a hardcoded month list (stopped 2024-08) to
   Nov-2020→(today−2) with skip-existing; RAIS default end 2023→2024 (2024 now final on BigQuery);
   CAGED old-table name corrected (`microdados_antigos`, verified via INFORMATION_SCHEMA).

## 3. Accepted limits (not fixable with public data — documented, not chased)

> **Revised 2026-08 (Phase C).** Three limits listed here previously were *not* real. Live
> probing of `/api/api-requests` (see DISCOVERY.md §Phase C) recovered the full request schema:
> the institution filters are `transmitters` / `receivers` (arrays of org UUIDs), and they
> compose with every axis. Consequently — **(a)** per-institution success/failure splits ARE
> available (`axis=status` + org filter); **(b)** per-institution ENDPOINT breakdowns ARE
> available (`axis=endpoint` + org filter, and the 3-way `axis=date` + org + `endpoints`
> composition); **(c)** the **bilateral network** (which transmitter shares with which
> receiver, weekly) IS available by passing both filters together. The old "top ~20 per week"
> constraint was a 20-row server cap on `axis=organisation` alone, bypassed by enumerating the
> roster from `/api/organisations` (88/89/150 transmitters, 0/46/60 receivers by phase) and
> pulling each institution individually. Collected by `scrape_20`/`21`/`22`.

- **No sub-national OF usage** exists publicly — this limit stands. Nothing in the dashboard is
  geographic; any OF↔debt link below the national level must still go through **institutions**
  (per-institution volumes × IF.Data portfolios / ESTBAN municipal footprints).
- **No borrower-side or consent-level microdata**: consents are published only as weekly counts
  by role, never by institution pair, product, or borrower.
- **SCR.data is anonymized aggregates**: no borrower counts, no borrower-level joins.
- **Pre-2022 OF hard numbers don't exist**: the earliest audited point is the 2022-H1 report; the
  2021 phase launches are marked as events, not metrics (Wayback held only SPA shells).
- **Serasa** has no official time series; the panel is sparse and press-release-sourced (each row
  keeps its URL). PEIC carries the clean monthly survey signal.
- **PEIC (% de famílias) ≠ BCB endividamento (debt÷income)** — extensive vs intensive margin; kept
  on separate axes in the report (§6.2), never merged.

## 4. New scrapers / panels added

`scrape_14_of_wayback.py`, `scrape_15_peic_serasa.py`, `scrape_16_bcb_ref.py`,
`panel_5_of_prehistory.py`; `processed/of_timeline.csv` (data, hand-extendable). Report gains
§6 "Since 2020 — household debt distress and the Open Finance rollout" (figures s1–s4).

## 5. Phase C additions (2026-08) — closing the limits struck from §3

| Script | What it collects | Output |
| --- | --- | --- |
| `scrape_20_of_institution_panel.py` | Full-roster per-institution weekly volumes, 200/500 splits, all-time API mix; national api-/endpoint-filtered series; endpoint catalog | `of_org_week` (replaces truncated), `of_org_status_week`, `of_org_api_mix`, `of_api_week`, `of_endpoint_week`, `reference/of_endpoint_catalog.csv` |
| `scrape_21_of_network.py` | Bilateral transmitter × receiver weekly volumes (4,094 + 9,000 pairs) | `of_pair_week`, `of_pair_totals` |
| `scrape_22_of_endpoint_tensor.py` | Institution × endpoint × week tensor (hybrid discovery → series) | `of_org_endpoint_week`, `of_org_endpoint_alltime` |

Deprecated by the above: `scrape_11_competition.py` (20-row cap), `scrape_19_of_usage_detail.py`
(national + transactional only). Both keep a loud startup warning: re-running them would
overwrite the fuller panels. Orchestrated by `Open_Finance_Competition/run_of_dashboard_scrapes.py`
(timed start + RAM watchdog), validated by `check_of_consistency.py`.

**What the endpoint catalog buys analytically:** the 137 endpoints classify into
`credit-browsing` (contract lists / identification) vs `credit-detail` (parcelas, pagamentos,
garantias) vs consent/identity/accounts/cards/investments/payments. The browsing-vs-detail
split is an intensity-of-use measure — whether an institution is merely enumerating a
borrower's contracts or pulling their full repayment schedule — now measurable per institution.
