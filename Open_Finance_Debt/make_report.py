"""make_report.py — build the single merged Open_Finance_Debt report (REPORT_OPFIN) and its PDF.

Author: Pedro Feijo de Moraes

**REPORT_OPFIN.md is ONE self-contained file** — the single deliverable. It merges:
  * Part I  — the descriptive data atlas (figures, tables, captions, data sources); and
  * Part II — the identification strategy and causal results (`analysis_1..12` write their result
              blocks straight into it via utils.report_section);
plus shared technical appendices (DISCOVERY.md, DATA_SOURCES.md) and a References pointer.

make_report owns two GENERATED regions and updates only those IN PLACE on every run:
  * `<!-- OPFIN:head -->` — front matter + Part I descriptive; and
  * `<!-- OPFIN:tail -->` — technical appendices + references.
Everything between them (the hand-written Part II prose and the analysis AUTO result blocks) is the
report's own content and is preserved untouched — so a rebuild never depends on, and is never broken
by the absence of, IDENTIFICATION.md / REPORT.md (which are retired).

RECOVERY: Part II is mirrored into a git-tracked file in this Code repo, ``report_part2.md``, which
every run keeps in sync with the live report. If REPORT_OPFIN.md is deleted, re-running make_report
rebuilds it in full from ``report_part2.md`` (Part I + appendices are regenerated) — so the report is
recoverable from the Code repo alone, with no Drafts sources needed.

Renders REPORT_OPFIN.pdf via headless Chromium (Playwright), with MathJax for the Part II equations
(currency-safe \\(…\\)/\\[…\\] delimiters, so "R$" is never typeset as math).

Run AFTER the scrapers/panels (scrape_2..10, panel_1, panel_2). To refresh Part II results, run the
analysis scripts (analysis_1..12) — they update their blocks in REPORT_OPFIN.md — then re-run this to
refresh Part I / appendices and the PDF. Missing inputs are skipped gracefully.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/make_report.py
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    # df.to_markdown needs `tabulate`, which is in the system Python, not the Egan .venv.
    ensure_module("tabulate", __file__)
except Exception:
    pass
from utils import paths  # noqa: E402

import re  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
SUB = Path(__file__).resolve().parent
# Report deliverables live OUTSIDE the Code repo, in Open-Finance/Drafts/Open_Fin/Open_Finance_Debt.
DRAFTS = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt"
FIGS = DRAFTS / "figures"
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 12})
log = logging.getLogger("report")

# Okabe–Ito colorblind-safe qualitative palette (validated: adjacent-pair CVD ΔE ≈ 37,
# well above the 12 floor). Used for the "Since 2020" figures; the legacy figures keep
# matplotlib's defaults. Ordered blue, orange, green, vermillion, purple, sky, yellow.
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
# Sequential blue ramp (light→dark) for ORDERED categories (e.g. income brackets).
BLUES_SEQ = ["#9ecae1", "#4292c6", "#08519c", "#08306b"]


def load_timeline():
    """Curated Open Finance rollout / debt-policy milestones (processed/of_timeline.csv)."""
    p = PROC / "of_timeline.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p, parse_dates=["date"])
    return t


def mark_events(ax, categories=("phase",), y_frac=0.98, fontsize=6.5,
                ls=":", lw=0.8, color="0.55"):
    """Draw vertical event lines for the given timeline categories on a time-axis figure."""
    t = load_timeline()
    if t is None:
        return
    sel = t[t["category"].isin(categories)]
    ymin, ymax = ax.get_ylim()
    for _, r in sel.iterrows():
        ax.axvline(r["date"], color=color, ls=ls, lw=lw, zorder=0)
        short = re.sub(r"\s*[-–].*$", "", str(r["event"]))[:16]
        ax.text(r["date"], ymin + y_frac * (ymax - ymin), " " + short, rotation=90,
                va="top", ha="left", fontsize=fontsize, color="0.4")


def _setup_logging() -> None:
    paths.ensure_dirs(); FIGS.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "report.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def load(name: str, **kw):
    p = PROC / name
    if not p.exists():
        log.warning("missing %s", name); return None
    return pd.read_csv(p, **kw)


def md_table(df: pd.DataFrame, floatfmt=",.1f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def save(fig, fname: str) -> str:
    path = FIGS / fname
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    log.info("fig %s", fname)
    return f"figures/{fname}"


FIG = []   # list of (relpath, caption, source)


def add_fig(rel, caption, source):
    FIG.append((rel, caption, source))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_national_sgs():
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return
    want = {29034: "Comprometimento (serviço, incl. hab.)", 29035: "Comprometimento (ex-hab.)",
            29037: "Endividamento (incl. hab.)", 29038: "Endividamento (ex-hab.)"}
    fig, ax = plt.subplots(figsize=(8, 4))
    for code, lab in want.items():
        s = sgs[sgs["series_code"] == code]
        if not s.empty:
            ax.plot(s["date"], s["value"], label=lab, lw=1.6)
    ax.set_title("Household debt burden — Brazil (BCB SGS)")
    ax.set_ylabel("% of income"); ax.legend(fontsize=8)
    add_fig(save(fig, "f1_national_sgs.png"),
            "National comprometimento de renda (debt-service-to-income) and endividamento "
            "(debt-stock-to-income) das famílias, with and without housing credit.",
            "BCB SGS series 29034/29035/29037/29038 (monthly, from 2005) — scrape_6_bcb_sgs.py.")


def fig_validation():
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    bur = load("constructed_debt_burden_uf.csv")
    if sgs is None or bur is None:
        return
    sgs["year"] = sgs["date"].dt.year
    off_end = sgs[sgs["series_code"] == 29037].groupby("year")["value"].mean()
    off_cmp = sgs[sgs["series_code"] == 29034].groupby("year")["value"].mean()
    has_total = "carteira_pf_total" in bur.columns
    con = bur.groupby("year").apply(
        lambda x: pd.Series({
            "end": 100 * x["carteira_pf"].sum() / x["income_aggregate_annual"].sum(),
            "end_total": 100 * x["carteira_pf_total"].sum() / x["income_aggregate_annual"].sum()
                         if has_total else float("nan"),
            "cmp": 100 * x["debt_service_principal_12m"].sum() / x["income_aggregate_annual"].sum()}),
        include_groups=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    axes[0].plot(off_end.index, off_end.values, "k-o", ms=3, label="BCB oficial (SGS 29037)")
    if has_total:
        axes[0].plot(con.index, con["end_total"], "C3--s", ms=3, label="Construído — PF total (incl. rural)")
    axes[0].plot(con.index, con["end"], "C0--^", ms=3, label="Construído — consumo (ex-rural)")
    axes[0].set_title("Endividamento — national"); axes[0].set_ylabel("% of income"); axes[0].legend(fontsize=7.5)
    axes[1].plot(off_cmp.index, off_cmp.values, "k-o", ms=3, label="BCB oficial (SGS 29034)")
    axes[1].plot(con.index, con["cmp"], "C1--s", ms=3, label="Construído principal (consumo)")
    axes[1].set_title("Comprometimento — national"); axes[1].legend(fontsize=8)
    add_fig(save(fig, "f2_validation.png"),
            "Validation against BCB's official national series. The constructed **PF-total** endividamento "
            "(red, incl. rural producer credit) tracks BCB 29037 closely — BCB's famílias series likewise "
            "includes individual rural credit — confirming the construction; the **consumo (ex-rural)** "
            "headline (blue) sits below it and isolates household consumption debt. The constructed "
            "comprometimento uses SCR principal due ≤12m (a stock-flow proxy), so it differs in level from "
            "the official service ratio.",
            "BCB SGS (29037/29034) vs constructed_debt_burden_uf (panel_2) — scrape_6 + panel_1/2.")


def fig_endividamento_uf():
    bur = load("constructed_debt_burden_uf.csv")
    if bur is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for uf, g in bur.groupby("uf"):
        ax.plot(g["year"], g["endividamento_pct"], color="0.7", lw=0.7)
    nat = bur.groupby("year").apply(
        lambda x: 100 * x["carteira_pf"].sum() / x["income_aggregate_annual"].sum(), include_groups=False)
    ax.plot(nat.index, nat.values, "k-", lw=2.2, label="National (implied)")
    for uf in ["SP", "MT", "DF"]:
        g = bur[bur["uf"] == uf]
        ax.plot(g["year"], g["endividamento_pct"], lw=1.8, label=uf)
    ax.set_title("Constructed endividamento (consumo, ex-rural) by UF")
    ax.set_ylabel("% of annual income"); ax.legend(fontsize=8, ncol=2)
    add_fig(save(fig, "f3_endividamento_uf.png"),
            "Household *consumption* debt-to-income by state (grey = each UF; black = implied national; "
            "SP/MT/DF highlighted). Rural/agroindustrial credit — booked to individuals as PF but really "
            "farm business credit — is now excluded; agribusiness states (MT) remain somewhat elevated but "
            "no longer implausibly so (MT fell from ~109% with rural to ~64% ex-rural).",
            "constructed_debt_burden_uf (panel_2): SCR PF ex-rural carteira ÷ IBGE SIDRA 7437 income × 6579 population.")


def fig_burden_uf_latest():
    bur = load("constructed_debt_burden_uf.csv")
    if bur is None:
        return
    yr = int(bur["year"].max())
    d = bur[bur["year"] == yr].sort_values("comprometimento_total_pct")
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.barh(d["uf"], d["comprometimento_total_pct"], color="C3")
    ax.set_title(f"Constructed comprometimento (consumo, w/ interest) by UF — {yr}")
    ax.set_xlabel("% of annual income")
    add_fig(save(fig, "f4_comprometimento_uf_latest.png"),
            f"Constructed comprometimento de renda on the ex-rural consumption book (principal due ≤12m + "
            f"interest) by state, {yr}. Interest uses the stock-representative PF credit rate (SGS 20716, "
            "~36% a.a.); per-modality new-operation rates were rejected as inapplicable to stocks.",
            "constructed_debt_burden_uf (panel_2) + SGS 20716 — panel_2_endividamento_uf.py.")


def fig_modalidade():
    mod = load("scr_carteira_by_modalidade.csv", parse_dates=["date"])
    if mod is None:
        return
    pf = mod[mod["cliente"].astype(str).str.upper() == "PF"].copy()
    last = pf[pf["date"] == pf["date"].max()]
    top = last.groupby("modalidade")["carteira_ativa"].sum().nlargest(6).index.tolist()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for m in top:
        g = pf[pf["modalidade"] == m].groupby("date")["carteira_ativa"].sum() / 1e9
        ax.plot(g.index, g.values, lw=1.6, label=str(m).replace("PF - ", "")[:28])
    ax.set_title("SCR household (PF) credit by modalidade — top 6")
    ax.set_ylabel("Carteira ativa (R$ bilhões)"); ax.legend(fontsize=8)
    add_fig(save(fig, "f5_modalidade.png"),
            "Evolution of household (PF) active credit portfolio by the six largest credit "
            "modalities (e.g. consignado, cartão de crédito, veículos, habitacional).",
            "scr_carteira_by_modalidade (panel_1) from BCB SCR.data, 2012→2026.")


def fig_inadimplencia():
    cli = load("scr_carteira_by_uf_cliente.csv", parse_dates=["date"])
    if cli is None:
        return
    g = cli.groupby(["date", "cliente"]).agg(v=("vencido15", "sum"), c=("carteira_ativa", "sum")).reset_index()
    g["inad"] = 100 * g["v"] / g["c"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for cl, gg in g.groupby("cliente"):
        ax.plot(gg["date"], gg["inad"], lw=1.6, label=str(cl))
    ax.set_title("Non-performing ratio (vencido > 15 dias / carteira) — national")
    ax.set_ylabel("%"); ax.legend(title="cliente", fontsize=8)
    add_fig(save(fig, "f6_inadimplencia.png"),
            "Aggregate delinquency (overdue > 15 days as a share of active portfolio), PF vs PJ.",
            "scr_carteira_by_uf_cliente (panel_1) from BCB SCR.data.")


def fig_rates():
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return
    want = {1178: "Selic (a.a.)", 4389: "CDI (a.a.)", 20714: "Taxa média crédito (a.a.)", 20783: "Spread (p.p.)"}
    fig, ax = plt.subplots(figsize=(8, 4))
    for code, lab in want.items():
        s = sgs[sgs["series_code"] == code]
        if not s.empty:
            ax.plot(s["date"], s["value"], lw=1.4, label=lab)
    ax.set_title("Policy & credit rates — Brazil (BCB SGS)"); ax.set_ylabel("% a.a. / p.p."); ax.legend(fontsize=8)
    add_fig(save(fig, "f7_rates.png"),
            "Macro/credit rate context: Selic, CDI, average credit interest rate and spread.",
            "BCB SGS 1178/4389/20714/20783 — scrape_6_bcb_sgs.py.")


def _mask_isolated_troughs(s: pd.Series, frac: float = 0.25) -> pd.Series:
    """Blank (NaN) an isolated single-week deep trough — a point below `frac`× BOTH neighbours — so a
    broken source week (e.g. open-data 2024-09-27 = 13,882 between 748k and 110k) doesn't draw a
    misleading V. Only isolated crashes are masked; genuine multi-week step-downs are kept."""
    v = list(s.values)
    out = v[:]
    for i in range(1, len(v) - 1):
        a, cur, b = v[i - 1], v[i], v[i + 1]
        if pd.notna(a) and pd.notna(cur) and pd.notna(b) and cur < frac * min(a, b):
            out[i] = float("nan")
    return pd.Series(out, index=s.index)


def fig_of_apicalls():
    evo = load("api_requests_evolution_panel.csv", parse_dates=["date"])
    if evo is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for ph, g in evo.groupby("phase"):
        g = g.sort_values("date").set_index("date")
        # Reindex to the full weekly (7-day) grid so weeks the source did not report become NaN and
        # the line BREAKS at the gap instead of drawing a straight segment across it (e.g. the
        # open-data New-Year 2025→26 reporting gap, confirmed absent at the dashboard source).
        full = pd.date_range(g.index.min(), g.index.max(), freq="7D")
        s = g["total"].reindex(full)
        s = _mask_isolated_troughs(s)     # blank out isolated broken weeks (e.g. open-data 2024-09-27
        ax.plot(s.index, s.values, lw=1.4, label=ph)   # = 13,882, a 50x single-week crash at source)
    ax.set_title("Open Finance Brasil — weekly API calls by phase"); ax.set_ylabel("calls / week")
    ax.set_yscale("log"); ax.legend(fontsize=8)
    add_fig(save(fig, "f8_of_apicalls.png"),
            "Open Finance Brasil weekly API-call volume by phase (log scale), from the citizen "
            "dashboard. Lines break at weeks the source did not report (open-data is missing 2025-11-21 "
            "and 2025-12-19 → 2026-01-02) and at isolated broken weeks (open-data 2024-09-27 = 13,882, a "
            "50× single-week crash that the source's status breakdown confirms but that is a collection "
            "artifact); the open-data metric steps down and is erratic after Sep-2024.",
            "api_requests_evolution_panel (scrape_2) — dashboard.openfinancebrasil.org.br.")


# --------------------------------------------------------------------------- #
# "Since 2020" figures — the household-debt / Open-Finance evolution
# --------------------------------------------------------------------------- #
def fig_debt_since_2020():
    """National comprometimento & endividamento since 2020 with rollout event markers."""
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return
    since = pd.Timestamp("2019-06-01")
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    want = [(29037, "Endividamento (incl. habitação)", OKABE[0]),
            (29038, "Endividamento (ex-habitação)", OKABE[5]),
            (29034, "Comprometimento (serviço, incl. hab.)", OKABE[3]),
            (29035, "Comprometimento (ex-hab.)", OKABE[1])]
    for code, lab, c in want:
        s = sgs[(sgs["series_code"] == code) & (sgs["date"] >= since)].sort_values("date")
        if not s.empty:
            ax.plot(s["date"], s["value"], label=lab, lw=2.0, color=c)
    ax.set_ylim(bottom=0)
    mark_events(ax, categories=("phase",))
    ax.set_title("Household debt burden since 2020, with Open Finance phase launches")
    ax.set_ylabel("% of income"); ax.legend(fontsize=7.5, loc="center left", framealpha=0.9)
    add_fig(save(fig, "s1_debt_since_2020.png"),
            "The two national household-debt ratios BCB publishes, from 2020 on, overlaid with the "
            "four Open Finance phase-launch dates (Feb–Dec 2021, dotted). Endividamento (debt stock ÷ "
            "12-month income) climbed from ~45% to ~52% as the ecosystem rolled out; the debt-service "
            "comprometimento is flatter, squeezed between rising balances and the Selic-driven cost of "
            "carrying them.",
            "BCB SGS 29034/29035/29037/29038 + processed/of_timeline.csv — scrape_6 + panel_5.")


def fig_of_adoption_splice():
    """Pre-2023 report totals spliced with the weekly dashboard series."""
    pre = load("of_prehistory_panel.csv", parse_dates=["date"])
    con = load("consents_active_panel.csv", parse_dates=["date"])
    evo = load("api_requests_evolution_panel.csv", parse_dates=["date"])
    if pre is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))

    # (a) cumulative API calls — report points only (dashboard is weekly flow, not cumulative)
    ap = pre[pre["metric"] == "chamadas_apis"].sort_values("date")
    axes[0].plot(ap["date"], ap["value"] / 1e9, "o-", color=OKABE[0], lw=1.8, ms=6)
    for _, r in ap.iterrows():
        axes[0].annotate(f"{r['value']/1e9:.0f}", (r["date"], r["value"] / 1e9),
                         textcoords="offset points", xytext=(0, 8), fontsize=7.5, ha="center")
    axes[0].set_title("Chamadas de APIs acumuladas (relatórios OFB)")
    axes[0].set_ylabel("bilhões de chamadas (acum.)"); axes[0].set_ylim(bottom=0)
    axes[0].xaxis.set_major_locator(mdates.YearLocator())
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # (b) active consents — pre-2023 report totals + weekly dashboard series
    cpre = pre[pre["metric"] == "consentimentos"].sort_values("date")
    axes[1].plot(cpre["date"], cpre["value"] / 1e6, "o", color=OKABE[3], ms=7,
                 label="Totais de relatórios (pré-dashboard)", zorder=5)
    if con is not None:
        # Plot BOTH roles: client (receptor) and server (transmissor). Each active consent is counted
        # from both sides, so the two series should coincide — and they do until end-Jan 2026, when
        # they DIVERGE (client −4.16M on 2026-02-06 while server keeps rising, then ~10M apart). Show
        # both so the divergence is visible rather than hidden by plotting only the client side.
        for role, col, lab in [("server", OKABE[2], "Transmissor (server)"),
                               ("client", OKABE[0], "Receptor (client)")]:
            cc = con[con["role"] == role].sort_values("date")
            axes[1].plot(cc["date"], cc["value"] / 1e6, "-", color=col, lw=1.5, label=lab)
        div = pd.Timestamp("2026-01-30")
        axes[1].axvline(div, ls=":", color="0.5", lw=1)
        axes[1].annotate("client/server\ndiverge", (div, 5), fontsize=6.5, color="0.4", ha="right")
    axes[1].set_title("Consentimentos ativos (receptor vs transmissor)")
    axes[1].set_ylabel("milhões"); axes[1].set_ylim(bottom=0); axes[1].legend(fontsize=7)
    # Year ticks only (the default auto-locator crammed unreadable YYYY-MM labels).
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    add_fig(save(fig, "s2_of_adoption_splice.png"),
            "Reconstructing the 2021–2022 'unleashing' the weekly dashboard misses. Left: cumulative "
            "API calls from the official OFB reports (2.7 bi by mid-2022 → 102 bi by end-2024). Right: "
            "active consents by role — report totals (orange dots) bridge back to the phase-2 launch and "
            "join the weekly dashboard series. Receptor (client) and transmissor (server) counts should "
            "coincide (each consent is counted from both sides) and do until end-Jan 2026, when they "
            "**diverge** (client −4.16M on 2026-02-06; ~10M apart after) — a source-side counting change, "
            "not a real drop in consents.",
            "processed/of_prehistory_panel (panel_5: OFB report PDFs via scrape_10) + consents_active_panel (scrape_3).")


# Common start for the long-horizon distress panels (§6.2). Data availability:
# PEIC from 2010 and BCB SGS from 2005 both cover it; REF only starts Dec-2018.
SINCE_LONG = pd.Timestamp("2016-01-01")


def fig_peic_extensive():
    """Extensive margin — share of families (CNC PEIC), 2016→, with OpFin rollout marked."""
    peic = load("peic_panel.csv", parse_dates=["date"])
    if peic is None:
        return
    p = peic[peic["date"] >= SINCE_LONG].sort_values("date")
    fig, ax = plt.subplots(figsize=(11, 4.7))
    ax.plot(p["date"], p["endividadas_pct"], color=OKABE[0], lw=2.0, label="Famílias endividadas")
    ax.plot(p["date"], p["atraso_pct"], color=OKABE[3], lw=2.0, label="Com contas em atraso")
    ax.plot(p["date"], p["sem_condicoes_pct"], color=OKABE[1], lw=2.0, label="Sem condições de pagar")
    ax.set_ylim(bottom=0)
    mark_events(ax, categories=("phase",), ls="--")
    ax.set_title("Extensive margin — % de famílias (PEIC/CNC), 2016→")
    ax.set_ylabel("% das famílias")
    ax.legend(fontsize=9, loc="center left", framealpha=0.9)
    add_fig(save(fig, "s3a_peic_extensive.png"),
            "Extensive margin of household distress (CNC PEIC survey), monthly since 2016: the *share of "
            "families* that are indebted (~78%), in arrears, or unable to pay. Dashed vertical lines mark the "
            "four Open Finance phase launches (2021).",
            "PEIC/CNC (scrape_15, via ABINEE mirror) + processed/of_timeline.csv.")


def fig_bcb_intensive():
    """Intensive margin — BCB debt-to-income ratios, 2016→, with OpFin rollout marked."""
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return
    fig, ax = plt.subplots(figsize=(11, 4.7))
    for code, lab, c in [(29037, "Endividamento (÷ renda 12m)", OKABE[0]),
                         (29034, "Comprometimento (serviço)", OKABE[3])]:
        s = sgs[(sgs["series_code"] == code) & (sgs["date"] >= SINCE_LONG)].sort_values("date")
        ax.plot(s["date"], s["value"], lw=2.0, color=c, label=lab)
    ax.set_ylim(bottom=0)
    mark_events(ax, categories=("phase",), ls="--")
    ax.set_title("Intensive margin — razões BCB (% da renda), 2016→")
    ax.set_ylabel("% da renda")
    ax.legend(fontsize=9, loc="center left", framealpha=0.9)
    add_fig(save(fig, "s3b_bcb_intensive.png"),
            "Intensive margin (BCB SGS), monthly since 2016: household debt *stock* (÷ 12-month income) and "
            "debt *service* as a share of income. Dashed vertical lines mark the four Open Finance phase "
            "launches (2021).",
            "BCB SGS 29034/29037 (scrape_6) + processed/of_timeline.csv.")


def _ref_prep(ref):
    """Clean series labels and return a (dedup_latest) helper for a REF frame."""
    ref = ref.copy()
    ref["series_clean"] = ref["series"].str.replace(r"\s+", " ", regex=True).str.strip()

    def dedup_latest(df):
        """Collapse overlapping editions to one value per (series, date): newest edition wins."""
        return (df.sort_values("edition").drop_duplicates(subset=["series_clean", "date"], keep="last")
                  .sort_values("date"))
    return ref, dedup_latest


def fig_ref_faixa():
    """REF comprometimento by income bracket — standalone, enlarged, with OpFin rollout marked."""
    ref = load("ref_household_debt.csv", parse_dates=["date"])
    if ref is None or ref.empty:
        return
    ref, dedup_latest = _ref_prep(ref)
    faixa = ref[ref["indicator"].str.contains("faixa de renda", case=False, na=False)]
    if faixa.empty:
        return
    order = ["Até 2 s.m.", "Entre 2 e 5 s.m.", "Entre 5 e 10 s.m.", "Acima de 10 s.m."]
    latest_ind = faixa.groupby("indicator")["date"].max().idxmax()
    fb = dedup_latest(faixa[faixa["indicator"] == latest_ind])
    fb = fb[fb["date"] >= SINCE_LONG]
    fig, ax = plt.subplots(figsize=(11, 4.9))
    for i, br in enumerate(order):
        g = fb[fb["series_clean"] == br].sort_values("date")
        if not g.empty:
            ax.plot(g["date"], g["value"], lw=2.2, color=BLUES_SEQ[i], label=br)
    ax.set_ylim(bottom=0)
    mark_events(ax, categories=("phase",), ls="--")
    ax.set_title("Comprometimento por faixa de renda (REF)")
    ax.set_ylabel("% da renda")
    ax.legend(fontsize=9, title="Renda (salários mín.)", title_fontsize=9)
    add_fig(save(fig, "s4a_ref_faixa.png"),
            "Debt-service comprometimento by household income bracket (BCB Financial Stability Report — REF — "
            "statistical annexes), full available history. Lower-income families (≤2 minimum wages) commit a "
            "far larger share of income than the top bracket. Dashed vertical lines mark the four Open Finance "
            "phase launches (2021). REF distributional data begins Dec-2018, so the axis starts there.",
            "BCB REF statistical annexes (scrape_16) + processed/of_timeline.csv.")


def fig_ref_dispersion():
    """REF comprometimento individual — interquartile fan vs published aggregate."""
    ref = load("ref_household_debt.csv", parse_dates=["date"])
    if ref is None or ref.empty:
        return
    ref, dedup_latest = _ref_prep(ref)
    iqr = ref[ref["indicator"].str.contains("Intervalo interquartil", case=False, na=False)
              & ref["indicator"].str.contains("Comprometimento", case=False, na=False)]
    if iqr.empty:
        return
    latest_ind = iqr.groupby("indicator")["date"].max().idxmax()
    fb = dedup_latest(iqr[iqr["indicator"] == latest_ind])

    def ser(name):
        return fb[fb["series_clean"].str.startswith(name)].sort_values("date")
    q1, med, q3 = ser("Primeiro quartil"), ser("Mediana"), ser("Terceiro quartil")
    if med.empty:
        return
    fig, ax = plt.subplots(figsize=(9.8, 4.3))
    if not q1.empty and not q3.empty and len(q1) == len(q3):
        ax.fill_between(q1["date"], q1["value"].values, q3["value"].values,
                        color=OKABE[0], alpha=0.18, label="Q1–Q3")
    ax.plot(med["date"], med["value"], color=OKABE[0], lw=2.0, label="Mediana")
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is not None:
        agg = sgs[(sgs["series_code"] == 29034) & (sgs["date"] >= med["date"].min())]
        ax.plot(agg["date"], agg["value"], color=OKABE[3], lw=1.6, ls="--",
                label="Agregado (SGS 29034)")
    ax.set_title("Comprometimento individual — dispersão (REF)")
    ax.set_ylabel("% da renda"); ax.set_ylim(bottom=0); ax.legend(fontsize=8)
    add_fig(save(fig, "s4b_ref_dispersion.png"),
            "The individual-level interquartile range around the median comprometimento, with the published "
            "aggregate (SGS 29034, dashed) for reference — the aggregate sits well below the squeezed upper "
            "quartile.",
            "BCB REF statistical annexes 2022–2026 (scrape_16): comprometimento de renda individual, "
            "interquartile.")


# --------------------------------------------------------------------------- #
# Competition figures
# --------------------------------------------------------------------------- #
def fig_hhi():
    c = load("competition_concentration.csv", parse_dates=["date"])
    if c is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for ph in ["open-data", "transactional-data", "payment-initiation"]:
        s = c[(c["phase"] == ph) & (c["role"] == "server")].sort_values("date")
        if not s.empty:
            ax.plot(s["date"], s["hhi"], lw=1.5, label=ph)
    ax.axhline(1500, ls="--", color="0.6", lw=0.8)
    ax.set_title("Transmitter concentration (HHI) over time — falling = more competitive")
    ax.set_ylabel("HHI (all institutions)"); ax.legend(fontsize=8)
    add_fig(save(fig, "c1_hhi.png"),
            "Herfindahl–Hirschman index of transmitter (data-provider) weekly call volume across "
            "all participating institutions, by phase. The dashed line marks the 1500 "
            "moderate-concentration threshold; a falling HHI indicates declining concentration / "
            "rising competition.",
            "competition_concentration (panel_3) from the per-institution pull (scrape_20).")


def fig_cr_roles():
    c = load("competition_concentration.csv", parse_dates=["date"])
    if c is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for role, lab in [("server", "Transmitters (data providers)"), ("client", "Receivers (data consumers)")]:
        s = c[(c["phase"] == "transactional-data") & (c["role"] == role)].sort_values("date")
        if not s.empty:
            ax.plot(s["date"], s["cr4"], lw=1.6, label=lab)
    ax.set_title("Top-4 concentration (CR4): transmitters vs receivers — transactional")
    ax.set_ylabel("CR4 (% of ranked weekly calls)"); ax.legend(fontsize=8)
    add_fig(save(fig, "c2_cr_roles.png"),
            "Top-4 concentration of transmitters (incumbents sharing customer data) vs receivers "
            "(institutions consuming it) in the transactional-data phase — a read on which side of "
            "the data-sharing market is more concentrated.",
            "competition_concentration (panel_3).")


def fig_top_transmitters():
    sh = load("competition_org_shares.csv", parse_dates=["date"])
    if sh is None:
        return
    d = sh[(sh["phase"] == "transactional-data") & (sh["role"] == "server")]
    if d.empty:
        return
    top = d[d["date"] == d["date"].max()].nlargest(6, "total")["organisation"].tolist()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for org in top:
        g = d[d["organisation"] == org].sort_values("date")
        ax.plot(g["date"], g["share"] * 100, lw=1.5, label=str(org)[:22])
    ax.set_title("Transmitter market share over time — top 6 (transactional)")
    ax.set_ylabel("% of ranked weekly calls"); ax.legend(fontsize=8, ncol=2)
    add_fig(save(fig, "c3_top_transmitters.png"),
            "Weekly market share of the six largest transmitters (data providers) in the "
            "transactional-data phase, as a share of the phase's total weekly calls.",
            "competition_org_shares (panel_3).")


def fig_api_mix():
    api = load("of_api_week.csv", parse_dates=["date"])
    if api is None:
        return
    d = api[api["phase"] == "transactional-data"].copy()
    if d.empty:
        return
    d["share"] = d["total"] / d.groupby("date")["total"].transform("sum")
    top = d[d["date"] == d["date"].max()].nlargest(6, "total")["api_name"].tolist()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for a in top:
        g = d[d["api_name"] == a].sort_values("date")
        ax.plot(g["date"], g["share"] * 100, lw=1.5, label=str(a)[:22])
    ax.set_title("API/product mix over time — top 6 (transactional)")
    ax.set_ylabel("% of weekly calls"); ax.legend(fontsize=8, ncol=2)
    add_fig(save(fig, "c4_api_mix.png"),
            "Share of weekly transactional-data API calls by product (top 6) — which data products "
            "drive Open Finance volume and how the mix shifts over time.",
            "of_api_week (scrape_11).")


# --------------------------------------------------------------------------- #
# Competition statistics
# --------------------------------------------------------------------------- #
def stat_conc_latest() -> str:
    c = load("competition_concentration.csv", parse_dates=["date"])
    if c is None:
        return "_(competition panel unavailable)_"
    last = c.sort_values("date").groupby(["phase", "role"]).last().reset_index()
    t = last[["phase", "role", "date", "n_orgs", "hhi", "cr4", "cr8", "top_org", "top_share"]].copy()
    t["date"] = t["date"].dt.date
    t = t.rename(columns={"phase": "Fase", "role": "Papel", "date": "Semana", "n_orgs": "N",
                          "hhi": "HHI", "cr4": "CR4 (%)", "cr8": "CR8 (%)",
                          "top_org": "Líder", "top_share": "Share líder (%)"})
    return md_table(t)


def stat_conc_trend() -> str:
    c = load("competition_concentration.csv", parse_dates=["date"])
    if c is None:
        return "_(unavailable)_"
    rows = []
    for (ph, role), g in c.groupby(["phase", "role"]):
        g = g.sort_values("date")
        a, b = g.iloc[0], g.iloc[-1]
        rows.append({"Fase": ph, "Papel": role, "HHI início": a["hhi"], "HHI fim": b["hhi"],
                     "CR4 início (%)": a["cr4"], "CR4 fim (%)": b["cr4"],
                     "Δ HHI": b["hhi"] - a["hhi"]})
    return md_table(pd.DataFrame(rows))


def stat_top_institutions() -> str:
    sh = load("competition_org_shares.csv", parse_dates=["date"])
    if sh is None:
        return "_(unavailable)_"
    out = []
    for role, lab in [("server", "Transmissores"), ("client", "Receptores")]:
        d = sh[(sh["phase"] == "transactional-data") & (sh["role"] == role)]
        if d.empty:
            continue
        last = d[d["date"] == d["date"].max()].nlargest(5, "total")
        for _, r in last.iterrows():
            out.append({"Papel": lab, "Instituição": r["organisation"],
                        "Chamadas/semana": r["total"], "Share (%)": r["share"] * 100})
    return md_table(pd.DataFrame(out), floatfmt=",.1f")


def stat_growth() -> str:
    g = load("competition_growth.csv")
    if g is None:
        return "_(unavailable)_"
    d = g[(g["phase"] == "transactional-data") & (g["role"] == "server") & (g["total_first"] > 0)]
    d = d.nlargest(8, "growth_x")[["organisation", "date_first", "date_last", "total_first", "total_last", "growth_x"]]
    d = d.rename(columns={"organisation": "Instituição", "date_first": "1ª semana", "date_last": "Última",
                          "total_first": "Calls início", "total_last": "Calls fim", "growth_x": "×"})
    return md_table(d, floatfmt=",.1f")


def build():
    for f in (fig_national_sgs, fig_validation, fig_endividamento_uf, fig_burden_uf_latest,
              fig_modalidade, fig_inadimplencia, fig_rates, fig_of_apicalls,
              # "Since 2020" — the debt/Open-Finance evolution
              fig_debt_since_2020, fig_of_adoption_splice,
              fig_peic_extensive, fig_bcb_intensive, fig_ref_faixa, fig_ref_dispersion,
              fig_hhi, fig_cr_roles, fig_top_transmitters, fig_api_mix,
              # macro additions (GDP / employment / inflation / public debt / geographic panel)
              fig_gdp_national, fig_unemployment, fig_public_debt, fig_gdp_municipal,
              fig_employment_geo, fig_caged, fig_ipca_metro, fig_macro_scatter):
        try:
            f()
        except Exception as exc:
            log.warning("%s failed: %s", f.__name__, exc)


# --------------------------------------------------------------------------- #
# Descriptive statistics (markdown fragments)
# --------------------------------------------------------------------------- #
def stat_sgs_latest() -> str:
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return "_(SGS panel unavailable)_"
    codes = {29034: "Comprometimento (serviço, incl. hab.)", 29035: "Comprometimento (ex-hab.)",
             29033: "Comprometimento (juros)", 29037: "Endividamento (incl. hab.)",
             29038: "Endividamento (ex-hab.)"}
    rows = []
    for c, lab in codes.items():
        s = sgs[sgs["series_code"] == c]
        if s.empty:
            continue
        last = s.loc[s["date"].idxmax()]
        rows.append({"Série": lab, "SGS": c, "Último valor (%)": last["value"],
                     "Data": last["date"].date(), "Mín": s["value"].min(), "Máx": s["value"].max()})
    return md_table(pd.DataFrame(rows))


def stat_burden_uf() -> str:
    bur = load("constructed_debt_burden_uf.csv")
    if bur is None:
        return "_(constructed panel unavailable)_"
    yr = int(bur["year"].max())
    d = bur[bur["year"] == yr][["uf", "endividamento_pct", "comprometimento_total_pct", "credit_per_capita"]]
    d = d.sort_values("endividamento_pct", ascending=False).rename(columns={
        "uf": "UF", "endividamento_pct": "Endivid. (%)",
        "comprometimento_total_pct": "Compromet. total (%)", "credit_per_capita": "Crédito/capita (R$)"})
    return f"**Ano {yr}.**\n\n" + md_table(d, floatfmt=",.1f")


def stat_national_implied() -> str:
    bur = load("constructed_debt_burden_uf.csv")
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if bur is None:
        return "_(unavailable)_"
    has_total = "carteira_pf_total" in bur.columns
    g = bur.groupby("year").apply(lambda x: pd.Series({
        "Endivid. consumo (%)": 100 * x["carteira_pf"].sum() / x["income_aggregate_annual"].sum(),
        "Endivid. PF total (%)": (100 * x["carteira_pf_total"].sum() / x["income_aggregate_annual"].sum()
                                  if has_total else float("nan")),
        "Compromet. principal (%)": 100 * x["debt_service_principal_12m"].sum() / x["income_aggregate_annual"].sum(),
    }), include_groups=False).reset_index()
    if sgs is not None:
        sgs["year"] = sgs["date"].dt.year
        off = sgs[sgs["series_code"] == 29037].groupby("year")["value"].mean().rename("Endivid. BCB (%)")
        g = g.merge(off, on="year", how="left")
    g = g.rename(columns={"year": "Ano"}).tail(8)
    return md_table(g, floatfmt=",.1f")


def stat_modalidade() -> str:
    mod = load("scr_carteira_by_modalidade.csv", parse_dates=["date"])
    if mod is None:
        return "_(modalidade panel unavailable)_"
    pf = mod[mod["cliente"].astype(str).str.upper() == "PF"]
    last = pf[pf["date"] == pf["date"].max()]
    tot = last["carteira_ativa"].sum()
    t = (last.groupby("modalidade")["carteira_ativa"].sum().sort_values(ascending=False).head(10) / 1e9).reset_index()
    t["Share (%)"] = 100 * t["carteira_ativa"] / (tot / 1e9)
    t = t.rename(columns={"modalidade": "Modalidade (PF)", "carteira_ativa": "Carteira (R$ bi)"})
    return f"**Mês de referência {pf['date'].max().date()}.**\n\n" + md_table(t)


def stat_products() -> str:
    idx = load("of_products_index.csv")
    if idx is None:
        return "_(products index unavailable)_"
    g = idx.groupby("group").agg(Endpoints=("url", "count"), Registros=("records", "sum"),
                                 Instituições=("org", "nunique")).reset_index().rename(columns={"group": "Grupo"})
    return md_table(g, floatfmt=",.0f")


def stat_reports() -> str:
    rep = load("of_reports_metrics.csv")
    if rep is None or rep.empty:
        return "_(no pre-2023 figures extracted)_"
    r = rep[["period", "metric", "value_text"]].drop_duplicates().rename(
        columns={"period": "Período", "metric": "Métrica", "value_text": "Valor (texto)"})
    return md_table(r.head(12), floatfmt="")


def stat_prehistory() -> str:
    pre = load("of_prehistory_panel.csv", parse_dates=["date"])
    if pre is None or pre.empty:
        return "_(prehistory panel unavailable)_"
    labels = {"chamadas_apis": "Chamadas de APIs (acum.)", "consentimentos": "Consentimentos ativos",
              "instituicoes": "Instituições participantes"}
    d = pre.copy()
    d["Métrica"] = d["metric"].map(labels).fillna(d["metric"])
    d["Data"] = d["date"].dt.date
    d = d[["Data", "Métrica", "value_text", "source"]].rename(
        columns={"value_text": "Valor", "source": "Fonte"})
    return md_table(d.sort_values(["Métrica", "Data"]), floatfmt="")


def stat_peic() -> str:
    peic = load("peic_panel.csv", parse_dates=["date"])
    if peic is None:
        return "_(PEIC unavailable)_"
    p = peic.sort_values("date")
    first, last = p.iloc[0], p.iloc[-1]
    # annual December snapshots since 2019 for a compact trend
    p["year"] = p["date"].dt.year
    dec = p[p["date"].dt.month.isin([12, 5])].groupby("year").last().reset_index()
    dec = dec[dec["year"] >= 2019][["year", "endividadas_pct", "atraso_pct",
                                    "sem_condicoes_pct", "renda_comprometida_pct"]].copy()
    dec["year"] = dec["year"].astype(int).astype(str)
    dec = dec.rename(columns={"year": "Ano", "endividadas_pct": "Endividadas (%)",
                              "atraso_pct": "Em atraso (%)", "sem_condicoes_pct": "Sem condições (%)",
                              "renda_comprometida_pct": "Renda comprom. (%)"})
    head = (f"**PEIC/CNC, {first['date'].date()}→{last['date'].date()}** "
            f"({len(p)} meses). Famílias endividadas: {first['endividadas_pct']:.0f}% → "
            f"{last['endividadas_pct']:.0f}%.\n\n")
    return head + md_table(dec, floatfmt=",.1f")


def stat_inventory() -> str:
    rows = []
    specs = [
        ("api_requests_evolution_panel.csv", "OpFin dashboard — API calls (weekly)", "dashboard.openfinancebrasil.org.br"),
        ("consents_active_panel.csv", "OpFin dashboard — active consents", "dashboard (scrape_3)"),
        ("funnels_panel.csv", "OpFin dashboard — conversion funnels", "dashboard (scrape_4)"),
        ("bcb_sgs_panel.csv", "BCB SGS macro/credit/debt-burden series", "api.bcb.gov.br/dados (scrape_6)"),
        ("peic_panel.csv", "PEIC/CNC — % famílias endividadas/atraso (survey)", "CNC via ABINEE (scrape_15)"),
        ("serasa_inadimplencia.csv", "Serasa — nº de inadimplentes (registry)", "Serasa releases (scrape_15)"),
        ("ref_household_debt.csv", "BCB REF — comprometimento distribucional", "REF annexes (scrape_16)"),
        ("of_prehistory_panel.csv", "OpFin pré-2023 — chamadas/consentimentos", "OFB report PDFs (panel_5)"),
        ("of_products_index.csv", "OpFin per-institution products index", "data.directory... (scrape_8)"),
        ("scr_carteira_by_uf.csv", "SCR carteira/inadimplência by UF", "BCB SCR.data (panel_1)"),
        ("scr_carteira_by_modalidade.csv", "SCR carteira by cliente×modalidade", "BCB SCR.data (panel_1)"),
        ("constructed_debt_burden_uf.csv", "Constructed debt burden by UF", "SCR + IBGE SIDRA (panel_2)"),
        ("gdp_muni_panel.csv", "Municipal GDP + value-added by sector", "IBGE SIDRA t/5938 (scrape_12)"),
        ("population_muni_panel.csv", "Municipal population estimates", "IBGE SIDRA t/6579 (scrape_12)"),
        ("ipca_metro_panel.csv", "IPCA by metropolitan area (sub-national inflation)", "IBGE SIDRA t/7060 (scrape_12)"),
        ("employment_rais_muni.csv", "Municipal formal-job stock + wages (RAIS)", "Base dos Dados br_me_rais (scrape_13)"),
        ("employment_caged_muni.csv", "Municipal monthly net formal hirings (CAGED)", "Base dos Dados br_me_caged (scrape_13)"),
        ("macro_mca_panel.csv", "Master macro panel — MCA×year (GDP+emprego+dívida+controles)", "panel_4_macro_mca.py"),
    ]
    for fn, desc, src in specs:
        p = PROC / fn
        if not p.exists():
            continue
        d = pd.read_csv(p)
        period = ""
        if "date" in d:
            dd = pd.to_datetime(d["date"], errors="coerce")
            period = f"{dd.min().date()}–{dd.max().date()}"
        elif "year" in d:
            period = f"{int(d['year'].min())}–{int(d['year'].max())}"
        rows.append({"Dataset": fn.replace(".csv", ""), "Conteúdo": desc, "Linhas": len(d),
                     "Período": period, "Fonte": src})
    return md_table(pd.DataFrame(rows), floatfmt=",.0f")


# --------------------------------------------------------------------------- #
# Macro figures — GDP, employment, inflation, public debt (national)
# --------------------------------------------------------------------------- #
def _sgs_series(sgs, code):
    s = sgs[sgs["series_code"] == code].sort_values("date")
    return s if not s.empty else None


def fig_gdp_national():
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    lvl = _sgs_series(sgs, 22109)          # PIB acumulado 12m (R$ milhões)
    if lvl is not None:
        ax[0].plot(lvl["date"], lvl["value"] / 1e6, "C0-", lw=1.6)
        ax[0].set_title("PIB acumulado 12 meses"); ax[0].set_ylabel("R$ trilhões (correntes)")
    gr = _sgs_series(sgs, 7326)            # variação real anual %
    if gr is not None:
        ax[1].bar(gr["date"].dt.year, gr["value"], color=["C3" if v < 0 else "C2" for v in gr["value"]])
        ax[1].axhline(0, color="0.5", lw=0.8)
        ax[1].set_title("PIB — variação real anual"); ax[1].set_ylabel("% a.a.")
    add_fig(save(fig, "m1_gdp_national.png"),
            "Brazilian GDP: 12-month accumulated level (current prices) and annual real growth "
            "(green = expansion, red = recession — note 2015-16 and 2020).",
            "BCB SGS 22109 (PIB acum. 12m) and 7326 (PIB variação real anual) — scrape_6_bcb_sgs.py.")


def fig_unemployment():
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return
    un = _sgs_series(sgs, 24369)
    if un is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(un["date"], un["value"], "C1-", lw=1.6, label="Taxa de desocupação (PNAD Contínua)")
    rend = _sgs_series(sgs, 24382)         # rendimento médio real
    if rend is not None:
        ax2 = ax.twinx()
        ax2.plot(rend["date"], rend["value"], "C0--", lw=1.2, label="Rendimento médio real (R$)")
        ax2.set_ylabel("R$ (rendimento médio real)")
    ax.set_title("Labour market — Brazil (PNAD Contínua)"); ax.set_ylabel("% desocupação"); ax.legend(fontsize=8, loc="upper right")
    add_fig(save(fig, "m2_unemployment.png"),
            "Unemployment rate and average real labour income (PNAD Contínua, monthly since 2012). "
            "The 2020-21 pandemic spike above 14% and subsequent decline are visible.",
            "BCB SGS 24369 (taxa de desocupação) and 24382 (rendimento médio real) — scrape_6_bcb_sgs.py.")


def fig_public_debt():
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for code, lab, c in [(13762, "Dívida bruta do governo geral", "C3"),
                         (4536, "Dívida líquida do setor público", "C0")]:
        s = _sgs_series(sgs, code)
        if s is not None:
            ax.plot(s["date"], s["value"], c, lw=1.6, label=lab)
    ax.set_title("Public-sector debt — Brazil"); ax.set_ylabel("% do PIB"); ax.legend(fontsize=8)
    add_fig(save(fig, "m3_public_debt.png"),
            "General-government gross debt and consolidated public-sector net debt, both as a share "
            "of GDP — the fiscal backdrop to household credit conditions.",
            "BCB SGS 13762 (dívida bruta gov. geral) and 4536 (dívida líquida setor público) — scrape_6.")


def fig_gdp_municipal():
    muni = load("gdp_muni_panel.csv")
    mca = load("gdp_mca_panel.csv")
    if muni is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    nat = muni.dropna(subset=["gdp_total_brl1000"]).groupby("year")["gdp_total_brl1000"].sum() * 1000 / 1e12
    ax[0].plot(nat.index, nat.values, "C2-o", ms=3, lw=1.6)
    ax[0].set_title("GDP summed from municipalities"); ax[0].set_ylabel("R$ trilhões (correntes)")
    if mca is not None and "gdp_per_capita_brl" in mca:
        yr = int(mca.dropna(subset=["gdp_per_capita_brl"])["year"].max())
        d = mca[(mca["year"] == yr) & mca["gdp_per_capita_brl"].notna()]
        ax[1].hist(d["gdp_per_capita_brl"] / 1000, bins=40, color="C0", alpha=0.85)
        ax[1].set_title(f"MCA GDP per capita — {yr}"); ax[1].set_xlabel("R$ mil por habitante"); ax[1].set_ylabel("nº de MCAs")
    add_fig(save(fig, "m4_gdp_municipal.png"),
            "Municipal GDP: national total rebuilt by summing the ~5 570 municipalities (validates the "
            "IBGE municipal accounts), and the cross-sectional distribution of GDP per capita across the "
            "468 Minimum Comparable Areas (MCAs) in the latest published year.",
            "IBGE SIDRA table 5938 (PIB dos Municípios), var 37/543 — scrape_12_ibge_macro.py; aggregated by panel_4.")


def fig_employment_geo():
    rais = load("employment_rais_muni.csv")
    emca = load("employment_mca_panel.csv")
    if rais is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.7, 4.0))
    nat = rais.groupby("year")["vinculos_ativos"].sum() / 1e6
    ax[0].bar(nat.index, nat.values, color="C0")
    ax[0].set_title("Formal jobs (RAIS active bonds)"); ax[0].set_ylabel("milhões de vínculos ativos")
    if emca is not None:
        yr = int(emca.dropna(subset=["rais_vinculos_ativos"])["year"].max())
        top = emca[emca["year"] == yr].nlargest(10, "rais_vinculos_ativos")
        ax[1].barh(top["mca_code"].astype(str), top["rais_vinculos_ativos"] / 1e6, color="C4")
        ax[1].set_title(f"Top-10 MCAs by formal jobs — {yr}"); ax[1].set_xlabel("milhões"); ax[1].invert_yaxis()
    add_fig(save(fig, "m5_employment_geo.png"),
            "Formal employment (RAIS active labour bonds on 31 Dec): national total by year, and the ten "
            "largest MCAs by formal-job count in the latest year (MCA codes; the big metros dominate).",
            "RAIS via Base dos Dados br_me_rais.microdados_vinculos — scrape_13; aggregated to MCA by panel_4.")


def fig_caged():
    caged = load("employment_caged_muni.csv")
    if caged is None:
        return
    has_regime = "regime" in caged.columns and caged["regime"].nunique() > 1
    fig, ax = plt.subplots(1, 2, figsize=(9.7, 3.8))
    # (a) monthly flow. The saldo is validated against official CAGED (by competência de movimentação;
    # no late-declaration accumulation). But the 2020 old→Novo methodology change is a genuine level
    # break — Novo CAGED ingests eSocial and runs systematically higher — so the two regimes are drawn
    # as separate segments with the break marked, not one continuous line.
    if has_regime:
        for reg, col, lab in [("antigo", "#cfcfcf", "antigo (mês)"),
                              ("novo", "#a8cfe6", "Novo (mês)")]:
            g = caged[caged["regime"] == reg].groupby(["year", "month"])["saldo"].sum().reset_index()
            if g.empty:
                continue
            g["date"] = pd.to_datetime(dict(year=g["year"], month=g["month"], day=1))
            g = g.sort_values("date")
            ax[0].plot(g["date"], g["saldo"] / 1e3, "-", color=col, lw=0.8, label=lab)
        ax[0].axvline(pd.Timestamp("2020-01-01"), ls="--", color="0.55", lw=1)
    else:
        m = caged.groupby(["year", "month"])["saldo"].sum().reset_index()
        m["date"] = pd.to_datetime(dict(year=m["year"], month=m["month"], day=1))
        m = m.sort_values("date")
        ax[0].plot(m["date"], m["saldo"] / 1e3, "-", color="#a8cfe6", lw=0.8, label="mês")
    ax[0].axhline(0, color="0.5", lw=0.8)
    ax[0].set_title("CAGED — monthly flow + 12-month accumulated trend"); ax[0].set_ylabel("mil empregos / mês")
    # 12-month TRAILING ROLLING SUM (the accumulated annual pace) on a twin axis — this is the trend
    # once the December seasonal sawtooth is smoothed out (each point = net jobs over the prior 12
    # months). Computed on the continuous monthly series; the window spanning 2019→2020 blends the two
    # CAGED methodologies for ~12 months (dashed there).
    mall = caged.groupby(["year", "month"])["saldo"].sum().reset_index()
    mall["date"] = pd.to_datetime(dict(year=mall["year"], month=mall["month"], day=1))
    mall = mall.sort_values("date")
    mall["roll"] = mall["saldo"].rolling(12).sum() / 1e6
    axr = ax[0].twinx()
    solid = mall[(mall["date"] < "2020-01-01") | (mall["date"] >= "2021-01-01")]
    trans = mall[(mall["date"] >= "2019-12-01") & (mall["date"] <= "2021-01-01")]
    axr.plot(mall["date"], mall["roll"], color="#08519c", lw=2.0, label="soma móvel 12m")
    axr.plot(trans["date"], trans["roll"], color="#08519c", lw=2.0, ls=":")
    axr.axhline(0, color="#08519c", lw=0.5, alpha=0.3)
    axr.set_ylabel("acum. 12 meses (milhões)", color="#08519c", fontsize=9)
    axr.tick_params(axis="y", labelcolor="#08519c")
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = axr.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, fontsize=6, loc="lower left")
    # (b) annual bars — hatch/flag the latest, incomplete year (CAGED is released monthly).
    ann = caged.groupby("year")["saldo"].sum() / 1e6
    months_by_year = caged.groupby("year")["month"].nunique()
    partial = set(months_by_year[months_by_year < 12].index)
    bars = ax[1].bar(ann.index, ann.values, color=["C3" if v < 0 else "C2" for v in ann.values])
    for yr, b in zip(ann.index, bars):
        if yr in partial:
            b.set_hatch("///"); b.set_alpha(0.5)
            ax[1].annotate(f"{int(months_by_year[yr])}m\nparcial", (yr, b.get_height()),
                           textcoords="offset points", xytext=(0, 4 if b.get_height() >= 0 else -14),
                           ha="center", fontsize=6, color="0.3")
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].set_title("CAGED — annual net balance"); ax[1].set_ylabel("milhões de empregos / ano")
    add_fig(save(fig, "m6_caged.png"),
            "Net formal job creation (admissions − dismissals) from CAGED, by competência de movimentação "
            "(validated against official CAGED, e.g. 2023 = +1.478M, Dec = −430,159; no late-declaration "
            "accumulation). Left: the faint monthly flow has a large seasonal swing (deep every December, "
            "when temporary/year-end contracts end) — this is real seasonality, not error; the bold navy "
            "line is the **12-month accumulated pace** (trailing rolling sum, right axis) that smooths it "
            "away and shows the trend. The 2020 old→Novo methodology break is marked (Novo uses eSocial "
            "and runs higher; dotted where the 12-month window blends the two). Right: annual net balance; "
            "the latest, incomplete year is hatched.",
            "CAGED via Base dos Dados br_me_caged (microdados_movimentacao + microdados_antigos) — scrape_13.")


def _ipca_true_12m(g: pd.DataFrame) -> pd.Series:
    """True rolling 12-month inflation from the monthly variation: ∏(1+mᵢ/100)−1.

    IBGE table 7060 var 69 (stored as ``ipca_var_12m_pct``) is in fact the
    *acumulada no ano* (year-to-date) series — it resets to the January monthly
    reading every January, so plotting it produces a spurious sawtooth. We
    instead compound the monthly series (var 63, ``ipca_var_mensal_pct``), which
    is a proper seasonality-free 12-month rate (they agree in December, where
    year-to-date = 12-month, confirming the diagnosis)."""
    g = g.sort_values("date")
    return (1 + g["ipca_var_mensal_pct"] / 100).rolling(12).apply(
        lambda x: x.prod(), raw=True) * 100 - 100


def fig_ipca_metro():
    ip = load("ipca_metro_panel.csv", parse_dates=["date"])
    if ip is None or "ipca_var_mensal_pct" not in ip.columns:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4))
    areas = (ip.groupby("area_name")["ipca_var_mensal_pct"].count().nlargest(6).index.tolist())
    for a in areas:
        g = ip[ip["area_name"] == a].sort_values("date").copy()
        g["true12m"] = _ipca_true_12m(g)
        g = g.dropna(subset=["true12m"])
        ax.plot(g["date"], g["true12m"], lw=1.3, label=str(a)[:22])
    ax.set_title("IPCA 12-month inflation by metropolitan area"); ax.set_ylabel("% acum. 12 meses")
    ax.legend(fontsize=7, ncol=2)
    add_fig(save(fig, "m7_ipca_metro.png"),
            "Sub-national inflation: true 12-month IPCA for the metropolitan/capital price-collection areas — "
            "the finest geographic inflation IBGE publishes (national IPCA/IGP-M are in the SGS panel). "
            "Computed by compounding the monthly variation (∏(1+mᵢ)−1); IBGE's var 69 in table 7060 is "
            "*year-to-date* accumulation (it resets each January), so it is not used directly. Series begins "
            "Dec-2020 (first month with 12 preceding readings).",
            "IBGE SIDRA table 7060 (IPCA por área), var 63 (variação mensal) — scrape_12_ibge_macro.py.")


def fig_macro_scatter():
    p = load("macro_mca_panel.csv")
    if p is None:
        return
    need = {"gdp_per_capita_brl", "rais_vinculos_ativos", "population"}
    if not need.issubset(p.columns):
        return
    d = p[p[list(need)].notna().all(axis=1) & (p["population"] > 0)].copy()
    if d.empty:
        return
    yr = int(d["year"].max())
    d = d[d["year"] == yr]
    d["formal_jobs_per100"] = 100 * d["rais_vinculos_ativos"] / d["population"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sc = ax.scatter(d["gdp_per_capita_brl"] / 1000, d["formal_jobs_per100"],
                    s=14, c=d["uf_endividamento_pct"], cmap="viridis", alpha=0.8)
    ax.set_xscale("log")
    ax.set_title(f"Cross-MCA structure — {yr}")
    ax.set_xlabel("GDP per capita (R$ mil, log)"); ax.set_ylabel("Formal jobs per 100 residents")
    cb = fig.colorbar(sc, ax=ax); cb.set_label("UF endividamento (% renda)")
    add_fig(save(fig, "m8_macro_scatter.png"),
            f"What the assembled MCA panel enables: each point is one of the 468 MCAs in {yr}, plotting formal "
            "employment intensity against GDP per capita, coloured by the state-level household debt burden. "
            "Richer, more formalized MCAs cluster together — the panel supports exactly this kind of cross-city analysis.",
            "macro_mca_panel (panel_4): IBGE GDP + RAIS employment + SCR/IBGE UF debt burden.")


# --------------------------------------------------------------------------- #
# Macro statistics
# --------------------------------------------------------------------------- #
def stat_macro_national() -> str:
    sgs = load("bcb_sgs_panel.csv", parse_dates=["date"])
    if sgs is None:
        return "_(SGS panel unavailable)_"
    codes = {7326: "PIB — variação real anual (%)", 24369: "Desemprego — PNAD Contínua (%)",
             13522: "IPCA acumulado 12m (%)", 432: "Meta Selic (% a.a.)",
             13762: "Dívida bruta gov. geral (% PIB)", 4536: "Dívida líquida setor público (% PIB)"}
    rows = []
    for c, lab in codes.items():
        s = sgs[sgs["series_code"] == c]
        if s.empty:
            continue
        last = s.loc[s["date"].idxmax()]
        rows.append({"Série": lab, "SGS": c, "Último valor": round(last["value"], 2),
                     "Data": last["date"].date(), "Mín": round(s["value"].min(), 2), "Máx": round(s["value"].max(), 2)})
    return md_table(pd.DataFrame(rows), floatfmt=",.2f")


def stat_gdp_mca() -> str:
    p = load("macro_mca_panel.csv")
    if p is None or "gdp_per_capita_brl" not in p.columns:
        return "_(MCA GDP unavailable)_"
    yr = int(p.dropna(subset=["gdp_per_capita_brl"])["year"].max())
    d = p[(p["year"] == yr) & p["gdp_per_capita_brl"].notna()].copy()
    d["pc"] = (d["gdp_per_capita_brl"] / 1000).round(1)
    cols = ["mca_code", "state_uf", "region", "pc"]
    top = d.nlargest(5, "gdp_per_capita_brl")[cols]
    bot = d.nsmallest(5, "gdp_per_capita_brl")[cols]
    tbl = pd.concat([top, bot]).rename(columns={"mca_code": "MCA", "state_uf": "UF",
                                                "region": "Região", "pc": "PIB p/cap (R$ mil)"})
    tot = d["gdp_total_brl1000"].sum() * 1000 / 1e12
    return (f"**Ano {yr}** — {d['mca_code'].nunique()} MCAs, PIB municipal somado ≈ **R$ {tot:,.1f} tri**. "
            f"Maiores e menores MCAs por PIB per capita:\n\n" + md_table(tbl, floatfmt=",.1f"))


def stat_employment() -> str:
    rais = load("employment_rais_muni.csv")
    caged = load("employment_caged_muni.csv")
    if rais is None and caged is None:
        return "_(employment panels unavailable)_"
    df = None
    if rais is not None:
        r = rais.groupby("year").agg(vinc=("vinculos_ativos", "sum")).reset_index()
        r["Vínculos ativos (mi)"] = (r["vinc"] / 1e6).round(2)
        df = r[["year", "Vínculos ativos (mi)"]]
    if caged is not None:
        c = caged.groupby("year")["saldo"].sum().reset_index()
        c["Saldo CAGED (mil)"] = (c["saldo"] / 1e3).round(1)
        c = c[["year", "Saldo CAGED (mil)"]]
        df = c if df is None else df.merge(c, on="year", how="outer")
    df = df.sort_values("year").rename(columns={"year": "Ano"}).tail(8)
    return md_table(df, floatfmt=",.1f")


def stat_ipca_metro() -> str:
    ip = load("ipca_metro_panel.csv", parse_dates=["date"])
    if ip is None or "ipca_var_mensal_pct" not in ip.columns:
        return "_(metro IPCA unavailable)_"
    # True 12-month rate per area (var 69 is year-to-date, see _ipca_true_12m).
    ip = ip.sort_values("date").copy()
    ip["ipca_12m"] = ip.groupby("area_name", group_keys=False).apply(
        _ipca_true_12m, include_groups=False)
    last = ip.dropna(subset=["ipca_12m"]).groupby("area_name").last().reset_index()
    d = last[["area_name", "date", "ipca_12m"]].sort_values("ipca_12m", ascending=False)
    d["date"] = d["date"].dt.date
    d = d.rename(columns={"area_name": "Área", "date": "Mês", "ipca_12m": "IPCA 12m (%)"})
    return md_table(d, floatfmt=",.2f")


def stat_macro_panel_coverage() -> str:
    p = load("macro_mca_panel.csv")
    if p is None:
        return "_(macro_mca_panel unavailable)_"
    groups = {
        "GDP (IBGE 5938)": ["gdp_total_brl1000", "gdp_per_capita_brl", "population"],
        "Emprego RAIS": ["rais_vinculos_ativos", "rais_massa_salarial"],
        "Fluxo CAGED": ["caged_saldo"],
        "Dívida UF (SCR/IBGE)": ["uf_endividamento_pct", "uf_comprometimento_pct"],
        "Controles nacionais (SGS)": ["nat_ipca_12m_pct", "nat_selic_meta_pct", "nat_unemployment_pct",
                                      "nat_gdp_real_growth_pct", "nat_govt_gross_debt_pct_gdp"],
    }
    rows = []
    for g, cols in groups.items():
        cols = [c for c in cols if c in p.columns]
        if not cols:
            continue
        cov = 100 * p[cols].notna().any(axis=1).mean()
        yrs = p.loc[p[cols].notna().any(axis=1), "year"]
        rows.append({"Bloco": g, "Colunas": len(cols), "Cobertura (%)": round(cov, 1),
                     "Anos": f"{int(yrs.min())}–{int(yrs.max())}" if len(yrs) else "—"})
    head = (f"**Unidade:** MCA × ano — **{p['mca_code'].nunique()} MCAs × "
            f"{int(p['year'].min())}–{int(p['year'].max())} = {len(p):,} linhas.**\n\n")
    return head + md_table(pd.DataFrame(rows), floatfmt=",.1f")


# --------------------------------------------------------------------------- #
# Report assembly + PDF
# --------------------------------------------------------------------------- #
REPORT_MD = DRAFTS / "REPORT_OPFIN.md"
REPORT_PDF = DRAFTS / "REPORT_OPFIN.pdf"
IDENT_MD = DRAFTS / "IDENTIFICATION.md"   # folded in as Part II (kept live by analysis_1..12)
CSS = """
body{font-family:'Segoe UI',Arial,sans-serif;font-size:11px;color:#1a1a1a;max-width:900px;margin:0 auto;line-height:1.5;}
h1{font-size:22px;border-bottom:3px solid #005F78;padding-bottom:6px;color:#003845;}
h2{font-size:16px;color:#005F78;border-bottom:1px solid #ccc;padding-bottom:3px;margin-top:26px;}
h3{font-size:13px;color:#003845;}
h4{font-size:12px;color:#005F78;margin-top:14px;}
h5{font-size:11px;color:#333;margin-top:10px;}
blockquote{border-left:3px solid #cfe0e6;margin:8px 0;padding:2px 10px;color:#444;}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:10px;}
th,td{border:1px solid #bbb;padding:4px 7px;text-align:left;}
th{background:#eef4f6;}
img{max-width:100%;height:auto;box-sizing:border-box;display:block;margin:10px auto;border:1px solid #eee;}
em{color:#555;}
code{background:#f2f2f2;padding:1px 3px;border-radius:3px;}
"""


def img(rel, caption, source):
    return (f"\n![]({rel})\n\n"
            f"*<small>**Figura.** {caption}<br/>**Fonte:** {source}</small>*\n")


def embed_doc(path: Path, heading: str) -> str:
    """Fold an external .md into the report as a subsection: emit `## heading`, drop the
    doc's own H1 title, and demote its headings one level so they nest cleanly. Headings
    inside code fences are left untouched."""
    if not path.exists():
        return f"## {heading}\n\n_(source document {path.name} not found)_\n"
    out = [f'<div style="page-break-before:always;"></div>\n', f"## {heading}\n",
           f"*Reproduced from [`{path.name}`]({path.name}) so this report is self-contained.*\n"]
    in_fence = False
    for line in path.read_text(encoding="utf-8").split("\n"):
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            out.append(line); continue
        if not in_fence:
            m = re.match(r"^(#{1,6})\s+(.*)$", line)
            if m:
                level = len(m.group(1))
                if level == 1:
                    continue                      # drop the doc's own title
                out.append("#" * min(level + 1, 6) + " " + m.group(2)); continue
        out.append(line)
    return "\n".join(out)


def fold_identification(path: Path, banner: str, keep_auto: bool = False) -> str:
    """Fold IDENTIFICATION.md in as Part II — used ONCE to bootstrap the self-contained
    REPORT_OPFIN.md (thereafter Part II lives inside the report and is edited there directly).

    - Drop the doc's own H1 title (the `banner` replaces it).
    - Drop the `# Appendix A — Detailed data inventory` section wholesale: it duplicates Part I's
      data sections and the Coverage/data-source technical appendix (this is the main de-duplication).
    - Demote the surviving appendix H1s (`# Appendix B/C …`) to H2 so they nest under the Part II H1.
    - Keep the §1–§12 (H2+) structure and its internal numbering intact.
    - `keep_auto=True` KEEPS the `<!-- AUTO:key -->` markers and the `<!-- AUTO-RESULTS-SLOT -->`
      anchor so the `analysis_1..12` scripts can keep updating their result blocks in REPORT_OPFIN.md
      directly (this is the whole point of the self-contained design). `keep_auto=False` strips them.
    """
    if not path.exists():
        return f"{banner}\n\n_(IDENTIFICATION.md not found — run analysis_1..12 first.)_\n"
    out, in_fence, drop = [], False, False
    for line in path.read_text(encoding="utf-8").split("\n"):
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence:
            if not keep_auto and re.match(r"^<!--\s*/?AUTO", line):   # drop AUTO delimiters + slot
                continue
            m = re.match(r"^(#{1,6})\s+(.*)$", line)
            if m:
                lvl, title = len(m.group(1)), m.group(2)
                if lvl == 1:
                    if title.lower().startswith("appendix a"):
                        drop = True                       # dup data inventory → drop to next H1
                        continue
                    drop = False
                    if title.lower().startswith("identification strategy"):
                        continue                          # banner replaces the doc title
                    out.append("## " + title)             # demote surviving appendix H1 → H2
                    continue
                if drop:
                    continue
                out.append(line)
                continue
        if drop:
            continue
        out.append(line)
    return banner + "\n\n" + "\n".join(out).strip() + "\n"


FRONT_MATTER = (
    "# Open Finance & Brazilian Household Debt — Evidence and Identification\n\n"
    "*Open_Finance_Debt subproject. This single report merges the descriptive data atlas "
    "(**Part I**) with the identification strategy and causal results (**Part II**); technical "
    "data-pipeline appendices follow. Figures and result tables are generated by `make_report.py` "
    "and the `analysis_1..12` scripts from the processed panels; all underlying data is "
    "public/no-auth and the raw/processed directories are gitignored.*\n\n"
    "## Executive summary\n\n"
    "**The fact.** Brazilian household debt rose sharply around the 2021 Open Finance rollout: the "
    "debt *stock* (endividamento) climbed from ~45% to ~52% of income and the share of indebted "
    "families (PEIC) from ~64% to ~78%, then both **plateaued**. Part I documents this and its "
    "anatomy — extensive vs intensive margins, who is squeezed (lower-income brackets), credit "
    "composition, the constructed state-level burden, and the macro/Selic backdrop — and shows the "
    "Open Finance ecosystem built out over the same window (API calls 2.7bn → 100bn+, active "
    "consents to ~60mn) while transactional data-sharing became *more* competitive (falling "
    "transmitter HHI).\n\n"
    "**The question.** Did Open Finance's consent-based **data sharing** *cause* the rise in "
    "household indebtedness and debt service? The mechanism of interest is reduced lender "
    "information asymmetry → better screening → expanded credit access (Stiglitz–Weiss; "
    "Jappelli–Pagano; He–Huang–Zhou; Babina et al.). Part II sets out why the naïve before/after is "
    "**not** identified — Open Finance rolled out nationally at common dates, coinciding exactly with "
    "the Selic V-shape (2% → 13.75% → easing) and PIX (same regulator, timing and bank cohort) — and "
    "builds the cross-sectional designs needed to separate it.\n\n"
    "**The answer.** Across the designs that identify off **time** (a national RDiT) or build an "
    "explicit **counterfactual** (a synthetic DiD across states), plus a properly-constructed "
    "**OpFin-exposure event-study** (regions ranked by bank presence × OpFin usage, not by debt "
    "burden) and the descriptive mechanism, **no clean, credibly identified causal effect of Open "
    "Finance data sharing on household debt survives** once Selic and PIX are accounted for. The raw "
    "2021 RDiT break collapses toward 0 as the macro/PIX controls enter; higher-exposure regions show "
    "no robust differential rise (with non-flat, pre-existing leads); and the synthetic control shows "
    "no upward divergence. The plain cross-sectional DiDs that lacked a clean control group are "
    "commented out (§12). This is consistent with the report's *accelerate-then-plateau* theory: a "
    "one-time frictions reduction whose effect is small relative to the macro cycle and empirically "
    "hard to separate from PIX. *A finding that vanishes under proper checks is itself the finding.*\n"
)

PART1_BANNER = (
    '<div style="page-break-before:always;"></div>\n\n'
    "# Part I — The descriptive picture: household debt and the Open Finance rollout\n\n"
    "*Part I is the descriptive data atlas — what the public BCB / IBGE / Open Finance data show "
    "about household debt and the Open Finance build-out. It establishes the stylized facts that "
    "Part II then subjects to causal identification. Sections keep their own numbering (§1–§12).*\n"
)

PART2_BANNER = (
    '<div style="page-break-before:always;"></div>\n\n'
    "# Part II — Identification strategy and causal results\n\n"
    "*Part I established the stylized fact — household debt accelerated then plateaued around the "
    "2021 Open Finance rollout. Part II asks whether Open Finance **caused** it: the causal question, "
    "why the national before/after is unidentified, the staged identification designs, the full "
    "results battery (auto-generated by `analysis_1..12`), the accelerate-then-plateau theory, and "
    "the literature. It keeps its own internal section numbering (§1–§12).*"
)

REFERENCES_BLOCK = (
    '<div style="page-break-before:always;"></div>\n\n'
    "# References\n\n"
    "All works cited in this report are maintained in BibTeX at `../../References.bib` "
    "(`Drafts/References.bib`). A role-grouped, annotated bibliography with links — "
    "identification / econometrics, open banking & information sharing, the plateau / diffusion "
    "mechanism, and Brazil PIX / open-finance analogs — is in **Part II, §8** and its "
    "**Appendix C**.\n"
)


# REPORT_OPFIN.md is ONE self-contained file. make_report owns two generated regions — the head
# (front matter + Part I descriptive) and the tail (technical appendices + references) — and updates
# only those in place. Everything between them (the hand-written Part II prose and the analysis
# AUTO result blocks) is the report's own content and is never touched by a rebuild.
HEAD_BEG, HEAD_END = "<!-- OPFIN:head -->", "<!-- /OPFIN:head -->"
TAIL_BEG, TAIL_END = "<!-- OPFIN:tail -->", "<!-- /OPFIN:tail -->"
# Git-tracked recovery copy of Part II (the hand-written identification prose + the analysis AUTO
# result blocks), stored alongside this script in the Code repo. The bootstrap rebuilds Part II from
# it, and every in-place run re-syncs it from the live report — so REPORT_OPFIN.md is fully
# recoverable (delete it and re-run make_report) even with the Drafts sources retired. To edit the
# Part II prose you can edit either the live report or this file; whichever is newer wins on the next
# run (the report is authoritative in steady state and syncs back to here).
PART2_TEMPLATE = SUB / "report_part2.md"

# Include the two folded technical appendices (DISCOVERY.md / DATA_SOURCES.md) in the report?
# Default False keeps the report lean; the bibliography is kept either way. See _build_tail().
INCLUDE_TECH_APPENDICES = False


def _build_head() -> str:
    return FRONT_MATTER + "\n\n" + PART1_BANNER + "\n\n" + assemble_md()


def _build_tail() -> str:
    # Toggle: when False the two folded technical appendices (DISCOVERY.md / DATA_SOURCES.md) are
    # omitted from the report to keep it lean; the References/bibliography is ALWAYS kept. Flip to
    # True to bring the appendices back (they stay on disk regardless). Only the tail region changes.
    if not INCLUDE_TECH_APPENDICES:
        return REFERENCES_BLOCK
    tech = "\n\n".join([
        embed_doc(SUB / "DISCOVERY.md",
                  "Technical appendix I — Dashboard endpoint catalog (reverse-engineering)"),
        embed_doc(SUB / "DATA_SOURCES.md",
                  "Technical appendix II — Coverage audit & data-source specs"),
    ])
    return tech + "\n\n" + REFERENCES_BLOCK


def _replace_region(text: str, beg: str, end: str, new_body: str) -> str:
    block = f"{beg}\n{new_body.strip()}\n{end}"
    return re.sub(re.escape(beg) + r".*?" + re.escape(end), lambda _: block, text,
                  count=1, flags=re.DOTALL)


def _extract_part2(text: str):
    """Return the Part II region (between the head and tail markers) of a REPORT_OPFIN.md text."""
    m = re.search(re.escape(HEAD_END) + r"(.*?)" + re.escape(TAIL_BEG), text, flags=re.DOTALL)
    return m.group(1).strip() if m else None


def write_or_update_report() -> str:
    """Produce the single self-contained REPORT_OPFIN.md and return its text.

    Steady state: the file already carries the OPFIN:head / OPFIN:tail markers, so only the two
    GENERATED regions (front matter + Part I; technical appendices + references) are replaced in
    place. The hand-written Part II and the analysis AUTO result blocks between them are preserved —
    so a rebuild never depends on (or is broken by the absence of) IDENTIFICATION.md / REPORT.md.

    Bootstrap: if REPORT_OPFIN.md is absent or lacks the markers, it is assembled ONCE from
    IDENTIFICATION.md (the only time that file is read); after that the report is self-contained.
    """
    head, tail = _build_head(), _build_tail()
    if REPORT_MD.exists():
        text = REPORT_MD.read_text(encoding="utf-8")
        if HEAD_BEG in text and HEAD_END in text and TAIL_BEG in text and TAIL_END in text:
            text = _replace_region(text, HEAD_BEG, HEAD_END, head)
            text = _replace_region(text, TAIL_BEG, TAIL_END, tail)
            REPORT_MD.write_text(text, encoding="utf-8")
            _sync_part2_template(text)          # keep the git-tracked recovery copy current
            log.info("updated REPORT_OPFIN.md head/tail in place (Part II preserved, self-contained)")
            return text
    # Bootstrap: rebuild Part II from the git-tracked recovery template (preferred — makes recovery
    # possible with no Drafts sources), falling back to a legacy IDENTIFICATION.md if it's still around.
    if PART2_TEMPLATE.exists() and PART2_TEMPLATE.read_text(encoding="utf-8").strip():
        part2, src = PART2_TEMPLATE.read_text(encoding="utf-8").strip(), PART2_TEMPLATE.name
    elif IDENT_MD.exists():
        part2, src = fold_identification(IDENT_MD, PART2_BANNER, keep_auto=True), IDENT_MD.name
    else:
        raise FileNotFoundError(
            f"Cannot bootstrap {REPORT_MD.name}: no OPFIN markers, no recovery template "
            f"{PART2_TEMPLATE.name}, and no legacy {IDENT_MD.name}. Restore one to seed Part II.")
    text = "\n\n".join([f"{HEAD_BEG}\n{head}\n{HEAD_END}", part2, f"{TAIL_BEG}\n{tail}\n{TAIL_END}"])
    REPORT_MD.write_text(text, encoding="utf-8")
    _sync_part2_template(text)
    log.warning("bootstrapped self-contained %s from %s — Part II lives inside the report and is "
                "mirrored in the Code repo (%s) for recovery.", REPORT_MD.name, src, PART2_TEMPLATE.name)
    return text


def _sync_part2_template(report_text: str) -> None:
    """Mirror the live report's Part II back into the git-tracked recovery template, so a deleted
    REPORT_OPFIN.md can always be rebuilt from the Code repo alone."""
    part2 = _extract_part2(report_text)
    if part2 and part2 != (PART2_TEMPLATE.read_text(encoding="utf-8").strip()
                           if PART2_TEMPLATE.exists() else None):
        PART2_TEMPLATE.write_text(part2 + "\n", encoding="utf-8")


def assemble_md() -> str:
    figs = {Path(r).name: (r, c, s) for (r, c, s) in FIG}

    def F(name):
        for k, v in figs.items():
            if k.startswith(name):
                return img(*v)
        return ""

    # NB: the merged-report front matter and the "# Part I" banner are added by
    # assemble_report_opfin(); this function emits only Part I's descriptive body (§1–§12).
    parts = []
    parts.append("## 1. Data sources & coverage\n")
    parts.append(stat_inventory())
    parts.append("\nAdditional sources: BCB **SCR.data** monthly credit registry (~50 GB, 2012→2026, "
                 "`shared/SCR/SCRData/`); **IBGE SIDRA** tables 7437 (household income/UF) and 6579 "
                 "(population/UF); Open Finance **report PDFs** (pre-2023 aggregates).\n")

    parts.append("## 2. National household debt burden (BCB, directly published)\n")
    parts.append("BCB publishes *comprometimento de renda* (debt-service-to-income) and *endividamento "
                 "das famílias* (debt-stock-to-income) only nationally, monthly since 2005 (SGS).\n")
    parts.append(stat_sgs_latest())
    parts.append(F("f1_"))

    parts.append("## 3. Constructed regional debt burden (this project)\n")
    parts.append("BCB does **not** publish these ratios by state. We construct UF-level analogues from "
                 "the SCR household (PF) portfolio and IBGE income/population. The **headline basis is "
                 "household *consumption* credit (PF ex-rural)**:\n\n"
                 "- **Endividamento** = PF (ex-rural) carteira ativa (year-end) ÷ (income/capita × population × 12).\n"
                 "- **Comprometimento (principal)** = PF (ex-rural) principal due ≤12m (SCR `a_vencer` ≤360d) ÷ aggregate income.\n"
                 "- **Comprometimento (total)** = above + interest (ex-rural carteira × stock-representative PF rate, SGS 20716).\n\n"
                 "**Construction fixes applied (2026-07).** *(1) Rural excluded from the headline.* SCR books "
                 "rural/agroindustrial credit to individual farmers as PF — up to **42% of the 'PF' book in MT** "
                 "and 15% nationally — which is farm *business* credit, not household debt. Excluding it drops "
                 "MT's endividamento from an implausible ~109% to ~64% and de-confounds the state ranking; the "
                 "all-PF **total** (which still matches BCB, see below) is reported alongside. *(2) Price basis "
                 "verified.* Both the SCR numerator and the IBGE 7437 income denominator are in current reais "
                 "(the income series tracks the price level 1:1), so no deflator adjustment is applied. *(3) "
                 "Interest.* Uses the balance-weighted PF stock rate (SGS 20716, ~36% a.a.); per-modality SGS "
                 "rates were tested and rejected — they are *new-operation* marginal rates (cartão rotativo ≈ "
                 "452% a.a.) inapplicable to outstanding stocks. *(4) Population* is IBGE 6579, with the 2022–23 "
                 "census gap filled log-linearly. *(5)* National validation below.\n\n"
                 "*Proxy caveats:* SCR provides stocks + remaining-maturity buckets, not realised cash flows; "
                 "and SCR's reporting threshold widened through ~2012–2016, so pre-2016 credit is undercounted "
                 "(`coverage_flag` marks these rows — prefer 2016→ for trends).\n")
    parts.append("**National aggregates — constructed (consumo & PF total) vs official:**\n")
    parts.append(stat_national_implied())
    parts.append(F("f2_"))
    parts.append(F("f3_"))
    parts.append("**Debt burden by state (latest year):**\n")
    parts.append(stat_burden_uf())
    parts.append(F("f4_"))

    parts.append("## 4. Credit composition & quality\n")
    parts.append("Household credit by modality (the UF panel is also broken down by modalidade in "
                 "`scr_carteira_by_uf_modalidade`).\n")
    parts.append(stat_modalidade())
    parts.append(F("f5_"))
    parts.append(F("f6_"))

    parts.append("## 5. Macro & credit-rate context\n")
    parts.append(F("f7_"))

    parts.append("## 6. Since 2020 — household debt distress and the Open Finance rollout\n")
    parts.append("This section draws the three threads together over the period the project is really "
                 "about. Brazil enters the 2020s with a pandemic shock, then a credit boom under a high "
                 "Selic; household indebtedness climbs from ~45% to ~52% of income (§2), while the Open "
                 "Finance ecosystem is built out from scratch — the four phases launch across 2021 and "
                 "usage compounds from there. The panels below place the debt evolution and the rollout "
                 "on the same 2020→ timeline.\n")
    parts.append("### 6.1 Household debt burden, with the rollout marked\n")
    parts.append(F("s1_"))
    parts.append("### 6.2 Extensive vs intensive margin — survey and administrative measures\n")
    parts.append("BCB's ratios (§2) are the *intensive* margin: how much of income goes to debt. The CNC's "
                 "**PEIC** survey adds the *extensive* margin — how many families are indebted or behind — "
                 "and **Serasa** counts consumers with negativated debts. These are the standard public "
                 "complements to the BCB series and move together but measure different things.\n")
    parts.append(stat_peic())
    parts.append(F("s3a_"))
    parts.append(F("s3b_"))
    parts.append("### 6.3 Who is squeezed — the distribution behind the average\n")
    parts.append("The national comprometimento is an average. BCB's **Financial Stability Report** (REF) "
                 "statistical annexes publish the *distribution*: comprometimento de renda **individual** by "
                 "income bracket and its interquartile range — the piece needed to say whom rising debt "
                 "service actually pressures.\n")
    parts.append(F("s4a_"))
    parts.append(F("s4b_"))
    parts.append("### 6.4 The Open Finance rollout, reconstructed back to 2021\n")
    parts.append("The citizen dashboard only starts in 2023. Splicing the official OFB report totals onto "
                 "the weekly series recovers the 2021–2022 'unleashing': API calls compound from 2.7 billion "
                 "(mid-2022) to over 100 billion (end-2024); active consents run from the phase-2 launch to "
                 "~60 million by end-2024.\n")
    parts.append(stat_prehistory())
    parts.append(F("s2_"))

    parts.append("## 7. Open Finance Brasil adoption\n")
    parts.append("The Open Finance citizen dashboard is the dataset that seeded this subproject "
                 "(full weekly history 2023→2026; pre-2023 only as report totals — see §7).\n")
    parts.append(F("f8_"))
    parts.append("**Per-institution open-data products scraped:**\n")
    parts.append(stat_products())

    parts.append("## 8. Pre-2023 Open Finance aggregates (report PDFs)\n")
    parts.append("Granular weekly metrics begin in 2023; pre-2023 exists only as period totals in "
                 "official report PDFs (API-call counting began 05/03/2022).\n")
    parts.append(stat_reports())

    parts.append("## 9. Competition & market structure (Open Finance)\n")
    parts.append("Using per-institution weekly call volumes for the **full participant roster** "
                 "(every institution, pulled individually — not a top-20 ranking), we measure how "
                 "concentrated Open Finance data-sharing is and how it evolves. **Headline: "
                 "transactional transmitter concentration has fallen (HHI and CR4 both declining) "
                 "— Open Finance is becoming *more* competitive.**\n")
    parts.append("**Concentration trend (first vs last observed week):**\n")
    parts.append(stat_conc_trend())
    parts.append(F("c1_"))
    parts.append(F("c2_"))
    parts.append("**Latest-week concentration by phase × role:**\n")
    parts.append(stat_conc_latest())
    parts.append("**Largest institutions — transactional, latest week:**\n")
    parts.append(stat_top_institutions())
    parts.append(F("c3_"))
    parts.append("**Fastest-growing transmitters (first → last observed week):**\n")
    parts.append(stat_growth())
    parts.append("**Which products drive volume:**\n")
    parts.append(F("c4_"))
    parts.append("\n*Coverage note: since the Phase-C rewrite (scrape_20) these are population "
                 "concentration measures over every participating institution, so `coverage_pct` in "
                 "competition_concentration sits at ~100 and serves only as a scrape-integrity check "
                 "against the national evolution panel. Earlier vintages computed HHI/CR among the "
                 "top ~20 ranked institutions; the levels are nonetheless close, because that ranked "
                 "set already accounted for ~100% of call volume — the additional institutions are "
                 "numerous but individually tiny. The full roster matters for the extensive margin "
                 "(participation, entry timing) rather than for the share-weighted indices.*\n")

    parts.append("## 10. Macroeconomic context — GDP, employment, inflation, public debt\n")
    parts.append("To place the credit/debt findings in their macro backdrop, we added the standard "
                 "Brazilian macro aggregates from official agencies. National series come from the **BCB "
                 "SGS** API (scrape_6); municipal/sub-national series from **IBGE SIDRA** (scrape_12) and "
                 "**RAIS/CAGED via Base dos Dados** (scrape_13). Inflation (IPCA/IGP-M) and household "
                 "debt-burden were already collected (§2); here we close the GDP, employment and "
                 "public-debt gaps.\n")
    parts.append("**Latest national readings:**\n")
    parts.append(stat_macro_national())
    parts.append("\n### 9.1 GDP & activity\n")
    parts.append(F("m1_"))
    parts.append("### 9.2 Labour market\n")
    parts.append("Formal employment has two complementary sources: **RAIS** (annual stock of formal "
                 "labour bonds, Ministry of Labour) and **CAGED** (monthly net hirings). The national "
                 "unemployment rate is PNAD Contínua (IBGE, via SGS).\n")
    parts.append(F("m2_"))
    parts.append(stat_employment())
    parts.append(F("m6_"))
    parts.append("### 9.3 Public-sector debt\n")
    parts.append(F("m3_"))

    parts.append("## 11. Geographical macro panel (MCA × year)\n")
    parts.append("The headline deliverable of this round: a **cross-city panel** that joins every macro "
                 "source onto the IBGE **Minimum Comparable Area** (MCA / Área Mínima Comparável) grid via "
                 "the `muni_mca_regions_2010_2024` crosswalk. MCAs are boundary-stable geographic units, so "
                 "the panel is comparable over time despite municipality splits. One row per (MCA, year).\n")
    parts.append("**Panel coverage:**\n")
    parts.append(stat_macro_panel_coverage())
    parts.append("\n### 10.1 Municipal GDP → MCA\n")
    parts.append("IBGE's *PIB dos Municípios* (table 5938) summed to MCA level; per-capita recomputed from "
                 "population backed out of the GDP table.\n")
    parts.append(F("m4_"))
    parts.append(stat_gdp_mca())
    parts.append("### 10.2 Formal employment → MCA\n")
    parts.append(F("m5_"))
    parts.append("### 10.3 Sub-national inflation (metro-region IPCA)\n")
    parts.append("IBGE only disaggregates the IPCA to ~16 metropolitan/capital areas — coarser than MCAs, "
                 "so this is kept as a companion series rather than merged into the panel.\n")
    parts.append(F("m7_"))
    parts.append(stat_ipca_metro())
    parts.append("### 10.4 What the panel enables\n")
    parts.append(F("m8_"))

    parts.append("## 12. Caveats\n")
    parts.append("- Constructed regional measures are **proxies** (stock/maturity-based), not exact "
                 "replicas of BCB's official service ratio; the PF-total variant tracks BCB's national level "
                 "closely, and the headline **consumo (ex-rural)** variant isolates household consumption debt.\n"
                 "- **Rural/agroindustrial PF credit** (individual farmers' business credit) is excluded from the "
                 "consumption headline; the SCR **reporting threshold widened 2012–2016**, so pre-2016 trends "
                 "understate credit (`coverage_flag`).\n"
                 "- IBGE population interpolated across the 2022–2023 Census gap; income is annual PNAD.\n"
                 "- SCR figures are revised retroactively by BCB; this report uses the current vintage.\n"
                 "- **Municipal GDP** (IBGE 5938) is published with a ~2-3 year lag, so GDP columns are "
                 "empty for the most recent years; national GDP growth (SGS) covers the tail.\n"
                 "- **CAGED** has a 2020 methodology break (old CAGED → Novo CAGED), flagged by `regime`; "
                 "RAIS and CAGED count only *formal* employment.\n"
                 "- **Metro-region IPCA** covers ~16 areas from 2020 only; it is a companion, not a full "
                 "MCA-level inflation series.\n"
                 "- **PEIC** (% de famílias) and BCB endividamento (debt÷income) are *different quantities* — "
                 "the extensive vs intensive margin — and must not be read off one axis; the report keeps "
                 "them on separate panels (§6.2).\n"
                 "- **Serasa** figures are hand-extracted from press releases (no official time series), so "
                 "the panel is sparse and each row carries its source URL for audit; PEIC carries the clean "
                 "monthly survey signal.\n"
                 "- **Pre-2023 Open Finance** numbers are period *totals* from report PDFs mapped to period-end "
                 "dates; the Wayback Machine yielded no usable dashboard captures (the old dashboard rendered "
                 "client-side), so the earliest hard point is mid-2022.\n"
                 "- **REF distributional** series are digitized from the statistical-annex chart sheets; "
                 "later editions revise history, so the newest edition's vintage is kept per indicator.\n")

    # (The DISCOVERY.md / DATA_SOURCES.md technical appendices are folded in once by
    # assemble_report_opfin(), after Part II, so they are not duplicated here.)
    # Join blocks with a blank line so every table/heading/paragraph is a separate
    # Markdown block. A single "\n" leaves a table's last row glued to a following
    # heading/bold line, which python-markdown's `tables` extension then swallows as
    # an extra table row (or misaligns columns). A blank line prevents that.
    return "\n\n".join(parts)


# MathJax v3 (CDN). Part II (folded IDENTIFICATION) carries LaTeX; the descriptive Part I and the
# technical appendices are full of "R$" currency and `$`-tokens in code, so we DELIBERATELY use
# \(…\)/\[…\] delimiters (not bare `$`) and skip pre/code — bare `$` is then never typeset as math.
MATHJAX = """
<script>
window.MathJax = {
  tex: {inlineMath: [['\\\\(','\\\\)']], displayMath: [['\\\\[','\\\\]']], processEscapes: true},
  svg: {fontCache: 'global'},
  options: {skipHtmlTags: ['script','noscript','style','textarea','pre','code']},
  startup: { pageReady: () => MathJax.startup.defaultPageReady().then(() => { window.__mjxDone = true; }) }
};
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
"""


def _prep_math(text: str):
    """Convert the folded IDENTIFICATION math ($…$ / $$…$$) to \\(…\\) / \\[…\\] and stash the spans
    as inert tokens so python-markdown won't mangle them (e.g. turn `a_b` into `a<em>b</em>`).
    Currency-safe: fenced code is skipped, and any inline $…$ whose content starts with a digit
    (e.g. "R$600; 2021 rounds R$150") is left as a literal, not treated as math. Display math is
    one-per-line in this document, so a line-based pass suffices."""
    store: list[str] = []

    def stash(s: str) -> str:
        store.append(s)
        return f"MJXSPAN{len(store) - 1}MJXEND"

    def inline(m):
        content = m.group(1)
        if re.match(r"^\s*\d", content):           # "$600 …" → currency, leave literal
            return m.group(0)
        return stash(r"\(" + content + r"\)")

    out, in_fence = [], False
    for line in text.split("\n"):
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        line = re.sub(r"\$\$(.+?)\$\$", lambda m: stash(r"\[" + m.group(1) + r"\]"), line)
        line = re.sub(r"(?<!\$)\$(?!\$)([^\$\n]+?)\$(?!\$)", inline, line)
        out.append(line)
    return "\n".join(out), store


def compile_pdf(md_text: str) -> bool:
    """Render the already-written REPORT_OPFIN.md text to PDF (MathJax for Part II)."""
    try:
        import markdown as mdlib
        protected, store = _prep_math(md_text)
        body = mdlib.markdown(protected, extensions=["tables", "fenced_code", "sane_lists"])
        for i, raw in enumerate(store):
            body = body.replace(f"MJXSPAN{i}MJXEND", raw)
        html = (f"<html><head><meta charset='utf-8'>{MATHJAX}<style>{CSS}</style></head>"
                f"<body>{body}</body></html>")
        html_path = DRAFTS / "_report.html"
        html_path.write_text(html, encoding="utf-8")
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            b = pw.chromium.launch(headless=True)
            page = b.new_context().new_page()
            page.goto(html_path.as_uri(), wait_until="networkidle")
            try:                                        # wait for MathJax typeset (Part II)
                page.wait_for_function("window.__mjxDone === true", timeout=30000)
            except Exception:
                log.warning("MathJax completion not signalled; printing anyway")
            page.pdf(path=str(REPORT_PDF), format="A4", print_background=True,
                     margin={"top": "16mm", "bottom": "16mm", "left": "14mm", "right": "14mm"})
            b.close()
        html_path.unlink(missing_ok=True)
        log.info("wrote %s", REPORT_PDF)
        return True
    except Exception as exc:
        log.error("PDF compile failed: %s", exc)
        return False


def main() -> None:
    _setup_logging()
    log.info("generating figures ...")
    build()
    log.info("writing single self-contained report (updates generated regions in place) ...")
    md_text = write_or_update_report()
    ok = compile_pdf(md_text)
    log.info("Done. figures=%d, pdf=%s -> %s", len(FIG), ok, REPORT_PDF.name)


if __name__ == "__main__":
    main()
