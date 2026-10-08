"""panel_5_of_prehistory.py — splice pre-2023 Open Finance adoption metrics into one panel.

Author: Pedro Feijo de Moraes

The dashboard's weekly series start 2023-01-06 (consents) / 2023-11-17 (API calls), but the
phases launched Feb–Dec 2021. This assembles every dated pre-dashboard reading into a single
tidy panel, so the "unleashing" period can be plotted alongside the weekly series:

  * report PDFs   (scrape_10 -> of_reports_metrics.csv): period totals; the period label is
                   mapped to its end date and, per (date, metric), the LARGEST candidate
                   number is kept — the regexes also catch component figures (e.g. "1,87 bi
                   em Contas/Cartões" inside a "2,7 bi total" report), and the headline is
                   the cumulative maximum by construction.
  * Wayback       (scrape_14 -> of_wayback_metrics.csv): dated captures, same max rule.
  * dashboard     (scrape_3 -> consents_active_panel.csv): the first weekly observation is
                   added as the splice anchor (the full weekly series stays in its panel).

Also seeds processed/of_timeline.csv (curated regulatory/rollout milestones used as event
markers in the report figures) if — and only if — the file does not exist yet: the CSV
lives with the data and may be hand-extended; a re-run never overwrites it.

Output:
    processed/of_prehistory_panel.csv
        (date, metric, value, value_text, source, source_detail, n_candidates)

Usage (from Open-Finance/Code/Open_Fin/, after scrape_10 / scrape_14 / scrape_3):
    python Open_Finance_Debt/panel_5_of_prehistory.py
"""
from __future__ import annotations

import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv
    ensure_project_venv(__file__, quiet=True)
except Exception:
    pass
from utils import paths  # noqa: E402

import pandas as pd  # noqa: E402

MAG = {"bilh": 1e9, "milh": 1e6, "mil": 1e3}
PERIOD_END = {
    "2022-H1": "2022-06-30", "2022-Q3": "2022-09-30", "2022-Q4": "2022-12-31",
    "2022": "2022-12-31", "2023": "2023-12-31", "2024": "2024-12-31",
}
# metrics harmonized across sources; instituicoes counts are point-in-time, others cumulative
METRICS = {"chamadas_apis", "consentimentos", "instituicoes", "clientes"}
# Plausibility floors/ranges — the PDF regexes also catch component figures (e.g. "1,87 bi
# em Contas/Cartões" inside a total, or "23 instituições" of some category); these bounds
# drop out-of-range noise before the per-(date,metric) max rule. Institution counts are
# point-in-time in the low hundreds→~1000; the others are cumulative and large.
PLAUSIBLE = {
    "chamadas_apis": (1e8, 1e12),      # ≥100 mi calls
    "consentimentos": (1e6, 5e8),      # ≥1 mi consents
    "clientes": (1e6, 3e8),            # ≥1 mi unique clients (the ~40 mi headline)
    "instituicoes": (500, 1500),       # participant count band
}

# Seed for processed/of_timeline.csv — written only when the file is absent (it is data,
# hand-extendable; see module docstring).
TIMELINE_SEED = [
    ("2020-04-09", "Auxilio Emergencial - inicio dos pagamentos", "debt-policy",
     "Transferencias emergenciais COVID-19 elevam renda disponivel das familias em 2020-21", "gov.br"),
    ("2020-05-04", "Resolucao Conjunta CMN/BCB n 1/2020", "regulation",
     "Institui o Open Banking no Brasil: escopo, participantes obrigatorios e cronograma",
     "bcb.gov.br (Resolucao Conjunta 1/2020)"),
    ("2021-02-01", "Fase 1 - dados abertos das instituicoes", "phase",
     "Canais e caracteristicas de produtos/servicos tornam-se publicos via APIs", "Febraban; BCB"),
    ("2021-08-13", "Fase 2 - compartilhamento de dados de clientes", "phase",
     "Clientes passam a consentir o compartilhamento de dados entre participantes", "Agencia Brasil; BCB"),
    ("2021-10-29", "Fase 3 - iniciacao de pagamentos (ITP)", "phase",
     "Iniciador de Transacao de Pagamento (Pix via Open Banking)", "Agencia Brasil; BCB"),
    ("2021-12-15", "Fase 4 - dados ampliados (Open Finance)", "phase",
     "Extensao a investimentos, seguros, previdencia e cambio", "InfoMoney; BCB"),
    ("2022-03-05", "Inicio da contagem de chamadas de APIs", "metric",
     "Inicio da contabilizacao do total acumulado de chamadas", "Relatorio Semestral OFB ago/2022"),
    ("2022-03-24", "Rebranding Open Banking -> Open Finance", "regulation",
     "Resolucao Conjunta n 4/2022 altera a denominacao para Open Finance", "bcb.gov.br"),
    ("2023-01-06", "Inicio da serie semanal de consentimentos (dashboard)", "metric",
     "Primeira semana coberta pelo dashboard cidadao; artefato de dados", "dashboard.openfinancebrasil.org.br"),
    ("2023-07-17", "Desenrola Brasil - inicio", "debt-policy",
     "Programa federal de renegociacao de dividas de pessoas fisicas", "gov.br"),
    ("2023-11-17", "Inicio da serie semanal de chamadas de APIs por fase (dashboard)", "metric",
     "Primeira semana coberta por api_requests_evolution_panel; artefato de dados",
     "dashboard.openfinancebrasil.org.br"),
    ("2024-12-01", "Criacao da Associacao Open Finance (AOF)", "governance",
     "Estrutura definitiva de governanca (dezembro/2024; Resolucao BCB n 400/2024)", "Relatorio Anual OFB 2024"),
    ("2025-06-16", "Pix Automatico", "infrastructure",
     "Lancamento nacional do Pix Automatico; impulso a iniciacao de pagamentos", "bcb.gov.br"),
]

log = logging.getLogger("of_prehistory")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "of_prehistory.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def parse_value_text(text: str) -> float | None:
    """'2,7 bilhões de chamadas' -> 2.7e9; '994 instituições participantes' -> 994."""
    m = re.match(r"\s*([\d][\d.,]*)\s*(bilh\w+|milh\w+|mil\b)?", text, re.I)
    if not m:
        return None
    t = m.group(1).replace(".", "").replace(",", ".")
    try:
        v = float(t)
    except ValueError:
        return None
    if m.group(2):
        for k, mult in MAG.items():
            if m.group(2).lower().startswith(k):
                return v * mult
    return v


def seed_timeline() -> None:
    p = paths.PROCESSED / "of_timeline.csv"
    if p.exists():
        return
    pd.DataFrame(TIMELINE_SEED, columns=["date", "event", "category", "detail", "source"]) \
        .to_csv(p, index=False, encoding="utf-8")
    log.info("seeded %s (was missing)", p.name)


def _plausible(df: pd.DataFrame) -> pd.DataFrame:
    keep = df.apply(lambda r: PLAUSIBLE.get(r["metric"], (0, 1e18))[0] <= r["value"]
                    <= PLAUSIBLE.get(r["metric"], (0, 1e18))[1], axis=1)
    return df[keep]


def from_reports() -> pd.DataFrame:
    p = paths.PROCESSED / "of_reports_metrics.csv"
    if not p.exists():
        log.warning("of_reports_metrics.csv missing — run scrape_10 first")
        return pd.DataFrame()
    rep = pd.read_csv(p)
    rep = rep[rep["metric"].isin(METRICS)].copy()
    rep["value"] = rep["value_text"].map(parse_value_text)
    rep["date"] = rep["period"].map(PERIOD_END)
    rep = rep.dropna(subset=["value", "date"])
    rep = _plausible(rep)
    if rep.empty:
        return pd.DataFrame()
    idx = rep.groupby(["date", "metric"])["value"].idxmax()
    out = rep.loc[idx, ["date", "metric", "value", "value_text"]].copy()
    out["n_candidates"] = rep.groupby(["date", "metric"])["value"].size().values
    out["source"] = "report"
    out["source_detail"] = rep.loc[idx, "report"].values
    return out


def from_wayback() -> pd.DataFrame:
    p = paths.PROCESSED / "of_wayback_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    wb = pd.read_csv(p)
    if wb.empty:
        return pd.DataFrame()
    wb = wb[wb["metric"].isin(METRICS)].dropna(subset=["value"]).copy()
    wb = _plausible(wb)
    if wb.empty:
        return pd.DataFrame()
    idx = wb.groupby(["capture_date", "metric"])["value"].idxmax()
    out = wb.loc[idx, ["capture_date", "metric", "value", "value_text", "url"]].rename(
        columns={"capture_date": "date", "url": "source_detail"})
    out["n_candidates"] = wb.groupby(["capture_date", "metric"])["value"].size().values
    out["source"] = "wayback"
    return out


def dashboard_anchor() -> pd.DataFrame:
    p = paths.PROCESSED / "consents_active_panel.csv"
    if not p.exists():
        return pd.DataFrame()
    con = pd.read_csv(p, parse_dates=["date"])
    con = con[con["role"] == "client"].sort_values("date")
    if con.empty:
        return pd.DataFrame()
    first = con.iloc[0]
    return pd.DataFrame([{
        "date": first["date"].date().isoformat(), "metric": "consentimentos",
        "value": float(first["value"]), "value_text": f"{first['value']:,.0f} (weekly series start)",
        "n_candidates": 1, "source": "dashboard",
        "source_detail": "consents_active_panel (scrape_3), role=client",
    }])


def main() -> None:
    _setup_logging()
    seed_timeline()
    parts = [d for d in (from_reports(), from_wayback(), dashboard_anchor()) if not d.empty]
    if not parts:
        log.error("no inputs available (run scrape_10 / scrape_14 / scrape_3 first).")
        raise SystemExit(2)
    panel = pd.concat(parts, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["metric", "date", "source"]).reset_index(drop=True)
    panel = panel[["date", "metric", "value", "value_text", "source", "source_detail", "n_candidates"]]
    out = paths.PROCESSED / "of_prehistory_panel.csv"
    panel.to_csv(out, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows, %s..%s, metrics=%s)", out.name, len(panel),
             panel["date"].min().date(), panel["date"].max().date(),
             sorted(panel["metric"].unique()))
    log.info("Done.")


if __name__ == "__main__":
    main()
