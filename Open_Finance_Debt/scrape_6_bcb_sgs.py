"""scrape_6_bcb_sgs.py — BCB SGS (Sistema Gerenciador de Séries Temporais) macro series.

Author: Pedro Feijo de Moraes

Pulls Banco Central do Brasil macro/credit time series from the public SGS JSON API
(no auth). Underpins rate/spread/credit analysis for the debt project.

    GET https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json
        &dataInicial=DD/MM/YYYY&dataFinal=DD/MM/YYYY
    -> [{"data":"DD/MM/YYYY","valor":"<number>"}]

The API caps long daily series per request, so each series is fetched in <=9-year
windows and merged. Series that 404 / return nothing are logged and skipped, so the
SERIES dict below can be edited freely.

Outputs:
    raw/BCB_SGS/sgs_<code>.json
    processed/bcb_sgs_panel.csv/.parquet     (series_code, series_name, date, value)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_6_bcb_sgs.py
    python Open_Finance_Debt/scrape_6_bcb_sgs.py --start 2010-01-01
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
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

import requests  # noqa: E402
import pandas as pd  # noqa: E402
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type  # noqa: E402

API = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"

# Curated series for a deposits / credit / rates project. Codes that fail are skipped
# (the run logs which survived). Edit freely.
SERIES = {
    432:   "Meta Selic definida pelo Copom (% a.a.)",
    1178:  "Taxa Selic anualizada base 252 (% a.a.)",
    11:    "Taxa Selic (% a.d.)",
    12:    "Taxa CDI (% a.d.)",
    4389:  "Taxa CDI anualizada base 252 (% a.a.)",
    433:   "IPCA - variacao mensal (%)",
    13522: "IPCA acumulado 12 meses (%)",
    189:   "IGP-M - variacao mensal (%)",
    # Credit aggregates (Estatisticas monetarias e de credito)
    # NOTE 2026-07: codes verified against dadosabertos.bcb.gov.br + value probes; the
    # original dict mislabeled 20541/20542 (PJ/PF swap-ish), 20749 (veiculos rate, not
    # inadimplencia), 20783/20786 (both are SPREADS, not the avg rate = 20714) and
    # 21082 (inadimplencia total, not concessoes = 20631).
    20539: "Saldo da carteira de credito - Total (R$ milhoes)",
    20541: "Saldo da carteira de credito - Pessoas fisicas - Total (R$ milhoes)",
    20540: "Saldo da carteira de credito - Pessoas juridicas - Total (R$ milhoes)",
    20542: "Saldo da carteira de credito com recursos livres - Total (R$ milhoes)",
    21082: "Inadimplencia da carteira de credito - Total (%)",
    21083: "Inadimplencia da carteira de credito - Pessoas juridicas - Total (%)",
    21084: "Inadimplencia da carteira de credito - Pessoas fisicas - Total (%)",
    20714: "Taxa media de juros das operacoes de credito - Total (% a.a.)",
    20716: "Taxa media de juros das operacoes de credito - Pessoas fisicas - Total (% a.a.)",
    20715: "Taxa media de juros das operacoes de credito - Pessoas juridicas - Total (% a.a.)",
    20783: "Spread medio das operacoes de credito - Total (p.p.)",
    20786: "Spread medio das operacoes de credito com recursos livres - Total (p.p.)",
    20631: "Concessoes de credito - Total (R$ milhoes)",
    20633: "Concessoes de credito - Pessoas fisicas - Total (R$ milhoes)",
    13667: "Inadimplencia - instituicoes publicas (%)",
    13685: "Inadimplencia - instituicoes privadas (%)",
    # --- Household cost of debt: modality-level rates, recursos livres PF (% a.a.) ---
    20740: "Taxa media de juros livres PF - Total (% a.a.)",
    20741: "Taxa media de juros livres PF - Cheque especial (% a.a.)",
    20742: "Taxa media de juros livres PF - Credito pessoal nao consignado (% a.a.)",
    20747: "Taxa media de juros livres PF - Credito pessoal consignado total (% a.a.)",
    20749: "Taxa media de juros livres PF - Aquisicao de veiculos (% a.a.)",
    22022: "Taxa media de juros livres PF - Cartao de credito rotativo (% a.a.)",
    22023: "Taxa media de juros livres PF - Cartao de credito parcelado (% a.a.)",
    # --- Household credit quality: modality-level inadimplencia, recursos livres PF (%) ---
    21112: "Inadimplencia livres PF - Total (%)",
    21113: "Inadimplencia livres PF - Cheque especial (%)",
    21114: "Inadimplencia livres PF - Credito pessoal nao consignado (%)",
    21119: "Inadimplencia livres PF - Credito pessoal consignado total (%)",
    21121: "Inadimplencia livres PF - Aquisicao de veiculos (%)",
    21127: "Inadimplencia livres PF - Cartao de credito rotativo (%)",
    21129: "Inadimplencia livres PF - Cartao de credito total (%)",
    # --- Household debt burden: comprometimento de renda (monthly, from Mar 2005) ---
    29034: "Comprometimento de renda - servico da divida, c/ ajuste sazonal (inclui habitacional) (%)",
    29035: "Comprometimento de renda - servico da divida exceto habitacional, c/ ajuste sazonal (%)",
    29033: "Comprometimento de renda - juros, c/ ajuste sazonal (%)",
    29036: "Comprometimento de renda - amortizacao, c/ ajuste sazonal (%)",
    29265: "Comprometimento de renda - servico da divida, s/ ajuste sazonal (inclui habitacional) (%)",
    29266: "Comprometimento de renda - servico da divida exceto habitacional, s/ ajuste sazonal (%)",
    29264: "Comprometimento de renda - juros, s/ ajuste sazonal (%)",
    # --- Household indebtedness: endividamento das familias (monthly, from Jan 2005) ---
    29037: "Endividamento das familias com SFN, inclui habitacional (%)",
    29038: "Endividamento das familias com SFN, exclui habitacional (%)",
    # --- GDP / real activity (macro controls) ---
    4380:  "PIB mensal - valores correntes (R$ milhoes)",
    22109: "PIB acumulado 12 meses - valores correntes (R$ milhoes)",
    22099: "PIB trimestral dessazonalizado - indice encadeado (media 1995=100)",
    7326:  "PIB - variacao real anual (% a.a.)",
    24363: "IBC-Br - indice de atividade economica dessazonalizado (2002=100)",
    24364: "IBC-Br - indice de atividade economica, s/ ajuste sazonal (2002=100)",
    # --- Labour market: PNAD Continua (mensal, a partir de 2012) ---
    24369: "Taxa de desocupacao - PNAD Continua (%)",
    28763: "Populacao desocupada - PNAD Continua (mil pessoas)",
    28764: "Populacao ocupada - PNAD Continua (mil pessoas)",
    24382: "Rendimento medio real habitual - PNAD Continua (R$)",
    # --- Public-sector debt (macro controls) ---
    13762: "Divida bruta do governo geral - % do PIB",
    4536:  "Divida liquida do setor publico (total) - % do PIB",
    4513:  "Divida liquida do setor publico (total) - R$ milhoes",
    4467:  "Resultado primario do setor publico consolidado - % do PIB (fluxo 12m)",
}

log = logging.getLogger("sgs")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "sgs.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


@retry(stop=stop_after_attempt(4),
       wait=wait_exponential(multiplier=1, min=2, max=20),
       retry=retry_if_exception_type((requests.RequestException, ValueError)))
def _get(code: int, d0: dt.date, d1: dt.date) -> list[dict]:
    r = requests.get(API.format(code=code),
                     params={"formato": "json",
                             "dataInicial": d0.strftime("%d/%m/%Y"),
                             "dataFinal": d1.strftime("%d/%m/%Y")},
                     headers={"accept": "application/json"}, timeout=60)
    if r.status_code in (404, 406):
        return []                                  # 404 = no series; 406 = window too large
    r.raise_for_status()
    try:
        j = r.json()
    except Exception as exc:                        # transient non-JSON (XML/HTML) -> retry
        raise ValueError(f"non-JSON SGS response for series {code}") from exc
    return j if isinstance(j, list) else []         # JSON error objects -> empty


def fetch_series(code: int, start: dt.date, end: dt.date) -> list[dict]:
    """Fetch one series across <=8-year windows (SGS caps daily series at 10y/request)."""
    rows, win_start = [], start
    while win_start <= end:
        win_end = min(end, dt.date(win_start.year + 8, win_start.month, win_start.day))
        try:
            rows.extend(_get(code, win_start, win_end))
        except Exception as exc:
            log.warning("  series %d window %s..%s failed: %s", code, win_start, win_end, exc)
        win_start = win_end + dt.timedelta(days=1)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Pull BCB SGS macro/credit time series.")
    ap.add_argument("--start", default="2000-01-01", help="earliest date (YYYY-MM-DD); series return from their own start.")
    args = ap.parse_args()

    _setup_logging()
    start = dt.date.fromisoformat(args.start)
    end = dt.date.today()
    raw_dir = paths.RAW / "BCB_SGS"
    raw_dir.mkdir(parents=True, exist_ok=True)
    log.info("SGS pull: %d series, %s .. %s", len(SERIES), start, end)

    panel = []
    for code, name in SERIES.items():
        data = fetch_series(code, start, end)
        if not data:
            log.warning("[%d] %s -> no data (skipped)", code, name)
            continue
        (raw_dir / f"sgs_{code}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        for d in data:
            try:
                date = dt.datetime.strptime(d["data"], "%d/%m/%Y").date()
                val = float(str(d["valor"]).replace(",", "."))
            except Exception:
                continue
            panel.append({"series_code": code, "series_name": name, "date": date, "value": val})
        log.info("[%d] %s -> %d obs", code, name, len(data))

    df = pd.DataFrame(panel)
    if df.empty:
        log.error("No SGS data pulled.")
        raise SystemExit(2)
    df = df.sort_values(["series_code", "date"]).reset_index(drop=True)
    df.to_csv(paths.PROCESSED / "bcb_sgs_panel.csv", index=False, encoding="utf-8")
    try:
        df.to_parquet(paths.PROCESSED / "bcb_sgs_panel.parquet", index=False)
    except Exception as exc:
        log.warning("parquet write failed: %s", exc)
    log.info("wrote bcb_sgs_panel (%d rows, %d series)", len(df), df["series_code"].nunique())
    log.info("Done.")


if __name__ == "__main__":
    main()
