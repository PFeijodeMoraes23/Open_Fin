"""scrape_13_employment.py — municipal formal-employment panels (RAIS + CAGED).

Author: Pedro Feijo de Moraes

Pulls municipality-level formal employment from the public **Base dos Dados** mirror of the
Brazilian Ministry of Labour microdata, via Google BigQuery. Two complementary sources:

  * RAIS  (Relação Anual de Informações Sociais) — annual STOCK of formal jobs on 31 Dec,
    plus wage level, by municipality. Table `basedosdados.br_me_rais.microdados_vinculos`.
        -> processed/employment_rais_muni.csv   (id_municipio × year)

  * CAGED (Cadastro Geral de Empregados e Desempregados) — monthly FLOW (net formal hirings)
    by municipality. Novo CAGED `basedosdados.br_me_caged.microdados_movimentacao`
    (2020→) and, optionally, the old CAGED `basedosdados.br_me_caged.microdados_antigos`
    (2007-2019 — different methodology, flagged `regime`). Table names verified against
    `br_me_caged.INFORMATION_SCHEMA.TABLES` (2026-07).
        -> processed/employment_caged_muni.csv  (id_municipio × ano × mes)

Auth: these are PUBLIC tables in the `basedosdados` GCP project, billable to any GCP project.
We reuse the service-account key the RAIS scripts already use
(`shared/RAIS/RAIS Publica/rais-publica-*.json`, project `rais-publica-460719`). A
`--max-gb` cap on bytes billed guards against a runaway scan. If BigQuery/credentials are
unavailable the script logs a clear error and exits non-zero WITHOUT writing partial output;
downstream steps (panel_4, make_report) skip the missing panels gracefully.

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_13_employment.py                 # RAIS + Novo CAGED
    python Open_Finance_Debt/scrape_13_employment.py --include-old-caged
    python Open_Finance_Debt/scrape_13_employment.py --source rais --rais-start 2010 --rais-end 2023
    python Open_Finance_Debt/scrape_13_employment.py --max-gb 400
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    # BigQuery lives in the system Python, not the Egan .venv — relaunch there if needed.
    ensure_module("google.cloud.bigquery", __file__)
except Exception:
    pass
from utils import paths  # noqa: E402

import pandas as pd  # noqa: E402

BILLING_PROJECT = os.environ.get("BQ_BILLING_PROJECT", "rais-publica-460719")
RAIS_TABLE = "basedosdados.br_me_rais.microdados_vinculos"
CAGED_NOVO = "basedosdados.br_me_caged.microdados_movimentacao"       # Novo CAGED, 2020→
CAGED_OLD = "basedosdados.br_me_caged.microdados_antigos"            # old CAGED, 2007-2019

log = logging.getLogger("employment")


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "employment.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _find_credentials() -> str | None:
    """Locate the RAIS service-account key the other RAIS scripts use."""
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        return os.environ["GOOGLE_APPLICATION_CREDENTIALS"]
    try:
        import of_paths
        base = Path(str(of_paths.OPEN_FINANCE)) / "shared" / "RAIS" / "RAIS Publica"
    except Exception:
        base = paths.OPEN_FINANCE / "shared" / "RAIS" / "RAIS Publica"
    hits = sorted(glob.glob(str(base / "rais-publica-*.json")))
    return hits[0] if hits else None


def _client(max_gb: float):
    """Build a BigQuery client + a job config with a bytes-billed cap. Raises on failure."""
    from google.cloud import bigquery  # noqa: F401
    cred = _find_credentials()
    if cred and os.path.exists(cred):
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = cred
        log.info("using credentials: %s", cred)
    else:
        log.warning("no rais-publica-*.json key found; relying on ambient ADC")
    client = bigquery.Client(project=BILLING_PROJECT)
    job_config = bigquery.QueryJobConfig(maximum_bytes_billed=int(max_gb * (1 << 30)))
    return client, job_config


def _run(client, job_config, sql: str) -> pd.DataFrame:
    """Run a query and materialize rows without depending on db-dtypes/pyarrow.

    Result sets here are small aggregates (municipality×year / ×month), so building the
    DataFrame from row dicts is cheap and avoids the db_dtypes requirement of to_dataframe().
    """
    log.info("BigQuery: %s", " ".join(sql.split())[:160])
    job = client.query(sql, job_config=job_config)
    rows = [dict(r) for r in job.result()]
    gb = (job.total_bytes_processed or 0) / (1 << 30)
    log.info("  scanned ~%.1f GB, %d rows", gb, len(rows))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# RAIS — annual stock by municipality
# --------------------------------------------------------------------------- #
def pull_rais(client, job_config, y0: int, y1: int) -> pd.DataFrame:
    sql = f"""
    SELECT
      ano,
      id_municipio,
      COUNTIF(vinculo_ativo_3112 = '1')                                             AS vinculos_ativos,
      COUNT(*)                                                                       AS vinculos_total,
      AVG(SAFE_CAST(valor_remuneracao_media AS FLOAT64))                            AS remuneracao_media,
      SUM(IF(vinculo_ativo_3112 = '1', SAFE_CAST(valor_remuneracao_media AS FLOAT64), 0)) AS massa_salarial_ativos
    FROM `{RAIS_TABLE}`
    WHERE ano BETWEEN {y0} AND {y1}
    GROUP BY ano, id_municipio
    """
    df = _run(client, job_config, sql)
    df["municipality_code"] = pd.to_numeric(df["id_municipio"], errors="coerce").astype("Int64")
    df["year"] = pd.to_numeric(df["ano"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["municipality_code", "year"])
    df = df[["municipality_code", "year", "vinculos_ativos", "vinculos_total",
             "remuneracao_media", "massa_salarial_ativos"]]
    return df.sort_values(["municipality_code", "year"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# CAGED — monthly net flow by municipality
# --------------------------------------------------------------------------- #
def pull_caged(client, job_config, table: str, regime: str) -> pd.DataFrame:
    sql = f"""
    SELECT
      ano, mes, id_municipio,
      SUM(SAFE_CAST(saldo_movimentacao AS INT64)) AS saldo,
      COUNT(*)                                    AS movimentacoes
    FROM `{table}`
    GROUP BY ano, mes, id_municipio
    """
    df = _run(client, job_config, sql)
    df["municipality_code"] = pd.to_numeric(df["id_municipio"], errors="coerce").astype("Int64")
    df["year"] = pd.to_numeric(df["ano"], errors="coerce").astype("Int64")
    df["month"] = pd.to_numeric(df["mes"], errors="coerce").astype("Int64")
    df["regime"] = regime
    df = df.dropna(subset=["municipality_code", "year", "month"])
    return df[["municipality_code", "year", "month", "regime", "saldo", "movimentacoes"]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Municipal RAIS + CAGED employment via BigQuery.")
    ap.add_argument("--source", choices=["both", "rais", "caged"], default="both")
    ap.add_argument("--rais-start", type=int, default=2010)
    ap.add_argument("--rais-end", type=int, default=2024)     # RAIS ~1.5yr lag; 2024 final as of 2026
    ap.add_argument("--include-old-caged", action="store_true", help="also pull 2007-2019 old CAGED")
    ap.add_argument("--max-gb", type=float, default=500.0, help="cap on BigQuery bytes billed (GB)")
    args = ap.parse_args()

    _setup_logging()
    try:
        client, job_config = _client(args.max_gb)
    except Exception as exc:
        log.error("BigQuery unavailable (%s). Install google-cloud-bigquery + provide a service "
                  "account key at shared/RAIS/RAIS Publica/rais-publica-*.json, or set "
                  "GOOGLE_APPLICATION_CREDENTIALS. No output written.", exc)
        raise SystemExit(2)

    wrote = 0
    if args.source in ("both", "rais"):
        try:
            rais = pull_rais(client, job_config, args.rais_start, args.rais_end)
            rais.to_csv(paths.PROCESSED / "employment_rais_muni.csv", index=False, encoding="utf-8")
            try:
                rais.to_parquet(paths.PROCESSED / "employment_rais_muni.parquet", index=False)
            except Exception:
                pass
            log.info("wrote employment_rais_muni (%d rows, %d municipalities, %d-%d)",
                     len(rais), rais["municipality_code"].nunique(),
                     int(rais["year"].min()), int(rais["year"].max()))
            wrote += 1
        except Exception as exc:
            log.error("RAIS pull failed: %s", exc)

    if args.source in ("both", "caged"):
        try:
            frames = [pull_caged(client, job_config, CAGED_NOVO, "novo")]
            if args.include_old_caged:
                try:
                    frames.append(pull_caged(client, job_config, CAGED_OLD, "antigo"))
                except Exception as exc:
                    log.warning("old CAGED pull failed (%s) — keeping Novo CAGED only", exc)
            caged = pd.concat(frames, ignore_index=True).sort_values(
                ["municipality_code", "year", "month"]).reset_index(drop=True)
            caged.to_csv(paths.PROCESSED / "employment_caged_muni.csv", index=False, encoding="utf-8")
            try:
                caged.to_parquet(paths.PROCESSED / "employment_caged_muni.parquet", index=False)
            except Exception:
                pass
            log.info("wrote employment_caged_muni (%d rows, %d-%d, regimes=%s)",
                     len(caged), int(caged["year"].min()), int(caged["year"].max()),
                     sorted(caged["regime"].unique()))
            wrote += 1
        except Exception as exc:
            log.error("CAGED pull failed: %s", exc)

    if wrote == 0:
        log.error("No employment panels written.")
        raise SystemExit(2)
    log.info("Done (%d panel(s) written).", wrote)


if __name__ == "__main__":
    main()
