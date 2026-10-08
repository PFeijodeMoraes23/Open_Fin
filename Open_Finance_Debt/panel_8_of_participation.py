"""panel_8_of_participation.py — institution-level Open Finance data-sharing participation.

Author: Pedro Feijo de Moraes

Builds the crosswalk that links Open Finance participation to institution attributes, so the
institution-level DiD (IDENTIFICATION.md §5 P1a) and the Bartik exposure (P1b) have a treatment
key. One row per participating organisation:

  - OF **data-sharing intensity** from competition_org_shares (transactional-data phase): first/last
    week seen, mean/peak share and rank, for role=server (data transmitters) and role=client.
  - **CNPJ crosswalk**: organisation → of_products_index CNPJ (normalized-name match) → 8-digit root →
    IF.Data registry via CnpjInstituicaoLider; normalized-name match to IF.Data as fallback.
  - **Prudential segment** (Sr = S1..S5) and HQ Uf/Municipio from the IF.Data List; the
    **mandatory_s1s2** flag (S1/S2 = compulsory OF participants under Res. Conjunta 1/2020).
  - Cross-checked against shared/PIX/pix_mandatory_institutions.csv (CNPJ + PIX mandatory date).

CAVEAT: the weekly series only starts 2023-01, so `of_first_week` is a right-censored
onboarding proxy (true Fase-2 onboarding was 2021). The cleaner cross-sectional treatment is the
segment / mandatory flag. Name matching is fuzzy; `matched_via` and coverage are logged for audit.
Since Phase C (2026-08) the upstream panel is the FULL institution roster, so `of_first_week` is a
genuine first-activity week and `of_weeks_seen` a genuine presence count — previously both were
contaminated by top-20 entry/exit (an org "appeared" only when it broke into the ranking).

Inputs:  processed/competition_org_shares.csv, processed/of_products_index.csv,
         shared/IF_DATA/List/IF_DATA_List_*.csv, shared/PIX/pix_mandatory_institutions.csv
Output:  processed/of_participation_institution.csv

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/panel_8_of_participation.py
"""
from __future__ import annotations

import logging
import re
import sys
import unicodedata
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

PROC = paths.PROCESSED
IFLIST = paths.OPEN_FINANCE / "shared" / "IF_DATA" / "List"
PIX_MAND = paths.OPEN_FINANCE / "shared" / "PIX" / "pix_mandatory_institutions.csv"
log = logging.getLogger("of_participation")

_STOP = re.compile(r"\b(S\.?A\.?|S/?A|LTDA|BANCO|BCO|CIA|SCD|CFI|DTVM|CTVM|IP|INSTITUICAO DE PAGAMENTO"
                   r"|SOCIEDADE|CREDITO|FINANCIAMENTO|INVESTIMENTO|MULTIPLO|COMERCIAL|DO BRASIL SA)\b")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    s = _STOP.sub(" ", s)
    return re.sub(r"[^A-Z0-9]+", " ", s).strip()


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "of_participation.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def _read(path: Path, **kw):
    try:
        return pd.read_csv(path, encoding="utf-8", **kw)
    except (UnicodeDecodeError, FileNotFoundError) as e:
        if isinstance(e, FileNotFoundError):
            log.warning("missing %s", path); return None
        return pd.read_csv(path, encoding="latin-1", **kw)


def ifdata_registry() -> pd.DataFrame:
    """Latest IF.Data List row per institution: name, segment (Sr), HQ, CNPJ-root of leader."""
    files = sorted(IFLIST.glob("IF_DATA_List_*.csv"))
    if not files:
        log.warning("no IF.Data List files at %s", IFLIST); return pd.DataFrame()
    frames = []
    for f in files:
        d = _read(f)
        if d is not None:
            frames.append(d)
    reg = pd.concat(frames, ignore_index=True)
    reg["Data"] = pd.to_numeric(reg["Data"], errors="coerce")
    reg = reg.dropna(subset=["CodInst"]).sort_values("Data").drop_duplicates("CodInst", keep="last")
    reg["segment"] = reg.get("Sr").astype(str).str.strip().where(reg.get("Sr").notna(), reg.get("SegmentoTb"))
    reg["cnpj_root"] = (reg["CnpjInstituicaoLider"].astype(str).str.replace(r"\D", "", regex=True)
                        .str.zfill(8).str[-8:])
    reg["norm_name"] = reg["NomeInstituicao"].map(norm)
    return reg[["CodInst", "NomeInstituicao", "norm_name", "segment", "Uf", "Municipio",
                "cnpj_root", "CodConglomeradoPrudencial"]].rename(
        columns={"Uf": "hq_uf", "Municipio": "hq_municipio",
                 "CodConglomeradoPrudencial": "conglomerado_prud"})


def of_intensity() -> pd.DataFrame:
    """Per-organisation OF data-sharing intensity from the transactional-data ranking."""
    sh = _read(PROC / "competition_org_shares.csv", parse_dates=["date"])
    if sh is None:
        raise SystemExit("competition_org_shares.csv missing — run scrape_11/panel_3 first.")
    d = sh[sh["phase"] == "transactional-data"].copy()
    rows = []
    for org, g in d.groupby("organisation"):
        rec = {"organisation": org, "of_first_week": g["date"].min().date(),
               "of_last_week": g["date"].max().date(), "of_weeks_seen": g["date"].nunique()}
        for role in ("server", "client"):
            gr = g[g["role"] == role]
            if not gr.empty:
                rec[f"of_mean_share_{role}"] = gr["share"].mean()
                rec[f"of_peak_share_{role}"] = gr["share"].max()
                rec[f"of_mean_rank_{role}"] = gr["rank"].mean()
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    _setup_logging()
    part = of_intensity()
    part["norm_name"] = part["organisation"].map(norm)
    log.info("OF participants (transactional-data): %d organisations", len(part))

    prod = _read(PROC / "of_products_index.csv")
    if prod is not None:
        prod = prod.dropna(subset=["cnpj"]).copy()
        prod["cnpj_root"] = prod["cnpj"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(14).str[:8]
        prod["norm_name"] = prod["org"].map(norm)
        name2root = dict(zip(prod["norm_name"], prod["cnpj_root"]))
    else:
        name2root = {}

    reg = ifdata_registry()

    # 1) organisation -> CNPJ root via of_products_index (name match)
    part["cnpj_root"] = part["norm_name"].map(name2root)
    part["matched_via"] = part["cnpj_root"].notna().map({True: "cnpj(products)", False: ""})

    # 2) attach IF.Data attributes: by CNPJ root first, then by normalized name
    if not reg.empty:
        by_root = reg.dropna(subset=["cnpj_root"]).drop_duplicates("cnpj_root").set_index("cnpj_root")
        by_name = reg.drop_duplicates("norm_name").set_index("norm_name")
        attrs = ["NomeInstituicao", "segment", "hq_uf", "hq_municipio", "conglomerado_prud", "CodInst"]
        for col in attrs:
            part[col] = part["cnpj_root"].map(by_root[col]) if col in by_root else None
        need = part["segment"].isna()          # fall back to direct name match
        for col in attrs:
            part.loc[need, col] = part.loc[need, "norm_name"].map(by_name[col]) if col in by_name else None
        part.loc[need & part["segment"].notna(), "matched_via"] = "name(ifdata)"

    # 3) mandatory S1/S2 flag + PIX-mandatory cross-check
    part["mandatory_s1s2"] = part["segment"].isin(["S1", "S2"])
    if PIX_MAND.exists():
        pm = _read(PIX_MAND)
        pm["cnpj_root"] = pm["cnpj"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(14).str[:8]
        pix_root = set(pm["cnpj_root"])
        part["pix_mandatory"] = part["cnpj_root"].isin(pix_root)

    part = part.sort_values("of_mean_share_server", ascending=False, na_position="last").reset_index(drop=True)
    out = PROC / "of_participation_institution.csv"
    part.to_csv(out, index=False, encoding="utf-8")
    try:
        part.to_parquet(PROC / "of_participation_institution.parquet", index=False)
    except Exception:
        pass

    n = len(part)
    log.info("wrote of_participation_institution (%d orgs)", n)
    log.info("coverage: CNPJ matched %d/%d (%.0f%%); segment matched %d/%d (%.0f%%); S1/S2 mandatory %d",
             part["cnpj_root"].notna().sum(), n, 100 * part["cnpj_root"].notna().mean(),
             part["segment"].notna().sum(), n, 100 * part["segment"].notna().mean(),
             int(part["mandatory_s1s2"].sum()))
    log.info("segment distribution: %s", part["segment"].value_counts(dropna=False).to_dict())
    log.info("Done.")


if __name__ == "__main__":
    main()
