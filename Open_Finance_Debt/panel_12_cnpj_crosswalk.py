"""panel_12_cnpj_crosswalk.py — CNPJ-root crosswalks so institutions join on a unique id, not names.

Author: Pedro Feijo de Moraes

Fuzzy name-matching (dashboard org name ↔ legacy IF.Data name) is unreliable. This builds two
CNPJ-root crosswalks that let every institution panel join on the same key the Deposit-Competition
market panel uses (`CNPJ_Lider[:8]`):

  (A) OF dashboard org → CNPJ. The dashboard `org_id` (UUID) equals the OF **participants directory**
      `OrganisationId`; the directory's `RegistrationNumber` is the CNPJ. Gaps filled from
      `of_products_index` (org name → CNPJ, also from the directory). → `of_org_cnpj.csv`.
  (B) IF.Data institution NAME → CNPJ. The on-disk IF.Data **List** carries
      `NomeInstituicao ↔ CnpjInstituicaoLider (CNPJ) ↔ CodConglomeradoPrudencial`. Used to attach a
      CNPJ to the legacy credit panel (legacy cadastro has no CNPJ) via same-source IF.Data names.
      → `ifdata_name_cnpj.csv` (norm_name, cnpj_root, cod_conglom_prud).

Outputs: processed/of_org_cnpj.csv, processed/ifdata_name_cnpj.csv

Usage (from Open-Finance/Code/):
    python Open_Finance_Debt/panel_12_cnpj_crosswalk.py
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

import requests  # noqa: E402
import pandas as pd  # noqa: E402

PROC = paths.PROCESSED
IFLIST = paths.OPEN_FINANCE / "shared" / "IF_DATA" / "List"
DIRECTORY = "https://data.directory.openbankingbrasil.org.br/participants"
log = logging.getLogger("cnpj_xwalk")


def _root8(series) -> pd.Series:
    """CNPJ root (first 8 digits), robust to inputs given as either the full 14-digit CNPJ
    (directory RegistrationNumber) or the already-8-digit root (IF.Data CnpjInstituicaoLider,
    market CNPJ_Lider — sometimes as a float '18236120.0'). Strip a float tail, keep digits,
    take the first 8 of anything longer than 8, and left-pad short roots (e.g. BB '0')."""
    d = series.astype(str).str.split(".").str[0].str.replace(r"\D", "", regex=True)
    d = d.where(d.str.len() > 0)
    return d.where(d.str.len() <= 8, d.str[:8]).str.zfill(8)


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", unicodedata.normalize("NFKD", str(s))
                  .encode("ascii", "ignore").decode().lower()).strip()


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "cnpj_xwalk.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def crosswalk_of_org() -> pd.DataFrame:
    """dashboard org_id (UUID) + organisation → cnpj_root, from OF directory (+ of_products_index)."""
    ow = pd.read_csv(PROC / "of_org_week.csv")[["org_id", "organisation"]].drop_duplicates()
    # (A1) directory: OrganisationId (UUID) == dashboard org_id
    try:
        dj = requests.get(DIRECTORY, headers={"User-Agent": "Mozilla/5.0"}, timeout=60).json()
        dird = pd.DataFrame([{"org_id": p.get("OrganisationId"),
                              "cnpj_dir": p.get("RegistrationNumber")} for p in dj])
        dird["cnpj_root"] = _root8(dird["cnpj_dir"])
        ow = ow.merge(dird[["org_id", "cnpj_root"]], on="org_id", how="left")
    except Exception as exc:
        log.warning("directory fetch failed: %s", exc); ow["cnpj_root"] = pd.NA
    # (A2) fill gaps by name from of_products_index
    prod = pd.read_csv(PROC / "of_products_index.csv")
    prod["norm"] = prod["org"].map(norm); prod["cnpj_root2"] = _root8(prod["cnpj"])
    p2 = prod.dropna(subset=["cnpj_root2"]).drop_duplicates("norm").set_index("norm")["cnpj_root2"]
    ow["norm"] = ow["organisation"].map(norm)
    ow["cnpj_root"] = ow["cnpj_root"].fillna(ow["norm"].map(p2))
    return ow[["org_id", "organisation", "cnpj_root"]]


def crosswalk_ifdata_name() -> pd.DataFrame:
    """IF.Data List: CodInst + normalized NomeInstituicao → cnpj_root + CodConglomeradoPrudencial.

    CodInst is the clean join key — it matches the legacy credit panel's `codinst` directly,
    so the credit panel picks up a CNPJ without any name fuzzing. norm_name is kept as a fallback.
    """
    files = sorted(IFLIST.glob("IF_DATA_List_*.csv"))
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, encoding="latin-1",
                                      usecols=["CodInst", "NomeInstituicao", "CnpjInstituicaoLider",
                                               "CodConglomeradoPrudencial", "Data"]))
        except Exception:
            pass
    reg = pd.concat(frames, ignore_index=True)
    reg["Data"] = pd.to_numeric(reg["Data"], errors="coerce")
    reg["cnpj_root"] = _root8(reg["CnpjInstituicaoLider"])
    reg = reg.dropna(subset=["cnpj_root"])
    reg["codinst"] = reg["CodInst"].astype(str).str.replace(r"\D", "", regex=True)
    reg["norm_name"] = reg["NomeInstituicao"].map(norm)
    # keep the most recent record per CodInst (a CodInst can change conglomerate over time)
    reg = reg.sort_values("Data").drop_duplicates("codinst", keep="last")
    return reg[["codinst", "norm_name", "cnpj_root", "CodConglomeradoPrudencial"]].rename(
        columns={"CodConglomeradoPrudencial": "cod_conglom_prud"})


def main() -> None:
    _setup_logging()
    a = crosswalk_of_org()
    a.to_csv(PROC / "of_org_cnpj.csv", index=False, encoding="utf-8")
    log.info("of_org_cnpj: %d orgs, %d with CNPJ (%.0f%%)", len(a), a["cnpj_root"].notna().sum(),
             100 * a["cnpj_root"].notna().mean())
    b = crosswalk_ifdata_name()
    b.to_csv(PROC / "ifdata_name_cnpj.csv", index=False, encoding="utf-8")
    log.info("ifdata_name_cnpj: %d IF.Data names → CNPJ", len(b))
    log.info("Done.")


if __name__ == "__main__":
    main()
