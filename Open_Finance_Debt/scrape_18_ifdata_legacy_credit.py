"""scrape_18_ifdata_legacy_credit.py — pre-2025 institution PF credit from LEGACY IF.Data.

Author: Pedro Feijo de Moraes

BCB changed the IF.Data architecture between 2024 and 2025. The current Olinda v1 API serves
the granular credit-portfolio reports (report 11 = "Carteira de crédito ativa PF - modalidade e
prazo") only from 2025Q1; for 2016–2024 it returns only the summary reports 1–6. The **legacy**
IF.Data web app keeps the old architecture back to 2000 via:

    listing:  https://www3.bcb.gov.br/ifdata/rest/relatorios2000a2024   (dt -> files[])
    fetch:    https://www3.bcb.gov.br/ifdata/rest/arquivos?nomeArquivo=<f>

Per quarter (AnoMes) the relevant files are:
    trel{ym}_62.json     table-62 STRUCTURE: 7 modality columns (o=11..17), each with 8 subcolumns
                         (7 maturity buckets + Total); subcol['ifd'] = an info column id.
    info{ym}.json        column dictionary: {id -> {n(name), lid(data key)}}.
    dados{ym}_{R}.json    values: {id, values:[{e=CodInst, v:[{i=lid, v=value}]}]}.
    cadastro{ym}_1005.json  Financial-Conglomerate registry (c0=CodInst, c2=nome, c3=tcb,
                         c10=uf, c11=municipio, c12=segmento, c14=cod conglomerado).

We extract, per (AnoMes, CodInst, modalidade): carteira ativa (modality Total) and vencido>15d,
plus the PF grand total, giving institution×quarter PF credit with full pre-2021 history —
the P1a outcome (see Drafts/Open_Fin/Open_Finance_Debt/IDENTIFICATION.md). Institution type 1005
(Financial Conglomerates + Independents) matches table 62's selector (trel['s']).

Output: processed/institution_credit_panel.csv  (AnoMes × CodInst × modalidade)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/scrape_18_ifdata_legacy_credit.py --quarters 201912,202112   # sample/validate
    python Open_Finance_Debt/scrape_18_ifdata_legacy_credit.py                            # full 2014Q4→2024Q4
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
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

ARQ = "https://www3.bcb.gov.br/ifdata/rest/arquivos"
LISTING = "https://www3.bcb.gov.br/ifdata/rest/relatorios2000a2024"
H = {"User-Agent": "Mozilla/5.0 (Open_Finance_Debt research)", "Accept": "application/json"}
RAW = paths.RAW / "ifdata_legacy"
TABLE_PF = 62
TABLE_RATING = 67             # credit portfolio by BCB Res.2682 risk rating (AA..H) — delay-depth proxy
RATING_LABELS = ["AA", "A", "B", "C", "D", "E", "F", "G", "H"]
CADASTRO_TYPE = 1005          # Financial Conglomerates + Independents (table-62 selector)
# Canonical IF.Data table-62 modality order (o=11..17), used if the header name is unavailable.
CANON_MODALIDADES = ["Cartão de Crédito", "Empréstimo com Consignação em Folha",
                     "Empréstimo sem Consignação em Folha", "Habitação", "Outros Créditos",
                     "Rural e Agroindustrial", "Veículos"]
log = logging.getLogger("ifdata_legacy")


def _setup_logging() -> None:
    paths.ensure_dirs(); RAW.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "ifdata_legacy.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


def fetch(nome: str, retries: int = 3):
    """Fetch a legacy IF.Data file, caching JSON locally under RAW/ifdata_legacy/."""
    cache = RAW / nome.replace("/", "__")
    if cache.exists() and cache.stat().st_size > 2:
        return json.loads(cache.read_text(encoding="utf-8"))
    for i in range(retries):
        try:
            r = requests.get(ARQ, headers=H, params={"nomeArquivo": nome}, timeout=90)
            if r.status_code == 200 and r.text.strip()[:1] in "[{":
                cache.write_text(r.text, encoding="utf-8")
                return r.json()
            return None
        except requests.RequestException as exc:
            log.warning("fetch %s failed (%d): %s", nome, i, exc); time.sleep(2 ** i)
    return None


def listing_by_quarter() -> dict[int, list[str]]:
    idx = requests.get(LISTING, headers=H, timeout=60).json()
    return {e["dt"]: [f["f"] for f in e["files"]] for e in idx}


def _canon_modalidade(s: str) -> str | None:
    """Map a (possibly mojibake) modality name to a clean canonical label via ASCII keywords."""
    if "rural" in s or "agroind" in s:
        return "Rural e Agroindustrial"
    if "cart" in s:
        return "Cartão de Crédito"
    if "consigna" in s:
        return "Empréstimo sem Consignação em Folha" if "sem" in s else "Empréstimo com Consignação em Folha"
    if "habita" in s or "imobil" in s:
        return "Habitação"
    if "culo" in s or "veic" in s:          # Veículos (mojibake 've�culos')
        return "Veículos"
    if "outros" in s:
        return "Outros Créditos"
    return None


def pf_column_map(trel: dict, info_by_id: dict) -> tuple[list[tuple[str, dict]], int | None]:
    """From trel62, return [(modalidade, {bucket_name: lid})] and the PF grand-total lid."""
    def lid_of(ifd):
        c = info_by_id.get(ifd)
        return c.get("lid") if c else None

    mods = []
    modcols = [c for c in trel["c"] if len(c.get("sc", [])) == 8]
    for i, col in enumerate(modcols):
        # The legacy JSON is latin-1 (accents arrive mojibake), so map to a clean canonical
        # label by ASCII keyword; fall back to canonical order by position.
        raw = (info_by_id.get(col.get("ifd"), {}) or {}).get("n", "").lower()
        name = _canon_modalidade(raw) or (
            CANON_MODALIDADES[i] if i < len(CANON_MODALIDADES) else f"mod{i}")
        buckets = {}
        for s in col["sc"]:
            nm = (info_by_id.get(s.get("ifd"), {}) or {}).get("n", "")
            lid = lid_of(s.get("ifd"))
            if lid is not None:
                buckets[nm] = lid
        mods.append((name, buckets))
    # grand total: a top-level column with no subcolumns whose name is a PF total (o≈18)
    total_lid = None
    for c in trel["c"]:
        if not c.get("sc"):
            nm = (info_by_id.get(c.get("ifd"), {}) or {}).get("n", "")
            if "total" in nm.lower():
                total_lid = lid_of(c.get("ifd"))
    return mods, total_lid


def load_values(ym: int, files: list[str]) -> dict[int, dict[int, float]]:
    """Merge all dados files for the quarter -> {CodInst: {lid: value}}."""
    out: dict[int, dict[int, float]] = {}
    for f in [x for x in files if x.split("/")[-1].startswith("dados")]:
        d = fetch(f)
        if not d:
            continue
        for row in d.get("values", []):
            cell = out.setdefault(row["e"], {})
            for c in row["v"]:
                cell[c["i"]] = c["v"]
    return out


def cadastro_map(ym: int, files: list[str]) -> dict[int, dict]:
    f = next((x for x in files if x.split("/")[-1] == f"cadastro{ym}_{CADASTRO_TYPE}.json"), None)
    cad = fetch(f) if f else None
    if not cad:
        return {}
    out = {}
    for c in cad:
        try:
            out[int(c["c0"])] = {"nome": c.get("c2"), "tcb": c.get("c3"), "uf": c.get("c10"),
                                 "municipio": c.get("c11"), "segmento": c.get("c12"),
                                 "cod_conglom": c.get("c14")}
        except (KeyError, ValueError, TypeError):
            continue
    return out


def rating_column_map(trel: dict, info_by_id: dict) -> dict:
    """From trel67 (credit by risk rating), return {label: lid} for Total Geral + AA..H."""
    want = {"Total Geral": "total_credit", **{r: r.lower() for r in RATING_LABELS}}
    out = {}
    for c in trel.get("c", []):
        nm = (info_by_id.get(c.get("ifd"), {}) or {}).get("n", "")
        lid = (info_by_id.get(c.get("ifd"), {}) or {}).get("lid")
        if nm in want and lid is not None and want[nm] not in out:
            out[want[nm]] = lid
    return out


def parse_rating(ym: int, info_by_id: dict, vals: dict, cad: dict) -> pd.DataFrame:
    """Per-institution TOTAL-credit portfolio split by BCB risk rating AA..H (table 67).
    NOTE: total credit (PF+PJ), not PF-isolated — the finest institution-level arrears proxy
    the legacy IF.Data exposes (Res.2682 rating ≈ days overdue: D≈61-90, E≈91-120, ... H>180)."""
    trel = fetch(f"ifdata/{ym}/trel{ym}_{TABLE_RATING}.json")
    if not trel:
        return pd.DataFrame()
    cm = rating_column_map(trel, info_by_id)
    if "total_credit" not in cm:
        return pd.DataFrame()
    rows = []
    for codinst, cell in vals.items():
        if codinst not in cad:
            continue
        tot = cell.get(cm["total_credit"])
        rec = {"anomes": ym, "codinst": codinst, **cad[codinst],
               "total_credit": tot,
               **{r.lower(): cell.get(cm.get(r.lower())) for r in RATING_LABELS}}
        if tot in (None, 0):
            continue
        rows.append(rec)
    return pd.DataFrame(rows)


def parse_quarter(ym: int, files: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    trel = fetch(f"ifdata/{ym}/trel{ym}_{TABLE_PF}.json")
    info = fetch(f"ifdata/{ym}/info{ym}.json")
    if not trel or not info:
        log.warning("%s: missing trel/info — skipping", ym); return pd.DataFrame(), pd.DataFrame()
    info_by_id = {c["id"]: c for c in info}
    mods, total_lid = pf_column_map(trel, info_by_id)
    if not mods:
        log.warning("%s: no PF modality columns — table 62 has no data", ym); return pd.DataFrame()
    vals = load_values(ym, files)
    cad = cadastro_map(ym, files)

    def bucket_lid(buckets, *keywords):
        for nm, lid in buckets.items():
            if any(k in nm.lower() for k in keywords):
                return lid
        return None

    rows = []
    for codinst, cell in vals.items():
        if codinst not in cad:            # keep only the target institution type
            continue
        info_c = cad[codinst]
        for modname, buckets in mods:
            tot_lid = bucket_lid(buckets, "total")
            venc_lid = bucket_lid(buckets, "vencido")
            carteira = cell.get(tot_lid) if tot_lid else None
            vencido = cell.get(venc_lid) if venc_lid else None
            if carteira in (None, 0) and vencido in (None, 0):
                continue
            rows.append({"anomes": ym, "codinst": codinst, **info_c, "modalidade": modname,
                         "carteira_pf": carteira, "vencido15": vencido})
    df = pd.DataFrame(rows)
    if not df.empty:
        n_inst = df["codinst"].nunique()
        tot = df["carteira_pf"].sum(min_count=1)
        log.info("%s: %d rows, %d institutions, total PF carteira = R$ %.1f bi",
                 ym, len(df), n_inst, (tot or 0) / 1e9)  # values in R$ -> billions
    rat = parse_rating(ym, info_by_id, vals, cad)
    return df, rat


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse legacy IF.Data table 62 (PF credit by modality).")
    ap.add_argument("--quarters", type=str, default=None,
                    help="comma list of AnoMes (e.g. 201912,202112) for a sample/validation run")
    args = ap.parse_args()
    _setup_logging()

    by_qt = listing_by_quarter()
    if args.quarters:
        want = [int(q) for q in args.quarters.split(",")]
    else:
        want = [ym for ym in sorted(by_qt) if ym % 100 in (3, 6, 9, 12) and 201412 <= ym <= 202412]
    log.info("parsing %d quarters (sample=%s)", len(want), bool(args.quarters))

    frames, rat_frames = [], []
    for ym in want:
        files = by_qt.get(ym)
        if not files:
            log.warning("%s not in legacy listing", ym); continue
        df, rat = parse_quarter(ym, files)
        if not df.empty:
            frames.append(df)
        if not rat.empty:
            rat_frames.append(rat)
    if not frames:
        log.error("no data parsed"); raise SystemExit(1)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["anomes"].astype(str), format="%Y%m")

    suffix = "_sample" if args.quarters else ""
    dst = paths.PROCESSED / f"institution_credit_panel{suffix}.csv"
    out.to_csv(dst, index=False, encoding="utf-8")
    try:
        out.to_parquet(dst.with_suffix(".parquet"), index=False)
    except Exception:
        pass
    log.info("wrote %s (%d rows, %d quarters, %d institutions)",
             dst.name, len(out), out["anomes"].nunique(), out["codinst"].nunique())

    # risk-rating (delay-depth) panel — one row per (quarter, institution), total credit by AA..H
    if rat_frames:
        rout = pd.concat(rat_frames, ignore_index=True)
        rout["date"] = pd.to_datetime(rout["anomes"].astype(str), format="%Y%m")
        rdst = paths.PROCESSED / f"institution_risk_rating_panel{suffix}.csv"
        rout.to_csv(rdst, index=False, encoding="utf-8")
        log.info("wrote %s (%d rows, %d quarters, %d institutions)",
                 rdst.name, len(rout), rout["anomes"].nunique(), rout["codinst"].nunique())
    log.info("Done.")


if __name__ == "__main__":
    main()
