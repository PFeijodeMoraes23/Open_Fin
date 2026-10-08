"""panel_12_cnpj_crosswalk.py — CNPJ-root crosswalks so institutions join on a unique id, not names.

Author: Pedro Feijo de Moraes

Fuzzy name-matching (dashboard org name ↔ legacy IF.Data name) is unreliable. This builds two
CNPJ-root crosswalks that let every institution panel join on the same key the Deposit-Competition
market panel uses (`CNPJ_Lider[:8]`):

  (A) OF dashboard org → CNPJ. The dashboard `org_id` (UUID) equals the OF **participants directory**
      `OrganisationId`; the directory's `RegistrationNumber` is the CNPJ. → `of_org_cnpj.csv`.
  (B) IF.Data institution NAME → CNPJ. The on-disk IF.Data **List** carries
      `NomeInstituicao ↔ CnpjInstituicaoLider (CNPJ) ↔ CodConglomeradoPrudencial`. Used to attach a
      CNPJ to the legacy credit panel (legacy cadastro has no CNPJ) via same-source IF.Data names.
      → `ifdata_name_cnpj.csv` (norm_name, cnpj_root, cod_conglom_prud).

Design of crosswalk (A)
-----------------------
* **Snapshot discipline.** The directory is fetched live and archived VERBATIM to
  `raw/of_panel/participants_directory_YYYY-MM-DD.json` (every snapshot kept — the directory is a
  live register with no history endpoint, so the archive *is* the history). If the fetch fails the
  newest archived snapshot is used and its age logged; if there is no archive either the run
  hard-fails. The old behaviour (set `cnpj_root = NA` and carry on) silently produced an
  all-missing crosswalk and is deliberately gone.
* **Roster** = union of `org_id` in `of_org_week` and `of_pair_week` (173 orgs today), so orgs that
  only ever appear inside a bilateral pair are attempted too.
* **Match routes**, applied in order, each filling only still-missing rows and recording itself in
  `cnpj_source`:
    1. `directory`      — exact `OrganisationId == org_id` → `RegistrationNumber`.
    2. `dir_name`       — normalized-name lookup over the FULL directory across all four name
                          fields (OrganisationName, LegalEntityName, RegisteredName and each
                          AuthorisationServers[].CustomerFriendlyName). Any normalized name that
                          maps to more than one distinct `cnpj_root` is DROPPED (and logged): a
                          name collision would silently mis-assign a conglomerate.
    3. `products_index` — the older `of_products_index` (org name → CNPJ) fallback.
    4. `manual`         — `reference/of_org_cnpj_overrides.csv` (git-tracked, ships header-only).
                          Rows fill gaps; a row with `force=1` overwrites an automatic match.
* **Caveat.** The public directory endpoint lists only currently-registered participants (107
  today), so orgs that left the ecosystem — or that transmit under a UUID never registered as an
  organisation — cannot be resolved by routes 1–2 and fall to the name routes / the overrides file.
* `org_name_dir` is the directory's OrganisationName decoded from the response BYTES as UTF-8
  (never the header-guessed encoding): it is the clean-text fix for the U+FFFD mojibake in the
  dashboard-scraped `organisation` strings.

Outputs: processed/of_org_cnpj.csv
             (org_id, organisation, cnpj_root, cnpj14, cnpj_source, org_name_dir, snapshot_date;
              first three columns frozen for backward compatibility)
         processed/ifdata_name_cnpj.csv (codinst, norm_name, cnpj_root, cod_conglom_prud)
         raw/of_panel/participants_directory_YYYY-MM-DD.json (verbatim archive, all snapshots kept)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Debt/panel_12_cnpj_crosswalk.py
    python Open_Finance_Debt/panel_12_cnpj_crosswalk.py --offline   # newest archive, no HTTP
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
from datetime import date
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

HERE = Path(__file__).resolve().parent
PROC = paths.PROCESSED
REF = HERE / "reference"
IFLIST = paths.OPEN_FINANCE / "shared" / "IF_DATA" / "List"
DIR_ARCHIVE = paths.RAW / "of_panel"
DIRECTORY = "https://data.directory.openbankingbrasil.org.br/participants"
OVERRIDES = REF / "of_org_cnpj_overrides.csv"
OVERRIDE_COLS = ["org_id", "organisation", "cnpj_root", "force", "note", "added"]
# The three organisation-level name fields; CustomerFriendlyName is nested per authorisation server.
DIR_NAME_FIELDS = ("OrganisationName", "LegalEntityName", "RegisteredName")
OUT_COLS = ["org_id", "organisation", "cnpj_root", "cnpj14", "cnpj_source",
            "org_name_dir", "snapshot_date"]
log = logging.getLogger("cnpj_xwalk")


def _root8(series) -> pd.Series:
    """CNPJ root (first 8 digits), robust to inputs given as either the full 14-digit CNPJ
    (directory RegistrationNumber) or the already-8-digit root (IF.Data CnpjInstituicaoLider,
    market CNPJ_Lider — sometimes as a float '18236120.0'). Strip a float tail, keep digits,
    take the first 8 of anything longer than 8, and left-pad short roots (e.g. BB '0')."""
    d = series.astype(str).str.split(".").str[0].str.replace(r"\D", "", regex=True)
    d = d.where(d.str.len() > 0)
    return d.where(d.str.len() <= 8, d.str[:8]).str.zfill(8)


def _cnpj14(series) -> pd.Series:
    """Full 14-digit CNPJ, digits only; anything that is not exactly 14 digits becomes NA."""
    d = series.astype(str).str.split(".").str[0].str.replace(r"\D", "", regex=True)
    return d.where(d.str.len() == 14)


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


# ---------------------------------------------------------------------------
# (A0) participants directory: fetch + verbatim archive, or newest archived snapshot
# ---------------------------------------------------------------------------
def _archived_snapshots() -> list[tuple[str, Path]]:
    """[(YYYY-MM-DD, path)] for every archived directory snapshot, oldest first."""
    out = []
    for f in DIR_ARCHIVE.glob("participants_directory_*.json"):
        m = re.search(r"(\d{4}-\d{2}-\d{2})", f.name)
        if m:
            out.append((m.group(1), f))
    return sorted(out)


def _profile_directory(payload: list, snapshot_date: str) -> None:
    """Log the snapshot's shape: participants, RegistrationNumber, and each of the four names."""
    n = len(payload)
    n_reg = sum(1 for p in payload if str(p.get("RegistrationNumber") or "").strip())
    counts = {f: sum(1 for p in payload if str(p.get(f) or "").strip()) for f in DIR_NAME_FIELDS}
    counts["CustomerFriendlyName"] = sum(
        1 for p in payload
        if any(str(a.get("CustomerFriendlyName") or "").strip()
               for a in (p.get("AuthorisationServers") or []))
    )
    log.info("directory snapshot %s: %d participants, %d with RegistrationNumber", snapshot_date,
             n, n_reg)
    for f, c in counts.items():
        log.info("  directory name field %-21s non-null for %3d/%d participants", f, c, n)


def _fetch_directory(timeout: int = 90, offline: bool = False) -> tuple[list, str]:
    """Return (payload, snapshot_date): live fetch archived verbatim, else newest archive,
    else hard-fail."""
    DIR_ARCHIVE.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    if not offline:
        try:
            r = requests.get(DIRECTORY, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
            r.raise_for_status()
            # Decode the BYTES as UTF-8 rather than trusting the Content-Type guess: that guess is
            # what turns "CRESOL CONFEDERAÇÃO" into U+FFFD mojibake downstream.
            payload = json.loads(r.content.decode("utf-8"))
            if not isinstance(payload, list) or not payload:
                raise ValueError(f"unexpected payload: {type(payload).__name__} len "
                                 f"{len(payload) if hasattr(payload, '__len__') else 'n/a'}")
            dst = DIR_ARCHIVE / f"participants_directory_{today}.json"
            dst.write_bytes(r.content)   # verbatim; every snapshot kept, nothing pruned
            log.info("directory fetched live: %d participants, %.1f MB archived to %s",
                     len(payload), len(r.content) / 1e6, dst.name)
            _profile_directory(payload, today)
            return payload, today
        except Exception as exc:
            log.warning("directory fetch failed (%s: %s) — falling back to archive",
                        type(exc).__name__, exc)
    snaps = _archived_snapshots()
    if not snaps:
        log.error("no participants directory available: the live fetch %s and there is no "
                  "archived snapshot in %s. Restore connectivity (or drop a snapshot there) and "
                  "re-run — refusing to write an all-missing crosswalk.",
                  "was skipped (--offline)" if offline else "failed", DIR_ARCHIVE)
        raise SystemExit(2)
    snap_date, f = snaps[-1]
    age = (date.today() - date.fromisoformat(snap_date)).days
    payload = json.loads(f.read_text(encoding="utf-8"))
    log.warning("using ARCHIVED directory snapshot %s (%d days old, %d participants)",
                f.name, age, len(payload))
    _profile_directory(payload, snap_date)
    return payload, snap_date


# ---------------------------------------------------------------------------
# (A) OF dashboard org -> cnpj_root
# ---------------------------------------------------------------------------
def _directory_frame(payload: list) -> pd.DataFrame:
    """One row per directory participant: org_id, cnpj_root, cnpj14, org_name_dir."""
    d = pd.DataFrame([{"org_id": p.get("OrganisationId"),
                       "cnpj_raw": p.get("RegistrationNumber"),
                       "org_name_dir": p.get("OrganisationName")} for p in payload])
    d["cnpj_root"] = _root8(d["cnpj_raw"])
    d["cnpj14"] = _cnpj14(d["cnpj_raw"])
    d = d.dropna(subset=["org_id"]).drop_duplicates("org_id")
    return d[["org_id", "cnpj_root", "cnpj14", "org_name_dir"]]


def _directory_name_lookup(payload: list) -> pd.DataFrame:
    """Normalized name -> cnpj_root/cnpj14/org_name_dir over ALL FOUR directory name fields.

    Ambiguity guard: a normalized name that resolves to more than one distinct cnpj_root is dropped
    entirely (and logged) — assigning either root would be a coin flip between conglomerates.
    """
    rows = []
    for p in payload:
        cnpj_raw, dir_name = p.get("RegistrationNumber"), p.get("OrganisationName")
        names = [p.get(f) for f in DIR_NAME_FIELDS]
        names += [a.get("CustomerFriendlyName") for a in (p.get("AuthorisationServers") or [])]
        for v in names:
            n = norm(v)
            if n:
                rows.append({"norm": n, "cnpj_raw": cnpj_raw, "org_name_dir": dir_name})
    d = pd.DataFrame(rows, columns=["norm", "cnpj_raw", "org_name_dir"])
    d["cnpj_root"] = _root8(d["cnpj_raw"])
    d["cnpj14"] = _cnpj14(d["cnpj_raw"])
    d = d.dropna(subset=["cnpj_root"])
    per_name = d.groupby("norm")["cnpj_root"].nunique()
    ambiguous = per_name[per_name > 1].index
    if len(ambiguous):
        ex = ", ".join(f"{n!r}->{sorted(d.loc[d['norm'] == n, 'cnpj_root'].unique())}"
                       for n in list(ambiguous)[:5])
        log.warning("dir_name: dropped %d ambiguous normalized names (>1 cnpj_root): %s",
                    len(ambiguous), ex)
    d = d[~d["norm"].isin(ambiguous)].drop_duplicates("norm")
    log.info("dir_name lookup: %d usable normalized names from %d participants", len(d),
             len(payload))
    return d.set_index("norm")[["cnpj_root", "cnpj14", "org_name_dir"]]


def _roster() -> pd.DataFrame:
    """org_id + organisation for the UNION of of_org_week and of_pair_week participants."""
    ow = pd.read_csv(PROC / "of_org_week.csv", usecols=["org_id", "organisation"],
                     dtype=str).drop_duplicates()
    pw = pd.read_csv(PROC / "of_pair_week.csv",
                     usecols=["transmitter_id", "transmitter", "receiver_id", "receiver"],
                     dtype=str)
    tx = pw[["transmitter_id", "transmitter"]].rename(
        columns={"transmitter_id": "org_id", "transmitter": "organisation"}).drop_duplicates()
    rx = pw[["receiver_id", "receiver"]].rename(
        columns={"receiver_id": "org_id", "receiver": "organisation"}).drop_duplicates()
    r = (pd.concat([ow, tx, rx], ignore_index=True)
           .dropna(subset=["org_id"]).drop_duplicates("org_id"))
    log.info("roster: %d org_ids (of_org_week %d, of_pair_week %d, union %d)",
             len(r), ow["org_id"].nunique(),
             pd.concat([tx, rx], ignore_index=True)["org_id"].nunique(), len(r))
    return r.sort_values("organisation").reset_index(drop=True)


def _fill(out: pd.DataFrame, route: str, cand: pd.DataFrame) -> int:
    """Fill ONLY still-missing cnpj_root rows from `cand` (aligned to out.index), tag the route."""
    hit = out["cnpj_root"].isna() & cand["cnpj_root"].notna()
    out.loc[hit, "cnpj_root"] = cand.loc[hit, "cnpj_root"]
    out.loc[hit, "cnpj_source"] = route
    if "cnpj14" in cand.columns:
        take = hit & out["cnpj14"].isna() & cand["cnpj14"].notna()
        out.loc[take, "cnpj14"] = cand.loc[take, "cnpj14"]
    return int(hit.sum())


def _apply_overrides(out: pd.DataFrame) -> tuple[int, int]:
    """Manual route: fill gaps, and let force=1 rows overwrite an automatic match.

    Returns (n_new, n_forced).
    """
    if not OVERRIDES.exists():
        log.info("manual: no overrides file at %s (skipped)", OVERRIDES)
        return 0, 0
    ov = pd.read_csv(OVERRIDES, dtype=str)
    missing_cols = [c for c in OVERRIDE_COLS if c not in ov.columns]
    if missing_cols:
        log.error("overrides file %s is missing columns %s (expected %s)",
                  OVERRIDES.name, missing_cols, OVERRIDE_COLS)
        raise SystemExit(2)
    ov = ov.dropna(subset=["org_id"])
    # the column is named cnpj_root but a full 14-digit CNPJ is accepted (it then fills cnpj14 too)
    ov["cnpj14"] = _cnpj14(ov["cnpj_root"])
    ov["cnpj_root"] = _root8(ov["cnpj_root"])
    ov["force"] = pd.to_numeric(ov["force"], errors="coerce").fillna(0).astype(int)
    bad = ov[ov["cnpj_root"].isna()]
    if len(bad):
        log.warning("manual: %d override rows have an unusable cnpj_root (ignored): %s",
                    len(bad), bad["org_id"].tolist()[:5])
    ov = ov.dropna(subset=["cnpj_root"]).drop_duplicates("org_id", keep="last")
    unknown = ov[~ov["org_id"].isin(out["org_id"])]
    if len(unknown):
        log.warning("manual: %d override org_ids are not in the roster (ignored): %s",
                    len(unknown), unknown["org_id"].tolist()[:5])
    if ov.empty:
        log.info("manual: overrides file present but empty (0 usable rows)")
        return 0, 0
    ovi = ov.set_index("org_id")
    root = out["org_id"].map(ovi["cnpj_root"])
    cand = pd.DataFrame({"cnpj_root": root, "cnpj14": out["org_id"].map(ovi["cnpj14"])},
                        index=out.index)
    forced = out["org_id"].isin(set(ov.loc[ov["force"] == 1, "org_id"]))
    over = forced & root.notna() & out["cnpj_root"].notna() & (out["cnpj_root"] != root)
    for oid, old_v, new_v in zip(out.loc[over, "org_id"], out.loc[over, "cnpj_root"], root[over]):
        log.warning("manual force: %s cnpj_root %s -> %s", oid, old_v, new_v)
    out.loc[over, "cnpj_root"] = root[over]
    out.loc[over, "cnpj14"] = cand.loc[over, "cnpj14"]   # NA unless the override gave 14 digits
    out.loc[over, "cnpj_source"] = "manual"
    return _fill(out, "manual", cand), int(over.sum())


def crosswalk_of_org(payload: list, snapshot_date: str) -> pd.DataFrame:
    """dashboard org_id (UUID) + organisation → cnpj_root: directory → dir name → products
    index → manual."""
    out = _roster()
    out["cnpj_root"] = pd.Series(pd.NA, index=out.index, dtype="object")
    out["cnpj14"] = pd.Series(pd.NA, index=out.index, dtype="object")
    out["cnpj_source"] = pd.Series(pd.NA, index=out.index, dtype="object")
    out["snapshot_date"] = snapshot_date
    counts: list[tuple[str, int]] = []

    # (A1) directory: OrganisationId (UUID) == dashboard org_id
    dird = _directory_frame(payload).set_index("org_id")
    out["org_name_dir"] = out["org_id"].map(dird["org_name_dir"])
    cand = pd.DataFrame({"cnpj_root": out["org_id"].map(dird["cnpj_root"]),
                         "cnpj14": out["org_id"].map(dird["cnpj14"])}, index=out.index)
    counts.append(("directory", _fill(out, "directory", cand)))

    # (A2) directory names (all four fields), ambiguous names dropped
    lk = _directory_name_lookup(payload)
    out["norm"] = out["organisation"].map(norm)
    cand = pd.DataFrame({"cnpj_root": out["norm"].map(lk["cnpj_root"]),
                         "cnpj14": out["norm"].map(lk["cnpj14"])}, index=out.index)
    hit_name = out["cnpj_root"].isna() & cand["cnpj_root"].notna()
    counts.append(("dir_name", _fill(out, "dir_name", cand)))
    fill_dir_name = hit_name & out["org_name_dir"].isna()
    out.loc[fill_dir_name, "org_name_dir"] = out.loc[fill_dir_name, "norm"].map(lk["org_name_dir"])

    # (A3) of_products_index (org name → CNPJ) fallback
    prod = pd.read_csv(PROC / "of_products_index.csv", dtype=str)
    prod["norm"] = prod["org"].map(norm)
    prod["cnpj_root"] = _root8(prod["cnpj"])
    prod["cnpj14"] = _cnpj14(prod["cnpj"])
    p2 = prod.dropna(subset=["cnpj_root"]).drop_duplicates("norm").set_index("norm")
    cand = pd.DataFrame({"cnpj_root": out["norm"].map(p2["cnpj_root"]),
                         "cnpj14": out["norm"].map(p2["cnpj14"])}, index=out.index)
    counts.append(("products_index", _fill(out, "products_index", cand)))

    # (A4) manual overrides (fill, and force=1 corrects)
    n_manual, n_forced = _apply_overrides(out)
    counts.append(("manual", n_manual))
    if n_forced:
        log.info("manual: %d existing values overwritten by force=1 rows", n_forced)

    n = len(out)
    log.info("%-16s %7s %11s %9s", "route", "n_new", "cumulative", "cum %")
    cum = 0
    for route, k in counts:
        cum += k
        log.info("%-16s %7d %11d %8.1f%%", route, k, cum, 100 * cum / n)
    log.info("%-16s %7d %11d %8.1f%%", "unmatched", n - cum, n, 100.0)
    return out[OUT_COLS]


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


def _no_regression(new: pd.DataFrame) -> None:
    """Hard assert: the rebuilt crosswalk may never resolve FEWER orgs than the file it replaces."""
    f = PROC / "of_org_cnpj.csv"
    if not f.exists():
        log.info("no-regression: no previous of_org_cnpj.csv to compare against")
        return
    old = pd.read_csv(f, dtype=str)
    n_old = int(old["cnpj_root"].notna().sum())
    n_new = int(new["cnpj_root"].notna().sum())
    lost = (set(old.dropna(subset=["cnpj_root"])["org_id"])
            - set(new.dropna(subset=["cnpj_root"])["org_id"]))
    if lost:
        log.warning("no-regression: %d org_ids lost their cnpj_root: %s", len(lost),
                    sorted(lost)[:5])
    changed = old.dropna(subset=["cnpj_root"]).merge(
        new.dropna(subset=["cnpj_root"]), on="org_id", suffixes=("_old", "_new"))
    changed = changed[changed["cnpj_root_old"].str.zfill(8) != changed["cnpj_root_new"]]
    if len(changed):
        log.warning("no-regression: %d org_ids changed cnpj_root: %s", len(changed),
                    changed[["org_id", "cnpj_root_old", "cnpj_root_new"]]
                    .head(5).to_dict("records"))
    log.info("no-regression: %d orgs with cnpj_root before -> %d after", n_old, n_new)
    assert n_new >= n_old, (f"REGRESSION: of_org_cnpj cnpj_root coverage fell from {n_old} to "
                            f"{n_new}; refusing to overwrite the crosswalk")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true",
                    help="skip the live fetch and use the newest archived directory snapshot")
    ap.add_argument("--timeout", type=int, default=90, help="directory HTTP timeout in seconds")
    args = ap.parse_args()
    _setup_logging()

    payload, snapshot_date = _fetch_directory(timeout=args.timeout, offline=args.offline)
    a = crosswalk_of_org(payload, snapshot_date)
    _no_regression(a)
    a.to_csv(PROC / "of_org_cnpj.csv", index=False, encoding="utf-8")
    log.info("of_org_cnpj: %d orgs, %d with CNPJ (%.0f%%), %d with cnpj14, %d with org_name_dir",
             len(a), a["cnpj_root"].notna().sum(), 100 * a["cnpj_root"].notna().mean(),
             int(a["cnpj14"].notna().sum()), int(a["org_name_dir"].notna().sum()))
    b = crosswalk_ifdata_name()
    b.to_csv(PROC / "ifdata_name_cnpj.csv", index=False, encoding="utf-8")
    log.info("ifdata_name_cnpj: %d IF.Data names -> CNPJ", len(b))
    log.info("Done.")


if __name__ == "__main__":
    main()
