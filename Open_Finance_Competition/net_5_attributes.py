"""net_5_attributes.py — institution attributes for the 173 OF network nodes.

Author: Pedro Feijo de Moraes

`net_nodes` knows who talks to whom but almost nothing about WHO the nodes are:
it carries a cnpj_root for a minority of orgs and a `seg_type` inherited from a
45-row legacy crosswalk. This script builds `net_node_attrs` — exactly one row
per `net_nodes.org_id` — so the network can be split along the dimensions the
competition analysis runs on: institution type (bank vs payment institution vs
cooperative), prudential segment (S1-S5), digital vs brick-and-mortar, size,
state control, and founding date.

Design
------
* **IF.Data List master.** All 52 quarterly `shared/IF_DATA/List/*.csv` files
  are concatenated and reduced to the LATEST record per `CodInst`, so
  institutions that left the registry keep their last known attributes. The
  `Data` stamp of the surviving row is exported as `if_list_date` — an
  institution described by a 2016 row is flagged by its own date, not silently
  presented as current. `CodInst` is the entity's own 8-digit CNPJ root for
  individual institutions (verified: all 67 pre-existing `net_nodes.cnpj_root`
  values hit it exactly); conglomerate rows carry a `C`-prefixed code instead
  and are excluded from `codinst8` but kept as `lider_root` targets.
* **Match routes, first hit wins**, recorded in `match_route`:
    1. `codinst`     cnpj_root == codinst8 (the entity itself).
    2. `lider`       cnpj_root == lider_root (the org is the leader of a
                     conglomerate but files under a different CodInst); the
                     prudential-conglomerate row is preferred, else the latest
                     `Data`. SKIPPED and logged when one leader root spans more
                     than one CodConglomeradoPrudencial (10 such roots).
    3. `name_exact`  normalized organisation_clean == normalized NomeInstituicao,
                     unique candidate root required.
    4. `name_substr` containment either direction, anchored at a word start,
                     unique candidate root required and both names >= 5 chars.
                     EVERY hit is logged for human eyeballing — this route is
                     the only one that can be wrong in a way the data cannot
                     detect — and every AMBIGUITY-rejected near miss is logged
                     too, as the worklist for the overrides file.
    5. `manual`      a relabel, not a search: rows whose CNPJ came from
                     `reference/of_org_cnpj_overrides.csv` (cnpj_source ==
                     "manual") and then matched via codinst/lider are recorded
                     as `manual` so the hand-resolved mass is visible.
  Routes 3-4 run ONLY for orgs with no cnpj_root at all, and they backfill
  `cnpj_root` (cnpj_source `ifdata_name_exact` / `ifdata_name_substr`).
* **Legitimately unmatched.** Foreign banks, tech aggregators and payment
  gateways that are not BCB-regulated financial institutions have no IF.Data
  row by construction. They stay unmatched; nothing is forced.
* **Egan panels** (read-only) supply the economic attributes: `is_digital_D`
  from `market_panel_with_fees.csv` via `utils.bank_type.bank_type_map()`
  via utils.bank_type (is_B: 1=B, 0=D), and has_ip / is_coop / is_state_owned /
  log_total_assets from the latest quarter of `bank_chars_panel.csv` keyed on
  CodConglomeradoPrudencial (`chars_asof` stamps which quarter).

Caveats
-------
* `net_nodes.seg_type` is LEGACY (panel_8's 24-row crosswalk). Consumers should
  read `net_node_attrs.seg_type` / `sr` / `tcb` instead. net_2_build is NOT
  re-pointed at this table: net_6 reads net_nodes, so that would cycle.
* The List files are read as UTF-8, not latin-1. All 52 decode cleanly as UTF-8
  (verified); latin-1 never raises but silently mojibakes every accent, and the
  damage is not cosmetic — it desynchronises the name routes, because the
  dashboard/directory side is clean UTF-8 ("credito") while a latin-1 IF.Data
  side normalises to "cradito" and never matches. `ifdata_name_cnpj.csv` was
  built latin-1, so its normalized keys are used only as a supplementary
  name -> root source, never allowed to override the List master.
* `data_inicio_atividade` carries the BCB sentinel 180001 on many prudential
  rows; values with year < 1900 are nulled and counted.
* Attributes are a cross-section (latest observation), not a panel. Anything
  time-varying (assets, segment migration) is a snapshot with `chars_asof` /
  `if_list_date` attached.

Coverage is checked in two tiers: HARD FLOOR raises (bypass with --no-assert
while the upstream crosswalk is still being refreshed) and SOFT TARGET warns.

Consumer note: `cnpj_root` / `lider_root` are zero-padded 8-digit STRINGS
("00000000" is Banco do Brasil, not a missing value). Read the parquet, or read
the CSV with `dtype=str` — the house convention already used for
`of_org_cnpj.csv` in net_2_build — or pandas will infer float64 and silently
eat the leading zeros.

Payment-initiation usage panels
-------------------------------
The same attributes are then spent on the one layer the pipeline never analysed.
Everything downstream (the report's PI section) must be a LOOKUP into these
panels, never a recomputation, so the facts are materialised here.

* **Direction.** In payment initiation the TRANSMITTER is the account-holding
  institution (the *detentora de conta*) that executes the payment and the
  RECEIVER is the payment initiator (ITP) that asked for it -- the mirror image
  of transactional data. `side="tx"` is therefore the SUPPLY side (deposit
  incumbents) and `side="rx"` the DEMAND side (initiators). This is stated
  nowhere upstream; it is verified off the panel itself.
* **Weights.** `total_adj` from `net_edges_quarter`, self-loops excluded, exactly
  as net_3/net_4 do.
* **Classification is data-driven** from `seg_type` (S1-S5 / IP / unmapped) and
  `is_digital_D` (B / D / unmapped); the `bloc` scheme is the ONE hand-curated
  exception and its name lists are copied from net_8_viz.py with provenance.
  Each scheme PARTITIONS the roster, so `share` sums to 1 inside every
  (quarter, side, class_scheme) -- asserted. No trend is asserted: the
  receiver-side flip is a finding, not an invariant.
* **`quarter="alltime"` / `window="alltime"`** carry the whole-sample rows (the
  literal net_3/net_4 already use), so a whole-sample number is a row lookup.

Outputs:
  processed/net_node_attrs.csv/.parquet           173 rows, one per org_id
  processed/net_node_attrs_matchlog.csv/.parquet  per-route match counts
  processed/net_pi_usage_quarter.csv/.parquet     quarter x side x class_scheme x
                                                  class_value: n_institutions,
                                                  total_adj, share. Schemes:
                                                  seg_type, bank_type, bloc
                                                  (big_five / aggregator_initiator
                                                  / other), role (two_sided /
                                                  transmit_only / receive_only)
  processed/net_pi_institutions.csv/.parquet      window (alltime | latest quarter)
                                                  x org_id x side: total_adj,
                                                  share, n_counterparties,
                                                  is_digital_D, seg_type,
                                                  out_in_ratio (NA unless two-sided
                                                  with volume in the window),
                                                  phase_membership
  processed/net_pi_summary.csv/.parquet           long (metric, window, value,
                                                  unit): PI-vs-TD scale per
                                                  quarter and all-time, node-set
                                                  overlap (pi_only / td_only /
                                                  both) and the PI roster shape

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Competition/net_5_attributes.py
    python Open_Finance_Competition/net_5_attributes.py --no-assert
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "Open_Finance_Debt"))

from utils import paths  # noqa: E402
from utils.bank_type import bank_type_map  # noqa: E402  # noqa: E402
from utils.of_shards import atomic_write_outputs  # noqa: E402

import argparse           # noqa: E402
import json               # noqa: E402
import logging            # noqa: E402
import re                 # noqa: E402
import unicodedata        # noqa: E402
from logging.handlers import RotatingFileHandler  # noqa: E402

import numpy as np        # noqa: E402
import pandas as pd       # noqa: E402

PROC = paths.PROCESSED
DIR_ARCHIVE = paths.RAW / "of_panel"

IF_LIST_DIR = paths.OPEN_FINANCE / "shared" / "IF_DATA" / "List"
EGAN = paths.OPEN_FINANCE / "BCB" / "Egan_et_al_2025_Rep" / "processed"
# The B/D classification is read from this panel by utils.bank_type; the constant
# stays for provenance/logging only. Do not read it directly to re-derive B/D.
MARKET = EGAN / "market_panel_with_fees.csv"
BANK_CHARS = EGAN / "bank_chars_panel.csv"
DEPOSITS = EGAN / "deposits_panel.csv"

log = logging.getLogger("net_6_attrs")

# Verified against IF_DATA_List_2025_12.csv (single header shared by all 52 files).
IF_USECOLS = ["CodInst", "Data", "NomeInstituicao", "DataInicioAtividade", "Tcb",
              "SegmentoTb", "Sr", "Tc", "Atividade", "Uf", "Municipio", "Situacao",
              "CodConglomeradoPrudencial", "CnpjInstituicaoLider"]

# Tcb N4 == "Instituição de Pagamento" (verified: the SegmentoTb x Tcb crosstab
# puts all 353 payment institutions and nothing else under N4).
PAYMENT_TCB = {"N4"}

ROUTES = ["codinst", "lider", "name_exact", "name_substr", "manual"]

ATTR_COLS = ["org_id", "organisation", "organisation_clean", "cnpj_root", "cnpj_source",
             "match_route", "cod_conglom_prud", "lider_root", "tcb", "segmento_tb", "sr",
             "tc_state", "situacao", "data_inicio_atividade", "if_list_date", "seg_type",
             "is_digital_D", "has_ip", "is_coop", "is_state_owned", "log_total_assets",
             "chars_asof", "in_ifdata", "in_bank_chars", "in_deposits_panel"]

# (column, hard floor -> AssertionError, soft target -> log.warning)
COVERAGE_TIERS = [("cnpj_root", 140, 160), ("tcb", 110, 130),
                  ("in_bank_chars", 70, 90), ("in_deposits_panel", 60, 80)]


def _setup_logging() -> None:
    paths.ensure_dirs()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    fh = RotatingFileHandler(paths.LOGS / "net_5_attributes.log", maxBytes=5_000_000,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.handlers[:] = [fh, ch]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _norm(s) -> str:
    """Normalized name key — identical to analysis_12._norm / panel_12.norm."""
    return re.sub(r"[^a-z0-9 ]+", " ", unicodedata.normalize("NFKD", str(s))
                  .encode("ascii", "ignore").decode().lower()).strip()


def _clean_name(s) -> str:
    """Dashboard name with U+FFFD and any other mojibake stripped (NFKD -> ASCII).

    Used only when the participants directory carries no clean UTF-8 name for
    the org; the directory name is preferred verbatim (accents kept).
    """
    txt = str(s).replace("�", " ")
    txt = unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", txt).strip()


def _root8(s: pd.Series) -> pd.Series:
    """CNPJ-ish column -> 8-digit zero-padded root string; empty -> NA.

    The empty-string guard matters: BANCO DO BRASIL's root is literally
    "00000000", so zero-filling a blank would mint a false Banco do Brasil.
    """
    d = s.astype("string").str.split(".").str[0].str.replace(r"\D", "", regex=True)
    d = d.where(d.str.len().fillna(0) > 0)
    return d.str[:8].str.zfill(8)


def _yyyymm(s: pd.Series) -> pd.Series:
    """IF.Data YYYYMM stamp -> 'YYYY-MM'; BCB sentinels (year < 1900) -> NA."""
    d = s.astype("string").str.replace(r"\D", "", regex=True)
    d = d.where(d.str.len() == 6)
    year = pd.to_numeric(d.str[:4], errors="coerce")
    d = d.where(year >= 1900)
    return (d.str[:4] + "-" + d.str[4:]).astype("string")


def _load_nodes() -> pd.DataFrame:
    for ext in (".parquet", ".csv"):
        p = PROC / f"net_nodes{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p, dtype=str)
            return df[["org_id", "organisation"]].copy()
    raise FileNotFoundError(f"net_nodes not found in {PROC}")


# ---------------------------------------------------------------------------
# (1) IF.Data List master
# ---------------------------------------------------------------------------

def load_ifdata_master() -> pd.DataFrame:
    """Latest record per CodInst across all 52 quarterly List files (UTF-8).

    Adds `codinst8` (own CNPJ root; NA for the C-prefixed conglomerate rows),
    `lider_root` (leader's CNPJ root; falls back to codinst8 so a standalone
    institution is its own leader), `norm_name` and `root_key` = codinst8 else
    lider_root — the join key the name routes resolve to.
    """
    files = sorted(IF_LIST_DIR.glob("IF_DATA_List_*.csv"))
    if not files:
        raise FileNotFoundError(f"no IF.Data List files under {IF_LIST_DIR}")
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, encoding="utf-8", usecols=IF_USECOLS, dtype=str))
        except UnicodeDecodeError:                             # not seen in the 52 files
            log.warning("%s is not valid UTF-8 — falling back to latin-1 (accents will "
                        "mojibake and the name routes degrade)", f.name)
            frames.append(pd.read_csv(f, encoding="latin-1", usecols=IF_USECOLS, dtype=str))
    m = pd.concat(frames, ignore_index=True)
    n_raw = len(m)
    # `Data` is a fixed-width YYYYMM stamp -> lexical sort == chronological sort.
    m["Data"] = m["Data"].astype("string").str.strip()
    m = (m.sort_values(["CodInst", "Data"], kind="mergesort")
         .drop_duplicates("CodInst", keep="last").reset_index(drop=True))

    is_congl_code = m["CodInst"].astype("string").str.upper().str.startswith("C").fillna(False)
    m["codinst8"] = _root8(m["CodInst"]).where(~is_congl_code)
    m["lider_root"] = _root8(m["CnpjInstituicaoLider"]).fillna(m["codinst8"])
    m["root_key"] = m["codinst8"].fillna(m["lider_root"])
    m["norm_name"] = m["NomeInstituicao"].map(_norm)

    dup = int(m["codinst8"].dropna().duplicated().sum())
    assert dup == 0, f"codinst8 is not unique ({dup} duplicates) — the join key is broken"
    log.info("IF.Data master: %d files, %d raw rows -> %d institutions "
             "(%d individual with codinst8, %d conglomerate rows), Data %s..%s",
             len(files), n_raw, len(m), int(m["codinst8"].notna().sum()),
             int(is_congl_code.sum()), m["Data"].min(), m["Data"].max())
    return m


def build_lider_index(m: pd.DataFrame) -> tuple[dict[str, list[int]], set[str]]:
    """lider_root -> candidate row positions, plus the ambiguous leader roots.

    A leader root spanning more than one CodConglomeradoPrudencial cannot be
    resolved to a single institution without guessing, so route 2 skips it.
    """
    groups: dict[str, list[int]] = {}
    for pos, root in enumerate(m["lider_root"]):
        if isinstance(root, str):
            groups.setdefault(root, []).append(pos)
    congl = m["CodConglomeradoPrudencial"]
    ambiguous = set()
    for root, pos in groups.items():
        n = congl.iloc[pos].dropna().nunique()
        if n > 1:
            ambiguous.add(root)
    log.info("lider index: %d leader roots, %d AMBIGUOUS (>1 CodConglomeradoPrudencial) "
             "-> route 'lider' skips them: %s", len(groups), len(ambiguous),
             sorted(ambiguous))
    return groups, ambiguous


# ---------------------------------------------------------------------------
# (2) Match routes
# ---------------------------------------------------------------------------

def _anchored(short: str, long: str) -> bool:
    """True when `short` occurs in `long` starting at a word boundary."""
    return len(short) <= len(long) and (long.startswith(short) or f" {short}" in long)


def _freshest(sub: pd.DataFrame) -> int:
    """Row POSITION of the record with the largest `Data` stamp.

    The master carries a RangeIndex (reset after drop_duplicates), so an index
    label is also a positional index — the two match-route helpers rely on it.
    """
    return int(sub.index[sub["Data"].astype("string").fillna("").values.argmax()])


def load_legacy_name_map() -> dict[str, str]:
    """panel_12's `ifdata_name_cnpj.csv`: norm_name -> cnpj_root, ambiguity dropped.

    Supplementary only. It was built by reading the same List files as latin-1,
    so accented keys are mojibaked ("cradito") and simply never fire against
    the clean dashboard names; what it does add is alternate/legacy spellings
    the current List master no longer carries.
    """
    p = PROC / "ifdata_name_cnpj.csv"
    if not p.exists():
        log.warning("ifdata_name_cnpj.csv absent — no supplementary name keys")
        return {}
    reg = pd.read_csv(p, dtype=str).dropna(subset=["norm_name", "cnpj_root"])
    reg["cnpj_root"] = _root8(reg["cnpj_root"])
    g = reg.dropna(subset=["cnpj_root"]).groupby("norm_name")["cnpj_root"]
    uniq = g.nunique()
    out = g.first()[uniq == 1].to_dict()
    log.info("ifdata_name_cnpj: %d rows -> %d unambiguous supplementary name keys",
             len(reg), len(out))
    return out


class IfdMatcher:
    """Resolve a CNPJ root (or a name) to one row position of the IF.Data master."""

    def __init__(self, m: pd.DataFrame, legacy_names: dict[str, str] | None = None) -> None:
        self.m = m
        self.by_codinst = {r: i for i, r in enumerate(m["codinst8"]) if isinstance(r, str)}
        self.lider_groups, self.lider_ambiguous = build_lider_index(m)
        self._skipped_ambiguous: list[str] = []

        # name_exact: normalized name -> root, only when the name pins ONE root.
        named = m.dropna(subset=["root_key"])
        by_name = named.groupby("norm_name")["root_key"]
        uniq = by_name.nunique()
        self.name_exact = by_name.first()[uniq == 1].to_dict()
        n_amb = int((uniq > 1).sum())
        n_extra = 0
        for k, v in (legacy_names or {}).items():              # never overrides the List
            if k not in self.name_exact:
                self.name_exact[k] = v
                n_extra += 1
        log.info("name index: %d normalized names pin exactly one root (%d ambiguous "
                 "dropped, %d added from ifdata_name_cnpj)",
                 len(self.name_exact), n_amb, n_extra)

        # name_substr candidate pool: distinct (normalized name, root) pairs.
        self.substr_pool = [(n, r) for n, r in
                            named[["norm_name", "root_key"]].drop_duplicates()
                            .itertuples(index=False, name=None)
                            if isinstance(n, str) and len(n) >= 5]

    def by_root(self, root: str) -> tuple[int | None, str | None]:
        """Route 1 then route 2. Returns (row position, route) or (None, None)."""
        pos = self.by_codinst.get(root)
        if pos is not None:
            return pos, "codinst"
        cand = self.lider_groups.get(root)
        if not cand:
            return None, None
        if root in self.lider_ambiguous:
            self._skipped_ambiguous.append(root)
            return None, None
        sub = self.m.iloc[cand]
        # Prefer the prudential-conglomerate row itself, else the freshest record.
        prud = sub[sub["CodInst"] == sub["CodConglomeradoPrudencial"]]
        pick = prud if len(prud) else sub
        return _freshest(pick), "lider"

    def by_name_exact(self, norm: str) -> str | None:
        return self.name_exact.get(norm)

    def by_name_substr(self, norm: str) -> tuple[str | None, list[str]]:
        """Containment either way, anchored at a word start; unique root required.

        Left-anchoring (the contained string must begin at a token boundary of
        the container) rather than raw `in` is a deliberate tightening: raw
        containment matched "pay instituicao de pagamento s a" inside
        "uzzipay instituicao de pagamento s a" — a different company. Anchoring
        only at the LEFT edge keeps the legal-suffix cases the route exists for
        ("fiducia scm" in "fiducia scmepp ltda"). Every surviving hit is still
        logged for human review — this route cannot self-validate.
        """
        if len(norm) < 5:
            return None, []
        hits = [(n, r) for n, r in self.substr_pool if _anchored(norm, n) or _anchored(n, norm)]
        roots = {r for _, r in hits}
        if len(roots) != 1:
            return None, [n for n, _ in hits]
        return roots.pop(), [n for n, _ in hits]

    def report_ambiguous(self) -> None:
        if self._skipped_ambiguous:
            log.warning("route 'lider' skipped %d org(s) on ambiguous leader roots: %s",
                        len(self._skipped_ambiguous), sorted(set(self._skipped_ambiguous)))


def match_orgs(nodes: pd.DataFrame, matcher: IfdMatcher) -> pd.DataFrame:
    """Attach (row position, match_route) and backfill cnpj_root from name routes."""
    pos_out: list[int | None] = []
    route_out: list[str] = []
    root_out: list[str | None] = []
    src_out: list[str | None] = []
    substr_hits: list[tuple[str, str, str]] = []
    near_miss: list[tuple[str, list[str]]] = []

    for row in nodes.itertuples(index=False):
        root = row.cnpj_root if isinstance(row.cnpj_root, str) else None
        src = row.cnpj_source if isinstance(row.cnpj_source, str) else None
        pos, route = (None, None)
        if root:
            pos, route = matcher.by_root(root)
        else:
            norm = _norm(row.organisation_clean)
            cand = matcher.by_name_exact(norm)
            named_route = "name_exact"
            if cand is None:
                cand, hit_names = matcher.by_name_substr(norm)
                named_route = "name_substr"
                if cand is not None:
                    substr_hits.append((row.organisation_clean, "; ".join(hit_names), cand))
                elif hit_names:
                    near_miss.append((row.organisation_clean, hit_names))
            if cand is not None:
                root = cand
                src = ("ifdata_name_exact" if named_route == "name_exact"
                       else "ifdata_name_substr")
                pos, _ = matcher.by_root(cand)
                # The name pinned the root even when by_root refuses to pick a
                # row (ambiguous leader): keep the root, take the freshest row
                # carrying it, and record the NAME route as the provenance.
                route = named_route
                if pos is None:
                    pos = _first_row_for_root(matcher.m, cand)
        if pos is not None and route in ("codinst", "lider") and src == "manual":
            route = "manual"
        pos_out.append(pos)
        route_out.append(route or "unmatched")
        root_out.append(root)
        src_out.append(src)

    out = nodes.copy()
    out["_pos"] = pos_out
    out["match_route"] = route_out
    out["cnpj_root"] = root_out
    out["cnpj_source"] = src_out
    matcher.report_ambiguous()

    if substr_hits:
        log.warning("route 'name_substr' produced %d hit(s) — EYEBALL THESE:", len(substr_hits))
        for org, names, root in substr_hits:
            log.warning("    %-46s -> %-60s [root %s]", org[:46], names[:60], root)

    if near_miss:
        log.info("route 'name_substr' rejected %d org(s) for ambiguity — these are the "
                 "prime candidates for reference/of_org_cnpj_overrides.csv:", len(near_miss))
        for org, names in near_miss:
            log.info("    %-46s ?- %s", org[:46], "; ".join(names)[:110])

    # A name route can pin a CNPJ that the List master does not carry (only
    # possible through the supplementary ifdata_name_cnpj keys): root known,
    # attributes not. Flagged so the coverage lines stay interpretable.
    orphan = out["match_route"].isin(("name_exact", "name_substr")) & out["_pos"].isna()
    if orphan.any():
        log.warning("%d name-route org(s) resolved a cnpj_root with NO IF.Data row "
                    "(attributes stay null): %s", int(orphan.sum()),
                    out.loc[orphan, "organisation_clean"].tolist())
    return out


def _first_row_for_root(m: pd.DataFrame, root: str) -> int | None:
    """Freshest master row whose codinst8 or lider_root equals `root`."""
    hit = m.index[(m["codinst8"] == root) | (m["lider_root"] == root)]
    if len(hit) == 0:
        return None
    return _freshest(m.loc[hit])


# ---------------------------------------------------------------------------
# (3) Egan attributes
# ---------------------------------------------------------------------------

# bank_type_map is imported from utils.bank_type — the B/D split is READ from the
# Deposit-Competition market panel, never re-derived here. See that module.


def load_deposits_keys() -> pd.DataFrame:
    """Conglomerate keys of the Egan deposits panel.

    Returns unique (CodConglomeradoPrudencial, CNPJ_Lider root) pairs, used to flag
    deposits-panel membership and to reach a conglomerate's leader root.

    This function used to ALSO return a locally re-derived B/D fallback for
    conglomerates the market panel omits. That was removed: the split now has a
    single provenance (utils.bank_type, reading the market panel), and an
    institution the market panel does not carry is left unclassified rather than
    classified by a second copy of the rule.
    """
    dp = pd.read_csv(DEPOSITS, usecols=["CodConglomeradoPrudencial", "CNPJ_Lider"],
                     dtype=str)
    dp["root"] = _root8(dp["CNPJ_Lider"])
    keys = dp[["CodConglomeradoPrudencial", "root"]].drop_duplicates()
    log.info("deposits panel: %d conglomerates, %d leader roots",
             keys["CodConglomeradoPrudencial"].nunique(), keys["root"].nunique())
    return keys


def load_bank_chars() -> pd.DataFrame:
    """Latest quarter per CodConglomeradoPrudencial from Egan bank_chars_panel."""
    bc = pd.read_csv(BANK_CHARS, usecols=["CodConglomeradoPrudencial", "year", "quarter",
                                          "has_ip", "is_coop", "is_state_owned",
                                          "log_total_assets"],
                     dtype={"CodConglomeradoPrudencial": str})
    bc = (bc.sort_values(["CodConglomeradoPrudencial", "year", "quarter"], kind="mergesort")
          .drop_duplicates("CodConglomeradoPrudencial", keep="last"))
    bc["chars_asof"] = (bc["year"].astype("Int64").astype(str) + "Q"
                        + bc["quarter"].astype("Int64").astype(str))
    log.info("bank_chars_panel: %d conglomerates, latest quarters %s..%s",
             len(bc), bc["chars_asof"].min(), bc["chars_asof"].max())
    return bc[["CodConglomeradoPrudencial", "has_ip", "is_coop", "is_state_owned",
               "log_total_assets", "chars_asof"]]


# ---------------------------------------------------------------------------
# (4) Assembly
# ---------------------------------------------------------------------------

def load_crosswalk() -> pd.DataFrame:
    """of_org_cnpj.csv, tolerant of both the legacy 3-column and upgraded schema."""
    p = PROC / "of_org_cnpj.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found — run panel_12_cnpj_crosswalk.py first")
    cw = pd.read_csv(p, dtype=str)
    for col in ("cnpj_source", "org_name_dir", "snapshot_date"):
        if col not in cw.columns:
            cw[col] = pd.NA
            log.warning("of_org_cnpj.csv has no `%s` column (pre-upgrade crosswalk)", col)
    cw["cnpj_root"] = _root8(cw["cnpj_root"])
    snap = cw["snapshot_date"].dropna()
    log.info("of_org_cnpj: %d rows, %d with cnpj_root, snapshot %s, sources %s",
             len(cw), int(cw["cnpj_root"].notna().sum()),
             snap.iloc[0] if len(snap) else "n/a",
             cw["cnpj_source"].value_counts(dropna=False).to_dict())
    return cw[["org_id", "cnpj_root", "cnpj_source", "org_name_dir"]]


def load_directory_names() -> dict[str, str]:
    """OrganisationId -> OrganisationName from the newest archived directory snapshot."""
    snaps = sorted(DIR_ARCHIVE.glob("participants_directory_*.json"))
    if not snaps:
        log.warning("no participants_directory_*.json archived under %s — "
                    "organisation_clean falls back to the ASCII-stripped dashboard name",
                    DIR_ARCHIVE)
        return {}
    newest = snaps[-1]
    try:
        payload = json.loads(newest.read_text(encoding="utf-8"))
    except Exception as exc:                                  # never fatal: names only
        log.warning("could not parse %s (%s) — using dashboard names", newest.name, exc)
        return {}
    if isinstance(payload, dict):
        payload = next((v for v in payload.values() if isinstance(v, list)), [])
    out: dict[str, str] = {}
    for p in payload:
        if not isinstance(p, dict):
            continue
        oid = p.get("OrganisationId")
        name = next((p.get(f) for f in ("OrganisationName", "LegalEntityName",
                                        "RegisteredName", "CustomerFriendlyName")
                     if isinstance(p.get(f), str) and p.get(f).strip()), None)
        if isinstance(oid, str) and name:
            out[oid] = str(name).replace("�", " ").strip()
    log.info("directory snapshot %s: %d clean org names", newest.name, len(out))
    return out


def assemble(nodes: pd.DataFrame, matched: pd.DataFrame, m: pd.DataFrame,
             bt: pd.Series, bc: pd.DataFrame, dep_keys: pd.DataFrame,
             ) -> pd.DataFrame:
    """Glue the IF.Data row, the Egan chars and the flags onto the org roster."""
    a = matched.copy()
    pos = a["_pos"]
    take = pos.dropna().astype(int)

    def _pull(col: str) -> pd.Series:
        s = pd.Series(pd.NA, index=a.index, dtype="string")
        s.loc[take.index] = m[col].iloc[take.values].astype("string").values
        return s

    a["cod_conglom_prud"] = _pull("CodConglomeradoPrudencial")
    a["lider_root"] = _pull("lider_root")
    a["tcb"] = _pull("Tcb")
    a["segmento_tb"] = _pull("SegmentoTb")
    a["sr"] = _pull("Sr")
    a["tc_state"] = _pull("Tc")
    a["situacao"] = _pull("Situacao")
    a["data_inicio_atividade"] = _yyyymm(_pull("DataInicioAtividade"))
    a["if_list_date"] = _yyyymm(_pull("Data"))
    a["in_ifdata"] = pos.notna()

    # A standalone institution is its own leader.
    a["lider_root"] = a["lider_root"].fillna(a["cnpj_root"].astype("string"))

    # seg_type — compat field for the legacy net_nodes.seg_type consumers.
    is_ip = (a["tcb"].isin(PAYMENT_TCB)
             | a["segmento_tb"].map(_norm).str.contains("pagamento", na=False))
    a["seg_type"] = a["sr"].where(a["sr"].notna(),
                                  pd.Series(np.where(is_ip, "IP", pd.NA), index=a.index,
                                            dtype="string"))

    # Conglomerate key: IF.Data first, then the deposits panel's own leader map.
    root2congl = (dep_keys.dropna(subset=["root"]).groupby("root")["CodConglomeradoPrudencial"]
                  .agg(lambda s: s.iloc[0] if s.nunique() == 1 else pd.NA))
    fb = (a["lider_root"].map(root2congl)
          .fillna(a["cnpj_root"].astype("string").map(root2congl)))
    n_fb = int((a["cod_conglom_prud"].isna() & fb.notna()).sum())
    a["cod_conglom_prud"] = a["cod_conglom_prud"].fillna(fb.astype("string"))
    log.info("cod_conglom_prud: %d from IF.Data, %d filled from the deposits leader map",
             int(a["cod_conglom_prud"].notna().sum()) - n_fb, n_fb)

    # Egan bank characteristics (latest quarter of the conglomerate).
    a = a.merge(bc, left_on="cod_conglom_prud", right_on="CodConglomeradoPrudencial",
                how="left").drop(columns=["CodConglomeradoPrudencial"])
    a["in_bank_chars"] = a["log_total_assets"].notna() | a["chars_asof"].notna()
    a["has_ip"] = a["has_ip"].astype("boolean")
    a["is_coop"] = a["is_coop"].astype("boolean")
    a["is_state_owned"] = a["is_state_owned"].astype("boolean")

    # Deposits-panel membership: by conglomerate or by leader root.
    dep_congl = set(dep_keys["CodConglomeradoPrudencial"].dropna())
    dep_root = set(dep_keys["root"].dropna())
    a["in_deposits_panel"] = (a["cod_conglom_prud"].isin(dep_congl)
                              | a["lider_root"].isin(dep_root)
                              | a["cnpj_root"].astype("string").isin(dep_root))

    # B/D flag: leader root, then own root, then the conglomerate's leader root.
    # The MARKET PANEL IS THE ONLY SOURCE. A deposits-panel fallback used to close
    # the remaining gap by re-deriving the rule locally; it was removed so the split
    # has exactly one provenance (utils.bank_type). Institutions the market panel
    # does not carry are left unclassified rather than classified by a second recipe.
    congl2root = (dep_keys.dropna(subset=["CodConglomeradoPrudencial"])
                  .groupby("CodConglomeradoPrudencial")["root"]
                  .agg(lambda s: s.iloc[0] if s.nunique() == 1 else pd.NA))
    d = (a["lider_root"].map(bt)
         .fillna(a["cnpj_root"].astype("string").map(bt))
         .fillna(a["cod_conglom_prud"].map(congl2root).map(bt)))
    a["is_digital_D"] = d.astype("string")
    dep_unres = int((a["in_deposits_panel"].astype(bool) & a["is_digital_D"].isna()).sum())
    log.info("is_digital_D: %d resolved from the market panel (%d D / %d B); "
             "%d deposits-panel row(s) unresolved (market panel does not carry them)",
             int(a["is_digital_D"].notna().sum()),
             int((a["is_digital_D"] == "D").sum()),
             int((a["is_digital_D"] == "B").sum()), dep_unres)

    a["organisation"] = nodes.set_index("org_id").loc[a["org_id"], "organisation"].values
    return a[ATTR_COLS]


def build_matchlog(attrs: pd.DataFrame) -> pd.DataFrame:
    """Per-route counts + cumulative coverage (the report renders this verbatim)."""
    n = len(attrs)
    rows, cum = [], 0
    for i, r in enumerate(ROUTES):
        k = int((attrs["match_route"] == r).sum())
        cum += k
        rows.append({"route_ix": i, "route": r, "n_matched": k,
                     "cum_coverage": round(cum / n, 4)})
    k = int((attrs["match_route"] == "unmatched").sum())
    # `cum_coverage` on the unmatched row repeats the final matched share.
    rows.append({"route_ix": len(ROUTES), "route": "unmatched", "n_matched": k,
                 "cum_coverage": round(cum / n, 4)})
    ml = pd.DataFrame(rows)
    log.info("match routes (of %d orgs):", n)
    for r in ml.itertuples(index=False):
        log.info("    %-12s n=%3d  cum_coverage=%.3f", r.route, r.n_matched, r.cum_coverage)
    un = attrs.loc[attrs["match_route"] == "unmatched", "organisation_clean"].tolist()
    if un:
        log.info("unmatched orgs (foreign banks / tech aggregators legitimately have no "
                 "IF.Data row; the rest are override candidates): %s", un)
    return ml


# ---------------------------------------------------------------------------
# (5) Coverage checks
# ---------------------------------------------------------------------------

def check_coverage(attrs: pd.DataFrame, no_assert: bool) -> None:
    """HARD FLOOR raises AssertionError; SOFT TARGET only warns."""
    n = len(attrs)
    failures: list[str] = []
    for col, floor, target in COVERAGE_TIERS:
        got = int(attrs[col].sum()) if attrs[col].dtype == bool else int(attrs[col].notna().sum())
        line = f"{col}: {got}/{n} (floor {floor}, target {target})"
        if got < floor:
            failures.append(line)
            log.error("COVERAGE FLOOR MISSED — %s", line)
        elif got < target:
            log.warning("coverage below soft target — %s", line)
        else:
            log.info("coverage OK — %s", line)

    # Not a hard floor any more. B/D now comes ONLY from the market panel, so a
    # deposits-panel member the market panel omits is legitimately unclassified;
    # it used to be filled by a locally re-derived rule. Reported, not asserted —
    # the names are logged so a coverage regression is still visible.
    dep = attrs["in_deposits_panel"].astype(bool)
    missing = int((dep & attrs["is_digital_D"].isna()).sum())
    if missing:
        log.warning("is_digital_D unresolved for %d of %d in_deposits_panel rows "
                    "(market panel does not carry them; no local fallback by design)",
                    missing, int(dep.sum()))
        log.warning("    unresolved: %s",
                    attrs.loc[dep & attrs["is_digital_D"].isna(), "organisation"].tolist())
    else:
        log.info("coverage OK — is_digital_D non-null for all %d in_deposits_panel rows",
                 int(dep.sum()))

    if failures:
        msg = "coverage floors missed: " + " | ".join(failures)
        if no_assert:
            log.warning("--no-assert: continuing despite %d failed floor(s)", len(failures))
        else:
            raise AssertionError(msg)


# ---------------------------------------------------------------------------
# (6) Payment-initiation usage panels
# ---------------------------------------------------------------------------
#
# DIRECTION, and it is the opposite of the intuitive one. In payment initiation
# the dashboard's TRANSMITTER is the account-holding institution (the *detentora
# de conta*) that executes the payment, and the RECEIVER is the payment initiator
# (the ITP) that asked for it. So on this layer `tx` is the SUPPLY side --
# deposit incumbents -- and `rx` is the DEMAND side -- the initiators. That is
# the mirror image of transactional data, where the transmitter is the
# institution whose customer data is being read. Nothing upstream states this; it
# is verified off the panel itself (the largest PI transmitters are Nubank, Itau,
# Santander, Bradesco, Caixa; the largest PI receivers are Iniciador, Google Pay,
# Belvo, Pluggy, Muevy), and every consumer of the panels below has to read
# `side` with that in mind.

PI_PHASE = "payment-initiation"
TD_PHASE = "transactional-data"
ALLTIME = "alltime"      # whole-sample window label -- the literal net_3/net_4 use

# Blocs. COPIED VERBATIM from net_8_viz.py's EXPLORER_BIG5 / EXPLORER_AGG (which
# themselves mirror make_network_report.py's BIG5 / AGGREGATORS). Copied rather
# than imported on purpose: net_8_viz runs LAST in the pipeline, so importing it
# here would invert the dependency order for the sake of two tuples of strings.
# If the lists change there they must change here too -- the copies are
# reconciled in review, not by code.
# These two tuples are the ONLY HAND-CURATED classification in the PI panels.
# Every other class_value below is read off the attrs (`seg_type`,
# `is_digital_D`) or off the edge panel itself (the tx/rx role split).
BLOC_BIG5 = ("BANCO DO BRASIL", "CAIXA", "BRADESCO", "ITA", "SANTANDER")
BLOC_AGG = ("KLAVI", "PLUGGY", "BELVO", "QUANTO", "FINNET", "MUEVY",
            "GOOGLE PAY", "INICIADOR", "LINA", "DLOCAL")

# Each scheme PARTITIONS the roster, which is what lets `share` sum to 1 inside
# every (quarter, side, class_scheme) -- the panel's one hard assert. Note that
# "receive-only" is a value of `role` and NOT of `bloc`: six of the ten
# receive-only institutions are also in BLOC_AGG, so one bloc scheme carrying
# big five + aggregators + receive-only would double-count them and could not sum
# to 1. Splitting the schemes keeps all three lookups available and the assert
# meaningful.
CLASS_SCHEMES = ("seg_type", "bank_type", "bloc", "role")

PI_USAGE_COLS = ["quarter", "side", "class_scheme", "class_value",
                 "n_institutions", "total_adj", "share"]
PI_INST_COLS = ["window", "org_id", "org_name", "side", "total_adj", "share",
                "n_counterparties", "is_digital_D", "seg_type", "out_in_ratio",
                "phase_membership"]
PI_SUMMARY_COLS = ["metric", "window", "value", "unit"]


def _as_bool(s: pd.Series) -> pd.Series:
    """CSV/parquet-tolerant boolean read (net_3_structure uses the same trick)."""
    if s.dtype == bool:
        return s
    return s.astype("string").str.strip().str.lower().isin({"true", "1", "t", "yes"})


def load_edges_quarter() -> pd.DataFrame:
    """net_edges_quarter with SELF-LOOPS DROPPED -- the doctrine of net_3/net_4.

    A self-loop is an institution transmitting to itself; net_2_build keeps and
    flags it and every metric downstream excludes it, so the PI panels exclude it
    too or their shares would not be comparable with anything else in the pipeline.
    """
    eq = None
    for ext in (".parquet", ".csv"):
        p = PROC / f"net_edges_quarter{ext}"
        if p.exists():
            eq = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            break
    if eq is None:
        raise FileNotFoundError(
            f"net_edges_quarter not found in {PROC} -- run net_2_build.py first")
    for c in ("quarter", "phase", "transmitter_id", "receiver_id"):
        eq[c] = eq[c].astype(str)
    eq["total_adj"] = pd.to_numeric(eq["total_adj"], errors="coerce").fillna(0.0)
    loops = _as_bool(eq["self_loop"])
    n_loops = int(loops.sum())
    eq = eq.loc[~loops].copy()
    log.info("net_edges_quarter: %d rows kept (%d self-loop rows dropped), phases %s, "
             "quarters %s..%s", len(eq), n_loops, sorted(eq["phase"].unique()),
             eq["quarter"].min(), eq["quarter"].max())
    return eq


def _bloc_of(name: str) -> str:
    """Hand-curated bloc of an institution NAME; word-start anchored on purpose.

    net_8_viz._bloc_of tests raw containment, which on the short "ITA" key also
    swallows "AME DIGITAL BRASIL INSTITUICAO DE PAGAMENTO LTDA" (the "ITA" inside
    "DIGITAL") and files a payment institution under the big five. Anchoring at a
    word start -- the rule route 4 already uses for names -- keeps ITAU UNIBANCO
    and drops AME DIGITAL. On this roster that one row is the entire difference
    between the two rules; it is written down here so the divergence from
    net_8_viz is deliberate and visible rather than a silent second recipe.
    """
    up = str(name).upper()
    if any(_anchored(k, up) for k in BLOC_BIG5):
        return "big_five"
    if any(_anchored(k, up) for k in BLOC_AGG):
        return "aggregator_initiator"
    return "other"


def _side_long(edges: pd.DataFrame) -> pd.DataFrame:
    """(quarter, side, org_id) -> adjusted volume + counterparty count.

    `side` is the institution's role ON THE EDGE -- see the direction note at the
    head of this section. An `alltime` pseudo-quarter is appended so a whole-
    sample lookup is a row and not a groupby in the consumer.

    Counterparties are counted on PRESENCE, not on positive volume: a quarter in
    which every request between two institutions failed is still a relationship
    (net_edges_quarter keeps the row with total_adj == 0), which is the convention
    the report's role language already uses.
    """
    frames = []
    for side, own, other in (("tx", "transmitter_id", "receiver_id"),
                             ("rx", "receiver_id", "transmitter_id")):
        g = (edges.groupby(["quarter", own])
             .agg(total_adj=("total_adj", "sum"), n_counterparties=(other, "nunique"))
             .reset_index().rename(columns={own: "org_id"}))
        g["side"] = side
        a = (edges.groupby(own)
             .agg(total_adj=("total_adj", "sum"), n_counterparties=(other, "nunique"))
             .reset_index().rename(columns={own: "org_id"}))
        a["quarter"] = ALLTIME
        a["side"] = side
        frames += [g, a]
    out = pd.concat(frames, ignore_index=True)
    return out[["quarter", "side", "org_id", "total_adj", "n_counterparties"]]


def _pi_roles(pi: pd.DataFrame) -> pd.Series:
    """org_id -> two_sided | transmit_only | receive_only, from all-time PI presence."""
    tx = set(pi["transmitter_id"])
    rx = set(pi["receiver_id"])
    role = {o: ("two_sided" if (o in tx and o in rx)
                else "transmit_only" if o in tx else "receive_only")
            for o in tx | rx}
    return pd.Series(role, dtype="object")


def _phase_membership(pi: pd.DataFrame, td: pd.DataFrame) -> pd.Series:
    """org_id -> pi_only | td_only | both, over ALL-TIME presence in each phase.

    An institution attribute, not a window attribute: it is constant across the
    windows of net_pi_institutions on purpose, so "is this a PI-native firm?" gets
    the same answer in every row that mentions it. `td_only` cannot appear inside
    net_pi_institutions by construction (that panel only lists PI participants) --
    the count lives in net_pi_summary instead.
    """
    p = set(pi["transmitter_id"]) | set(pi["receiver_id"])
    t = set(td["transmitter_id"]) | set(td["receiver_id"])
    mem = {o: ("both" if (o in p and o in t) else "pi_only" if o in p else "td_only")
           for o in p | t}
    return pd.Series(mem, dtype="object")


def build_pi_classes(orgs: list[str], attrs: pd.DataFrame, names: dict[str, str],
                     roles: pd.Series) -> pd.DataFrame:
    """One class_value per class_scheme per institution. Data-driven but for `bloc`.

    Unclassifiable is a class, never a dropped row: seg_type and is_digital_D
    resolve for only part of the roster (see the coverage lines above), and the
    orgs they miss go to "unmapped" so the shares still close on 1 and the
    unclassified mass is visible instead of quietly rescaling everything else.
    """
    seg = attrs.set_index("org_id")["seg_type"]
    bd = attrs.set_index("org_id")["is_digital_D"]
    c = pd.DataFrame({"org_id": list(orgs)})
    c["seg_type"] = [str(seg.get(o)) if not pd.isna(seg.get(o)) else "unmapped"
                     for o in c["org_id"]]
    c["bank_type"] = [str(bd.get(o)) if not pd.isna(bd.get(o)) else "unmapped"
                      for o in c["org_id"]]
    c["bloc"] = [_bloc_of(names.get(o, "")) for o in c["org_id"]]
    c["role"] = [str(roles.get(o, "unmapped")) for o in c["org_id"]]
    for scheme in CLASS_SCHEMES:
        log.info("PI class scheme %-10s -> %s", scheme,
                 dict(sorted(c[scheme].value_counts().items())))
    return c


def build_pi_usage(side_long: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """quarter x side x class_scheme x class_value volume shares of payment initiation.

    The grid is COMPLETED: every (quarter, side) carries every class_value the
    scheme ever takes, zero-filled where the class is absent, so a report lookup
    can never miss a key and silently print nothing.
    """
    d = side_long.merge(classes, on="org_id", how="left", validate="many_to_one")
    quarters = sorted(d["quarter"].unique())
    out = []
    for scheme in CLASS_SCHEMES:
        vals = sorted(d[scheme].unique())
        g = (d.groupby(["quarter", "side", scheme])
             .agg(n_institutions=("org_id", "nunique"), total_adj=("total_adj", "sum"))
             .reset_index().rename(columns={scheme: "class_value"}))
        idx = pd.MultiIndex.from_product([quarters, ["rx", "tx"], vals],
                                         names=["quarter", "side", "class_value"])
        g = (g.set_index(["quarter", "side", "class_value"])
             .reindex(idx, fill_value=0).reset_index())
        g["class_scheme"] = scheme
        out.append(g)
    u = pd.concat(out, ignore_index=True)
    u["n_institutions"] = u["n_institutions"].astype(int)
    u["total_adj"] = u["total_adj"].astype(float)
    keys = ["quarter", "side", "class_scheme"]
    tot = u.groupby(keys)["total_adj"].transform("sum")
    u["share"] = np.where(tot > 0, u["total_adj"] / tot, np.nan)

    # HARD ASSERT: each scheme partitions the roster, so its shares close on 1
    # inside every (quarter, side) that carries any volume. Deliberately NOT
    # asserted: any trend in those shares. The receiver-side flip from banks to
    # specialist initiators is a FINDING of this data, not an invariant of it, and
    # pinning it would turn a future reversal into a crash instead of a result.
    s = u.groupby(keys)["share"].sum()
    live = u.groupby(keys)["total_adj"].sum() > 0
    dev = (s[live] - 1.0).abs()
    worst = float(dev.max()) if len(dev) else 0.0
    assert worst < 1e-9, \
        f"net_pi_usage_quarter shares do not sum to 1 (worst deviation {worst:.3e}); " \
        f"offenders: {s[live][dev >= 1e-9].to_dict()}"
    log.info("net_pi_usage_quarter: %d rows, %d quarters + '%s', %d schemes; shares sum "
             "to 1 within %.2e over %d live (quarter, side, scheme) groups (%d empty)",
             len(u), len(quarters) - 1, ALLTIME, len(CLASS_SCHEMES), worst,
             int(live.sum()), int((~live).sum()))
    return u[PI_USAGE_COLS]


def build_pi_institutions(side_long: pd.DataFrame, attrs: pd.DataFrame,
                          names: dict[str, str], membership: pd.Series,
                          windows: list[str]) -> pd.DataFrame:
    """One row per institution x side x window. EVERY institution, not a top-N.

    A stored top-N would decide the report's slices for it; the report is supposed
    to slice this itself.

    `out_in_ratio` is PI out-strength over in-strength in the same window -- an
    institution-level statistic, so it repeats on the tx and rx rows of the same
    org. It is defined ONLY for institutions that are two-sided WITH VOLUME in
    that window and left NA otherwise: a one-sided institution's ratio is 0 or
    infinite, and encoding either would let a consumer average it into nonsense.
    """
    d = side_long[side_long["quarter"].isin(windows)].copy()
    d = d.rename(columns={"quarter": "window"})
    tot = d.groupby(["window", "side"])["total_adj"].transform("sum")
    d["share"] = np.where(tot > 0, d["total_adj"] / tot, np.nan)

    wide = d.pivot_table(index=["window", "org_id"], columns="side",
                         values="total_adj", aggfunc="sum")
    for s in ("tx", "rx"):
        if s not in wide.columns:
            wide[s] = np.nan
    ratio = (wide["tx"] / wide["rx"]).where((wide["tx"] > 0) & (wide["rx"] > 0))
    d = d.merge(ratio.rename("out_in_ratio").reset_index(), on=["window", "org_id"],
                how="left")

    a = attrs.set_index("org_id")
    d["org_name"] = [names.get(o, "") for o in d["org_id"]]
    d["is_digital_D"] = d["org_id"].map(a["is_digital_D"]).astype("string")
    d["seg_type"] = d["org_id"].map(a["seg_type"]).astype("string")
    d["phase_membership"] = d["org_id"].map(membership).astype("string")
    n_two = int(d.loc[d["window"] == ALLTIME, "out_in_ratio"].notna().sum()) // 2
    log.info("net_pi_institutions: %d rows over windows %s; all-time %d org x side rows, "
             "%d institutions two-sided with an out_in_ratio; phase_membership %s",
             len(d), windows, int((d["window"] == ALLTIME).sum()), n_two,
             dict(sorted(d.loc[d["window"] == ALLTIME]
                         .drop_duplicates("org_id")["phase_membership"]
                         .value_counts().items())))
    return d[PI_INST_COLS]


def build_pi_summary(pi: pd.DataFrame, td: pd.DataFrame, membership: pd.Series,
                     roles: pd.Series) -> pd.DataFrame:
    """Long panel of the one-line PI facts: PI-vs-TD scale and node-set overlap.

    Long (metric, window, value, unit) rather than wide because the two families
    have different grains -- the scale metrics are per quarter, the overlap counts
    are whole-sample -- and a wide frame would have to null-pad one of them. Every
    number the PI section of the report needs but which is not a share of PI
    itself lives here, so the report never has to divide two panels together.
    """
    rows: list[dict] = []

    def _add(metric: str, window: str, value, unit: str) -> None:
        rows.append({"metric": metric, "window": window,
                     "value": np.nan if value is None or pd.isna(value) else float(value),
                     "unit": unit})

    piq = pi.groupby("quarter")["total_adj"].sum()
    tdq = td.groupby("quarter")["total_adj"].sum()
    for q in sorted(set(piq.index) | set(tdq.index)) + [ALLTIME]:
        p = float(pi["total_adj"].sum()) if q == ALLTIME else float(piq.get(q, 0.0))
        t = float(td["total_adj"].sum()) if q == ALLTIME else float(tdq.get(q, 0.0))
        _add("pi_total_adj", q, p, "volume")
        _add("td_total_adj", q, t, "volume")
        _add("pi_share_of_td", q, (p / t) if t > 0 else np.nan, "ratio")

    # Node-set overlap. pi_only + td_only + both is the whole node roster.
    vc = membership.value_counts()
    for k in ("pi_only", "td_only", "both"):
        _add(f"n_{k}", ALLTIME, int(vc.get(k, 0)), "count")
    _add("n_pi_active", ALLTIME, int(membership.isin(["pi_only", "both"]).sum()), "count")
    _add("n_td_active", ALLTIME, int(membership.isin(["td_only", "both"]).sum()), "count")
    _add("n_nodes_total", ALLTIME, int(len(membership)), "count")

    # PI roster shape.
    rvc = roles.value_counts()
    _add("n_pi_transmitters", ALLTIME, int(pi["transmitter_id"].nunique()), "count")
    _add("n_pi_receivers", ALLTIME, int(pi["receiver_id"].nunique()), "count")
    for k in ("two_sided", "transmit_only", "receive_only"):
        _add(f"n_pi_{k}", ALLTIME, int(rvc.get(k, 0)), "count")

    s = pd.DataFrame(rows)[PI_SUMMARY_COLS]
    scale = s.loc[(s["metric"] == "pi_share_of_td") & (s["window"] == ALLTIME), "value"]
    log.info("net_pi_summary: %d rows | PI is %.4f%% of TD adjusted volume all-time | "
             "node sets: %d pi_only, %d td_only, %d both", len(s),
             100 * float(scale.iloc[0]) if len(scale) else float("nan"),
             int(vc.get("pi_only", 0)), int(vc.get("td_only", 0)), int(vc.get("both", 0)))
    return s


def log_pi_headlines(usage: pd.DataFrame) -> None:
    """Log the receiver-side series and its crossover. REPORTED, never asserted."""
    qs = [q for q in sorted(usage["quarter"].unique()) if q != ALLTIME]

    def _series(scheme: str, val: str, side: str) -> pd.Series:
        return (usage[(usage["side"] == side) & (usage["class_scheme"] == scheme)
                      & (usage["class_value"] == val)].set_index("quarter")["share"])

    nan = float("nan")
    for scheme, val in (("seg_type", "IP"), ("bloc", "aggregator_initiator")):
        rx = _series(scheme, val, "rx")
        cross = next((q for q in qs if float(rx.get(q, 0.0)) > 0.5), None)
        log.info("PI inflow share of %s=%s: %s", scheme, val,
                 ", ".join(f"{q} {100 * float(rx.get(q, nan)):.2f}%" for q in qs))
        log.info("    crossover (first quarter above 50%% of PI inflow): %s | all-time "
                 "%.2f%%", cross, 100 * float(rx.get(ALLTIME, nan)))
    for scheme, val, side, label in (
            ("seg_type", "S1", "rx", "S1 share of PI inflow"),
            ("bloc", "big_five", "tx", "big-five share of PI outflow"),
            ("bloc", "big_five", "rx", "big-five share of PI inflow"),
            ("seg_type", "S1", "tx", "S1 share of PI outflow"),
            ("bank_type", "B", "tx", "B (brick-and-mortar) share of PI outflow"),
            ("bank_type", "D", "tx", "D (digital) share of PI outflow"),
            ("role", "receive_only", "rx", "receive-only share of PI inflow")):
        r = _series(scheme, val, side)
        log.info("%-42s: %s %.2f%% -> %s %.2f%% | all-time %.2f%%", label,
                 qs[0], 100 * float(r.get(qs[0], nan)),
                 qs[-1], 100 * float(r.get(qs[-1], nan)),
                 100 * float(r.get(ALLTIME, nan)))


def build_pi_panels(attrs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The three PI panels, from net_edges_quarter plus the attrs built above."""
    eq = load_edges_quarter()
    pi = eq[eq["phase"] == PI_PHASE].copy()
    td = eq[eq["phase"] == TD_PHASE].copy()
    assert len(pi), f"no {PI_PHASE} rows in net_edges_quarter"
    names = dict(attrs[["org_id", "organisation"]].itertuples(index=False, name=None))

    roles = _pi_roles(pi)
    membership = _phase_membership(pi, td)
    side_long = _side_long(pi)
    orgs = sorted(set(side_long["org_id"]))
    classes = build_pi_classes(orgs, attrs, names, roles)

    usage = build_pi_usage(side_long, classes)
    latest = max(q for q in side_long["quarter"].unique() if q != ALLTIME)
    inst = build_pi_institutions(side_long, attrs, names, membership, [ALLTIME, latest])
    summary = build_pi_summary(pi, td, membership, roles)
    log_pi_headlines(usage)
    log.info("PI roster: %d institutions ever active (%d transmitters / account holders, "
             "%d receivers / initiators, %d two-sided, %d receive-only); latest quarter %s",
             len(orgs), int(pi["transmitter_id"].nunique()),
             int(pi["receiver_id"].nunique()),
             int((roles == "two_sided").sum()), int((roles == "receive_only").sum()), latest)
    return usage, inst, summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build net_node_attrs: institution attributes for the OF network nodes.")
    ap.add_argument("--no-assert", action="store_true",
                    help="log coverage failures instead of raising (diagnostic runs while "
                         "the of_org_cnpj crosswalk is still being refreshed)")
    args = ap.parse_args()
    _setup_logging()

    nodes = _load_nodes()
    cw = load_crosswalk()
    dir_names = load_directory_names()

    base = nodes.merge(cw, on="org_id", how="left")
    assert len(base) == len(nodes), "of_org_cnpj has duplicate org_id rows"
    dir_name = (base["org_name_dir"].astype("string")
                .fillna(base["org_id"].map(dir_names).astype("string")))
    base["organisation_clean"] = dir_name.where(
        dir_name.notna() & (dir_name.str.strip().str.len() > 0),
        base["organisation"].map(_clean_name))
    log.info("net_nodes: %d orgs; organisation_clean from directory for %d, "
             "ASCII-stripped dashboard name for %d",
             len(base), int(dir_name.notna().sum()), int(dir_name.isna().sum()))

    m = load_ifdata_master()
    matcher = IfdMatcher(m, load_legacy_name_map())
    matched = match_orgs(base, matcher)

    bt = bank_type_map()
    log.info("bank_type_map: %d cnpj_roots (%d D / %d B)", len(bt),
             int((bt == "D").sum()), int((bt == "B").sum()))
    bc = load_bank_chars()
    dep_keys = load_deposits_keys()

    attrs = assemble(nodes, matched, m, bt, bc, dep_keys)
    assert len(attrs) == len(nodes), f"net_node_attrs {len(attrs)} rows != {len(nodes)} orgs"
    assert attrs["org_id"].is_unique, "net_node_attrs.org_id is not unique"

    ml = build_matchlog(attrs)
    log.info("coverage: cnpj_root %d | in_ifdata %d | tcb %d | seg_type %d | "
             "is_digital_D %d | in_bank_chars %d | in_deposits_panel %d (of %d orgs)",
             int(attrs["cnpj_root"].notna().sum()), int(attrs["in_ifdata"].sum()),
             int(attrs["tcb"].notna().sum()), int(attrs["seg_type"].notna().sum()),
             int(attrs["is_digital_D"].notna().sum()), int(attrs["in_bank_chars"].sum()),
             int(attrs["in_deposits_panel"].sum()), len(attrs))
    check_coverage(attrs, args.no_assert)

    atomic_write_outputs(attrs, PROC, "net_node_attrs",
                         sort_cols=["organisation", "org_id"], log=log)
    atomic_write_outputs(ml, PROC, "net_node_attrs_matchlog",
                         sort_cols=["route_ix"], log=log)
    log.info("done: net_node_attrs %d rows | net_node_attrs_matchlog %d rows",
             len(attrs), len(ml))

    # Payment-initiation usage panels. Downstream of the attrs (they classify by
    # seg_type / is_digital_D) and of net_edges_quarter, so they are built last
    # and written separately -- a failure here cannot corrupt the two panels above.
    usage, inst, summary = build_pi_panels(attrs)
    atomic_write_outputs(usage, PROC, "net_pi_usage_quarter",
                         sort_cols=["quarter", "side", "class_scheme", "class_value"],
                         log=log)
    atomic_write_outputs(inst, PROC, "net_pi_institutions",
                         sort_cols=["window", "side", "org_id"], log=log)
    atomic_write_outputs(summary, PROC, "net_pi_summary",
                         sort_cols=["metric", "window"], log=log)
    log.info("done: net_pi_usage_quarter %d rows | net_pi_institutions %d rows | "
             "net_pi_summary %d rows", len(usage), len(inst), len(summary))


if __name__ == "__main__":
    main()
