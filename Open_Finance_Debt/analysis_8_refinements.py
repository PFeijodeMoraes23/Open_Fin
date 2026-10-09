"""analysis_8_refinements.py — sharper versions of the institution DiD (group 4).

Author: Pedro Feijo de Moraes

Two refinements of P1a (the others in the group do not apply to this data — see note):

  (a) Continuous OF-intensity dose-response — replace the binary of_participant flag with the
      institution's actual transactional-data participation share (of_mean_share_server, panel_8),
      standardized. Tests whether *more* OF data-sharing intensity maps to more credit.
  (b) Size-floor sensitivity — vary the PF-carteira floor of the estimation universe (R$10m…10bn)
      and report the of_participant DiD, to show the estimate's dependence on the comparison set.

NOT APPLICABLE here (documented, not run): a staggered-adoption / Callaway–Sant'Anna design and a
Goodman-Bacon decomposition both require *staggered* treatment timing, but OF has a common national
cutoff; and the per-institution onboarding series (competition_org_shares) only begins 2023, so it
cannot date the 2021 onboarding. A CNPJ-based (vs name-matched) treatment is also infeasible because
the legacy IF.Data panel is keyed by CodInst with no CNPJ.

Outputs (Drafts/Open_Fin/Open_Finance_Debt/analysis/): a8_refinements_results.md

Usage: python Open_Finance_Debt/analysis_8_refinements.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    ensure_module("linearmodels", __file__)
except Exception:
    pass
from utils import paths  # noqa: E402
from utils.report_section import update_section  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from linearmodels.panel import PanelOLS  # noqa: E402

import analysis_3_institution_did as a3  # noqa: E402
import analysis_7_falsification as a7  # noqa: E402 (reuse did() + _norm())

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
CUT = (202109 // 100) * 4 + (202109 % 100) // 3
log = logging.getLogger("refinements")


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def of_intensity_by_codinst():
    """Map each legacy institution (by name) to its OF transactional-data server share (panel_8)."""
    part = pd.read_csv(PROC / "of_participation_institution.csv")
    part = part.dropna(subset=["organisation"])
    orgs = [(a7._norm(o), float(v) if pd.notna(v) else 0.0)
            for o, v in zip(part["organisation"], part["of_mean_share_server"])]
    names = a3.load(0)[["codinst", "nome"]].drop_duplicates("codinst")
    def intensity(nome):
        nn = a7._norm(nome)
        hits = [v for o, v in orgs if o and (o in nn or nn in o)]
        return max(hits) if hits else 0.0
    names["of_intensity"] = names["nome"].map(intensity)
    return names.set_index("codinst")["of_intensity"]


def main() -> None:
    _setup_logging()
    lines = ["#### Institution-DiD refinements\n",
             "Outcome = log(PF carteira). Two-way FE, clustered by institution. See header for the "
             "refinements that do NOT apply to this data (staggered/Goodman-Bacon; CNPJ match).\n"]

    # (a) continuous dose-response
    d = a3.load(1e8)
    inten = of_intensity_by_codinst()
    d["of_int"] = d["codinst"].map(inten).fillna(0.0)
    sd = d["of_int"][d["of_int"] > 0].std()
    d["of_int_z"] = d["of_int"] / (sd if sd and sd > 0 else 1.0)     # per-SD-of-participants
    d["tp"] = d["of_int_z"] * (d["q"] >= CUT)
    b, se, p, n = a7.did(d, "logcart", "codinst", "q", "tp")
    lines.append("## (a) Continuous OF-intensity dose-response\n")
    lines.append("| Treatment | β (per SD intensity) | SE | p | n |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| of_intensity_z × post | {b:+.3f} | {se:.3f} | {p:.3f} | {n} |")

    # (b) size-floor sensitivity (binary of_participant)
    lines.append("\n## (b) Size-floor sensitivity (of_participant × post)\n")
    lines.append("| Floor (median PF carteira ≥) | β | SE | p | n inst |")
    lines.append("|---|---|---|---|---|")
    for floor in [1e7, 1e8, 1e9, 1e10]:
        df = a3.load(floor)
        df["tp"] = df["of_participant"] * (df["q"] >= CUT)
        b, se, p, n = a7.did(df, "logcart", "codinst", "q", "tp")
        lines.append(f"| R$ {floor:,.0f} | {b:+.3f} | {se:.3f} | {p:.3f} | {df['codinst'].nunique()} |")

    lines.append("\n**Reading:** given the falsification failures (analysis_7), these refinements are "
                 "confirmatory — a dose-response or floor-robust estimate is still the same confounded "
                 "cross-sectional variation, now shown (analysis_7) to fire at placebo dates and in the "
                 "OF-irrelevant credit book.")
    update_section("a08_refinements", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("updated IDENTIFICATION.md (a08_refinements)")
    log.info("Done.")


if __name__ == "__main__":
    main()
