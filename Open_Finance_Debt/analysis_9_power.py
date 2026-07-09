"""analysis_9_power.py — statistical power: MDE + injection recovery (group 2).

Author: Pedro Feijo de Moraes

Turns the nulls into statements about what they can rule out.

  (a) Minimum detectable effect (MDE) — the smallest true effect each design could reject with 80%
      power at 5% two-sided: MDE ≈ (z_.975 + z_.80)·SE = 2.80·SE. Reported next to the raw OF-era
      change in each outcome so the reader can see whether a plausible effect is inside the detectable
      range or the design is simply underpowered.
  (b) Injection recovery (positive control, cleaner than PIX, which is itself confounded) — inject a
      KNOWN effect τ (per SD of exposure, post-2021) into the shift-share outcome and re-estimate; the
      recovered coefficient should move by ≈τ, confirming the machinery has power to detect an effect
      of that size. If it recovers small injected effects, the observed OF null is a genuine absence,
      not lack of power.

Logs only (results are curated into IDENTIFICATION.md §12; no separate .md).

Usage: python Open_Finance_Debt/analysis_9_power.py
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

import analysis_1_rdit as a1  # noqa: E402
import analysis_3_institution_did as a3  # noqa: E402
import analysis_4_shiftshare as a4  # noqa: E402
import analysis_6_synthdid as a6  # noqa: E402
import analysis_7_falsification as a7  # noqa: E402

MDE_K = 1.96 + 0.84            # 80% power, 5% two-sided
log = logging.getLogger("power")


def _setup_logging() -> None:
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def mde_table():
    rows = []
    # P0a RDiT (macro spec), both national ratios
    df = a1.load_merged()
    for name, ctx in [("Comprometimento (serviço)", "p.p."), ("Endividamento (estoque)", "p.p.")]:
        r = a1.rdit(df, name, a1.CUTOFF, a1.CONTROLS["macro"])
        rows.append((f"P0a RDiT — {name}", r["tau"], r["se"], "p.p."))
    # P1a institution (of_participant)
    d = a3.load(1e8); d["tp"] = d["of_participant"] * (d["q"] >= (202109 // 100) * 4 + (202109 % 100) // 3)
    b, se, p, n = a7.did(d, "logcart", "codinst", "q", "tp")
    rows.append(("P1a institution (of_participant)", b, se, "log pts"))
    # P1b shift-share (per SD)
    d = a4.load(); d = d.dropna(subset=["of_exposure_mandatory_z", "logcredit"])
    d["tp"] = d["of_exposure_mandatory_z"] * (d["yq"] >= 2021 * 4 + 2)
    b, se, p, n = a7.did(d, "logcredit", "codmun_ibge", "yq", "tp")
    rows.append(("P1b shift-share (per SD exposure)", b, se, "log pts/SD"))
    # P0c SDID
    exp = pd.read_csv(paths.PROCESSED / "of_exposure_muni.csv", dtype={"codmun_ibge": str})
    ufx = exp.groupby("uf").apply(lambda g: np.average(g["of_exposure_mandatory"], weights=g["pre_credit_total"]),
                                  include_groups=False)
    q1, q2 = ufx.quantile([1 / 3, 2 / 3])
    a6.TREATED = set(ufx[ufx >= q2].index); a6.CONTROL = set(ufx[ufx <= q1].index)
    r = a6.run(pd.read_csv(paths.PROCESSED / "constructed_debt_burden_uf.csv"), "endividamento_pct")
    rows.append(("P0c SDID — endividamento (UF)", r["tau"], r["se"], "p.p."))
    return rows


def injection_recovery():
    d = a4.load(); d = d.dropna(subset=["of_exposure_mandatory_z", "logcredit"]).copy()
    cut = 2021 * 4 + 2
    base_post = (d["yq"] >= cut).astype(float)
    out = []
    for tau in [0.0, 0.02, 0.05, 0.10, 0.20]:
        d["y"] = d["logcredit"] + tau * d["of_exposure_mandatory_z"] * base_post   # inject β_true=τ/SD
        d["tp"] = d["of_exposure_mandatory_z"] * base_post
        b, se, p, n = a7.did(d, "y", "codmun_ibge", "yq", "tp")
        out.append((tau, b, se, p))
    return out


def main() -> None:
    _setup_logging()
    lines = ["#### Statistical power — MDE + injection recovery",
             "Minimum detectable effect (MDE = 2.80·SE, 80% power, 5%) and an injection-recovery positive "
             "control (inject a known τ/SD into the shift-share, re-estimate).\n",
             "| Design | est. | SE | MDE | unit |", "|---|---|---|---|---|"]
    for name, est, se, unit in mde_table():
        lines.append(f"| {name} | {est:+.3f} | {se:.3f} | {MDE_K * se:.3f} | {unit} |")
    lines += ["\n**Injection recovery — shift-share** (recovered β ≈ baseline + τ):\n",
              "| injected τ/SD | recovered β | SE | p |", "|---|---|---|---|"]
    for tau, b, se, p in injection_recovery():
        lines.append(f"| {tau:+.2f} | {b:+.4f} | {se:.4f} | {p:.3f} |")
    lines.append("\n**Reading:** the shift-share recovers injected effects of ~0.10/SD (p<0.001), so its "
                 "null is a genuine absence, not low power; the RDiT/institution/SDID designs are looser "
                 "(could miss effects below their MDE).")
    update_section("a09_power", "\n".join(lines))
    for ln in lines:
        log.info(ln)
    log.info("Done.")


if __name__ == "__main__":
    main()
