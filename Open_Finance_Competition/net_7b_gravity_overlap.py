"""net_7b_gravity_overlap.py — customer overlap as a robustness table (Part E2).

Author: Pedro Feijo de Moraes

Re-estimates the headline extensive margin (LPM with transmitter and receiver fixed
effects) and its PPML intensive margin on the dyads between brick-and-mortar commercial
banks for which customer overlap is defined (net_9_overlap.py), adding the two overlap
covariates. Rescoped by Pedro on 2026-11-18 (Q-E2): a robustness table on bank-to-bank
dyads, not a five-column table for the whole network.

    column 1  DYAD_X
    column 2  DYAD_X + logC_z
    column 3  DYAD_X + O_z
    column 4  DYAD_X + logC_z + O_z

Every estimator, the two-way clustering and the bootstrap (999 replications, the larger
of the transmitter- and receiver-clustered restricted wild cluster p-values) come from
net_7_gravity.py, unchanged. Covariates of DYAD_X that are constant on the sample are
dropped before estimation and logged. logC_z and O_z are standardized on the estimation
sample.

Checks: column 1 on the full universe, not reported, reproduces the stored headline of
net_gravity_results (lpm_fe, td). Output `net_gravity_overlap_results` with the column set
of `net_gravity_results`. A JSON of the reply-only diagnostics is written beside it.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import net_7_gravity as g7  # noqa: E402   (main() is behind the __main__ guard)
from utils.of_shards import atomic_write_outputs  # noqa: E402

PROC = g7.PROC
FE2 = "transmitter_id + receiver_id"
log = logging.getLogger("net_7b_gravity_overlap")
SPECS = [("c1", []), ("c2", ["logC_z"]), ("c3", ["O_z"]), ("c4", ["logC_z", "O_z"])]


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def _within(df: pd.DataFrame, col: str, iters: int = 500) -> float:
    """Variance of `col` after removing transmitter and receiver means (two-way within)."""
    v = df[col].astype(float).to_numpy().copy()
    tx, rx = df["transmitter_id"].to_numpy(), df["receiver_id"].to_numpy()
    for _ in range(iters):
        v -= pd.Series(v).groupby(tx).transform("mean").to_numpy()
        v -= pd.Series(v).groupby(rx).transform("mean").to_numpy()
    return float(np.var(v))


def _run(sample_name: str, frame: pd.DataFrame, xbase: list[str],
         skip_boot: bool) -> list[dict]:
    rows: list[dict] = []
    for col, extra in SPECS:
        x = xbase + extra
        boot_terms = [t for t in x if not t.endswith("_miss")]
        rows += g7.run_spec(block="overlap_lpm", spec=f"overlap_{col}", sample=sample_name,
                            kind="ols", ycol="tie", outcome="tie", xcols=x, fe=FE2,
                            frame=frame, boot_terms=boot_terms,
                            boot_fe=("transmitter_id", "receiver_id"),
                            skip_boot=skip_boot)
        rows += g7.run_spec(block="overlap_ppml", spec=f"overlap_{col}", sample=sample_name,
                            kind="pois", ycol="total_adj_m", outcome="total_adj", xcols=x,
                            fe=FE2, frame=frame)
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")
    g7.log.setLevel(logging.WARNING)
    dy = g7._load("net_dyads")
    est = g7.make_estimation_frame(dy, g7.TD)
    ov = g7._load("net_dyad_overlap")[["transmitter_id", "receiver_id", "overlap_defined",
                                        "reason_missing", "C", "logC", "O"]]
    est = est.merge(ov, on=["transmitter_id", "receiver_id"], how="left",
                    validate="one_to_one")
    assert est["overlap_defined"].notna().all(), "dyads without an overlap row"

    # check: column 1 on the full universe reproduces the stored headline
    full = g7.run_spec(block="check", spec="lpm_fe", sample="td", kind="ols", ycol="tie",
                       outcome="tie", xcols=g7.DYAD_X, fe=FE2, frame=est, skip_boot=True)
    stored = g7._load("net_gravity_results")
    st = stored[(stored["spec"] == "lpm_fe") & (stored["sample"] == "td")].set_index("term")
    gap = max(abs(r["beta"] - float(st.loc[r["term"], "beta"])) for r in full)
    assert gap < 1e-9, f"column 1 on the full universe differs from the headline by {gap}"
    log.info("check: column 1 on the full universe reproduces the stored headline "
             "(max |beta gap| %.2e over %d terms)", gap, len(full))

    defined = est[est["overlap_defined"].astype(bool)].copy()
    bank = defined[defined["both_bank"].fillna(0).astype(float) == 1].copy()
    out_rows: list[dict] = []
    diag: dict = {}
    for name, frame in (("bank_bank", bank), ("defined_all", defined)):
        frame = frame.reset_index(drop=True)
        frame["logC_z"], frame["O_z"] = _z(frame["logC"]), _z(frame["O"])
        dropped = [c for c in g7.DYAD_X if frame[c].nunique(dropna=False) <= 1]
        xbase = [c for c in g7.DYAD_X if c not in dropped]
        log.info("%s: %d dyads, %d ties; constant covariates dropped: %s", name, len(frame),
                 int(frame["tie"].sum()), dropped)
        rows = _run(name, frame, xbase, skip_boot=(name != "bank_bank"))
        out_rows += rows
        diag[name] = {
            "dyads": int(len(frame)), "realized": int(frame["tie"].sum()),
            "realized_share": float(frame["tie"].mean()),
            "tx": int(frame["transmitter_id"].nunique()),
            "rx": int(frame["receiver_id"].nunique()),
            "dropped_constant": dropped,
            "corr_logC_size_prod": float(frame["logC_z"].corr(frame["size_prod_z"])),
            "within_var_logC_z": _within(frame, "logC_z"),
            "within_var_O_z": _within(frame, "O_z"),
            "corr_logC_O": float(frame["logC_z"].corr(frame["O_z"])),
        }
        if abs(diag[name]["corr_logC_size_prod"]) > 0.9:
            log.warning("%s: corr(logC_z, size_prod_z) = %.3f is above 0.9", name,
                        diag[name]["corr_logC_size_prod"])

    res = pd.DataFrame(out_rows)
    res = res[[c for c in stored.columns if c in res.columns]]
    atomic_write_outputs(res, PROC, "net_gravity_overlap_results",
                         sort_cols=["block", "spec", "sample", "term"], log=log)
    (PROC / "net_gravity_overlap_diagnostics.json").write_text(
        json.dumps(diag, indent=1, sort_keys=True), encoding="utf-8")
    log.info("diagnostics: %s", json.dumps(diag))


if __name__ == "__main__":
    main()
