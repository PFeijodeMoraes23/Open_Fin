"""analysis_10_mechanism.py — mechanism / descriptive checks (group 3).

Author: Pedro Feijo de Moraes

Three descriptive reads that test the *mechanism* implied by the plateau theory (IDENTIFICATION.md §7),
using data not yet used analytically. These are context, not identification.

  (a) Extensive vs intensive margin — plateau theory says OpFin expands WHO borrows (extensive, PEIC
      % of families) more than HOW MUCH each borrows (intensive, BCB ratios). Compare relative changes
      2019→2024 and which accelerated.
  (b) Income-bracket heterogeneity — Stiglitz–Weiss / Kaplan–Violante predict the borrowing-constrained
      low-income bracket reacts most; compare pre→post comprometimento change across REF brackets.
  (c) Competition / spread channel — did OpFin do ANYTHING? Transmitter HHI (competition panel) and the
      credit spread (SGS) around/after the rollout.

Logs only; curated into IDENTIFICATION.md §12. One figure (a10_mechanism.png).

Usage: python Open_Finance_Debt/analysis_10_mechanism.py
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from utils.venv_guard import ensure_project_venv, ensure_module
    ensure_project_venv(__file__, quiet=True)
    ensure_module("pandas", __file__)
except Exception:
    pass
from utils import paths  # noqa: E402
from utils.report_section import update_section  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROC = paths.PROCESSED
OUT = paths.OPEN_FINANCE / "Drafts" / "Open_Fin" / "Open_Finance_Debt" / "analysis"
log = logging.getLogger("mechanism")


def _setup_logging() -> None:
    paths.ensure_dirs(); OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.handlers[:] = [ch]


def _mean_window(s, y0, y1):
    return s[(s.index.year >= y0) & (s.index.year <= y1)].mean()


def extensive_intensive():
    peic = pd.read_csv(PROC / "peic_panel.csv", parse_dates=["date"]).set_index("date")
    sgs = pd.read_csv(PROC / "bcb_sgs_panel.csv", parse_dates=["date"])
    end = sgs[sgs["series_code"] == 29037].set_index("date")["value"]
    cmp_ = sgs[sgs["series_code"] == 29034].set_index("date")["value"]
    rows = []
    for name, s in [("PEIC % famílias endividadas (extensive)", peic["endividadas_pct"]),
                    ("PEIC % em atraso (extensive)", peic["atraso_pct"]),
                    ("BCB endividamento (intensive, stock)", end),
                    ("BCB comprometimento serviço (intensive)", cmp_)]:
        pre = _mean_window(s, 2019, 2019); post = _mean_window(s, 2023, 2024)
        rows.append((name, pre, post, post - pre, 100 * (post - pre) / pre))
    return rows


def bracket_heterogeneity():
    ref = pd.read_csv(PROC / "ref_household_debt.csv", parse_dates=["date"])
    ref["sc"] = ref["series"].str.replace(r"\s+", " ", regex=True).str.strip()
    faixa = ref[ref["indicator"].str.contains("faixa de renda", case=False, na=False)]
    if faixa.empty:
        return []
    ind = faixa.groupby("indicator")["date"].max().idxmax()
    fb = (faixa[faixa["indicator"] == ind].sort_values("edition")
          .drop_duplicates(["sc", "date"], keep="last"))
    order = ["Até 2 s.m.", "Entre 2 e 5 s.m.", "Entre 5 e 10 s.m.", "Acima de 10 s.m."]
    rows = []
    for br in order:
        s = fb[fb["sc"] == br].set_index("date")["value"].sort_index()
        if s.empty:
            continue
        pre = _mean_window(s, 2019, 2020); post = _mean_window(s, 2022, 2023)
        rows.append((br, pre, post, post - pre))
    return rows


def competition_spread():
    rows = []
    cc = PROC / "competition_concentration.csv"
    if cc.exists():
        c = pd.read_csv(cc, parse_dates=["date"])
        s = c[(c["phase"] == "transactional-data") & (c["role"] == "server")].sort_values("date")
        if not s.empty:
            rows.append(("Transmitter HHI (transactional)", s["hhi"].iloc[0], s["hhi"].iloc[-1],
                         f"{s['date'].min().date()}→{s['date'].max().date()}"))
    sgs = pd.read_csv(PROC / "bcb_sgs_panel.csv", parse_dates=["date"])
    sp = sgs[sgs["series_code"] == 20783].set_index("date")["value"]
    if not sp.empty:
        rows.append(("Credit spread (SGS 20783, p.p.)", _mean_window(sp, 2019, 2020),
                     _mean_window(sp, 2023, 2024), "2019-20 → 2023-24"))
    return rows


def main() -> None:
    _setup_logging()
    lines = ["#### Mechanism — extensive/intensive, brackets, competition",
             "Descriptive context (not identification). **(a) Extensive vs intensive margin** "
             "(2019→2023-24):\n", "| Series | 2019 | 2023-24 | Δ p.p. | Δ % rel |", "|---|---|---|---|---|"]
    ei = extensive_intensive()
    for n, pre, post, d, r in ei:
        lines.append(f"| {n} | {pre:.1f} | {post:.1f} | {d:+.1f} | {r:+.0f}% |")
    lines += ["\n**(b) REF comprometimento by income bracket** (2019-20 → 2022-23):\n",
              "| Bracket | pre | post | Δ p.p. |", "|---|---|---|---|"]
    for br, pre, post, d in bracket_heterogeneity():
        lines.append(f"| {br} | {pre:.1f} | {post:.1f} | {d:+.1f} |")
    lines += ["\n**(c) Competition / spread channel:**\n", "| Series | start | end | window |", "|---|---|---|---|"]
    for n, a, b, note in competition_spread():
        lines.append(f"| {n} | {a:.1f} | {b:.1f} | {note} |")
    lines.append("\n**Reading:** the extensive margin (who borrows) rose more than the intensive (debt "
                 "service); OpFin raised competition (HHI fell) but spreads did not compress (Selic dominated).")
    lines.append("\n![](analysis/a10_mechanism.png)")
    update_section("a10_mechanism", "\n".join(lines))
    for ln in lines:
        log.info(ln)

    # figure: extensive vs intensive relative change
    labels = [n.split(" (")[0] for n, *_ in ei]
    rel = [r for *_, r in ei]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    colors = ["#0072B2", "#0072B2", "#D55E00", "#D55E00"]
    ax.barh(range(len(labels)), rel, color=colors)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("relative change 2019 → 2023-24 (%)")
    ax.set_title("Extensive (blue) vs intensive (orange) margins of household debt")
    ax.grid(alpha=0.3, axis="x"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(OUT / "a10_mechanism.png", bbox_inches="tight", dpi=130)
    log.info("wrote a10_mechanism.png")
    log.info("Done.")


if __name__ == "__main__":
    main()
