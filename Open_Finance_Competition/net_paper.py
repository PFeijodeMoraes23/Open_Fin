"""net_paper.py — shared switches for the paper-facing outputs of the network pipeline.

Author: Pedro Feijo de Moraes

The working paper quotes NETWORK_OPFIN.md, and that report was last rendered on the pair
sample that ends 2026-06-26. The pair panels have since been extended (2026-07-31 as of
2026-08-29), while the attribute, outcome and gravity panels have not been re-run. So a
number or a figure taken from the panels as they stand can disagree with the text it
sits beside. Everything built FOR THE PAPER therefore goes through this module:

* `PAPER_ASOF` is the last network week of the paper text. `cut()` trims a pair-derived,
  time-grained frame to it; panels that carry their own scrape vintage (funnels,
  org-level success shares, endpoint mix, outcomes, gravity) are passed through
  `seen()` instead, which only records how far they run.
* The figure producers take `--paper`. Under it they draw the same figures without
  report-style text (suptitles, figure-level paragraphs, figure numbers, statistics in
  titles), from frames cut to `PAPER_ASOF`, into `figures/paper/` under the same file
  names. `txt()` picks the wording; `prepare()` strips figure-level text and picks the
  folder. Without `--paper` both are the identity, so the report figures and
  NETWORK_OPFIN.md do not move.
* `prepare()` and `number()` also keep a sidecar, `figures/paper/paper_figures.json`:
  for every paper figure, the panels behind it with the last period used, and any
  statistic that was taken out of a title or legend. `make_net_numbers.py` turns that
  file into the vintage note and into `net.fig.*` macros, so a number removed from an
  image is still quotable, and from the same run that drew the image.

Move `PAPER_ASOF` (or set NET_PAPER_ASOF) when the report is re-rendered on a later
sample; nothing else in the paper-facing scripts hard-codes the vintage.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd

PAPER_ASOF: str = os.environ.get("NET_PAPER_ASOF", "2026-06-26").strip()
SUBDIR = "paper"
SIDECAR = "paper_figures.json"

_ON = False
_PRODUCER = ""
_SEEN: dict[str, dict] = {}
_NUMBERS: dict[str, dict[str, str]] = {}

_PATTERNS = {
    "date": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    "quarter": re.compile(r"^\d{4}Q[1-4]$"),
    "month": re.compile(r"^\d{4}-\d{2}$"),
}


def asof_quarter() -> str:
    """Quarter label of `PAPER_ASOF`, in the panels' own form (2026Q2)."""
    d = pd.Timestamp(PAPER_ASOF)
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def asof_month() -> str:
    """Month label of `PAPER_ASOF`, in the panels' own form (2026-06)."""
    return PAPER_ASOF[:7]


def set_paper(on: bool, producer: str = "") -> None:
    """Switch the calling producer into (or out of) paper mode."""
    global _ON, _PRODUCER
    _ON = bool(on)
    _PRODUCER = producer


# The paper studies the transactional-data layer only (Pedro, 2026-11-19, Part I);
# payment initiation stays in the report. Paper outputs (the --paper figures and the
# paper table fragments) draw these phases; the report draws every phase.
PAPER_PHASES: tuple[str, ...] = ("transactional-data",)


def phases(all_phases) -> list[str]:
    """`all_phases` in the report; under --paper, only those in PAPER_PHASES."""
    return [p for p in all_phases if not _ON or p in PAPER_PHASES]


def is_paper() -> bool:
    return _ON


def txt(report: str, paper: str = "") -> str:
    """The report wording, or under --paper the plain one (default: no text at all)."""
    return paper if _ON else report


def _time_key(df: pd.DataFrame, col: str | None) -> tuple[str, pd.Series, pd.Series, str]:
    """(column, values as text, mask of rows that carry a period, last period allowed)."""
    if col is None:
        col = next((c for c in ("date", "quarter", "month") if c in df.columns), None)
        if col is None:
            raise KeyError("no date / quarter / month column to place the frame in time")
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        return col, s.dt.strftime("%Y-%m-%d"), s.notna(), PAPER_ASOF
    s = s.astype(str)
    for kind, vmax in (("date", PAPER_ASOF), ("quarter", asof_quarter()),
                       ("month", asof_month())):
        timed = s.str.match(_PATTERNS[kind])
        if timed.any():
            return col, s, timed, vmax
    raise ValueError(f"column {col!r} holds no date, quarter or month labels")


def cut(df: pd.DataFrame, name: str, col: str | None = None) -> pd.DataFrame:
    """Under --paper, the rows of a pair-derived frame dated at or before `PAPER_ASOF`.

    Rows whose key is not a period (the pooled "alltime" rows) are kept as they are:
    they cannot be cut, only recomputed, and the caller must not draw them as if they
    belonged to the paper sample. Outside paper mode the frame comes back untouched.
    """
    if not _ON:
        return df
    col, s, timed, vmax = _time_key(df, col)
    keep = ~timed | (s <= vmax)
    _SEEN[name] = {"last_used": str(s[timed & keep].max()),
                   "last_on_disk": str(s[timed].max()), "cut": bool((~keep).any())}
    return df[keep].reset_index(drop=True)


def seen(df: pd.DataFrame, name: str, col: str | None = None) -> pd.DataFrame:
    """Record how far a panel with its own vintage runs; never changes the frame."""
    if _ON:
        try:
            _, s, timed, _ = _time_key(df, col)
            last = str(s[timed].max())
        except (KeyError, ValueError):
            last = "not time-grained"
        _SEEN[name] = {"last_used": last, "last_on_disk": last, "cut": False}
    return df


def prepare(fig, report_dir: Path, fname: str,
            panels: tuple[str, ...] | list[str] = (), keep_texts: bool = False) -> Path:
    """Where to save `fname`, after making the figure fit for that destination.

    Without --paper this is `report_dir/fname` and the figure is not touched. Under
    --paper it is `report_dir/paper/fname`, and before returning it
      * removes the suptitle and every other text attached to the figure itself
        (footers, explanatory blocks) — shared axis labels set with supxlabel /
        supylabel stay, and `keep_texts=True` leaves all of it to the caller;
      * logs the panels behind the figure in the sidecar. `panels` names frames that
        went through `cut()` or `seen()`.
    Axes titles, legends and panel letters are the producer's to word through `txt()`.
    """
    if not _ON:
        return Path(report_dir) / fname
    if not keep_texts:
        keep = {getattr(fig, "_supxlabel", None), getattr(fig, "_supylabel", None)}
        for t in list(fig.texts):
            if t not in keep:
                t.remove()
        if getattr(fig, "_suptitle", None) is not None:
            fig._suptitle = None
    missing = [p for p in panels if p not in _SEEN]
    if missing:
        raise KeyError(f"{fname}: panels never passed through cut()/seen(): {missing}")
    out_dir = Path(report_dir) / SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    side = out_dir / SIDECAR
    doc = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
    doc[fname] = {"producer": _PRODUCER, "asof": PAPER_ASOF,
                  "panels": {p: _SEEN[p] for p in panels},
                  "numbers": _NUMBERS.pop(fname, {})}
    side.write_text(json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=True),
                    encoding="utf-8")
    return out_dir / fname


def number(fname: str, key: str, display: str) -> None:
    """Under --paper, keep a statistic taken out of a title or legend of `fname`.

    `key` is the macro key (net.fig.<n>.<quantity>[.<qualifier>]) and `display` the text
    as it should print. Call it before the figure is saved: `prepare()` writes what has
    been collected, and make_net_numbers.py turns it into macros.
    """
    if _ON:
        if not key.startswith("net.fig."):
            raise ValueError(f"figure statistics live under net.fig.*, got {key!r}")
        _NUMBERS.setdefault(fname, {})[key] = str(display)
