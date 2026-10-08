"""utils/paths.py — single source of truth for every data path in the
Open_Finance_Debt subproject.

Author: Pedro Feijo de Moraes

Mirrors the convention used by ``Egan_et_al_2025_Rep/utils/paths.py``: every
``scrape_*`` / ``panel_*`` script imports its data locations from here instead of
recomputing ``parents[...]`` inline. Move the data tree once, edit it once here,
and the whole pipeline follows.

Layout anchor
-------------
    OPEN_FINANCE = .../Open-Finance        repo grandparent (5 levels up)
    DATA_ROOT    = OPEN_FINANCE/Code/Open_Fin/Open_Finance_Debt
    RAW          = DATA_ROOT/raw           archived raw API responses (gitignored)
    PROCESSED    = DATA_ROOT/processed     tidy CSV / Parquet panels (gitignored)
    LOGS         = DATA_ROOT/logs          rotating run logs
    MANIFEST_DIR = RAW/_manifest           discovered endpoint manifest + HARs

The anchor can be overridden with the ``OPEN_FINANCE_ROOT`` environment variable
(useful on HPC / a different machine).

This is a SINGLE-project dataset, so it intentionally does not add a constant to
``Open-Finance/Code/of_paths.py`` (that file is only for data shared across more
than one subproject). We still import ``of_paths`` — best effort — so the anchor
and any future shared datasets resolve identically to the rest of the repo.

All values are :class:`pathlib.Path`.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Anchor
# ---------------------------------------------------------------------------
# utils/paths.py -> utils -> Open_Finance_Debt -> Open_Fin -> Code -> Open-Finance
_ENV_ROOT = os.environ.get("OPEN_FINANCE_ROOT", "").strip()
OPEN_FINANCE: Path = (
    Path(_ENV_ROOT).expanduser().resolve()
    if _ENV_ROOT
    else Path(__file__).resolve().parents[4]
)

CODE: Path      = OPEN_FINANCE / "Code"
DATA_ROOT: Path = CODE / "Open_Fin" / "Open_Finance_Debt"
RAW: Path       = DATA_ROOT / "raw"
PROCESSED: Path = DATA_ROOT / "processed"
LOGS: Path      = DATA_ROOT / "logs"
MANIFEST_DIR: Path = RAW / "_manifest"

# Best-effort import of the repo-wide shared config so the anchor (and any future
# shared datasets) resolve the same way as every other subproject. Falls back
# silently if of_paths isn't importable (e.g. a standalone checkout).
try:
    import sys as _sys
    _CODE_DIR = str(CODE)
    if _CODE_DIR not in _sys.path:
        _sys.path.insert(0, _CODE_DIR)
    import of_paths as _ofp  # noqa: F401
except Exception:
    _ofp = None


def ensure_dirs() -> None:
    """Create the subproject's data directories if they don't exist yet."""
    for d in (RAW, PROCESSED, LOGS, MANIFEST_DIR):
        d.mkdir(parents=True, exist_ok=True)


def data_root() -> str:
    """Backwards-compatible accessor: the shared data root (…/Open-Finance)."""
    return str(OPEN_FINANCE)


__all__ = [
    "OPEN_FINANCE", "CODE", "DATA_ROOT", "RAW", "PROCESSED", "LOGS",
    "MANIFEST_DIR", "ensure_dirs", "data_root",
]
