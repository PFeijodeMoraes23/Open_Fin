"""utils/of_shards.py — shard checkpoint/resume + raw JSONL archiving for the
Phase-C bulk scrapers (scrape_20/21/22).

Author: Pedro Feijo de Moraes

A *shard* is one parquet (CSV fallback) under ``processed/_ofNN_parts/``; its
existence means every request behind it succeeded, so re-runs skip it — the
resume authority is the shard file, never the raw archive. Raw responses are
appended as JSONL per (script, phase, axis) under ``raw/of_panel/`` (one line
per request: key, payload, rows, fetched_at) instead of tens of thousands of
tiny files. Precedent: ``processed/_scr_parts/`` in panel_1.

Failure contract helpers: misses are recorded (never silently dropped — the
scrape_11 flaw) and flushed to ``<parts>/_misses.json`` for a retry pass;
final outputs go through :func:`atomic_write_outputs` (write ``.tmp`` then
``os.replace``) so a crash never leaves a half-overwritten panel.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import pandas as pd


class ShardStore:
    """Checkpointed shard writer/reader for one scraper."""

    def __init__(self, parts_dir: Path, raw_jsonl: Path | None = None, prefix: str = ""):
        self.parts_dir = Path(parts_dir)
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self.raw_jsonl = Path(raw_jsonl) if raw_jsonl else None
        if self.raw_jsonl:
            self.raw_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.misses: list[dict] = []

    # -- shard lifecycle ---------------------------------------------------- #
    def _base(self, key: str) -> Path:
        return self.parts_dir / f"{self.prefix}{key}"

    def done(self, key: str) -> bool:
        base = self._base(key)
        return base.with_suffix(".parquet").exists() or base.with_suffix(".csv").exists()

    def write(self, key: str, df: pd.DataFrame, raw_records: list[dict] | None = None) -> Path:
        """Persist a completed shard (parquet, CSV fallback) + append raw JSONL.

        Zero-row frames are written too — an empty shard still marks the work
        as done (e.g. a silent bilateral pair)."""
        if raw_records and self.raw_jsonl:
            stamp = dt.datetime.now().isoformat(timespec="seconds")
            with self.raw_jsonl.open("a", encoding="utf-8") as fh:
                for rec in raw_records:
                    fh.write(json.dumps({"key": key, "fetched_at": stamp, **rec},
                                        ensure_ascii=False, default=str) + "\n")
        base = self._base(key)
        tmp = base.with_suffix(".tmp")
        try:
            df.to_parquet(tmp, index=False)
            final = base.with_suffix(".parquet")
        except Exception:
            df.to_csv(tmp, index=False, encoding="utf-8")
            final = base.with_suffix(".csv")
        os.replace(tmp, final)
        return final

    def load_all(self, pattern: str = "*") -> pd.DataFrame:
        """Concatenate every matching shard (parquet + CSV), sorted by name."""
        frames = []
        for p in sorted(self.parts_dir.glob(f"{self.prefix}{pattern}.parquet")):
            frames.append(pd.read_parquet(p))
        for p in sorted(self.parts_dir.glob(f"{self.prefix}{pattern}.csv")):
            if p.name != "_misses.csv":
                frames.append(pd.read_csv(p))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def clear(self, pattern: str = "*") -> int:
        """Delete matching shards (used by --fresh). Returns the count removed."""
        n = 0
        for suffix in (".parquet", ".csv", ".tmp"):
            for p in self.parts_dir.glob(f"{self.prefix}{pattern}{suffix}"):
                p.unlink()
                n += 1
        return n

    # -- miss tracking ------------------------------------------------------ #
    def record_miss(self, key: str, payload: dict, err: str) -> None:
        self.misses.append({"key": key, "payload": payload, "error": err})

    def flush_misses(self) -> int:
        """Persist outstanding misses to _misses.json; returns their count."""
        path = self.parts_dir / "_misses.json"
        if self.misses:
            path.write_text(json.dumps(self.misses, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        elif path.exists():
            path.unlink()
        return len(self.misses)


def atomic_write_outputs(df: pd.DataFrame, processed_dir: Path, name: str,
                         sort_cols: list[str], log=None,
                         backup_suffix: str | None = None) -> None:
    """Write processed/<name>.csv (+ .parquet, best-effort) via .tmp + os.replace.

    When ``backup_suffix`` is given and <name>.csv already exists without a
    backup, the pre-existing file is copied to <name>.<backup_suffix>.csv first
    (one-time preservation of the pre-Phase-C panels for the consistency check).
    """
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(sort_cols).reset_index(drop=True)

    csv_path = processed_dir / f"{name}.csv"
    if backup_suffix and csv_path.exists():
        backup = processed_dir / f"{name}.{backup_suffix}.csv"
        if not backup.exists():
            backup.write_bytes(csv_path.read_bytes())
            if log:
                log.info("backed up pre-existing %s -> %s", csv_path.name, backup.name)

    tmp = processed_dir / f"{name}.csv.tmp"
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, csv_path)
    try:
        ptmp = processed_dir / f"{name}.parquet.tmp"
        df.to_parquet(ptmp, index=False)
        os.replace(ptmp, processed_dir / f"{name}.parquet")
    except Exception as exc:                                   # house style: parquet best-effort
        if log:
            log.warning("parquet write failed for %s: %s", name, exc)
    if log:
        log.info("wrote %s (%d rows) -> %s", name, len(df), csv_path)


__all__ = ["ShardStore", "atomic_write_outputs"]
