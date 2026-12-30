"""CSV tables kept in the repo. Small enough for git, readable in any diff."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:  # a zero-byte or header-less file
        return pd.DataFrame()


def upsert(path: Path, rows: list[dict], keys: list[str]) -> int:
    """Insert or update rows by key; newer values win. Returns how many keys were new."""
    if not rows:
        return 0
    new = pd.DataFrame(rows)
    old = load(path)
    if old.empty:
        merged = new.drop_duplicates(subset=keys, keep="last")
        added = len(merged)
    else:
        # Compare keys as strings so ints read back from CSV match freshly fetched ints.
        def key_series(df: pd.DataFrame) -> pd.Series:
            return df[keys].astype(str).agg("|".join, axis=1)

        added = int((~key_series(new).isin(set(key_series(old)))).sum())
        merged = pd.concat([old, new], ignore_index=True)
        merged = merged.drop_duplicates(subset=keys, keep="last")
    merged = merged.sort_values(keys).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
    return added


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)
