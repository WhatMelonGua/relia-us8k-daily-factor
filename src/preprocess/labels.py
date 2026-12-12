"""Labels: close-to-close returns, stamped on the date you would decide.

``ret(d)`` is the return from d's close to the next session's close -- exactly what
``raw/score.py`` expects.  Because the factor for date d is decided at d's close, every
label is knowable at decision time.

Look-ahead discipline
---------------------
The matrix is *clipped before* the next-session shift, so labelling a date never reads a
close beyond ``end``.  For the training years that means the label of the last session
(2025-12-31) is unavailable -- it would need 2026-01-02's close -- and is dropped rather
than silently leaked.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import guard

RETURNS = Path("data/processed/returns.csv")

#: Scored periods, per the challenge brief.
PERIODS = {
    "train": ("2024-01-02", "2025-12-31"),
    "test": ("2026-01-02", "2026-11-30"),
}


def window(period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}; expected one of {tuple(PERIODS)}")
    start, end = PERIODS[period]
    return pd.Timestamp(start), pd.Timestamp(end)


def returns(wide: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Long ``date, ticker, ret`` frame.

    Parameters
    ----------
    wide
        ``date x ticker`` adjusted closes.
    start, end
        Clip the panel *first* so no close past ``end`` can enter a label.
    """
    cols = ["date", "ticker", "ret"]
    if end is not None:
        wide = wide.loc[wide.index <= pd.Timestamp(end)]
    if start is not None:
        wide = wide.loc[wide.index >= pd.Timestamp(start)]

    ret = wide.shift(-1) / wide - 1.0  # last row is NaN by construction
    long = ret.stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    return long.dropna(subset=["ret"])[cols].sort_values(["date", "ticker"]).reset_index(drop=True)


def sector_excess(long: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """``ret`` minus the mean of the ticker's sector, per day.  Mirrors score.py."""
    out = long.merge(sectors, on="ticker", how="left")
    missing = out["sector"].isna()
    if missing.any():
        raise ValueError(f"{missing.sum()} rows have no sector; check companies.csv")
    mean = out.groupby(["date", "sector"])["ret"].transform("mean")
    out["ret_excess"] = out["ret"] - mean
    return out


def write(df: pd.DataFrame, path: Path | str = RETURNS, allow_test: bool | None = None) -> Path:
    """Persist a returns table, refusing to write test-period dates by default."""
    guard.check(df["date"], what=f"returns written to {path}", allow_test=allow_test)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load(path: Path | str = RETURNS, allow_test: bool | None = None) -> pd.DataFrame:
    """Load a returns table, refusing to hand back test-period dates by default."""
    df = pd.read_csv(path, parse_dates=["date"])
    guard.check(df["date"], what=f"returns loaded from {path}", allow_test=allow_test)
    return df
