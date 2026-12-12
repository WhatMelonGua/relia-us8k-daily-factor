"""Session mapping under the 16:00 New York cutoff (ADR-002).

This module is the whole timing contract of the challenge, so it is pure: the trading
calendar is passed in, nothing is read from disk, nothing is cached.

The rule
--------
A factor value for date ``d`` may use only filings accepted *before 16:00 New York time
on d*, and prices no later than d's close.  So a filing belongs to the first trading
session whose 16:00 ET cutoff is strictly after its ``accepted`` timestamp:

    accepted (ET)            session
    ---------------------    ---------------------------
    2024-01-23 06:35  (pre)  2024-01-23   same day
    2024-01-23 15:59        2024-01-23   same day
    2024-01-23 16:00        2024-01-24   next session (not "before")
    2024-01-23 16:30        2024-01-24
    Saturday 10:00            next Monday
    Friday 17:00              next Monday

Consequence worth remembering (ADR-002): whenever you may use a filing, its first-day
reaction is already inside that day's close.  The predictable part is post-event drift,
never the announcement-day gap.
"""
from __future__ import annotations

import pandas as pd

NEW_YORK = "America/New_York"
CUTOFF_HOUR = 16  # 16:00 ET is the boundary; "before 16:00" is the legal window


def to_new_york(accepted) -> pd.Timestamp:
    """Parse an ``accepted`` timestamp (any tz, usually UTC with a Z) into New York time."""
    ts = pd.Timestamp(accepted)
    if ts.tzinfo is None:
        # SEC timestamps are UTC; treat naive input as UTC rather than local time.
        ts = ts.tz_localize("UTC")
    return ts.tz_convert(NEW_YORK)


def cutoff_day(accepted) -> pd.Timestamp:
    """The naive calendar date whose 16:00 ET cutoff governs this filing.

    A filing at or after 16:00 ET rolls forward to the next calendar day; the weekly
    roll-forward to a trading day happens later, in :func:`session_of`.
    """
    et = to_new_york(accepted)
    day = et.normalize()
    if et >= day + pd.Timedelta(hours=CUTOFF_HOUR):
        day = day + pd.Timedelta(days=1)
    return day.tz_localize(None)


def session_of(accepted, trading_days: pd.DatetimeIndex) -> pd.Timestamp:
    """First trading session that is allowed to see this filing."""
    day = cutoff_day(accepted)
    pos = trading_days.searchsorted(day, side="left")
    if pos >= len(trading_days):
        raise ValueError(
            f"filing accepted {accepted} maps to {day.date()}, after the last trading day "
            f"in the calendar ({trading_days[-1].date()}); extend the price panel."
        )
    return trading_days[pos]


def sessions_of(accepted: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Vectorised :func:`session_of` over a column of ``accepted`` timestamps."""
    return pd.Series(
        [session_of(ts, trading_days) for ts in accepted],
        index=accepted.index,
        name="session",
        dtype="datetime64[ns]",
    )


def usable_at(accepted, date, trading_days: pd.DatetimeIndex) -> bool:
    """Could a factor value for ``date`` legally use this filing?  (Convenience for tests.)"""
    return session_of(accepted, trading_days) <= pd.Timestamp(date)
