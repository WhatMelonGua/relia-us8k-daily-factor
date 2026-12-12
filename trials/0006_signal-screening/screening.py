"""Signal screening harness.

Every candidate signal is measured three ways, because they answer different questions:

``event_ic``
    Rank IC between the signal and the next-day sector-excess return, computed **within the
    names that have an event that day** (median 21 names, minimum 8).  This is the raw
    quality of the signal: if it cannot order the event names, nothing downstream helps.

``sparse_ic``
    The official ``raw/score.py`` score of a factor that is the signal on event names and
    0 everywhere else.  This is what an event-only factor would actually score, and it is
    the check on ADR-001/ADR-007 (the ~0.23x dilution at k=21).

``dense_ic``
    The same signal decayed over a trailing window into a value for every ticker every day,
    i.e. the A layer as designed.  This is the number that decides whether a family is
    worth building.

Timing, once, for the whole file: the feature for a filing assigned to session ``s`` may
use data up to s's close (ADR-002).  So the *reaction* feature is the sector-excess return
of session ``s-1`` -- the move the news produced during session s -- never ``s``'s own
forward return, which is the outcome.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocess import calendar, filings, labels, prices

MIN_EVENTS = 8


# --------------------------------------------------------------------------- context
def trading_days() -> pd.DatetimeIndex:
    return prices.trading_days(prices.wide_adjclose()).index


def load_events(split: str = "train", days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Filings with their session, item list and primary item.

    Always map against the *full* calendar, then filter: a filing accepted late on
    2025-12-31 belongs to the first 2026 session, so mapping against a truncated calendar
    raises rather than silently dropping it.
    """
    full = trading_days()
    meta = filings.metadata(split)
    meta["session"] = calendar.sessions_of(meta["accepted"], full)
    if days is not None:
        meta = meta[meta["session"].isin(days)].reset_index(drop=True)
    meta["item_list"] = meta["items"].map(filings.item_list)
    meta["primary_item"] = meta["item_list"].map(lambda xs: xs[0] if xs else "")
    return meta


def load_outcomes() -> pd.DataFrame:
    """``date, ticker, ret, ret_excess`` -- the label, already sector-demeaned."""
    return labels.load()


def load_tone(split: str = "train") -> pd.DataFrame:
    index, sentiment, _ = tone_module().load(split)
    return index[["accession", "kind", "text_len"]].merge(sentiment, on="accession")


def tone_module():
    from src.preprocess.features import tone  # imported lazily: torch only if needed

    return tone


# ------------------------------------------------------------------------- ranking
def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared -- same convention as raw/score.py."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    # average tied groups
    sorted_vals = values[order]
    i = 0
    while i < len(sorted_vals):
        j = i
        while j + 1 < len(sorted_vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    denominator = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / denominator) if denominator else 0.0


def event_ic(panel: pd.DataFrame, outcomes: pd.DataFrame,
             start=None, end=None, min_events: int = MIN_EVENTS,
             horizon: int = 1, days: pd.DatetimeIndex | None = None) -> dict:
    """Mean daily rank IC among event names, plus a t-stat.

    ``panel`` is ``session, ticker, value``; the outcome is the sector-excess return
    stamped on the same session (next-day, close-to-close).

    ``horizon`` shifts the outcome forward: 1 is the very next day (the competition's
    one-day target), 2 is the day after that, and so on.  Because ``ret_excess[d]`` is the
    d-close to d+1-close return, the return over ``s+h-1 .. s+h`` is ``ret_excess[s+h-1]``.
    """
    if horizon > 1:
        days = trading_days() if days is None else days
        position = {d: i for i, d in enumerate(days)}
        shift = {}
        for session in pd.DatetimeIndex(panel["session"].unique()):
            target = position[session] + horizon - 1
            shift[session] = days[target] if target < len(days) else pd.NaT
        panel = panel.assign(session=panel["session"].map(shift)).dropna(subset=["session"])

    joined = panel.merge(
        outcomes[["date", "ticker", "ret_excess"]],
        left_on=["session", "ticker"], right_on=["date", "ticker"], how="inner",
    )
    if start is not None:
        joined = joined[joined["session"] >= pd.Timestamp(start)]
    if end is not None:
        joined = joined[joined["session"] <= pd.Timestamp(end)]

    ics, sizes = [], []
    for _, group in joined.groupby("session"):
        if len(group) < min_events:
            continue
        signal = group["value"].to_numpy(float)
        outcome = group["ret_excess"].to_numpy(float)
        if np.ptp(signal) == 0:
            continue
        ics.append(_corr(_rank(signal), _rank(outcome)))
        sizes.append(len(group))
    if not ics:
        return {"ic": None, "t": None, "days": 0, "mean_events": None}
    ics = np.asarray(ics)
    std = ics.std(ddof=1) if len(ics) > 1 else 0.0
    return {
        "ic": round(float(ics.mean()), 5),
        "t": round(float(ics.mean() / (std / np.sqrt(len(ics)))), 2) if std else None,
        "days": int(len(ics)),
        "mean_events": round(float(np.mean(sizes)), 1),
    }


def residualise(frame: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional residual of ``frame`` on ``base``, per day.

    Both sides are z-scored per day first, so the residual is "the part of the signal that
    is not the base factor".  This is the number that says whether a family adds anything
    to plain momentum instead of re-expressing it.
    """
    merged = frame.merge(base, on=["date", "ticker"], how="inner", suffixes=("", "_base"))
    if merged.empty:
        return merged.assign(value=[])
    out = []
    for _, group in merged.groupby("date", sort=False):
        y = group["value"].to_numpy(float)
        x = group["value_base"].to_numpy(float)
        y = (y - y.mean()) / (y.std() or 1.0)
        x = (x - x.mean()) / (x.std() or 1.0)
        variance = (x * x).sum()
        beta = float((x * y).sum() / variance) if variance else 0.0
        out.append(pd.DataFrame({"date": group["date"].values,
                                 "ticker": group["ticker"].values,
                                 "value": y - beta * x}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------- panels
def panel_from(events: pd.DataFrame, values: np.ndarray | pd.Series) -> pd.DataFrame:
    """Collapse to one value per (session, ticker); a ticker filing twice gets the mean."""
    frame = pd.DataFrame({
        "session": events["session"].to_numpy(),
        "ticker": events["ticker"].to_numpy(),
        "value": np.asarray(values, dtype=float),
    })
    return frame.dropna().groupby(["session", "ticker"], as_index=False)["value"].mean()


def reaction_panel(events: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Sector-excess return of session s-1: the move the news produced *during* s.

    Known at s's close, so it is a legal feature for a factor dated s (ADR-002).  Using
    ``s``'s own ``ret_excess`` instead would be the outcome itself -- the classic trap.
    """
    days = trading_days()
    position = {d: i for i, d in enumerate(days)}
    lookup = outcomes.set_index(["date", "ticker"])["ret_excess"]

    sessions = pd.DatetimeIndex(sorted(events["session"].unique()))
    previous = {s: days[position[s] - 1] if position[s] > 0 else pd.NaT for s in sessions}

    values = []
    for session, ticker in zip(events["session"], events["ticker"]):
        prev = previous.get(session, pd.NaT)
        values.append(lookup.get((prev, ticker), np.nan) if pd.notna(prev) else np.nan)
    return panel_from(events, np.asarray(values, dtype=float))


# ------------------------------------------------------------------------- factors
def dense_panel(panel: pd.DataFrame, days: pd.DatetimeIndex, halflife: float = 63.0) -> pd.DataFrame:
    """Exponentially decayed sum: one value per ticker per day (the A layer)."""
    wide = (panel.pivot_table(index="session", columns="ticker", values="value", aggfunc="mean")
            .reindex(days).fillna(0.0))
    decayed = wide.ewm(halflife=halflife, adjust=False).mean()
    long = decayed.stack().rename("value").reset_index()
    long.columns = ["date", "ticker", "value"]
    return long


def sparse_panel(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Signal on event names, **0 for every other name**, across the full universe.

    Filling the zeros matters: ``raw/score.py`` skips any day with fewer than 30 names, so
    a factor that simply omits non-event names gets scored on a biased subset of days
    (only the busiest ones).  A submission would carry the zeros, so the screening must
    too -- otherwise the "sparse" column measures the wrong thing.
    """
    frame = panel.rename(columns={"session": "date"})[["date", "ticker", "value"]]
    grid = universe[["date", "ticker"]].drop_duplicates()
    out = grid.merge(frame, on=["date", "ticker"], how="left")
    out["value"] = out["value"].fillna(0.0)
    return out
