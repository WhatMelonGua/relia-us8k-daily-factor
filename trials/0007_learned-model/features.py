"""Shared event-level feature assembly for trials/0007.

Everything the three stages need, built once and cached:

* one row per filing with its session, item list, tone, event features and label
* the 768-d FinBERT embedding, aligned to the same row order, in a side .npy
* helpers for cumulative abnormal returns (CAR), which is how the kernel stage gets its
  statistical power back (see notes.md: single-day outcomes were the reason the first
  screening could not see anything).

Cached to data/processed/ so S0/S1/S2 do not each re-parse 12,691 filings.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocess import calendar, filings, labels, prices  # noqa: E402
from src.preprocess.features import tone  # noqa: E402

EVENTS = ROOT / "data/processed/events_train.parquet"
EMBEDDINGS = ROOT / "data/processed/events_train_emb.npy"
TRAIN_END = pd.Timestamp("2025-12-31")
HORIZONS = 20


def trading_days() -> pd.DatetimeIndex:
    days = prices.trading_days(prices.wide_adjclose()).index
    return days[days <= TRAIN_END]


def build_events(force: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per training filing: metadata, tone, event features, label."""
    if EVENTS.exists() and EMBEDDINGS.exists() and not force:
        return pd.read_parquet(EVENTS), np.load(EMBEDDINGS)

    days_all = prices.trading_days(prices.wide_adjclose()).index
    meta = filings.metadata("train")
    meta["session"] = calendar.sessions_of(meta["accepted"], days_all)
    meta = meta[meta["session"] <= TRAIN_END].reset_index(drop=True)

    # tone cache: index / sentiment / embeddings share a row order
    index, sentiment, embeddings = tone.load("train")
    toned = pd.concat(
        [index[["accession", "kind", "text_len"]].reset_index(drop=True),
         sentiment[["p_pos", "p_neg", "p_neu"]].reset_index(drop=True)],
        axis=1,
    )
    toned["emb_row"] = np.arange(len(toned))

    events = meta.merge(toned, on="accession", how="left", validate="one_to_one")
    missing = events["p_neg"].isna().sum()
    if missing:
        raise RuntimeError(f"{missing} filings have no tone row; rebuild the tone cache")

    # the label: sector-excess return of the session the filing maps to
    rets = labels.load()
    rets = rets[rets["date"] <= TRAIN_END]
    lookup = rets.set_index(["date", "ticker"])["ret_excess"]
    events["y"] = [lookup.get((s, t), np.nan) for s, t in zip(events["session"], events["ticker"])]

    # the reaction: sector-excess return of the *previous* session (ADR-002)
    position = {d: i for i, d in enumerate(days_all)}
    previous = {s: days_all[position[s] - 1] if position[s] > 0 else pd.NaT
                for s in events["session"].unique()}
    events["reaction"] = [lookup.get((previous[s], t), np.nan)
                          for s, t in zip(events["session"], events["ticker"])]
    events["abs_reaction"] = events["reaction"].abs()

    # simple structural features (derived from the raw item string so parquet stays flat)
    events["n_items"] = events["items"].map(lambda s: len(filings.item_list(s)))
    events["primary_item"] = events["items"].map(
        lambda s: (filings.item_list(s) or [""])[0])
    events["is_amendment"] = (events["form"] == "8-K/A").astype(int)
    events["is_exhibit"] = (events["kind"] == "exhibit").astype(int)
    events["log_chars"] = np.log1p(events["text_len"].fillna(0))

    events["year"] = events["session"].dt.year
    emb = embeddings[events["emb_row"].to_numpy()]
    events = events.drop(columns=["emb_row"])

    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(EVENTS, index=False)
    np.save(EMBEDDINGS, emb)
    return events, emb


def return_wide() -> pd.DataFrame:
    """``date x ticker`` matrix of sector-excess returns, restricted to the train window."""
    days = trading_days()
    rets = labels.load()
    return (rets[rets["date"] <= TRAIN_END]
            .pivot(index="date", columns="ticker", values="ret_excess")
            .reindex(days))


def car(events: pd.DataFrame, wide: pd.DataFrame, horizons: int = HORIZONS) -> np.ndarray:
    """Cumulative sector-excess return from the event's session over 1..horizons sessions.

    ``CAR_e(h) = sum of ret_excess[s_e .. s_e+h-1]``.  Estimating on the cumulative path
    and differencing afterwards is the event-study way to get more power out of the same
    data than 20 independent single-day estimates.
    """
    days = wide.index
    tickers = wide.columns
    cumulative = np.nancumsum(np.nan_to_num(wide.to_numpy(), nan=0.0), axis=0)
    row = days.get_indexer(pd.DatetimeIndex(events["session"]))
    col = tickers.get_indexer(events["ticker"].to_numpy())
    if (row < 0).any() or (col < 0).any():
        raise ValueError("event session or ticker missing from the return matrix")

    out = np.full((len(events), horizons), np.nan, dtype=np.float32)
    for h in range(1, horizons + 1):
        end = np.minimum(row + h - 1, len(days) - 1)
        start = row - 1
        after = cumulative[end, col]
        before = np.where(start >= 0, cumulative[np.maximum(start, 0), col], 0.0)
        out[:, h - 1] = after - before
    # mark rows without a full horizon as missing rather than truncated
    short = (row + horizons - 1) > (len(days) - 1)
    out[short] = np.nan
    return out


def day_clustered_mean(values: np.ndarray, days: pd.Series) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean and standard error of a per-event quantity, clustered by day.

    Cross-sectional correlation inside a day is the dominant dependency, so average within
    each day first and treat days as the independent units.
    """
    frame = pd.DataFrame(values)
    frame["day"] = days.to_numpy()
    per_day = frame.groupby("day").mean()
    mean = per_day.mean(axis=0).to_numpy()
    n_days = len(per_day)
    if n_days < 2:
        return mean, np.full_like(mean, np.nan), n_days
    se = per_day.std(axis=0, ddof=1).to_numpy() / np.sqrt(n_days)
    return mean, se, n_days
