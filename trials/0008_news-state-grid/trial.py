"""Trial 0008 -- does the news x company-state grid produce DIFFERENT drift shapes?

The retail-psychology framing says the same news means different things depending on the
company's condition: good news on a solid company should confirm, good news on a weak one
should pop and fade, bad news on a solid one should be overreaction and bounce, bad news on
a weak one should grind lower.

That is a statement about *shape*, not level, so the test is the cumulative excess path
CAR(1..20) per cell, with day-clustered standard errors, estimated separately on 2024 and
2025.  A cell only counts if the shape repeats across the two years.

Two state definitions are compared, as asked:
    price   trailing 12m return, volatility, drawdown -- defined for every name, but it
            overlaps momentum, so every result must be read net of that
    text    mean FinBERT p_neg over the company's PREVIOUS filings (window ends 7 sessions
            before the event) plus any hard distress item in the same window

Why the state window stops 7 sessions early: if both axes were read from the same filing,
"bad news x weak company" would just mean "this release complains a lot" and the cells stop
being independent.  Direction comes from the current filing, condition only from history.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
# Reuse trial 0007's feature assembly (event table + CAR).  Deliberate cross-trial reuse:
# if a third trial needs it, it graduates into src/preprocess per ADR-005.
sys.path.insert(0, str(HERE.parent / "0007_learned-model"))

import features as fx  # noqa: E402
from src.preprocess import prices  # noqa: E402

HORIZONS = (1, 3, 5, 10, 20)
LOOKBACK = 252
STATE_GAP = 7          # sessions excluded before the event
STATE_WINDOW = 180     # calendar days of history for the text state
DISTRESS_ITEMS = ("1.03", "2.05", "2.06", "3.01")
MIN_EVENTS_PER_DAY = 3


def price_state(events: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    """Trailing health score from prices: high = strong.  Uses data up to s-1 only."""
    close = prices.wide_adjclose().reindex(wide.index)
    days = close.index
    position = {d: i for i, d in enumerate(days)}
    rows = []
    for session, ticker in zip(events["session"], events["ticker"]):
        end = position[session] - 1
        start = end - LOOKBACK
        if end < LOOKBACK or start < 0 or ticker not in close.columns:
            rows.append((np.nan, np.nan, np.nan))
            continue
        series = close[ticker].to_numpy()[start:end + 1]
        if not np.isfinite(series).all():
            rows.append((np.nan, np.nan, np.nan))
            continue
        ret_12m = series[-1] / series[0] - 1.0
        daily = np.diff(series) / series[:-1]
        vol = float(np.std(daily, ddof=1))
        drawdown = float(series[-1] / series.max() - 1.0)
        rows.append((ret_12m, vol, drawdown))
    frame = pd.DataFrame(rows, columns=["ret_12m", "vol", "drawdown"], index=events.index)
    return frame


def text_state(events: pd.DataFrame) -> pd.Series:
    """Trailing negativity from the company's own earlier filings (no current one)."""
    frame = events[["ticker", "session", "p_neg", "items"]].copy()
    frame["session"] = pd.to_datetime(frame["session"])
    frame["has_distress"] = frame["items"].map(
        lambda s: float(any(code in s for code in DISTRESS_ITEMS)))

    neg_mean = pd.Series(np.nan, index=frame.index, dtype=float)
    neg_max = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, group in frame.groupby("ticker", sort=False):
        ordered = group.sort_values("session")
        sessions = ordered["session"].tolist()
        for position, session in enumerate(sessions):
            hi = position - STATE_GAP
            if hi <= 0:
                continue
            cutoff = session - pd.Timedelta(days=STATE_WINDOW)
            window = ordered.iloc[:hi]
            window = window[window["session"] >= cutoff]
            if window.empty:
                continue
            row = ordered.index[position]
            neg_mean.loc[row] = float(window["p_neg"].mean())
            neg_max.loc[row] = float(window["has_distress"].max())
    return pd.DataFrame({"hist_p_neg": neg_mean, "hist_distress": neg_max})


def zscore(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / (series.std() or 1.0)


def build_state(events: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    frame = events.copy()
    price = price_state(events, wide)
    frame = pd.concat([frame, price], axis=1)
    frame["state_price"] = (zscore(frame["ret_12m"].fillna(frame["ret_12m"].median()))
                            - zscore(frame["vol"].fillna(frame["vol"].median()))
                            + zscore(frame["drawdown"].fillna(frame["drawdown"].median())))

    text = text_state(events)
    frame = pd.concat([frame, text], axis=1)
    frame["state_text"] = (-zscore(frame["hist_p_neg"].fillna(frame["hist_p_neg"].median()))
                           - 0.5 * frame["hist_distress"].fillna(0.0))
    return frame


def car_by_cell(events, car, labels, mask, window) -> pd.DataFrame:
    """Mean CAR path per cell, day-clustered SE, inside one year."""
    keep = mask & (events["session"] >= pd.Timestamp(window[0])) & (events["session"] <= pd.Timestamp(window[1]))
    subset = events[keep]
    out = []
    for name in sorted(labels[keep].unique()):
        cell = subset[labels[keep] == name]
        if len(cell) < 100:
            continue
        values = car[keep][labels[keep] == name][:, [h - 1 for h in HORIZONS]]
        mean, se, n_days = fx.day_clustered_mean(values, cell["session"])
        row = {"cell": name, "n": int(len(cell)), "days": int(n_days)}
        for index, horizon in enumerate(HORIZONS):
            row[f"h{horizon}"] = round(float(mean[index]) * 100, 3)
            row[f"t{horizon}"] = (round(float(mean[index] / se[index]), 2)
                                  if np.isfinite(se[index]) and se[index] else None)
        out.append(row)
    return pd.DataFrame(out)


def summarise(frame: pd.DataFrame, name: str, events, car, labels, mask) -> pd.DataFrame:
    print(f"\n----- {name} -----")
    tables = []
    for year, window in (("2024", ("2024-01-01", "2024-12-31")),
                         ("2025", ("2025-01-01", "2025-12-31"))):
        table = car_by_cell(events, car, labels, mask, window)
        if table.empty:
            continue
        table.insert(0, "year", year)
        tables.append(table)
        columns = ["cell", "n", "days"] + [f"h{h}" for h in HORIZONS]
        print(f"\n  {year}   (values are mean CAR in %, 1..20 sessions after the event)")
        print(table[columns].to_string(index=False))
        tcols = ["cell", "n"] + [f"t{h}" for h in (1, 5, 10, 20)]
        print(table[tcols].to_string(index=False))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def causal_cut(values: pd.Series, sessions: pd.Series, window: str = "120D",
               min_periods: int = 20) -> np.ndarray:
    """Trailing median of the daily cross-sectional median, shifted one day.

    A fixed cut is tempting and wrong: the polarity distribution drifts between years, so a
    2024 median classifies 2025 very differently (bad|strong went from 1,526 events to 759
    in the first run) and the same cell stops meaning the same thing.  A trailing cut keeps
    the definition stationary and stays causal.
    """
    daily = (pd.DataFrame({"session": pd.to_datetime(sessions).to_numpy(), "value": values})
             .groupby("session")["value"].median().sort_index())
    trailing = daily.rolling(window, min_periods=min_periods).median().shift(1)
    return trailing.reindex(pd.DatetimeIndex(pd.to_datetime(sessions))).to_numpy()


def main() -> int:
    events, _ = fx.build_events()
    wide = fx.return_wide()
    car = fx.car(events, wide)
    events = build_state(events, wide)

    usable = np.isfinite(car[:, 0]) & events["y"].notna().to_numpy()
    print(f"events {len(events):,}  usable {usable.sum():,}")

    polarity = (events["p_pos"] - events["p_neg"]).astype(float)
    events["polarity"] = polarity

    cut_dir = causal_cut(polarity, events["session"])
    cut_price = causal_cut(events["state_price"], events["session"])
    cut_text = causal_cut(events["state_text"], events["session"])
    cut_reaction = causal_cut(events["reaction"].fillna(0.0), events["session"])

    known = usable & np.isfinite(cut_dir)
    print(f"usable with a causal cut: {known.sum():,}")

    direction = np.where(polarity.to_numpy() > cut_dir, "good", "bad")
    direction_reaction = np.where(events["reaction"].fillna(0.0).to_numpy() > cut_reaction,
                                  "up", "down")
    state_price = np.where(events["state_price"].to_numpy() > cut_price, "strong", "weak")
    state_text = np.where(events["state_text"].to_numpy() > cut_text, "solid", "shaky")

    results = {}
    combos = {
        "A direction=text  state=price": pd.Series(
            [f"{d}|{s}" for d, s in zip(direction, state_price)], index=events.index),
        "B direction=text  state=text": pd.Series(
            [f"{d}|{s}" for d, s in zip(direction, state_text)], index=events.index),
        "C direction=price state=price (control)": pd.Series(
            [f"{d}|{s}" for d, s in zip(direction_reaction, state_price)], index=events.index),
    }
    for name, labels in combos.items():
        results[name] = summarise(name, name, events, car, labels, known)

    for name, labels in combos.items():
        counts = labels[known].value_counts().sort_index().to_dict()
        print(f"\n{name}: cell sizes {counts}")

    (HERE / "curves.json").write_text(
        json.dumps({k: v.to_dict("records") for k, v in results.items()},
                   indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"\nwrote {HERE / 'curves.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
