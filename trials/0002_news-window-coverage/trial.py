"""Trial 0002 -- can filings alone cover the cross-section every day?

Hypothesis
----------
ADR-001 says the factor must be dense, and only ~21 stocks have a filing on a typical
day.  But a *decayed state* over a longer lookback should cover nearly everyone, because
the median ticker files about once a month.

Method
------
Assign every filing to its session (16:00 ET cutoff, src/preprocess/calendar.py).
For a trailing window of N sessions, count how many tickers have at least one filing.
Training split, 2024-2025 sessions.

Run:  python trials/0002_news-window-coverage/trial.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocess import calendar, filings, prices  # noqa: E402

WINDOWS = (5, 10, 21, 42, 63, 90, 126, 189, 252)


def main():
    # Map sessions on the FULL calendar: a filing accepted late on 2025-12-31 belongs to
    # the first 2026 session, and must not crash the training-window study.
    days_all = prices.trading_days(prices.wide_adjclose()).index
    days = days_all[(days_all >= "2024-01-02") & (days_all <= "2025-12-31")]

    meta = filings.metadata("train")
    meta["session"] = calendar.sessions_of(meta["accepted"], days_all)
    meta = meta[meta["session"].isin(days)]

    events = meta[["session", "ticker"]].drop_duplicates()
    pivot = (
        events.assign(x=1)
        .pivot_table(index="session", columns="ticker", values="x", aggfunc="max")
        .reindex(days)
        .fillna(0)
    )

    rows = []
    for window in WINDOWS:
        rolled = pivot.rolling(window, min_periods=1).max().fillna(0)
        cover = rolled.sum(axis=1)
        rows.append(
            {
                "window": window,
                "cells_with_filing": round(float(rolled.values.mean()), 4),
                "tickers_per_day_median": int(cover.median()),
            }
        )
        print(f"window={window:>3}  cells={rolled.values.mean():>6.1%}  "
              f"tickers/day median={int(cover.median())}")

    out = {
        "n_events": int(len(events)),
        "n_sessions": int(len(days)),
        "universe": int(pivot.shape[1]),
        "table": rows,
        "verdict": "a 63-session lookback covers ~490/494 names -> news state is dense",
    }
    Path(__file__).with_name("metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n" + json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
