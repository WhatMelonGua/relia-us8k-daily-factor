"""Trial 0014 -- is the skip period special, or was 21 just lucky?

Plain 12-month momentum scored 0.0276/0.0234; skipping the most recent month scored
0.0317/0.0256 in both years.  A gain that size from one parameter invites the obvious
question: is 21 sessions a plateau or a spike?  Sweep it, keep the news weight fixed at the
trial-0013 value, and require the same "better in both years" standard before adopting.

    python trials/0014_skip-sweep/run.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


zoo = load("trial0011", HERE.parent / "0011_price-zoo/run.py")
combine = load("trial0010", HERE.parent / "0010_combine/run.py")

from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}
SKIPS = (0, 5, 10, 15, 21, 31, 42)
LAMBDAS = (0.0, 0.5)
END = pd.Timestamp("2025-12-31")


def score_both(frame, ret_table, sectors) -> dict:
    out = {}
    for year, window in YEARS.items():
        subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                       (frame["date"] <= pd.Timestamp(window[1]))]
        result = evaluate.score(subset[["date", "ticker", "value"]], ret_table, sectors)
        out[year] = result["score (mean daily rank IC)"]
        out[f"stab_{year}"] = result["stability (mean / st. dev. of daily IC)"]
    return out


def main() -> int:
    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors_df = filings.companies()
    sector_map = dict(zip(sectors_df["ticker"], sectors_df["sector"]))
    universe = rets[["date", "ticker"]].drop_duplicates()

    close = prices.trading_days(prices.wide_adjclose()).loc[:END]

    events, _ = combine.fx.build_events()
    events["news"] = combine.gbm_scores(events)
    news = events.dropna(subset=["news"])[["session", "ticker", "news"]].rename(
        columns={"session": "date", "news": "value"})
    news = universe.merge(news, on=["date", "ticker"], how="left")
    news["value"] = news["value"].fillna(0.0)
    news = combine.zscore_by_day(news)[["date", "ticker", "value"]].rename(
        columns={"value": "news"})

    rows = []
    for skip in SKIPS:
        wide = close.shift(skip) / close.shift(252) - 1.0
        base = zoo.to_long(wide, "value").dropna()
        grouped = base.groupby("date")["value"]
        base["value"] = ((base["value"] - grouped.transform("mean")) /
                         grouped.transform("std").replace(0, np.nan))
        base = base.dropna().rename(columns={"value": "base"})
        merged = base.merge(news, on=["date", "ticker"], how="outer")
        merged["base"] = merged["base"].fillna(0.0)
        merged["news"] = merged["news"].fillna(0.0)
        for lam in LAMBDAS:
            frame = merged.assign(value=merged["base"] + lam * merged["news"])
            result = score_both(frame, ret_table, sector_map)
            rows.append({"skip": skip, "lambda": lam, **result})
            print(f"  skip={skip:<3} lambda={lam:<4} 2024 {result['2024']:+.5f} "
                  f"2025 {result['2025']:+.5f}  stab {result['stab_2024']:+.3f}/"
                  f"{result['stab_2025']:+.3f}")

    table = pd.DataFrame(rows)
    table["weaker"] = table[["2024", "2025"]].min(axis=1)
    print("\n" + table.round(5).to_string(index=False))
    best = table.loc[table["weaker"].idxmax()]
    print(f"\nwinner: skip={int(best['skip'])} lambda={best['lambda']} -> "
          f"2024 {best['2024']:+.5f} / 2025 {best['2025']:+.5f}")

    (HERE / "metrics.json").write_text(json.dumps(
        {"table": rows, "best": best.to_dict()}, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
