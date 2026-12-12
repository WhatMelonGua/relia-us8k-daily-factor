"""Trial 0013 -- last squeeze on the base, then freeze.

12-1 momentum already lifted the composite to 0.0307/0.0272.  Three refinements are cheap
to test and each has a reason:

* **sector-relative**: the scorer ranks within sector after demeaning, so a factor already
  expressed relative to its sector may rank better than an absolute one.
* **risk-adjusted**: 12-1 divided by realised volatility -- the standard way to stop a
  single high-vol name dominating the top of the ranking.
* **rank instead of z**: the metric is rank-based; feeding ranks may be more aligned than
  feeding z-scores when the distribution is skewed.

Guard rails stay the same: both years, same sign, and the winner must not buy its 2025
result by hurting 2024.

    python trials/0013_base-variants/run.py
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
LAMBDAS = (0.5, 0.625, 0.75, 0.875, 1.0)
END = pd.Timestamp("2025-12-31")


def sector_demean(frame: pd.DataFrame, sectors: dict) -> pd.DataFrame:
    out = frame.copy()
    out["sector"] = out["ticker"].map(sectors)
    mean = out.groupby(["date", "sector"])["value"].transform("mean")
    out["value"] = out["value"] - mean
    return out[["date", "ticker", "value"]]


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

    features = zoo.price_features()
    mom = zoo.to_long(features["mom12_1"], "mom").dropna()
    vol = zoo.to_long(features["vol_252"], "neg_vol").dropna()
    close = prices.trading_days(prices.wide_adjclose()).loc[:END]
    mom_abs = mom.merge(vol, on=["date", "ticker"])

    variants = {
        "mom12_1": mom[["date", "ticker", "mom"]].rename(columns={"mom": "value"}),
        "mom12_1_sector": sector_demean(
            mom[["date", "ticker", "mom"]].rename(columns={"mom": "value"}), sector_map),
        "mom12_1_riskadj": mom_abs.assign(
            value=mom_abs["mom"] / (-mom_abs["neg_vol"]).replace(0, np.nan)
        )[["date", "ticker", "value"]],
    }

    overlay_events, _ = combine.fx.build_events()
    overlay_events["news"] = combine.gbm_scores(overlay_events)
    news = overlay_events.dropna(subset=["news"])[["session", "ticker", "news"]].rename(
        columns={"session": "date", "news": "value"})
    news = universe.merge(news, on=["date", "ticker"], how="left")
    news["value"] = news["value"].fillna(0.0)
    news = combine.zscore_by_day(news)[["date", "ticker", "value"]].rename(
        columns={"value": "news"})
    print(f"news overlay rows: {len(news):,}")

    rows = []
    for name, base in variants.items():
        base = base.dropna().groupby(["date", "ticker"], as_index=False)["value"].mean()
        grouped = base.groupby("date")["value"]
        base["value"] = ((base["value"] - grouped.transform("mean")) /
                         grouped.transform("std").replace(0, np.nan))
        base = base.dropna().rename(columns={"value": "base"})
        merged = base.merge(news, on=["date", "ticker"], how="outer")
        merged["base"] = merged["base"].fillna(0.0)
        merged["news"] = merged["news"].fillna(0.0)
        for lam in (0.0, *LAMBDAS):
            frame = merged.assign(value=merged["base"] + lam * merged["news"])
            result = score_both(frame, ret_table, sector_map)
            rows.append({"base": name, "lambda": lam, **result})
            print(f"  {name:<18} lambda={lam:<6} 2024 {result['2024']:+.5f} "
                  f"2025 {result['2025']:+.5f}  stab {result['stab_2024']:+.3f}/"
                  f"{result['stab_2025']:+.3f}")

    table = pd.DataFrame(rows)
    table["weaker"] = table[["2024", "2025"]].min(axis=1)
    best = table.loc[table["weaker"].idxmax()]
    print("\n" + table.round(5).to_string(index=False))
    print(f"\nwinner: base={best['base']} lambda={best['lambda']} -> "
          f"2024 {best['2024']:+.5f} / 2025 {best['2025']:+.5f}")

    (HERE / "metrics.json").write_text(json.dumps(
        {"table": rows, "best": best.to_dict()}, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
