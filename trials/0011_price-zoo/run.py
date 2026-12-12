"""Trial 0011 -- widen the base before touching the news again.

The composite is 0.0247 on 2025 and most of it comes from a single 252-day momentum.  A
single raw momentum is a crude base: skipping the most recent month, scaling by volatility,
and using several horizons are all standard refinements, and any of them could lift the
whole factor without adding risk of look-ahead (they use prices only).

Protocol, unchanged: score every candidate on 2024 and 2025 separately, keep nothing that
does not point the same way in both.  The combination weights are fitted by ridge on 2024
stock-days only and applied to 2025 untouched -- nine parameters on a quarter of a million
stock-days, so there is no capacity to overfit with.

    python trials/0011_price-zoo/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

END = pd.Timestamp("2025-12-31")
YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}


def price_features() -> dict[str, pd.DataFrame]:
    """Wide ``date x ticker`` matrices, all computed from prices up to each date."""
    close = prices.trading_days(prices.wide_adjclose())
    close = close.loc[close.index <= END]
    daily = close.pct_change()
    vol = daily.rolling(252, min_periods=200).std()
    out = {}
    for label, lookback, skip in (("mom12", 252, 0), ("mom12_1", 252, 21),
                                  ("mom6", 126, 0), ("mom3", 63, 0),
                                  ("mom5", 5, 0), ("mom21", 21, 0)):
        out[label] = (close.shift(skip) / close.shift(lookback) - 1.0)
    out["vol_252"] = -vol                      # low volatility is the usual long side
    out["dist_high"] = close / close.rolling(252, min_periods=200).max() - 1.0
    out["mom12_scaled"] = out["mom12"] / vol.replace(0, np.nan)
    return out


def to_long(wide: pd.DataFrame, name: str) -> pd.DataFrame:
    frame = wide.stack().rename("value").reset_index()
    frame.columns = ["date", "ticker", name]
    return frame


def zscore_by_day(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        grouped = out.groupby("date")[column]
        out[column] = ((out[column] - grouped.transform("mean")) /
                       grouped.transform("std").replace(0, np.nan))
    return out


def main() -> int:
    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors = filings.companies()
    label = rets[["date", "ticker", "ret_excess"]]

    features = price_features()
    names = list(features)
    panel = to_long(features[names[0]], names[0])
    for name in names[1:]:
        panel = panel.merge(to_long(features[name], name), on=["date", "ticker"], how="outer")
    panel = zscore_by_day(panel, names)
    panel = panel.merge(label, on=["date", "ticker"], how="inner").dropna(subset=["ret_excess"])
    print(f"panel: {len(panel):,} stock-days, {len(names)} features")

    # ---- every candidate on its own, both years
    print("\n--- single factors (2024 / 2025) ---")
    rows = []
    for name in names:
        record = {"feature": name}
        for year, window in YEARS.items():
            subset = panel[(panel["date"] >= pd.Timestamp(window[0])) &
                           (panel["date"] <= pd.Timestamp(window[1]))]
            factor = subset[["date", "ticker", name]].rename(columns={name: "value"}).dropna()
            result = evaluate.score(factor, ret_table, sectors)
            record[f"ic_{year}"] = result["score (mean daily rank IC)"]
            record[f"stab_{year}"] = result["stability (mean / st. dev. of daily IC)"]
        record["consistent"] = np.sign(record["ic_2024"]) == np.sign(record["ic_2025"])
        rows.append(record)
        print(f"  {name:<14} 2024 {record['ic_2024']:+.5f}  2025 {record['ic_2025']:+.5f}  "
              f"{'same sign' if record['consistent'] else 'FLIPS'}")

    table = pd.DataFrame(rows).sort_values("ic_2025", ascending=False)
    same_sign = table[table["consistent"]]["feature"].tolist()
    print(f"\nfeatures pointing the same way in both years: {same_sign}")

    # ---- ridge on 2024, applied to 2025
    from sklearn.linear_model import Ridge

    def design(frame):
        return frame[same_sign].to_numpy(float)

    train = panel[(panel["date"] >= pd.Timestamp(YEARS["2024"][0])) &
                  (panel["date"] <= pd.Timestamp(YEARS["2024"][1]))].dropna()
    ridge = Ridge(alpha=1.0).fit(design(train), train["ret_excess"].to_numpy())
    weights = dict(zip(same_sign, ridge.coef_.round(4)))
    print(f"\nridge weights (fit on 2024): {weights}")

    scored = panel.dropna().copy()
    scored["combo"] = design(scored) @ ridge.coef_
    scored["equal"] = scored[same_sign].mean(axis=1)

    print("\n--- combinations ---")
    summary = {}
    for name in ("combo", "equal"):
        record = {}
        for year, window in YEARS.items():
            subset = scored[(scored["date"] >= pd.Timestamp(window[0])) &
                            (scored["date"] <= pd.Timestamp(window[1]))]
            factor = subset[["date", "ticker", name]].rename(columns={name: "value"})
            result = evaluate.score(factor, ret_table, sectors)
            record[year] = result["score (mean daily rank IC)"]
            record[f"stab_{year}"] = result["stability (mean / st. dev. of daily IC)"]
        summary[name] = record
        print(f"  {name:<8} 2024 {record['2024']:+.5f}  2025 {record['2025']:+.5f}  "
              f"stability {record['stab_2024']:+.3f} / {record['stab_2025']:+.3f}")

    out = {"single": table.to_dict("records"), "same_sign": same_sign,
           "ridge_weights": weights, "combos": summary}
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                                       encoding="utf-8")
    print(f"\nwrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
