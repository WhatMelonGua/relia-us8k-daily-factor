"""Trial 0028 -- where does momentum break, and does the model fail in the same places?

Momentum is not uniformly strong: it has drawdowns, and the literature (Daniel & Moskowitz
2016) locates them in panic states -- after market declines, in high volatility, when the
market rebounds.  If those states are identifiable in advance, the weakness is exploitable.

One thing will NOT work and is worth stating: scaling momentum by a state-dependent positive
number leaves every day's cross-sectional rank untouched, so it cannot move this metric at all.
The exploitable versions must change the ordering:
  * swap in a different signal while the bad state lasts, or
  * tilt only the stocks the crash concentrates in (high-beta past losers during a rebound).

So first, the diagnostic the question asks for:
  1. daily IC series for momentum and for a price-feature model;
  2. what the market state looks like on momentum's worst days;
  3. whether the model is better or worse on exactly those days -- i.e. its error pattern.

Then one honest test: choose the state rule on 2024, apply it to 2025, and see if switching
signals in that state beats staying with momentum.

    python trials/0028_momentum-states/run.py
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


def daily_ic(frame: pd.DataFrame, column: str) -> pd.Series:
    out = {}
    for day, group in frame.dropna(subset=[column, "excess"]).groupby("date"):
        if len(group) < 100 or group[column].nunique() < 2:
            continue
        a = group[column].rank().to_numpy()
        b = group["excess"].rank().to_numpy()
        a -= a.mean(); b -= b.mean()
        denominator = np.sqrt((a * a).sum() * (b * b).sum())
        if denominator:
            out[day] = float((a * b).sum() / denominator)
    return pd.Series(out).sort_index()


def main() -> int:
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index().loc[:END]
    volume = panel.pivot(index="date", columns="ticker", values="volume").sort_index().loc[:END]
    daily = close.pct_change()

    feats = {
        "r1": daily, "r5": close / close.shift(5) - 1.0,
        "r21": close / close.shift(21) - 1.0, "r63": close / close.shift(63) - 1.0,
        "r126": close / close.shift(126) - 1.0, "r252": close / close.shift(252) - 1.0,
        "vol21": daily.rolling(21, min_periods=15).std(),
        "vol252": daily.rolling(252, min_periods=200).std(),
        "dist_high": close / close.rolling(252, min_periods=200).max() - 1.0,
        "vol_ratio": (volume.rolling(5, min_periods=4).mean() /
                      volume.rolling(63, min_periods=40).mean()),
        "mom12_1": close.shift(21) / close.shift(252) - 1.0,
        "beta": pd.DataFrame(np.nan, index=close.index, columns=close.columns),
    }
    market = daily.mean(axis=1)
    market_var = market.rolling(252, min_periods=200).var()
    for ticker in close.columns:
        feats["beta"][ticker] = daily[ticker].rolling(252, min_periods=200).cov(market) / market_var

    rets = close.shift(-1) / close - 1.0
    sectors_df = filings.companies()
    sectors = sectors_df.set_index("ticker")["sector"]
    long = rets.stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    long["sector"] = long["ticker"].map(sectors)
    long["excess"] = long["ret"] - long.groupby(["date", "sector"])["ret"].transform("mean")

    names = list(feats)
    frame = long[["date", "ticker", "ret", "excess"]].copy()
    for name in names:
        piece = feats[name].stack().rename(name).reset_index()
        piece.columns = ["date", "ticker", name]
        frame = frame.merge(piece, on=["date", "ticker"], how="left")
    for name in names:
        grouped = frame.groupby("date")[name]
        frame[name + "_z"] = ((frame[name] - grouped.transform("mean")) /
                              grouped.transform("std").replace(0, np.nan))

    # model of the price features, fitted on 2024 and predicted out of time
    import lightgbm as lgb
    params = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
                  min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=50.0, verbose=-1, seed=5, num_threads=4,
                  deterministic=True)
    train = frame[(frame["date"] >= pd.Timestamp(YEARS["2024"][0])) &
                  (frame["date"] <= pd.Timestamp(YEARS["2024"][1]))].dropna(subset=names)
    model = lgb.train(params, lgb.Dataset(train[names], label=train["excess"]),
                      num_boost_round=300)
    frame["model"] = model.predict(frame[names].fillna(0.0))

    momentum_ic = daily_ic(frame, "mom12_1_z")
    model_ic = daily_ic(frame, "model")
    joined = pd.DataFrame({"momentum": momentum_ic, "model": model_ic}).dropna()
    print(f"days with both: {len(joined)}")
    print(f"  correlation of the two daily IC series: "
          f"{joined['momentum'].corr(joined['model']):+.3f}")

    # market state per day
    state = pd.DataFrame({
        "mkt_ret": market,
        "mkt_vol21": market.rolling(21, min_periods=15).std(),
        "mkt_ret21": market.rolling(21, min_periods=15).sum(),
        "mkt_dd": (1 + market).cumprod() / (1 + market).cumprod().rolling(252, min_periods=200).max() - 1.0,
        "dispersion": daily.std(axis=1),
    })
    merged = joined.join(state, how="inner")

    print("\n--- momentum IC by market-state quintile (both years pooled) ---")
    for column in ("mkt_ret21", "mkt_vol21", "mkt_dd", "dispersion"):
        buckets = pd.qcut(merged[column], 5, labels=False, duplicates="drop")
        table = merged.groupby(buckets)[["momentum", "model"]].mean()
        print(f"  by {column}:")
        for bucket, row in table.iterrows():
            print(f"    Q{int(bucket) + 1}  momentum {row['momentum']:+.4f}   "
                  f"model {row['model']:+.4f}")

    worst = merged["momentum"].quantile(0.2)
    bad = merged[merged["momentum"] <= worst]
    good = merged[merged["momentum"] > worst]
    print(f"\n--- the worst 20% of momentum days ({len(bad)} days) ---")
    print(f"  momentum IC there : {bad['momentum'].mean():+.4f}")
    print(f"  model IC there    : {bad['model'].mean():+.4f}")
    print(f"  on the other days : momentum {good['momentum'].mean():+.4f}  "
          f"model {good['model'].mean():+.4f}")

    # honest switch test: rule chosen on 2024, applied to 2025
    rule_train = merged[merged.index.year == 2024]
    threshold = rule_train["mkt_ret21"].quantile(0.25)
    print(f"\n--- switch rule fitted on 2024: use the model when mkt_ret21 < {threshold:.4f} ---")
    for year, window in YEARS.items():
        subset = merged[merged.index.year == int(year)]
        switched = np.where(subset["mkt_ret21"] < threshold, subset["model"], subset["momentum"])
        print(f"  {year}: momentum {subset['momentum'].mean():+.5f}   "
              f"model {subset['model'].mean():+.5f}   "
              f"switched {np.mean(switched):+.5f}   "
              f"(switch days {int((subset['mkt_ret21'] < threshold).sum())})")

    # --- the one lead the diagnostic leaves: a per-stock interaction DOES change the ordering,
    # unlike a state-level scalar.  Momentum works better in high volatility, so tilt each
    # name's momentum by its own volatility rather than scaling the whole factor.
    ret_table = rets.stack().rename("ret").reset_index()
    ret_table.columns = ["date", "ticker", "ret"]
    print("\n--- momentum x own volatility, per-stock tilt ---")
    for weight in (0.0, 0.15, 0.3, 0.5, 0.8, 1.2):
        frame["tilt"] = frame["mom12_1_z"] * (1.0 + weight * frame["vol252_z"].fillna(0.0))
        row = {}
        for year, window in YEARS.items():
            subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                           (frame["date"] <= pd.Timestamp(window[1]))].dropna(subset=["tilt"])
            row[year] = evaluate.score(
                subset[["date", "ticker", "tilt"]].rename(columns={"tilt": "value"}),
                ret_table, sectors_df)["score (mean daily rank IC)"]
        print(f"  w={weight:<5} 2024 {row['2024']:+.5f}  2025 {row['2025']:+.5f}")

    out = {"corr": float(joined["momentum"].corr(joined["model"])),
           "bad_days": int(len(bad)),
           "bad_momentum_ic": float(bad["momentum"].mean()),
           "bad_model_ic": float(bad["model"].mean()),
           "good_momentum_ic": float(good["momentum"].mean()),
           "good_model_ic": float(good["model"].mean()),
           "threshold": float(threshold),
           "by_state": {c: merged.groupby(pd.qcut(merged[c], 5, labels=False, duplicates="drop"))[
               ["momentum", "model"]].mean().round(5).to_dict("index")
               for c in ("mkt_ret21", "mkt_vol21", "mkt_dd", "dispersion")}}
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"\nwrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
