"""Trial 0021 -- blend the own-price model (trial 0020) with 12-1 momentum.

Both are price-only, but they see different things: the own-price GBM uses ten features per
company nonlinearly, momentum is one linear long-horizon rank.  2025 out-of-time they are
close (0.0246 vs 0.0256) and 2024 the GBM wins clearly (0.0450 vs 0.0317).

The question is whether they are complementary.  To answer it honestly the 2024 predictions
must be out-of-fold -- training on 2024 and scoring 2024 would hand the blend a fake 0.045.

    python trials/0021_blend/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "0020_own-price"))

import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("t20", HERE.parent / "0020_own-price/run.py")
t20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t20)

from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}


def main() -> int:
    frame = t20.build()
    features = [c for c in frame.columns if c.startswith("own_")]
    frame["year"] = frame["date"].dt.year

    import lightgbm as lgb
    params = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
                  min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=50.0, verbose=-1, seed=3, num_threads=4,
                  deterministic=True)

    # 2024 out-of-fold by quarter; 2025 fitted on all of 2024
    frame["own_pred"] = np.nan
    train = frame[frame["year"] == 2024].dropna(subset=features)
    quarters = pd.qcut(train["date"].rank(method="dense"), 4, labels=False).to_numpy()
    for fold in range(4):
        inner = train[quarters != fold]
        outer = train[quarters == fold]
        model = lgb.train(params, lgb.Dataset(inner[features], label=inner["target"]),
                          num_boost_round=300)
        frame.loc[outer.index, "own_pred"] = model.predict(outer[features])

    model = lgb.train(params, lgb.Dataset(train[features], label=train["target"]),
                      num_boost_round=300)
    forward = frame[frame["year"] == 2025]
    frame.loc[forward.index, "own_pred"] = model.predict(forward[features].fillna(0.0))

    # 12-1 momentum, same definition as the shipped factor
    wide = prices.trading_days(prices.wide_adjclose()).loc[:pd.Timestamp("2025-12-31")]
    mom = (wide.shift(21) / wide.shift(252) - 1.0).stack().rename("mom").reset_index()
    mom.columns = ["date", "ticker", "mom"]
    frame = frame.merge(mom, on=["date", "ticker"], how="left")

    for column in ("own_pred", "mom"):
        grouped = frame.groupby("date")[column]
        frame[column + "_z"] = ((frame[column] - grouped.transform("mean")) /
                                grouped.transform("std").replace(0, np.nan))

    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors = filings.companies()

    rows = []
    for weight in WEIGHTS:
        frame["value"] = ((1 - weight) * frame["mom_z"] + weight * frame["own_pred_z"])
        record = {"w_own": weight}
        for year, window in YEARS.items():
            subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                           (frame["date"] <= pd.Timestamp(window[1]))].dropna(subset=["value"])
            result = evaluate.score(subset[["date", "ticker", "value"]], ret_table, sectors)
            record[year] = result["score (mean daily rank IC)"]
            record[f"stab_{year}"] = result["stability (mean / st. dev. of daily IC)"]
        rows.append(record)
        print(f"  w_own={weight:<5} 2024 {record['2024']:+.5f}  2025 {record['2025']:+.5f}"
              f"  stability {record['stab_2024']:+.3f} / {record['stab_2025']:+.3f}")

    table = pd.DataFrame(rows)
    table["weaker"] = table[["2024", "2025"]].min(axis=1)
    best = table.loc[table["weaker"].idxmax()]
    print("\n" + table.round(5).to_string(index=False))
    print(f"\nbest by weaker year: w_own={best['w_own']} -> "
          f"2024 {best['2024']:+.5f} / 2025 {best['2025']:+.5f}")

    (HERE / "metrics.json").write_text(json.dumps({"table": rows, "best": best.to_dict()},
                                                  indent=2, ensure_ascii=False, default=float),
                                       encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
