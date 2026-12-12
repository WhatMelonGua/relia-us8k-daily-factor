"""Trial 0022 -- multi-horizon training: does predicting several horizons help the 1-day target?

The proposal: train on h = 1..5 day returns instead of only h = 1, and aggregate forecasts
taken from several origins.  Two things it genuinely provides:

  * more rows -- but overlapping horizons are slices of the same price path, so the effective
    information gain is far below 5x;
  * regularisation and variance reduction from fitting a shared structure across horizons.

The competition target is exactly the one-day return, so the usable form is multi-task
training: one model, rows replicated per horizon with a horizon indicator, and at prediction
time only the h=1 output is used.

Judged the honest way round: 2024 out-of-fold by quarter, 2025 out of time.  No in-sample
number appears in the comparison table (P-26).

    python trials/0022_multihorizon/run.py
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

spec = importlib.util.spec_from_file_location("t20", HERE.parent / "0020_own-price/run.py")
t20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t20)

from src.preprocess import prices  # noqa: E402

HORIZONS = (1, 2, 3, 5)
PARAMS = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
              min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=50.0, verbose=-1, seed=3, num_threads=4,
              deterministic=True)


def main() -> int:
    frame = t20.build()
    features = [c for c in frame.columns if c.startswith("own_")]
    frame["year"] = frame["date"].dt.year

    # build multi-horizon labels from the price panel
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    close = close.loc[:pd.Timestamp("2025-12-31")]
    for h in HORIZONS:
        wide = close.shift(-h) / close - 1.0
        long = wide.stack().rename(f"y_h{h}").reset_index()
        long.columns = ["date", "ticker", f"y_h{h}"]
        frame = frame.merge(long, on=["date", "ticker"], how="left")

    import lightgbm as lgb

    def assemble(indices: np.ndarray, horizons) -> pd.DataFrame:
        pieces = []
        for h in horizons:
            piece = frame.loc[indices, features].copy()
            piece["horizon"] = h
            piece = piece.assign(**{"target": frame.loc[indices, f"y_h{h}"].to_numpy()})
            pieces.append(piece)
        return pd.concat(pieces, ignore_index=True).dropna(subset=["target"])

    train_idx = frame.index[frame["year"] == 2024].to_numpy()
    quarters = pd.qcut(frame.loc[train_idx, "date"].rank(method="dense"), 4,
                       labels=False).to_numpy()

    results = {}
    for label, horizons in (("single_h1", (1,)), ("multi_h1_2_3_5", HORIZONS)):
        columns = features + (["horizon"] if len(horizons) > 1 else [])
        frame[f"pred_{label}"] = np.nan
        # 2024 out-of-fold
        for fold in range(4):
            inner = train_idx[quarters != fold]
            outer = train_idx[quarters == fold]
            data = assemble(inner, horizons)
            model = lgb.train(PARAMS, lgb.Dataset(data[columns], label=data["target"]),
                              num_boost_round=300)
            predict = frame.loc[outer, features].copy()
            if len(horizons) > 1:
                predict["horizon"] = 1
            frame.loc[outer, f"pred_{label}"] = model.predict(predict[columns])
        # 2025 out of time
        data = assemble(train_idx, horizons)
        model = lgb.train(PARAMS, lgb.Dataset(data[columns], label=data["target"]),
                          num_boost_round=300)
        forward_idx = frame.index[frame["year"] == 2025].to_numpy()
        predict = frame.loc[forward_idx, features].copy()
        if len(horizons) > 1:
            predict["horizon"] = 1
        frame.loc[forward_idx, f"pred_{label}"] = model.predict(predict[columns])

        for year, window in (("2024", ("2024-01-01", "2024-12-31")),
                             ("2025", ("2025-01-01", "2025-12-31"))):
            results[f"{label}_{year}"] = t20.daily_ic(frame, f"pred_{label}", window)
        print(f"  {label:<14} 2024 {results[f'{label}_2024']}   "
              f"2025 {results[f'{label}_2025']}")

    print("\n  reference: 12-1 momentum was 0.0317 / 0.0256 (out-of-time both years)")

    frame[["date", "ticker", "pred_single_h1", "pred_multi_h1_2_3_5"]].dropna().to_parquet(
        HERE / "preds.parquet", index=False)

    (HERE / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
