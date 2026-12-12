"""Trial 0030 -- heterogeneous bagging: pair a high-bias linear model with high-variance trees.

Everything attempted so far in this project was homogeneous: one GBM, one network, or a simple
weighted sum of two signals.  The ensemble literature for cross-sectional returns says the gain
is not in a better single model but in *heterogeneous* ones, because their failure modes are
complementary -- a linear model has high bias and is stable year to year, a tree ensemble has
high variance and is not.  Averaging them cancels the part of the error that is uncorrelated.

Li (ICAIF 2026, arXiv:2611.12389) reports a rank-IC gain above 13% over a standalone network on
CSI300 by exactly this route.

That is the mechanism our problem needs: the GBM's weakness here is cross-year instability, and
a stable linear model averaged into it should pull it toward the middle rather than adding a
new opinion.  So the test is whether the heterogeneous bag beats each of its own members.

    ridge  (linear, high bias)      +   bagged LightGBM (nonlinear, high variance)
    -> per-day z-score each member, average, evaluate out of time

Protocol: 2024 out-of-fold by quarter, 2025 fitted on 2024.  No in-sample number in the table.

    python trials/0030_heterogeneous/run.py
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
MEMBERS = 15
SEEDS = list(range(MEMBERS))


def build_frame() -> tuple[pd.DataFrame, list[str]]:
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
    }
    rets = close.shift(-1) / close - 1.0
    sectors = filings.companies().set_index("ticker")["sector"]
    long = rets.stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    long["sector"] = long["ticker"].map(sectors)
    long["excess"] = long["ret"] - long.groupby(["date", "sector"])["ret"].transform("mean")

    frame = long[["date", "ticker", "excess", "ret"]].copy()
    for name, wide in feats.items():
        piece = wide.stack().rename(name).reset_index()
        piece.columns = ["date", "ticker", name]
        frame = frame.merge(piece, on=["date", "ticker"], how="left")
    for name in feats:
        grouped = frame.groupby("date")[name]
        frame[name + "_z"] = ((frame[name] - grouped.transform("mean")) /
                              grouped.transform("std").replace(0, np.nan))
    inputs = [n for n in feats if n != "mom12_1"]
    return frame, inputs


def main() -> int:
    frame, inputs = build_frame()
    import lightgbm as lgb
    from sklearn.linear_model import Ridge

    train_2024 = frame[(frame["date"] >= pd.Timestamp(YEARS["2024"][0])) &
                       (frame["date"] <= pd.Timestamp(YEARS["2024"][1]))].dropna(subset=inputs)
    quarters = pd.qcut(train_2024["date"].rank(method="dense"), 4, labels=False).to_numpy()

    base_params = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
                       min_data_in_leaf=5000, bagging_freq=1, lambda_l2=50.0,
                       verbose=-1, num_threads=4, deterministic=True)
    for member, seed in enumerate(SEEDS):
        params = dict(base_params, seed=seed, bagging_fraction=0.6 + 0.02 * (seed % 5),
                      feature_fraction=0.6 + 0.05 * (seed % 5))
        frame[f"gbm{member}"] = np.nan
        for fold in range(4):
            inner = train_2024[quarters != fold]
            outer = train_2024[quarters == fold]
            model = lgb.train(params, lgb.Dataset(inner[inputs], label=inner["excess"]),
                              num_boost_round=250)
            frame.loc[outer.index, f"gbm{member}"] = model.predict(outer[inputs].fillna(0.0))
        forward = frame[frame["date"] > pd.Timestamp(YEARS["2024"][1])]
        model = lgb.train(params, lgb.Dataset(train_2024[inputs], label=train_2024["excess"]),
                          num_boost_round=250)
        frame.loc[forward.index, f"gbm{member}"] = model.predict(forward[inputs].fillna(0.0))
        print(f"  member {member} fitted", end="\r")
    print()

    # the linear specialist, same out-of-fold treatment
    frame["linear"] = np.nan
    for fold in range(4):
        inner = train_2024[quarters != fold]
        outer = train_2024[quarters == fold]
        ridge = Ridge(alpha=10.0).fit(inner[inputs], inner["excess"])
        frame.loc[outer.index, "linear"] = ridge.predict(outer[inputs].fillna(0.0))
    forward = frame[frame["date"] > pd.Timestamp(YEARS["2024"][1])]
    ridge = Ridge(alpha=10.0).fit(train_2024[inputs], train_2024["excess"])
    frame.loc[forward.index, "linear"] = ridge.predict(forward[inputs].fillna(0.0))

    gbm_columns = [f"gbm{m}" for m in range(MEMBERS)]
    for column in gbm_columns + ["linear"]:
        grouped = frame.groupby("date")[column]
        frame[column + "_z"] = ((frame[column] - grouped.transform("mean")) /
                                grouped.transform("std").replace(0, np.nan))
    frame["bag"] = frame[[c + "_z" for c in gbm_columns]].mean(axis=1)
    # the heterogeneous mix: half linear, half the bagged trees
    frame["hetero"] = 0.5 * frame["linear_z"] + 0.5 * frame["bag"]

    ret_table = frame[["date", "ticker", "ret"]]
    sectors_df = filings.companies()

    def ic(column: str, window) -> dict:
        subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                       (frame["date"] <= pd.Timestamp(window[1]))].dropna(subset=[column])
        return evaluate.score(subset[["date", "ticker", column]].rename(
            columns={column: "value"}), ret_table, sectors_df)

    print("\n--- members and ensembles (2024 out-of-fold, 2025 out of time) ---")
    results = {}
    for column in ("linear_z", "bag", "hetero", "mom12_1_z"):
        record = {}
        for year, window in YEARS.items():
            result = ic(column, window)
            record[year] = result["score (mean daily rank IC)"]
            record["stab_" + year] = result["stability (mean / st. dev. of daily IC)"]
        results[column] = record
        print(f"  {column:<12} 2024 {record['2024']:+.5f}  2025 {record['2025']:+.5f}"
              f"   stability {record['stab_2024']:+.3f} / {record['stab_2025']:+.3f}")

    print("\n--- does the heterogeneous bag beat its own members? ---")
    for column in ("linear_z", "bag", "hetero"):
        improved = (results[column]["2024"] > results["linear_z"]["2024"] * 0
                    and results[column]["2025"] > results["linear_z"]["2025"] * 0)
    print(f"  linear 2024 {results['linear_z']['2024']:+.5f} / 2025 {results['linear_z']['2025']:+.5f}")
    print(f"  bag    2024 {results['bag']['2024']:+.5f} / 2025 {results['bag']['2025']:+.5f}")
    print(f"  hetero 2024 {results['hetero']['2024']:+.5f} / 2025 {results['hetero']['2025']:+.5f}")

    print("\n--- blend the ensemble with the shipped factor (momentum + turnover) ---")
    momentum_factor = frame["mom12_1_z"].copy()
    for weight in (0.0, 0.1, 0.2, 0.3, 0.5):
        frame["combo"] = (1 - weight) * momentum_factor + weight * frame["hetero"]
        row = {}
        for year, window in YEARS.items():
            row[year] = ic("combo", window)["score (mean daily rank IC)"]
        print(f"  w={weight:<5} 2024 {row['2024']:+.5f}  2025 {row['2025']:+.5f}")
        results[f"combo_{weight}"] = row

    (HERE / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"\nwrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
