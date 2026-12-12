"""Trial 0029 -- does the model contain anything beyond momentum?

Trial 0028 found the model's daily IC correlates +0.700 with momentum's, and it is smaller in
both directions -- the signature of an amplitude-shrunk copy.  If that is all it is, then a
blend cannot help, which is exactly what the earlier blends showed.

The decisive question is therefore about the residual.  Each day, regress the model's forecast
on momentum's across the 494 names, keep what is left, and ask:

    is the residual's IC above zero?
    does momentum + w * residual beat momentum alone, with w chosen on 2024?

If the residual carries nothing, the model is fully explained by momentum and no amount of
blending or switch logic can rescue it.  If it does carry something, that is the increment we
have been looking for all along.

    python trials/0029_residual/run.py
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
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8)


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
    }
    names = list(feats)

    rets = close.shift(-1) / close - 1.0
    sectors_df = filings.companies()
    sectors = sectors_df.set_index("ticker")["sector"]
    long = rets.stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    long["sector"] = long["ticker"].map(sectors)
    long["excess"] = long["ret"] - long.groupby(["date", "sector"])["ret"].transform("mean")

    frame = long[["date", "ticker", "ret", "excess"]].copy()
    for name in names:
        piece = feats[name].stack().rename(name).reset_index()
        piece.columns = ["date", "ticker", name]
        frame = frame.merge(piece, on=["date", "ticker"], how="left")
    # only the own-history features are model inputs; momentum itself is the benchmark
    inputs = [n for n in names if n != "mom12_1"]
    for name in names:
        grouped = frame.groupby("date")[name]
        frame[name + "_z"] = ((frame[name] - grouped.transform("mean")) /
                              grouped.transform("std").replace(0, np.nan))

    import lightgbm as lgb
    params = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
                  min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=50.0, verbose=-1, seed=5, num_threads=4,
                  deterministic=True)
    train = frame[(frame["date"] >= pd.Timestamp(YEARS["2024"][0])) &
                  (frame["date"] <= pd.Timestamp(YEARS["2024"][1]))].dropna(subset=inputs)
    # 2024 predictions must be OUT OF FOLD, otherwise the residual is in sample on 2024 and
    # any weight chosen from it is chosen on a number that cannot happen again (P-26)
    frame["model"] = np.nan
    quarters = pd.qcut(train["date"].rank(method="dense"), 4, labels=False).to_numpy()
    for fold in range(4):
        inner = train[quarters != fold]
        outer = train[quarters == fold]
        fold_model = lgb.train(params, lgb.Dataset(inner[inputs], label=inner["excess"]),
                               num_boost_round=300)
        frame.loc[outer.index, "model"] = fold_model.predict(outer[inputs].fillna(0.0))
    forward = frame[frame["date"] > pd.Timestamp(YEARS["2024"][1])]
    model = lgb.train(params, lgb.Dataset(train[inputs], label=train["excess"]),
                      num_boost_round=300)
    frame.loc[forward.index, "model"] = model.predict(forward[inputs].fillna(0.0))

    # cross-sectional orthogonalisation: each day, strip the momentum component out of the model
    frame["resid"] = np.nan
    for _, group in frame.groupby("date"):
        mask = group["mom12_1_z"].notna() & group["model"].notna()
        if mask.sum() < 100:
            continue
        m = group.loc[mask, "mom12_1_z"].to_numpy()
        p = group.loc[mask, "model"].to_numpy()
        beta = np.polyfit(m, p, 1)[0]
        frame.loc[group.index[mask], "resid"] = p - beta * m
    grouped = frame.groupby("date")["resid"]
    frame["resid_z"] = ((frame["resid"] - grouped.transform("mean")) /
                        grouped.transform("std").replace(0, np.nan))

    ret_table = rets.stack().rename("ret").reset_index()
    ret_table.columns = ["date", "ticker", "ret"]

    def ic(column: str, window) -> float:
        subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                       (frame["date"] <= pd.Timestamp(window[1]))].dropna(subset=[column])
        return evaluate.score(subset[["date", "ticker", column]].rename(
            columns={column: "value"}), ret_table, sectors_df)["score (mean daily rank IC)"]

    print("--- does the residual carry anything? ---")
    residual_scores = {year: ic("resid_z", window) for year, window in YEARS.items()}
    momentum_scores = {year: ic("mom12_1_z", window) for year, window in YEARS.items()}
    print(f"  momentum      2024 {momentum_scores['2024']:+.5f}  2025 {momentum_scores['2025']:+.5f}")
    print(f"  residual only 2024 {residual_scores['2024']:+.5f}  "
          f"2025 {residual_scores['2025']:+.5f}")

    print("\n--- momentum + w * residual (w chosen on 2024) ---")
    table = []
    for weight in WEIGHTS:
        frame["combo"] = frame["mom12_1_z"] + weight * frame["resid_z"]
        record = {"w": weight}
        for year, window in YEARS.items():
            record[year] = ic("combo", window)
        table.append(record)
        print(f"  w={weight:<5} 2024 {record['2024']:+.5f}  2025 {record['2025']:+.5f}")

    best = max(table, key=lambda r: r["2024"])
    print(f"\n  best on 2024: w={best['w']} -> 2025 {best['2025']:+.5f} "
          f"(momentum alone {momentum_scores['2025']:+.5f})")

    (HERE / "metrics.json").write_text(json.dumps(
        {"momentum": momentum_scores, "residual": residual_scores,
         "table": table, "best_on_2024": best},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
