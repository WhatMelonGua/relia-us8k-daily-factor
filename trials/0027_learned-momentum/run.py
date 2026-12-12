"""Trial 0027 -- let the model learn momentum instead of writing it down.

12-1 momentum is a hand-written weight profile: equal weight on the eleven 21-day buckets
between t-252 and t-21, and exactly zero on the most recent one.  Nothing about those weights
was derived from data -- they are a 1993 convention.

This fits the profile instead.  Split the last 252 sessions into twelve 21-session buckets,
take each bucket's cumulative return, and let a heavily-regularised linear model learn the
twelve weights.  Then look at what it learned:

    if it recovers roughly {0 on the newest bucket, equal on the rest}, the convention is right
    and the hand-written factor is fine;
    if it prefers something else and scores better out of sample, that is a genuine
    improvement, and it is a trained model rather than a formula.

Twelve parameters, 2024 fit, 2025 judged.  Also tested as a blend with the hand-written factor.

    python trials/0027_learned-momentum/run.py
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
BUCKET = 21
BUCKETS = 12                     # 12 * 21 = 252 sessions of history
YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
BLEND = (0.0, 0.25, 0.5, 0.75, 1.0)


def main() -> int:
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index().loc[:END]
    rets = close.shift(-1) / close - 1.0
    sectors_df = filings.companies()
    sectors = sectors_df.set_index("ticker")["sector"]

    long = rets.stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    long["sector"] = long["ticker"].map(sectors)
    long["excess"] = long["ret"] - long.groupby(["date", "sector"])["ret"].transform("mean")
    target = long[["date", "ticker", "excess"]]

    # twelve bucket returns: bucket 0 is the most recent 21 sessions
    buckets = {}
    for b in range(BUCKETS):
        newest, oldest = b * BUCKET, (b + 1) * BUCKET
        buckets[f"b{b}"] = close.shift(newest) / close.shift(oldest) - 1.0
    frame = None
    for name, wide in buckets.items():
        piece = wide.stack().rename(name).reset_index()
        piece.columns = ["date", "ticker", name]
        frame = piece if frame is None else frame.merge(piece, on=["date", "ticker"], how="outer")

    # the hand-written convention, for comparison: zero on bucket 0, equal on the rest
    frame["mom12_1"] = frame[[f"b{b}" for b in range(1, BUCKETS)]].mean(axis=1)
    columns = [f"b{b}" for b in range(BUCKETS)]
    frame = frame.merge(target, on=["date", "ticker"], how="inner").dropna(subset=["excess"])
    for column in columns + ["mom12_1"]:
        grouped = frame.groupby("date")[column]
        frame[column + "_z"] = ((frame[column] - grouped.transform("mean")) /
                                grouped.transform("std").replace(0, np.nan))
    print(f"panel {len(frame):,} rows, {len(columns)} buckets")

    from sklearn.linear_model import Ridge

    train = frame[(frame["date"] >= pd.Timestamp(YEARS["2024"][0])) &
                  (frame["date"] <= pd.Timestamp(YEARS["2024"][1]))].dropna(
        subset=[c + "_z" for c in columns])
    # choose alpha by a simple time split inside 2024 (first 3 quarters -> last quarter)
    cut = train["date"].quantile(0.75)
    inner = train[train["date"] <= cut]
    holdout = train[train["date"] > cut]
    best_alpha, best_error = None, None
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha).fit(inner[[c + "_z" for c in columns]], inner["excess"])
        error = np.mean((model.predict(holdout[[c + "_z" for c in columns]]) -
                         holdout["excess"]) ** 2)
        if best_error is None or error < best_error:
            best_alpha, best_error = alpha, error
    print(f"alpha chosen on the last quarter of 2024: {best_alpha}")

    model = Ridge(alpha=best_alpha).fit(train[[c + "_z" for c in columns]], train["excess"])
    weights = pd.Series(model.coef_, index=columns)
    scaled = weights / (np.abs(weights).sum() + 1e-12) * 11.0
    print("\nlearned weight profile (rescaled so 'equal on 11 buckets' = 1.0 each):")
    for b in range(BUCKETS):
        tag = "newest" if b == 0 else ("oldest" if b == BUCKETS - 1 else "")
        print(f"  bucket {b:>2} ({b * BUCKET:>3}..{(b + 1) * BUCKET:>3} sessions ago): "
              f"{scaled[f'b{b}']:+.3f}  {tag}")
    print(f"  hand-written 12-1 gives: bucket 0 = 0.000, buckets 1-11 = +1.000")

    frame["learned"] = model.predict(frame[[c + "_z" for c in columns]].fillna(0.0))
    frame["learned_z"] = ((frame["learned"] - frame.groupby("date")["learned"].transform("mean")) /
                          frame.groupby("date")["learned"].transform("std").replace(0, np.nan))

    def score(column: str, window) -> float:
        subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                       (frame["date"] <= pd.Timestamp(window[1]))].dropna(subset=[column])
        return evaluate.score(subset[["date", "ticker", column]].rename(
            columns={column: "value"}), target.rename(columns={"excess": "ret"})[["date", "ticker"]]
            .merge(rets.stack().rename("ret").reset_index().rename(
                columns={"level_0": "date", "level_1": "ticker"}),
                on=["date", "ticker"], how="inner"), sectors)["score (mean daily rank IC)"]

    # simpler: build the return table once
    ret_table = rets.stack().rename("ret").reset_index()
    ret_table.columns = ["date", "ticker", "ret"]

    def ic(column: str, window) -> float:
        subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                       (frame["date"] <= pd.Timestamp(window[1]))].dropna(subset=[column])
        return evaluate.score(subset[["date", "ticker", column]].rename(
            columns={column: "value"}), ret_table, sectors_df)["score (mean daily rank IC)"]

    print("\n--- scores (2024 is in-sample for the learned version, 2025 is not) ---")
    results = {}
    for column in ("mom12_1_z", "learned_z"):
        results[column] = {year: ic(column, window) for year, window in YEARS.items()}
        print(f"  {column:<12} 2024 {results[column]['2024']:+.5f}  "
              f"2025 {results[column]['2025']:+.5f}")

    print("\n--- blend: (1-w) * hand-written + w * learned ---")
    for weight in BLEND:
        frame["blend"] = (1 - weight) * frame["mom12_1_z"] + weight * frame["learned_z"]
        record = {year: ic("blend", window) for year, window in YEARS.items()}
        print(f"  w={weight:<5} 2024 {record['2024']:+.5f} 2025 {record['2025']:+.5f}")
        results[f"blend_{weight}"] = record

    results["weights"] = {k: float(v) for k, v in scaled.items()}
    results["alpha"] = best_alpha
    (HERE / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"\nwrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
