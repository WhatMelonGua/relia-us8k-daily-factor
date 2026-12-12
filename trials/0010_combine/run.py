"""Trial 0010 -- the decision: does the news signal add anything on top of momentum?

Everything else has been an attempt to find a news signal that stands on its own.  This is
the last question and the one the submission actually depends on: **incremental** value.

    factor = z( momentum_252 ) + lambda * z( news_overlay )

The overlay is the trial-0007 GBM score (the only news signal with a real 2025 reading:
event IC 0.0477, text-only ablation 0.0392), placed on the names that filed and zero
elsewhere.  Momentum is the only component that survived both years (0.0276 / 0.0234).

Decision rule, fixed before looking
-----------------------------------
The overlay is kept only if **the same lambda improves BOTH years**.  A lambda that helps
2025 and hurts 2024 is the 2024-vs-2025 flip we have already met five times, wearing a
different hat.

    python trials/0010_combine/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "0007_learned-model"))

import features as fx  # noqa: E402
import lightgbm as lgb  # noqa: E402
from src.model import factor as fm  # noqa: E402
from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

TOP_ITEMS = ("2.02", "5.02", "1.01", "8.01", "7.01", "2.03", "5.07", "9.01", "3.02", "5.03")
LAMBDAS = (0.0, 0.1, 0.2, 0.35, 0.5, 1.0, 2.0)
YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}
PARAMS = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
              min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7, num_threads=4,
              deterministic=True)


def gbm_scores(events: pd.DataFrame) -> pd.Series:
    """2024 out-of-fold, 2025 out-of-time -- never in-sample for either year."""
    frame = events.copy()
    for item in TOP_ITEMS:
        frame[f"item_{item}"] = frame["items"].map(
            lambda s, c=item: float(c in filings.item_list(s)))
    ordered = frame.sort_values(["ticker", "session"])
    frame["days_since_prev"] = (ordered.groupby("ticker")["session"].diff().dt.days
                                .reindex(frame.index).fillna(999))
    frame["polarity"] = frame["p_pos"] - frame["p_neg"]
    features = [f"item_{i}" for i in TOP_ITEMS] + [
        "n_items", "is_amendment", "is_exhibit", "log_chars",
        "p_pos", "p_neg", "p_neu", "reaction", "abs_reaction",
        "days_since_prev", "polarity"]

    labelled = frame["y"].notna().to_numpy()
    train_mask = labelled & (frame["year"] == 2024).to_numpy()
    score = pd.Series(np.nan, index=frame.index, dtype=float)

    quarters = pd.qcut(frame.loc[train_mask, "session"].rank(method="dense"), 4,
                       labels=False).to_numpy()
    train_index = frame.index[train_mask]
    for fold in range(4):
        inner = train_index[quarters != fold]
        outer = train_index[quarters == fold]
        model = lgb.train(PARAMS, lgb.Dataset(frame.loc[inner, features],
                                              label=frame.loc[inner, "y"]),
                          num_boost_round=200)
        score.loc[outer] = model.predict(frame.loc[outer, features])

    valid_index = frame.index[labelled & (frame["year"] == 2025).to_numpy()]
    model = lgb.train(PARAMS, lgb.Dataset(frame.loc[train_index, features],
                                          label=frame.loc[train_index, "y"]),
                      num_boost_round=200)
    score.loc[valid_index] = model.predict(frame.loc[valid_index, features])
    return score


def zscore_by_day(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("date")["value"]
    out = frame.copy()
    out["value"] = ((frame["value"] - grouped.transform("mean")) /
                    grouped.transform("std").replace(0, 1))
    return out.dropna(subset=["value"])


def main() -> int:
    events, _ = fx.build_events()
    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors = filings.companies()
    universe = rets[["date", "ticker"]].drop_duplicates()

    price_wide = prices.trading_days(prices.wide_adjclose())
    price_wide = price_wide.loc[price_wide.index <= pd.Timestamp("2025-12-31")]

    momentum = fm.finalise(fm.momentum_layer(price_wide, 252))
    momentum = momentum.rename(columns={"value": "value"})
    base = zscore_by_day(momentum[["date", "ticker", "value"]].merge(
        universe, on=["date", "ticker"], how="right").fillna(0.0))

    events["news"] = gbm_scores(events)
    print(f"news score available: {events['news'].notna().sum():,} of {len(events):,}")

    overlay = events.dropna(subset=["news"])[["session", "ticker", "news"]].rename(
        columns={"session": "date", "news": "value"})
    overlay = universe.merge(overlay, on=["date", "ticker"], how="left")
    overlay["value"] = overlay["value"].fillna(0.0)
    overlay = zscore_by_day(overlay)

    merged = base.merge(overlay, on=["date", "ticker"], suffixes=("_base", "_news"))
    print(f"combined grid rows: {len(merged):,}")

    rows = []
    for lam in LAMBDAS:
        merged["value"] = merged["value_base"] + lam * merged["value_news"]
        for year, window in YEARS.items():
            subset = merged[(merged["date"] >= pd.Timestamp(window[0])) &
                            (merged["date"] <= pd.Timestamp(window[1]))]
            result = evaluate.score(subset[["date", "ticker", "value"]], ret_table, sectors)
            rows.append({"lambda": lam, "year": year,
                         "ic": result["score (mean daily rank IC)"],
                         "stability": result["stability (mean / st. dev. of daily IC)"],
                         "turnover": result["turnover (0 never changes, 1 unrelated day to day)"]})
            print(f"  lambda={lam:<5} {year}: IC {result['score (mean daily rank IC)']:+.5f}  "
                  f"stability {result['stability (mean / st. dev. of daily IC)']:+.4f}")

    table = pd.DataFrame(rows).pivot(index="lambda", columns="year", values="ic")
    table["min_year"] = table.min(axis=1)
    table["gain_vs_pure_momentum"] = table["min_year"] - table.loc[0.0, "min_year"]
    print("\n" + table.round(5).to_string())

    best = table["gain_vs_pure_momentum"].idxmax()
    gain = float(table.loc[best, "gain_vs_pure_momentum"])
    verdict = ("keep the overlay" if best > 0 and gain >= 0.004
               else "overlay does not earn its place; ship momentum")
    print(f"\nbest common lambda: {best}  gain on the weaker year: {gain:+.5f}")
    print(f"verdict: {verdict}")

    (HERE / "metrics.json").write_text(json.dumps(
        {"table": table.reset_index().to_dict("records"), "best_lambda": float(best),
         "gain": gain, "verdict": verdict}, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
