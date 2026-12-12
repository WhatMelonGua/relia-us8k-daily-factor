"""Trial 0015 -- push the base toward 0.035 with a wider factor set and a nonlinear model.

Current base is a single 12-1 momentum (2025: 0.0256).  Two things have not been tried:

1. **More factor families.** MAX effect, idiosyncratic volatility, beta, turnover,
   moving-average gap and momentum acceleration are all standard cross-sectional anomalies
   that are not variations on momentum, so they can add independent information.
2. **A nonlinear combination.** A GBM on 247k stock-days with ~14 day-normalised features
   can pick up interactions a ridge cannot (momentum conditional on volatility, say).

Protocol unchanged: fit on 2024, judge on 2025, keep nothing that does not also improve
2024.  The 2025 number is the one to raise (currently 0.0256); 2024 must not fall.

    python trials/0015_price-ml/run.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


combine = load("trial0010", HERE.parent / "0010_combine/run.py")

from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}
END = pd.Timestamp("2025-12-31")


def build_features() -> dict[str, pd.DataFrame]:
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    volume = panel.pivot(index="date", columns="ticker", values="volume").sort_index()
    close = close.reindex(volume.index).loc[:END]
    volume = volume.loc[:END]
    daily = close.pct_change()

    sectors = filings.companies().set_index("ticker")["sector"]
    # equal-weight cross-sectional return, used for beta and idiosyncratic vol
    market = daily.mean(axis=1)

    out: dict[str, pd.DataFrame] = {}
    out["mom12_1"] = close.shift(21) / close.shift(252) - 1.0
    out["mom6"] = close / close.shift(126) - 1.0
    out["mom3"] = close / close.shift(63) - 1.0
    out["mom21"] = close / close.shift(21) - 1.0
    out["mom5"] = close / close.shift(5) - 1.0

    vol = daily.rolling(252, min_periods=200).std()
    out["vol_252"] = -vol                                  # low vol on the long side
    # MAX effect: average of the five biggest daily returns in the last month
    out["max5_21"] = -daily.rolling(21, min_periods=15).apply(
        lambda x: np.sort(x)[-5:].mean() if np.isfinite(x).all() else np.nan, raw=True)
    out["dist_high"] = close / close.rolling(252, min_periods=200).max() - 1.0
    out["ma_gap"] = close / close.rolling(50, min_periods=40).mean() - 1.0
    out["accel"] = out["mom3"] - out["mom12_1"] / 4.0

    beta = pd.DataFrame(index=daily.index, columns=daily.columns, dtype=float)
    resid_vol = pd.DataFrame(index=daily.index, columns=daily.columns, dtype=float)
    market_var = market.rolling(252, min_periods=200).var()
    for ticker in daily.columns:
        series = daily[ticker]
        cov = series.rolling(252, min_periods=200).cov(market)
        beta[ticker] = cov / market_var
    out["beta"] = -beta
    # idiosyncratic vol: residual of each stock on the equal-weight market
    for ticker in daily.columns:
        series = daily[ticker]
        b = beta[ticker]
        resid = series - b * market
        resid_vol[ticker] = -resid.rolling(126, min_periods=100).std()
    out["idio_vol"] = resid_vol

    turn = volume.rolling(21, min_periods=15).mean() / volume.rolling(252, min_periods=200).mean()
    out["turnover"] = -turn
    return out


def to_long(wide: pd.DataFrame, name: str) -> pd.DataFrame:
    frame = wide.stack().rename(name).reset_index()
    frame.columns = ["date", "ticker", name]
    return frame


def main() -> int:
    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors = filings.companies()
    label = rets[["date", "ticker", "ret_excess"]]

    feats = build_features()
    names = list(feats)
    panel = to_long(feats[names[0]], names[0])
    for name in names[1:]:
        panel = panel.merge(to_long(feats[name], name), on=["date", "ticker"], how="outer")
    for name in names:
        grouped = panel.groupby("date")[name]
        panel[name] = ((panel[name] - grouped.transform("mean")) /
                       grouped.transform("std").replace(0, np.nan))
    panel = panel.merge(label, on=["date", "ticker"], how="inner").dropna(subset=["ret_excess"])
    print(f"panel: {len(panel):,} stock-days, {len(names)} features")

    print("\n--- single factors (2024 / 2025) ---")
    rows = []
    for name in names:
        record = {"feature": name}
        for year, window in YEARS.items():
            subset = panel[(panel["date"] >= pd.Timestamp(window[0])) &
                           (panel["date"] <= pd.Timestamp(window[1]))]
            factor = subset[["date", "ticker", name]].rename(columns={name: "value"}).dropna()
            record[year] = evaluate.score(factor, ret_table, sectors)["score (mean daily rank IC)"]
        record["consistent"] = np.sign(record["2024"]) == np.sign(record["2025"])
        rows.append(record)
        print(f"  {name:<10} 2024 {record['2024']:+.5f}  2025 {record['2025']:+.5f}"
              f"  {'same' if record['consistent'] else 'FLIPS'}")

    table = pd.DataFrame(rows).sort_values("2025", ascending=False)
    usable = table[table["consistent"]]["feature"].tolist()
    print(f"\nusable (same sign both years): {usable}")

    from sklearn.linear_model import Ridge
    import lightgbm as lgb

    train = panel[(panel["date"] >= pd.Timestamp(YEARS["2024"][0])) &
                  (panel["date"] <= pd.Timestamp(YEARS["2024"][1]))]
    # `panel` already carries ret_excess from the merge above
    train_lab = train.dropna(subset=usable + ["ret_excess"])
    ridge = Ridge(alpha=1.0).fit(train_lab[usable].to_numpy(float),
                                 train_lab["ret_excess"].to_numpy())

    params = dict(objective="regression", learning_rate=0.02, num_leaves=15, max_depth=4,
                  min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=50.0, verbose=-1, seed=11, num_threads=4,
                  deterministic=True)
    model = lgb.train(params, lgb.Dataset(train_lab[names], label=train_lab["ret_excess"]),
                      num_boost_round=300)

    scored = panel.dropna(subset=usable).copy()
    scored["ridge"] = scored[usable].to_numpy(float) @ ridge.coef_
    scored["gbm"] = model.predict(scored[names].fillna(0.0))

    print("\n--- combinations (fit on 2024) ---")
    out = {}
    for name in ("ridge", "gbm"):
        record = {}
        for year, window in YEARS.items():
            subset = scored[(scored["date"] >= pd.Timestamp(window[0])) &
                            (scored["date"] <= pd.Timestamp(window[1]))]
            factor = subset[["date", "ticker", name]].rename(columns={name: "value"})
            result = evaluate.score(factor, ret_table, sectors)
            record[year] = result["score (mean daily rank IC)"]
            record[f"stab_{year}"] = result["stability (mean / st. dev. of daily IC)"]
        out[name] = record
        print(f"  {name:<6} 2024 {record['2024']:+.5f}  2025 {record['2025']:+.5f}"
              f"  stability {record['stab_2024']:+.3f} / {record['stab_2025']:+.3f}")

    importance = pd.Series(model.feature_importance("gain"), index=names).sort_values(
        ascending=False)
    print(f"\ngbm top features: {', '.join(importance.head(8).index)}")

    (HERE / "metrics.json").write_text(json.dumps(
        {"single": rows, "combos": out,
         "ridge_weights": dict(zip(usable, ridge.coef_)),
         "gbm_importance": {k: float(v) for k, v in importance.items()}},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
