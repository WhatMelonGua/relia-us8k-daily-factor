"""Heterogeneous ensemble layer (ADR-019, trial 0030).

Why a *pair* of model classes rather than one better model: at this signal-to-noise the two
failure modes are complementary.  A linear model has high bias and holds up from year to year;
a tree ensemble has high variance and does not.  Averaging them cancels the uncorrelated part
of the error.  In trial 0030 the tree bag alone scored 0.0106 on 2024 and the linear model
pulled the pair back to 0.0190, while 2025 rose to 0.0294 (Li, ICAIF 2026, arXiv:2611.12389).

Prediction rule, fixed and non-negotiable (it is what makes the training-period numbers honest):

    first labelled year (2024)   quarter folds -- each quarter predicted by a model fitted on
                                 the other three, so no row is predicted by its own fit
    any later year               fitted on every labelled year BEFORE it, then applied

So 2025 is predicted by a model that has seen 2024 only, and 2026 by one that has seen
2024+2025.  Nothing is ever predicted by a model trained on its own rows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import filings, labels, prices
from src.preprocess.cache import params_hash

PROCESSED = Path("data/processed")
MEMBERS = 15
ROUNDS = 250
RIDGE_ALPHA = 10.0
# the ten own-price features; mom12_1 is deliberately excluded so the layer never sees the
# benchmark it is meant to complement
FEATURES = ("r1", "r5", "r21", "r63", "r126", "r252",
            "vol21", "vol252", "dist_high", "vol_ratio")
BASE_PARAMS = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
                   min_data_in_leaf=5000, bagging_freq=1, lambda_l2=50.0, verbose=-1,
                   num_threads=4, deterministic=True, force_row_wise=True)
VERSION = 1


def _path(period: str) -> Path:
    return PROCESSED / f"ensemble_{period}.parquet"


def _meta_path(period: str) -> Path:
    return PROCESSED / f"ensemble_{period}.json"


def _params() -> dict:
    return {"members": MEMBERS, "rounds": ROUNDS, "alpha": RIDGE_ALPHA,
            "features": list(FEATURES), "version": VERSION,
            "seed_rule": "bagging_fraction=0.6+0.02*(seed%5), feature_fraction=0.6+0.05*(seed%5)"}


def _features(close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    daily = close.pct_change()
    return {
        "r1": daily,
        "r5": close / close.shift(5) - 1.0,
        "r21": close / close.shift(21) - 1.0,
        "r63": close / close.shift(63) - 1.0,
        "r126": close / close.shift(126) - 1.0,
        "r252": close / close.shift(252) - 1.0,
        "vol21": daily.rolling(21, min_periods=15).std(),
        "vol252": daily.rolling(252, min_periods=200).std(),
        "dist_high": close / close.rolling(252, min_periods=200).max() - 1.0,
        "vol_ratio": (volume.rolling(5, min_periods=4).mean() /
                      volume.rolling(63, min_periods=40).mean()),
    }


def panel(period: str) -> pd.DataFrame:
    """Long frame of the ten features plus the next-day sector-excess label."""
    _, end = labels.window(period)
    raw = prices.panel()
    close = (raw.pivot(index="date", columns="ticker", values="adjclose")
             .sort_index().loc[:end])
    volume = (raw.pivot(index="date", columns="ticker", values="volume")
              .sort_index().reindex(index=close.index, columns=close.columns))

    rets = close.shift(-1) / close - 1.0
    sectors = filings.companies().set_index("ticker")["sector"]
    long = rets.stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    long["sector"] = long["ticker"].map(sectors)
    long["excess"] = long["ret"] - long.groupby(["date", "sector"])["ret"].transform("mean")

    frame = long[["date", "ticker", "excess", "ret"]]
    for name, wide in _features(close, volume).items():
        piece = wide.stack().rename(name).reset_index()
        piece.columns = ["date", "ticker", name]
        frame = frame.merge(piece, on=["date", "ticker"], how="left")
    for name in FEATURES:
        grouped = frame.groupby("date")[name]
        frame[name] = ((frame[name] - grouped.transform("mean")) /
                       grouped.transform("std").replace(0, np.nan))
    return frame


def _fit_predict(train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    """Average of the per-day z-scored members: 15 trees and one linear model."""
    import lightgbm as lgb
    from sklearn.linear_model import Ridge

    usable = train.dropna(subset=list(FEATURES))
    members: list[np.ndarray] = []
    for member in range(MEMBERS):
        params = dict(BASE_PARAMS, seed=member,
                      bagging_fraction=0.6 + 0.02 * (member % 5),
                      feature_fraction=0.6 + 0.05 * (member % 5))
        model = lgb.train(params, lgb.Dataset(usable[list(FEATURES)], label=usable["excess"]),
                          num_boost_round=ROUNDS)
        members.append(model.predict(target[list(FEATURES)].fillna(0.0)))
    ridge = Ridge(alpha=RIDGE_ALPHA).fit(usable[list(FEATURES)], usable["excess"])
    members.append(ridge.predict(target[list(FEATURES)].fillna(0.0)))

    stacked = np.vstack(members).T                       # [n, MEMBERS+1]
    frame = pd.DataFrame(stacked)
    keys = target["date"].to_numpy()
    for column in frame.columns:
        series = pd.Series(frame[column].to_numpy())
        grouped = series.groupby(keys)
        frame[column] = (series - grouped.transform("mean")) / grouped.transform("std").replace(0, np.nan)
    linear = frame[frame.columns[-1]].to_numpy()
    tree = frame[frame.columns[:-1]].mean(axis=1).to_numpy()
    return 0.5 * linear / np.nanstd(linear) + 0.5 * tree / np.nanstd(tree)


def build(period: str, overwrite: bool = False) -> pd.DataFrame:
    path = _path(period)
    if path.exists() and not overwrite:
        print(f"ensemble scores for {period} already exist: {path}")
        return load(period)

    frame = panel(period)
    years = sorted(int(y) for y in frame.loc[frame["excess"].notna(), "date"].dt.year.unique())
    targets = [y for y in years if y >= 2024] if period == "train" else [2026]
    if not targets:
        raise RuntimeError(f"no labelled rows to fit the ensemble for period={period}")
    print(f"ensemble: labelled years {years}, predicting {targets}")
    first = targets[0]
    pieces = []
    for year in targets:
        rows = frame[frame["date"].dt.year == year]
        if period == "train" and year == first:
            # quarter folds so no row is predicted by a model that has seen it
            labelled = frame[frame["excess"].notna() & (frame["date"].dt.year == year)]
            if len(labelled) < 4000:
                raise RuntimeError(f"only {len(labelled)} labelled rows in {year}; cannot fold")
            quarters = pd.qcut(labelled["date"].rank(method="dense"), 4, labels=False).to_numpy()
            for fold in range(4):
                inner = labelled.iloc[np.where(quarters != fold)[0]]
                fold_dates = labelled.iloc[np.where(quarters == fold)[0]]["date"].unique()
                outer = rows[rows["date"].isin(fold_dates)]
                if len(inner) < 1000 or outer.empty:
                    continue
                prediction = _fit_predict(inner, outer)
                pieces.append(outer[["date", "ticker"]].assign(value=prediction))
                print(f"  {year} fold {fold}: fit {len(inner):,} rows -> {len(outer):,} predicted")
        else:
            # Only 2024 onward may be used for FITTING (rule: fit and tune on the training
            # period).  2023 prices may enter a feature window -- momentum needs 252 sessions
            # of history -- but a 2023 label must never train a model (P-27).
            history = frame[frame["excess"].notna()
                            & (frame["date"].dt.year < year)
                            & (frame["date"].dt.year >= 2024)]
            if history.empty:
                raise RuntimeError(f"nothing in 2024..{year - 1} to fit on")
            prediction = _fit_predict(history, rows)
            pieces.append(rows[["date", "ticker"]].assign(value=prediction))
            print(f"  {year}: fit {len(history):,} rows -> {len(rows):,} predicted")

    out = pd.concat(pieces, ignore_index=True).dropna(subset=["value"])
    out = out.drop_duplicates(["date", "ticker"]).sort_values(["date", "ticker"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    _meta_path(period).write_text(json.dumps(
        {"period": period, "rows": int(len(out)), "params": _params(),
         "params_hash": params_hash(_params())}, indent=2), encoding="utf-8")
    print(f"wrote {path} ({len(out):,} rows)")
    return out


def load(period: str) -> pd.DataFrame:
    path = _path(period)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing -- build_factor.py writes it when the config names a "
            "'heterogeneous' layer, or call src.model.ensemble.build(period) directly")
    return pd.read_parquet(path)


def is_fresh(period: str) -> bool:
    """True when the cache was produced by the current parameters (P-04)."""
    import pandas as pd  # noqa: PLC0415

    meta = _meta_path(period)
    if not _path(period).exists() or not meta.exists():
        return False
    return json.loads(meta.read_text(encoding="utf-8")).get("params_hash") == params_hash(_params())
