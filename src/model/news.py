"""The news half of the final factor: a low-capacity GBM, fitted and cached.

The final factor is ``z(momentum_12_1) + 0.5 * z(news)`` (ADR-009).  This module produces
the ``news`` half and nothing else, so the factor builder stays deterministic and cheap.

Fitting policy, and why it differs by target period:

* ``train``  fit on 2024, predict 2025 out of time.  This is the artifact used for
  verification and for reproducing the reported 2025 number -- never in-sample.
* ``test``   fit on 2024+2025, predict 2026.  Both training years are allowed by the rules
  ("fit and tune on the training filings"); 2026 is only ever predicted, never fitted.

The model is deliberately small (7 leaves, depth 3, min 500 per leaf, 17 features).  With
R^2 around 0.0006 the only way to survive is to have almost no capacity (trial 0007).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocess import calendar, filings, labels, prices  # noqa: E402
from src.preprocess.features import tone  # noqa: E402

SCORES = ROOT / "data/processed/news_scores_{period}.parquet"
META = ROOT / "data/processed/news_model_{period}.json"
TRAIN_END = pd.Timestamp("2025-12-31")
TEST_END = pd.Timestamp("2026-11-30")

TOP_ITEMS = ("2.02", "5.02", "1.01", "8.01", "7.01", "2.03", "5.07", "9.01", "3.02", "5.03")
PARAMS = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
              min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7, num_threads=4,
              deterministic=True)
ROUNDS = 200


def _reaction(frame: pd.DataFrame, days_all: pd.DatetimeIndex) -> pd.Series:
    """Sector-excess return of the session *before* the filing's session.

    That is the move the news produced during its own session (ADR-002): known at that
    session's close, so legal as a feature for a factor dated the same day.  Computed from
    prices only, so the training and test paths share one definition.
    """
    wide = prices.trading_days(prices.wide_adjclose())
    daily = wide.pct_change()
    sectors = filings.companies().set_index("ticker")["sector"]
    long = daily.stack().rename("r").reset_index()
    long.columns = ["date", "ticker", "r"]
    long["sector"] = long["ticker"].map(sectors)
    long["excess"] = long["r"] - long.groupby(["date", "sector"])["r"].transform("mean")
    lookup = long.set_index(["date", "ticker"])["excess"]

    position = {d: i for i, d in enumerate(days_all)}
    values = []
    for session, ticker in zip(frame["session"], frame["ticker"]):
        index = position.get(session)
        if index is None or index == 0:
            values.append(np.nan)
            continue
        values.append(lookup.get((days_all[index - 1], ticker), np.nan))
    return pd.Series(values, index=frame.index)


def event_table(split: str) -> pd.DataFrame:
    """Filings with session, tone, structural features and (for train) the label."""
    days_all = prices.trading_days(prices.wide_adjclose()).index
    meta = filings.metadata(split)
    meta["session"] = calendar.sessions_of(meta["accepted"], days_all)
    end = TEST_END if split == "test" else TRAIN_END
    meta = meta[meta["session"] <= end].reset_index(drop=True)

    index, sentiment, _ = tone.load(split)
    toned = pd.concat(
        [index[["accession", "kind", "text_len"]].reset_index(drop=True),
         sentiment[["p_pos", "p_neg", "p_neu"]].reset_index(drop=True)], axis=1)
    frame = meta.merge(toned, on="accession", how="left", validate="one_to_one")
    if frame["p_neg"].isna().any():
        raise RuntimeError("tone cache is missing rows; rebuild it first")

    frame["polarity"] = frame["p_pos"] - frame["p_neg"]
    frame["n_items"] = frame["items"].map(lambda s: len(filings.item_list(s)))
    frame["is_amendment"] = (frame["form"] == "8-K/A").astype(int)
    frame["is_exhibit"] = (frame["kind"] == "exhibit").astype(int)
    frame["log_chars"] = np.log1p(frame["text_len"].fillna(0))
    for item in TOP_ITEMS:
        frame[f"item_{item}"] = frame["items"].map(
            lambda s, c=item: float(c in filings.item_list(s)))
    ordered = frame.sort_values(["ticker", "session"])
    frame["days_since_prev"] = (ordered.groupby("ticker")["session"].diff().dt.days
                                .reindex(frame.index).fillna(999))

    if split == "train":
        rets = labels.load()
        rets = rets[rets["date"] <= TRAIN_END]
        lookup = rets.set_index(["date", "ticker"])["ret_excess"]
        frame["y"] = [lookup.get((s, t), np.nan)
                      for s, t in zip(frame["session"], frame["ticker"])]
    frame["reaction"] = _reaction(frame, days_all)
    frame["abs_reaction"] = frame["reaction"].abs()
    frame["year"] = frame["session"].dt.year
    return frame


def features(frame: pd.DataFrame) -> list[str]:
    return [f"item_{i}" for i in TOP_ITEMS] + [
        "n_items", "is_amendment", "is_exhibit", "log_chars",
        "p_pos", "p_neg", "p_neu", "reaction", "abs_reaction",
        "days_since_prev", "polarity"]


def fit_predict(train: pd.DataFrame, predict: pd.DataFrame,
                columns: list[str]) -> tuple[np.ndarray, dict]:
    import lightgbm as lgb

    labelled = train[train["y"].notna()]
    model = lgb.train(PARAMS, lgb.Dataset(labelled[columns], label=labelled["y"]),
                      num_boost_round=ROUNDS)
    prediction = model.predict(predict[columns])
    importance = dict(zip(columns, model.feature_importance("gain").astype(float)))
    return prediction, {"rows": int(len(labelled)), "importance": importance}


def build(period: str, overwrite: bool = False) -> Path:
    """Write ``data/processed/news_scores_<period>.parquet``.

    ``train`` produces honest scores for BOTH years: 2024 out-of-fold by quarter, 2025 out
    of time.  Reporting a 2024 number from a model fitted on 2024 would be meaningless
    (in-sample R^2 of a 17-feature GBM is orders of magnitude above the real signal).
    """
    scores_path = Path(str(SCORES).format(period=period))
    meta_path = Path(str(META).format(period=period))
    if scores_path.exists() and not overwrite:
        print(f"news scores for {period} already exist: {scores_path}")
        return scores_path

    train = event_table("train")
    columns = features(train)
    info = {}

    if period == "test":
        target = event_table("test")
        prediction, info = fit_predict(train[train["y"].notna()], target, columns)
        out = pd.DataFrame({"date": target["session"].to_numpy(),
                            "ticker": target["ticker"].to_numpy(),
                            "value": prediction})
    elif period == "train":
        pieces = []
        labelled = train[train["y"].notna() & (train["year"] == 2024)]
        quarters = pd.qcut(labelled["session"].rank(method="dense"), 4, labels=False).to_numpy()
        for fold in range(4):
            fit = labelled[quarters != fold]
            held_out = labelled[quarters == fold]
            prediction, _ = fit_predict(fit, held_out, columns)
            pieces.append(pd.DataFrame({"date": held_out["session"].to_numpy(),
                                        "ticker": held_out["ticker"].to_numpy(),
                                        "value": prediction}))
        forward = train[(train["year"] == 2025) & train["y"].notna()]
        prediction, info = fit_predict(labelled, forward, columns)
        pieces.append(pd.DataFrame({"date": forward["session"].to_numpy(),
                                    "ticker": forward["ticker"].to_numpy(),
                                    "value": prediction}))
        out = pd.concat(pieces, ignore_index=True)
    else:
        raise ValueError(f"unknown period {period!r}")

    out = out.groupby(["date", "ticker"], as_index=False)["value"].mean()
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(scores_path, index=False)
    meta_path.write_text(json.dumps(
        {"period": period, "fit_rows": info.get("rows"), "score_rows": int(len(out)),
         "params": {k: v for k, v in PARAMS.items() if k != "num_threads"},
         "rounds": ROUNDS, "features": columns,
         "importance": info.get("importance", {})}, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"wrote {scores_path} ({len(out):,} rows)")
    return scores_path


def load(period: str) -> pd.DataFrame:
    path = Path(str(SCORES).format(period=period))
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing.  Build it with:  python -m src.cli fit-news --period {period}")
    return pd.read_parquet(path)
