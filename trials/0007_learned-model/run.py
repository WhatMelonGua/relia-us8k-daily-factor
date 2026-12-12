"""S0 kernel -> S1 trainable text projection -> S2 low-capacity GBM.

    python trials/0007_learned-model/run.py

Protocol
--------
Fit on 2024, judge on 2025.  2025 is legitimately training data under the rules, but using
it as an internal holdout is the only defence against fitting noise: the real signal is
R^2 = 0.06%, so in-sample fit is meaningless (see notes.md).

Every stage carries a **permutation control** -- the same pipeline with shuffled labels.
Anything the real model gets that the shuffled one also gets is noise.

Gates (pre-registered, do not move them afterwards)
    S0 passes if some (item, horizon) cell reaches |t| > 2 on 2024 and keeps its sign in 2025.
    S1 passes if 2025 event IC beats its permutation floor by 0.01.
    S2 passes if it beats the better of S0/S1 on 2025.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import features as fx  # noqa: E402
from src.preprocess import filings  # noqa: E402
from src.score import evaluate  # noqa: E402

RNG = np.random.default_rng(20241212)
TOP_ITEMS = ("2.02", "5.02", "1.01", "8.01", "7.01", "2.03", "5.07", "9.01", "3.02", "5.03")
Y2024 = ("2024-01-01", "2024-12-31")
Y2025 = ("2025-01-01", "2025-12-31")


# --------------------------------------------------------------------- helpers
def rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x), dtype=float)
    out[order] = np.arange(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(sorted_x):
        j = i
        while j + 1 < len(sorted_x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        if j > i:
            out[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return out


def daily_ic(events: pd.DataFrame, column: str, window=None) -> dict:
    frame = events.dropna(subset=[column, "y"])
    if window:
        frame = frame[(frame["session"] >= pd.Timestamp(window[0])) &
                      (frame["session"] <= pd.Timestamp(window[1]))]
    ics = []
    for _, group in frame.groupby("session"):
        if len(group) < 8 or group[column].nunique() < 2:
            continue
        x, y = group[column].to_numpy(float), group["y"].to_numpy(float)
        x, y = rank(x) - rank(x).mean(), rank(y) - rank(y).mean()
        denominator = np.sqrt((x * x).sum() * (y * y).sum())
        if denominator:
            ics.append(float((x * y).sum() / denominator))
    if not ics:
        return {"ic": None, "t": None, "days": 0}
    ics = np.asarray(ics)
    std = ics.std(ddof=1) if len(ics) > 1 else 0.0
    return {"ic": round(float(ics.mean()), 5),
            "t": round(float(ics.mean() / (std / np.sqrt(len(ics)))), 2) if std else None,
            "days": int(len(ics))}


def to_grid(pairs: pd.DataFrame, universe: pd.DataFrame, halflife: float | None = None) -> pd.DataFrame:
    """(date, ticker, value) -> full grid with 0 for quiet names, z-scored per day.

    Zero-filling the whole universe matters: raw/score.py only scores days with >= 30
    names, so a factor that omits quiet names is judged on a biased subset (P-15).  The
    per-day z-score then centres the vector, which is what stops the zero block from
    becoming an unintended group bet.

    With ``halflife`` the event scores are decayed forward into a daily state first, which
    is the deployable form (coverage ~300 names/day instead of ~25).
    """
    frame = pairs.dropna().groupby(["date", "ticker"], as_index=False)["value"].mean()
    if halflife:
        dates = pd.DatetimeIndex(sorted(universe["date"].unique()))
        wide = (frame.pivot(index="date", columns="ticker", values="value")
                .reindex(dates).fillna(0.0))
        wide = wide.ewm(halflife=halflife, adjust=False).mean()
        frame = wide.stack().rename("value").reset_index()
        frame.columns = ["date", "ticker", "value"]
    grid = universe[["date", "ticker"]].drop_duplicates().merge(
        frame, on=["date", "ticker"], how="left")
    grid["value"] = grid["value"].fillna(0.0)
    grouped = grid.groupby("date")["value"]
    grid["value"] = ((grid["value"] - grouped.transform("mean")) /
                     grouped.transform("std").replace(0, 1))
    return grid.dropna(subset=["value"])


def score_factor(grid: pd.DataFrame, ret_table: pd.DataFrame, sectors) -> float:
    return round(evaluate.score(grid, ret_table, sectors)["score (mean daily rank IC)"], 5)


def expand_to_dates(events: pd.DataFrame, contributions: np.ndarray) -> pd.DataFrame:
    """Spread each event's per-horizon contribution onto the calendar date it lands on."""
    days = fx.return_wide().index
    position = {d: i for i, d in enumerate(days)}
    dates, tickers, values = [], [], []
    for index, (session, ticker) in enumerate(zip(events["session"], events["ticker"])):
        start = position[session]
        for h in range(1, fx.HORIZONS + 1):
            step = start + h - 1
            if step >= len(days):
                break
            dates.append(days[step])
            tickers.append(ticker)
            values.append(contributions[index, h - 1])
    return pd.DataFrame({"date": dates, "ticker": tickers, "value": values})


# ------------------------------------------------------------------------- S0
def stage0(events, car, universe, ret_table, sectors) -> dict:
    print("\n=========== S0: event impulse response (kernel) ===========")
    train = (events["year"] == 2024).to_numpy()
    done = train & np.isfinite(car[:, 0]) & events["y"].notna().to_numpy()
    print(f"2024 events usable: {done.sum():,}")

    cut = events.loc[done, "reaction"].quantile([1 / 3, 2 / 3]).to_numpy()
    bucket = np.digitize(events["reaction"].fillna(0.0).to_numpy(), cut)
    cells = events["primary_item"].where(events["primary_item"].isin(TOP_ITEMS), "other")

    kernels, curves = {}, []
    for name in sorted(cells.unique()):
        for b in range(3):
            mask = done & (cells == name).to_numpy() & (bucket == b)
            if mask.sum() < 150:
                continue
            g, se, n_days = fx.day_clustered_mean(car[mask], events.loc[mask, "session"])
            kernels[(name, b)] = np.diff(np.concatenate([[0.0], g]))
            peak = int(np.nanargmax(np.abs(g)))
            curves.append({
                "item": str(name), "bucket": int(b), "events": int(mask.sum()), "days": int(n_days),
                "peak_h": peak + 1, "peak_car_pct": round(float(g[peak]) * 100, 4),
                "peak_t": round(float(g[peak] / se[peak]), 2) if se[peak] else None,
            })
    curves_df = pd.DataFrame(curves)
    curves_df["abs_t"] = curves_df["peak_t"].abs()
    curves_df = curves_df.sort_values("abs_t", ascending=False).drop(columns="abs_t")
    print(curves_df.head(10).to_string(index=False))
    strong = curves_df[curves_df["peak_t"].abs() > 2]
    print(f"cells with |t| > 2 on 2024: {len(strong)} of {len(curves_df)}")

    contributions = np.zeros((len(events), fx.HORIZONS))
    for (name, b), delta in kernels.items():
        contributions[(cells == name).to_numpy() & (bucket == b)] = delta

    pairs = expand_to_dates(events, contributions)
    out = {}
    for label, window in (("2024", Y2024), ("2025", Y2025)):
        subset = pairs[(pairs["date"] >= pd.Timestamp(window[0])) &
                       (pairs["date"] <= pd.Timestamp(window[1]))]
        grid = universe[(universe["date"] >= pd.Timestamp(window[0])) &
                        (universe["date"] <= pd.Timestamp(window[1]))]
        out[label] = score_factor(to_grid(subset, grid), ret_table, sectors)
        print(f"  kernel factor IC {label}: {out[label]:+.5f}")

    return {"ic_2024": out["2024"], "ic_2025": out["2025"], "n_cells": len(kernels),
            "n_strong": int(len(strong)), "curves": curves_df.to_dict("records")}


# ------------------------------------------------------------------------- S1
def stage1(events, embeddings, universe, ret_table, sectors) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge

    print("\n=========== S1: trainable text projection ===========")
    train_mask = (events["year"] == 2024).to_numpy() & events["y"].notna().to_numpy()
    valid_mask = (events["year"] == 2025).to_numpy() & events["y"].notna().to_numpy()
    train_idx, valid_idx = events.index[train_mask], events.index[valid_mask]

    X_train, y_train = embeddings[train_mask].astype(np.float64), events.loc[train_idx, "y"].to_numpy()
    X_valid = embeddings[valid_mask].astype(np.float64)
    mean, std = X_train.mean(0), X_train.std(0) + 1e-8
    X_train, X_valid = (X_train - mean) / std, (X_valid - mean) / std

    quarters = pd.qcut(events.loc[train_idx, "session"].rank(method="dense"), 4,
                       labels=False).to_numpy()
    best = None
    for components in (4, 8, 16, 32):
        pca = PCA(n_components=components, random_state=0).fit(X_train)
        Z = pca.transform(X_train)
        for alpha in (10.0, 100.0, 1000.0, 10000.0):
            errors = []
            for fold in range(4):
                inner, outer = quarters != fold, quarters == fold
                model = Ridge(alpha=alpha).fit(Z[inner], y_train[inner])
                errors.append(np.mean((model.predict(Z[outer]) - y_train[outer]) ** 2))
            mse = float(np.mean(errors))
            if best is None or mse < best["mse"]:
                best = {"components": components, "alpha": alpha, "mse": mse}
    print(f"  chosen on 2024 quarter-CV: PCA({best['components']}) ridge alpha={best['alpha']:.0f}"
          f"  cv mse={best['mse']:.3e}  var(y)={y_train.var():.3e}")

    pca = PCA(n_components=best["components"], random_state=0).fit(X_train)
    Z = pca.transform(X_train)
    frame = events.copy()
    frame["proj"] = np.nan
    # out-of-fold for 2024 so the feature is honest for the GBM that consumes it
    for fold in range(4):
        inner, outer = quarters != fold, quarters == fold
        model = Ridge(alpha=best["alpha"]).fit(Z[inner], y_train[inner])
        frame.loc[train_idx[outer], "proj"] = model.predict(Z[outer])
    full = Ridge(alpha=best["alpha"]).fit(Z, y_train)
    frame.loc[valid_idx, "proj"] = full.predict(pca.transform(X_valid))

    real = daily_ic(frame, "proj", Y2025)
    oof = daily_ic(frame, "proj", Y2024)

    perm_y = y_train.copy()
    RNG.shuffle(perm_y)
    perm_model = Ridge(alpha=best["alpha"]).fit(Z, perm_y)
    frame["proj_perm"] = np.nan
    frame.loc[valid_idx, "proj_perm"] = perm_model.predict(pca.transform(X_valid))
    floor = daily_ic(frame, "proj_perm", Y2025)

    print(f"  2024 OOF event IC: {oof['ic']} (t={oof['t']})")
    print(f"  2025     event IC: {real['ic']} (t={real['t']})   permutation floor: {floor['ic']} (t={floor['t']})")

    subset = frame.loc[valid_idx]
    grid = universe[universe["date"] >= pd.Timestamp("2025-01-01")]
    pairs = pd.DataFrame({"date": subset["session"].to_numpy(),
                          "ticker": subset["ticker"].to_numpy(),
                          "value": subset["proj"].to_numpy()})
    dense = score_factor(to_grid(pairs, grid), ret_table, sectors)
    print(f"  2025 dense IC from event scores: {dense:+.5f}")
    return {"chosen": best, "ic_2024_oof": oof, "ic_2025": real,
            "floor_2025": floor, "dense_2025": dense, "events": frame}


# ------------------------------------------------------------------------- S2
def stage2(frame, universe, ret_table, sectors) -> dict:
    import lightgbm as lgb

    print("\n=========== S2: low-capacity GBM ===========")
    frame = frame.copy()
    for item in TOP_ITEMS:
        frame[f"item_{item}"] = frame["items"].map(
            lambda s, c=item: float(c in filings.item_list(s)))
    ordered = frame.sort_values(["ticker", "session"])
    frame["days_since_prev"] = (ordered.groupby("ticker")["session"].diff().dt.days
                                .reindex(frame.index).fillna(999))

    price_features = ["reaction", "abs_reaction"]
    features = [f"item_{i}" for i in TOP_ITEMS] + [
        "n_items", "is_amendment", "is_exhibit", "log_chars",
        "p_pos", "p_neg", "p_neu", *price_features,
        "days_since_prev", "proj",
    ]
    train_mask = (frame["year"] == 2024).to_numpy() & frame["y"].notna().to_numpy()
    valid_mask = (frame["year"] == 2025).to_numpy() & frame["y"].notna().to_numpy()
    valid_idx = frame.index[valid_mask]

    params = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
                  min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7, num_threads=4,
                  deterministic=True)

    def fit_predict(labels, columns):
        model = lgb.train(params, lgb.Dataset(frame.loc[train_mask, columns], label=labels),
                          num_boost_round=200)
        return model, model.predict(frame.loc[valid_mask, columns])

    y_train = frame.loc[train_mask, "y"].to_numpy()
    horizon = universe[universe["date"] >= pd.Timestamp("2025-01-01")]

    def evaluate(prediction, column):
        frame[column] = np.nan
        frame.loc[valid_idx, column] = prediction
        subset = frame.loc[valid_idx]
        pairs = pd.DataFrame({"date": subset["session"].to_numpy(),
                              "ticker": subset["ticker"].to_numpy(),
                              "value": subset[column].to_numpy()})
        out = {"ic_2025": daily_ic(frame, column, Y2025),
               "dense_2025": score_factor(to_grid(pairs, horizon), ret_table, sectors)}
        for halflife in (5, 21):
            out[f"decay{halflife}_2025"] = score_factor(
                to_grid(pairs, horizon, halflife=halflife), ret_table, sectors)
        return out

    model, prediction = fit_predict(y_train, features)
    full = evaluate(prediction, "gbm")

    # attribution: if the edge survives without the price features, it is news; if it
    # collapses, the GBM is a re-packaging of the 1-day reversal (trial 0006).
    text_only = [c for c in features if c not in price_features]
    _, text_prediction = fit_predict(y_train, text_only)
    without_price = evaluate(text_prediction, "gbm_text")

    shuffled = y_train.copy()
    RNG.shuffle(shuffled)
    _, perm_pred = fit_predict(shuffled, features)
    floor = evaluate(perm_pred, "gbm_perm")

    importance = pd.Series(model.feature_importance("gain"), index=features).sort_values(ascending=False)
    print(f"  top features by gain: {', '.join(importance.head(6).index)}")
    print(f"  full     2025 event IC {full['ic_2025']['ic']} (t={full['ic_2025']['t']})  "
          f"dense {full['dense_2025']:+.5f}  decay5 {full['decay5_2025']:+.5f}  "
          f"decay21 {full['decay21_2025']:+.5f}")
    print(f"  text-only 2025 event IC {without_price['ic_2025']['ic']} "
          f"(t={without_price['ic_2025']['t']})  dense {without_price['dense_2025']:+.5f}")
    print(f"  shuffled 2025 event IC {floor['ic_2025']['ic']} (t={floor['ic_2025']['t']})  "
          f"dense {floor['dense_2025']:+.5f}")

    return {"full": full, "text_only": without_price, "floor": floor,
            "importance": {k: float(v) for k, v in importance.head(10).items()}}


def main() -> int:
    events, embeddings = fx.build_events()
    wide = fx.return_wide()
    car = fx.car(events, wide)
    universe = wide.stack().rename("ret").reset_index()[["date", "ticker"]]
    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors = filings.companies()

    print(f"events {len(events):,}  2024 {(events['year'] == 2024).sum():,}  "
          f"2025 {(events['year'] == 2025).sum():,}  labelled {events['y'].notna().sum():,}")

    s0 = stage0(events, car, universe, ret_table, sectors)
    s1 = stage1(events, embeddings, universe, ret_table, sectors)
    s2 = stage2(s1["events"], universe, ret_table, sectors)

    summary = {"s0": s0, "s1": {k: v for k, v in s1.items() if k != "events"}, "s2": s2}
    (HERE / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nwrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
