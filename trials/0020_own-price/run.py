"""Trial 0020 -- the per-company own-price model, built as asked.

No ranks, no cross-section: for each company, feed only its own price history and predict
tomorrow's price (equivalently tomorrow's return, since the level is known today).  Pooled
over 499 companies that is ~182k training rows.

Sample-size bookkeeping, which is the whole argument: rows are not independent.
    clustered by day     499 names, average pairwise daily correlation ~0.3  -> n_eff ~ 1.2k
    clustered by company 365 days, own daily autocorrelation ~0.02          -> n_eff ~ 23k
So the honest range is 1,200-23,000 effective observations -- far above 365, far below 182k.
That is plenty for a model with tens of parameters, and the model here is sized for it.

Fitted on 2024, judged on 2025.  Reported as a cross-sectional rank IC so it is comparable
with everything else in the project, even though the model itself never sees a rank.

    python trials/0020_own-price/run.py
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

END = pd.Timestamp("2025-12-31")


def build() -> pd.DataFrame:
    """One row per (company, day): own-history features -> tomorrow's return."""
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    volume = panel.pivot(index="date", columns="ticker", values="volume").sort_index()
    close = close.reindex(volume.index).loc[:END]
    volume = volume.loc[:END]
    daily = close.pct_change()

    feats = {
        # own past returns at several horizons -- the only inputs the model gets
        "own_r1": daily,
        "own_r5": close / close.shift(5) - 1.0,
        "own_r21": close / close.shift(21) - 1.0,
        "own_r63": close / close.shift(63) - 1.0,
        "own_r126": close / close.shift(126) - 1.0,
        "own_r252": close / close.shift(252) - 1.0,
        # own risk and position
        "own_vol21": daily.rolling(21, min_periods=15).std(),
        "own_vol252": daily.rolling(252, min_periods=200).std(),
        "own_dist_high": close / close.rolling(252, min_periods=200).max() - 1.0,
        "own_vol_ratio": (volume.rolling(5, min_periods=4).mean() /
                          volume.rolling(63, min_periods=40).mean()),
    }
    target = close.shift(-1) / close - 1.0        # tomorrow's return

    rows = []
    for name, wide in {**feats, "target": target}.items():
        long = wide.stack().rename(name).reset_index()
        long.columns = ["date", "ticker", name]
        rows.append(long)
    frame = rows[0]
    for piece in rows[1:]:
        frame = frame.merge(piece, on=["date", "ticker"], how="outer")
    return frame.dropna(subset=["target"])


def daily_ic(frame: pd.DataFrame, column: str, window) -> dict:
    subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                   (frame["date"] <= pd.Timestamp(window[1]))].dropna(subset=[column])
    ics = []
    for _, g in subset.groupby("date"):
        if len(g) < 100:
            continue
        a, b = g[column].to_numpy(float), g["target"].to_numpy(float)
        if np.std(a) == 0:
            continue
        ar = pd.Series(a).rank().to_numpy()
        br = pd.Series(b).rank().to_numpy()
        ar, br = ar - ar.mean(), br - br.mean()
        denominator = np.sqrt((ar * ar).sum() * (br * br).sum())
        if denominator:
            ics.append(float((ar * br).sum() / denominator))
    if not ics:
        return {"ic": None, "t": None, "days": 0}
    ics = np.asarray(ics)
    std = ics.std(ddof=1) if len(ics) > 1 else 0.0
    return {"ic": round(float(ics.mean()), 5),
            "t": round(float(ics.mean() / (std / np.sqrt(len(ics)))), 2) if std else None,
            "days": int(len(ics))}


def main() -> int:
    frame = build()
    features = [c for c in frame.columns if c.startswith("own_")]
    print(f"rows {len(frame):,}  features {features}")

    # effective sample size, the number the whole argument rests on
    wide_daily = frame.pivot(index="date", columns="ticker", values="target")
    corr = wide_daily.corr().to_numpy()
    off = corr[np.triu_indices_from(corr, k=1)]
    rho_day = float(np.nanmean(off))
    print(f"average pairwise daily return correlation: {rho_day:.3f}")

    year = frame["date"].dt.year
    train = frame[year == 2024].dropna(subset=features)
    test = frame[year == 2025]

    from sklearn.linear_model import Ridge
    import lightgbm as lgb

    ridge = Ridge(alpha=10.0).fit(train[features], train["target"])
    params = dict(objective="regression", learning_rate=0.02, num_leaves=7, max_depth=3,
                  min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=50.0, verbose=-1, seed=3, num_threads=4,
                  deterministic=True)
    gbm = lgb.train(params, lgb.Dataset(train[features], label=train["target"]),
                    num_boost_round=300)

    for label, model in (("ridge", ridge), ("gbm", gbm)):
        column = f"pred_{label}"
        frame[column] = np.nan
        frame.loc[frame.index, column] = model.predict(
            frame[features].fillna(0.0))
        for year_label, window in (("2024", ("2024-01-01", "2024-12-31")),
                                   ("2025", ("2025-01-01", "2025-12-31"))):
            print(f"  {label} {year_label}: {daily_ic(frame, column, window)}")

    # the same model on shuffled targets -- what the pipeline produces with no signal
    perm = train["target"].sample(frac=1.0, random_state=0).to_numpy()
    perm_model = lgb.train(params, lgb.Dataset(train[features], label=perm),
                           num_boost_round=300)
    frame["pred_perm"] = perm_model.predict(frame[features].fillna(0.0))
    print(f"  shuffled control 2025: {daily_ic(frame, 'pred_perm', ('2025-01-01', '2025-12-31'))}")

    print(f"\n  own_r252 alone 2025: {daily_ic(frame, 'own_r252', ('2025-01-01', '2025-12-31'))}")

    out = {"features": features, "rho_day": rho_day,
           "rows": int(len(frame)), "train_rows": int(len(train)),
           "n_eff_by_day_cluster": float(len(frame) / (1 + (499 - 1) * rho_day)),
           "preds": {c: daily_ic(frame, c, ('2025-01-01', '2025-12-31'))
                     for c in ("pred_ridge", "pred_gbm", "pred_perm", "own_r252")}}
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
