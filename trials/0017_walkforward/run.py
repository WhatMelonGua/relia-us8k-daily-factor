"""Trial 0017 -- walk-forward instead of a static split, with recency weighting.

The critique is right on one point that matters: a static "train on 2024, judge 2025" split
is not how the model will be used.  When it predicts November 2026 it will have every filing
up to that morning.  So the evaluation has been conservative -- and, more importantly, it has
never tested whether *recent* data deserves more weight than distant data.

Three training schemes, same features, same low-capacity model:

    static       fit on 2024, predict 2025                (what the pipeline does today)
    expanding    for each block, fit on everything before the block, predict the block
    expanding+w  same, but training rows are weighted by exp(-age / half-life)

If memory-as-prior has any content, the third should beat the other two.  If recency does not
matter, all three agree and the idea is empty.

    python trials/0017_walkforward/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.model import news as prod  # noqa: E402

HALFLIVES = (126, 252, 504)


def rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x), dtype=float)
    out[order] = np.arange(len(x), dtype=float)
    s = x[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            out[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return out


def daily_ic(frame: pd.DataFrame, column: str) -> dict:
    subset = frame.dropna(subset=[column, "y"])
    ics = []
    for _, g in subset.groupby("session"):
        if len(g) < 8 or g[column].nunique() < 2:
            continue
        a, b = rank(g[column].to_numpy(float)), rank(g["y"].to_numpy(float))
        a, b = a - a.mean(), b - b.mean()
        denominator = np.sqrt((a * a).sum() * (b * b).sum())
        if denominator:
            ics.append(float((a * b).sum() / denominator))
    if not ics:
        return {"ic": None, "t": None, "days": 0}
    ics = np.asarray(ics)
    std = ics.std(ddof=1) if len(ics) > 1 else 0.0
    return {"ic": round(float(ics.mean()), 5),
            "t": round(float(ics.mean() / (std / np.sqrt(len(ics)))), 2) if std else None,
            "days": int(len(ics))}


def fit_predict(train: pd.DataFrame, predict: pd.DataFrame, columns: list[str],
                halflife: float | None) -> np.ndarray:
    import lightgbm as lgb

    weights = None
    if halflife:
        age = (train["session"].max() - train["session"]).dt.days.to_numpy(float)
        weights = np.exp(-np.log(2) * age / halflife)
        weights = weights / weights.mean()
    model = lgb.train(prod.PARAMS,
                      lgb.Dataset(train[columns], label=train["y"], weight=weights),
                      num_boost_round=prod.ROUNDS)
    return model.predict(predict[columns])


def main() -> int:
    frame = prod.event_table("train")
    columns = prod.features(frame)
    labelled = frame[frame["y"].notna()].copy()
    labelled["block"] = (labelled["session"].dt.year.astype(str) + "H"
                         + np.where(labelled["session"].dt.month <= 6, "1", "2"))
    blocks = sorted(labelled["block"].unique())
    print(f"events {len(frame):,}  labelled {len(labelled):,}  blocks {blocks}")

    results = {}

    # --- static: fit 2024, predict 2025
    fit = labelled[labelled["session"].dt.year == 2024]
    target = labelled[labelled["session"].dt.year == 2025]
    target = target.assign(static=fit_predict(fit, target, columns, None))
    results["static_2025"] = daily_ic(target, "static")
    print(f"  static (2024 -> 2025)        : {results['static_2025']}")

    # --- expanding, plain and recency-weighted
    for halflife in (None, *HALFLIVES):
        pieces = []
        for block in blocks:
            block_rows = labelled[labelled["block"] == block]
            history = labelled[labelled["session"] < block_rows["session"].min()]
            if len(history) < 1500 or len(block_rows) < 300:
                continue
            prediction = fit_predict(history, block_rows, columns, halflife)
            pieces.append(block_rows.assign(pred=prediction))
            score = daily_ic(block_rows.assign(pred=prediction), "pred")
            print(f"    block {block}: fit {len(history):>5} rows -> IC {score['ic']} "
                  f"(t={score['t']})")
        if not pieces:
            continue
        combined = pd.concat(pieces)
        key = "expanding" if halflife is None else f"expanding_w{halflife}"
        results[f"{key}_all"] = daily_ic(combined, "pred")
        late = combined[combined["block"] == "2025H2"]
        results[f"{key}_2025H2"] = daily_ic(late, "pred")
        print(f"  {key:<28}: all blocks {results[f'{key}_all']}   "
              f"2025H2 {results[f'{key}_2025H2']}")

    print("\n--- summary ---")
    for key, value in results.items():
        print(f"  {key:<28} IC {value['ic']}  t={value['t']}  days={value['days']}")

    (HERE / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
