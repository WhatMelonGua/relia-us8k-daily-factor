"""Trial 0012 -- rebuild the base, then re-fit the news weight on top of it.

trial 0011 showed the base was the weak part: 12-1 momentum (skip the most recent month)
beats plain 12-month momentum in BOTH years (0.0317/0.0256 vs 0.0276/0.0234), and a ridge
combination of nine price factors is better again with markedly higher stability.

So the question from trial 0010 has to be asked again against the better base: how much is
the news overlay worth now?  Same rule: the chosen lambda must improve BOTH years.

    python trials/0012_refit-combine/run.py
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


zoo = load("trial0011", HERE.parent / "0011_price-zoo/run.py")
combine = load("trial0010", HERE.parent / "0010_combine/run.py")

from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}
LAMBDAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def score_years(frame: pd.DataFrame, ret_table, sectors) -> dict:
    out = {}
    for year, window in YEARS.items():
        subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                       (frame["date"] <= pd.Timestamp(window[1]))]
        result = evaluate.score(subset[["date", "ticker", "value"]], ret_table, sectors)
        out[year] = result["score (mean daily rank IC)"]
        out[f"stab_{year}"] = result["stability (mean / st. dev. of daily IC)"]
        out[f"turn_{year}"] = result["turnover (0 never changes, 1 unrelated day to day)"]
    return out


def main() -> int:
    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors = filings.companies()
    universe = rets[["date", "ticker"]].drop_duplicates()
    label = rets[["date", "ticker", "ret_excess"]]

    features = zoo.price_features()
    names = list(features)
    panel = zoo.to_long(features[names[0]], names[0])
    for name in names[1:]:
        panel = panel.merge(zoo.to_long(features[name], name), on=["date", "ticker"], how="outer")
    panel = zoo.zscore_by_day(panel, names)

    # ridge combination, fitted on 2024 only
    same_sign = ["mom12_1", "mom12", "mom12_scaled", "mom6", "mom3",
                 "dist_high", "mom5", "mom21", "vol_252"]
    train = panel.merge(label, on=["date", "ticker"], how="inner").dropna(subset=["ret_excess"])
    train = train[(train["date"] >= pd.Timestamp(YEARS["2024"][0])) &
                  (train["date"] <= pd.Timestamp(YEARS["2024"][1]))].dropna()
    from sklearn.linear_model import Ridge
    ridge = Ridge(alpha=1.0).fit(train[same_sign].to_numpy(float),
                                 train["ret_excess"].to_numpy())

    panel["combo"] = panel[same_sign].fillna(0.0).to_numpy() @ ridge.coef_
    bases = {
        "mom12": panel[["date", "ticker", "mom12"]].rename(columns={"mom12": "value"}),
        "mom12_1": panel[["date", "ticker", "mom12_1"]].rename(columns={"mom12_1": "value"}),
        "combo": panel[["date", "ticker", "combo"]].rename(columns={"combo": "value"}),
    }

    # news overlay from trial 0010 (GBM: 2024 out-of-fold, 2025 out-of-time)
    events, _ = combine.fx.build_events()
    events["news"] = combine.gbm_scores(events)
    overlay = events.dropna(subset=["news"])[["session", "ticker", "news"]].rename(
        columns={"session": "date", "news": "value"})
    overlay = universe.merge(overlay, on=["date", "ticker"], how="left")
    overlay["value"] = overlay["value"].fillna(0.0)
    overlay = combine.zscore_by_day(overlay)[["date", "ticker", "value"]].rename(
        columns={"value": "news"})
    print(f"news overlay rows: {len(overlay):,}")

    rows = []
    for base_name, base in bases.items():
        base = base.dropna()
        base = base.groupby(["date", "ticker"], as_index=False)["value"].mean()
        grouped = base.groupby("date")["value"]
        base["value"] = ((base["value"] - grouped.transform("mean")) /
                         grouped.transform("std").replace(0, np.nan))
        base = base.dropna().rename(columns={"value": "base"})
        merged = base.merge(overlay, on=["date", "ticker"], how="outer")
        merged["base"] = merged["base"].fillna(0.0)
        merged["news"] = merged["news"].fillna(0.0)
        for lam in LAMBDAS:
            frame = merged.assign(value=merged["base"] + lam * merged["news"])
            result = score_years(frame, ret_table, sectors)
            rows.append({"base": base_name, "lambda": lam, **result})
            print(f"  {base_name:<8} lambda={lam:<5} 2024 {result['2024']:+.5f} "
                  f"2025 {result['2025']:+.5f}  stab {result['stab_2024']:+.3f}/"
                  f"{result['stab_2025']:+.3f}  turn {result['turn_2025']:.3f}")

    table = pd.DataFrame(rows)
    table["weaker"] = table[["2024", "2025"]].min(axis=1)
    base_lookup = table[table["lambda"] == 0.0].set_index("base")["weaker"]
    table["gain_vs_its_base"] = table["weaker"] - table["base"].map(base_lookup)
    best = table.loc[table["weaker"].idxmax()]
    print("\n" + table.round(5).to_string(index=False))
    print(f"\nbest by weaker year: base={best['base']} lambda={best['lambda']} "
          f"-> 2024 {best['2024']:+.5f} / 2025 {best['2025']:+.5f} "
          f"(+{best['gain_vs_its_base']:+.5f} over its own base)")

    (HERE / "metrics.json").write_text(json.dumps(
        {"table": rows, "best": best.to_dict(), "ridge_weights": dict(zip(same_sign, ridge.coef_))},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
