"""Trial 0026 -- post-2000 momentum research that changes the ranking.

12-1 momentum is 1993.  Much of what came after improves it only at the portfolio level --
volatility scaling (Barroso & Santa-Clara), bear-market conditioning (Daniel & Moskowitz) --
and any of those is a positive scalar times the factor, which leaves a cross-sectional rank
completely unchanged.  They cannot help here.

Three strands do change the ordering, and none has been tested in this project:

  Lee & Swaminathan (2000)   momentum survives among low-turnover names and reverses among
                             high-turnover ones -> interaction with turnover
  George & Hwang (2004)      proximity to the 52-week high subsumes past return
  Da, Gurun & Warachka (2014) gradual information diffusion: a smooth past path carries
                             stronger momentum than a jumpy one

Tested as conditioners of 12-1 momentum, chosen on 2024, judged on 2025.

    python trials/0026_momentum-conditioners/run.py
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
WEIGHTS = (0.0, 0.15, 0.3, 0.5)


def features() -> dict[str, pd.DataFrame]:
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    volume = panel.pivot(index="date", columns="ticker", values="volume").sort_index()
    close = close.reindex(volume.index).loc[:END]
    volume = volume.loc[:END]
    daily = close.pct_change()

    mom = close.shift(21) / close.shift(252) - 1.0
    # Lee & Swaminathan: recent turnover against the name's own norm, negated so that
    # "low turnover" is the positive side of the conditioner
    turnover = -(volume.rolling(21, min_periods=15).mean() /
                 volume.rolling(252, min_periods=200).mean())
    # George & Hwang: distance below the 52-week high
    high52 = close / close.rolling(252, min_periods=200).max() - 1.0
    # Da et al: how smooth the path was -- the ratio of the mean return to the mean
    # absolute return is high when the drift is steady and low when it is jumpy
    smooth = (daily.rolling(252, min_periods=200).mean().abs() /
              daily.rolling(252, min_periods=200).apply(lambda x: np.abs(x).mean(), raw=True))
    # residual momentum: 12-1 return of the market-demeaned daily series
    market = daily.mean(axis=1)
    demeaned = daily.sub(market, axis=0)
    resid_mom = demeaned.rolling(252, min_periods=200).apply(
        lambda x: (np.prod(1 + x) - 1) if np.isfinite(x).all() else np.nan, raw=True)
    return {"mom": mom, "turnover": turnover, "high52": high52,
            "smooth": smooth, "resid_mom": resid_mom}


def to_long(wide: pd.DataFrame, name: str) -> pd.DataFrame:
    long = wide.stack().rename(name).reset_index()
    long.columns = ["date", "ticker", name]
    return long


def main() -> int:
    feats = features()
    names = list(feats)
    frame = to_long(feats[names[0]], names[0])
    for name in names[1:]:
        frame = frame.merge(to_long(feats[name], name), on=["date", "ticker"], how="outer")
    for name in names:
        grouped = frame.groupby("date")[name]
        frame[name + "_z"] = ((frame[name] - grouped.transform("mean")) /
                              grouped.transform("std").replace(0, np.nan))
    print(f"panel rows {len(frame):,}")

    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors = filings.companies()

    def score(column_vals: pd.Series, window) -> float:
        subset = frame.assign(value=column_vals)
        subset = subset[(subset["date"] >= pd.Timestamp(window[0])) &
                        (subset["date"] <= pd.Timestamp(window[1]))].dropna(subset=["value"])
        return evaluate.score(subset[["date", "ticker", "value"]], ret_table,
                              sectors)["score (mean daily rank IC)"]

    print("\n--- standalone conditioners (2024 / 2025) ---")
    single = {}
    for name in names:
        column = name + "_z"
        single[name] = {year: score(frame[column], window) for year, window in YEARS.items()}
        print(f"  {name:<10} 2024 {single[name]['2024']:+.5f}  2025 {single[name]['2025']:+.5f}")

    print("\n--- momentum plus a conditioner, weight chosen on 2024 ---")
    results = {}
    for name in names[1:]:
        rows = []
        for weight in WEIGHTS:
            blended = frame["mom_z"] + weight * frame[name + "_z"]
            record = {"w": weight}
            for year, window in YEARS.items():
                record[year] = score(blended, window)
            rows.append(record)
            print(f"  mom + {weight:<4} * {name:<10} 2024 {record['2024']:+.5f}  "
                  f"2025 {record['2025']:+.5f}")
        best = max(rows, key=lambda r: r["2024"])
        results[name] = {"rows": rows, "best_on_2024": best}
        print(f"    -> best on 2024: w={best['w']}, 2025 becomes {best['2025']:+.5f}")

    baseline = {year: single["mom"][year] for year in YEARS}
    print(f"\n  baseline (pure 12-1 momentum): 2024 {baseline['2024']:+.5f}  "
          f"2025 {baseline['2025']:+.5f}")

    (HERE / "metrics.json").write_text(json.dumps(
        {"single": single, "combos": results, "baseline": baseline},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
