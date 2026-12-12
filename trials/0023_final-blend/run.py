"""Trial 0023 -- final blend: 12-1 momentum + the multi-horizon own-price model.

The multi-horizon model is the first own-price variant that is stable across both years
(2024 out-of-fold 0.0163, 2025 0.0237) instead of collapsing in one of them.  It is still
weaker than momentum on its own, so the only question left is whether a small weight on it
improves momentum without costing the other year.

Both sides are out-of-time for both years -- no in-sample number enters the table (P-26).

    python trials/0023_final-blend/run.py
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

WEIGHTS = (0.0, 0.15, 0.25, 0.35, 0.5)
YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}


def main() -> int:
    preds = pd.read_parquet(HERE.parent / "0022_multihorizon/preds.parquet")
    wide = prices.trading_days(prices.wide_adjclose()).loc[:pd.Timestamp("2025-12-31")]
    mom = (wide.shift(21) / wide.shift(252) - 1.0).stack().rename("mom").reset_index()
    mom.columns = ["date", "ticker", "mom"]

    frame = preds.merge(mom, on=["date", "ticker"], how="inner")
    print(f"rows {len(frame):,}")

    for column in ("mom", "pred_multi_h1_2_3_5"):
        grouped = frame.groupby("date")[column]
        frame[column + "_z"] = ((frame[column] - grouped.transform("mean")) /
                                grouped.transform("std").replace(0, np.nan))

    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    sectors = filings.companies()

    rows = []
    for weight in WEIGHTS:
        frame["value"] = ((1 - weight) * frame["mom_z"] +
                          weight * frame["pred_multi_h1_2_3_5_z"])
        record = {"w": weight}
        for year, window in YEARS.items():
            subset = frame[(frame["date"] >= pd.Timestamp(window[0])) &
                           (frame["date"] <= pd.Timestamp(window[1]))].dropna(subset=["value"])
            result = evaluate.score(subset[["date", "ticker", "value"]], ret_table, sectors)
            record[year] = result["score (mean daily rank IC)"]
            record[f"stab_{year}"] = result["stability (mean / st. dev. of daily IC)"]
        rows.append(record)
        print(f"  w={weight:<5} 2024 {record['2024']:+.5f}  2025 {record['2025']:+.5f}"
              f"  stability {record['stab_2024']:+.3f} / {record['stab_2025']:+.3f}")

    table = pd.DataFrame(rows)
    table["weaker"] = table[["2024", "2025"]].min(axis=1)
    table["mean"] = table[["2024", "2025"]].mean(axis=1)
    best = table.loc[table["weaker"].idxmax()]
    print("\n" + table.round(5).to_string(index=False))
    print(f"\nbest by weaker year: w={best['w']} -> 2024 {best['2024']:+.5f} / "
          f"2025 {best['2025']:+.5f}")

    (HERE / "metrics.json").write_text(json.dumps({"table": rows, "best": best.to_dict()},
                                                  indent=2, ensure_ascii=False, default=float),
                                       encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
