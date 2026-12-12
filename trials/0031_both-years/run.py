"""Trial 0031 -- train on 2024+2025 and look at both years, plus the reverse direction.

Two different questions get answered here and they must not be confused.

  (a) IN SAMPLE.  Fit on 2024+2025 together, predict both.  This is what the model looks like
      when it has already seen the answers.  It is a ceiling, not a forecast: this is exactly
      the configuration P-26 warns about, and the number is guaranteed to be optimistic.  It is
      useful only for measuring how much the honest numbers are penalised.

  (b) REVERSE.  Fit on 2025 only, predict 2024.  This one is honest -- the model never sees a
      2024 row -- and it has never been run in this project.  Every validation so far has gone
      forward in time; if the predictor/return relation is real rather than a 2024 artefact, it
      should survive running backwards too.  A predictor that only works forward is one whose
      effect arrived with the market regime rather than with the data.

  (c) FORWARD, for reference: fit on 2024, predict 2025 (the number reported in ADR-019).

Scored both as the ensemble alone and as the full shipped factor.

    python trials/0031_both-years/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.model import ensemble  # noqa: E402
from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

WEIGHTS = {"momentum": 1.0, "turnover": 0.15, "ensemble": 0.10}
END = pd.Timestamp("2025-12-31")


def main() -> int:
    frame = ensemble.panel("train")
    labelled = frame[frame["excess"].notna()]
    inputs = list(ensemble.FEATURES)

    def fit_on(years: list[int]) -> pd.DataFrame:
        history = labelled[labelled["date"].dt.year.isin(years)]
        return history

    def predict(history: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
        return ensemble._fit_predict(history, target)

    # ---------- (a) in sample: fit on both years, predict both
    both = fit_on([2024, 2025])
    in_sample = {}
    for year in (2024, 2025):
        rows = frame[frame["date"].dt.year == year]
        in_sample[year] = predict(both, rows)
    # ---------- (b) reverse: fit 2025, predict 2024
    rows_2024 = frame[frame["date"].dt.year == 2024]
    reverse_2024 = predict(fit_on([2025]), rows_2024)
    # ---------- (c) forward: fit 2024, predict 2025
    rows_2025 = frame[frame["date"].dt.year == 2025]
    forward_2025 = predict(fit_on([2024]), rows_2025)

    frame["ens_both"] = np.nan
    frame.loc[rows_2024.index, "ens_both"] = reverse_2024
    frame.loc[rows_2025.index, "ens_both"] = forward_2025
    frame["ens_in_sample"] = np.nan
    frame.loc[in_sample[2024].index if False else
              frame[frame["date"].dt.year == 2024].index, "ens_in_sample"] = in_sample[2024]
    frame.loc[frame[frame["date"].dt.year == 2025].index, "ens_in_sample"] = in_sample[2025]

    # momentum and turnover, same definitions as the shipped factor
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index().loc[:END]
    volume = panel.pivot(index="date", columns="ticker", values="volume").sort_index().loc[:END]
    close = close.reindex(volume.index).loc[:END]
    mom = (close.shift(21) / close.shift(252) - 1.0).stack().rename("mom").reset_index()
    mom.columns = ["date", "ticker", "mom"]
    turn = (-(volume.rolling(21, min_periods=15).mean() /
              volume.rolling(252, min_periods=200).mean())).stack().rename("turn").reset_index()
    turn.columns = ["date", "ticker", "turn"]
    frame = frame.merge(mom, on=["date", "ticker"], how="left").merge(
        turn, on=["date", "ticker"], how="left")
    for column in ("mom", "turn", "ens_both", "ens_in_sample"):
        grouped = frame.groupby("date")[column]
        frame[column + "_z"] = ((frame[column] - grouped.transform("mean")) /
                                grouped.transform("std").replace(0, np.nan))

    frame["factor_out_of_time"] = (WEIGHTS["momentum"] * frame["mom_z"]
                                   + WEIGHTS["turnover"] * frame["turn_z"]
                                   + WEIGHTS["ensemble"] * frame["ens_both_z"])
    frame["factor_in_sample"] = (WEIGHTS["momentum"] * frame["mom_z"]
                                 + WEIGHTS["turnover"] * frame["turn_z"]
                                 + WEIGHTS["ensemble"] * frame["ens_in_sample_z"])

    ret_table = frame[["date", "ticker", "ret"]]
    sectors = filings.companies()

    def ic(column: str, year: int) -> dict:
        subset = frame[(frame["date"].dt.year == year)].dropna(subset=[column])
        return evaluate.score(subset[["date", "ticker", column]].rename(
            columns={column: "value"}), ret_table, sectors)

    print("--- ensemble component alone ---")
    table = {}
    for year in (2024, 2025):
        row = {}
        row["in_sample"] = ic("ens_in_sample_z", year)["score (mean daily rank IC)"]
        row["out_of_time"] = ic("ens_both_z", year)["score (mean daily rank IC)"]
        table[year] = row
        print(f"  {year}: in-sample {row['in_sample']:+.5f}   "
              f"walk-forward {row['out_of_time']:+.5f}")

    print("\n--- full factor ---")
    factor = {}
    for year in (2024, 2025):
        row = {"in_sample": ic("factor_in_sample", year),
               "out_of_time": ic("factor_out_of_time", year)}
        factor[year] = row
        print(f"  {year}: in-sample IC {row['in_sample']['score (mean daily rank IC)']:+.5f} "
              f"(stab {row['in_sample']['stability (mean / st. dev. of daily IC)']:+.3f})   "
              f"walk-forward {row['out_of_time']['score (mean daily rank IC)']:+.5f} "
              f"(stab {row['out_of_time']['stability (mean / st. dev. of daily IC)']:+.3f})")

    inflation = {y: table[y]["in_sample"] - table[y]["out_of_time"] for y in (2024, 2025)}
    print(f"\n  inflation from training on the year being predicted: "
          f"2024 +{inflation[2024]:.5f}, 2025 +{inflation[2025]:.5f}")
    print(f"  reverse test (fit 2025 -> predict 2024): "
          f"ensemble {ic('ens_both_z', 2024)['score (mean daily rank IC)']:+.5f}")

    (HERE / "metrics.json").write_text(json.dumps(
        {"ensemble": table, "factor": factor, "inflation": inflation},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nwrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
