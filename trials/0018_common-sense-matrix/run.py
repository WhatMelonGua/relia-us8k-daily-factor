"""Is there a stable "common sense matrix"?

The proposal: estimate a matrix M[news type, company state] -> expected next-day excess
return from long history (the "common sense"), then apply it to recent observations to
produce the current signal.

That works if and only if M is stable over time.  So estimate M twice -- once on 2024, once
on 2025 -- and correlate the two.  If the correlation is near zero, M is not a prior, it is a
snapshot of that year's market, and applying the 2024 matrix to 2025 is applying a stale
snapshot.

Also report how many events each cell has, because a per-company version of the matrix is the
other way to read the idea, and the sample size decides whether that is even possible.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.model import news as prod  # noqa: E402

ITEMS = ("2.02", "5.02", "1.01", "8.01", "7.01", "2.03", "5.07", "9.01", "3.02", "5.03")


def main() -> int:
    frame = prod.event_table("train")
    frame["primary_item"] = frame["items"].map(lambda s: (prod.filings.item_list(s) or [""])[0])
    frame = frame.dropna(subset=["y", "reaction"])

    # causal terciles per year, so both matrices are built the same way
    frame["bucket"] = np.nan
    for year in (2024, 2025):
        mask = frame["session"].dt.year == year
        cuts = frame.loc[mask, "reaction"].quantile([1 / 3, 2 / 3]).to_numpy()
        frame.loc[mask, "bucket"] = np.digitize(frame.loc[mask, "reaction"], cuts)
    frame["cell"] = frame["primary_item"] + "|" + frame["bucket"].astype(int).astype(str)

    pivots = {}
    for year in (2024, 2025):
        subset = frame[frame["session"].dt.year == year]
        pivots[year] = subset.groupby("cell").agg(
            mean_y=("y", "mean"), n=("y", "size"))

    both = pivots[2024].join(pivots[2025], lsuffix="_24", rsuffix="_25", how="inner")
    both = both[(both["n_24"] >= 50) & (both["n_25"] >= 50)]
    print(f"cells present in both years with >=50 events: {len(both)}")
    print(both.round(5).to_string())

    if len(both) >= 5:
        corr = both["mean_y_24"].corr(both["mean_y_25"], method="spearman")
        pearson = both["mean_y_24"].corr(both["mean_y_25"])
        sign_match = (np.sign(both["mean_y_24"]) == np.sign(both["mean_y_25"])).mean()
        print(f"\n  cell-mean correlation 2024 vs 2025")
        print(f"    Spearman {corr:+.3f}   Pearson {pearson:+.3f}   same sign {sign_match:.0%}")
    else:
        corr = pearson = sign_match = None

    # how big would a per-company matrix be?
    per_company = frame.groupby(["ticker", "primary_item"]).size()
    print(f"\n  per-company x item cells: {len(per_company)} across {frame['ticker'].nunique()} "
          f"companies and {frame['primary_item'].nunique()} item types")
    print(f"  events per populated cell: median {per_company.median():.0f}, "
          f"mean {per_company.mean():.2f}")
    full_grid = frame["ticker"].nunique() * len(ITEMS)
    print(f"  events per cell if the grid were complete ({full_grid} cells): "
          f"{len(frame) / full_grid:.2f}")

    out = {"cells": int(len(both)),
           "spearman": float(corr) if corr is not None else None,
           "pearson": float(pearson) if pearson is not None else None,
           "same_sign_share": float(sign_match) if sign_match is not None else None,
           "events_per_company_item_cell": float(frame.shape[0] / full_grid),
           "table": both.round(6).reset_index().to_dict("records")}
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"\nwrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
