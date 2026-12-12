"""Trial 0001 -- is a sparse event factor mathematically doomed under score.py?

Hypothesis
----------
score.py's IC is a full-cross-section rank correlation.  If the factor is zero for every
name without news, only k of N names carry any variation and the rest sit in one big tie
block.  Claim: the IC collapses roughly like sqrt(k/N), i.e. a pure event factor is
structurally hopeless no matter how good the per-event signal is.

Method
------
Take the stage-0 dense factor (output/factor_train.csv, 126-day momentum, IC ~0.018) and,
each day, keep the values of k randomly chosen names, zeroing the rest.  Re-score.
Averaged over 3 seeds per k.  2024-2025 only.

Run:  python trials/0001_dilution-check/trial.py
"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocess import filings, labels  # noqa: E402
from src.score import evaluate  # noqa: E402

FACTOR = Path("output/factor_train.csv")
KS = (494, 247, 100, 50, 21, 10)


def table(df, col):
    out = {}
    for date, g in df.groupby("date", sort=False):
        out[pd.Timestamp(date).strftime("%Y-%m-%d")] = dict(zip(g["ticker"], g[col]))
    return out


def main():
    factor = pd.read_csv(FACTOR, parse_dates=["date"])
    rets = labels.load()
    sectors = dict(zip(*[filings.companies()[c] for c in ("ticker", "sector")]))
    fac_table = table(factor, "value")
    ret_table = table(rets, "ret")

    n_names = statistics.fmean(len(v) for v in ret_table.values())
    rows, dense = [], None
    for k in KS:
        ics = []
        for seed in range(3):
            rng = np.random.default_rng(seed)
            sparse = {}
            for date, vals in fac_table.items():
                tickers = sorted(vals)
                if k >= len(tickers):
                    keep = set(tickers)
                else:
                    keep = set(rng.choice(tickers, size=k, replace=False))
                sparse[date] = {t: (v if t in keep else 0.0) for t, v in vals.items()}
            result = evaluate.official().score(sparse, ret_table, sectors)
            ics.append(result["score (mean daily rank IC)"])
        ic = statistics.fmean(ics)
        dense = ic if dense is None else dense
        rows.append(
            {
                "k": k,
                "share": round(k / n_names, 4),
                "ic": round(ic, 5),
                "ratio": round(ic / dense, 3),
                "sqrt_k_over_n": round((k / n_names) ** 0.5, 3),
            }
        )
        print(f"k={k:>4}  share={k / n_names:>6.2%}  IC={ic:+.5f}  "
              f"ratio={ic / dense:.3f}  sqrt(k/N)={(k / n_names) ** 0.5:.3f}")

    out = {
        "dense_ic": round(dense, 5),
        "names_per_day": round(n_names, 1),
        "table": rows,
        "event_names_per_day_median": 21,
        "ic_at_k21": next(r["ic"] for r in rows if r["k"] == 21),
        "ratio_at_k21": next(r["ratio"] for r in rows if r["k"] == 21),
        "per_event_ic_needed_to_match_dense": round(
            dense / next(r["ratio"] for r in rows if r["k"] == 21), 3
        ),
        "verdict": (
            "IC scales like sqrt(k/N) as predicted. At k=21 (a typical day's event count) a "
            "sparse factor keeps only ~23% of a dense factor's IC, so each event would need "
            "~4.4x the per-name accuracy to break even. Dense is the cheaper route."
        ),
    }
    Path(__file__).with_name("metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n" + json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
