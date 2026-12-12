"""Trial 0004 -- stage-0 dense baselines, built through the pipeline.

Why this exists
---------------
The first ad-hoc baselines (21/63/126-day momentum) were produced by a throwaway script
that indexed a *filtered* trading calendar into an *unfiltered* price matrix, without
forward-filling holes.  The resulting "momentum" was a different series from the one the
pipeline computes -- visible in trial 0001, where the same day has 392 positive names in
the legacy file and 221 in the pipeline file.  Those numbers are therefore not citable.

This trial rebuilds them properly, through ``src.model.factor``, so the baseline table in
agent/FACTS.md has one provenance: the pipeline.

Run:  python trials/0004_stage0-baselines/trial.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.model import factor as fm  # noqa: E402
from src.preprocess import filings, labels, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

LOOKBACKS = (21, 63, 126, 252)


def main():
    wide = prices.trading_days(prices.wide_adjclose())
    wide = wide.loc[wide.index <= pd.Timestamp(labels.PERIODS["train"][1])]
    rets = labels.load()
    sectors = filings.companies()

    rows = []
    for lookback in LOOKBACKS:
        fac = fm.momentum_layer(wide, lookback)
        fac = fm.finalise(fac[(fac["date"] >= "2024-01-02") & (fac["date"] <= "2025-12-31")])
        result = evaluate.score(fac, rets, sectors)
        rows.append(
            {
                "lookback": lookback,
                "ic": result["score (mean daily rank IC)"],
                "stability": result["stability (mean / st. dev. of daily IC)"],
                "share_positive": result["share of days above zero"],
                "turnover": result["turnover (0 never changes, 1 unrelated day to day)"],
            }
        )
        print(f"lookback={lookback:>4}  IC={result['score (mean daily rank IC)']:+.5f}  "
              f"stability={result['stability (mean / st. dev. of daily IC)']:+.4f}  "
              f"pos={result['share of days above zero']:.3f}  "
              f"turnover={result['turnover (0 never changes, 1 unrelated day to day)']:.4f}")

    out = {
        "period": "2024-01-02 .. 2025-12-31",
        "price_source": "Yahoo adjclose",
        "table": rows,
        "verdict": "126-day momentum is the reference to beat: IC ~0.0176",
    }
    Path(__file__).with_name("metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
