"""Trial 0005 -- build and sanity-check the FinBERT tone cache.

Hypothesis
----------
FinBERT (ProsusAI/finbert, BERT-base, pretraining knowledge ends <=2019) can read an 8-K
press release well enough that ``p_neg`` separates obviously bad news from obviously good
news.  If it cannot do that on hand-checkable extremes, no amount of aggregation will
help and the text route is in trouble.

What this records
-----------------
* coverage: how many filings got a usable window, and how long those windows were,
* which document was read (exhibit vs 8-K body),
* a plausibility check: the filings with the highest / lowest ``p_neg`` plus their window
  preview, so a human can say "yes, that is a layoff / that is record earnings".

It claims **no predictive power** -- that is phase-1's job.

Run:  python trials/0005_finbert-tone-encoding/trial.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocess.features import tone  # noqa: E402

TOP_N = 6


def show(rows, label: str) -> None:
    print(f"\n  {label}")
    for row in rows.itertuples():
        preview = (row.preview or "").replace("\n", " ")[:100]
        print(f"    {row.ticker:<6} {str(row.accepted)[:10]} {row.items:<12} "
              f"p_neg={row.p_neg:.3f}  {preview}")


def main():
    splits = sys.argv[1:] or ["train", "test"]
    report = {}
    for split in splits:
        index, sentiment, embeddings = tone.load(split)
        merged = index.merge(sentiment, on="accession")

        lengths = merged["text_len"]
        empty = int((lengths < 50).sum())
        print(f"\n===== {split} =====")
        print(f"filings encoded : {len(merged):,}")
        print(f"embeddings      : {embeddings.shape}")
        print(f"window chars    : median {int(lengths.median())}  mean {int(lengths.mean())}  "
              f"p10 {int(lengths.quantile(.1))}  p90 {int(lengths.quantile(.9))}")
        print(f"near-empty (<50 chars): {empty} ({empty / len(merged):.2%})")
        print(f"document kind   : {merged['kind'].value_counts().to_dict()}")
        print(f"tone means      : p_pos {merged.p_pos.mean():.3f}  "
              f"p_neg {merged.p_neg.mean():.3f}  p_neu {merged.p_neu.mean():.3f}")
        print(f"probabilities sum to 1: "
              f"{bool(np.allclose(merged[['p_pos', 'p_neg', 'p_neu']].sum(1), 1.0, atol=1e-4))}")

        cols = ["ticker", "accepted", "items", "p_neg", "preview"]
        show(merged.nlargest(TOP_N, "p_neg")[cols], "most negative (p_neg)")
        show(merged.nsmallest(TOP_N, "p_neg")[cols], "least negative (p_neg)")

        report[split] = {
            "filings": int(len(merged)),
            "embedding_shape": list(embeddings.shape),
            "window_chars": {
                "median": int(lengths.median()),
                "p10": int(lengths.quantile(.1)),
                "p90": int(lengths.quantile(.9)),
            },
            "near_empty_windows": empty,
            "kind_counts": {k: int(v) for k, v in merged["kind"].value_counts().items()},
            "mean_probs": {
                "p_pos": round(float(merged.p_pos.mean()), 4),
                "p_neg": round(float(merged.p_neg.mean()), 4),
                "p_neu": round(float(merged.p_neu.mean()), 4),
            },
        }

    out = Path(__file__).with_name("metrics.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
