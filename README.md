# Build a factor from company filings — 12-1 momentum with a turnover conditioner

Submission for the Relia "Build a factor from company filings" challenge.

**The short version, stated up front:** we tested ten independent text signals built from the
18,727 8-K filings and none of them survived out-of-sample validation across both training
years. The shipped factor is therefore price-based: **12-1 momentum, a turnover conditioner
(Lee & Swaminathan 2000), and a small heterogeneous ensemble** of 15 LightGBM members plus one
ridge. The full argument, including every failed attempt with its numbers, is in
[`docs/writeup.md`](docs/writeup.md).

| Period | Score (mean daily rank IC) | Stability (mean / sd) | Days above zero |
|---|---|---|---|
| 2024 (training) | **0.0320** | 0.171 | 61.5% |
| 2025 (training) | **0.0270** | 0.121 | 58.2% |
| 2026 (test, self-scored) | **0.0209** | 0.081 | 58.3% |

The 2026 figure is our own measurement with Yahoo prices over 228 sessions (Relia scores with
Tiingo, so theirs will differ slightly). The artifact was committed **before** any 2026 return
was read and has not been touched since; `docs/final_run.md` records the single use.

## Rebuild `factor.csv`

```bash
python -m src.cli labels --fetch          # prices -> next-day return labels (downloads once)
RELEASE=1 python build_factor.py --period test --final
```

`build_factor.py` writes `output/factor.csv` with columns `date,ticker,value` for every trading
day from 2026-01-02 to 2026-11-30. Drop `--period test --final` (and `RELEASE`) to rebuild the
training-period factor into `output/factor_train.csv` instead.

Validate the artifact against the submission rules in one command:

```bash
python tasks.py check --factor output/factor.csv
```

## Environment

```bash
pip install -r requirements.txt          # or: conda env create -f environment.yaml
```

`torch` is only needed for the FinBERT experiments, which do **not** contribute to the shipped
factor. The factor itself needs only `pandas`, `numpy`, `lightgbm` and `scikit-learn`. See
`requirements.txt` for the CUDA wheel note if you do want to rerun the text work.

## What is deliberately not in this repository

| Path | Why | How to get it |
|---|---|---|
| `raw/` | the official data pack, 18,727 filings | `huggingface-cli download relia-ai/us-8k-filings --repo-type dataset --local-dir raw` |
| `data/` | prices and everything derived from them | rebuilt by the commands above; prices come from the Yahoo chart API and are cached on first use |

Prices are **not** in the data pack — the brief expects each entrant to bring their own. Ours are
Yahoo `adjclose`, which differ slightly from the official Tiingo series; the write-up says so.

## What the factor is

```
factor(i, t) = 1.00 · z( 12-1 momentum )            close[t-21] / close[t-252] - 1
             + 0.15 · z( -turnover )                 mean(volume, 21) / mean(volume, 252)
             + 0.10 · z( heterogeneous ensemble )    15 LightGBM + 1 ridge, price features only
```

`z` is a per-day cross-sectional z-score. No sector demeaning: the scorer already subtracts the
sector mean, and doing it twice would only throw information away.

The ensemble follows a fixed rule that cannot see its own rows — 2024 is predicted by quarter
folds, 2025 by a model fitted on 2024 alone, 2026 by one fitted on 2024+2025. **No label from
2023 or earlier is ever used for fitting**, only inside feature windows such as the 252-session
momentum lookback.

## Reproducibility

```bash
python tasks.py verify       # rebuilds from configs/final.yaml and compares byte for byte
python -m unittest discover -s tests -t .
```

The ensemble cache is deterministic: two full rebuilds produce the same SHA256. All LightGBM
members run with fixed seeds, `deterministic=True` and `force_row_wise=True`.

## Layout

```
src/preprocess/     session mapping (16:00 ET), filings, prices, labels, cache guards
src/model/          factor layers: momentum, turnover, heterogeneous ensemble, news overlay
src/score/          official scorer wrapper and trial reporting
trials/             29 numbered experiments, each with run.py and a status.json conclusion
agent/              working memory: rules, decisions (19 ADRs), pitfalls (28 entries)
docs/writeup.md     the submission write-up
configs/final.yaml  the submitted configuration
```

## Results that matter more than the score

The write-up leads with what failed, because that is the larger body of evidence:

- the event-level text signal is **real** — text-only GBM reached IC 0.039 (t = 2.6) — but it
  covers ~25 names a day, and breadth dilution (sqrt(21/494) ≈ 0.21) leaves 0.008 deployable;
- **2025 was not a dead year**: momentum scored 0.0276/0.0234, dispersion was wider and event
  reactions just as large, yet every event effect vanished. The instability is in the effect,
  not in the year;
- ten angles failed the same way: single-signal screens, event kernels, a learned GBM,
  news × company-state grids, peer spillover, theme crowding, a 13-factor zoo with a GBM on top,
  trajectory features, walk-forward with recency weighting, and a news-type × reaction matrix.

See [`docs/writeup.md`](docs/writeup.md) for all of it with numbers, and
[`agent/DECISIONS.md`](agent/DECISIONS.md) for the decision record.
