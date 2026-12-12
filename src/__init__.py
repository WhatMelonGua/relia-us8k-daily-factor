"""relia.us-8k — turn US 8-K filings into a daily cross-sectional factor.

Layout
------
preprocess/  filings, prices, calendar, features, labels, dataset  (raw -> model input)
model/       fit, predict, factor composition                        (model input -> factor)
score/       wraps the official raw/score.py, segmented, 2026-guarded
guard.py     one place that decides whether the 2026 test period may be touched

Entry point for the submission: ``python build_factor.py`` (see agent/INDEX.md).
"""
__version__ = "0.1.0"
