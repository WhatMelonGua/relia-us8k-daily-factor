"""Scoring: a thin, guarded wrapper around the official ``raw/score.py``.

The official script is never edited -- reviewers may diff it.  What we add:

* segmentation (2024 vs 2025, and any other window you ask for),
* the 2026 guard, so a tuning loop cannot accidentally score the test period,
* a JSON shape that drops straight into ``trials/<id>/metrics.json``.
"""
