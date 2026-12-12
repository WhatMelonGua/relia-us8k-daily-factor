"""Score a factor with the official script, guarded and segmented.

    python -m src.score.evaluate --factor output/factor_train.csv
    python -m src.score.evaluate --factor output/factor_train.csv --periods 2024 2025

The numbers are only comparable to the leaderboard up to the price source: we score on
Yahoo adjusted closes, Relia scores on Tiingo's (PITFALLS P-06).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

from src import guard
from src.preprocess import filings, labels

OFFICIAL = Path("raw/score.py")
_PERIODS = {
    "2024": ("2024-01-02", "2024-12-31"),
    "2025": ("2025-01-02", "2025-12-31"),
    "train": ("2024-01-02", "2025-12-31"),
    "test": ("2026-01-02", "2026-11-30"),
}


def official():
    """Import ``raw/score.py`` as a module without touching sys.path or editing it."""
    if not OFFICIAL.exists():
        raise FileNotFoundError(f"{OFFICIAL} not found; it ships with the data pack")
    spec = importlib.util.spec_from_file_location("official_score", OFFICIAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def _table(df: pd.DataFrame, col: str) -> dict:
    """long frame -> ``{date: {ticker: value}}`` as score.py expects."""
    out: dict = {}
    for date, group in df.groupby("date", sort=False):
        out[pd.Timestamp(date).strftime("%Y-%m-%d")] = dict(zip(group["ticker"], group[col]))
    return out


def score(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    sectors: pd.DataFrame | dict,
    allow_test: bool | None = None,
) -> dict:
    """Run the official scorer on a factor, refusing test-period dates by default."""
    guard.check(factor["date"], what="factor dates being scored", allow_test=allow_test)
    guard.check(returns["date"], what="returns dates being scored", allow_test=allow_test)
    if not isinstance(sectors, dict):
        sectors = dict(zip(sectors["ticker"], sectors["sector"]))
    value_col = "value" if "value" in factor.columns else "ret"
    return_col = "ret" if "ret" in returns.columns else "value"
    return official().score(_table(factor, value_col), _table(returns, return_col), sectors)


def segmented(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    sectors: pd.DataFrame | dict,
    periods: list[str] | None = None,
    allow_test: bool | None = None,
) -> dict[str, dict]:
    """Official score restricted to each calendar window."""
    periods = periods or ["train"]
    out: dict[str, dict] = {}
    for name in periods:
        if name not in _PERIODS:
            raise ValueError(f"unknown period {name!r}; expected one of {tuple(_PERIODS)}")
        start, end = (pd.Timestamp(x) for x in _PERIODS[name])
        f = factor[(factor["date"] >= start) & (factor["date"] <= end)]
        r = returns[(returns["date"] >= start) & (returns["date"] <= end)]
        if f.empty or r.empty:
            out[name] = {"error": "no overlap between factor and returns in this window"}
            continue
        out[name] = score(f, r, sectors, allow_test=allow_test)
    return out


def load_factor(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.dropna(subset=["value"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--factor", default="output/factor_train.csv")
    ap.add_argument("--returns", default=str(labels.RETURNS))
    ap.add_argument("--companies", default="raw/companies.csv")
    ap.add_argument("--periods", nargs="+", default=["train"], choices=sorted(_PERIODS))
    ap.add_argument("--json", action="store_true", help="emit JSON instead of aligned text")
    args = ap.parse_args(argv)

    factor = load_factor(args.factor)
    rets = labels.load(args.returns)
    sectors = filings.companies(args.companies)
    result = segmented(factor, rets, sectors, args.periods)

    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    for name, metrics in result.items():
        print(f"\n=== {name} ===")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
