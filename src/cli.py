"""Pipeline chores that are not part of the submission rebuild.

    python -m src.cli labels             rebuild data/processed/returns.csv (train window)
    python -m src.cli labels --period test --final            the one test-window build

``build_factor.py`` is deliberately *not* here: the submission's one command must stay a
single, obvious file at the repo root.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src import guard
from src.preprocess import filings, labels, prices
from src.score import evaluate


def cmd_labels(args) -> int:
    """Price panel -> long returns table, with the next-session shift safely clipped."""
    if args.period == "test":
        if not args.final or not guard.release_mode():
            print(
                "refusing: --period test needs --final and RELEASE=1 (ADR-004)",
                file=sys.stderr,
            )
            return 2
        guard.mark_final_run("src.cli labels --period test")

    start, end = labels.window(args.period)
    panel = prices.panel()
    wide = prices.trading_days(prices.wide_adjclose(panel))
    rets = labels.returns(wide, start=None, end=end)  # clip, then label
    rets = rets[(rets["date"] >= start) & (rets["date"] <= end)]
    sectors = filings.companies()
    out = labels.sector_excess(rets, sectors)
    path = labels.write(out[["date", "ticker", "ret", "ret_excess"]])
    per_day = out.groupby("date")["ticker"].count()
    print(f"wrote {path}")
    print(f"  rows={len(out):,} days={out['date'].nunique()} "
          f"per-day median={int(per_day.median())} "
          f"range={out['date'].min().date()} .. {out['date'].max().date()}")
    return 0


def cmd_evaluate(args) -> int:
    return evaluate.main(args.rest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("labels", help="rebuild data/processed/returns.csv")
    p.add_argument("--period", choices=sorted(labels.PERIODS), default="train")
    p.add_argument("--final", action="store_true")
    p.set_defaults(func=cmd_labels)

    p = sub.add_parser("evaluate", help="score a factor (passes the rest to src.score.evaluate)")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_evaluate)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
