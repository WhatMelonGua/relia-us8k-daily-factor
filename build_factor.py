"""Rebuild the factor.  This is the one command the submission asks for.

    python build_factor.py                              # training window, for research
    python build_factor.py --config configs/base.yaml    # same, explicit
    RELEASE=1 python build_factor.py --period test --final   # the single test run

What it does: prices -> trading calendar -> layers named in the config -> composed
factor -> ``output/factor.csv``.  Every step refuses to see anything past the cutoff of
the date it is computing (ADR-002), and the test period is gated by ``src/guard.py``
(ADR-004).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from src import guard
from src.model import factor as factor_model
from src.preprocess import labels, prices

DEFAULT_CONFIG = "configs/final.yaml"
OUTPUTS = {"train": "output/factor_train.csv", "test": "output/factor.csv"}


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if "layers" not in cfg:
        raise ValueError(f"{path} has no 'layers' section")
    return cfg


def ensure_prices(fetch: bool | None = None) -> pd.DataFrame:
    """Return the price panel, downloading and assembling it when missing."""
    if prices.PANEL.exists():
        return prices.panel()
    fetch = True if fetch is None else fetch
    if not fetch:
        raise FileNotFoundError(
            f"{prices.PANEL} missing.  Run once with --fetch to download from Yahoo."
        )
    print(f"{prices.PANEL} missing -> fetching {len(prices.tickers())} tickers from Yahoo")
    failures = prices.fetch_all()
    if failures:
        print(f"  {len(failures)} failed: {list(failures)[:5]}", file=sys.stderr)
    return prices.build_panel()


def build(period: str, cfg: dict, fetch: bool | None = None) -> pd.DataFrame:
    start, end = labels.window(period)

    panel = ensure_prices(fetch)
    wide = prices.trading_days(prices.wide_adjclose(panel))
    # Clip FIRST: no close after `end` may enter any layer.
    wide = wide.loc[wide.index <= end]

    kinds = {spec.get("kind") for spec in (cfg.get("layers") or {}).values()}
    volume = None
    if "turnover" in kinds:
        volume = (panel.pivot(index="date", columns="ticker", values="volume")
                  .sort_index().reindex(index=wide.index, columns=wide.columns))
    if "news_overlay" in kinds:
        from src.model import news  # noqa: PLC0415

        news.build(period)

    fac = factor_model.build(wide, cfg, period, volume=volume)
    fac = fac[(fac["date"] >= start) & (fac["date"] <= end)]
    return factor_model.finalise(fac)


def summary(fac: pd.DataFrame) -> str:
    per_day = fac.groupby("date")["ticker"].count()
    return (
        f"rows={len(fac):,}  days={fac['date'].nunique()}  "
        f"tickers={fac['ticker'].nunique()}  "
        f"per-day min/median/max={per_day.min()}/{int(per_day.median())}/{per_day.max()}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--period", choices=sorted(labels.PERIODS), default="train")
    ap.add_argument("--out", default=None)
    ap.add_argument("--final", action="store_true", help="required for --period test")
    ap.add_argument("--fetch", action="store_true", help="download missing prices")
    ap.add_argument("--no-fetch", action="store_true", help="never download")
    args = ap.parse_args(argv)

    if args.period == "test":
        if not args.final:
            print(
                "refusing: --period test needs --final.\n"
                "The 2026 test period is scored once, deliberately (ADR-004).",
                file=sys.stderr,
            )
            return 2
        if not guard.release_mode():
            print(
                f"refusing: set {guard.RELEASE_ENV}=1 as well as --final, so the run is "
                "recorded on purpose rather than by accident.",
                file=sys.stderr,
            )
            return 2
        guard.mark_final_run(f"build_factor.py --period test --config {args.config}")

    cfg = load_config(args.config)
    fetch = None if not (args.fetch or args.no_fetch) else args.fetch
    fac = build(args.period, cfg, fetch=fetch)

    out = Path(args.out or OUTPUTS[args.period])
    out.parent.mkdir(parents=True, exist_ok=True)
    fac.assign(date=fac["date"].dt.strftime("%Y-%m-%d")).to_csv(out, index=False)

    print(f"config : {args.config}  ({cfg.get('name', 'unnamed')})")
    print(f"period : {args.period}  {labels.window(args.period)[0].date()} .. "
          f"{labels.window(args.period)[1].date()}")
    print(f"factor : {summary(fac)}")
    print(f"written: {out}")

    per_day = fac.groupby("date")["ticker"].count()
    if (per_day < 100).any():
        print(f"WARNING: {(per_day < 100).sum()} day(s) cover fewer than the required 100 "
              "stocks", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
