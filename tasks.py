"""Repo chores.  Run ``python tasks.py -h``.

    python tasks.py trials-index     regenerate trials/INDEX.md
    python tasks.py check            validate a factor.csv against the rules
    python tasks.py verify           rebuild and byte-compare against the committed file
    python tasks.py submission       assemble a clean submission/ directory
"""
from __future__ import annotations

import argparse
import filecmp
import re
import shutil
import subprocess
import sys

from pathlib import Path

import pandas as pd

import build_factor
from src.preprocess import labels, prices
from src.score import report

PY = sys.executable
PACK_FILES = [
    "README.md",
    "build_factor.py",
    "environment.yaml",
    "requirements.txt",
    "configs",
    "src",
]
TEST_WINDOW = labels.PERIODS["test"]


# --------------------------------------------------------------------------- index
def cmd_trials_index(_args) -> int:
    path = report.write_index()
    print(f"wrote {path} ({len(report.collect())} trials)")
    return 0


# --------------------------------------------------------------------------- check
def cmd_check(args) -> int:
    """Validate a factor file against the challenge rules."""
    path = Path(args.factor)
    if not path.exists():
        print(f"{path} not found", file=sys.stderr)
        return 2

    df = pd.read_csv(path)
    problems: list[str] = []

    if list(df.columns) != ["date", "ticker", "value"]:
        problems.append(f"columns are {list(df.columns)}, expected ['date', 'ticker', 'value']")
    if df["value"].isna().any():
        problems.append(f"{df['value'].isna().sum()} rows have an empty value")
    if not pd.api.types.is_numeric_dtype(df["value"]):
        problems.append("value column is not numeric")
    dupes = df.duplicated(subset=["date", "ticker"]).sum()
    if dupes:
        problems.append(f"{dupes} duplicate (date, ticker) rows")

    dates = pd.to_datetime(df["date"])
    start, end = (pd.Timestamp(x) for x in TEST_WINDOW)
    outside = df[(dates < start) | (dates > end)]
    if not outside.empty:
        problems.append(f"{len(outside)} rows fall outside {TEST_WINDOW[0]} .. {TEST_WINDOW[1]}")

    per_day = df.groupby("date")["ticker"].count()
    thin = per_day[per_day < 100]
    if not thin.empty:
        problems.append(f"{len(thin)} day(s) cover fewer than 100 stocks (worst {thin.min()})")

    if prices.PANEL.exists():
        calendar = prices.trading_days(prices.wide_adjclose()).index
        expected = set(calendar[(calendar >= start) & (calendar <= end)].strftime("%Y-%m-%d"))
        missing = sorted(expected - set(df["date"].astype(str).unique()))
        if missing:
            problems.append(
                f"{len(missing)} test-window session(s) have no rows: {missing[:5]}"
            )

    if problems:
        print(f"FAIL {path}")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"OK   {path}")
    print(f"     rows={len(df):,} days={df['date'].nunique()} "
          f"per-day min/median={per_day.min()}/{int(per_day.median())}")
    return 0


# -------------------------------------------------------------------------- verify
def workspace_tmp(name: str) -> Path:
    """A scratch directory *inside* the repo.

    ``tempfile`` defaults to %TEMP%, which the DSH file sandbox refuses (PITFALLS P-08),
    so every scratch path has to live under the workspace.
    """
    path = Path(".tmp") / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def cmd_verify(args) -> int:
    """Rebuild to a temp file and byte-compare: does the repo still produce the artifact?"""
    target = Path(args.factor)
    if not target.exists():
        print(f"{target} not found; nothing to verify against", file=sys.stderr)
        return 2
    scratch = workspace_tmp("verify")
    rebuilt = scratch / "rebuilt.csv"
    if rebuilt.exists():
        rebuilt.unlink()
    code = build_factor.main(
        ["--config", args.config, "--period", args.period, "--out", str(rebuilt)]
    )
    if code != 0:
        print("rebuild failed", file=sys.stderr)
        return code
    if filecmp.cmp(target, rebuilt, shallow=False):
        print(f"OK   {target} reproduces byte-for-byte from {args.config}")
        return 0
    print(f"FAIL {target} differs from a fresh rebuild with {args.config}", file=sys.stderr)
    print("     the committed artifact and the code have drifted apart", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------- submission
def cmd_submission(args) -> int:
    """Assemble submission/: only what a reviewer needs, nothing else."""
    out = Path(args.out)
    factor = Path(args.factor)
    if not factor.exists():
        print(
            f"{factor} not found.\n"
            "Build it first:  RELEASE=1 python build_factor.py --period test --final",
            file=sys.stderr,
        )
        return 2

    check = cmd_check(argparse.Namespace(factor=str(factor)))
    if check != 0:
        print("refusing to package a factor that fails the rule check", file=sys.stderr)
        return 1

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(factor, out / "factor.csv")
    for name in PACK_FILES:
        src = Path(name)
        if not src.exists():
            print(f"  warning: {name} missing, skipped", file=sys.stderr)
            continue
        if src.is_dir():
            shutil.copytree(src, out / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, out / name)

    print(f"packaged -> {out}/")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out)}  ({p.stat().st_size / 1e6:.2f} MB)")
    return 0


def cmd_memory_check(_args) -> int:
    """Scan agent/*.md for shell-round-trip damage (PITFALLS P-18).

    Inline code spans are stripped before scanning: PITFALLS keeps one deliberately
    mangled sample as documentation, and a check that cannot pass itself is not a check.
    """
    code_span = re.compile(r"`[^`]*`")
    marks = ("\u9225", "\u951b", "\u6d93", "\u9365", "\u93c8")
    paths = sorted(Path("agent").glob("*.md"))
    bad = []
    for path in paths:
        text = code_span.sub("", path.read_text(encoding="utf-8"))
        hits = [m for m in marks if m in text]
        if hits:
            bad.append((path, hits))
    if bad:
        print("FAIL mojibake outside code spans:")
        for path, hits in bad:
            print(f"  {path}  {len(hits)} distinct mark(s)")
        print("     these files were probably rewritten through a shell text round-trip")
        return 1
    print(f"OK   {len(paths)} agent file(s) clean")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("trials-index", help="regenerate trials/INDEX.md").set_defaults(
        func=cmd_trials_index
    )

    sub.add_parser("memory-check", help="scan agent/*.md for encoding damage").set_defaults(
        func=cmd_memory_check
    )

    p = sub.add_parser("check", help="validate a factor.csv against the rules")
    p.add_argument("--factor", default="output/factor.csv")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("verify", help="rebuild and byte-compare")
    p.add_argument("--factor", default="output/factor_train.csv")
    p.add_argument("--config", default="configs/final.yaml")
    p.add_argument("--period", default="train")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("submission", help="assemble submission/")
    p.add_argument("--factor", default="output/factor.csv")
    p.add_argument("--out", default="submission")
    p.set_defaults(func=cmd_submission)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
