"""The 2026 look-ahead guard (ADR-004).

The challenge rules say the 2026 test period is scored once, by the organisers, and
that a factor must not be tuned on it.  Discipline is not enough -- every entry point
that could read an outcome for 2026 goes through :func:`check`, which refuses by
default.

    >>> check(pd.Series(["2025-12-31"]), "returns")        # fine
    >>> check(pd.Series(["2026-01-02"]), "returns")        # LookaheadError
    >>> check(pd.Series(["2026-01-02"]), "returns", allow_test=release_mode())  # only when RELEASE=1

``RELEASE=1`` alone is not enough on the command line: the CLI also demands an explicit
``--final`` flag, so a stray environment variable cannot open the gate.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd

#: First day of the scored test period.  Nothing on or after this may inform tuning.
TEST_START = pd.Timestamp("2026-01-02")

#: Set to "1" to permit a single, deliberate test-period run.
RELEASE_ENV = "RELEASE"


class LookaheadError(RuntimeError):
    """Raised when code tries to use data from the scored test period."""


def release_mode() -> bool:
    """True when the operator has explicitly opened the gate with ``RELEASE=1``."""
    return os.environ.get(RELEASE_ENV, "").strip() == "1"


def _as_timestamps(dates: Iterable) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(dates)) if not isinstance(dates, pd.Series) else dates))
    # normalise away any timezone so comparisons are apples to apples
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize()


def offending(dates: Iterable) -> pd.DatetimeIndex:
    """The dates at or after TEST_START, sorted, deduplicated."""
    idx = _as_timestamps(dates)
    return pd.DatetimeIndex(sorted(set(idx[idx >= TEST_START])))


def check(dates: Iterable, what: str = "data", allow_test: bool | None = None) -> None:
    """Raise :class:`LookaheadError` if ``dates`` reach into the test period.

    Parameters
    ----------
    dates
        Anything date-like: a Series, an Index, a list of ``"YYYY-MM-DD"`` strings.
    what
        Human name of the thing being loaded, used in the error message.
    allow_test
        ``None`` (default) means "allowed only if RELEASE=1".
    """
    if allow_test is None:
        allow_test = release_mode()
    bad = offending(dates)
    if len(bad) == 0:
        return
    if allow_test:
        return
    head = ", ".join(d.strftime("%Y-%m-%d") for d in bad[:5])
    more = "" if len(bad) <= 5 else f" (+{len(bad) - 5} more)"
    raise LookaheadError(
        f"{what} contains {len(bad)} date(s) on or after {TEST_START.date()}: {head}{more}.\n"
        "The 2026 test period may be used once, deliberately.\n"
        "If that is really what you want: set RELEASE=1 and pass --final.  Record it in "
        "docs/final_run.md and add an ADR to agent/DECISIONS.md first."
    )


def mark_final_run(note: str = "", root: str | Path = ".") -> Path:
    """Append a timestamped line to ``docs/final_run.md``.  Call before a real test run."""
    path = Path(root) / "docs" / "final_run.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    stamp = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M:%S %Z")
    with path.open("a", encoding="utf-8") as fh:
        if new:
            fh.write("# Final runs against the 2026 test period\n\n")
            fh.write("Every line below is one deliberate use of the test period.\n\n")
        fh.write(f"- {stamp} {note}\n")
    return path
