"""Daily adjusted closes (ADR-006).

The pack carries no prices -- the challenge expects you to bring your own.  We use
Yahoo's chart API because it is free, keyless and returns a split- and dividend-adjusted
close, which is the same quantity Tiingo's adjusted close is (they differ slightly in
cleaning, see PITFALLS P-06).

Prices are also our trading calendar: a day counts as a session when most names have a
bar.  That keeps the calendar and the returns consistent by construction.

Files
-----
data/cache/yahoo/<TICKER>.json   raw API responses, never refetched if present
data/prices.parquet              long panel: date, ticker, close, adjclose, volume
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

CACHE = Path("data/cache/yahoo")
PANEL = Path("data/prices.parquet")
COMPANIES = Path("raw/companies.csv")

#: 2023-01-01 .. 2026-12-01, so a 126-day lookback exists for the first 2024 session.
PERIOD_START, PERIOD_END = 1672531200, 1796169600

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def tickers(companies_csv: Path | str = COMPANIES) -> list[str]:
    return pd.read_csv(companies_csv)["ticker"].tolist()


def yahoo_symbol(ticker: str) -> str:
    """BRK.B is BRK-B on Yahoo."""
    return ticker.replace(".", "-")


def _fetch_one(ticker: str, tries: int = 4) -> tuple[str, str | None]:
    path = CACHE / f"{ticker}.json"
    if path.exists() and path.stat().st_size > 200:
        return ticker, None
    symbol = yahoo_symbol(ticker)
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={PERIOD_START}&period2={PERIOD_END}&interval=1d"
        "&includeAdjustedClose=true&events=div%2Csplit"
    )
    last: str | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=40) as resp:
                body = resp.read()
            json.loads(body)  # validate before caching
            path.write_bytes(body)
            return ticker, None
        except Exception as exc:  # noqa: BLE001 - network, retry then report
            last = f"{type(exc).__name__}: {str(exc)[:90]}"
            time.sleep(1.2 * (attempt + 1))
    return ticker, last


def fetch_all(symbols: list[str] | None = None, workers: int = 6) -> dict[str, str]:
    """Download anything missing from the cache.  Returns ``{ticker: error}`` for failures."""
    CACHE.mkdir(parents=True, exist_ok=True)
    symbols = list(tickers() if symbols is None else symbols)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_fetch_one, symbols))
    return {t: err for t, err in results if err}


def _parse(ticker: str, path: Path) -> list[dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    result = (doc.get("chart") or {}).get("result") or []
    if not result:
        return []
    res = result[0]
    stamps = res.get("timestamp") or []
    ind = res.get("indicators") or {}
    quote = (ind.get("quote") or [{}])[0]
    adj = (ind.get("adjclose") or [{}])[0].get("adjclose")
    closes, vols = quote.get("close") or [], quote.get("volume") or []
    rows = []
    for i, stamp in enumerate(stamps):
        a = adj[i] if adj and i < len(adj) else None
        if a is None or a != a:  # NaN
            continue
        # Stamp each bar on the New York date it belongs to, not the UTC date.
        day = (
            pd.Timestamp(stamp, unit="s", tz="UTC")
            .tz_convert("America/New_York")
            .normalize()
            .tz_localize(None)
            .date()
            .isoformat()
        )
        rows.append(
            {
                "date": day,
                "ticker": ticker,
                "close": closes[i] if i < len(closes) else None,
                "adjclose": a,
                "volume": vols[i] if i < len(vols) else None,
            }
        )
    return rows


def build_panel(out: Path | str = PANEL) -> pd.DataFrame:
    """Assemble ``data/prices.parquet`` from the cached responses."""
    symbols = tickers()
    rows: list[dict] = []
    for ticker in symbols:
        path = CACHE / f"{ticker}.json"
        if path.exists():
            rows.extend(_parse(ticker, path))
    df = pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def panel(path: Path | str = PANEL) -> pd.DataFrame:
    """The long panel, with ``date`` coerced to datetime (older files stored strings)."""
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def wide_adjclose(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """``date x ticker`` matrix of adjusted closes, datetime-indexed."""
    df = panel() if df is None else df
    wide = df.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    if not isinstance(wide.index, pd.DatetimeIndex):
        wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def trading_days(wide: pd.DataFrame, min_names: int = 300, ffill_limit: int = 3) -> pd.DataFrame:
    """Restrict the wide matrix to real sessions and forward-fill short gaps.

    A day is a session when at least ``min_names`` tickers have a bar for it.
    """
    counts = wide.notna().sum(axis=1)
    keep = counts[counts >= min_names].index
    return wide.reindex(keep).ffill(limit=ffill_limit)
