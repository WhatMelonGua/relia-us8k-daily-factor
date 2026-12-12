"""Trial 0009 -- the two structural angles we have not tried.

Everything so far assumed the signal lives on the announcing company, one day long.  These
two questions are different in kind, which is why they are worth one more shot:

1. **Peer spillover.** When A files, does A's news say something about B?  If yes, we get a
   value for a name that has *no* filing -- the only mechanism we have found that could fix
   the breadth problem (P-21) without pretending a 1-day effect lasts three months.
   The edge is the trailing return correlation, whose *sign* answers the supply-chain vs
   substitute ambiguity without us having to guess.

2. **Theme crowding.** Does a filing predict better when a lot of similar things are being
   filed right now?  That is "what everyone is talking about" expressed as information
   available at the time -- not a forecast of the future, and not a sector effect
   (which the scorer would demean away).

Both are tested the same way as everything else: day-clustered, 2024 and 2025 separately,
same sign and |t| > 2 in both years or it does not count.

    python trials/0009_structural/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "0007_learned-model"))

import features as fx  # noqa: E402
from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

TOP_PEERS = 5
CORR_WINDOW = 252        # sessions used to estimate the peer map
BLOCK = 60               # re-estimate the peer map every BLOCK sessions (causal)
THEME_LOOKBACK = 20      # sessions of filings that count as "recent"
THEME_TOPK = 5           # similarities averaged into the heat score
YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}


def rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x), dtype=float)
    out[order] = np.arange(len(x), dtype=float)
    s = x[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            out[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return out


def daily_rank_ic(frame: pd.DataFrame, x: str, y: str, day: str = "session",
                  min_rows: int = 20) -> dict:
    ics = []
    for _, group in frame.groupby(day):
        if len(group) < min_rows or group[x].nunique() < 2:
            continue
        a, b = group[x].to_numpy(float), group[y].to_numpy(float)
        a, b = rank(a) - rank(a).mean(), rank(b) - rank(b).mean()
        denominator = np.sqrt((a * a).sum() * (b * b).sum())
        if denominator:
            ics.append(float((a * b).sum() / denominator))
    if not ics:
        return {"ic": None, "t": None, "days": 0, "rows": 0}
    ics = np.asarray(ics)
    std = ics.std(ddof=1) if len(ics) > 1 else 0.0
    return {"ic": round(float(ics.mean()), 5),
            "t": round(float(ics.mean() / (std / np.sqrt(len(ics)))), 2) if std else None,
            "days": int(len(ics)), "rows": int(len(frame))}


# ------------------------------------------------------------------ 1 peer spillover
def peer_map(returns: pd.DataFrame, sectors: pd.Series) -> dict:
    """{block_start_index: {ticker: [(peer, signed_corr), ...]}}, estimated causally.

    ``returns`` must start well before the study window: with only the 2024-2025 labellable
    returns, the first 252-session window lands in 2025 and 2024 events get no peer map at
    all (the first run had 68 usable days vs 248 for 2025).  Feed it prices back to 2023.
    """
    tickers = list(returns.columns)
    sector_of = sectors.to_dict()
    maps = {}
    for start in range(CORR_WINDOW, len(returns), BLOCK):
        window = returns.iloc[start - CORR_WINDOW:start]
        corr = window.corr(min_periods=int(CORR_WINDOW * 0.7))
        corr = corr.where(np.isfinite(corr))
        block = {}
        for ticker in tickers:
            column = corr[ticker].dropna()
            column = column.drop(index=[ticker], errors="ignore")
            same = [t for t in column.index if sector_of.get(t) == sector_of.get(ticker)]
            if not same:
                continue
            ranked = column[same].reindex(
                column[same].abs().sort_values(ascending=False).index)[:TOP_PEERS]
            block[ticker] = list(zip(ranked.index, ranked.to_numpy()))
        maps[start] = block
    return maps


def spillover_pairs(events: pd.DataFrame, returns: pd.DataFrame, sectors: pd.Series,
                    score_col: str) -> pd.DataFrame:
    """(peer, session, value) where value is A's news carried to B through the correlation."""
    maps = peer_map(returns, sectors)
    days = returns.index
    position = {d: i for i, d in enumerate(days)}
    blocks = sorted(maps)
    has_event = set(zip(events["session"], events["ticker"]))

    rows = []
    for session, ticker, score in zip(events["session"], events["ticker"], events[score_col]):
        if not np.isfinite(score):
            continue
        index = position.get(session)
        if index is None:
            continue
        block = blocks[np.searchsorted(blocks, index, side="right") - 1] if blocks else None
        if block is None or index < block:
            continue
        for peer, corr in maps[block].get(ticker, []):
            if (session, peer) in has_event:
                continue           # measure pure spillover: B has no news of its own
            rows.append((session, peer, float(score) * float(corr), ticker))
    frame = pd.DataFrame(rows, columns=["session", "ticker", "value", "source"])
    return frame.groupby(["session", "ticker"], as_index=False).agg(
        value=("value", "sum"), sources=("source", "count"))


# ------------------------------------------------------------------ 2 theme crowding
def theme_heat(events: pd.DataFrame, embeddings: np.ndarray) -> np.ndarray:
    """Mean of the top-k cosine similarities to other companies' recent filings.

    Embeddings are centred on the 2024 mean first.  Raw cosine similarity sits at 0.94 for
    these documents -- every earnings release resembles every other one, so uncentred
    similarity measures "is this a press release", not "is this theme crowded".
    """
    base = embeddings[np.asarray(events["year"] == 2024)]
    centred = embeddings - base.mean(axis=0, keepdims=True)
    norm = centred / (np.linalg.norm(centred, axis=1, keepdims=True) + 1e-8)
    order = np.argsort(events["session"].to_numpy(), kind="mergesort")
    sessions = events["session"].to_numpy()[order]
    tickers = events["ticker"].to_numpy()[order]
    heat = np.full(len(events), np.nan)
    for position, index in enumerate(order):
        lo = np.searchsorted(sessions, sessions[position] - np.timedelta64(THEME_LOOKBACK, "D"))
        window = order[lo:position]
        if len(window) < 10:
            continue
        other = window[tickers[lo:position] != tickers[position]]
        if len(other) < 5:
            continue
        similarity = norm[other] @ norm[index]
        heat[index] = float(np.sort(similarity)[-THEME_TOPK:].mean())
    return heat


# ------------------------------------------------------------------------- scoring
def dense_ic(pairs: pd.DataFrame, universe: pd.DataFrame, ret_table: pd.DataFrame,
             sectors, window) -> float:
    grid = universe[(universe["date"] >= pd.Timestamp(window[0])) &
                    (universe["date"] <= pd.Timestamp(window[1]))]
    frame = pairs.dropna().groupby(["date", "ticker"], as_index=False)["value"].sum()
    grid = grid.merge(frame, on=["date", "ticker"], how="left")
    grid["value"] = grid["value"].fillna(0.0)
    grouped = grid.groupby("date")["value"]
    grid["value"] = ((grid["value"] - grouped.transform("mean")) /
                     grouped.transform("std").replace(0, 1))
    grid = grid.dropna(subset=["value"])
    if grid.empty:
        return float("nan")
    return round(evaluate.score(grid, ret_table, sectors)["score (mean daily rank IC)"], 5)


def main() -> int:
    events, embeddings = fx.build_events()
    returns = fx.return_wide()
    sectors = filings.companies().set_index("ticker")["sector"]
    sector_map = sectors.to_dict()   # score.py wants a plain dict
    rets = pd.read_csv("data/processed/returns.csv", parse_dates=["date"])
    ret_table = rets[["date", "ticker", "ret"]]
    universe = returns.stack().rename("ret").reset_index()[["date", "ticker"]]

    lookup = returns.stack().rename("y").reset_index()
    lookup.columns = ["session", "ticker", "y"]

    print(f"events {len(events):,}")

    # correlation input must reach back to 2023, otherwise the first peer map only exists
    # from 2025 onwards and 2024 is untestable
    price_wide = prices.trading_days(prices.wide_adjclose())
    price_wide = price_wide.loc[: pd.Timestamp("2025-12-31")]
    corr_returns = price_wide.pct_change().iloc[1:]

    # ---------------------------------------------------------------- 1 spillover
    print("\n=========== 1. peer spillover ===========")
    spill_report = {}
    for score_col in ("polarity", "reaction"):
        if score_col == "polarity":
            events["polarity"] = events["p_pos"] - events["p_neg"]
        pairs = spillover_pairs(events, corr_returns, sectors, score_col)
        pairs = pairs.merge(lookup, on=["session", "ticker"], how="inner").dropna(subset=["y"])
        print(f"\n  score={score_col}: {len(pairs):,} peer-days, "
              f"{pairs['sources'].mean():.2f} sources each")
        for year, window in YEARS.items():
            subset = pairs[(pairs["session"] >= pd.Timestamp(window[0])) &
                           (pairs["session"] <= pd.Timestamp(window[1]))]
            result = daily_rank_ic(subset, "value", "y")
            dense = dense_ic(subset.rename(columns={"session": "date"})[["date", "ticker", "value"]],
                             universe, ret_table, sector_map, window)
            print(f"    {year}: pair IC {result['ic']} (t={result['t']}, {result['days']}d, "
                  f"{result['rows']:,} rows)   dense IC {dense:+.5f}")
            spill_report[f"{score_col}_{year}"] = {**result, "dense": dense}

    # ------------------------------------------------------------- 2 theme heat
    print("\n=========== 2. theme crowding ===========")
    events["heat"] = theme_heat(events, embeddings)
    print(f"  heat available for {events['heat'].notna().sum():,} events; "
          f"median {events['heat'].median():.3f}")
    for score_col in ("polarity", "reaction"):
        if score_col == "polarity":
            events["polarity"] = events["p_pos"] - events["p_neg"]
        frame = events.dropna(subset=["heat", score_col, "y"])
        for year, window in YEARS.items():
            subset = frame[(frame["session"] >= pd.Timestamp(window[0])) &
                           (frame["session"] <= pd.Timestamp(window[1]))]
            cut = subset["heat"].median()   # within-year split, reported as such
            high = subset[subset["heat"] > cut]
            low = subset[subset["heat"] <= cut]
            hi = daily_rank_ic(high, score_col, "y", min_rows=8)
            lo = daily_rank_ic(low, score_col, "y", min_rows=8)
            print(f"    {score_col} {year}: hot {hi['ic']} (t={hi['t']})  "
                  f"cold {lo['ic']} (t={lo['t']})  spread {hi['ic'] - lo['ic']:+.4f}"
                  if hi["ic"] is not None and lo["ic"] is not None else
                  f"    {score_col} {year}: insufficient data")

    out = {"spillover": spill_report}
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                                       encoding="utf-8")
    print(f"\nwrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
