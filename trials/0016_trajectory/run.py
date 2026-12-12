"""Trial 0016 -- the one genuinely untested part of the "knowledge base" idea: trajectories.

Every feature used so far has been a LEVEL: how negative this filing is, how big this move
was, which item type it carries.  Levels drift from year to year, and that is exactly how
all seven previous angles failed.

A knowledge base over everything before the cutoff lets us compute CHANGE instead: this
tone against the company's own recent tone, this filing gap against its own cadence, this
disclosure against what it usually discloses.  Change is measured against a company's own
history, so it is far more likely to mean the same thing in 2024 and in 2025.

That is a testable claim, and it is cheaper than building a memory network.  Same gate as
always: day-clustered, 2024 and 2025 separately, same sign and |t| > 2 in both.

    python trials/0016_trajectory/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.model import news as prod_news  # noqa: E402

YEARS = {"2024": ("2024-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}
LOOKBACK_EVENTS = 4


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
            out[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return out


def daily_ic(frame: pd.DataFrame, col: str, window) -> dict:
    subset = frame[(frame["session"] >= pd.Timestamp(window[0])) &
                   (frame["session"] <= pd.Timestamp(window[1]))]
    subset = subset.dropna(subset=[col, "y"])
    ics = []
    for _, g in subset.groupby("session"):
        if len(g) < 8 or g[col].nunique() < 2:
            continue
        a, b = rank(g[col].to_numpy(float)), rank(g["y"].to_numpy(float))
        a, b = a - a.mean(), b - b.mean()
        denominator = np.sqrt((a * a).sum() * (b * b).sum())
        if denominator:
            ics.append(float((a * b).sum() / denominator))
    if not ics:
        return {"ic": None, "t": None}
    ics = np.asarray(ics)
    std = ics.std(ddof=1) if len(ics) > 1 else 0.0
    return {"ic": round(float(ics.mean()), 5),
            "t": round(float(ics.mean() / (std / np.sqrt(len(ics)))), 2) if std else None}


def build() -> pd.DataFrame:
    frame = prod_news.event_table("train").copy()
    frame["primary_item"] = frame["items"].map(
        lambda s: (prod_news.filings.item_list(s) or [""])[0])
    frame = frame.sort_values(["ticker", "session"]).reset_index(drop=True)

    rows, indices = [], []
    for _, group in frame.groupby("ticker", sort=False):
        group = group.sort_values("session")
        p_neg = group["p_neg"].to_numpy(float)
        polarity = group["polarity"].to_numpy(float)
        chars = group["log_chars"].to_numpy(float)
        sessions = group["session"].tolist()
        items = group["primary_item"].tolist()
        for i in range(len(group)):
            lo = max(0, i - LOOKBACK_EVENTS)
            history = slice(lo, i)
            has = i - lo >= 2
            gap_days = (sessions[i] - sessions[i - 1]).days if i >= 1 else np.nan
            prior_gaps = [(sessions[k] - sessions[k - 1]).days for k in range(max(1, i - 4), i)]
            rows.append({
                "tone_change": p_neg[i] - p_neg[history].mean() if has else np.nan,
                "polarity_change": polarity[i] - polarity[history].mean() if has else np.nan,
                "length_change": chars[i] - chars[history].mean() if has else np.nan,
                "tone_trend": (p_neg[i] - p_neg[lo]) if has else np.nan,
                "gap_days": gap_days,
                "gap_ratio": (gap_days / np.mean(prior_gaps)
                              if prior_gaps and np.mean(prior_gaps) else np.nan),
                "prior_filings_90d": sum(
                    1 for k in range(i) if (sessions[i] - sessions[k]).days <= 90),
                "item_changed": float(items[i] != items[i - 1]) if i >= 1 else np.nan,
            })
            indices.append(group.index[i])
    features = pd.DataFrame(rows, index=indices)
    return pd.concat([frame, features], axis=1)


def main() -> int:
    frame = build()
    print(f"events {len(frame):,}  with label {frame['y'].notna().sum():,}")

    candidates = ["tone_change", "polarity_change", "length_change", "tone_trend",
                  "gap_days", "gap_ratio", "prior_filings_90d", "item_changed"]
    # level counterparts, for the "change vs level" comparison
    frame["p_neg_level"] = frame["p_neg"]
    frame["polarity_level"] = frame["polarity"]
    candidates += ["p_neg_level", "polarity_level"]

    rows = []
    print("\n--- change features vs their level counterparts ---")
    for name in candidates:
        record = {"feature": name}
        for year, window in YEARS.items():
            result = daily_ic(frame, name, window)
            record[year] = result["ic"]
            record[f"t_{year}"] = result["t"]
        record["same_sign"] = (record["2024"] is not None and record["2025"] is not None
                               and np.sign(record["2024"]) == np.sign(record["2025"]))
        record["strong_both"] = bool(
            record["same_sign"] and record.get("t_2024") is not None
            and record.get("t_2025") is not None
            and abs(record["t_2024"]) > 2 and abs(record["t_2025"]) > 2)
        rows.append(record)
        print(f"  {name:<18} 2024 {str(record['2024']):>8} (t={record['t_2024']})   "
              f"2025 {str(record['2025']):>8} (t={record['t_2025']})   "
              f"{'SAME' if record['same_sign'] else 'flips'}"
              f"{'  <-- passes' if record['strong_both'] else ''}")

    table = pd.DataFrame(rows)
    passing = table[table["strong_both"]]
    print(f"\nfeatures passing the gate (same sign, |t|>2 both years): "
          f"{passing['feature'].tolist() or 'none'}")

    (HERE / "metrics.json").write_text(json.dumps(
        {"rows": rows, "passing": passing["feature"].tolist()},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
