"""Session assignment under the real rule: cutoff 16:00 New York time."""
import gzip, json, collections, pandas as pd, numpy as np

def load(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

cal = pd.DatetimeIndex(sorted(pd.read_parquet("data/prices.parquet").date.unique()))

tr = load("raw/filings_train.jsonl.gz")
te = load("raw/filings_test.jsonl.gz")

def sessions(rows):
    out = []
    for r in rows:
        t = pd.Timestamp(r["accepted"])                      # UTC
        et = t.tz_convert("America/New_York")
        # usable only from the first session whose 16:00 ET cutoff is after acceptance
        cutoff_day = et.normalize()
        if et >= cutoff_day + pd.Timedelta(hours=16):
            cutoff_day = cutoff_day + pd.Timedelta(days=1)
        cutoff_day = cutoff_day.tz_localize(None)
        pos = cal.searchsorted(cutoff_day)
        pos = min(pos, len(cal) - 1)
        out.append(cal[pos].date().isoformat())
    return out

for name, rows in (("train", tr), ("test", te)):
    s = sessions(rows)
    c = collections.Counter(s)
    per_day = pd.Series(c)
    print(f"\n===== {name} =====")
    print("filings:", len(rows), "| distinct session dates:", len(c))
    print("sessions with >=1 filing: median filings", int(per_day.median()),
          "| sessions with >=100 tickers:", 0)
    # tickers per session
    tk = collections.defaultdict(set)
    for r, d in zip(rows, s):
        tk[d].add(r["ticker"])
    n = pd.Series({d: len(v) for d, v in tk.items()}).sort_index()
    print("tickers with an event per session: median", int(n.median()),
          "p10", int(n.quantile(.1)), "p90", int(n.quantile(.9)),
          "| max", int(n.max()), "| min", int(n.min()))
    tot_days = len([d for d in cal if (d.year, d.month) >= (2024, 1)])
    print("sessions covered:", len(n))

# how many ticker-sessions have an event, overall density
print("\n--- event density, train ---")
s = sessions(tr)
pairs = collections.Counter((d, r["ticker"]) for r, d in zip(tr, s))
print("unique ticker-session events:", len(pairs))
print("share of (day x 494) cells with an event:", round(len(pairs) / (len(set(s)) * 494), 4))
