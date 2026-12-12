"""Quick profile of the 8-K pack (stdlib only)."""
import gzip, json, collections, statistics, sys

def load(path):
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

def hhmm(ts):
    return ts[11:16]

def profile(name, rows):
    print(f"===== {name}: {len(rows)} filings =====")
    tick = collections.Counter(r["ticker"] for r in rows)
    print("tickers:", len(tick), "| filings per ticker: min/med/max =",
          min(tick.values()), statistics.median(tick.values()), max(tick.values()))
    print("forms:", collections.Counter(r["form"] for r in rows).most_common(6))
    dates = sorted(r["accepted"][:10] for r in rows)
    print("accepted range:", dates[0], "->", dates[-1])
    bymonth = collections.Counter(d[:7] for d in dates)
    print("per month:", dict(sorted(bymonth.items())))

    items = collections.Counter()
    n_items = collections.Counter()
    for r in rows:
        raw = (r.get("items") or "").strip()
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        n_items[len(parts)] += 1
        for p in parts:
            items[p] += 1
    print("items per filing:", dict(sorted(n_items.items())))
    print("top item types:", items.most_common(20))

    # accepted time-of-day (ET matters for the 16:00 cutoff)
    tod = collections.Counter(hhmm(r["accepted"]) for r in rows)
    before16 = sum(v for k, v in tod.items() if k < "16:00")
    print(f"accepted UTC time-of-day, share before 16:00Z: {before16/len(rows):.3f}")
    print("busiest UTC hours:", [(h, sum(v for k2, v in tod.items() if k2[:2] == h)) for h in sorted({k[:2] for k in tod})][:24])

    ndocs = collections.Counter(len(r.get("documents") or []) for r in rows)
    print("documents per filing:", dict(sorted(ndocs.items())))
    dtypes = collections.Counter(d.get("type") for r in rows for d in (r.get("documents") or []))
    print("document types:", dtypes.most_common(10))

    lens = [len(d.get("text") or "") for r in rows for d in (r.get("documents") or [])]
    if lens:
        print("doc text chars: min/med/mean/p90/max =",
              min(lens), int(statistics.median(lens)), int(statistics.fmean(lens)),
              sorted(lens)[int(len(lens) * .9)], max(lens))
    total = sum(lens)
    print(f"total text: {total/1e6:.1f}M chars")
    print("keys:", sorted(rows[0].keys()))
    return rows

if __name__ == "__main__":
    tr = load("raw/filings_train.jsonl.gz")
    profile("TRAIN", tr)
    print()
    te = load("raw/filings_test.jsonl.gz")
    profile("TEST", te)
