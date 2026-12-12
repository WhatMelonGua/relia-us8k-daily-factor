"""Second pass: sectors, coverage, sample texts, item co-occurrence."""
import gzip, json, collections, csv, statistics, textwrap

def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

tr = load("raw/filings_train.jsonl.gz")
te = load("raw/filings_test.jsonl.gz")
sec = {r["ticker"]: r["sector"] for r in csv.DictReader(open("raw/companies.csv", encoding="utf-8"))}
print("companies.csv:", len(sec), "tickers,", len(set(sec.values())), "sectors")
print(collections.Counter(sec.values()).most_common())

trt = {r["ticker"] for r in tr}; tet = {r["ticker"] for r in te}
print(f"train tickers {len(trt)}, test tickers {len(tet)}, in both {len(trt & tet)}")
print("in companies.csv not in any filings:", sorted(set(sec) - trt - tet))
print("train-only tickers:", sorted(trt - tet))

# sector x filings
print("\nfilings by sector (train):", collections.Counter(sec.get(r["ticker"]) for r in tr).most_common())

# item co-occurrence
combo = collections.Counter(tuple(sorted((r["items"] or "").replace(" ", "").split(","))) for r in tr)
print("\ntop item sets (train):")
for k, v in combo.most_common(12):
    print("  ", v, k)

# how concentrated are filings in time
days = collections.Counter(r["accepted"][:10] for r in tr)
print(f"\ndistinct days with a filing (train): {len(days)}, median filings/day {statistics.median(days.values())}")

# same-day multiple filings per ticker
bytd = collections.Counter((r["ticker"], r["accepted"][:10]) for r in tr)
print("ticker-days with >1 filing:", sum(1 for v in bytd.values() if v > 1))
print("ticker-days with >=3 filings:", sum(1 for v in bytd.values() if v >= 3))

def show(r, n=700):
    print(f"\n--- {r['ticker']} | {r['items']} | {r['accepted']} | {r['form']} | docs={[d['type'] for d in r['documents']]}")
    for d in r["documents"]:
        txt = " ".join((d.get("text") or "").split())
        print(f"  [{d['type']}] {len(txt)} chars")
        print(textwrap.fill(txt[:n], 110, initial_indent="    ", subsequent_indent="    "))

print("\n\n=========== SAMPLES ===========")
def first(pred):
    for r in tr:
        if pred(r):
            return r
show(first(lambda r: "2.02" in (r["items"] or "")), 900)
show(first(lambda r: "5.02" in (r["items"] or "")), 900)
show(first(lambda r: "1.01" in (r["items"] or "")), 700)
show(first(lambda r: "8.01" in (r["items"] or "")), 600)
show(first(lambda r: (r["items"] or "").strip() == "7.01"), 500)
