"""Look at the text: item-level samples, length by item, boilerplate."""
import gzip, json, collections, statistics, textwrap

def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

tr = load("raw/filings_train.jsonl.gz")

def show(r, n=800, only=None):
    print(f"\n--- {r['ticker']} | items={r['items']} | {r['accepted']} | {r['form']}")
    for d in r["documents"]:
        if only and d["type"] not in only:
            continue
        txt = " ".join((d.get("text") or "").split())
        print(f"  [{d['type']}] {len(txt)} chars")
        print(textwrap.fill(txt[:n], 108, initial_indent="    ", subsequent_indent="    "))

def first(pred):
    return next(r for r in tr if pred(r))

print("=========== 2.02 (earnings) — the press release, not the cover ===========")
show(first(lambda r: "2.02" in (r["items"] or "")), 1400, only={"EX-99.1"})

print("\n\n=========== 5.02 (officer change) ===========")
show(first(lambda r: (r["items"] or "").strip() == "5.02"), 1000)

print("\n\n=========== 1.01 + 2.03 (debt deal) ===========")
show(first(lambda r: "1.01" in (r["items"] or "") and "2.03" in (r["items"] or "")), 900)

print("\n\n=========== 8.01 (other events) ===========")
show(first(lambda r: (r["items"] or "").strip() == "8.01"), 800)

print("\n\n=========== 7.01 (Reg FD) ===========")
show(first(lambda r: (r["items"] or "").strip() == "7.01"), 600)

# does the exhibit carry the real content?
def exhibit_share(pred):
    rs = [r for r in tr if pred(r)]
    has = sum(1 for r in rs if any(d["type"].startswith("EX-99") for d in r["documents"]))
    return len(rs), has

print("\n\n=========== structure stats ===========")
for label, pred in [
    ("2.02 earnings", lambda r: "2.02" in (r["items"] or "")),
    ("5.02 officer", lambda r: "5.02" in (r["items"] or "")),
    ("1.01 agreement", lambda r: "1.01" in (r["items"] or "")),
    ("8.01 other", lambda r: "8.01" in (r["items"] or "")),
    ("7.01 regfd", lambda r: "7.01" in (r["items"] or "")),
    ("9.01 exhibits only", lambda r: (r["items"] or "").replace(" ", "") == "9.01"),
]:
    n, has = exhibit_share(pred)
    print(f"  {label:20s} n={n:5d}  with EX-99 exhibit: {has/n:.0%}")

# boilerplate: how much of the 8-K body is the standard cover page?
bodies = []
for r in tr:
    for d in r["documents"]:
        if d["type"] in ("8-K", "8-K/A"):
            bodies.append((d.get("text") or ""))
print("\n8-K body length: median", int(statistics.median([len(b) for b in bodies])),
      "p10", sorted(len(b) for b in bodies)[len(bodies)//10],
      "p90", sorted(len(b) for b in bodies)[len(bodies)*9//10])
print("bodies containing 'FORM 8-K':", sum("FORM 8-K" in b.upper() for b in bodies), "of", len(bodies))
print("bodies containing 'Item 2.02':", sum("tem 2.02" in b for b in bodies))
print("bodies containing 'Item 9.01':", sum("tem 9.01" in b for b in bodies))
