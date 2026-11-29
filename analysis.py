"""Phase 0 analysis of dev.jsonl (offline only; the agent never reads dev data).

    python analysis.py

1. Is the target always the cheapest product matching the gold filters (search("", gold, k=1))?
2. Can a later max_price ever change the answer? (If target = cheapest match, a price cap that
   keeps the target can't change it; one that excludes it would make the request unsatisfiable.)
3. How much earliness the oracle (`earliest`) allows, overall and per tag.
4. Baseline failure modes.
5. Surface forms for each filter value.
"""
import collections
import json
import re
import sys
from pathlib import Path

import evaluate
from search import load_catalogue, search

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent

with open(HERE / "dev.jsonl", encoding="utf-8") as _fh:
    DEV = [json.loads(line) for line in _fh if line.strip()]
CAT = load_catalogue()


def norm_filters(f):
    return {k: v for k, v in f.items() if v is not None}


def check_cheapest():
    bad = []
    ties = 0
    for r in DEV:
        f = norm_filters(r["filters"])
        hits = search("", f, k=3)
        if not hits or hits[0]["product_id"] != r["target"]:
            bad.append((r["id"], r["target"], [h["product_id"] for h in hits]))
        if len(hits) > 1 and hits[0]["price"] == hits[1]["price"]:
            ties += 1
    print(f"[1] target == cheapest gold match: {len(DEV) - len(bad)}/{len(DEV)}  (price ties at top: {ties})")
    for b in bad[:10]:
        print("    mismatch", b)
    # does the cap matter at all?
    cap_irrelevant = 0
    for r in DEV:
        f = norm_filters(r["filters"])
        f.pop("max_price", None)
        hits = search("", f, k=1)
        if hits and hits[0]["product_id"] == r["target"]:
            cap_irrelevant += 1
    print(f"[2] dropping max_price leaves the answer unchanged: {cap_irrelevant}/{len(DEV)}")
    # which slots matter: drop each and see
    for slot in ("category", "colour", "size", "brand"):
        same = 0
        present = 0
        for r in DEV:
            f = norm_filters(r["filters"])
            if slot not in f:
                continue
            present += 1
            f.pop(slot)
            hits = search("", f, k=1)
            if hits and hits[0]["product_id"] == r["target"]:
                same += 1
        print(f"    slot {slot:8}: present {present:3}, answer unchanged without it {same}")
    nulls = collections.Counter(k for r in DEV for k, v in r["filters"].items() if v is None)
    print("    null slots in gold:", dict(nulls))


def check_earliest():
    # how many words before `earliest` contain what (rough). Show distribution of earliest/len
    shares = [(len(r["words"]) - r["earliest"]) / len(r["words"]) for r in DEV]
    print(f"[3] oracle early share mean {sum(shares)/len(shares):.3f}; requests with earliest==len: "
          f"{sum(1 for r in DEV if r['earliest'] == len(r['words']))}")
    by = collections.defaultdict(list)
    for r in DEV:
        for t in r["tags"] or ["plain"]:
            by[t].append((len(r["words"]) - r["earliest"]) / len(r["words"]))
    for t, v in by.items():
        print(f"    {t:16} oracle share {sum(v)/len(v):.3f}")


def baseline_failures():
    res, _ = evaluate.run(evaluate.BaselineAgent, DEV)
    fails = [r for r in res if not r["correct"]]
    print(f"[4] baseline wrong on {len(fails)} requests")
    reasons = collections.Counter()
    for r, req in zip(res, DEV):
        if r["correct"]:
            continue
        text = req["text"].lower()
        g = req["filters"]
        if g.get("max_price") and not re.search(r"\d{3,}", text.replace(",", "")):
            reasons["price in words / k-notation"] += 1
        if g.get("category") and g["category"].rstrip("s") not in text:
            reasons["category synonym"] += 1
        if g.get("colour") and g["colour"] not in text:
            reasons["colour synonym"] += 1
        if g.get("size") and not re.search(rf"\b{re.escape(g['size'].lower())}\b", text):
            reasons["size in words"] += 1
        if "correction" in req["tags"]:
            reasons["correction"] += 1
        if "code_mixed" in req["tags"]:
            reasons["code mixed"] += 1
    for k, v in reasons.most_common():
        print(f"    {k:30} {v}")


def surface_forms():
    print("[5] requests by tag, with gold filters (for reading surface forms)")
    for tag in ("correction", "late_constraint", "code_mixed"):
        print(f"--- {tag}")
        for r in [r for r in DEV if tag in r["tags"]][:12]:
            print("   ", r["text"], "=>", {k: v for k, v in r["filters"].items() if v is not None})
    # words that are not in obvious vocab: gather all tokens with counts
    vocab = set()
    for p in CAT:
        for k in ("brand", "category", "colour", "size"):
            vocab |= set(re.findall(r"[a-z0-9]+", p[k].lower()))
    toks = collections.Counter(t for r in DEV for t in re.findall(r"[a-z0-9.₹,]+", r["text"].lower()))
    print("most common non-vocab tokens:")
    print("   ", [w for w, _ in toks.most_common(400) if w not in vocab][:250])


if __name__ == "__main__":
    check_cheapest()
    check_earliest()
    baseline_failures()
    surface_forms()
