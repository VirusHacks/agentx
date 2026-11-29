"""Offline simulator for the commit policy (Phase 2).

For every dev request and every prefix it records the parser's state and whether the answer
read at that prefix equals the final target. Candidate commit rules are scored with the
exact evaluate.py formula, and thresholds are chosen with k-fold cross-validation.

This is OFFLINE analysis: it uses dev labels and a local search. The agent never does.

    python train/commit_sim.py [--data dev.jsonl]
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from agent import Agent  # noqa: E402
from search import search  # noqa: E402


class NullTools:
    def search(self, query="", filters=None, k=10):
        return search(query, filters, k)

    def record_search(self, n=1):
        pass


def features(agent, st, t, words):
    s = st["slots"]
    sl = {k: s[k] is not None for k in ("category", "colour", "size", "brand", "max_price")}
    raw = words[t - 1]
    return {
        "t": t,
        "complete": agent._complete(s),
        "determined": agent._determined(s) if agent._complete(s) else False,
        "brand": sl["brand"],
        "price": sl["max_price"],
        "twist": st["twist"],
        "closer": st["closer"],
        "closer_strong": st["closer_strong"],
        "pending": st["pending"],
        "slot_after_closer": st["slot_after_closer"],
        "last_kind": st["last_kind"],
        "punct_end": raw[-1:] in (",", ".", "?", "!"),
        "period_end": raw[-1:] in (".", "?", "!"),
        "n_slots": sum(sl.values()),
        "all5": all(sl.values()),
        "for_after_price": sl["max_price"] and raw.lower().strip(",.") == "for",
    }


def simulate(reqs):
    agent = Agent(NullTools())
    rows = []
    cache = {}
    for r in reqs:
        agent.start(r["id"])
        seq = []
        for t, w in enumerate(r["words"], 1):
            agent.words.append(w)
            st = agent.parser.parse(agent.words)
            f = agent._relax(agent._search_filters(st["slots"]))
            key = tuple(sorted(f.items()))
            if key not in cache:
                h = search("", f, k=1)
                cache[key] = h[0]["product_id"] if h else None
            ft = features(agent, st, t, r["words"])
            ft["pid"] = cache[key]
            seq.append(ft)
        rows.append({"id": r["id"], "n": len(r["words"]), "target": r["target"], "tags": r["tags"],
                     "seq": seq, "words": r["words"]})
    return rows


# --------------------------------------------------------------------------- rules
def rule_closer(f, p):
    return (not f["pending"] and f["complete"] and not f["slot_after_closer"] and f["closer"]
            and (f["closer_strong"] or f["determined"]))


def make_rule(p):
    """p: dict of switches/thresholds."""
    def rule(f):
        if rule_closer(f, p):
            return True
        if f["pending"] or not f["complete"] or f["punct_end"] and p.get("no_punct", True):
            return False
        if p.get("twist_determined") and f["twist"] and f["determined"]:
            return True
        if p.get("for_after_price") and f["for_after_price"] and f["determined"]:
            return True
        if p.get("all5_determined") and f["all5"] and f["determined"] and f["last_kind"] in p.get("kinds", ()):
            return True
        if p.get("determined_any") and f["determined"] and f["t"] >= p.get("min_t", 0):
            return True
        return False
    return rule


def score(rows, rule):
    total, wrong, early = 0.0, 0, 0.0
    bad = []
    for r in rows:
        commit = None
        for f in r["seq"]:
            if rule(f) and f["pid"]:
                commit = (f["t"], f["pid"])
                break
        final_ok = r["seq"][-1]["pid"] == r["target"]
        s = 0.4 if final_ok else 0.0
        if commit:
            if commit[1] == r["target"]:
                if final_ok:
                    e = (r["n"] - commit[0]) / r["n"]
                    s += 0.6 * e
                    early += e
            else:
                s -= 1.0
                wrong += 1
                bad.append((r["id"], commit[0], " ".join(r["words"])))
        total += s
    return 100 * total / len(rows), wrong, early / len(rows), bad


CANDIDATES = {
    "closer only": {},
    "+twist & determined": {"twist_determined": True},
    "+twist & determined, +'for' after price": {"twist_determined": True, "for_after_price": True},
    "+all5 & determined (slot just read)": {"twist_determined": True, "all5_determined": True,
                                            "kinds": ("cat", "colour", "brand", "size", "num")},
    "+all5 & determined (any)": {"twist_determined": True, "all5_determined": True,
                                 "kinds": ("cat", "colour", "brand", "size", "num", "word", "filler",
                                           "weaksize", "catamb")},
    "+determined anywhere": {"twist_determined": True, "determined_any": True},
}


def kfold(rows, k=5, seed=0):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    picks = []
    held = []
    for i in range(k):
        train = [rows[j] for f in folds[:i] + folds[i + 1:] for j in f]
        test = [rows[j] for j in folds[i]]
        # zero wrong commits on the training folds is a hard constraint; then best score
        best = max(CANDIDATES, key=lambda c: (-score(train, make_rule(CANDIDATES[c]))[1],
                                              score(train, make_rule(CANDIDATES[c]))[0]))
        picks.append(best)
        held.append(score(test, make_rule(CANDIDATES[best])))
    return picks, held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "dev.jsonl"))
    args = ap.parse_args()
    reqs = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    rows = simulate(reqs)
    print(f"{'rule':42} score  wrong  earliness")
    for name, p in CANDIDATES.items():
        sc, wr, ea, bad = score(rows, make_rule(p))
        print(f"{name:42} {sc:5.1f}  {wr:5d}  {ea:6.1%}")
        for b in bad[:6]:
            print("      x", b)
    picks, held = kfold(rows)
    print("\n5-fold CV picks:", picks)
    print("held-out:", [(round(h[0], 1), h[1]) for h in held],
          "mean score", round(sum(h[0] for h in held) / len(held), 1), "wrong", sum(h[1] for h in held))
    # risk table: after the request is complete, how often does the answer still change?
    print("\nrisk by state (first prefix where the request is complete & not pending):")
    buckets = {}
    for r in rows:
        for f in r["seq"]:
            if f["complete"] and not f["pending"]:
                key = (f["twist"], f["determined"], f["all5"], f["closer"])
                b = buckets.setdefault(key, [0, 0])
                b[0] += 1
                b[1] += f["pid"] != r["target"]
    print("  twist determined all5 closer :  prefixes  changed-later")
    for key in sorted(buckets):
        n, c = buckets[key]
        print(f"  {str(key):34} {n:6d}  {c:5d}  ({c / n:.1%})")


if __name__ == "__main__":
    main()
