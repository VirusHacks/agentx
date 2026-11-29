"""Replay prefixes for the expected-value commit rule (OFFLINE).

    python train/hazard_data.py synth --split train --n 20000 --seed 11 --out train/data/hz_train.json
    python train/hazard_data.py synth --split train --n 6000  --seed 12 --out train/data/hz_cal.json
    python train/hazard_data.py file  --data dev.jsonl                  --out train/data/hz_dev.json

For every prefix of every request it runs the agent's parser (rules only) and records whether
the prefix is eligible to commit (the hard guards), the EV feature vector, the product the agent
would commit to (local search, offline only) and the request's target. Labels:
  y = 1 if the product read at this prefix is not the target (a commit here would be wrong)
  r = (n - t) / n, the share of the request still to come
Synthetic requests come from train/gen_synthetic.py with dev-matched twist rates (18% corrections,
17% late constraints); dev and the stress sets are replayed the same way for the margin sweep.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
os.environ["AGENT_MODEL"] = "0"
os.environ["AGENT_POLICY"] = "rules"

from agent import Agent, ev_features  # noqa: E402
from search import search  # noqa: E402


class _NoTools:
    def search(self, *a, **k):
        raise RuntimeError("replay does not call tools")


def replay(reqs):
    agent = Agent(_NoTools())
    cache = {}
    out = []
    for r in reqs:
        agent.start(r.get("id", ""))
        n = len(r["words"])
        rows = []
        for t, w in enumerate(r["words"], 1):
            agent.words.append(w)
            st = agent.parser.parse(agent.words)
            slots = st["slots"]
            f = agent._relax(agent._search_filters(slots))
            key = tuple(sorted(f.items()))
            if key not in cache:
                h = search("", f, k=1)
                cache[key] = h[0]["product_id"] if h else None
            pid = cache[key]
            elig = agent._eligible(st, slots)
            x = ev_features(agent, st, slots, t) if elig else None
            rows.append([t, int(elig), x, pid])
        out.append({"id": r.get("id", ""), "n": n, "target": r["target"], "tags": r.get("tags", []),
                    "final": rows[-1][3], "rows": rows})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synth", "file"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    if args.mode == "synth":
        from gen_synthetic import Gen
        g = Gen(args.split, args.seed)
        reqs = []
        while len(reqs) < args.n:
            q = g.request()
            if q:
                q["id"] = f"hz{args.seed}-{len(reqs)}"
                reqs.append(q)
    else:
        with open(args.data, encoding="utf-8") as fh:
            reqs = [json.loads(line) for line in fh if line.strip()]
    data = replay(reqs)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    elig = sum(row[1] for d in data for row in d["rows"])
    pos = sum(1 for d in data for row in d["rows"] if row[1] and row[3] != d["target"])
    tw = {k: sum(k in d["tags"] for d in data) / len(data) for k in ("correction", "late_constraint", "code_mixed")}
    print(f"{args.out}: {len(data)} requests, {sum(len(d['rows']) for d in data)} prefixes, "
          f"{elig} eligible, {pos} eligible-but-wrong ({pos / max(elig, 1):.1%}); tags {tw}; "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
