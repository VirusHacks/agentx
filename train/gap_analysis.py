"""Gap analysis (OFFLINE): where does the agent lose earliness against the oracle?

    python train/gap_analysis.py [--data dev.jsonl]

For each request the oracle commits at `earliest` (analysis only; never used at run time).
Lost earliness = oracle share - achieved share. Each loss is assigned to the reason the agent
could not commit at the oracle word, checked in this order:

  slot not read yet      category / colour / size (if sized) missing at the oracle word
  phrase pending         the oracle word ends inside a phrase ("extra", "size", a full stop ...)
  uncertain reading      unknown word, conflicting readings or an ambiguous category
  correction pending     a twist cue was read but its new value has not arrived
  brand open             no twist yet, brand not said and not pinned by the catalogue
  no closer, no twist    everything read and pinned, but no closing phrase and no twist yet
  price / comma pending  twist rule would fire, but a price phrase or comma is unfinished
  other                  anything else
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("AGENT_MODEL", "0")

from agent import Agent  # noqa: E402
from evaluate import Tools  # noqa: E402


def cause(agent, st):
    s = st["slots"]
    if not agent._complete(s):
        return "slot not read yet"
    if st["hard_pending"]:
        return "phrase pending"
    if st["unknown"] or st["conflict"] or st["cat_guess"]:
        return "uncertain reading"
    if st["unresolved"]:
        return "correction pending"
    if not st["twist"] and not st["closer"]:
        if not agent._determined(s):
            return "brand open"
        return "no closer, no twist"
    if st["pending"]:
        return "price / comma pending"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "dev.jsonl"))
    args = ap.parse_args()
    reqs = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    tools = Tools()
    agent = Agent(tools)
    lost = collections.Counter()
    count = collections.Counter()
    by_tag = collections.defaultdict(collections.Counter)
    total_oracle = total_got = 0.0
    examples = collections.defaultdict(list)
    for r in reqs:
        n, E = len(r["words"]), r["earliest"]
        agent.start(r["id"])
        commit_t = None
        states = []
        for t, w in enumerate(r["words"], 1):
            out = agent.observe(w)
            states.append(agent.state)
            if out and out.get("commit") and commit_t is None:
                commit_t = t if out["commit"] == r["target"] else -t
        agent.finish()
        oracle = (n - E) / n
        got = (n - commit_t) / n if commit_t and commit_t > 0 else 0.0
        total_oracle += oracle
        total_got += got
        gap = oracle - got
        if gap <= 1e-9:
            continue
        c = cause(agent, states[E - 1])
        lost[c] += gap
        count[c] += 1
        for tag in r["tags"] or ["plain"]:
            by_tag[tag][c] += gap
        if len(examples[c]) < 3:
            examples[c].append(f'{" ".join(r["words"][:E])} ‖ {" ".join(r["words"][E:])}'
                               f'   (commit at {commit_t}, oracle {E}, n {n})')
    N = len(reqs)
    print(f"oracle earliness {total_oracle / N:.1%}, agent {total_got / N:.1%}; "
          f"gap = {60 * (total_oracle - total_got) / N:.2f} score points (0.6 x earliness x 100)\n")
    print(f"{'cause':24} {'requests':>8} {'points lost':>12}")
    for c, v in lost.most_common():
        print(f"{c:24} {count[c]:8d} {60 * v / N:12.2f}")
    print("\nby tag (points lost):")
    for tag, cnt in sorted(by_tag.items()):
        print(f"  {tag:16}", ", ".join(f"{c}: {60 * v / N:.2f}" for c, v in cnt.most_common()))
    print("\nexamples ( ‖ marks the oracle word):")
    for c, ex in examples.items():
        print(f"  [{c}]")
        for e in ex:
            print("     ", e)


if __name__ == "__main__":
    main()
