"""Live demo: stream a request word by word and show the agent's filters, its state and the commit.

    python demo.py "I want Strydo running shoes in white, size nine, sorry, I meant size ten"
    python demo.py --delay 0.35 "mujhe kaala Urbanyx jacket saadhe teen hazaar tak, M size chahiye"

Uses the same Tools class as evaluate.py, so every search is counted; the product title shown at
the end is the one the agent's own (counted) search returned.
"""
import argparse
import sys
import time

from agent import Agent
from evaluate import Tools

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def state_label(st):
    if st["pending"]:
        return "· waiting (phrase not finished)"
    if st["unresolved"]:
        return "· twist pending (waiting for the new value)"
    if st["twist"]:
        return "· twist read"
    if st["closer"]:
        return "· closing phrase"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="+")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds between words")
    args = ap.parse_args()
    words = " ".join(args.text).split()

    tools = Tools()
    agent = Agent(tools)
    agent.start("demo")
    print(f"slot reader: {'on (onnxruntime)' if agent.model else 'off (rules only)'}\n")
    print(f"{'#':>2}  {'word':14} {'category':13} {'colour':7} {'size':4} {'brand':10} {'max ₹':6}  event")
    committed_at = None
    for t, w in enumerate(words, 1):
        out = agent.observe(w) or {}
        f = out.get("filters", {})
        if out.get("commit"):
            committed_at = t
            event = f"COMMIT {out['commit']}"
        else:
            event = state_label(agent.state)
        cells = [str(f.get(k) or "-") for k in ("category", "colour", "size", "brand", "max_price")]
        print(f"{t:>2}  {w[:14]:14} {cells[0]:13} {cells[1]:7} {cells[2]:4} {cells[3]:10} "
              f"{cells[4]:6}  {event}")
        if args.delay:
            time.sleep(args.delay)
    final = agent.finish()
    title = agent.last_hit["title"] if agent.last_hit else ""
    print(f"\nfinal answer: {final}  {title}")
    if committed_at:
        print(f"committed after word {committed_at} of {len(words)} "
              f"(earliness {(len(words) - committed_at) / len(words):.0%})")
    print(f"searches used: {tools.searches}")


if __name__ == "__main__":
    main()
