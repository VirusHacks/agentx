"""Ablation table: baseline / rules / +commit policy / +model on dev and the stress sets.

    python train/ablation.py            (run with a Python that has onnxruntime for the +model rows)

Each row runs the official evaluate.py in a subprocess with the agent's env switches.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = {"dev": ROOT / "dev.jsonl",
        "stress-5": ROOT / "train/data/stress5.jsonl",
        "stress-6": ROOT / "train/data/stress6.jsonl",
        "stress-7": ROOT / "train/data/stress7.jsonl"}
R, M = {"AGENT_MODEL": "0"}, {"AGENT_MODEL": "1"}
ROWS = [
    ("baseline", "baseline", {}),
    ("rules, no early commit", "agent.py", dict(M, AGENT_COMMIT="0")),
    ("hand-written commit states (previous policy)", "agent.py", dict(M, AGENT_POLICY="rules")),
    ("EV policy, lambda 2.5", "agent.py", dict(M, AGENT_POLICY="ev", AGENT_LAMBDA="2.5")),
    ("EV policy, lambda 2.75 (final)", "agent.py", dict(M, AGENT_POLICY="ev", AGENT_LAMBDA="2.75")),
    ("EV policy, lambda 3", "agent.py", dict(M, AGENT_POLICY="ev", AGENT_LAMBDA="3")),
    ("EV policy 2.75, rules only (no onnxruntime)", "agent.py", dict(R, AGENT_POLICY="ev", AGENT_LAMBDA="2.75")),
]


def run(agent, data, env):
    e = dict(os.environ, **env, PYTHONIOENCODING="utf-8")
    out = subprocess.run([sys.executable, str(ROOT / "evaluate.py"), "--agent", agent, "--data", str(data),
                          "--no-baseline"], capture_output=True, text=True, env=e, cwd=ROOT).stdout

    def g(pat):
        return re.search(pat, out).group(1)
    return {"acc": g(r"accuracy\s+([\d.]+)"), "wrong": g(r"wrong commits\s+(\d+)"),
            "early": g(r"\(([\d.]+%) of the request"), "searches": g(r"searches/request\s+([\d.]+)"),
            "ms": g(r"latency\s+([\d.]+) ms"), "score": g(r"SCORE\s+([\d.\-]+)")}


def main():
    sel = sys.argv[1:] or list(DATA)
    for name in sel:
        print(f"\n### {name}\n")
        print("| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |")
        print("|---|---|---|---|---|---|---|")
        for label, agent, env in ROWS:
            r = run(agent, DATA[name], env)
            cells = [label, r["acc"], r["wrong"], r["early"], r["searches"], r["ms"], r["score"]]
            print("| " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
