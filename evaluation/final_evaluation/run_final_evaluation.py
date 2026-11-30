"""Final evaluation of the submitted agent (2026-12-01).

Runs the unmodified official evaluator (evaluate.py) on:
  * public dev (300)                                  - the competition's public set
  * the six research regression sets (1,234 incl. dev) - inspected during development
  * FRESH sets generated here with seeds never used before (20261201-20261206):
      - 3 x 300 'stress' requests (held-out wording vocabulary)
      - 3 x 3,000 'train'-split synthetic requests
and for each: the submitted agent with the optional ONNX reader, the agent with the standard
library only, and the starter-kit baseline.

    .venv/bin/python evaluation/final_evaluation/run_final_evaluation.py

The reader configuration needs onnxruntime + numpy in the interpreter running this script; the
stdlib-only configuration is run with a plain interpreter (--stdlib-python, default `python3`)
and the script verifies that interpreter really lacks onnxruntime.
Outputs: data/ (fresh sets), logs/ (one official per-request log per run), summary.json, results.md.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import summarise  # noqa: E402  (official summary, same numbers evaluate.py prints)

RESEARCH = ROOT / "evaluation" / "research_comparison" / "datasets"
FRESH_STRESS_SEEDS = [20261201, 20261202, 20261203]
FRESH_SYNTH_SEEDS = [20261204, 20261205, 20261206]
USED_SEEDS = {1, 7, 11, 12, 13, 99, 2027, 4242, 31337, 55555, 66666, 77777, 556677, 918273, 314159,
              424242, 135791, 802020, 667788, 271828, 999331, 90001, 90002, 90003, 90004, 90005, 90006}


def datasets(data_dir):
    sets = {"public_dev": ROOT / "dev.jsonl"}
    for name in ["prospective_64", "paired_64", "synthetic_test", "synthetic_stress", "robustness_256"]:
        sets[name] = RESEARCH / f"{name}.jsonl"
    for s in FRESH_STRESS_SEEDS:
        sets[f"fresh_stress_{s}"] = data_dir / f"fresh_stress_{s}.jsonl"
    for s in FRESH_SYNTH_SEEDS:
        sets[f"fresh_synth_{s}"] = data_dir / f"fresh_synth_{s}.jsonl"
    return sets


def generate(data_dir):
    assert not USED_SEEDS & set(FRESH_STRESS_SEEDS + FRESH_SYNTH_SEEDS), "seed reused"
    data_dir.mkdir(parents=True, exist_ok=True)
    gen = ROOT / "train" / "gen_synthetic.py"
    jobs = [("stress", 300, s, f"fresh_stress_{s}") for s in FRESH_STRESS_SEEDS]
    jobs += [("train", 3000, s, f"fresh_synth_{s}") for s in FRESH_SYNTH_SEEDS]
    for split, n, seed, name in jobs:
        out = data_dir / f"{name}.jsonl"
        if not out.exists():
            subprocess.run([sys.executable, str(gen), "--split", split, "--n", str(n), "--seed", str(seed),
                            "--out", str(out)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


def run(python, agent, data, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    subprocess.run([python, "evaluate.py", "--agent", agent, "--data", str(data), "--log", str(log),
                    "--no-baseline"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    s = summarise(rows)
    s["wall_seconds"] = round(time.time() - t, 2)
    s["early_request_count"] = sum(1 for r in rows if r["early_words"] > 0)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdlib-python", default="python3")
    args = ap.parse_args()

    import importlib.util
    assert importlib.util.find_spec("onnxruntime"), "run this script with an interpreter that has onnxruntime"
    probe = subprocess.run([args.stdlib_python, "-c", "import onnxruntime"], capture_output=True)
    assert probe.returncode != 0, f"{args.stdlib_python} has onnxruntime: stdlib-only run would not be stdlib-only"

    generate(HERE / "data")
    configs = {"agent_reader": (sys.executable, "agent.py"),
               "agent_stdlib": (args.stdlib_python, "agent.py"),
               "baseline": (args.stdlib_python, "baseline")}
    summary = {}
    for ds, path in datasets(HERE / "data").items():
        summary[ds] = {}
        for cfg, (py, agent) in configs.items():
            s = run(py, agent, path, HERE / "logs" / f"{ds}__{cfg}.jsonl")
            summary[ds][cfg] = s
            print(f"{ds:24} {cfg:13} n={s['requests']:5} acc={s['accuracy']:.4f} score={s['score']:6.2f} "
                  f"wrong={s['wrong_commits']} early={s['early_share']:.3%} searches={s['searches']:.3f}")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = ["| dataset | n | agent accuracy | agent score | wrong commits | early share | requests committed early "
             "| stdlib-only score | baseline accuracy / score |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds, c in summary.items():
        a, st, b = c["agent_reader"], c["agent_stdlib"], c["baseline"]
        lines.append(f"| {ds} | {a['requests']} | {a['accuracy']:.2%} | {a['score']:.2f} | {a['wrong_commits']} | "
                     f"{a['early_share']:.1%} | {a['early_request_count']} | {st['score']:.2f} | "
                     f"{b['accuracy']:.1%} / {b['score']:.2f} |")
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
