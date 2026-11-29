"""Calibration of the shipped EV estimator (model/hazard.json) on replays it was not fitted on.

    python train/calibration_report.py [hz_test hz_dev hz_s4 ...]

Prints, per replay file: eligible prefixes, base rate, Brier score, a reliability table and the
expected calibration error (ECE) of the calibrated p. Standard library only.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import Hazard  # noqa: E402

BINS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01]


def report(name, hz):
    with open(ROOT / "train" / "data" / f"{name}.json", encoding="utf-8") as fh:
        data = json.load(fh)
    pairs = [(hz(x)[0], float(pid != d["target"])) for d in data for _, elig, x, pid in d["rows"] if elig]
    n = len(pairs)
    base = sum(y for _, y in pairs) / n
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    print(f"\n{name}: {n} eligible prefixes, base rate {base:.3f}, Brier {brier:.4f}")
    print(f"  {'p bin':>13} {'n':>6} {'mean p':>8} {'observed':>9}")
    ece = 0.0
    for lo, hi in zip(BINS, BINS[1:]):
        b = [(p, y) for p, y in pairs if lo <= p < hi]
        if b:
            mp = sum(p for p, _ in b) / len(b)
            oy = sum(y for _, y in b) / len(b)
            ece += len(b) / n * abs(mp - oy)
            print(f"  {lo:5.3f}-{min(hi, 1):5.3f} {len(b):6d} {mp:8.4f} {oy:9.4f}")
    print(f"  ECE {ece:.4f}")


def main():
    hz = Hazard()
    if not hz.ok:
        raise SystemExit("model/hazard.json missing or incompatible")
    for name in sys.argv[1:] or ["hz_test", "hz_dev", "hz_s4"]:
        report(name, hz)


if __name__ == "__main__":
    main()
