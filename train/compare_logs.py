"""Check that two evaluate.py --log files describe identical agent behaviour.

    python train/compare_logs.py before.jsonl after.jsonl

Compares, per request: commits (word index and product), final answer, number of searches, and the
filters reported at the last word. Used to prove that refactoring changed nothing.
"""
import json
import sys

KEYS = ("commits", "final", "searches", "filters_reported")


def main():
    a = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
    b = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8")]
    assert len(a) == len(b), "different request counts"
    diffs = [(x["id"], k, x[k], y[k]) for x, y in zip(a, b) for k in KEYS if x[k] != y[k]]
    for d in diffs[:10]:
        print("DIFF", *d)
    print(f"{sys.argv[2]}: {len(a)} requests, {len(diffs)} differences")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
