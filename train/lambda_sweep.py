"""Margin (lambda) sweep for the expected-value commit rule (OFFLINE analysis; changes nothing).

    python train/lambda_sweep.py

For lambda = 3.0, 2.9, ..., 0.5, with the agent's floor and without it, reports the dev score and
wrong commits, 5-fold CV, and score / wrong commits on stress-5, -6, -7 and on 10,000 held-out
synthetic requests. Also:
  * CV of the selection step: lambda picked on 4 dev folds (best score, optionally with at most
    1 wrong commit per 300 requests), scored on the 5th;
  * a paired bootstrap of 300-request sets: best-on-dev lambda vs the shipped Agent.EV_LAMBDA.

Commit decisions come from prefix replays (train/data/hz_*.json, written by hazard_data.py) and
the agent's own ev_commit(), hazard model and constants, so the sweep and the agent apply the
same rule (checked against evaluate.py at several settings). Final answers on the stress sets
come from evaluate.py logs with the optional slot reader (train/data/final_s*.jsonl, written by
this script's `--refresh-finals` step), because the reader can change finish() but never a commit.

Writes train/lambda_sweep.json (for plot_lambda_sweep.py) and prints markdown tables.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from agent import EV_FEATURES, Agent, Hazard, ev_commit  # noqa: E402

D = ROOT / "train" / "data"
I_CLOSER, I_TWIST, I_DET = (EV_FEATURES.index(k) for k in ("closer", "twist", "determined"))
LAMBDAS = [round(3.0 - 0.1 * i, 1) for i in range(26)]          # 3.0 ... 0.5
FLOORS = {"floor 0.05": Agent.EV_OPEN_FLOOR, "no floor": 0.0}
SHIPPED = Agent.EV_LAMBDA
BUDGET = 1 / 300                                                  # wrong commits per request
WRONG_COST = 1.0 + 0.02        # a wrong commit, plus the re-search finish() then needs
STRESS = ("s5", "s6", "s7")


def load(name, finals=None):
    with open(D / f"{name}.json", encoding="utf-8") as fh:
        data = json.load(fh)
    if finals:
        with open(D / finals, encoding="utf-8") as fh:
            fin = {json.loads(line)["id"]: json.loads(line)["final"] for line in fh}
        for d in data:
            d["final"] = fin[d["id"]]
    hz = Hazard()
    for d in data:
        for row in d["rows"]:
            if row[1]:
                x = row[2]
                p, r, _ = hz(x)
                row.append((p, r, bool(x[I_CLOSER] or (x[I_TWIST] and x[I_DET]))))
    return data


def per_request(data, lam, floor):
    """-> [(score, wrong)] per request, with the evaluate.py formula."""
    out = []
    for d in data:
        ok = d["final"] == d["target"]
        commit = None
        for row in d["rows"]:
            if row[1]:
                p, r, safe = row[4]
                if ev_commit(p, r, safe, lam, floor)[0]:
                    commit = (row[0], row[3])
                    break
        s, wrong = (0.4 if ok else 0.0), 0
        if commit:
            if commit[1] == d["target"]:
                if ok:
                    s += 0.6 * (d["n"] - commit[0]) / d["n"]
            else:
                s -= WRONG_COST
                wrong = 1
        out.append((s, wrong))
    return out


def summary(v):
    return 100 * sum(s for s, _ in v) / len(v), sum(w for _, w in v)


def folds(n, k=5, seeds=(0, 1, 2)):
    for seed in seeds:
        idx = list(range(n))
        random.Random(seed).shuffle(idx)
        parts = [idx[i::k] for i in range(k)]
        for i in range(k):
            yield [j for p in parts[:i] + parts[i + 1:] for j in p], parts[i]


def cv_fixed(v):
    """fold scores of a fixed lambda; nothing is fitted on dev, so their mean is the dev score."""
    scores = [100 * sum(v[j][0] for j in te) / len(te) for _, te in folds(len(v))]
    m = sum(scores) / len(scores)
    return m, (sum((x - m) ** 2 for x in scores) / (len(scores) - 1)) ** 0.5


def cv_selection(table, budget=None):
    """lambda chosen on 4 folds (best score; with `budget`, among those within it), scored on the 5th."""
    held, wrong, picks = [], 0, []
    n = len(next(iter(table.values())))
    for tr, te in folds(n):
        def score(lam):
            return sum(table[lam][j][0] for j in tr)
        cands = [lam for lam in table if budget is None or sum(table[lam][j][1] for j in tr) <= budget * len(tr)]
        best = max(cands or table, key=score)
        picks.append(best)
        held += [table[best][j][0] for j in te]
        wrong += sum(table[best][j][1] for j in te)
    return 100 * sum(held) / len(held), wrong / 3, {p: picks.count(p) for p in sorted(set(picks))}


def bootstrap(a, b, n=300, reps=10000, seed=0):
    """paired bootstrap over 300-request sets -> (mean, lo, hi) of a, of b, of a - b; P(a > b)."""
    rng = random.Random(seed)
    sa, sb, dd = [], [], []
    for _ in range(reps):
        ix = [rng.randrange(len(a)) for _ in range(n)]
        x = 100 * sum(a[i][0] for i in ix) / n
        y = 100 * sum(b[i][0] for i in ix) / n
        sa.append(x)
        sb.append(y)
        dd.append(x - y)

    def q(v):
        v = sorted(v)
        return sum(v) / len(v), v[int(0.025 * len(v))], v[int(0.975 * len(v))]
    return q(sa), q(sb), q(dd), sum(1 for d in dd if d > 0) / len(dd)


def refresh_finals():
    """final answers with the slot reader (run under a Python that has onnxruntime)."""
    for s in STRESS:
        subprocess.run([sys.executable, str(ROOT / "evaluate.py"), "--agent", "agent.py", "--no-baseline",
                        "--data", str(D / f"stress{s[1:]}.jsonl"), "--log", str(D / f"final_{s}.jsonl")],
                       cwd=ROOT, check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-finals", action="store_true", help="re-run evaluate.py for final answers")
    args = ap.parse_args()
    if args.refresh_finals:
        refresh_finals()
    sets = {"dev": load("hz_dev"), "synth": load("hz_test") + load("hz_cal")}
    sets.update({s: load(f"hz_{s}", f"final_{s}.jsonl") for s in STRESS})
    grid = LAMBDAS + ([SHIPPED] if SHIPPED not in LAMBDAS else [])
    res = {f: {lam: {k: per_request(v, lam, fl) for k, v in sets.items()} for lam in grid}
           for f, fl in FLOORS.items()}

    out = {"lambdas": LAMBDAS, "shipped": SHIPPED, "rows": []}
    for fname in FLOORS:
        print(f"\n### {fname}\n")
        print("| λ | dev score | dev wrong | CV mean ± sd | s5 score / wrong | s6 score / wrong |"
              " s7 score / wrong | stress avg | synthetic score | synthetic wrong /300 |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for lam in grid:
            r = res[fname][lam]
            dv, dw = summary(r["dev"])
            cm, csd = cv_fixed(r["dev"])
            st = [summary(r[s]) for s in STRESS]
            avg = sum(x[0] for x in st) / len(st)
            sy, syw = summary(r["synth"])
            syw300 = syw * 300 / len(r["synth"])
            print(f"| {lam:g} | {dv:.1f} | {dw} | {cm:.1f} ± {csd:.1f} | "
                  + " | ".join(f"{x[0]:.1f} / {x[1]}" for x in st)
                  + f" | {avg:.1f} | {sy:.2f} | {syw300:.2f} |")
            out["rows"].append({"floor": fname, "lambda": lam, "dev": round(dv, 2), "dev_wrong": dw,
                                "cv": round(cm, 2), "cv_sd": round(csd, 2),
                                **{s: round(x[0], 2) for s, x in zip(STRESS, st)},
                                **{f"{s}_wrong": x[1] for s, x in zip(STRESS, st)},
                                "stress_avg": round(avg, 2), "stress_wrong": sum(x[1] for x in st),
                                "synth": round(sy, 2), "synth_wrong_300": round(syw300, 2)})

    print("\n### Which lambda maximises what\n")
    best = {}
    for fname in FLOORS:
        rows = [x for x in out["rows"] if x["floor"] == fname and x["lambda"] in LAMBDAS]
        for key in ("dev", "cv", "stress_avg", "synth"):
            b = max(rows, key=lambda x: x[key])
            best[(fname, key)] = b
            print(f"{fname:10} max {key:10}: λ = {b['lambda']:.1f} ({key} {b[key]:.2f}; dev wrong "
                  f"{b['dev_wrong']}; stress wrong {b['stress_wrong']} in 900; synthetic "
                  f"{b['synth_wrong_300']:.2f} wrong/300)")
        table = {lam: res[fname][lam]["dev"] for lam in LAMBDAS}
        for label, budget in (("unconstrained", None), ("≤ 1 wrong / 300", BUDGET)):
            sc, wr, picks = cv_selection(table, budget)
            print(f"{fname:10} CV of selecting λ ({label}): held-out {sc:.2f}, "
                  f"wrong per pass {wr:.1f}, picks {picks}")
            out[f"cv_selection|{fname}|{label}"] = {
                "score": round(sc, 2), "wrong": wr, "picks": {str(k): v for k, v in picks.items()}}

    hits = [(x["floor"], x["lambda"]) for x in out["rows"] if x["dev"] >= 49]
    print("\nany setting with dev ≥ 49:", hits or "none")

    print("\n### Bootstrap: 300-request sets, paired (10,000 resamples)\n")
    out["bootstrap"] = {}
    lam_best = best[("floor 0.05", "dev")]["lambda"]
    for pool_name, pool in (("dev", ["dev"]), ("stress-5..7", list(STRESS)), ("synthetic 10k", ["synth"])):
        a = sum((res["floor 0.05"][lam_best][p] for p in pool), [])
        b = sum((res["floor 0.05"][SHIPPED][p] for p in pool), [])
        (ma, la, ha), (mb, lb, hb), (md, ld, hd), pw = bootstrap(a, b)
        wa, wb = (sum(w for _, w in v) * 300 / len(v) for v in (a, b))
        print(f"λ={lam_best:g} vs λ={SHIPPED:g} on {pool_name:14}: {ma:.1f} [{la:.1f}, {ha:.1f}] vs "
              f"{mb:.1f} [{lb:.1f}, {hb:.1f}]; diff {md:+.2f} [{ld:+.2f}, {hd:+.2f}]; "
              f"P(better) {pw:.0%}; wrong/300 {wa:.1f} vs {wb:.1f}")
        out["bootstrap"][pool_name] = {"lambda": lam_best, "agg": [ma, la, ha], "shipped": [mb, lb, hb],
                                       "diff": [md, ld, hd], "p_better": pw, "wrong300": [wa, wb]}
    with open(ROOT / "train" / "lambda_sweep.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote train/lambda_sweep.json")


if __name__ == "__main__":
    main()
