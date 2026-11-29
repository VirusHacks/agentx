"""Check that a re-trained hazard file reproduces another (default: the shipped model/hazard.json).

    python train/check_hazard_repro.py path/to/new_hazard.json [reference.json]

Reports the largest weight difference, the largest difference in calibrated p over every eligible
prefix of the dev and synthetic replays, and whether any commit decision (at the agent's
EV_LAMBDA and EV_OPEN_FLOOR) differs. Exit code 0 when no decision differs and max |dp| < 1e-4.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import EV_FEATURES, Agent, Hazard, ev_commit  # noqa: E402

TOL_P = 1e-4
I_CLOSER, I_TWIST, I_DET = (EV_FEATURES.index(k) for k in ("closer", "twist", "determined"))


def flat(m):
    out = []
    for net in m["nets"]:
        for k in ("W1", "b1", "wp", "bp", "wr", "br"):
            v = net[k]
            if isinstance(v, list):
                for row in v:
                    out.extend(row if isinstance(row, list) else [row])
            else:
                out.append(v)
    return out


def main():
    new = Path(sys.argv[1])
    ref = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "model" / "hazard.json"
    with open(new, encoding="utf-8") as fh:
        mn = json.load(fh)
    with open(ref, encoding="utf-8") as fh:
        mr = json.load(fh)
    dw = max(abs(a - b) for a, b in zip(flat(mn), flat(mr)))
    hn, hr = Hazard(new), Hazard(ref)
    dp, flips, n = 0.0, 0, 0
    for name in ("hz_dev.json", "hz_test.json"):
        path = ROOT / "train" / "data" / name
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        for d in data:
            for _, elig, x, _ in d["rows"]:
                if not elig:
                    continue
                n += 1
                safe = bool(x[I_CLOSER] or (x[I_TWIST] and x[I_DET]))
                pn, rn, _ = hn(x)
                pr, rr, _ = hr(x)
                dp = max(dp, abs(pn - pr))
                cn, _ = ev_commit(pn, rn, safe, Agent.EV_LAMBDA, Agent.EV_OPEN_FLOOR)
                cr, _ = ev_commit(pr, rr, safe, Agent.EV_LAMBDA, Agent.EV_OPEN_FLOOR)
                flips += cn != cr
    ok = flips == 0 and dp < TOL_P
    print(f"{new} vs {ref}: max |dweight| {dw:.2e}, max |dp| {dp:.2e} over {n} eligible prefixes, "
          f"{flips} commit decisions differ -> {'REPRODUCED' if ok else 'DIFFERENT'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
