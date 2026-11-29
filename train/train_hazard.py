"""Train the expected-value commit estimator (OFFLINE, GPU if available) and export plain JSON.

    python train/train_hazard.py                         # writes model/hazard.json
    python train/train_hazard.py --out /tmp/hazard.json  # reproduction run, compare afterwards

Input : train/data/hz_train.json (fit), hz_cal.json (isotonic calibration), hz_test.json
        (synthetic calibration check) and hz_dev.json / hz_s4.json (real held-out checks), all
        written by train/hazard_data.py. Only eligible prefixes (hard guards passed) are used.
Model : 30 features -> 32 ReLU -> two heads, an ensemble of N_SEEDS nets (seeds 0..4):
          p = P(the product read at this prefix is not the final target)   (BCE)
          r = remaining share of the request, (n - t) / n                  (BCE on soft targets)
        p is calibrated with isotonic regression on hz_cal.json.
Output: weights, feature standardisation and the isotonic table, evaluated in pure Python by
        agent.Hazard. The commit margin lambda is NOT stored here: it is Agent.EV_LAMBDA.

Determinism: fixed seeds for the split, the initialisation and the batch order, and
torch.use_deterministic_algorithms. Re-running reproduces model/hazard.json to within float
noise (checked by train/check_hazard_repro.py).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import EV_FEATURES, Hazard  # noqa: E402

D = ROOT / "train" / "data"
N_SEEDS = 5
HIDDEN = 32
BATCH = 2048
LR = 3e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 400
PATIENCE = 30            # epochs without validation improvement before stopping
HOLDOUT_SHARE = 10       # 1 in 10 training requests is held out for early stopping


def load(name):
    """Eligible prefixes of a replay file -> (X, y, r, request index)."""
    X, y, r, g = [], [], [], []
    with open(D / name, encoding="utf-8") as fh:
        data = json.load(fh)
    for i, d in enumerate(data):
        for t, elig, x, pid in d["rows"]:
            if elig:
                X.append(x)
                y.append(float(pid != d["target"]))
                r.append((d["n"] - t) / d["n"])
                g.append(i)
    return np.array(X, np.float32), np.array(y, np.float32), np.array(r, np.float32), np.array(g)


class Net(nn.Module):
    def __init__(self, d, h=HIDDEN):
        super().__init__()
        self.l1 = nn.Linear(d, h)
        self.p = nn.Linear(h, 1)
        self.r = nn.Linear(h, 1)

    def forward(self, x):
        z = torch.relu(self.l1(x))
        return self.p(z).squeeze(-1), self.r(z).squeeze(-1)


def train_one(seed, train, val, dim, device):
    xt, yt, rt = train
    xv, yv, rv = val
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    net = Net(dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    bce = nn.BCEWithLogitsLoss()
    best, best_state, bad, ep = float("inf"), None, 0, 0
    for ep in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(len(xt), generator=gen).to(device)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            lp, lr = net(xt[b])
            loss = bce(lp, yt[b]) + bce(lr, rt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lp, lr = net(xv)
            vl, vr = bce(lp, yv).item(), bce(lr, rv).item()
        if vl < best - 1e-5:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    print(f"  seed {seed}: {ep + 1} epochs, best val p-loss {best:.4f}, val r-loss {vr:.4f}", flush=True)
    return net


def reliability(p, y, title):
    bins = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01]
    print(f"  calibration on {title}: n={len(y)}, base rate {y.mean():.3f}, "
          f"Brier {np.mean((p - y) ** 2):.4f}")
    print(f"    {'p bin':>14} {'n':>7} {'mean p':>8} {'observed':>9}")
    ece = 0.0
    for lo, hi in zip(bins, bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            ece += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
            print(f"    {lo:6.3f}-{min(hi, 1):5.3f} {m.sum():7d} {p[m].mean():8.4f} {y[m].mean():9.4f}")
    print(f"    ECE {ece:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "model" / "hazard.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="more replay files in train/data/ to train on (e.g. real request sets)")
    ap.add_argument("--extra-weight", type=int, default=1,
                    help="how many times each extra replay is repeated in the training set")
    args = ap.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    Xtr, ytr, rtr, gtr = load("hz_train.json")
    for name in args.extra:               # real request sets, optionally up-weighted
        for _ in range(args.extra_weight):
            X2, y2, r2, g2 = load(name)
            Xtr, ytr, rtr = np.concatenate([Xtr, X2]), np.concatenate([ytr, y2]), np.concatenate([rtr, r2])
            gtr = np.concatenate([gtr, g2 + gtr.max() + 1])
        print(f"extra training replay {name}: {len(y2)} eligible prefixes x {args.extra_weight}")
    Xca, yca, _, _ = load("hz_cal.json")
    mean = Xtr.mean(0)
    std = Xtr.std(0) + 1e-6
    std[std < 1e-3] = 1.0                 # constant features: leave unscaled

    def to_t(a):
        return torch.tensor(a, device=device)

    def nz(X):
        return to_t((X - mean) / std)

    rng = np.random.default_rng(0)
    n_req = gtr.max() + 1
    hold = np.isin(gtr, rng.choice(n_req, size=n_req // HOLDOUT_SHARE, replace=False))
    train = (nz(Xtr[~hold]), to_t(ytr[~hold]), to_t(rtr[~hold]))
    val = (nz(Xtr[hold]), to_t(ytr[hold]), to_t(rtr[hold]))
    t0 = time.time()
    nets = [train_one(seed, train, val, Xtr.shape[1], device) for seed in range(N_SEEDS)]
    where = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"trained {N_SEEDS} nets in {time.time() - t0:.1f}s on {where}")

    def predict(X):
        with torch.no_grad():
            x = nz(X)
            ps = sum(torch.sigmoid(net(x)[0]) for net in nets) / len(nets)
            rs = sum(torch.sigmoid(net(x)[1]) for net in nets) / len(nets)
        return ps.cpu().numpy(), rs.cpu().numpy()

    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(predict(Xca)[0], yca)
    xs, ys = iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()
    kx, ky = [xs[0]], [ys[0]]             # compact table: drop interior points of flat runs
    for i in range(1, len(xs) - 1):
        if not (ys[i] == ys[i - 1] == ys[i + 1]):
            kx.append(xs[i])
            ky.append(ys[i])
    kx.append(xs[-1])
    ky.append(ys[-1])

    print("\ncalibrated probabilities on data not used for fitting")
    for name in ("hz_test.json", "hz_dev.json", "hz_s4.json"):
        if not (D / name).exists():
            continue
        X, y, r, _ = load(name)
        p, rh = predict(X)
        reliability(np.interp(p, kx, ky), y, name)
        print(f"    r head MAE {np.abs(rh - r).mean():.3f} (mean r {r.mean():.3f})")

    exported = []
    for net in nets:
        sd = {k: v.cpu().numpy().astype(float) for k, v in net.state_dict().items()}
        exported.append({"W1": sd["l1.weight"].tolist(), "b1": sd["l1.bias"].tolist(),
                         "wp": sd["p.weight"][0].tolist(), "bp": float(sd["p.bias"][0]),
                         "wr": sd["r.weight"][0].tolist(), "br": float(sd["r.bias"][0])})
    out = {"features": EV_FEATURES, "mean": mean.astype(float).tolist(), "std": std.astype(float).tolist(),
           "nets": exported, "iso_x": kx, "iso_y": ky,
           "trained_on": "train/train_hazard.py: 5-net ensemble on train/data/hz_train.json "
                         "(20,000 synthetic requests, seed 11)"
                         + (f" plus {', '.join(args.extra)} (x{args.extra_weight})" if args.extra else "")
                         + "; isotonic calibration on hz_cal.json (seed 12)"}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh)

    hz = Hazard(Path(args.out))           # parity with the pure-Python evaluator
    X = load("hz_dev.json")[0][:200] if (D / "hz_dev.json").exists() else Xca[:200]
    p_t = predict(X)[0]
    diff = max(abs(hz(list(map(float, x)))[2] - pt) for x, pt in zip(X, p_t))
    print(f"\nwrote {args.out} ({len(kx)} isotonic points); pure-Python vs torch max |dp| {diff:.2e}")


if __name__ == "__main__":
    main()
