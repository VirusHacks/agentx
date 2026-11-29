"""Fine-tune a small encoder on the GPU (OFFLINE) and export it to ONNX for CPU inference.

    .venv-train\\Scripts\\python train/train_model.py --epochs 2

One shared MiniLM-L6 encoder, mean-pooled, with five heads over a request PREFIX:
  category / colour / size / brand : the value said so far (corrections applied; "none")
  change                           : P(the answer read at this prefix is not the final one)
Training data: train/data/train.jsonl (synthetic, from catalogue.csv; dev is never used).
Validation: train/data/val.jsonl (synthetic, other seed). dev.jsonl is only scored later
through evaluate.py.

Outputs model/slot_model.onnx (+ int8 copy), model/vocab.txt, model/labels.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from search import load_catalogue  # noqa: E402

MODEL_DIR = ROOT / "model"
BASE = "sentence-transformers/all-MiniLM-L6-v2"
MAXLEN = 48


def label_space():
    cat = load_catalogue()
    cats = sorted({p["category"] for p in cat})
    cols = sorted({p["colour"] for p in cat})
    sizes = sorted({p["size"] for p in cat if p["size"]})
    brands = sorted({p["brand"] for p in cat})
    return {"category": ["<none>"] + cats, "colour": ["<none>"] + cols,
            "size": ["<none>"] + sizes, "brand": ["<none>"] + brands}


HEADS = ("category", "colour", "size", "brand")


def load_examples(path, labels, every=1):
    idx = {h: {v: i for i, v in enumerate(labels[h])} for h in HEADS}
    texts, ys = [], []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        for t in range(0, len(r["words"]), every):
            lab = r["labels"][t]
            texts.append(" ".join(r["words"][:t + 1]))
            ys.append([idx[h][lab[h] if lab[h] is not None else "<none>"] for h in HEADS]
                      + [r["changes_later"][t]])
    return texts, torch.tensor(ys, dtype=torch.long)


class SlotModel(nn.Module):
    def __init__(self, encoder, labels):
        super().__init__()
        self.encoder = encoder
        hid = encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.heads = nn.ModuleList([nn.Linear(hid, len(labels[h])) for h in HEADS])
        self.change = nn.Linear(hid, 1)
        self.sizes = [len(labels[h]) for h in HEADS]

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        pooled = self.drop(pooled)
        logits = [h(pooled) for h in self.heads] + [self.change(pooled)]
        return torch.cat(logits, dim=-1)   # one tensor: easy ONNX export


def split_logits(z, sizes):
    out, o = [], 0
    for s in sizes:
        out.append(z[:, o:o + s])
        o += s
    out.append(z[:, o])
    return out


def gpu_log(tag):
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # pragma: no cover
        q = f"nvidia-smi unavailable: {e}"
    alloc = torch.cuda.max_memory_allocated() / 2 ** 20
    print(f"[gpu] {tag}: util/mem/total/temp = {q} | torch max allocated {alloc:.0f} MiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(MODEL_DIR), help="output directory (default: model/)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: refusing to train on CPU (see README_SOLUTION.md, GPU setup)")
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)                       # head initialisation and dropout
    gen = torch.Generator().manual_seed(args.seed)     # batch order
    from transformers import AutoModel, AutoTokenizer

    labels = label_space()
    tok = AutoTokenizer.from_pretrained(BASE)
    enc = AutoModel.from_pretrained(BASE)
    model = SlotModel(enc, labels).to(dev)

    t0 = time.time()
    tr_x, tr_y = load_examples(ROOT / "train/data/train.jsonl", labels)
    va_x, va_y = load_examples(ROOT / "train/data/val.jsonl", labels)
    enc_tr = tok(tr_x, padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt")
    enc_va = tok(va_x, padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt")
    print(f"train prefixes {len(tr_x)}, val prefixes {len(va_x)}, tokenised in {time.time() - t0:.0f}s", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(tr_x) // (args.bs * args.accum))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.06)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()
    gpu_log("start")

    def evaluate():
        model.eval()
        correct = torch.zeros(len(HEADS) + 1)
        n = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(va_x), 512):
                ids = enc_va["input_ids"][i:i + 512].to(dev)
                am = enc_va["attention_mask"][i:i + 512].to(dev)
                y = va_y[i:i + 512].to(dev)
                parts = split_logits(model(ids, am).float(), model.sizes)
                for h in range(len(HEADS)):
                    correct[h] += (parts[h].argmax(-1) == y[:, h]).sum().item()
                correct[-1] += ((parts[-1] > 0).long() == y[:, -1]).sum().item()
                n += len(y)
        model.train()
        return {k: round((correct[i] / n).item(), 4) for i, k in enumerate(list(HEADS) + ["change"])}

    model.train()
    step = 0
    for ep in range(args.epochs):
        te = time.time()
        perm = torch.randperm(len(tr_x), generator=gen)
        tot = 0.0
        for bi in range(0, len(perm) - args.bs + 1, args.bs):
            b = perm[bi:bi + args.bs]
            ids = enc_tr["input_ids"][b].to(dev, non_blocking=True)
            am = enc_tr["attention_mask"][b].to(dev, non_blocking=True)
            y = tr_y[b].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                parts = split_logits(model(ids, am).float(), model.sizes)
                loss = sum(ce(parts[h], y[:, h]) for h in range(len(HEADS))) + bce(parts[-1], y[:, -1].float())
            (loss / args.accum).backward()
            if (bi // args.bs + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if step < steps - 1:
                    sched.step()
                step += 1
            tot += loss.item()
            if (bi // args.bs) % 1000 == 0:
                print(f"  epoch {ep + 1} batch {bi // args.bs}/{len(perm) // args.bs} "
                      f"loss {loss.item():.4f}", flush=True)
        dt = time.time() - te
        print(f"epoch {ep + 1}: {dt:.0f}s ({dt / 60:.1f} min), mean loss {tot / (len(perm) // args.bs):.4f}, "
              f"val acc {evaluate()}", flush=True)
        gpu_log(f"after epoch {ep + 1}")

    # ---------------------------------------------------------------- export
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval().float().cpu()
    dummy = tok(["black running shoes size nine"], padding="max_length", max_length=16, return_tensors="pt")
    onnx_path = out_dir / "slot_model.onnx"
    torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]), str(onnx_path),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"},
                                    "logits": {0: "b"}}, opset_version=17, dynamo=False)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(onnx_path), str(out_dir / "slot_model.int8.onnx"), weight_type=QuantType.QInt8)
        print("quantised int8 model written")
    except Exception as e:  # pragma: no cover
        print("quantisation skipped:", e)
    for f in tok.save_vocabulary(str(out_dir)):      # transformers 5 may name it tokenizer.model
        if Path(f).name != "vocab.txt":
            Path(f).replace(out_dir / "vocab.txt")
    json.dump({"heads": list(HEADS), "labels": labels, "sizes": model.sizes, "maxlen": MAXLEN,
               "base": BASE, "lowercase": True},
              open(out_dir / "labels.json", "w"), indent=1)
    if (out_dir / "slot_model.int8.onnx").exists():
        (out_dir / "slot_model.onnx").unlink()       # only the int8 model is used at run time
    print("exported to", out_dir)


if __name__ == "__main__":
    main()
