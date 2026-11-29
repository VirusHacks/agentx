"""Checks for the optional slot reader (needs the training environment).

    python train/check_slot_model.py [model_dir]

1. The pure-Python WordPiece tokenizer in agent.py matches the Hugging Face tokenizer of the base
   model, token for token, on every dev and stress request.
2. CPU latency of one int8 ONNX call on a single thread.
3. With a second model directory (e.g. a reproduction run): how often the two models give the
   same argmax for each slot over every prefix of dev and stress-5.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import SlotModel, WordPiece  # noqa: E402

BASE = "sentence-transformers/all-MiniLM-L6-v2"
MAXLEN = 48


def texts(*names):
    out = []
    for n in names:
        with open(ROOT / n, encoding="utf-8") as fh:
            out += [json.loads(line) for line in fh if line.strip()]
    return out


def main():
    from transformers import AutoTokenizer
    reqs = texts("dev.jsonl", *(f"train/data/stress{i}.jsonl" for i in ("", 2, 3, 4, 5, 6, 7)))
    hf = AutoTokenizer.from_pretrained(BASE)
    wp = WordPiece(ROOT / "model" / "vocab.txt")
    bad = sum(hf(r["text"], truncation=True, max_length=MAXLEN)["input_ids"] != wp.encode(r["text"], MAXLEN)
              for r in reqs)
    print(f"tokenizer mismatches: {bad} / {len(reqs)} requests")

    m = SlotModel()
    if not m.ok:
        raise SystemExit("slot reader unavailable (onnxruntime / numpy / model files)")
    words = reqs[0]["words"]
    m.cache.clear()
    t0 = time.perf_counter()
    for i in range(200):
        m.cache.clear()
        m.predict(words + [str(i)])
    print(f"int8 ONNX latency: {(time.perf_counter() - t0) / 200 * 1000:.2f} ms per call (1 thread)")

    if len(sys.argv) > 1:
        other = SlotModel(Path(sys.argv[1]))
        agree = total = 0
        for r in texts("dev.jsonl", "train/data/stress5.jsonl"):
            for t in range(1, len(r["words"]) + 1):
                a, b = m.predict(r["words"][:t]), other.predict(r["words"][:t])
                agree += sum(a[k][0] == b[k][0] for k in a)
                total += len(a)
        print(f"argmax agreement with {sys.argv[1]}: {agree / total:.4f} over {total} slot predictions")


if __name__ == "__main__":
    main()
