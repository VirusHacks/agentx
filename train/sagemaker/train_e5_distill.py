"""SageMaker A10G GPU training pipeline for AgentX Challenge 1 (Anticipatory Commerce).

Runs end-to-end on ml.g5.xlarge (A10G 24 GB) with zero dev.jsonl leakage:
  Phase 1: Build a diverse synthetic corpus (catalogue-grounded, rich unseen synonyms,
           contrastive/negation constructions, Hinglish + Devanagari Hindi, varied closers).
  Phase 2: Distill hard paraphrased/contrastive prefixes through the team's fine-tuned
           Qwen3-4B SFT adapter (Dash10107/agentx-qwen4b-ddp, bundled in ./adapter).
  Phase 3: Fine-tune intfloat/multilingual-e5-small (12L x 384H, 118M params) with
           attention pooling + last-token residual + semantic prototype-initialized cosine
           slot heads + text-conditioned change & closer heads (differential LR).
  Phase 4: Lossless Latin+Devanagari SentencePiece vocab pruning (~40 MB INT8 ONNX),
           pure-Python Unigram Viterbi parity verification, and dynamic INT8 quantization.
  Phase 5: Reproducibly train and isotonically calibrate the 5-seed EV commit ensemble
           (hazard.json) on replays of the current agent.py parser.

All final artifacts are written to SM_MODEL_DIR (/opt/ml/model) for download from S3.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from search import load_catalogue, search  # noqa: E402
from gen_synthetic import Gen, price_text  # noqa: E402

BASE_MODEL = "intfloat/multilingual-e5-small"
QWEN_BASE = "Qwen/Qwen3-4B-Instruct-2507"
QWEN_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
HEADS = ("category", "colour", "size", "brand")
MAXLEN = 56
E5_PREFIX = "query: "

# Broad general-language synonyms & Devanagari forms (strictly general vocabulary, never dev text)
EXTRA_CAT = {
    "running shoes": ["athletic footwear", "running footwear", "marathon trainers", "jogging kicks", "रनिंग शूज", "दौड़ने के जूते"],
    "sneakers": ["lifestyle kicks", "everyday footwear", "streetwear shoes", "canvas kicks", "स्नीकर्स", "जूते"],
    "sandals": ["open footwear", "beach slides", "pool sliders", "चप्पल", "सैंडल"],
    "t-shirts": ["crewneck tee", "round neck tee", "graphic t-shirt", "cotton tee", "टी-शर्ट", "टीशर्ट"],
    "shirts": ["collared shirt", "dress top", "button-up shirt", "office shirt", "शर्ट", "कमीज"],
    "jeans": ["denim trousers", "blue denims", "slim fit denim", "जींस", "डेनिम"],
    "dresses": ["evening gown", "summer sundress", "one-piece dress", "ड्रेस", "फ्रॉक"],
    "kurtas": ["traditional tunic", "ethnic tunic", "ethnic kurta", "festive kurta", "कुर्ता", "कुर्ती"],
    "hoodies": ["pullover", "fleece pullover", "hooded fleece", "zip-up hoodie", "हुडी", "स्वेटशर्ट"],
    "jackets": ["outerwear jacket", "anorak", "windbreaker coat", "lightweight coat", "जैकेट", "कोट"],
    "track pants": ["athletic trousers", "training trousers", "gym joggers", "sweat bottoms", "ट्रैक पैंट", "जॉगर्स"],
    "backpacks": ["rucksack bag", "knapsack", "daypack bag", "laptop pack", "बैकपैक", "बैग"],
    "caps": ["headgear", "baseball hat", "sun cap", "टोपी", "कैप"],
    "headphones": ["audio headset", "over-ear cans", "wireless earpiece", "हेडफोन", "इयरफोन"],
    "watches": ["wrist timepiece", "analog timepiece", "smart wristwatch", "घड़ी", "वॉच"],
    "wallets": ["leather billfold", "pocket purse", "card billfold", "बटुआ", "वॉलेट"],
}

EXTRA_COLOUR = {
    "black": ["noir", "ebony", "obsidian", "pitch black", "काला", "काली", "काले"],
    "white": ["ivory white", "snow white", "pure white", "सफेद", "सफ़ेद"],
    "red": ["crimson", "scarlet", "ruby red", "vermilion", "लाल"],
    "blue": ["indigo", "cobalt", "cerulean", "azure blue", "नीला", "नीली"],
    "navy": ["midnight blue", "deep navy", "dark indigo", "नेवी", "गहरा नीला"],
    "green": ["emerald", "forest green", "jade green", "हरा", "हरी"],
    "olive": ["olive drab", "moss green", "military olive", "ऑलिव"],
    "grey": ["slate grey", "ash gray", "graphite", "heather grey", "ग्रे", "सलेटी"],
    "beige": ["sand beige", "oatmeal", "fawn", "tan cream", "बेज", "क्रीम"],
    "brown": ["espresso brown", "chestnut", "mahogany", "mocha", "भूरा", "भूरी"],
    "maroon": ["oxblood", "deep wine", "claret", "burgundy red", "मैरून"],
    "yellow": ["mustard yellow", "sunflower", "lemon yellow", "ochre", "पीला", "पीली"],
    "pink": ["rose pink", "blush pink", "coral pink", "magenta", "गुलाबी"],
    "gold": ["metallic gold", "champagne gold", "gilded", "सुनहरा", "गोल्ड"],
    "silver": ["platinum", "metallic silver", "brushed steel", "चांदी", "सिल्वर"],
    "tan": ["camel brown", "warm tan", "cognac", "टैन"],
}

EXTRA_CLOSERS = [
    "that should be everything", "that is all", "nothing else", "would be great",
    "let me know", "cheers", "appreciate it", "show options", "send options",
    "दिखा दीजिए", "चाहिए प्लीज", "मिलेगा क्या", "जल्दी दिखाओ",
]

LABEL_DESCRIPTIONS = {
    "category": {
        "<none>": "no product category mentioned yet",
        "running shoes": "running shoes athletic jogging sports trainers footwear",
        "sneakers": "sneakers casual lifestyle street canvas shoes kicks",
        "sandals": "sandals slides flip flops chappals slippers open footwear",
        "t-shirts": "t-shirts tee crewneck polo graphic cotton shirt",
        "shirts": "shirts formal casual collared button down dress shirt",
        "jeans": "jeans denim pants trousers slim skinny fit",
        "dresses": "dresses frock gown sundress midi maxi one piece",
        "kurtas": "kurtas kurti traditional ethnic Indian tunic",
        "hoodies": "hoodies hooded sweatshirt pullover fleece top",
        "jackets": "jackets bomber puffer windbreaker coat anorak outerwear",
        "track pants": "track pants joggers sweatpants athletic training trousers lowers",
        "backpacks": "backpacks rucksack knapsack school laptop travel bag",
        "caps": "caps baseball hat snapback headgear topi",
        "headphones": "headphones headset earphones earbuds wireless audio cans",
        "watches": "watches wristwatch timepiece analog smartwatch ghadi",
        "wallets": "wallets purse billfold cardholder bifold batua",
    },
    "colour": {
        "<none>": "no colour shade mentioned yet",
        "black": "black noir ebony jet dark kaala काला",
        "white": "white snow ivory off-white safed सफेद",
        "red": "red crimson scarlet ruby cherry laal लाल",
        "blue": "blue indigo cobalt sky azure cerulean neela नीला",
        "navy": "navy dark blue midnight deep navyblue नेवी",
        "green": "green emerald forest jade bottle hara हरा",
        "olive": "olive army military khaki moss green",
        "grey": "grey gray charcoal slate ash graphite saleti ग्रे",
        "beige": "beige cream sand khaki fawn oatmeal ivory",
        "brown": "brown chocolate coffee espresso chestnut bhura भूरा",
        "maroon": "maroon burgundy wine oxblood claret mehroon",
        "yellow": "yellow mustard lemon sunflower haldi peela पीला",
        "pink": "pink rose blush baby magenta fuchsia gulabi गुलाबी",
        "gold": "gold golden metallic sunehra सुनहरा",
        "silver": "silver chrome steel platinum chandi चांदी",
        "tan": "tan camel tawny cognac light brown",
    },
}


def label_space():
    cat = load_catalogue()
    return {
        "category": ["<none>"] + sorted({p["category"] for p in cat}),
        "colour": ["<none>"] + sorted({p["colour"] for p in cat}),
        "size": ["<none>"] + sorted({p["size"] for p in cat if p["size"]}),
        "brand": ["<none>"] + sorted({p["brand"] for p in cat}),
    }


def make_augmented_request(rng, combos, sizes_by_cat, labels_dict):
    """Generate a rich paraphrased / contrastive / Devanagari / Hinglish synthetic request."""
    cat, col, size, brand = rng.choice(combos)
    use_brand = rng.random() < 0.85
    use_price = rng.random() < 0.72
    use_devanagari = rng.random() < 0.14
    use_contrast = rng.random() < 0.35
    use_closer = rng.random() < 0.55

    # Pick rich surface forms
    c_form = rng.choice(EXTRA_CAT[cat] + [cat])
    col_form = rng.choice(EXTRA_COLOUR[col] + [col])
    if use_devanagari:
        hi_cats = [x for x in EXTRA_CAT[cat] if any("\u0900" <= ch <= "\u097F" for ch in x)]
        hi_cols = [x for x in EXTRA_COLOUR[col] if any("\u0900" <= ch <= "\u097F" for ch in x)]
        if hi_cats and rng.random() < 0.7:
            c_form = rng.choice(hi_cats)
        if hi_cols and rng.random() < 0.8:
            col_form = rng.choice(hi_cols)

    # Size phrase
    sz_form = None
    if size:
        if size in ("XS", "S", "M", "L", "XL", "XXL"):
            sz_map = {
                "XS": ["XS", "extra small"], "S": ["S", "small"], "M": ["M", "medium"],
                "L": ["L", "large"], "XL": ["XL", "extra large"], "XXL": ["XXL", "2XL", "double XL"],
            }
            sz_form = rng.choice([f"size {rng.choice(sz_map[size])}", f"in {rng.choice(sz_map[size])}", rng.choice(sz_map[size])])
        elif int(size) >= 26:
            sz_form = rng.choice([f"waist {size}", f"{size} inch waist", f"size {size}"])
        else:
            sz_form = rng.choice([f"size {size}", f"UK {size}", f"{size} UK", f"{size} number"])

    # Build slot segments: (slot_name, value, phrase)
    segs = [("category", cat, c_form), ("colour", col, rng.choice([col_form, f"in {col_form}"]))]
    if sz_form:
        segs.append(("size", size, sz_form))
    if use_brand:
        segs.append(("brand", brand, rng.choice([brand, f"from {brand}", f"by {brand}", f"{brand}'s"])))
    if use_price:
        p_val = rng.choice([600, 800, 1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000])
        segs.append(("price", None, rng.choice([f"under {p_val}", f"below Rs {p_val}", f"within {p_val} rupees", f"max ₹{p_val}"])))

    rng.shuffle(segs)

    # Optional contrastive negation ("white instead of black", "size 9, not size 10", "white chahiye, black nahi")
    contrast_slot = None
    if use_contrast:
        cand_slots = [s for s in ("colour", "category", "brand", "size") if any(x[0] == s for x in segs)]
        if cand_slots:
            cs = rng.choice(cand_slots)
            contrast_slot = cs
            for idx, (sn, sv, sp) in enumerate(segs):
                if sn != cs:
                    continue
                if cs == "colour":
                    other = rng.choice([x for x in EXTRA_COLOUR if x != col])
                    o_form = rng.choice(EXTRA_COLOUR[other] + [other])
                elif cs == "category":
                    other = rng.choice([x for x in EXTRA_CAT if x != cat])
                    o_form = rng.choice(EXTRA_CAT[other] + [other])
                elif cs == "brand":
                    all_b = [b for b in labels_dict["brand"] if b not in ("<none>", brand)]
                    o_form = rng.choice(all_b)
                else:
                    all_s = [s for s in sizes_by_cat.get(cat, set()) if s and s != size]
                    if not all_s:
                        break
                    o_form = f"size {rng.choice(all_s)}"
                pat = rng.choice([
                    f"{sp} instead of {o_form}",
                    f"{sp} rather than {o_form}",
                    f"{sp}, not {o_form}",
                    f"{sp}, not the {o_form} one",
                    f"not {o_form}, {sp}",
                    f"{sp} chahiye, {o_form} nahi",
                ])
                segs[idx] = (sn, sv, pat)
                break

    # Optional real mid-request correction (if not contrastive)
    has_corr = (not use_contrast) and (rng.random() < 0.22)
    opener = rng.choice(["मुझे", "मुझे एक", "दिखाओ"] if use_devanagari else [
        "", "hi, I want", "looking for", "show me", "I need", "can you find", "mujhe", "ek"
    ])
    closer = rng.choice(EXTRA_CLOSERS) if use_closer else ""

    words, word_labels, is_closing_flags = [], [], []
    cur = {h: None for h in HEADS}

    def add_chunk(text, slot_update=None, closing=False):
        ws = text.split()
        if not ws:
            return
        for j, w in enumerate(ws):
            if slot_update is not None and j == len(ws) - 1:
                cur[slot_update[0]] = slot_update[1]
            words.append(w)
            word_labels.append(dict(cur))
            is_closing_flags.append(1 if closing else 0)

    add_chunk(opener)
    for sn, sv, sp in segs:
        if has_corr and sn in ("colour", "size", "brand") and rng.random() < 0.5:
            has_corr = False
            if sn == "colour":
                old = rng.choice([x for x in EXTRA_COLOUR if x != col])
                old_form = rng.choice(EXTRA_COLOUR[old] + [old])
                add_chunk(old_form, (sn, old))
            elif sn == "brand":
                old = rng.choice([b for b in labels_dict["brand"] if b not in ("<none>", brand)])
                add_chunk(old, (sn, old))
            else:
                olds = [s for s in sizes_by_cat.get(cat, set()) if s and s != size]
                if olds:
                    old = rng.choice(olds)
                    add_chunk(f"size {old}", (sn, old))
            cue = rng.choice(["sorry, I meant", "actually make it", "no wait,", "nahi, matlab"])
            add_chunk(cue)
        add_chunk(sp, (sn, sv) if sn in HEADS else None)

    if closer:
        add_chunk(closer, closing=True)

    if len(words) < 3:
        return None
    final_state = dict(cur)
    changes_later = [0 if word_labels[t] == final_state else 1 for t in range(len(words))]
    return {
        "words": words,
        "labels": word_labels,
        "changes_later": changes_later,
        "is_closing": is_closing_flags,
        "gold": final_state,
    }


def build_corpus(n_base, n_aug, seed, labels_dict):
    """Build combined base Gen('train') + rich augmented corpus."""
    g = Gen("train", seed)
    rng = random.Random(seed + 777)
    cat_rows = load_catalogue()
    combos = sorted({(p["category"], p["colour"], p["size"], p["brand"]) for p in cat_rows})
    sizes_by_cat = {}
    for c, _, s, _ in combos:
        sizes_by_cat.setdefault(c, set()).add(s)

    reqs = []
    # Base generator requests (matching dev/commerce grammar)
    closer_markers = {
        "for", "as", "need", "nothing", "if", "thanks", "thank", "please", "pls",
        "chahiye", "milega?", "dikhao", "hai", "mil",
    }
    while len(reqs) < n_base:
        q = g.request()
        if not q:
            continue
        L = len(q["words"])
        # Derive is_closing flag: after all final slots are already stabilized & closer begins
        final_lab = q["labels"][-1]
        closing = [0] * L
        for t in range(L):
            if q["labels"][t] == final_lab and q["changes_later"][t] == 0 and t >= q.get("earliest", L):
                tok = q["words"][t].lower().strip(",.?!")
                if tok in closer_markers or (t > 0 and closing[t - 1] == 1):
                    closing[t] = 1
        q["is_closing"] = closing
        q["gold"] = {h: q["filters"][h] for h in HEADS}
        reqs.append(q)

    # Rich augmented requests (unseen synonyms, contrastive/negation, Devanagari)
    aug_count = 0
    while aug_count < n_aug:
        q = make_augmented_request(rng, combos, sizes_by_cat, labels_dict)
        if q:
            reqs.append(q)
            aug_count += 1
    return reqs


def run_qwen_teacher_distillation(aug_reqs, labels_dict, max_samples=1000, time_budget_s=300):
    """Use the team's fine-tuned Qwen3-4B SFT adapter (Dash10107/agentx-qwen4b-ddp) in bf16
    on the A10G to verify and distill hard paraphrased/contrastive prefixes."""
    ch_adapter = Path(os.environ.get("SM_CHANNEL_ADAPTER", "/opt/ml/input/data/adapter"))
    adapter_dir = ch_adapter if (ch_adapter / "adapter_model.safetensors").exists() else (SRC_DIR / "adapter")
    if not (adapter_dir / "adapter_model.safetensors").exists():
        print("[teacher] adapter directory not found; skipping Qwen3-4B distillation.", flush=True)
        return []
    t0 = time.time()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        print(f"[teacher] Loading {QWEN_BASE} + bundled SFT adapter (bf16 on A10G)...", flush=True)
        tok = AutoTokenizer.from_pretrained(QWEN_BASE, revision=QWEN_REV, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(
            QWEN_BASE, revision=QWEN_REV, torch_dtype=torch.bfloat16, device_map={"": 0}
        )
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        model.eval()

        domains = {k: labels_dict[k][1:] for k in HEADS}
        compact_dom = json.dumps(domains, ensure_ascii=False, separators=(",", ":"))
        sys_p = (
            "You track a shopping request as words arrive. Only use the supplied prefix for current intent. "
            "Return one compact JSON object, no prose. Arrays c and f have 5 entries in order "
            "category,colour,size,brand,max_price. c=current completed constraints; f=best guess of eventual constraints. "
            "Use null for unknown or removed constraints. Use integer rupees for max_price. "
            "u=list of slots likely to be stated or revised later, p=list of incomplete slots now, "
            "r=0/1 future revision likely, q=0/1 correction pending now, n=estimated words remaining (nonnegative integer). "
            "Do not confuse ages or quantities with sizes. Respect replacements and removal. "
            "Allowed categorical values: " + compact_dom + '. Slot names: ["category","colour","size","brand","max_price"].'
        )

        # Pick diverse hard prefixes from augmented requests
        rng = random.Random(123)
        pool = [r for r in aug_reqs if len(r["words"]) >= 5]
        rng.shuffle(pool)
        selected = pool[:max_samples]
        distilled = []
        bs = 16
        agreed = 0
        valid_json = 0

        with torch.inference_mode():
            for i in range(0, len(selected), bs):
                if time.time() - t0 > time_budget_s:
                    print(f"[teacher] Reached {time_budget_s}s budget at {i}/{len(selected)}", flush=True)
                    break
                batch_reqs = selected[i:i + bs]
                prompts = [
                    tok.apply_chat_template(
                        [{"role": "system", "content": sys_p},
                         {"role": "user", "content": "Observed prefix: " + " ".join(r["words"])}],
                        tokenize=False, add_generation_prompt=True
                    )
                    for r in batch_reqs
                ]
                enc = tok(prompts, padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
                gen = model.generate(
                    **enc, do_sample=False, max_new_tokens=140,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True
                )
                outs = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
                for req, raw in zip(batch_reqs, outs):
                    try:
                        obj = json.loads(raw.strip())
                        c = obj.get("c", [])
                        if not (isinstance(c, list) and len(c) == 5):
                            continue
                        valid_json += 1
                        pred_d = {k: c[idx] for idx, k in enumerate(HEADS)}
                        gold_d = req["gold"]
                        if pred_d == gold_d:
                            agreed += 1
                            # Teacher-verified hard example gets extra weight in student training
                            distilled.append((
                                " ".join(req["words"]),
                                [gold_d[h] for h in HEADS],
                                0,
                                req["is_closing"][-1],
                            ))
                    except Exception:
                        continue
                if (i // bs) % 10 == 0:
                    print(f"  [teacher] {i + len(batch_reqs)}/{len(selected)} | valid={valid_json} agreed={agreed} ({time.time()-t0:.0f}s)", flush=True)

        print(f"[teacher] Completed in {time.time()-t0:.1f}s: valid={valid_json}, teacher-verified={agreed}", flush=True)
        del model, base, tok
        torch.cuda.empty_cache()
        return distilled
    except Exception as exc:
        print(f"[teacher] Qwen3-4B distillation skipped due to error: {exc}", flush=True)
        torch.cuda.empty_cache()
        return []


class AttentionPoolSlotModel(nn.Module):
    """12-layer multilingual E5 encoder with attention pooling + last-token residual
    and semantic prototype-initialized cosine classifier heads + change & closer heads."""

    def __init__(self, encoder, labels, proto_weights=None):
        super().__init__()
        self.encoder = encoder
        hid = encoder.config.hidden_size
        self.attn_score = nn.Sequential(nn.Linear(hid, hid // 2), nn.Tanh(), nn.Linear(hid // 2, 1))
        self.norm = nn.LayerNorm(hid)
        self.drop = nn.Dropout(0.1)
        self.heads = nn.ModuleList([nn.Linear(hid, len(labels[h])) for h in HEADS])
        self.logit_scales = nn.ParameterList([nn.Parameter(torch.tensor(12.0)) for _ in HEADS])
        self.change = nn.Linear(hid, 1)
        self.closer = nn.Linear(hid, 1)
        self.sizes = [len(labels[h]) for h in HEADS]

        # Initialize slot heads with L2-normalized pretrained E5 label prototypes
        if proto_weights is not None:
            with torch.no_grad():
                for idx, h in enumerate(HEADS):
                    if h in proto_weights:
                        self.heads[idx].weight.copy_(proto_weights[h])
                        self.heads[idx].bias.zero_()

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.to(out.dtype)
        # Attention pooling (order/recency-sensitive via transformer positional encodings)
        scores = self.attn_score(out).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        attn_pooled = (out * weights).sum(dim=1)
        # Last non-padding token residual (captures trailing corrections & closers cleanly)
        lengths = attention_mask.sum(dim=1).clamp(min=1) - 1
        idx = lengths.view(-1, 1, 1).expand(-1, 1, out.size(-1))
        last_tok = torch.gather(out, 1, idx).squeeze(1)
        pooled = self.drop(self.norm(attn_pooled + 0.25 * last_tok))
        pooled_norm = F.normalize(pooled, p=2, dim=-1)

        slot_logits = []
        for idx, head in enumerate(self.heads):
            w_norm = F.normalize(head.weight, p=2, dim=-1)
            scale = self.logit_scales[idx].clamp(min=2.0, max=30.0)
            slot_logits.append(scale * F.linear(pooled_norm, w_norm) + head.bias)
        return torch.cat(slot_logits + [self.change(pooled), self.closer(pooled)], dim=-1)


def build_prototypes(encoder, tok, labels, device):
    """Compute normalized pretrained E5 embeddings for each catalogue value description."""
    encoder.eval()
    protos = {}
    with torch.no_grad():
        for h in HEADS:
            descs = []
            for v in labels[h]:
                if h in LABEL_DESCRIPTIONS and v in LABEL_DESCRIPTIONS[h]:
                    descs.append(E5_PREFIX + LABEL_DESCRIPTIONS[h][v])
                elif v == "<none>":
                    descs.append(E5_PREFIX + f"no {h} specified")
                else:
                    descs.append(E5_PREFIX + f"{h} {v}")
            enc = tok(descs, padding=True, truncation=True, max_length=32, return_tensors="pt").to(device)
            out = encoder(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
            emb = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
            protos[h] = F.normalize(emb.float(), p=2, dim=-1).cpu()
    return protos


def is_kept_spm_piece(piece):
    """Keep all Latin, Devanagari, digits, currency, punctuation, and metaspace pieces;
    prune unused CJK/Arabic/Cyrillic/Thai/etc. scripts to shrink ONNX to ~40 MB losslessly."""
    if not piece:
        return False
    for ch in piece:
        cp = ord(ch)
        if ch == "\u2581":  # SentencePiece metaspace ▁
            continue
        if cp < 0x0250:  # Basic Latin + Latin-1 + Latin Extended-A/B
            continue
        if 0x0900 <= cp <= 0x097F:  # Devanagari (Hindi)
            continue
        if 0x2000 <= cp <= 0x20CF:  # General punctuation & currency symbols (₹, –, —, ', ")
            continue
        return False
    return True


def spm_viterbi_encode(text, piece_to_id_score, unk_id, bos_id, eos_id, maxlen):
    """Pure-Python SentencePiece Unigram Viterbi encoder (identical logic deployed in agent.py)."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return [bos_id, eos_id]
    s = "\u2581" + text.replace(" ", "\u2581")
    n = len(s)
    best_score = [-1e18] * (n + 1)
    best_prev = [0] * (n + 1)
    best_id = [unk_id] * (n + 1)
    best_score[0] = 0.0
    max_piece_len = 24
    for i in range(n):
        sc_i = best_score[i]
        if sc_i <= -1e17:
            continue
        matched = False
        lim = min(n, i + max_piece_len)
        for j in range(i + 1, lim + 1):
            sub = s[i:j]
            ent = piece_to_id_score.get(sub)
            if ent is not None:
                matched = True
                cand = sc_i + ent[1]
                if cand > best_score[j]:
                    best_score[j] = cand
                    best_prev[j] = i
                    best_id[j] = ent[0]
        if not matched:
            cand = sc_i - 100.0
            if cand > best_score[i + 1]:
                best_score[i + 1] = cand
                best_prev[i + 1] = i
                best_id[i + 1] = unk_id
    ids = []
    pos = n
    while pos > 0:
        ids.append(best_id[pos])
        pos = best_prev[pos]
    ids.reverse()
    # Collapse consecutive UNKs just like SentencePiece
    out = [bos_id]
    for tid in ids:
        if tid == unk_id and out and out[-1] == unk_id:
            continue
        out.append(tid)
    return out[:maxlen - 1] + [eos_id]


def prune_vocab_and_export_spm(model, tok, out_dir):
    """Prune XLM-R SentencePiece embedding table to Latin+Devanagari pieces, export spm_vocab.json,
    and verify parity against HuggingFace tokenizer."""
    import sentencepiece as spm_lib
    from transformers import AutoTokenizer

    tok_slow = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
    spm_path = Path(tok_slow.vocab_file)
    sp = spm_lib.SentencePieceProcessor()
    sp.load(str(spm_path))

    # Build mapping from HF token ID -> (piece, score)
    hf_vocab_size = model.encoder.embeddings.word_embeddings.num_embeddings
    kept_old_ids = [0, 1, 2, 3]  # <s>, <pad>, </s>, <unk>
    kept_pieces = ["<s>", "<pad>", "</s>", "<unk>"]
    kept_scores = [0.0, 0.0, 0.0, 0.0]

    for sp_id in range(3, sp.get_piece_size()):
        piece = sp.id_to_piece(sp_id)
        hf_id = tok_slow.convert_tokens_to_ids(piece)
        if hf_id is None or hf_id in (0, 1, 2, 3) or hf_id >= hf_vocab_size:
            continue
        if is_kept_spm_piece(piece):
            kept_old_ids.append(hf_id)
            kept_pieces.append(piece)
            kept_scores.append(float(sp.get_score(sp_id)))

    # Slice word_embeddings in-place
    old_emb = model.encoder.embeddings.word_embeddings
    idx_tensor = torch.tensor(kept_old_ids, dtype=torch.long)
    new_emb = nn.Embedding(len(kept_old_ids), old_emb.embedding_dim, padding_idx=1)
    with torch.no_grad():
        new_emb.weight.copy_(old_emb.weight[idx_tensor])
    model.encoder.embeddings.word_embeddings = new_emb
    model.encoder.config.vocab_size = len(kept_old_ids)

    old_to_new = {old: new for new, old in enumerate(kept_old_ids)}
    piece_map = {p: (i, sc) for i, (p, sc) in enumerate(zip(kept_pieces, kept_scores)) if i >= 4}

    spm_meta = {
        "type": "spm_unigram",
        "bos_id": 0,
        "pad_id": 1,
        "eos_id": 2,
        "unk_id": 3,
        "prefix": E5_PREFIX,
        "pieces": kept_pieces,
        "scores": [round(s, 5) for s in kept_scores],
    }
    with open(out_dir / "spm_vocab.json", "w", encoding="utf-8") as fh:
        json.dump(spm_meta, fh, ensure_ascii=False, separators=(",", ":"))

    # Parity check on diverse English, Hinglish, Devanagari, currency & punctuation sentences
    test_texts = [
        "I want black running shoes from Strydo size nine under four thousand please",
        "mujhe kaala Urbanyx jacket saadhe teen hazaar tak, M size chahiye",
        "मुझे काला Strydo jacket size M चाहिए",
        "crimson Kesar Loom traditional tunic medium",
        "white running shoes instead of black, size 9, ₹1,500",
        "noir Strydo pullover large, not the green one",
        "indigo Northweft denim trousers 34-inch waist",
    ]
    exact = 0
    for txt in test_texts:
        hf_ids = tok(E5_PREFIX + txt, truncation=True, max_length=MAXLEN)["input_ids"]
        hf_mapped = [old_to_new.get(i, 3) for i in hf_ids]
        py_ids = spm_viterbi_encode(E5_PREFIX + txt, piece_map, 3, 0, 2, MAXLEN)
        if hf_mapped == py_ids:
            exact += 1
        else:
            print(f"  [parity diff] {txt!r}\n    hf={hf_mapped}\n    py={py_ids}", flush=True)
    print(f"[prune] Vocab pruned {hf_vocab_size} -> {len(kept_old_ids)} tokens | Viterbi parity {exact}/{len(test_texts)}", flush=True)
    return piece_map


def train_hazard_model(out_dir, device):
    """Phase 5: Reproducibly train 5-seed EV commit MLP ensemble on current agent.py parser."""
    import agent as ag
    from sklearn.isotonic import IsotonicRegression

    class _NoTools:
        def search(self, *a, **k):
            raise RuntimeError("replay does not call tools")

    def replay_synth(n, seed):
        g = Gen("train", seed)
        reqs = []
        while len(reqs) < n:
            q = g.request()
            if q:
                reqs.append(q)
        ag.Agent.USE_MODEL = False
        ag.Agent.POLICY = "rules"
        a = ag.Agent(_NoTools())
        scache = {}
        X, y, r, grp = [], [], [], []
        for gi, req in enumerate(reqs):
            a.start(req.get("id", ""))
            nw = len(req["words"])
            for t, w in enumerate(req["words"], 1):
                a.words.append(w)
                st = a.parser.parse(a.words)
                slots = st["slots"]
                if a._eligible(st, slots):
                    f = a._relax(a._search_filters(slots))
                    key = tuple(sorted(f.items()))
                    if key not in scache:
                        h = search("", f, k=1)
                        scache[key] = h[0]["product_id"] if h else None
                    X.append(ag.ev_features(a, st, slots, t))
                    y.append(float(scache[key] != req["target"]))
                    r.append((nw - t) / nw)
                    grp.append(gi)
        return np.array(X, np.float32), np.array(y, np.float32), np.array(r, np.float32), np.array(grp)

    t0 = time.time()
    Xtr, ytr, rtr, gtr = replay_synth(20000, 11)
    Xca, yca, _, _ = replay_synth(6000, 12)
    Xte, yte, rte, _ = replay_synth(4000, 13)
    print(f"[hazard] Replayed 20k/6k/4k in {time.time()-t0:.1f}s: train elig={len(ytr)} (pos={ytr.mean():.3f})", flush=True)

    mean = Xtr.mean(0)
    std = Xtr.std(0) + 1e-6
    std[std < 1e-3] = 1.0

    def to_t(a):
        return torch.tensor(a, device=device)

    def nz(X):
        return to_t((X - mean) / std)

    rng = np.random.default_rng(0)
    n_req = int(gtr.max()) + 1
    hold = np.isin(gtr, rng.choice(n_req, size=n_req // 10, replace=False))
    train = (nz(Xtr[~hold]), to_t(ytr[~hold]), to_t(rtr[~hold]))
    val = (nz(Xtr[hold]), to_t(ytr[hold]), to_t(rtr[hold]))

    class Net(nn.Module):
        def __init__(self, d, h=32):
            super().__init__()
            self.l1 = nn.Linear(d, h)
            self.p = nn.Linear(h, 1)
            self.r = nn.Linear(h, 1)

        def forward(self, x):
            z = torch.relu(self.l1(x))
            return self.p(z).squeeze(-1), self.r(z).squeeze(-1)

    nets = []
    bce = nn.BCEWithLogitsLoss()
    for seed in range(5):
        torch.manual_seed(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        net = Net(Xtr.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        best, best_state, bad = float("inf"), None, 0
        xt, yt, rt = train
        xv, yv, rv = val
        for ep in range(400):
            net.train()
            perm = torch.randperm(len(xt), generator=gen).to(device)
            for i in range(0, len(perm), 2048):
                b = perm[i:i + 2048]
                lp, lr_ = net(xt[b])
                loss = bce(lp, yt[b]) + bce(lr_, rt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                lp, _ = net(xv)
                vl = bce(lp, yv).item()
            if vl < best - 1e-5:
                best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 30:
                    break
        net.load_state_dict(best_state)
        nets.append(net)
        print(f"  [hazard] seed {seed}: best val p-loss {best:.4f}", flush=True)

    def predict(X):
        with torch.no_grad():
            x = nz(X)
            ps = torch.stack([torch.sigmoid(net(x)[0]) for net in nets], dim=0)
            rs = torch.stack([torch.sigmoid(net(x)[1]) for net in nets], dim=0)
        return ps.mean(0).cpu().numpy(), rs.mean(0).cpu().numpy(), ps.std(0).cpu().numpy()

    p_ca, _, _ = predict(Xca)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_ca, yca)
    xs, ys = iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()
    kx, ky = [xs[0]], [ys[0]]
    for i in range(1, len(xs) - 1):
        if not (ys[i] == ys[i - 1] == ys[i + 1]):
            kx.append(xs[i])
            ky.append(ys[i])
    kx.append(xs[-1])
    ky.append(ys[-1])

    p_te, r_te, sd_te = predict(Xte)
    p_te_cal = np.interp(p_te, kx, ky)
    brier = float(np.mean((p_te_cal - yte) ** 2))
    r_mae = float(np.mean(np.abs(r_te - rte)))
    print(f"[hazard] Test Brier={brier:.4f}, r MAE={r_mae:.4f}, mean ens std={sd_te.mean():.4f}", flush=True)

    exported = []
    for net in nets:
        sd = {k: v.cpu().numpy().astype(float) for k, v in net.state_dict().items()}
        exported.append({
            "W1": sd["l1.weight"].tolist(), "b1": sd["l1.bias"].tolist(),
            "wp": sd["p.weight"][0].tolist(), "bp": float(sd["p.bias"][0]),
            "wr": sd["r.weight"][0].tolist(), "br": float(sd["r.bias"][0]),
        })
    hz_out = {
        "features": ag.EV_FEATURES,
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "nets": exported,
        "iso_x": kx,
        "iso_y": ky,
        "trained_on": "SageMaker ml.g5.xlarge (train/sagemaker/train_e5_distill.py): 5-net ensemble on "
                      "20,000 synthetic replays (seed 11) with final parser; isotonic calibration on 6,000 (seed 12)",
    }
    with open(out_dir / "hazard.json", "w", encoding="utf-8") as fh:
        json.dump(hz_out, fh)
    return {"brier": brier, "r_mae": r_mae, "n_train_elig": int(len(ytr))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    ap.add_argument("--n-base", type=int, default=26000)
    ap.add_argument("--n-aug", type=int, default=14000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--teacher-samples", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[start] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    labels = label_space()
    idx_map = {h: {v: i for i, v in enumerate(labels[h])} for h in HEADS}

    # Phase 1: Corpus generation
    t0 = time.time()
    train_reqs = build_corpus(args.n_base, args.n_aug, seed=101, labels_dict=labels)
    val_reqs = build_corpus(2000, 1500, seed=202, labels_dict=labels)
    print(f"[phase1] Built {len(train_reqs)} train + {len(val_reqs)} val requests in {time.time()-t0:.1f}s", flush=True)

    # Phase 2: Qwen3-4B SFT teacher distillation on hard augmented examples
    aug_only = train_reqs[args.n_base:]
    teacher_rows = run_qwen_teacher_distillation(aug_only, labels, max_samples=args.teacher_samples)

    # Flatten prefixes for training (subsample very early prefixes slightly to keep training fast & focused)
    rng = random.Random(args.seed)
    def flatten(reqs, is_train=True):
        texts, ys = [], []
        for r in reqs:
            L = len(r["words"])
            # Always keep final prefix + ~60% of intermediate prefixes for rich streaming coverage
            for t in range(L):
                if is_train and t < L - 1 and rng.random() > 0.65:
                    continue
                lab = r["labels"][t]
                texts.append(E5_PREFIX + " ".join(r["words"][:t + 1]))
                ys.append([idx_map[h][lab[h] if lab[h] is not None else "<none>"] for h in HEADS]
                          + [r["changes_later"][t], r["is_closing"][t]])
        return texts, ys

    tr_texts, tr_y = flatten(train_reqs, is_train=True)
    # Up-weight Qwen3-4B teacher-verified hard examples (x3)
    for txt, slot_vals, chg, cls_f in teacher_rows:
        row_y = [idx_map[h][v if v is not None else "<none>"] for h, v in zip(HEADS, slot_vals)] + [chg, cls_f]
        for _ in range(3):
            tr_texts.append(E5_PREFIX + txt)
            tr_y.append(row_y)
    va_texts, va_y = flatten(val_reqs, is_train=False)
    print(f"[phase3] Prefixes: train={len(tr_texts)} (incl. {len(teacher_rows)*3} teacher), val={len(va_texts)}", flush=True)

    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    enc_model = AutoModel.from_pretrained(BASE_MODEL)
    protos = build_prototypes(enc_model.to(device), tok, labels, device)
    model = AttentionPoolSlotModel(enc_model, labels, proto_weights=protos).to(device)

    t_tok = time.time()
    tr_enc = tok(tr_texts, padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt")
    va_enc = tok(va_texts, padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt")
    tr_yt = torch.tensor(tr_y, dtype=torch.long)
    va_yt = torch.tensor(va_y, dtype=torch.long)
    print(f"[phase3] Tokenized in {time.time()-t_tok:.1f}s", flush=True)

    # Differential learning rate: preserve E5 pretrained semantics (2.5e-5), train heads faster (3e-4)
    enc_params = list(model.encoder.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": 2.5e-5, "weight_decay": 0.01},
        {"params": head_params, "lr": 3e-4, "weight_decay": 0.01},
    ])
    total_steps = args.epochs * (len(tr_texts) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[2.5e-5, 3e-4], total_steps=max(1, total_steps), pct_start=0.08
    )
    ce = nn.CrossEntropyLoss(label_smoothing=0.02)
    bce = nn.BCEWithLogitsLoss()

    def split_logits(z):
        parts, o = [], 0
        for s in model.sizes:
            parts.append(z[:, o:o + s])
            o += s
        parts.append(z[:, o])      # change
        parts.append(z[:, o + 1])  # closer
        return parts

    def eval_val():
        model.eval()
        corr = torch.zeros(len(HEADS) + 2)
        n = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(va_texts), 512):
                ids = va_enc["input_ids"][i:i + 512].to(device)
                am = va_enc["attention_mask"][i:i + 512].to(device)
                yb = va_yt[i:i + 512].to(device)
                parts = split_logits(model(ids, am).float())
                for h in range(len(HEADS)):
                    corr[h] += (parts[h].argmax(-1) == yb[:, h]).sum().item()
                corr[4] += ((parts[4] > 0).long() == yb[:, 4]).sum().item()
                corr[5] += ((parts[5] > 0).long() == yb[:, 5]).sum().item()
                n += len(yb)
        model.train()
        names = list(HEADS) + ["change", "closer"]
        return {k: round((corr[i] / n).item(), 4) for i, k in enumerate(names)}

    gen_t = torch.Generator().manual_seed(args.seed)
    val_hist = []
    for ep in range(args.epochs):
        te = time.time()
        model.train()
        perm = torch.randperm(len(tr_texts), generator=gen_t)
        tot_loss = 0.0
        nb = 0
        for i in range(0, len(perm) - args.bs + 1, args.bs):
            b = perm[i:i + args.bs]
            ids = tr_enc["input_ids"][b].to(device, non_blocking=True)
            am = tr_enc["attention_mask"][b].to(device, non_blocking=True)
            yb = tr_yt[b].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                parts = split_logits(model(ids, am).float())
                loss = (
                    sum(ce(parts[h], yb[:, h]) for h in range(len(HEADS)))
                    + 0.7 * bce(parts[4], yb[:, 4].float())
                    + 0.5 * bce(parts[5], yb[:, 5].float())
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += loss.item()
            nb += 1
        va_m = eval_val()
        val_hist.append(va_m)
        print(f"[phase3] epoch {ep + 1}/{args.epochs} ({time.time()-te:.0f}s) loss={tot_loss/nb:.4f} val={va_m}", flush=True)

    # Zero-shot & adversarial sanity probes BEFORE export
    probes = [
        ("crimson Kesar Loom traditional tunic medium", {"category": "kurtas", "colour": "red", "brand": "Kesar Loom", "size": "M"}),
        ("noir Strydo pullover large", {"category": "hoodies", "colour": "black", "brand": "Strydo", "size": "L"}),
        ("scarlet cotton crewneck tee XL", {"category": "t-shirts", "colour": "red", "size": "XL"}),
        ("indigo Northweft denim trousers waist 32", {"category": "jeans", "colour": "blue", "brand": "Northweft", "size": "32"}),
        ("white Strydo running shoes instead of black, size 9", {"category": "running shoes", "colour": "white", "brand": "Strydo", "size": "9"}),
        ("मुझे काला Strydo jacket size M चाहिए", {"category": "jackets", "colour": "black", "brand": "Strydo", "size": "M"}),
    ]
    model.eval()
    probe_report = []
    with torch.no_grad():
        for txt, want in probes:
            enc = tok([E5_PREFIX + txt], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(device)
            parts = split_logits(model(enc["input_ids"], enc["attention_mask"]).float())
            got = {}
            for h_idx, h in enumerate(HEADS):
                pr = torch.softmax(parts[h_idx][0], dim=-1)
                j = int(pr.argmax())
                v = labels[h][j]
                got[h] = (None if v == "<none>" else v, round(float(pr[j]), 3))
            ok = all(got[k][0] == v for k, v in want.items())
            print(f"  [probe {'OK' if ok else 'MISS'}] {txt} -> {got}", flush=True)
            probe_report.append({"text": txt, "ok": ok, "got": got, "want": want})

    # Phase 4: Lossless vocab pruning + ONNX INT8 export
    model.eval().float().cpu()
    piece_map = prune_vocab_and_export_spm(model, tok, out_dir)
    dummy_ids = torch.tensor([spm_viterbi_encode(E5_PREFIX + "black running shoes size nine", piece_map, 3, 0, 2, MAXLEN)], dtype=torch.long)
    dummy_am = torch.ones_like(dummy_ids)
    onnx_fp32 = out_dir / "slot_model.onnx"
    onnx_int8 = out_dir / "slot_model.int8.onnx"
    torch.onnx.export(
        model, (dummy_ids, dummy_am), str(onnx_fp32),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "logits": {0: "b"}},
        opset_version=17, dynamo=False,
    )
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)
    onnx_fp32.unlink()
    size_mb = onnx_int8.stat().st_size / (1024 * 1024)
    print(f"[phase4] Exported {onnx_int8.name} ({size_mb:.1f} MB)", flush=True)

    # Verify ONNX Runtime CPU inference + latency
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_int8), opts, providers=["CPUExecutionProvider"])
    t_lat = time.perf_counter()
    for _ in range(30):
        x_np = dummy_ids.numpy()
        sess.run(None, {"input_ids": x_np, "attention_mask": np.ones_like(x_np)})
    ms_cpu = (time.perf_counter() - t_lat) * 1000.0 / 30.0
    print(f"[phase4] ONNX INT8 CPU latency (1 thread): {ms_cpu:.2f} ms/call", flush=True)

    with open(out_dir / "labels.json", "w", encoding="utf-8") as fh:
        json.dump({
            "heads": list(HEADS),
            "extra_heads": ["change", "closer"],
            "labels": labels,
            "sizes": model.sizes,
            "maxlen": MAXLEN,
            "base": BASE_MODEL,
            "tokenizer": "spm_unigram",
            "prefix": E5_PREFIX,
            "lowercase": False,
        }, fh, indent=1)

    # Phase 5: Reproducible calibrated EV hazard ensemble
    hz_stats = train_hazard_model(out_dir, device)

    report = {
        "base_model": BASE_MODEL,
        "teacher_adapter": "Dash10107/agentx-qwen4b-ddp",
        "teacher_verified_examples": len(teacher_rows),
        "val_history": val_hist,
        "probes": probe_report,
        "onnx_int8_mb": round(size_mb, 2),
        "onnx_cpu_ms": round(ms_cpu, 2),
        "hazard": hz_stats,
    }
    with open(out_dir / "training_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("[done] All artifacts written to", out_dir, flush=True)


if __name__ == "__main__":
    main()
