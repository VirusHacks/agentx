"""Synthetic request generator (OFFLINE) for training and for a held-out stress set.

    python train/gen_synthetic.py --split train  --n 30000 --out train/data/train.jsonl
    python train/gen_synthetic.py --split stress --n 300   --out train/data/stress.jsonl

Requests are built from catalogue attribute combinations (never from dev.jsonl) with a
grammar of openers, slot phrases in random order, an optional twist (an immediate or
trailing correction, or a late constraint), and an optional closing phrase. Each record has
the evaluate.py fields (text, words, filters, target, earliest, tags) plus per-word gold
slot values ("labels") and a per-word "changes later" flag for training.

The vocabulary is split. TRAIN forms feed the model; STRESS forms (other synonyms, typos,
cues, closers, number formats) never appear in training, so the stress set measures
generalisation to new wording. The target is the cheapest catalogue product matching the
gold filters, found with search.search, exactly as the dev data defines it.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from search import load_catalogue, search  # noqa: E402

# ------------------------------------------------------------------ vocab: (train, stress)
CAT_FORMS = {
    "running shoes": (["running shoes", "runners", "jogging shoes", "running sneakers", "sports shoes"],
                      ["running shoe", "jogging sneakers", "sport shoes", "runnning shoes", "trainers"]),
    "sneakers": (["sneakers", "casual sneakers", "casual shoes"],
                 ["sneaker", "canvas shoes", "sneekers", "casual shoe", "kicks"]),
    "sandals": (["sandals", "slides", "floaters", "flip flops"],
                ["sliders", "chappals", "sandal", "flip-flops", "slippers", "sandles"]),
    "t-shirts": (["t-shirt", "tee", "tshirt", "t shirt"],
                 ["tees", "t-shirts", "tee shirt", "polo tshirt", "tshirts"]),
    "shirts": (["shirt", "casual shirt"],
               ["formal shirt", "shirts", "button down shirt", "shrt"]),
    "jeans": (["jeans", "denims", "pair of jeans"],
              ["denim", "jean", "jeens", "denim jeans"]),
    "dresses": (["dress", "frock"], ["dresses", "gown", "one piece", "dres"]),
    "kurtas": (["kurta"], ["kurti", "kurtas", "kurtha"]),
    "hoodies": (["hoodie", "hooded sweatshirt"], ["hoody", "sweatshirt", "hoodies", "hodie"]),
    "jackets": (["jacket"], ["windcheater", "jackets", "bomber jacket", "jaket"]),
    "track pants": (["track pants", "trackpants", "joggers"],
                    ["sweatpants", "lowers", "track pant", "jogger pants", "trackpant"]),
    "backpacks": (["backpack", "rucksack", "bag pack"],
                  ["school bag", "back pack", "laptop backpack", "bagpack", "bakpack"]),
    "caps": (["cap"], ["baseball cap", "caps", "hat", "kap"]),
    "headphones": (["headphones", "headset"], ["earphones", "headphone", "head phones", "hedphones"]),
    "watches": (["watch", "wrist watch", "wristwatch"], ["watches", "smartwatch", "wach", "ghadi"]),
    "wallets": (["wallet"], ["purse", "wallets", "card holder", "walet"]),
}
COLOUR_FORMS = {
    "black": (["black", "kaala"], ["blak", "kala", "jet black", "kaali"]),
    "white": (["white", "safed"], ["whte", "off white", "safaid"]),
    "red": (["red", "laal"], ["lal", "crimson", "redd"]),
    "blue": (["blue", "neela"], ["sky blue", "nila", "blu", "light blue"]),
    "navy": (["navy", "navy blue"], ["dark blue", "navvy", "navy-blue"]),
    "green": (["green", "hara"], ["bottle green", "grean", "hari"]),
    "olive": (["olive", "olive green"], ["army green", "olivee"]),
    "grey": (["grey", "gray"], ["charcoal", "greyy", "ash grey", "saleti"]),
    "beige": (["beige", "cream"], ["biege", "khaki", "off-white cream"]),
    "brown": (["brown", "bhura"], ["chocolate", "browm", "dark brown"]),
    "maroon": (["maroon", "wine"], ["burgundy", "marron", "mehroon"]),
    "yellow": (["yellow", "peela"], ["mustard", "yelow"]),
    "pink": (["pink", "gulabi"], ["baby pink", "pinkk"]),
    "gold": (["gold", "golden"], ["sunehra", "goldan"]),
    "silver": (["silver"], ["silvar", "chrome", "chandi"]),
    "tan": (["tan"], ["camel", "taan"]),
}
LETTER_SIZE = {
    "XS": (["XS", "extra small"], ["xsmall", "x-small", "extra-small"]),
    "S": (["S", "small"], ["sm", "smal"]),
    "M": (["M", "medium"], ["med", "medum"]),
    "L": (["L", "large"], ["lrg", "larg"]),
    "XL": (["XL", "extra large"], ["x-large", "xlarge", "extra-large"]),
    "XXL": (["XXL", "2XL", "double XL"], ["xx-large", "double extra large", "xxl"]),
}
NUM_WORDS = {6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven",
             28: "twenty eight", 30: "thirty", 32: "thirty two", 34: "thirty four", 36: "thirty six"}
HINDI_NUM = {6: "chhe", 7: "saat", 8: "aath", 9: "nau", 10: "das", 11: "gyarah"}

OPENERS = (
    ["", "", "hi, I want", "I need", "show me", "get me", "looking for", "can you find me",
     "do you have", "I'd like", "I'm looking for", "hey, do you have any", "want", "need a",
     "please show me", "searching for"],
    ["yo, got any", "could you show me", "I wanna buy", "help me find", "any", "do you sell",
     "hello! I am searching for", "kindly show", "I'm hunting for", "suggest me", "is there a",
     "I would love a"],
)
HI_OPENERS = (["mujhe", "mere liye", "kya aapke paas", "bhaiya, dikhao", "ek"],
              ["humko", "zara dikhana", "mujhko", "bhai, ek", "kuch"])
CLOSERS = (
    ["for my brother", "for my dad", "as a gift", "need it this week", "nothing too flashy",
     "if you have it", "thanks", "thank you", "please", "for office", "for a wedding",
     "for the gym", "for my mom", "for college"],
    ["for my sister", "for a party", "for daily use", "thanks a lot", "if available",
     "for my wife", "asap", "pls", "for the trip", "need it by friday", "for my son"],
)
HI_CLOSERS = (["chahiye", "chahiye please", "milega?", "dikhao na", "hai kya?"],
              ["mil jayega?", "chahiye bhai", "dikha do", "hai kya bhaiya?"])
CORR_CUES = (
    ["no wait,", "oops,", "sorry,", "actually,", "I mean", "sorry, I meant", "make that",
     "no, change that to", "or rather", "wait, I meant", "no no,", "actually, make it"],
    ["hold on,", "scratch that,", "correction,", "my bad,", "no sorry,", "rather,",
     "oh wait,", "no, make it", "actually no,", "instead"],
)
HI_CORR = (["nahi,", "matlab"], ["nahi nahi,", "matlab ki"])
LATE_CUES = (
    ["also,", "oh, and", "and make sure it's", "one more thing,", "oh and it has to be",
     "and", "aur haan,", "ek aur baat,"],
    ["btw,", "plus,", "and preferably", "oh also", "and it should be", "by the way,",
     "aur", "and also"],
)
FILLERS = (["um", "uh", "hmm,", "like"], ["umm", "er,", "you know,", "basically"])
PRICE_PRE = (
    ["under", "below", "within", "max", "budget", "up to", "less than", "not more than",
     "for under"],
    ["at most", "no more than", "upto", "below", "cheaper than", "max budget", "under"],
)
HI_PRICE_POST = (["tak", "se kam", "ke andar"], ["tak", "se neeche", "ke andar"])
BRAND_TPL = (["{b}", "by {b}", "from {b}", "{b} brand", "only {b}"],
             ["made by {b}", "of {b}", "{b} company", "{b} make", "{b}'s"])
HI_BRAND_TPL = (["{b} ka", "{b} wala"], ["{b} wali", "{b} company ka"])
COLOUR_TPL = (["{c}", "in {c}", "{c}", "{c}"], ["{c} colour", "in {c} color", "{c} coloured", "{c} shade"])
HI_COLOUR_TPL = (["{c}"], ["{c} rang ka", "{c} rang"])


def typo(w, rng):
    if len(w) < 5 or not w.isalpha():
        return w
    i = rng.randrange(1, len(w) - 1)
    op = rng.random()
    if op < 0.33:
        return w[:i] + w[i + 1:]
    if op < 0.66:
        return w[:i] + w[i] + w[i:]
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]


def num_to_words(n):
    ones = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    def two(x):
        if x < 20:
            return ones[x]
        return tens[x // 10] + ("" if x % 10 == 0 else " " + ones[x % 10])
    if n % 1000 == 0:
        return two(n // 1000) + " thousand"
    if n % 100 == 0 and n < 10000:
        h = n // 100
        if h < 10:
            return ones[h] + " hundred"
        return two(h) + " hundred" if random.random() < 0.6 else \
            two(n // 1000) + " thousand " + ones[(n % 1000) // 100] + " hundred"
    return str(n)


HINDI_PRICE = {500: "paanch sau", 700: "saat sau", 800: "aath sau", 1000: "ek hazaar",
               1100: "gyarah sau", 1200: "barah sau", 1500: "pandrah sau", 1700: "satrah sau",
               2000: "do hazaar", 2500: "dhai hazaar", 3000: "teen hazaar", 3500: "saadhe teen hazaar",
               4000: "chaar hazaar", 4500: "saadhe chaar hazaar", 5000: "paanch hazaar",
               6000: "chhe hazaar", 1600: "solah sau"}


def price_text(p, rng, split, hindi):
    s = 0 if split == "train" else 1
    opts = [str(p), f"{p:,}", f"rs {p}", f"Rs. {p}", f"₹{p}", f"₹{p:,}", f"{p} rupees"]
    if p % 100 == 0:
        opts += [f"{p / 1000:g}k"] * 2 + [num_to_words(p)] * 3
    if s:
        opts += [f"{p}/-", f"INR {p}", f"rs.{p}", f"{p / 1000:g} k" if p % 100 == 0 else str(p),
                 f"{p // 1000} thousand" if p % 1000 == 0 else str(p)]
    if hindi and p in HINDI_PRICE:
        opts += [HINDI_PRICE[p]] * 4
    return rng.choice(opts)


class Gen:
    def __init__(self, split, seed):
        self.split = split
        self.s = 0 if split == "train" else 1
        self.rng = random.Random(seed)
        self.cat = load_catalogue()
        self.combos = sorted({(p["category"], p["colour"], p["size"], p["brand"]) for p in self.cat})
        self.sizes = {}
        for c, _, s, _ in self.combos:
            self.sizes.setdefault(c, set()).add(s)

    def pick(self, pair):
        """train forms only for train; stress mixes in held-out forms (60%)."""
        train, stress = pair
        if self.s == 0 or self.rng.random() < 0.4:
            return self.rng.choice(train)
        return self.rng.choice(stress)

    # ---------------------------------------------------------- slot phrases
    def cat_phrase(self, c, hindi):
        w = self.pick(CAT_FORMS[c])
        if self.rng.random() < (0.03 if self.s == 0 else 0.08):
            w = " ".join(typo(x, self.rng) for x in w.split())
        return w

    def colour_phrase(self, col, hindi):
        w = self.pick(COLOUR_FORMS[col])
        if self.rng.random() < (0.03 if self.s == 0 else 0.06):
            w = typo(w, self.rng)
        tpl = self.pick(HI_COLOUR_TPL if hindi and self.rng.random() < 0.3 else COLOUR_TPL)
        return tpl.format(c=w)

    def brand_phrase(self, b, hindi):
        name = b
        r = self.rng.random()
        if r < 0.15:
            name = b.lower()
        elif r < (0.2 if self.s == 0 else 0.3):
            name = typo(b, self.rng)
        tpl = self.pick(HI_BRAND_TPL if hindi and self.rng.random() < 0.4 else BRAND_TPL)
        return tpl.format(b=name)

    def size_phrase(self, c, s, hindi):
        rng = self.rng
        if s in LETTER_SIZE:
            w = self.pick(LETTER_SIZE[s])
            tpl = rng.choice(["{s}", "size {s}", "{s} size", "{s}"] +
                             (["in {s}", "{s} sized", "size: {s}"] if self.s else []))
            if w.lower() in ("small", "medium", "large", "extra large", "extra small", "sm", "med",
                             "lrg", "smal", "larg", "medum") and tpl == "{s}" and rng.random() < 0.3:
                tpl = "size {s}"
            if len(w) == 1 and tpl == "{s}":
                tpl = "size {s}"
            return tpl.format(s=w)
        n = int(s)
        if c == "jeans":
            w = str(n) if rng.random() < 0.8 else NUM_WORDS[n]
            return rng.choice(["waist {s}", "{s} waist", "size {s}"] +
                              (["{s} inch waist", "waist size {s}"] if self.s else [])).format(s=w)
        w = str(n) if rng.random() < 0.6 else NUM_WORDS[n]
        opts = ["size {s}", "UK {s}", "size {s} UK", "{s} UK"]
        if self.s:
            opts += ["uk{s}", "size-{s}", "UK size {s}", "size no {s}"]
        if hindi and n in HINDI_NUM and rng.random() < 0.5:
            return f"{HINDI_NUM[n]} number"
        tpl = rng.choice(opts)
        if "uk{s}" == tpl or "size-{s}" == tpl:
            w = str(n)
        return tpl.format(s=w)

    def price_phrase(self, p, hindi):
        if hindi and self.rng.random() < 0.5:
            return f"{price_text(p, self.rng, self.split, True)} {self.pick(HI_PRICE_POST)}"
        return f"{self.pick(PRICE_PRE)} {price_text(p, self.rng, self.split, False)}"

    # ---------------------------------------------------------- one request
    def request(self):
        rng = self.rng
        c, col, s, b = rng.choice(self.combos)
        gold = {"category": c, "colour": col, "size": s or None, "brand": b, "max_price": None}
        if rng.random() < 0.12:
            gold["brand"] = None
        f = {k: v for k, v in gold.items() if v is not None}
        hits = search("", f, k=1)
        tp = hits[0]["price"]
        if rng.random() < 0.78:
            nice = [x for x in (400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1500, 1600, 1700,
                                2000, 2300, 2500, 2600, 3000, 3500, 3700, 4000, 4500, 5000, 5500,
                                6000, 6500, 7000, 7500, 8000, 9000) if x >= tp]
            if nice:
                gold["max_price"] = rng.choice(nice[:4])
        hindi = rng.random() < 0.12
        tags = ["code_mixed"] if hindi else []
        twist = rng.random()
        twist = "correction" if twist < 0.18 else "late_constraint" if twist < 0.35 else None

        # segments: (text, {slot: value} it sets)
        slots = [k for k in ("colour", "brand", "size", "max_price") if gold[k] is not None]
        late_slot = None
        if twist == "late_constraint":
            cands = [k for k in slots]
            late_slot = rng.choice(cands) if cands else None
            if late_slot is None:
                twist = None
        segs = []
        body = [k for k in slots if k != late_slot]
        rng.shuffle(body)
        # category usually after colour/brand adjectives
        cpos = rng.randint(0, len(body))
        body.insert(cpos, "category")

        def phrase(k, v):
            if k == "category":
                return self.cat_phrase(v, hindi)
            if k == "colour":
                return self.colour_phrase(v, hindi)
            if k == "brand":
                return self.brand_phrase(v, hindi)
            if k == "size":
                return self.size_phrase(c, v, hindi)
            return self.price_phrase(v, hindi)

        def wrong_value(k):
            if k == "colour":
                opts = sorted({x[1] for x in self.combos if x[0] == c} - {col})
            elif k == "brand":
                opts = sorted({x[3] for x in self.combos if x[0] == c} - {b})
            elif k == "size":
                opts = sorted(self.sizes[c] - {s, ""})
            elif k == "category":
                opts = sorted({x[0] for x in self.combos if x[0] != c and
                               (s == "" or s in self.sizes[x[0]])})
            else:
                opts = []
            return rng.choice(opts) if opts else None

        corr_slot, corr_mode = None, None
        if twist == "correction":
            cs = [k for k in ("colour", "brand", "size", "category") if gold[k] is not None]
            corr_slot = rng.choice(cs + ["colour", "size"] if gold["size"] else cs + ["colour"])
            if gold.get(corr_slot) is None:
                corr_slot = "colour"
            corr_mode = "immediate" if rng.random() < 0.45 else "trailing"
            if corr_slot == "category":
                corr_mode = "trailing"
        old = wrong_value(corr_slot) if corr_slot else None
        if corr_slot and old is None:
            twist, corr_slot = None, None
        if twist:
            tags.append(twist)

        opener = self.pick(HI_OPENERS) if hindi else self.pick(OPENERS)
        if opener:
            segs.append((opener, {}))
        for k in body:
            v = gold[k]
            if k == corr_slot:
                segs.append((phrase(k, old), {k: old}))
                if corr_mode == "immediate":
                    cue = self.pick(HI_CORR) if hindi and rng.random() < 0.5 else self.pick(CORR_CUES)
                    segs.append((cue, {"_twist": 1}))
                    segs.append((phrase(k, v), {k: v}))
            else:
                segs.append((phrase(k, v), {k: v}))
            if rng.random() < 0.08:
                segs.append((self.pick(FILLERS), {}))
            if rng.random() < 0.3:
                segs[-1] = (segs[-1][0] + ",", segs[-1][1])
        if twist == "correction" and corr_mode == "trailing":
            sep = rng.choice([".", ",", ""])
            segs[-1] = (segs[-1][0].rstrip(",") + sep, segs[-1][1])
            cue = self.pick(HI_CORR) if hindi and rng.random() < 0.5 else self.pick(CORR_CUES)
            segs.append((cue, {"_twist": 1}))
            segs.append((phrase(corr_slot, gold[corr_slot]), {corr_slot: gold[corr_slot]}))
        if twist == "late_constraint":
            sep = rng.choice([".", ",", ""])
            segs[-1] = (segs[-1][0].rstrip(",") + sep, segs[-1][1])
            segs.append((self.pick(LATE_CUES), {"_twist": 1}))
            segs.append((phrase(late_slot, gold[late_slot]), {late_slot: gold[late_slot]}))
        if rng.random() < 0.55:
            cl = self.pick(HI_CLOSERS) if hindi and rng.random() < 0.6 else self.pick(CLOSERS)
            segs.append((cl, {}))
        elif hindi and rng.random() < 0.5:
            segs.append((self.pick(HI_CLOSERS), {}))

        # words + per-word labels
        words, labels, cur = [], [], {k: None for k in gold}
        for text, sets in segs:
            ws = text.split()
            for i, w in enumerate(ws):
                if i == len(ws) - 1:
                    for k, v in sets.items():
                        if not k.startswith("_"):
                            cur[k] = v
                words.append(w)
                labels.append(dict(cur))
        if not words:
            return None
        if labels[-1] != gold:
            raise AssertionError((labels[-1], gold, words))
        target = search("", f if gold["max_price"] is None else
                        {k: v for k, v in gold.items() if v is not None}, k=1)[0]["product_id"]
        # earliest: first t after which the prefix answer stays the target
        pids = []
        cache = {}
        for lab in labels:
            ff = {k: v for k, v in lab.items() if v is not None and k != "max_price"}
            if ff.get("size") and ff.get("category") and ff["size"] not in self.sizes.get(ff["category"], ()):
                ff.pop("size")
            key = tuple(sorted(ff.items()))
            if key not in cache:
                h = search("", ff, k=1)
                cache[key] = h[0]["product_id"] if h else None
            pids.append(cache[key])
        earliest = len(words)
        for t in range(len(words), 0, -1):
            if pids[t - 1] == target:
                earliest = t
            else:
                break
        changes = [int(any(p != target for p in pids[t:])) for t in range(1, len(words) + 1)]
        return {"text": " ".join(words), "words": words, "filters": gold, "target": target,
                "earliest": earliest, "tags": tags, "labels": labels, "changes_later": changes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "stress"], default="train")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else (1 if args.split == "train" else 7)
    g = Gen(args.split, seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        while n < args.n:
            r = g.request()
            if r is None:
                continue
            n += 1
            r["id"] = f"{args.split}-{n:05d}"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {n} requests to {args.out}")


if __name__ == "__main__":
    main()
