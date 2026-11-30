"""Anticipatory Commerce agent (Techfest IIT Bombay 2026-27, PS1).

Runs on the Python standard library alone (3.9+). Optional extra: if onnxruntime and numpy
are installed, a small learned slot reader in model/ helps with wording the rules do not know.
Without them the agent behaves identically on dev (it never needs the reader there).

Files read at run time (all relative to this file, all read once in __init__):
  catalogue.csv          vocabulary and structure only (see Catalogue); no product ids kept
  model/hazard.json      weights of the expected-value commit rule (plain JSON, pure Python)
  model/labels.json, model/vocab.txt, model/slot_model.int8.onnx   optional slot reader
Nothing else is opened: no request data, no dev.jsonl, no test data.

Design
------
* Parsing. Every word re-parses the whole prefix (a few dozen tokens, well under 1 ms):
  a longest-match lexicon tagger feeds a slot-filling state machine. For every slot the
  LAST mention wins. That single rule handles corrections ("black, no wait, white") and late
  constraints ("... oh, and in blue") without special cases; correction cues only matter for
  deciding whether it is safe to commit yet.
* Answers. The target is the cheapest catalogue product matching the filters, so a price cap
  can never change it (if anything passes the cap, the cheapest match does). max_price is read
  and reported but never sent to search, where a misread cap could only empty the result.
  Every product id the agent commits to or returns comes from tools.search(); one search per
  request, reused at finish() unless a slot changed after the commit.
* Committing. A wrong commit costs 1.0, a right answer earns 0.4 + 0.6 x earliness, so the
  agent commits only when the expected gain clearly beats the expected loss (see Hazard and
  Agent._should_commit). Hard guards come first: nothing is committed while a phrase is
  unfinished, a word is unknown, a reading relies on fuzzy matching, or a correction is
  still waiting for its new value.
"""
import collections
import csv
import json
import math
import os
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# Named constants
# --------------------------------------------------------------------------------------

SCORE_EARLY_WEIGHT = 0.6     # evaluate.py W_EARLY: points per unit of earliness
PRICE_MIN_VALUE = 100        # numbers this large are prices: no catalogue size reaches 100
PRICE_MIN_REPORT = 50        # a number after a price cue below this is not a price ("under 5")
SIZE_WORD_MAX = 20           # a size read as a number word below this cannot grow ("size eight")
FUZZY_MIN_LEN = 4            # shortest token fuzzy-matched to a category / size word
FUZZY_COLOUR_MIN_LEN = 3     # colour typos may be shorter ("blu"), only against catalogue colours
FUZZY_TWO_EDIT_LEN = 6       # words this long may be two edits away (with _shape_ok)
BRAND_FUZZY_MIN_LEN = 5      # shortest token fuzzy-matched to a brand
EDIT_FAR = 3                 # _edit_distance result for "far apart" (length gap > 2)
MODEL_FILL_MIN_P = 0.60      # the optional slot reader may fill an empty slot at this confidence
RELAX_ORDER = ("size", "brand", "colour", "category")   # least to most reliable slot
SLOTS = ("category", "colour", "size", "brand")          # slots that can change the answer

# --------------------------------------------------------------------------------------
# Lexicons (general knowledge + catalogue vocabulary; values are catalogue values)
# --------------------------------------------------------------------------------------

CATEGORY_SYNONYMS = {
    "running shoes": [
        "running shoes", "running shoe", "runners", "runner", "running sneakers", "running sneaker",
        "jogging shoes", "jogging shoe", "joggers shoes", "sports shoes", "sport shoes", "sports shoe",
        "training shoes", "trainers", "trainer", "running", "marathon shoes", "jogging sneakers",
        "track shoes", "gym shoes", "athletic shoes",
    ],
    "sneakers": [
        "sneakers", "sneaker", "casual sneakers", "casual sneaker", "casual shoes", "casual shoe",
        "canvas shoes", "lifestyle shoes", "street shoes", "kicks", "everyday shoes",
        # a casual qualifier turns "trainers" (running shoes on its own) into everyday sneakers
        "casual trainers", "casual trainer", "everyday trainers", "everyday trainer",
        "everyday sneakers", "lifestyle trainers", "lifestyle sneakers", "street sneakers",
        "fashion sneakers", "daily wear shoes", "daily wear sneakers",
    ],
    "sandals": [
        "sandals", "sandal", "slides", "slide", "sliders", "slider", "floaters", "floater",
        "flip flops", "flip flop", "flipflops", "flipflop", "chappals", "chappal", "slippers",
        "slipper", "sandles", "sandle", "slip ons", "thongs",
    ],
    "t-shirts": [
        "t shirts", "t shirt", "tshirts", "tshirt", "tee shirt", "tee shirts", "tees", "tee",
        "teeshirt", "tshrt", "t shrt", "polo", "polos", "polo shirt", "polo tshirt", "round neck",
        "crew neck", "graphic tee",
    ],
    "shirts": [
        "shirts", "shirt", "casual shirt", "casual shirts", "formal shirt", "formal shirts",
        "button down", "button up", "dress shirt", "check shirt", "checked shirt", "linen shirt",
        "oxford shirt",
    ],
    "jeans": [
        "jeans", "jean", "denims", "denim", "pair of jeans", "denim jeans", "denim pants",
        "jeans pant", "jeans pants", "skinny jeans", "slim jeans",
    ],
    "dresses": [
        "dresses", "dress", "frock", "frocks", "gown", "gowns", "maxi", "maxi dress",
        "midi", "midi dress", "one piece", "onepiece", "sundress",
    ],
    "kurtas": [
        "kurtas", "kurta", "kurti", "kurtis", "kurta set", "ethnic kurta", "kurtaa",
    ],
    "hoodies": [
        "hoodies", "hoodie", "hooded sweatshirt", "hooded sweatshirts", "hoody", "hoodys",
        "sweatshirt", "sweatshirts", "hooded jacket", "pullover hoodie", "zip hoodie",
        "hooded top", "sweat shirt",
    ],
    "jackets": [
        "jackets", "jacket", "windcheater", "windcheaters", "wind cheater", "bomber",
        "bomber jacket", "puffer", "puffer jacket", "blazer", "coat", "overcoat", "parka",
        "denim jacket", "jean jacket", "leather jacket", "rain jacket", "windbreaker", "jaket",
    ],
    "track pants": [
        "track pants", "track pant", "trackpants", "trackpant", "joggers", "jogger",
        "sweatpants", "sweat pants", "lowers", "trackies", "track bottoms",
        "jogger pants", "training pants", "trackpnts", "tracksuit pants", "jogging pants",
    ],
    "backpacks": [
        "backpacks", "backpack", "rucksack", "rucksacks", "bag pack", "bagpack", "back pack",
        "daypack", "day pack", "school bag", "college bag", "laptop bag", "laptop backpack",
        "travel bag", "bag", "bags", "knapsack",
    ],
    "caps": [
        "caps", "cap", "baseball cap", "hat", "hats", "snapback", "topi", "trucker cap",
        "sports cap",
    ],
    "headphones": [
        "headphones", "headphone", "headset", "headsets", "earphones", "earphone",
        "ear phones", "head phones", "earbuds", "earbud", "ear buds", "over ear headphones",
        "wireless headphones", "bluetooth headphones", "cans",
    ],
    "watches": [
        "watches", "watch", "wrist watch", "wrist watches", "wristwatch", "wristwatches",
        "analog watch", "smartwatch", "smart watch", "ghadi", "timepiece",
    ],
    "wallets": [
        "wallets", "wallet", "purse", "purses", "billfold", "card holder", "cardholder",
        "money clip", "bifold", "bi fold", "batua",
    ],
}
# words that name a category family but are ambiguous; resolved with the catalogue
AMBIGUOUS_CATEGORY = {
    "shoes": ("sneakers", "running shoes"),
    "shoe": ("sneakers", "running shoes"),
    "footwear": ("sneakers", "running shoes", "sandals"),
    "joote": ("sneakers", "running shoes"),
    "juta": ("sneakers", "running shoes"),
    "jute": ("sneakers", "running shoes"),
    "pants": ("track pants", "jeans"),
    "pant": ("track pants", "jeans"),
    "trousers": ("track pants", "jeans"),
    "top": ("t-shirts", "shirts"),
}

COLOUR_SYNONYMS = {
    "black": ["black", "jet black", "kaala", "kala", "kaali", "kali", "kaale", "kale", "blk",
              "kaala rang", "kale rang", "काला", "काली", "काले"],
    "white": ["white", "off white", "safed", "safaid", "sufed", "safedi", "shwet", "wht",
              "safed rang", "safaed", "saphed", "सफेद", "सफ़ेद"],
    "red": ["red", "laal", "lal", "crimson", "scarlet", "cherry red", "laal rang", "lal rang", "लाल"],
    "blue": ["blue", "light blue", "sky blue", "royal blue", "neela", "nila", "neeli", "nili",
             "neele", "aasmani", "asmani", "cobalt", "azure", "नीला", "नीली", "नीले"],
    "navy": ["navy", "navy blue", "dark blue", "midnight blue", "navyblue", "नेवी"],
    "green": ["green", "hara", "hari", "hare", "hara rang", "emerald", "bottle green", "forest green",
              "dark green", "light green", "हरा", "हरी", "हरे"],
    "olive": ["olive", "olive green", "army green", "military green", "khaki green"],
    "grey": ["grey", "gray", "charcoal", "slate", "ash", "ash grey", "saleti", "sleti", "slaty",
             "dhoosar", "dhusar",
             "dark grey", "light grey", "dark gray", "light gray", "greyish", "grayish", "सलेटी", "ग्रे"],
    "beige": ["beige", "cream", "off-white cream", "sand", "khaki", "fawn", "nude", "ivory",
              "biege", "bage"],
    "brown": ["brown", "bhura", "bhoora", "bhuri", "bhure", "bhoore", "chocolate", "coffee", "dark brown",
              "chocolate brown", "भूरा", "भूरी"],
    "maroon": ["maroon", "burgundy", "wine", "wine red", "oxblood", "maroonish", "mehroon",
               "mahroon", "kathai"],
    "yellow": ["yellow", "peela", "pila", "peeli", "pili", "peele", "pile", "mustard", "lemon",
               "lemon yellow", "haldi", "पीला", "पीली"],
    "pink": ["pink", "gulabi", "gulaabi", "rose", "baby pink", "hot pink", "blush", "fuchsia", "गुलाबी"],
    "gold": ["gold", "golden", "sunehra", "sunehri", "sunehara", "sunhara", "sunhari", "सुनहरा"],
    "silver": ["silver", "silvery", "chandi", "chaandi", "chandi rang", "chrome", "steel", "चांदी"],
    "tan": ["tan", "camel", "tawny", "light brown"],
}

SIZE_WORDS = {
    "xs": "XS", "xsmall": "XS", "extra small": "XS", "extrasmall": "XS", "x small": "XS",
    "very small": "XS",
    "s": "S", "small": "S", "sm": "S",
    "m": "M", "medium": "M", "med": "M", "medum": "M", "midium": "M",
    "l": "L", "large": "L", "lrg": "L", "lg": "L",
    "xl": "XL", "extra large": "XL", "extralarge": "XL", "x large": "XL", "xlarge": "XL",
    "xxl": "XXL", "2xl": "XXL", "double xl": "XXL", "double extra large": "XXL",
    "extra extra large": "XXL", "xx large": "XXL", "xxlarge": "XXL", "2 xl": "XXL",
    "double x l": "XXL",
}
# single words that are sizes only next to a size cue (they are also ordinary words)
WEAK_SIZE = {"s", "m", "l", "small", "sm", "med", "lg"}

UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
HINDI_UNITS = {
    "ek": 1, "do": 2, "teen": 3, "tin": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "chhah": 6, "chah": 6, "che": 6, "saat": 7, "sat": 7, "aath": 8, "ath": 8,
    "nau": 9, "das": 10, "gyarah": 11, "gyara": 11, "barah": 12, "bara": 12, "terah": 13,
    "chaudah": 14, "pandrah": 15, "pandra": 15, "solah": 16, "sola": 16, "satrah": 17,
    "satra": 17, "atharah": 18, "athara": 18, "unnis": 19, "bees": 20, "bis": 20,
    "pachees": 25, "pachis": 25, "tees": 30, "tis": 30, "chalis": 40, "chaalis": 40,
    "pachas": 50, "pachaas": 50,
    # 21-49 (waist sizes are 26-40), with the common romanised spellings
    "ikkees": 21, "ikkis": 21, "baees": 22, "baaees": 22, "bais": 22, "teis": 23, "taees": 23,
    "chaubees": 24, "chaubis": 24, "chhabbees": 26, "chhabbis": 26, "chabbis": 26,
    "sattaees": 27, "sattais": 27, "satais": 27, "atthaees": 28, "atthais": 28, "athais": 28,
    "untees": 29, "untis": 29, "iktees": 31, "iktis": 31, "battees": 32, "battis": 32,
    "batees": 32, "taintees": 33, "tentis": 33, "taintis": 33, "chauntees": 34, "chautis": 34,
    "chontis": 34, "chauntis": 34, "paintees": 35, "paintis": 35, "pentis": 35,
    "chhattees": 36, "chhattis": 36, "chattis": 36, "saintees": 37, "saintis": 37,
    "adtees": 38, "artees": 38, "adtis": 38, "artis": 38, "untalees": 39, "untalis": 39,
    "iktalees": 41, "bayalees": 42, "taitalees": 43, "chavalees": 44, "paintalees": 45,
    "chhiyalees": 46, "saintalees": 47, "adtalees": 48, "unchaas": 49,
}
# Hindi numbers that are also common English/Hindi words: only numbers next to a multiplier
AMBIG_HINDI = set(HINDI_UNITS)  # bare Hindi numbers need a multiplier, "number" or a size cue
HINDI_FRACTION = {"saadhe": 0.5, "sadhe": 0.5, "saade": 0.5, "sade": 0.5,
                  "sava": 0.25, "savaa": 0.25, "paune": -0.25, "pone": -0.25}
HINDI_SPECIAL = {"dhai": 2.5, "dhaai": 2.5, "dedh": 1.5, "derh": 1.5}
MULT = {"hundred": 100, "sau": 100, "thousand": 1000, "hazaar": 1000,
        "hazar": 1000, "hajar": 1000, "hajaar": 1000, "k": 1000, "grand": 1000,
        "lakh": 100000, "lac": 100000}

PRICE_CUES = [
    "under", "below", "within", "max", "maximum", "budget", "upto", "up to", "less than",
    "not more than", "no more than", "at most", "atmost", "lesser than", "cheaper than",
    "not above", "not over", "around", "about", "rs", "inr", "rupees", "rupee", "tak",
    "se kam", "ke andar", "ke neeche", "se neeche", "andar", "bajat", "price", "cost",
    "costing", "priced", "limit",
    "ceiling", "price ceiling", "spending ceiling", "budget ceiling", "go over", "cannot go over",
    "can't go over", "cant go over", "not exceed", "not exceeding", "exceed", "stay below",
    "stay under", "stay within", "keep it under", "keep it below", "keep it within",
]
SIZE_CUES = {"size", "sized", "uk", "waist", "number", "no", "sz", "us", "eu", "india", "ind"}

CORRECTION_CUES = [
    "no wait", "wait", "oops", "sorry", "actually", "i mean", "i meant", "make that",
    "make it", "change that", "change it", "change to", "or rather", "rather", "matlab",
    "nahi", "nahin", "नहीं", "no no", "not that", "scratch that", "instead", "correction", "my bad",
    "mean", "meant", "no", "hmm no", "nahi nahi", "galti se", "maaf karna", "maaf kijiye",
    "nahi yaar", "ruko", "ruk jao", "badal do", "change kar do", "uski jagah",
    "hold on", "on second thought", "second thought", "change of plan", "let me change",
    "replace that with", "replace it with", "replace that", "replace with", "scratch",
    "swap that for", "swap it for", "switch to", "changed my mind", "change my mind",
]
NEGATION_CUES = [
    "instead of", "rather than", "other than", "anything but",
]
LATE_CUES = [
    "also", "oh", "one more thing", "make sure", "it has to be", "has to be", "should be",
    "must be", "aur haan", "aur", "ek aur baat", "plus", "btw", "by the way", "and",
    "additionally", "preferably", "haan", "aur bhi", "saath mein", "waise", "ek baat aur",
    "one last", "last requirement", "one last requirement",
    "nearly forgot", "almost forgot", "i forgot", "forgot", "another thing", "on top of that",
]
# closing phrases: once one starts, the request is over (strong) or very nearly (weak)
STRONG_CLOSERS = [
    "for my", "for a", "for the", "for office", "for work", "for college", "for school",
    "for gym", "for daily", "for travel", "for running", "for party", "for parties",
    "for festive", "for diwali", "for summer", "for winter", "for me", "for him", "for her",
    "for everyday", "for casual", "for weekend", "for weekends", "for trip", "for vacation",
    "for holidays", "for outings", "as a gift", "as gift", "as a present", "need it",
    "needed by", "nothing too", "if you have", "if available", "if possible", "if any",
    "if u have", "thanks", "thank you", "thank u", "thx", "ty", "asap", "urgently", "urgent",
    "quickly", "this week", "by tomorrow", "by friday", "by weekend", "kindly",
    "something simple", "nothing fancy", "not too flashy", "dikhao na", "dikha do",
    "hai kya", "milega kya", "mil jayega", "bhej do", "please", "pls", "plz", "chahiye", "चाहिए",
    "milega", "dikhao", "hai", "milegi", "milenge", "mil sakta hai", "dikhaiye", "dikhana",
    "bataiye", "batao", "bhejo", "ho to", "ho toh", "de do",
]
FILLERS = {"um", "uh", "hmm", "umm", "uhh", "er", "erm", "like", "na", "ji", "bhai", "bhaiya",
           "yaar", "ok", "okay", "so", "well", "just", "maybe", "kinda"}
PUNCT = {",", ".", "?", "!", ";", ":"}
HINDI_MARKERS = {"mujhe", "मुझे", "mere", "liye", "kya", "aapke", "paas", "chahiye", "चाहिए", "milega", "dikhao",
                 "milegi", "dikhaiye", "humein", "kripya", "bhi", "toh",
                 "bhaiya", "hai", "ka", "wala", "wali", "tak", "nahi", "नहीं", "matlab", "aur", "haan",
                 "hazaar", "sau", "rang", "humko", "mujhko", "zara", "dikha", "kuch"}
CONNECTORS = {"also", "and", "in", "but", "actually", "matlab", "or", "aur", "plus", "with",
              "from", "by", "only", "oh", "wait", "sorry", "no", "nahi", "make", "like"}
# General function words, shopping verbs and closing-phrase nouns (English + Hindi). A token
# that is none of these and matches no lexicon entry is "unknown content": the reading may be
# missing something, so the agent does not commit early (finish() still answers).
KNOWN_WORDS = set("""
a an the i im id ive me my mine we our us you your u ur it its this that these those there
here is am are was were be been being have has had having do does did doing will would shall
should can could may might must want wanna need needs needed like love looking look find show
get got give buy buying purchase order searching search see browse suggest recommend help any
some something anything one ones pair piece of in on at to from by with for and or but if as
so too very really just only also please hi hey hello hii yo ok okay thanks thank sir maam
dear good nice new cheap affordable best great cool decent simple plain nothing flashy fancy
fine item items product products option options available stock sell sale brand brands make
colour color coloured colored shade size sized number no uk waist inch inches fit fitting
type kind style model with without what which who whom how when where why all each every
other another more most less least than then now today tomorrow week weekend month day soon
quickly asap urgent urgently by gift gifting present birthday wedding party office work
college school gym daily use travel trip vacation holiday festival festive diwali eid
christmas occasion brother sister dad father mom mother son daughter wife husband friend
boyfriend girlfriend uncle aunt kid kids child baby family myself him her them his hers
men mens women womens boys girls unisex man woman guy guys lady ladies people person
hiking running walking casual formal sports sport summer winter monsoon rain outdoor
mujhe mere liye kya aapke aap paas hai hain ho chahiye chaiye milega mil jayega dikhao
dikha dikhana do de dena ka ki ke wala wali wale mein me se tak andar neeche kam zyada
bhi aur ya par pe na nahi ek koi kuch bas bhaiya bhai didi ji yaar accha theek please
haan haa baat kar karo hoga thoda zara humko mujhko hum rang humein hamein hume kripya
milegi milenge dikhaiye dikhana bataiye batao bhejo bhi tha thi toh to jo wo woh ye yeh kaun
kaunsa koi achha accha badhiya sasta saste mehenga wala waale chalega chalegi sakta sakti
addition additionally after before about above across again against along already although always among around
away because become between beyond both came come comes coming cannot cant dont doesnt
didnt isnt wont wouldnt shouldnt couldnt ill youre theyre thats theres heres whats lets let
describe described description detail details exactly exact precisely specifically actual basically
not following follow follows together include includes including included also else everything
everyone someone somebody anyone anybody nothing whatever whichever however instead though
trying try tried tries going go goes gone went keep keeps kept stay stays put set choose
chosen choice choices pick picked prefer preferred preference requirement requirements
require required spec specs specification specifications final finally first second third
last next previous earlier later early late once twice still yet ever never often usually
own personal self comparing compare compared narrow narrowing filter filters list listing
over under down out off into onto through during until while within without per
made maker makes making manufacturer manufactured produced company label labelled
old young year years age aged someone group event events occasion open close closed
covers cover covered correct right wrong exactly true sure certain fine perfect ideal
total overall amount spend spending money pay paying afford budgeted cost costs
read reads reading think thought mind remember forgot forget mention mentioned said say says saying tell told
ask asked asking request requested wish wishing hope hoping would like wants wanted
store shop shopping cart checkout delivery deliver shipped ship online website app
quality comfortable comfy durable stylish trendy classic regular normal standard basic
item thing things stuff something piece pieces look looks looking appearance style wear
wearing worn deep dark light pale bright soft rich true pure solid traditional classic
suniye suno cheez cheezein dukaan dukan dhoondh dhoondh raha rahi rahe hoon hu hun
chahta chahti chahte lena leni lene dekh dekhna dekho dijiye dikhaie batana
मुझे मेरे लिए क्या आपके पास है हैं चाहिए मिलेगा दिखाओ का की के में से तक अंदर नीचे कम
""".split())

# --------------------------------------------------------------------------------------


def _edit_distance(a, b):
    """Optimal-string-alignment (Damerau-Levenshtein) distance. Strings whose lengths differ by
    more than 2 return EDIT_FAR at once: typo matching never accepts more than 2 edits."""
    if abs(len(a) - len(b)) > 2:
        return EDIT_FAR
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


def _shape_ok(w, key):
    """A 2-edit typo must keep the first two letters and the last letter ("hedphones" ->
    "headphones" yes; "change" -> "chandi", "hooded" -> "hoodie" no)."""
    return w[:2] == key[:2] and w[-1] == key[-1]


def tokenize(words):
    """Raw words -> list of (token, raw_word_index, is_upper). Punctuation becomes tokens."""
    out = []
    for wi, w in enumerate(words):
        w = w.strip()
        if not w:
            continue
        w = w.replace("₹", " rs ").replace("’", "'").replace("‘", "'")
        for part in w.split():
            lead = re.match(r"^[\"'(\[]+", part)
            if lead:
                part = part[lead.end():]
            trail = []
            while part and part[-1] in ",.?!;:)\"']":
                ch = part[-1]
                part = part[:-1]
                if ch in PUNCT and not (ch == "." and part.lower() in ("rs", "inr", "no")):
                    trail.append(ch)
            trail.reverse()
            low = part.lower()
            upper = part.isalpha() and part.isupper()
            if low:
                m = re.match(r"^(rs|inr)\.?(\d.*)$", low)
                if m:
                    out.append(("rs", wi, False))
                    low = m.group(2)
                if re.match(r"^\d{1,3}(,\d{3})+(\.\d+)?k?$", low):
                    low = low.replace(",", "")
                m = re.match(r"^(uk|size|waist|us|eu|no)(\d{1,2})$", low)
                if m:   # glued size forms: "uk8", "size9", "waist32"
                    out.append((m.group(1), wi, False))
                    low = m.group(2)
                m = re.match(r"^(\d+(?:\.\d+)?)k$", low)
                if m:
                    out.append((str(int(round(float(m.group(1)) * 1000))), wi, False))
                    out.append(("<k>", wi, False))
                elif re.match(r"^\d+(\.\d+)?$", low):
                    out.append((low, wi, False))
                else:
                    m = re.match(r"^(\d+)(xl|xxl)$", low)
                    if m:
                        out.append((low, wi, True))
                    else:
                        # Strip possessive "'s" (e.g. "Strydo's" -> "strydo") while keeping contractions
                        # like "it's", "that's", "let's" intact for KNOWN_WORDS.
                        if low.endswith("'s") and low[:-2] not in (
                                "it", "that", "there", "here", "what", "who", "where", "when",
                                "how", "let", "he", "she"):
                            low = low[:-2]
                        low = low.replace("'", "")
                        for piece in re.split(r"[-/]", low):
                            if piece:
                                out.append((piece, wi, upper))
            for ch in trail:
                out.append((ch, wi, False))
    return out


class Lexicon:
    """Longest-match phrase lexicon: phrase tuple -> (kind, value)."""

    def __init__(self):
        self.entries = {}
        self.maxlen = 1

    def add(self, phrase, kind, value, override=False):
        key = tuple(phrase.lower().replace("-", " ").split())
        if key in self.entries and not override:
            return
        self.entries[key] = (kind, value)
        self.maxlen = max(self.maxlen, len(key))

    def match(self, toks, i):
        for n in range(min(self.maxlen, len(toks) - i), 0, -1):
            key = tuple(toks[i:i + n])
            if key in self.entries:
                return n, self.entries[key]
        return 0, None


class Catalogue:
    """Vocabularies and attribute combinations from catalogue.csv (no product ids kept)."""

    def __init__(self, path=HERE / "catalogue.csv"):
        self.combos = set()
        self.brands, self.colours, self.categories = set(), set(), set()
        self.sizes_by_cat = {}
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                c, col, s, b = r["category"], r["colour"], r["size"], r["brand"]
                self.combos.add((c, col, s, b))
                self.brands.add(b)
                self.colours.add(col)
                self.categories.add(c)
                self.sizes_by_cat.setdefault(c, set()).add(s)
        self.sizeless = {c for c, ss in self.sizes_by_cat.items() if ss == {""}}

    def consistent(self, cat=None, colour=None, size=None, brand=None):
        out = []
        for c, col, s, b in self.combos:
            if cat is not None and c != cat:
                continue
            if colour is not None and col != colour:
                continue
            if size is not None and s != size:
                continue
            if brand is not None and b != brand:
                continue
            out.append((c, col, s, b))
        return out


class Parser:
    """Prefix -> reading. parse(words) returns the slots read so far plus the state the commit
    policy needs (is a phrase unfinished, was a correction read and resolved, did a closing
    phrase start, are any words unknown or read only through fuzzy matching)."""

    def __init__(self, cat):
        self.cat = cat
        lx = Lexicon()
        for value, syns in CATEGORY_SYNONYMS.items():
            for s in syns:
                lx.add(s, "cat", value)
        for c in cat.categories:
            lx.add(c, "cat", c)
            if c.endswith("s"):
                lx.add(c[:-1], "cat", c)
        for w, vals in AMBIGUOUS_CATEGORY.items():
            lx.add(w, "catamb", vals)
        for value, syns in COLOUR_SYNONYMS.items():
            for s in syns:
                lx.add(s, "colour", value)
        for c in cat.colours:
            lx.add(c, "colour", c)
        for s, v in SIZE_WORDS.items():
            lx.add(s, "size", v)
        self.brand_lower = {}
        for b in cat.brands:
            lx.add(b, "brand", b, override=True)
            lx.add(b.replace(" ", ""), "brand", b, override=True)
            self.brand_lower[b.lower().replace(" ", "")] = b
        for p in PRICE_CUES:
            lx.add(p, "pricecue", p)
        for p in CORRECTION_CUES:
            lx.add(p, "corr", p)
        for p in NEGATION_CUES:
            lx.add(p, "neg", p, override=True)
        for p in LATE_CUES:
            lx.add(p, "late", p)
        for p in STRONG_CLOSERS:
            lx.add(p, "closer", p)
        # multi-word phrases that must win over their parts
        for p in ("for under", "for below", "for less than", "for max", "for within"):
            lx.add(p, "pricecue", p, override=True)
        self.lex = lx
        self.fuzzy_targets = {1: [], 2: []}
        for key, (kind, val) in lx.entries.items():
            # 3-letter targets only for catalogue colour names ("red", "tan"), not abbreviations
            # like "blk", which would tie with "blue" for "blu"
            if kind in ("cat", "colour", "size") and len(key) <= 2 and (
                    len("".join(key)) >= FUZZY_MIN_LEN
                    or (kind == "colour" and " ".join(key) in cat.colours)):
                if kind == "size" and key[0] in ("s", "m", "l"):
                    continue
                self.fuzzy_targets[len(key)].append((" ".join(key), (kind, val)))
        # token tuples that are a proper prefix of a longer phrase with a different reading:
        # if a prefix ends on one ("extra", "double", "t", "track"), the reading is pending
        self.prefixes = set()
        self.prefix_kinds = {}
        for key, ent in lx.entries.items():
            for j in range(1, len(key)):
                if lx.entries.get(key[:j]) != ent:
                    self.prefixes.add(key[:j])
                    self.prefix_kinds.setdefault(key[:j], set()).add(ent[0])
        self.weak_closers = {"please", "pls", "plz", "chahiye", "milega", "dikhao", "hai",
                             "hai kya", "milega kya", "mil jayega", "dikhao na", "dikha do",
                             "kindly", "bhej do"}

    # ---------------------------------------------------------------- numbers
    @staticmethod
    def _num_token(t):
        if re.match(r"^\d+(\.\d+)?$", t):
            return float(t)
        return None

    def _read_number(self, toks, i):
        """Parse a number phrase starting at i. Returns (n_tokens, value, kind) or None.
        kind: 'digit' or 'word'."""
        n = len(toks)
        t = toks[i]
        v = self._num_token(t)
        if v is not None:
            j = i + 1
            if j < n and toks[j] == "<k>":
                return 2, v, "digit"
            if j < n and toks[j] in ("hundred", "sau", "thousand", "hazaar", "hazar", "hajar",
                                     "hajaar", "k", "lakh", "lac", "grand"):
                mult = MULT[toks[j]]
                return 2, v * mult, "digit"
            return 1, v, "digit"
        # Hindi special fractions: dhai hazaar, dedh sau, saadhe teen hazaar
        if t in HINDI_SPECIAL and i + 1 < n and toks[i + 1] in MULT and MULT[toks[i + 1]]:
            return 2, HINDI_SPECIAL[t] * MULT[toks[i + 1]], "word"
        if t in HINDI_FRACTION and i + 2 < n and toks[i + 1] in HINDI_UNITS and \
                toks[i + 2] in MULT and MULT[toks[i + 2]]:
            return 3, (HINDI_UNITS[toks[i + 1]] + HINDI_FRACTION[t]) * MULT[toks[i + 2]], "word"
        if t in HINDI_UNITS:
            if i + 1 < n and toks[i + 1] in MULT and MULT[toks[i + 1]]:
                base = HINDI_UNITS[t] * MULT[toks[i + 1]]
                j = i + 2
                # "ek hazaar paanch sau"
                if j + 1 < n and toks[j] in HINDI_UNITS and toks[j + 1] in ("sau",) and base >= 1000:
                    base += HINDI_UNITS[toks[j]] * 100
                    j += 2
                return j - i, base, "word"
            if i + 1 < n and toks[i + 1] == "number":
                return 1, HINDI_UNITS[t], "hindi"
            if t in AMBIG_HINDI and not (i > 0 and toks[i - 1] in SIZE_CUES):
                return None
            return 1, HINDI_UNITS[t], "hindi"
        if t in UNITS:
            total, cur, j = 0, 0, i
            last_unit = None
            while j < n:
                w = toks[j]
                if w in UNITS:
                    u = UNITS[w]
                    if last_unit is not None and not (last_unit >= 20 and last_unit % 10 == 0 and u < 10):
                        break  # "two three" is not a number phrase
                    cur += u
                    last_unit = u
                elif w in ("hundred",):
                    cur = max(cur, 1) * 100
                    last_unit = None
                elif w in ("thousand", "k", "grand"):
                    total += max(cur, 1) * 1000
                    cur = 0
                    last_unit = None
                elif w == "and" and j + 3 < n and toks[j + 1] == "a" and toks[j + 2] == "half" \
                        and toks[j + 3] in MULT and cur > 0:
                    total += (cur + 0.5) * MULT[toks[j + 3]]
                    cur = 0
                    last_unit = None
                    j += 3
                elif w == "and" and j + 1 < n and toks[j + 1] in UNITS and (total or cur >= 100):
                    pass
                else:
                    break
                j += 1
            return j - i, total + cur, "word"
        return None

    # ---------------------------------------------------------------- main parse
    def parse(self, words):
        toks3 = tokenize(words)
        toks = [t for t, _, _ in toks3]
        upper = [u for _, _, u in toks3]
        n = len(toks)
        items = []  # (pos, kind, value, ntok)
        fuzzy_at = set()   # token positions of items read through fuzzy matching
        fuzzy_far = set()  # ... of those, the ones two edits away
        i = 0
        while i < n:
            t = toks[i]
            if t in PUNCT:
                items.append((i, "punct", t, 1))
                i += 1
                continue
            if t == "<k>":
                i += 1
                continue
            num = self._read_number(toks, i)
            ln, ent = self.lex.match(toks, i)
            if num and (not ent or num[0] >= ln):
                items.append((i, "num", num, num[0]))
                i += num[0]
                continue
            if ent and ent[0] == "closer" and ln >= 2:
                # "for running sneakers", "for gym shoes": the closer must not swallow the first
                # word of a longer category phrase
                ln2, ent2 = self.lex.match(toks, i + 1)
                if ent2 and ent2[0] == "cat" and i + 1 + ln2 > i + ln:
                    items.append((i, "word", t, 1))
                    i += 1
                    continue
            if ent:
                kind, val = ent
                if (kind == "size" and ln == 1 and toks[i] in WEAK_SIZE
                        and not (upper[i] and toks[i] in ("s", "m", "l"))):
                    kind = "weaksize"   # "S", "M", "L" in capitals are sizes; "small" needs context
                items.append((i, kind, val, ln))
                i += ln
                continue
            # alphanumeric sizes like 2xl handled by lexicon; fuzzy brand
            b = self._fuzzy_brand(toks, i)
            if b:
                items.append((i, "brand", b[0], b[1]))
                if b[2]:
                    fuzzy_at.add(i)
                    if b[2] > 1:
                        fuzzy_far.add(i)
                i += b[1]
                continue
            fz = self._fuzzy_word(toks, i)
            if fz:
                kind, val, ln, dist = fz
                items.append((i, kind, val, ln))
                fuzzy_at.add(i)
                if dist > 1:
                    fuzzy_far.add(i)
                i += ln
                continue
            if t in FILLERS:
                items.append((i, "filler", t, 1))
            else:
                items.append((i, "word", t, 1))
            i += 1
        return self._interpret(items, toks, n, fuzzy_at, fuzzy_far)

    def _fuzzy_word(self, toks, i):
        """Typos of colour / category / size words -> (kind, value, n_tokens) or None.

        One edit; two edits for words of FUZZY_TWO_EDIT_LEN+ letters that keep their shape
        (_shape_ok); colour typos down to FUZZY_COLOUR_MIN_LEN letters. Ordinary words are never
        fuzzy-matched, and a tie between two different readings means no match. Two-token
        phrases ("runnig snekers") are tried first, word by word. The caller marks the result as
        a fuzzy reading: it may shape the final answer but never enables an early commit."""
        for n in (2, 1):
            if i + n > len(toks):
                continue
            ws = toks[i:i + n]
            if not all(w.isalpha() for w in ws):
                continue
            if any(w in KNOWN_WORDS for w in ws):
                continue
            w = " ".join(ws)
            if len(w.replace(" ", "")) < FUZZY_COLOUR_MIN_LEN or tuple(ws) in self.lex.entries:
                continue
            best, tie = None, False
            w_sq = re.sub(r"(.)\1+", r"\1", w) if n == 1 else w
            for key, (kind, val) in self.fuzzy_targets.get(n, ()):
                if key[0] != w[0]:
                    continue
                if n == 2:
                    # word by word: each word at most one edit away ("runnig snekers")
                    kw = key.split()
                    if len(kw) != 2 or any(abs(len(a) - len(b)) > 1 or _edit_distance(a, b) > 1
                                           for a, b in zip(ws, kw)):
                        continue
                    d = 1
                else:
                    long_word = len(w) >= FUZZY_TWO_EDIT_LEN and len(key) >= FUZZY_TWO_EDIT_LEN
                    lim = 2 if long_word else 1
                    d = _edit_distance(w, key)
                    matched = d <= lim and (d < 2 or _shape_ok(w, key))
                    # Elongated / repeated-keystroke typo normalization ("grreyy" -> "grey",
                    # "pnikk" -> "pnik" ~ "pink"): still flagged fuzzy, never triggers early commit.
                    if not matched and w_sq != w and len(w_sq) >= FUZZY_COLOUR_MIN_LEN:
                        k_sq = re.sub(r"(.)\1+", r"\1", key)
                        d_sq = _edit_distance(w_sq, k_sq)
                        if d_sq <= 1 and (len(w_sq) >= FUZZY_MIN_LEN or kind == "colour"):
                            matched = True
                            d = d_sq
                    if not matched:
                        continue
                    if len(w) < FUZZY_MIN_LEN and kind != "colour":
                        continue
                if best is None or d < best[0]:
                    best, tie = (d, kind, val), False
                elif d == best[0] and (kind, val) != best[1:]:
                    tie = True
            if best and not tie:
                kind, val = best[1], best[2]
                if kind == "size" and toks[i] in WEAK_SIZE:
                    kind = "weaksize"
                return kind, val, n, max(1, best[0])
        return None

    def _fuzzy_brand(self, toks, i):
        """Brand typos and spacing -> (brand, n_tokens, is_fuzzy) or None. Two-token matches only
        for two-word brands ("kesar loom"); two edits only for long brands that keep their shape."""
        for n in (2, 1):
            if i + n > len(toks):
                continue
            if n == 2 and any(toks[i + j] in KNOWN_WORDS for j in range(2)):
                continue   # "me Mehrin" is not a two-word brand
            w = "".join(toks[i:i + n])
            if not w.isalpha() or len(w) < BRAND_FUZZY_MIN_LEN:
                continue
            best = None
            for bl, b in self.brand_lower.items():
                if bl[0] != w[0] or (n == 2) != (" " in b):
                    continue
                d = _edit_distance(w, bl)
                lim = 1 if len(bl) < FUZZY_TWO_EDIT_LEN else 2
                if d == 2 and not _shape_ok(w, bl):
                    continue
                if d <= lim and (best is None or d < best[0]):
                    best = (d, b)
            if best:
                # exact up to case/spacing ("kesarloom") is not a fuzzy reading
                return best[1], n, best[0]
        return None

    def _interpret(self, items, toks, n, fuzzy_at=frozenset(), fuzzy_far=frozenset()):
        """Fill the slots from the tagged items and derive the commit-policy state.

        Corrections need no special case for the slots: the last mention of each slot wins, so
        "black, oops, grey" ends with grey. Correction and late cues are still recorded as
        events, because they decide whether it is safe to commit: a cue whose new value has not
        arrived yet ("..., sorry, I meant") makes the reading unresolved, and once the request's
        twist is resolved a later change becomes unlikely (dev never has two twists).
        """
        slots = {"category": None, "colour": None, "size": None, "brand": None, "max_price": None}
        pos = {k: -1 for k in slots}       # token position of each slot's last mention
        cat_amb = None
        events = []  # (item_index, kind, cue) of correction / late-constraint cues

        def prev_sig(k):
            """previous significant item (skip fillers and a colon: "size: M")"""
            j = k - 1
            while j >= 0 and (items[j][1] == "filler" or items[j][1:3] == ("punct", ":")):
                j -= 1
            return items[j] if j >= 0 else None

        def next_sig(k):
            j = k + 1
            while j < len(items) and items[j][1] == "filler":
                j += 1
            return items[j] if j < len(items) else None

        def is_size_cue(it):
            return it is not None and it[1] == "word" and it[2] in SIZE_CUES

        def is_negated(k):
            """True when item k is explicitly excluded ("not black", "not the black one",
            "instead of black", "rather than M", "black nahi", "don't want red")."""
            # Post-posed Hindi negation directly after the slot: "white chahiye, black nahi"
            if k + 1 < len(items) and items[k + 1][1] == "corr" and items[k + 1][2] in ("nahi", "nahin", "नहीं"):
                return True
            # Pre-posed negation, skipping up to 2 benign wrapper words ("not the black", "not size 10")
            j = k - 1
            skipped = 0
            wrap = {"the", "a", "an", "in", "from", "by", "of", "for", "size", "colour", "color", "brand"}
            while j >= 0:
                it = items[j]
                if it[1] == "filler":
                    j -= 1
                    continue
                if it[1] == "word" and it[2] in wrap and skipped < 2:
                    j -= 1
                    skipped += 1
                    continue
                if it[1] == "neg":
                    return True
                if it[1] == "word" and it[2] in ("not", "except", "without", "avoid", "exclude", "excluding"):
                    return True
                if it[1] == "word" and it[2] in ("want", "need", "like") and j > 0 \
                        and items[j - 1][1] == "word" and items[j - 1][2] in ("dont", "never"):
                    return True
                break
            return False

        weak_fallback = None
        mentions = {"category": [], "colour": [], "size": [], "brand": []}

        def slot_before(cp):
            """was any slot mentioned before token position cp?"""
            return any(m[0] < cp for ms in mentions.values() for m in ms)

        slot_of = {"cat": "category", "colour": "colour", "brand": "brand", "size": "size",
                   "weaksize": "size"}
        overruled = False   # a fuzzy reading was ignored because the slot was read exactly

        for k, (p, kind, val, ln) in enumerate(items):
            pv = prev_sig(k)
            nv = next_sig(k)
            if kind == "pricecue":
                continue
            # A fuzzy reading may fill an empty slot or replace another fuzzy reading. It replaces
            # an exact one only as a misspelt correction: a correction cue between the two, and
            # either a single edit ("khaki no no, navvy") or two edits right after the cue ("my
            # bad, bakpak"). Otherwise ordinary words near a slot word ("the size must read M" ->
            # red; "on second thought choose" -> chrome) would overwrite what the shopper said;
            # KNOWN_WORDS are never fuzzy-matched at all. An ignored reading still blocks commits.
            sk_f = slot_of.get(kind)
            if (sk_f is not None and p in fuzzy_at and slots[sk_f] is not None
                    and pos[sk_f] not in fuzzy_at):
                cues = [ei for ei, ek, _ in events if ek == "corr" and pos[sk_f] < items[ei][0] < p]
                j = k - 1
                while j >= 0 and items[j][1] in ("filler", "punct"):
                    j -= 1
                corrected = bool(cues) and (p not in fuzzy_far or j in cues)
                if not corrected:
                    overruled = True
                    continue
            if kind == "num":
                ntok, value, nk = val
                cue_before = is_size_cue(pv) or (pv is not None and pv[1] in ("word", "corr")
                                                 and pv[2] == "no")
                # "size eight, actually six": a number right after a correction cue
                # corrects the size when one was already given
                if pv is not None and pv[1] == "corr" and slots["size"] is not None:
                    cue_before = True
                cue_after = is_size_cue(nv)
                # "thirty four inch waist": bridge "inch"/"inches" to a following "waist"
                if not cue_after and nv is not None and nv[1] == "word" and nv[2] in ("inch", "inches"):
                    nv_idx = next((idx for idx in range(k + 1, len(items)) if items[idx] is nv), None)
                    nv2 = next_sig(nv_idx) if nv_idx is not None else None
                    if nv2 is not None and nv2[1] == "word" and nv2[2] == "waist":
                        cue_after = True
                after_price = pv is not None and pv[1] == "pricecue"
                if value >= PRICE_MIN_VALUE or (after_price and not cue_before and not cue_after):
                    if value >= PRICE_MIN_REPORT:
                        slots["max_price"] = int(round(value))
                        pos["max_price"] = p
                    continue
                if value == int(value):
                    if is_negated(k):
                        continue
                    s = str(int(value))
                    if cue_before or cue_after or nk == "digit":
                        if self._size_possible(s, slots["category"], cat_amb):
                            slots["size"] = s
                            pos["size"] = p
                continue
            if kind == "cat":
                if is_negated(k):
                    continue
                # "denim jacket" etc. handled by lexicon; last mention wins
                slots["category"] = val
                cat_amb = None
                pos["category"] = p
            elif kind == "catamb":
                if is_negated(k):
                    continue
                if slots["category"] is None or slots["category"] not in val:
                    cat_amb = val
                    if slots["category"] is not None and slots["category"] not in val:
                        slots["category"] = None
                pos["category"] = max(pos["category"], p)
            elif kind == "colour":
                if is_negated(k):
                    continue
                slots["colour"] = val
                pos["colour"] = p
            elif kind == "brand":
                if is_negated(k):
                    continue
                slots["brand"] = val
                pos["brand"] = p
            elif kind == "size":
                if is_negated(k):
                    continue
                slots["size"] = val
                pos["size"] = p
            elif kind == "weaksize":
                if is_negated(k):
                    continue
                near_cue = is_size_cue(pv) or is_size_cue(nv) or (pv is not None and pv[1] == "corr")
                if near_cue or (toks[p] in ("small", "medium", "large", "med") and
                                (slots["category"] is None or slots["category"] not in self.cat.sizeless)):
                    slots["size"] = val
                    pos["size"] = p
                else:
                    weak_fallback = (p, val)   # "frock sm": used only if no other size is read
            elif kind in ("corr", "late"):
                # "size no 9", "no. 11": here "no" means number, not a correction
                if val == "no" and ((pv is not None and pv[1] == "word" and pv[2] in SIZE_CUES)
                                    or (nv is not None and nv[1] == "num")):
                    continue
                events.append((k, kind, val))
            for sk in mentions:
                if pos[sk] == p and (not mentions[sk] or mentions[sk][-1][0] != p):
                    mentions[sk].append((p, slots[sk]))

        # resolve ambiguous category with the catalogue
        cat_guess = False
        if slots["category"] is None and cat_amb:
            # If a size was already read, prefer ambiguous categories that actually support that size
            # (e.g. "trousers" + "size S" -> track pants, since jeans only take waist numbers).
            cand_cats = cat_amb
            if slots["size"] is not None:
                sized = [c for c in cat_amb if slots["size"] in self.cat.sizes_by_cat.get(c, ())]
                if sized:
                    cand_cats = sized
            viable = []
            for c in cand_cats:
                cnt = len(self.cat.consistent(c, slots["colour"], self._size_for(c, slots["size"]),
                                              slots["brand"]))
                if cnt:
                    viable.append((cnt, c))
            viable.sort(reverse=True)
            slots["category"] = viable[0][1] if viable else cand_cats[0]
            cat_guess = len(viable) != 1

        # size shorthand without a cue ("frock sm", "in med"): accept it only when no other size
        # was read and the category takes letter sizes. It is marked fuzzy: it can shape the final
        # answer but never enables an early commit.
        if slots["size"] is None and weak_fallback is not None and slots["category"] is not None \
                and weak_fallback[1] in self.cat.sizes_by_cat.get(slots["category"], ()):
            slots["size"] = weak_fallback[1]
            pos["size"] = weak_fallback[0]
            fuzzy_at = set(fuzzy_at) | {weak_fallback[0]}

        # drop a size that the category cannot have (a misread)
        if slots["category"] is not None and slots["size"] is not None:
            if slots["size"] not in self.cat.sizes_by_cat.get(slots["category"], ()):
                slots["size"] = None
        if slots["category"] in self.cat.sizeless:
            slots["size"] = None

        # two different values for one slot with no correction cue between them: the reading
        # is in conflict ("runnig snekers" read as two categories), so do not commit early
        corr_at = [items[k][0] for k, kind, _ in events if kind == "corr"]
        conflict = False
        for sk, ms in mentions.items():
            for (p1, v1), (p2, v2) in zip(ms, ms[1:]):
                if (v1 != v2 and v1 is not None and v2 is not None
                        and not any(p1 < c < p2 for c in corr_at)):
                    conflict = True

        # ---- commit-policy features
        last = items[-1] if items else None
        last_kind = last[1] if last else None
        twist = False            # a correction or late constraint has been read
        late_twists = collections.Counter()
        for k, kind, val in events:
            if kind == "corr":
                twist = True
            elif kind == "late":
                # a late cue counts as a twist only when it follows a boundary
                pv = prev_sig(k)
                if val not in ("and",) or (pv is not None and pv[1] == "punct"):
                    late_twists[val] += 1
        # A late cue is a late constraint. The same cue repeated between slots ("size 9 also
        # include white also include ...") is how the shopper lists attributes, not a twist, and
        # must not make the state look safe while the real twist may still be to come.
        if late_twists and max(late_twists.values()) == 1:
            twist = True
        # pending: the prefix ends inside a phrase ("extra ...", "size ...", "sorry, I meant ...")
        pending = False
        # "soft" pending: only a price phrase (or a comma) is unfinished. A price can never change
        # the answer, so once the request's one twist is resolved this need not block a commit.
        soft = False
        if last is not None:
            lt = last[1]
            pv_last = prev_sig(len(items) - 1)
            if lt == "pricecue":
                pending = soft = True
            elif lt in ("corr", "late", "neg"):
                pending = True
            elif (lt == "word" and last[2] in SIZE_CUES and pv_last is not None
                  and pos["size"] == pv_last[0] and slots["size"] is not None):
                pending = False   # "M size", "8 UK", "32 waist": the size phrase is complete
            elif lt == "word" and last[2] in ("size", "uk", "waist", "in", "from", "by", "only",
                                              "brand", "colour", "color", "and", "or", "of",
                                              "for", "to", "with", "the", "a", "an", "it", "make",
                                              "change", "that", "i", "number", "rang", "ka", "ki",
                                              "ke", "wala", "wali", "mein", "me", "se"):
                pending = True
            elif lt == "punct":
                pending = True
                soft = last[2] == ","
            elif lt == "num" and last[2][2] == "word" and not (
                    pos["size"] == last[0] and last[2][1] < SIZE_WORD_MAX):
                pending = True   # "twenty" may become "twenty eight"; "size eight" is complete
                soft = (pv_last is not None and pv_last[1] == "pricecue") or last[2][1] >= PRICE_MIN_VALUE
        if last is not None:
            start = last[0]
            # the tokens checked must cover the whole last item, plus up to two before it
            for j in range(n - start, n - start + 3):
                if 0 < j <= n and tuple(toks[n - j:]) in self.prefixes:
                    if pending and not soft:
                        break
                    pending = True
                    soft = self.prefix_kinds.get(tuple(toks[n - j:])) == {"pricecue"}
                    if not soft:
                        break
        last_slot_tok = max(v for k2, v in pos.items() if k2 != "max_price")
        all_closers = [it for it in items if it[1] == "closer"]
        # only a closing phrase after the last slot counts: "bhaiya, dikhao ..." or "please show
        # me ..." at the start is an opener, not the end of the request
        closer_items = [it for it in all_closers if it[0] > last_slot_tok]
        # unknown content words (outside the closing phrase) make the reading uncertain
        first_closer = closer_items[0][0] if closer_items else n + 1
        unknown_items = [it for it in items if it[1] == "word" and it[2] not in KNOWN_WORDS
                         and it[2] not in SIZE_CUES and not it[2].isdigit() and it[0] < first_closer]
        unknown = [it[2] for it in unknown_items]
        # a twist is resolved once a slot has been (re)read after its cue; until then the reading
        # is about to change ("..., sorry, I meant" -> the new value has not arrived yet)
        unresolved = False
        for k, kind, val in events:
            cue_at = items[k][0]
            if kind == "corr" and last_slot_tok < cue_at:
                unresolved = True
            if kind == "late" and max(pos.values()) < cue_at and (k == len(items) - 1 or twist):
                unresolved = True
        closer_strong = any(it[2] not in self.weak_closers for it in closer_items)
        fuzzy = overruled or any(slots[k] is not None and pos[k] in fuzzy_at for k in SLOTS)
        last_slot_item = max((j for j, it in enumerate(items) if it[0] == last_slot_tok), default=-1)
        items_since_slot = len(items) - 1 - last_slot_item if last_slot_item >= 0 else len(items)
        changes = sum(1 for ms in mentions.values()
                      if len({v for _, v in ms if v is not None}) > 1)
        hindi = any(t in HINDI_MARKERS for t in toks)
        last_tok = toks[-1] if toks else ""
        prev_tok = next((t for t in reversed(toks[:-1]) if t not in PUNCT), "") if toks else ""
        # a slot read after a closing phrase that came after an earlier slot: the "closer" was
        # not the end ("for my brother, and in blue"), so the closer rule is not trusted
        after_closer_slot = any(slot_before(it[0]) for it in all_closers
                                if it[0] < last_slot_tok)
        return {
            "slots": slots,
            "twist": twist,
            "closer": bool(closer_items),
            "closer_strong": closer_strong,
            "slot_after_closer": after_closer_slot,
            "pending": pending,
            "hard_pending": pending and not soft,
            "last_kind": last_kind,
            "pos": pos,
            "cat_amb": cat_amb,
            "cat_guess": cat_guess,
            "unknown": unknown,
            "unresolved": unresolved,
            "conflict": conflict,
            "fuzzy": fuzzy,
            "corr_seen": any(kind == "corr" for _, kind, _ in events),
            "late_seen": any(kind == "late" for _, kind, _ in events),
            "items_since_slot": items_since_slot,
            "changes": changes,
            "hindi": hindi,
            "last_tok": last_tok,
            "prev_tok": prev_tok,
        }

    def _size_for(self, cat, size):
        if size is None or cat is None:
            return None
        return size if size in self.cat.sizes_by_cat.get(cat, ()) else None

    def _size_possible(self, s, cat, cat_amb):
        if cat is not None:
            return s in self.cat.sizes_by_cat.get(cat, ())
        cats = cat_amb or self.cat.categories
        return any(s in self.cat.sizes_by_cat.get(c, ()) for c in cats)


# --------------------------------------------------------------------------------------
# Optional learned slot reader (model/*.onnx + onnxruntime). Pure-stdlib tokenizer.
# --------------------------------------------------------------------------------------


class WordPiece:
    """BERT uncased tokenizer (basic tokenizer + greedy WordPiece), standard library only.
    Matches the Hugging Face tokenizer of the exported model token for token."""

    MAX_WORD_CHARS = 100     # BERT's limit: longer words become [UNK]

    def __init__(self, vocab_path):
        self.vocab = {}
        with open(vocab_path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                self.vocab[line.rstrip("\n")] = i
        self.unk = self.vocab["[UNK]"]
        self.cls = self.vocab["[CLS]"]
        self.sep = self.vocab["[SEP]"]
        self.cache = {}

    @staticmethod
    def _is_punct(ch):
        cp = ord(ch)
        if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
            return True      # ASCII punctuation, as BERT defines it
        return unicodedata.category(ch).startswith("P")

    def _basic(self, text):
        text = unicodedata.normalize("NFD", text.lower())
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        out = []
        for w in text.split():
            cur = ""
            for ch in w:
                if self._is_punct(ch):
                    if cur:
                        out.append(cur)
                    out.append(ch)
                    cur = ""
                else:
                    cur += ch
            if cur:
                out.append(cur)
        return out

    def _wordpiece(self, w):
        if w in self.cache:
            return self.cache[w]
        if len(w) > self.MAX_WORD_CHARS:
            return [self.unk]
        ids, start = [], 0
        while start < len(w):
            end, cur = len(w), None
            while start < end:
                sub = w[start:end] if start == 0 else "##" + w[start:end]
                if sub in self.vocab:
                    cur = self.vocab[sub]
                    break
                end -= 1
            if cur is None:
                ids = [self.unk]
                break
            ids.append(cur)
            start = end
        self.cache[w] = ids
        return ids

    def encode(self, text, maxlen):
        ids = [self.cls]
        for w in self._basic(text):
            ids.extend(self._wordpiece(w))
        return ids[:maxlen - 1] + [self.sep]


class SPMUnigram:
    """Pure-Python SentencePiece Unigram Viterbi tokenizer (standard library only).
    Supports multilingual XLM-R / E5 models (English + Hinglish + Devanagari Hindi) without
    requiring sentencepiece or transformers at run time."""

    MAX_PIECE_LEN = 24

    def __init__(self, vocab_path):
        with open(vocab_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        self.bos = int(meta["bos_id"])
        self.eos = int(meta["eos_id"])
        self.unk = int(meta["unk_id"])
        self.prefix = meta.get("prefix", "")
        pieces = meta["pieces"]
        scores = meta["scores"]
        self.piece_map = {p: (i, float(sc)) for i, (p, sc) in enumerate(zip(pieces, scores)) if i >= 4}
        self.cache = {}

    def encode(self, text, maxlen):
        full = self.prefix + text
        if full in self.cache:
            return self.cache[full][:maxlen - 1] + [self.eos]
        norm = unicodedata.normalize("NFKC", full)
        norm = re.sub(r"\s+", " ", norm.strip())
        if not norm:
            return [self.bos, self.eos]
        s = "\u2581" + norm.replace(" ", "\u2581")
        n = len(s)
        best_score = [-1e18] * (n + 1)
        best_prev = [0] * (n + 1)
        best_id = [self.unk] * (n + 1)
        best_score[0] = 0.0
        pm = self.piece_map
        max_len = self.MAX_PIECE_LEN
        for i in range(n):
            sc_i = best_score[i]
            if sc_i <= -1e17:
                continue
            matched = False
            lim = min(n, i + max_len)
            for j in range(i + 1, lim + 1):
                ent = pm.get(s[i:j])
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
                    best_id[i + 1] = self.unk
        ids = []
        pos = n
        while pos > 0:
            ids.append(best_id[pos])
            pos = best_prev[pos]
        ids.reverse()
        out = [self.bos]
        for tid in ids:
            if tid == self.unk and out and out[-1] == self.unk:
                continue
            out.append(tid)
        self.cache[full] = out
        return out[:maxlen - 1] + [self.eos]


class SlotModel:
    """Optional slot reader: model/slot_model.int8.onnx via onnxruntime.

    Auto-detects tokenizer format from model/labels.json (SentencePiece Unigram for the
    multilingual E5 model, or WordPiece for legacy MiniLM). `ok` is False (rules-only fallback)
    when onnxruntime or numpy is not installed or model files are unavailable."""

    def __init__(self, model_dir=HERE / "model"):
        self.ok = False
        try:
            import numpy as np                 # optional dependency
            import onnxruntime as ort          # optional dependency
        except ImportError:
            return
        try:
            path = model_dir / "slot_model.int8.onnx"
            with open(model_dir / "labels.json", encoding="utf-8") as fh:
                meta = json.load(fh)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1      # low-latency single-thread CPU inference
            opts.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            if meta.get("tokenizer") == "spm_unigram":
                self.tok = SPMUnigram(model_dir / "spm_vocab.json")
            else:
                self.tok = WordPiece(model_dir / "vocab.txt")
        except (OSError, ValueError, KeyError, RuntimeError):
            return                             # missing or unreadable files: rules only
        self.np = np
        self.heads = meta["heads"]
        self.extra_heads = meta.get("extra_heads", [])
        self.labels = meta["labels"]
        self.sizes = meta["sizes"]
        self.maxlen = meta["maxlen"]
        self.cache = {}
        self.prob_cache = {}
        self.extra_cache = {}
        self.ok = True

    def _run(self, words):
        text = " ".join(words)
        if text in self.prob_cache:
            return
        np = self.np
        x = np.array([self.tok.encode(text, self.maxlen)], dtype=np.int64)
        z = self.sess.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0]
        probs, top, o = {}, {}, 0
        for head, n in zip(self.heads, self.sizes):
            logits = z[o:o + n]
            e = np.exp(logits - logits.max())
            p = e / e.sum()
            labels_h = self.labels[head]
            probs[head] = {labels_h[i]: float(p[i]) for i in range(n)}
            j = int(p.argmax())
            value = labels_h[j]
            top[head] = (None if value == "<none>" else value, float(p[j]))
            o += n
        extra = {}
        for idx, name in enumerate(self.extra_heads):
            if o + idx < len(z):
                val = float(z[o + idx])
                extra[name] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, val))))
        self.prob_cache[text] = probs
        self.cache[text] = top
        self.extra_cache[text] = extra

    def predict_probs(self, words):
        """-> {slot: {label: probability}} full softmax posteriors for catalogue-constrained decoding."""
        self._run(words)
        return self.prob_cache[" ".join(words)]

    def predict_extra(self, words):
        """-> {head_name: probability} for auxiliary heads (e.g. 'change', 'closer')."""
        self._run(words)
        return self.extra_cache[" ".join(words)]

    def predict(self, words):
        """-> {slot: (value or None, probability)} for category, colour, size and brand."""
        self._run(words)
        return self.cache[" ".join(words)]


class QwenEscalator:
    """Optional Tier-3 escalation to our fine-tuned Qwen3-4B SFT adapter (Dash10107/agentx-qwen4b-ddp).

    Disabled by default so CPU-only evaluation stays sub-millisecond with zero external calls.
    Enable via AGENT_QWEN_ENDPOINT=<sagemaker-endpoint-name> (AWS SageMaker Real-Time Endpoint)
    to rescue the ~1-2% hardest incomplete requests at finish()."""

    def __init__(self, cat):
        self.endpoint = os.environ.get("AGENT_QWEN_ENDPOINT", "").strip()
        self.region = os.environ.get("AWS_REGION", "us-east-1")
        self.cat = cat
        self.client = None
        self.ok = False
        if not self.endpoint:
            return
        try:
            import boto3  # optional, only when Tier-3 SageMaker endpoint is explicitly configured
            self.client = boto3.client("sagemaker-runtime", region_name=self.region)
            self.ok = True
        except Exception:
            self.ok = False

    def predict_slots(self, words):
        if not self.ok or self.client is None:
            return None
        try:
            payload = json.dumps({"inputs": "Observed prefix: " + " ".join(words)}).encode("utf-8")
            resp = self.client.invoke_endpoint(
                EndpointName=self.endpoint, ContentType="application/json", Body=payload
            )
            raw = resp["Body"].read().decode("utf-8")
            obj = json.loads(raw)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                raw_txt = obj[0].get("generated_text", "")
                obj = json.loads(raw_txt[raw_txt.find("{"):raw_txt.rfind("}") + 1])
            c = obj.get("c")
            if isinstance(c, list) and len(c) >= 4:
                return {"category": c[0], "colour": c[1], "size": c[2], "brand": c[3]}
        except Exception:
            return None
        return None


# --------------------------------------------------------------------------------------
# Expected-value commit rule
#
# At a word that passes the hard guards, committing now earns 0.6 x r if the product is the
# target (r = share of the request still to come) and costs 1.0 if it is not. With p = P(the
# product read now is not the final target), the expected gain beats the expected loss when
# (1 - p) * 0.6 * r > p. The safety margin lambda (EV_LAMBDA) multiplies the loss side: the
# estimate p comes from synthetic data and is a little optimistic on real requests, and a wrong
# commit also loses trust, so the agent asks for a clear margin, not a coin flip.
#
# p and r come from a small MLP ensemble trained OFFLINE (train/train_hazard.py) on prefix
# replays of synthetic requests, calibrated with an isotonic table, stored as plain JSON and
# evaluated here in pure Python, so the rule works without any package.
# --------------------------------------------------------------------------------------

EV_FEATURES = [
    "determined", "has_brand", "has_size", "sizeless", "has_price", "twist", "corr_seen",
    "late_seen", "closer", "closer_strong", "soft_pending", "last_comma", "last_period",
    "last_slot", "last_price", "last_filler", "last_word", "last_closer", "last_cue",
    "since_slot", "since_slot0", "t", "t_sq", "n_slots", "changes", "hindi", "connector",
    "prev_connector", "slot_after_closer", "colour_last",
]
FEATURE_MAX_SINCE_SLOT = 10   # items since the last slot, capped ...
FEATURE_SINCE_SCALE = 5.0     # ... and scaled to about [0, 2]
FEATURE_MAX_WORDS = 40        # words so far, capped ...
FEATURE_WORD_SCALE = 20.0     # ... and scaled to about [0, 2]
FEATURE_MAX_CHANGES = 2       # slots whose value changed, capped
N_FILTER_SLOTS = 5            # category, colour, size, brand, max_price


def ev_features(agent, st, slots, n_words):
    """The 30 prefix features of the EV rule, in EV_FEATURES order. Parser state only: no
    request text, no product ids. Also used offline (train/hazard_data.py) to build training
    data, so training and run time see exactly the same features."""
    s = slots
    lk = st["last_kind"]
    last_tok = st["last_tok"]
    slot_max = max(v for k, v in st["pos"].items() if k != "max_price")
    is_price_num = lk == "num" and st["pos"]["max_price"] >= 0 and st["pos"]["max_price"] >= slot_max
    filled = sum(s[k] is not None for k in SLOTS + ("max_price",))
    since = min(st["items_since_slot"], FEATURE_MAX_SINCE_SLOT)
    t = min(n_words, FEATURE_MAX_WORDS) / FEATURE_WORD_SCALE
    f = {
        "determined": agent._determined(s),
        "has_brand": s["brand"] is not None,
        "has_size": s["size"] is not None,
        "sizeless": s["category"] in agent.cat.sizeless,
        "has_price": s["max_price"] is not None,
        "twist": st["twist"],
        "corr_seen": st["corr_seen"],
        "late_seen": st["late_seen"],
        "closer": st["closer"],
        "closer_strong": st["closer_strong"],
        "soft_pending": st["pending"],
        "last_comma": last_tok == ",",
        "last_period": last_tok in (".", "?", "!"),
        "last_slot": lk in ("cat", "colour", "brand", "size", "weaksize", "catamb")
        or (lk == "num" and not is_price_num),
        "last_price": lk == "pricecue" or is_price_num,
        "last_filler": lk == "filler",
        "last_word": lk == "word",
        "last_closer": lk == "closer",
        "last_cue": lk in ("corr", "late"),
        "since_slot": since / FEATURE_SINCE_SCALE,
        "since_slot0": since == 0,
        "t": t,
        "t_sq": t * t,
        "n_slots": filled / N_FILTER_SLOTS,
        "changes": min(st["changes"], FEATURE_MAX_CHANGES) / FEATURE_MAX_CHANGES,
        "hindi": st["hindi"],
        "connector": last_tok in CONNECTORS,
        "prev_connector": st["prev_tok"] in CONNECTORS,
        "slot_after_closer": st["slot_after_closer"],
        "colour_last": st["pos"]["colour"] == max(st["pos"].values()),
    }
    return [float(f[k]) for k in EV_FEATURES]


def ev_commit(p, r, safe_state, lam, floor):
    """The commit decision. Shared by the agent and the offline sweep (train/lambda_sweep.py)
    so that the analysed rule and the shipped rule cannot drift apart.

    The floor: p may be near 0 only in the structurally safe states (a closing phrase has
    started, or the request's twist is resolved with every slot pinned by the catalogue).
    Anywhere else a trailing correction can still arrive, which happens in 6-10% of such
    prefixes, so p is raised to at least `floor`. Without it the network once extrapolated to
    p = 0 on wording it had never seen and committed just before a correction."""
    if not safe_state:
        p = max(p, floor)
    return (1.0 - p) * SCORE_EARLY_WEIGHT * r > lam * p, p


class Hazard:
    """Pure-Python MLP ensemble (one hidden ReLU layer, two heads) + isotonic calibration.
    __call__(features) -> (p calibrated, r, p raw). `ok` is False if model/hazard.json is
    missing or was trained for other features; the agent then uses the hand-written rules."""

    LOGIT_CLIP = 30.0        # keeps math.exp in range; sigmoid is 0 or 1 to machine precision

    def __init__(self, path=HERE / "model" / "hazard.json", ucb_beta=0.0):
        self.ok = False
        self.ucb_beta = float(ucb_beta)
        try:
            with open(path, encoding="utf-8") as fh:
                m = json.load(fh)
            if m["features"] != EV_FEATURES:
                return
            self.mean, self.std = m["mean"], m["std"]
            self.nets = m["nets"]      # ensemble: list of {W1, b1, wp, bp, wr, br}
            self.iso_x, self.iso_y = m["iso_x"], m["iso_y"]
        except (OSError, ValueError, KeyError):
            return
        self.ok = True

    def _sigmoid(self, a):
        return 1.0 / (1.0 + math.exp(-max(-self.LOGIT_CLIP, min(self.LOGIT_CLIP, a))))

    def __call__(self, x):
        z = [(v - mu) / sd for v, mu, sd in zip(x, self.mean, self.std)]
        ps, rs = [], 0.0
        for net in self.nets:
            h = [max(0.0, b + sum(w * v for w, v in zip(row, z))) for row, b in zip(net["W1"], net["b1"])]
            ps.append(self._sigmoid(net["bp"] + sum(w * v for w, v in zip(net["wp"], h))))
            rs += self._sigmoid(net["br"] + sum(w * v for w, v in zip(net["wr"], h)))
        n = len(ps)
        p_raw, r = sum(ps) / n, rs / n
        p_cal = self.calibrate(p_raw)
        if self.ucb_beta > 0.0 and n > 1:
            p_sd = (sum((v - p_raw) ** 2 for v in ps) / n) ** 0.5
            p_cal = min(1.0, p_cal + self.ucb_beta * p_sd)
        return p_cal, r, p_raw

    def calibrate(self, p):
        """Piecewise-linear isotonic map (binary search over the table)."""
        xs, ys = self.iso_x, self.iso_y
        if p <= xs[0]:
            return ys[0]
        if p >= xs[-1]:
            return ys[-1]
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= p:
                lo = mid
            else:
                hi = mid
        t = (p - xs[lo]) / (xs[hi] - xs[lo]) if xs[hi] > xs[lo] else 0.0
        return ys[lo] + t * (ys[hi] - ys[lo])


# --------------------------------------------------------------------------------------


class Agent:
    """The PS1 agent: start(request_id), observe(word), finish(). See the module docstring."""

    # The EV commit rule's two constants (see ev_commit). lambda = 2.75 is the smallest margin
    # with no wrong commit on dev or on any held-out stress set, and about 0.2 wrong commits per
    # 300 requests on 10,000 synthetic ones; smaller values score more on dev but make wrong
    # commits on held-out data (docs/SOLUTION.md, section 5).
    EV_LAMBDA = float(os.environ.get("AGENT_LAMBDA", "2.75"))
    EV_OPEN_FLOOR = float(os.environ.get("AGENT_FLOOR", "0.05"))
    # Deep-ensemble epistemic uncertainty UCB: raises p by beta * std(ensemble) on OOD states.
    EV_UCB_BETA = float(os.environ.get("AGENT_UCB_BETA", "1.5"))
    # Stretch goal: tunable cap on wasted searches per request (default 0: at most 1 search per
    # request unless a post-commit correction forces verification; >=1 enables early remote-store
    # candidate prefetching via counted tools.search(..., k=10) within the budget).
    MAX_WASTED_SEARCHES = int(os.environ.get("AGENT_MAX_WASTED_SEARCHES", "0"))
    # Switches for the ablation scripts only (train/ablation.py, train/lambda_sweep.py); the
    # defaults are the submitted configuration.
    COMMIT = os.environ.get("AGENT_COMMIT", "1") != "0"     # 0: never commit early
    USE_MODEL = os.environ.get("AGENT_MODEL", "1") != "0"   # 0: ignore the optional slot reader
    POLICY = os.environ.get("AGENT_POLICY", "ev")           # "rules": hand-written commit states
    HAZARD = os.environ.get("AGENT_HAZARD")                 # candidate weights file (offline only)

    def __init__(self, tools, max_wasted_searches=None):
        self.tools = tools
        self.max_wasted_searches = (
            self.MAX_WASTED_SEARCHES if max_wasted_searches is None else max(0, int(max_wasted_searches))
        )
        self.cat = Catalogue()
        self.parser = Parser(self.cat)
        if self.POLICY != "ev":
            self.hazard = None
        else:
            self.hazard = (
                Hazard(Path(self.HAZARD), ucb_beta=self.EV_UCB_BETA)
                if self.HAZARD else Hazard(ucb_beta=self.EV_UCB_BETA)
            )
        if self.hazard is not None and not self.hazard.ok:
            self.hazard = None                 # no usable hazard.json: hand-written rules
        self.model = None
        if self.USE_MODEL:
            m = SlotModel()
            self.model = m if m.ok else None   # no onnxruntime / files: rules only
        qe = QwenEscalator(self.cat)
        self.qwen = qe if qe.ok else None      # optional Tier-3 Qwen3-4B SFT escalation
        self.start(None)

    def start(self, request_id):
        self.words = []
        self.state = None
        self.committed = None       # product id shown to the shopper
        self.cache = {}             # filters -> search hit, within this request
        self.prefetches = []        # list of (filters_dict, hits_list, complete_bool) from early searches
        self.searches_used = 0      # counted searches executed in this request
        self.last_hit = None        # last product returned by tools.search (for demo display)
        self.last_p = None          # calibrated p at the last EV decision (reported as confidence)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _search_filters(slots):
        return {k: slots[k] for k in SLOTS if slots[k] is not None}

    def _relax(self, f):
        """If the parsed filters match no catalogue combination (a misread), drop the least
        reliable slot first (RELAX_ORDER). This is checked against the attribute combinations,
        so it never spends a search. On dev and every stress set it is never needed."""
        def exists(d):
            return bool(self.cat.consistent(d.get("category"), d.get("colour"), d.get("size"),
                                            d.get("brand")))
        cur = dict(f)
        if exists(cur):
            return cur
        for drop in RELAX_ORDER:                 # drop one slot ...
            trial = {k: v for k, v in cur.items() if k != drop}
            if exists(trial):
                return trial
        for drop in RELAX_ORDER:                 # ... or as many as it takes
            cur.pop(drop, None)
            if exists(cur):
                return cur
        return cur

    def _from_prefetch(self, f):
        """If an earlier complete counted search (len(hits) < k) is a superset of filters `f`,
        filter its returned hits locally instead of spending another remote search."""
        for pf, hits, complete in reversed(self.prefetches):
            if not complete:
                continue
            if all(f.get(k) == v for k, v in pf.items()):
                matched = [h for h in hits if all(str(h.get(k, "")).lower() == str(v).lower()
                                                  for k, v in f.items())]
                if matched:
                    return matched[0]
        return None

    def _lookup(self, f, k=1):
        """The only place the agent searches. Cached per request, so a commit and finish() with
        the same filters cost one search in total; also reuses complete early prefetch results."""
        key = tuple(sorted(f.items()))
        if key not in self.cache:
            if k == 1:
                hit = self._from_prefetch(f)
                if hit is not None:
                    self.cache[key] = hit
                    self.last_hit = hit
                    return hit["product_id"]
            hits = self.tools.search("", f, k=k)
            self.searches_used += 1
            if k > 1:
                self.prefetches.append((dict(f), hits, len(hits) < k))
            self.cache[key] = hits[0] if hits else None
        hit = self.cache[key]
        self.last_hit = hit
        return hit["product_id"] if hit else None

    def _maybe_prefetch(self, st, slots):
        """When a wasted-search budget (> 0) is configured, run an early exploratory search
        (k=10) as soon as category + colour are known cleanly, respecting the cap strictly."""
        if self.max_wasted_searches <= 0 or self.committed is not None:
            return
        # Reserve 1 search for commit/finish so wasted = max(0, searches_used - 1) <= budget.
        if self.searches_used >= self.max_wasted_searches:
            return
        if st["hard_pending"] or st["unresolved"] or slots["category"] is None or slots["colour"] is None:
            return
        f = self._relax(self._search_filters(slots))
        key = tuple(sorted(f.items()))
        if key in self.cache or self._from_prefetch(f) is not None:
            return
        self._lookup(f, k=10)

    def _determined(self, slots):
        """True when every unfilled slot is pinned by the catalogue: all attribute combinations
        consistent with the filled slots share one value there, so mentioning it later cannot
        move the cheapest match. (A late constraint can only fill an empty slot.)"""
        c = slots["category"]
        if c is None:
            return False
        cons = self.cat.consistent(c, slots["colour"], slots["size"], slots["brand"])
        if not cons:
            return False
        for idx, k in ((1, "colour"), (2, "size"), (3, "brand")):
            if slots[k] is None and len({x[idx] for x in cons}) > 1:
                return False
        return True

    def _complete(self, slots):
        """Category, colour and (if the category has sizes) size are read, and exist together."""
        c = slots["category"]
        if c is None or slots["colour"] is None:
            return False
        if c not in self.cat.sizeless and slots["size"] is None:
            return False
        return bool(self.cat.consistent(c, slots["colour"], slots["size"], slots["brand"]))

    def _merge(self, st, at_finish=False):
        """The rules' reading, fused with the optional slot reader via catalogue-constrained
        Bayesian posterior decoding whenever the rules are unsure (unknown words, an ambiguous
        category, or a slot still missing at finish()). Asymmetric trust: the reader may fill an
        empty slot or disambiguate cat_guess, but never overrides an exact lexicon reading."""
        slots = dict(st["slots"])
        if self.model is None:
            return slots
        if not (st["unknown"] or st["cat_guess"] or (at_finish and not self._complete(slots))):
            return slots
        dists = self.model.predict_probs(self.words)
        slot_idx = {"category": 0, "colour": 1, "size": 2, "brand": 3}
        for k in SLOTS:
            if not (slots[k] is None or (k == "category" and st["cat_guess"])):
                continue
            dist = dists[k]
            is_cat_tie = (k == "category" and st["cat_guess"])
            # 1. High-confidence unconstrained reading (>= MODEL_FILL_MIN_P): never discard what
            # the user clearly said even if the combination will later be relaxed by _relax().
            best_all_v = max((v for v in dist if v != "<none>"), key=lambda v: dist[v], default=None)
            if best_all_v is not None and dist[best_all_v] >= MODEL_FILL_MIN_P:
                if (not is_cat_tie) or (not st.get("cat_amb")) or (best_all_v in st["cat_amb"]):
                    if best_all_v != slots[k]:
                        slots[k] = best_all_v
                    continue
            # 2. Uncertain reading (< MODEL_FILL_MIN_P): apply catalogue-constrained Bayesian
            # posterior decoding over values consistent with already-known exact slots.
            cons = self.cat.consistent(
                None if k == "category" else slots["category"],
                None if k == "colour" else slots["colour"],
                None if k == "size" else slots["size"],
                None if k == "brand" else slots["brand"],
            )
            feasible = {x[slot_idx[k]] for x in cons if x[slot_idx[k]]}
            if is_cat_tie and st.get("cat_amb"):
                amb_feas = feasible & set(st["cat_amb"])
                if amb_feas:
                    feasible = amb_feas
            cands = [v for v in feasible if v in dist] if feasible else [
                v for v in dist if v != "<none>"
            ]
            if not cands:
                continue
            best_v = max(cands, key=lambda v: dist[v])
            best_raw = dist[best_v]
            mass_feas = sum(dist[v] for v in cands)
            p_none = dist.get("<none>", 0.0)
            required = (k != "brand") and (at_finish or is_cat_tie)
            if required:
                p_cond = best_raw / mass_feas if mass_feas > 0.0 else 0.0
                min_cond = 0.55 if is_cat_tie else 0.65
                accept = best_raw >= 0.25 and p_cond >= min_cond
            else:
                denom = p_none + mass_feas
                p_cond = best_raw / denom if denom > 0.0 else 0.0
                accept = best_raw >= 0.35 and p_cond >= 0.65
            if accept and best_v != slots[k]:
                slots[k] = best_v
        c = slots["category"]
        if (c is not None and slots["size"] is not None
                and slots["size"] not in self.cat.sizes_by_cat.get(c, ())):
            slots["size"] = None
        return slots

    def _eligible(self, st, slots):
        """Hard guards that no estimate can override."""
        if st["hard_pending"] or not self._complete(slots):
            return False                       # a phrase is unfinished, or a slot is missing
        if st["unknown"] or st["cat_guess"] or st["conflict"] or st["fuzzy"]:
            return False                       # the reading itself may be wrong
        return not st["unresolved"]            # a correction is waiting for its new value

    def _should_commit(self, st, slots):
        if self.hazard is None:
            return self._should_commit_rules(st, slots)
        if not self._eligible(st, slots):
            return False
        p, r, _ = self.hazard(ev_features(self, st, slots, len(self.words)))
        safe = st["closer"] or (st["twist"] and self._determined(slots))
        commit, self.last_p = ev_commit(p, r, safe, self.EV_LAMBDA, self.EV_OPEN_FLOOR)
        return commit

    def _should_commit_rules(self, st, slots):
        """Fallback when model/hazard.json is unavailable: commit only in the two states where,
        replaying every dev prefix, the answer never changed afterwards."""
        if st["hard_pending"] or not self._complete(slots):
            return False
        if st["pending"] and not (st["twist"] and not st["unresolved"]):
            return False   # an unfinished price phrase or comma is fine only after the twist
        if st["unresolved"] or st["unknown"] or st["cat_guess"] or st["conflict"] or st["fuzzy"]:
            return False
        if st["slot_after_closer"]:
            return False
        # (a) the closing phrase has started: nothing that changes the answer follows
        if st["closer"] and (st["closer_strong"] or self._determined(slots)):
            return True
        # (b) the request's one twist has been read and every slot is pinned by the catalogue
        return bool(st["twist"] and self._determined(slots))

    def _confidence(self, slots):
        """Reported for analysis only: 1 - p when the EV rule ran at this word, otherwise the
        share of the needed slots read so far, halved (nothing has been checked yet)."""
        if self.last_p is not None:
            return round(1.0 - self.last_p, 2)
        needed = ("category", "colour") + (() if slots["category"] in self.cat.sizeless else ("size",))
        return round(0.5 * sum(slots[k] is not None for k in needed) / len(needed), 2)

    # ---------------------------------------------------------------- API
    def observe(self, word):
        self.words.append(word)
        st = self.parser.parse(self.words)
        self.state = st
        self.last_p = None
        slots = st["slots"]
        if self.COMMIT and self.committed is None and not st["hard_pending"]:
            slots = self._merge(st)
        out = {}
        if self.COMMIT and self.committed is None and self._should_commit(st, slots):
            pid = self._lookup(self._relax(self._search_filters(slots)))
            if pid:
                self.committed = pid
                out["commit"] = pid
        else:
            self._maybe_prefetch(st, slots)
        report = dict(slots)
        report["max_price"] = st["slots"]["max_price"]
        out["filters"] = report
        out["confidence"] = self._confidence(slots)
        return out

    def finish(self):
        if not self.words:
            return self.committed
        st = self.state or self.parser.parse(self.words)
        slots = self._merge(st, at_finish=True)
        # Optional Tier-3 escalation: if a Qwen3-4B endpoint is configured and Tier 1+2 are
        # still incomplete at finish(), consult Qwen3-4B to fill missing slots (asymmetric trust).
        if self.qwen is not None and not self._complete(slots):
            q_slots = self.qwen.predict_slots(self.words)
            if q_slots:
                for k in SLOTS:
                    if slots[k] is None and q_slots.get(k) is not None:
                        slots[k] = q_slots[k]
        pid = self._lookup(self._relax(self._search_filters(slots)))
        return pid or self.committed
