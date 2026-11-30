# Architecture note: a safe anticipatory shopping agent

One file, `agent.py` (1,510 lines, Python standard library), behind the official
`Agent.start / observe / finish` interface. Every `observe(word)` re-reads the whole prefix, decides
whether committing now is worth the risk, and returns the current filters and a confidence. `finish()`
verifies the answer against the complete request.

```mermaid
flowchart LR
    W["word t"] --> P["<b>1 · Incremental parser</b><br/>tokeniser → longest-match lexicon<br/>→ EN/Hindi number grammar → sizes<br/>→ fuzzy match → last-mention-wins slots"]
    P --> S["Parser state<br/>slots · cues · pending phrase<br/>unknown / fuzzy / conflict flags"]
    S -. "unknown word, ambiguous category,<br/>or slot missing at finish" .-> R["<b>3 · Optional MiniLM reader</b><br/>int8 ONNX, fills empty slots only<br/>(p ≥ 0.60, never overrides)"]
    R -.-> S
    S --> G{"Hard guards<br/>complete · nothing pending<br/>no unknown / fuzzy / conflict<br/>no unresolved correction"}
    G -- "fail" --> WAIT["wait for the next word"]
    G -- "pass" --> H["<b>2 · Calibrated EV rule</b><br/>30 state features → 5-MLP ensemble<br/>p = P(product changes), r = share left<br/>isotonic calibration, floor p ≥ 0.05"]
    H --> D{"(1 − p)·0.6·r > λ·p ?<br/>λ = 2.75"}
    D -- "no" --> WAIT
    D -- "yes" --> Q["counted search<br/>search('', filters, k=1)<br/>cached per request"]
    Q --> C["COMMIT product_id"]
    F["finish()"] --> V["re-read full request → same filters?<br/>reuse cached hit : new search"] --> A["final product_id"]
```

## Components

| # | Component | What it does | Why this design |
|---|---|---|---|
| 1 | **Incremental parser** (`Parser`) | ~20 tokens re-parsed per word in about 0.2 ms. Longest-match lexicon from the catalogue vocabulary plus English and Hindi synonyms (*floaters* → sandals, *kaala* → black). Number grammar (*saadhe teen hazaar*, *0.8k*, *forty five hundred*). Catalogue-checked sizes. Fuzzy matching of 1–2 edits that ties to no match. **Last mention wins per slot.** | Corrections and late constraints need no special model: a later value simply replaces an earlier one, and the cue that introduced it is recorded. |
| 2 | **Expected-value commit rule** (`Hazard`, `ev_commit`) | It estimates *p* (the current product is not the final one) and *r* (share of the request still to come), then commits iff the expected gain beats λ times the expected loss. The model is 5 MLPs (30 → 32 → p, r), trained offline on 51,700 prefixes from 20,000 synthetic replays and isotonically calibrated (ECE 0.024 on dev). It ships as JSON and is evaluated in pure Python. | It optimises the competition's own reward instead of a confidence threshold. λ > 1 absorbs miscalibration, the 2.5× wrong-commit penalty and the myopia of a one-step rule. |
| 3 | **Optional slot reader** (`SlotModel`, `WordPiece`) | `all-MiniLM-L6-v2` fine-tuned on 413,673 synthetic prefixes, with four heads (category, colour, size, brand). Exported to int8 ONNX (22 MB), about 4 ms per call, with a pure-Python WordPiece tokenizer. | It helps on unfamiliar wording (0 on dev, +0.1 to +3.9 accuracy points on every other set). It may only *add* information. Letting it override rules or relax a guard caused held-out errors, so both uses were removed. |

**Catalogue structure, not catalogue lookups.** `Catalogue` keeps only vocabularies and the set of
existing `(category, colour, size, brand)` combinations, with no product ids or prices. It is used to:

- validate a reading;
- decide whether an unsaid slot is **pinned** (all consistent combinations agree on it, so a later
  mention cannot move the answer);
- relax a misread without spending a search.

**Products only ever come from the counted `tools.search`.**

**Price never enters the search.** On all 300 dev requests the target is the cheapest product matching
the gold filters, so a budget cap cannot change which product that is. The agent reads and reports
`max_price` but never searches with it, where a misread cap could only empty the result. That gives
one search per request and 0 wasted searches.

## The decision in one line

Commit at word *t* iff the guards pass and

$$(1-p_t)\cdot 0.6\cdot r_t \;>\; \lambda\, p_t \quad\Longleftrightarrow\quad p_t < \frac{0.6\,r_t}{0.6\,r_t+\lambda},\qquad \lambda = 2.75$$

λ was chosen by 5-fold cross-validation on dev, under a budget of at most 1 wrong commit per 300
requests (2.7 was picked in 12 of 15 folds). Outside structurally safe states, where a closing phrase
has started or the twist is resolved with all slots pinned, p is floored at 0.05.

## Requirement → mechanism

| Problem-statement requirement | Where it lives |
|---|---|
| Filters predicted from a partial request, with a confidence that decides commit or wait | `observe()` returns `filters` and `confidence = 1 − p`. `ev_commit()` decides. |
| Early searches, checked against the full request before the answer is final | `_lookup()` at commit time. `finish()` re-parses the full request and reuses the cached hit only if the filters are unchanged. |
| Mid-request corrections and late constraints | Last-mention-wins slots, plus correction and late cues. An *unresolved* correction blocks commits. |
| Hindi–English code-mixed requests (stretch) | Hindi lexicon (colours, categories, fillers), Hindi number grammar (21–49, *sau*, *hazaar*, *saadhe*, *sava*) |
| Tunable limit on wasted searches (stretch) | Structural: at most one search per distinct filter set, cached. λ (`AGENT_LAMBDA`) tunes risk against earliness. |
| Voice demo (stretch) | `demo.py --delay` streams words live, which is ready to sit behind any speech-to-text |

## Compliance boundary (enforced by `tests/test_compliance.py`)

- **Files the agent reads at run time:** `catalogue.csv` (structure only) and files under `model/`. A
  Python audit hook proves it never opens `dev.jsonl` or any request data.
- **Searches:** exactly one search call site (`_lookup`). Every committed or final id must come from a
  counted search, and the search count must equal the harness count.
- **No dev text, product ids or prices in the source.**

**Complexity:** O(prefix length) per word, plus a 30 × 32 MLP ensemble when the guards pass.
**Measured latency** (public dev, 3,987 calls, reader on): mean 0.19 ms, p95 0.90 ms per word.
