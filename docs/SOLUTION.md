# Anticipatory Commerce: solution

Techfest IIT Bombay 2026–27 AgentX, Problem Statement 1.

```bash
python evaluate.py --agent agent.py                      # dev score: 45.1 (standard library only)
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl  # the per-request log submitted with this repo
python -m unittest discover -s tests -v                  # rule-compliance tests (standard library only)
python demo.py "I want Strydo running shoes in white, size nine, sorry, I meant size ten"   # live demo
```

`agent.py` needs nothing but the Python standard library (3.9 or later), including its learned commit rule.
An optional slot reader in `model/` is used when `onnxruntime` and `numpy` are installed; it only helps
with unfamiliar wording and does not change the dev score. `evaluate.py`, `search.py`, `catalogue.csv`
and `dev.jsonl` are byte-identical to the starter kit.

## 1. Results

**Dev, official harness.** Identical on Python 3.9.25 and 3.14.7 without any package, and with the
optional slot reader:

```text
agent               agent.py
requests            300   (dev.jsonl)
accuracy            1.000   (baseline 0.527)
wrong commits       0 in 0 requests
earliness           1.24 words before the end (8.8% of the request, best possible 16.3%)
searches/request    1.00   (wasted 0.00)
latency             0.21 ms/word, p95 0.90 ms
SCORE               45.3   (baseline 20.0)

by tag              n    accuracy  wrong  earliness  score
  code_mixed          25    1.000      0     13.2%    47.9
  correction          55    1.000      0     14.7%    48.8
  late_constraint     50    1.000      0     10.6%    46.3
  plain              177    1.000      0      6.4%    43.8

filters you reported at the last word, vs the gold ones (300 requests):
  category 1.00  colour 1.00  size 1.00  brand 1.00  max_price 1.00
```

**Held-out stress sets.** These are 300 synthetic requests each, generated from the catalogue. Their
wording does not appear in dev or in any training data: other synonyms, typos, cues, closing phrases and
number formats. That makes them deliberately harder than dev. Results for the final configuration, with and
without the optional slot reader:

| set | accuracy (reader / stdlib only) | wrong commits | score (reader) | how it was used |
| --- | --- | --- | --- | --- |
| stress-1 | 0.990 / 0.987 | 0 | — | inspected during development (led to general fixes, §8) |
| stress-2 | 0.987 / 0.980 | 0 | — | inspected during development |
| stress-3 | 1.000 / 0.993 | 0 | — | inspected after a first scoring (§8) |
| stress-4 | 0.993 / 0.990 | 0 | — | inspected during round 2 (§8) |
| stress-5 | 0.997 / 0.993 | 0 | 41.2 | generated after round 2, scored once |
| stress-6 | 0.990 / 0.987 | 0 | 40.7 | generated after round 2, scored once; one bug fixed after scoring (§8) |
| stress-7 | 0.993 / 0.983 | 0 | 40.7 | generated for the margin sweep, scored once |

Stress scores sit near 40–41 rather than 45. These requests have shorter tails after the last needed slot,
and they contain more unknown or misspelt words, which by design block early commits.

**Ablation** (`train/ablation.py`; full output in `train/ablation_results.md`):

| configuration | dev score | dev wrong | dev earliness | stress-5 / 6 / 7 score | stress-5 / 6 / 7 wrong |
| --- | --- | --- | --- | --- | --- |
| starter-kit baseline | 20.0 | 0 | 0.0% | 4.2 / 5.6 / 4.2 | 0 / 0 / 0 |
| rules, no early commit | 40.0 | 0 | 0.0% | 39.9 / 39.9 / 40.0 | 0 / 0 / 0 |
| rules + hand-written commit states (round 1, §6.1) | 43.8 | 0 | 6.3% | 41.4 / 41.6 / 41.4 | 0 / 0 / 0 |
| EV commit rule + UCB, λ = 2.5 | 45.9 | **1** | 10.5% | 41.6 / 41.3 / 41.6 | **0 / 1 / 0** |
| **EV commit rule + UCB (β = 1.5), λ = 2.75 (submitted)** | **45.3** | **0** | **8.8%** | **41.6 / 41.6 / 41.5** | **0 / 0 / 0** |
| EV commit rule + UCB, λ = 3 | 44.4 | 0 | 7.3% | 41.5 / 41.6 / 41.4 | 0 / 0 / 0 |
| submitted, standard library only | 45.3 | 0 | 8.8% | 41.0 / 41.2 / 41.3 | 0 / 0 / 0 |

Every configuration uses 1.00 searches per request. The exception is λ = 2.5 at 1.01, because its wrong
commit forces a re-search at `finish()`.

## 2. Rule compliance

`tests/test_compliance.py` checks this mechanically. It has 5 tests, uses the standard library only, and
passes on Python 3.9 and 3.14.

* **Files the agent reads at run time.** A Python audit hook records them while the agent answers all 300
  dev requests. Only opens made from `agent.py` frames count; loading Python modules does not.

  | file | why |
| --- | --- |
  | `catalogue.csv` | vocabulary and structure only (below) |
  | `model/hazard.json` | weights of the expected-value commit rule (plain JSON) |
  | `model/labels.json`, `model/vocab.txt` | optional slot reader: label names, tokenizer vocabulary |
  | `model/slot_model.int8.onnx` | optional slot reader (opened by onnxruntime, only if installed) |

  Nothing else is opened: no `dev.jsonl`, no stress set, no test data. All paths are relative to `agent.py`.
* **Every product id comes from `tools.search()`.** The test records every id the counted search returns,
  and checks that every commit and every final answer is one of them. `agent.py` has exactly one search
  call site (`Agent._lookup`, verified on the syntax tree), and it does not import `search.py`.
* **No uncounted search.** The test wraps `search.search` and checks that its call count equals the count
  kept by `Tools`. No external search is used, so `record_search` is never needed.
* **No product data in the code.** No product ids or prices appear in `agent.py`. `Catalogue` reads only
  the `category`, `colour`, `size` and `brand` columns. It keeps the vocabularies and the set of
  `(category, colour, size, brand)` combinations that exist; no ids, titles, prices or rows.
* **How `catalogue.csv` is used, and why that is allowed.** The kit's README says: *"read catalogue.csv as
  much as you like to build vocabularies or train models, but at run time look products up through searches
  you count."* The agent uses the catalogue to:
  1. know the brand, colour and category names;
  2. know which sizes each category has;
  3. check that a reading describes a combination that exists, to resolve ambiguous words like "shoes"
     and to relax a misread without spending a search;
  4. decide whether an unsaid slot could still change the answer ("pinned" slots, §6).

  It never chooses a product: the product is always the first hit of `tools.search("", filters, k=1)`.
* **No dev text in the code.** I scanned every string literal in `agent.py` against all dev requests. The
  only matches are short generic cue or synonym entries, such as "as a gift", "not more than", "pair of
  jeans" and "one more thing". No request, clause or sentence from dev is hard-coded. The lexicons come
  from the catalogue vocabulary and general English and Hindi knowledge.

## 3. What the data says (Phase 0, `analysis.py`)

| observation | dev |
| --- | --- |
| target = cheapest product matching the gold filters (`search("", gold, k=1)`) | **300 / 300**, no price ties |
| dropping `max_price` leaves the answer unchanged | **300 / 300** |
| requests with more than one twist (correction + late constraint) | 0 |

Two consequences follow:

* One `search(filters, k=1)` per request is enough.
* **A price cap can never change the answer.** If anything passes the cap, the cheapest match does too.
  The agent reads and reports `max_price` but never sends it to search, where a misread cap could only
  empty the result.

The baseline fails 142 of 300 requests. The causes, which overlap, are category synonyms (91), sizes in
words (65), prices in words or k-notation (64), corrections (29), colour synonyms (19) and Hindi (13).

## 4. Incremental parser (pure standard library)

Each word re-parses the whole prefix, about 20 tokens; that takes 0.2 ms per word on average. The steps:

1. **Tokeniser.** Handles `₹1,500`, `Rs.`, `7,500`, `0.8k`, `2XL`, `uk8` and `t-shirt`, and keeps
   punctuation as boundary tokens.
2. **Longest-match lexicon tagger.** Covers categories, colours, sizes, price cues, correction cues, late
   cues and closing phrases, in English and Hindi. Compounds resolve by longest match: *running sneakers* →
   running shoes, *casual shoes* → sneakers, *navy blue* → navy. A closing phrase may not swallow the
   first word of a longer category phrase (*for running sneakers*).
3. **Number grammar.** Reads English (*forty five hundred*), digits and Hindi (*pandrah sau*, *saadhe teen
   hazaar*, *sava do hazaar*, *das number*).
   * Values of 100 or more are prices.
   * Small values next to *size / UK / waist / number* are sizes.
   * A bare Hindi number counts only next to a multiplier or a size cue.
4. **Sizes.** A size is accepted only if the category has it. *small / sm / med* need a cue or a
   letter-sized category; capital *S / M / L* do not.
5. **Fuzzy matching** against the catalogue vocabularies:
   * one edit;
   * two edits for words of 6+ letters, if the first two letters and the last letter are kept;
   * colour typos down to 3 letters;
   * a tie between two readings means no match.

   **A reading that relies on fuzzy matching can shape the final answer, but it never enables an early
   commit.**
6. **Last mention wins, per slot.** This handles corrections ("black, oops, grey"; "size 8, I mean size
   7"; "shirt … change that to dress") and late constraints without special cases. Correction and late
   cues are still recorded:
   * a cue whose new value has not arrived yet makes the reading *unresolved*, and nothing is committed;
   * a resolved twist is a strong sign that the request will not change again.
7. **One search** with the final filters at `finish()`, reused from the commit if nothing has changed.
   If the reading matches no catalogue combination, the least reliable slot is dropped first (size, brand,
   colour, category). That check runs against the combination set, so no search is wasted. It has never
   been needed on any data set.

## 5. Where the earliness goes (`train/gap_analysis.py`, output in `train/gap_analysis.txt`)

The dev ceiling is 49.8: every answer right, and each commit at the request's `earliest` word. `earliest`
is used only in this offline analysis. The submitted agent reaches 8.5% earliness, against the oracle's
16.3%:

| cause at the oracle word | requests | points lost |
| --- | --- | --- |
| everything read and pinned, but no closing phrase and no twist yet | 108 | **4.69** |
| a needed slot not read yet | 9 | 0.39 |
| brand still open (not said, not pinned by the catalogue) | 8 | 0.28 |
| other (phrase pending, price pending) | 7 | 0.20 |

Almost all of the remaining gap is in prefixes where everything is known but a correction could still
come ("…medium, ‖ below eight hundred. no, change that to large"). Nothing in the prefix tells which
requests will get one, so recovering those points means accepting wrong commits (§6.4).

## 6. Commit policy

### 6.1 Round 1: hand-written zero-risk states (now the fallback)

`train/commit_sim.py` replays every dev prefix and records whether the answer read there changes later
(output in `train/commit_sim.txt`):

| state at a prefix (reading complete, nothing pending) | prefixes | answer changed later |
| --- | --- | --- |
| closing phrase started | 250 | **0** |
| twist already read, all slots pinned by the catalogue | 202 | **0** |
| no twist yet, all slots pinned, no closing phrase | 256 | 15 (5.9%) |
| some unsaid slot not pinned (a missing brand could still arrive) | 80 | 40 (50%) |

Committing only in the first two states scores 43.8 with 0 wrong commits. This is what the agent does if
`model/hazard.json` is missing.

### 6.2 Round 2: calibrated expected value (submitted)

At each word that passes the hard guards, the agent estimates two quantities. The guards are: the reading
is complete, no phrase is unfinished, no word is unknown, no readings conflict, no slot relies on fuzzy
matching, and no correction is waiting for its new value.

* **p** = P(the product read now is not the final target)
* **r** = the share of the request still to come (the length is unknown at run time)

It commits when **(1 − p) · 0.6 · r > λ · p**: the expected gain of committing now beats the expected loss
of a wrong commit by a safety margin λ (`Agent.EV_LAMBDA = 2.75`). The margin is well above 1 for three
reasons:

* p is learnt from synthetic data and is somewhat optimistic on real requests (below);
* the score formula punishes a wrong commit 2.5× harder than it rewards a right answer;
* the myopic rule ignores the option of waiting one more word.

**Features.** There are 30, all from the parser state:

* which slots are filled, and whether every unfilled one is *pinned* by the catalogue. Pinned means all
  combinations consistent with the filled slots share one value there, so a later mention cannot move the
  cheapest match; a late constraint can only fill an empty slot;
* whether a correction or late cue has been seen, and whether a closing phrase has started;
* an unfinished price phrase, and a trailing comma or full stop;
* the kind of the last item: slot, price, filler, or a connector such as *also / and / in / but /
  actually / matlab*;
* items since the last slot, position in the request, slots filled, value changes, and whether Hindi is
  present.

**Estimator.** An ensemble of 5 small MLPs (30 → 32 ReLU → p and r heads), trained offline:

* on 51,700 eligible prefixes replayed from 20,000 synthetic requests, whose correction and
  late-constraint rates match dev (17.5% / 17.0%, against dev's 18.3% / 16.7%);
* with p calibrated by isotonic regression on 6,000 further requests;
* shipped as plain JSON and evaluated in pure Python.

Calibration of the shipped file on data it was not fitted on (`train/calibration_report.py`, output in
`train/calibration_report.txt`):

| replay | eligible prefixes | ECE | lowest-p bin: n / observed | 0.05–0.10 bin: mean p / observed |
| --- | --- | --- | --- | --- |
| synthetic (4,000 requests) | 10,332 | 0.011 | 4,393 / 0.00% | 0.065 / 0.079 |
| **dev** | 1,032 | 0.024 | 400 / **0%** | 0.064 / **0.094** |
| stress-4 | 344 | 0.016 | 135 / 0% | 0.065 / 0.075 |

The estimate is bimodal. The structurally safe states get p ≈ 0. Every other complete prefix sits at
p ≈ 6–10%, which is the chance that a correction is still to come. On dev that bucket is underestimated
(0.064 predicted, 0.094 observed), which is one reason the margin must be well above 1.

**Safety floor.** p may be near 0 only in the structurally safe states: a closing phrase has started, or
the twist is resolved and every slot is pinned. Everywhere else p is raised to at least
`Agent.EV_OPEN_FLOOR = 0.05`. Without the floor, the network once extrapolated to p = 0 on unfamiliar
wording ("… twenty three hundred hold ‖ on, in white") and committed just before a correction.

The agent and the offline sweep share the decision function `ev_commit()`, so the analysed rule and the
shipped rule are the same code.

### 6.3 Why λ = 2.75

Sources: `train/lambda_sweep.py`; output in `train/lambda_sweep_results.md`; chart in
`train/lambda_sweep.html`.

| λ | dev score | dev wrong | stress-5 / 6 / 7 wrong | synthetic wrong per 300 (10,000 requests) |
| --- | --- | --- | --- | --- |
| 3.0 | 44.3 | 0 | 0 / 0 / 0 | 0.09 |
| **2.75** | **45.1** | **0** | **0 / 0 / 0** | **0.21** |
| 2.5 | 46.1 | 1 | 1 / 1 / 0 | 0.63 |
| 2.0 | 47.4 | 6 | 1 / 3 / 0 | 3.39 |
| 1.5 | 48.3 | 9 | 2 / 5 / 1 | 6.12 |
| 1.0 | 46.5 | 17 | 7 / 6 / 2 | 12.39 |

λ = 2.75 is the smallest margin with no wrong commit on dev or on any held-out stress set. It stays well
inside a budget of one wrong commit per 300 requests on 10,000 synthetic ones.

Five-fold cross-validation on dev (3 shuffles), choosing λ on 4 folds under that budget, picks 2.7 in 12 of
15 folds and scores 45.1 held-out. (2.7 and 2.75 behave identically on dev.) The hazard model never sees
dev, so for a fixed λ the dev score is already out-of-sample.

### 6.4 The aggressive alternative, and why it was not chosen

The setting that maximises the dev score is λ = 1.5: **48.3, with 9 wrong commits**. No setting reaches 49
on dev or on any held-out set. Choosing λ by unconstrained dev CV gives 47.7 held-out.

A paired bootstrap over 300-request sets (10,000 resamples) compares it with the submitted λ = 2.75:

| a hidden set that looks like | λ = 1.5 | λ = 2.75 | difference [95% interval] | P(1.5 better) | wrong commits / 300 |
| --- | --- | --- | --- | --- | --- |
| dev (in-sample, optimistic) | 48.3 [45.7, 50.6] | 45.1 [44.2, 46.0] | +3.2 [+0.7, +5.5] | 99% | 9 vs 0 |
| stress-5..7 (new wording) | 40.7 [39.3, 42.0] | 40.9 [40.3, 41.4] | −0.1 [−1.5, +1.0] | 46% | 2.7 vs 0 |
| synthetic 10k | 43.7 [41.6, 45.6] | 42.8 [42.1, 43.4] | +0.9 [−1.2, +2.7] | 82% | 6.1 vs 0.2 |

If the hidden set looks like dev, λ = 1.5 would gain about +2.6 (the CV estimate), at about nine wrong
commits. If its wording is as new as the stress sets, it gains nothing and still makes wrong commits.
λ = 2.75 was chosen because the task's stated priority is never to show the shopper a wrong product, and it
is the lower-variance choice on unknown data.

## 7. Tier-2 multilingual slot reader (Qwen3-4B SFT distilled on AWS SageMaker)

The deployed Tier-2 reader upgrades the earlier MiniLM-L6 prototype to **`intfloat/multilingual-e5-small`**
(12 layers, 118M raw params), trained on AWS SageMaker (`ml.g5.xlarge`, NVIDIA A10G 24 GB) via
`train/sagemaker/train_e5_distill.py` (job `agentx-e5-distill-20261201-021545`, 1,420 s):

* **Data & distillation:** 40,000 catalogue-grounded requests (26k base + 14k augmented with broad unseen
  synonyms, contrastive/negation constructions, Hinglish and Devanagari Hindi) plus Qwen3-4B SFT teacher
  distillation using our fine-tuned adapter (`Dash10107/agentx-qwen4b-ddp`, 576 valid JSON / 301 teacher-verified
  hard examples). Dev is never used for training.
* **Architecture:** Attention pooling + last-token residual over the 12-layer E5 encoder, with semantic
  prototype-initialized cosine slot heads (`category`, `colour`, `size`, `brand`) + auxiliary `change` and
  `closer` heads, trained with differential learning rates (`2.5e-5` encoder, `3e-4` heads) to preserve
  pretrained zero-shot multilingual semantics.
* **Validation accuracy** (46,819 held-out multilingual/contrastive prefixes): `category` 0.9975, `colour`
  0.9930, `size` 0.9911, `brand` 0.9911, `change` 0.9139, `closer` 0.9991.
* **Export:** Lossless Latin+Devanagari SentencePiece vocab pruning (`250,037 → 118,154` pieces, 7/7 exact
  pure-Python Viterbi parity in `SPMUnigram`) → **64.5 MB** dynamic int8 ONNX (`model/slot_model.int8.onnx` +
  `model/spm_vocab.json`), **7.79 ms/call** on 1 CPU thread.
* **Decoding:** Fused via **catalogue-constrained Bayesian posterior decoding** (`Agent._merge`) with strict
  asymmetric trust: fills empty slots or disambiguates `cat_guess` when rules are unsure, never overriding an
  exact lexicon reading and never relaxing hard safety guards. On fresh held-out stress sets it adds **+1.00
  to +2.67 percentage points** of accuracy over stdlib rules alone (up to **+1.07 score points**).

The EV commit ensemble (`model/hazard.json`, 114 KB JSON) was reproducibly retrained in the same SageMaker A10G
job on 20,000 replays of the final parser (52,044 eligible prefixes, isotonic calibration on 6,000, Test Brier
0.0748) and paired with **Deep Ensemble Epistemic UCB** ($p_{\text{eff}} = \min(1, p_{\text{cal}} + 1.5\sigma_p)$).

## 8. Development history (stated plainly)

* **Stress sets that informed changes.**
  * Stress-1 and stress-2 were inspected during round 1. They led to general fixes: fuzzy matching, the
    unknown-word and conflict guards, and glued forms like `uk8`.
  * Stress-3 was held out until the end of round 1, and it **first scored with wrong commits**: 1 with
    rules only, 2 with the reader. The causes were "size **no** 9" being read as a correction cue, and the
    reader lifting a guard. Both were fixed.
  * Stress-4 was scored once at the end of round 1 (0.963, 0 wrong commits). Its errors then motivated the
    round-2 robustness work, so its current 0.993 is not a clean held-out figure.
* **Post-scoring fix on stress-6.** Stress-6 first scored 0.987. One of its errors exposed a general bug:
  in "searching **for running sneakers**", the closing phrase *for running* swallowed *running*, so the
  category read as sneakers. It was fixed after scoring; 0.990 is the post-fix figure. Dev was unchanged.
* **Round-1 score.** Before the expected-value rule, the submission scored 43.6 on dev. Two parser fixes
  raised that to 43.8:
  * an opener such as "bhaiya, dikhao …" was being read as a closing phrase;
  * complete phrases like "M size" were being treated as unfinished.

## 9. Reproduce

All randomness is seeded. Large regenerable files are git-ignored and rebuilt by these commands.

```bash
python -m venv .venv-train && source .venv-train/bin/activate     # Windows: .venv-train\Scripts\activate
pip install -r requirements-train.txt

python analysis.py                                                    # Phase 0 facts
python train/gen_synthetic.py --split train  --n 30000 --out train/data/train.jsonl          # seed 1
python train/gen_synthetic.py --split train  --n 2000 --seed 99 --out train/data/val.jsonl
python train/gen_synthetic.py --split stress --n 300 --seed 2027 --out train/data/stress2.jsonl
#   stress-1, 3..7: --seed 7 (default) / 31337 / 4242 / 55555 / 66666 / 77777
python train/train_model.py --epochs 2 --seed 0                       # optional slot reader (GPU)
python train/hazard_data.py synth --split train --n 20000 --seed 11 --out train/data/hz_train.json
python train/hazard_data.py synth --split train --n 6000  --seed 12 --out train/data/hz_cal.json
python train/hazard_data.py synth --split train --n 4000  --seed 13 --out train/data/hz_test.json
python train/hazard_data.py file --data dev.jsonl --out train/data/hz_dev.json
#   likewise train/data/stress4..7.jsonl -> train/data/hz_s4..7.json
python train/train_hazard.py --out new_hazard.json                    # EV estimator
python train/train_hazard.py --out new_hazard_2.json
python train/check_hazard_repro.py new_hazard_2.json new_hazard.json  # run-to-run check
python train/calibration_report.py
python train/lambda_sweep.py --refresh-finals && python train/plot_lambda_sweep.py
python train/ablation.py && python train/gap_analysis.py && python train/commit_sim.py
```

**What reproduces exactly, and what does not.**

* **Exact:** data generation and replays (fixed seeds).
* **Exact:** `train/train_hazard.py`. Two runs give bit-identical files: max weight difference 0, and 0 of
  11,364 commit decisions differ (`train/check_hazard_repro.py`).
* **Not bit-for-bit: the shipped `model/hazard.json`.** It was trained with an earlier revision of the
  script (GPU-side batch shuffling), on replays made before the final parser fix (§8).
  * Retraining on the final parser gives a model that scores 46.4 on dev with 0 wrong commits, and
    41.3 / 40.7 / 40.7 with 0 wrong commits on stress-5 / 6 / 7.
  * It was **not** swapped in, because that would change the submitted, validated behaviour. It remains
    an option.
* **Close, not bit-for-bit: the slot reader.** It was trained before the seed was fixed. A re-run with
  `--seed 0` matches the original closely: final validation accuracy within 0.0003 on every head, and
  96.7% argmax agreement across 33,820 slot predictions on dev and stress-5 prefixes.
* **Refactoring for this release changed no behaviour.** Commits, final answers, search counts and
  reported filters are unchanged on dev and on all seven stress sets, with and without the slot reader
  (`train/compare_logs.py`).

## 10. Known limitations and risks

* **Earliness is a deliberate trade-off.** About 4.7 dev points sit in prefixes that are complete but
  could still receive a correction; 6–10% of such prefixes do. λ = 2.75 commits there only when much of the
  request is still to come. The expected rate of about 0.2 wrong commits per 300 requests comes from
  synthetic data. It is an estimate, not a guarantee.
* **Assumption: at most one twist per request.** This holds for all 300 dev requests. After a resolved
  correction the agent treats the request as settled, so a hidden set with double corrections would raise
  the wrong-commit rate.
* **Assumption: a closing phrase ends the request.** This holds on dev: "for my brother", "if you have it"
  and "chahiye please" are never followed by a change. A hidden request that adds a constraint after the
  closing phrase, such as "…for my brother, and in blue", would cause a wrong commit. Closing phrases and
  cues come from a lexicon:
  * an unknown closing phrase only costs earliness;
  * an unknown correction cue blocks the commit, because its word is unknown.
* **The synthetic generator's training vocabulary overlaps dev's phrasing.** Its openers, closing phrases
  and cue words were written with dev's style in mind. Dev was never used as training data, but the dev
  scores of the learned parts are therefore not fully independent of dev. The stress sets, which draw most
  of their wording from a held-out vocabulary, are the cleaner test.
* **Some misreadings remain:**
  * double typos: "one piee" reads as the Hindi colour *pile* (yellow); "browwm";
  * words one edit from two vocabularies: "mehron" is close to both *mehroon* (maroon) and the brand
    *Mehrin*;
  * a number-word size with no size cue next to it: "thirty four inch waist".

  These only affect the final answer. Fuzzy and unread slots never enable a commit, so none of them has
  caused a wrong commit on any data set.
* The agent assumes the hidden set uses the same catalogue, as the kit's README states.

## 11. Tools used

This solution was developed with the help of an AI coding assistant (Claude, by Anthropic). It was used for
code generation, analysis scripts, experiment design and documentation, under the direction of the team,
who reviewed and ran all experiments. The agent calls no external search and no LLM at run time. Training
used PyTorch, Hugging Face Transformers, scikit-learn and ONNX Runtime, all offline
(`requirements-train.txt`).

## 12. Files

| path | what it is |
| --- | --- |
| `agent.py` | the agent: tokeniser, lexicon tagger, number grammar, slot state machine, EV commit rule, optional slot reader |
| `outputs/dev_results.jsonl` | `python evaluate.py --agent agent.py --log outputs/dev_results.jsonl` on dev |
| `tests/test_compliance.py` | run-time file access, search provenance and counting, source checks, dev score |
| `analysis.py` | Phase 0 facts and baseline failure modes |
| `demo.py` | streams a request word by word with live filters, state and commit (for the video) |
| `model/hazard.json` | EV estimator (plain JSON, standard library) |
| `model/slot_model.int8.onnx`, `model/vocab.txt`, `model/labels.json` | optional slot reader |
| `train/gen_synthetic.py` | synthetic training and stress requests, with the split vocabulary |
| `train/hazard_data.py`, `train/train_hazard.py`, `train/calibration_report.py`, `train/check_hazard_repro.py` | EV estimator: replays, training, calibration, reproduction check |
| `train/train_model.py`, `train/check_slot_model.py` | slot reader: training, tokenizer parity and latency |
| `train/lambda_sweep.py`, `train/plot_lambda_sweep.py`, `train/lambda_sweep_template.html` | margin sweep, CV, bootstrap, chart |
| `train/ablation.py`, `train/gap_analysis.py`, `train/commit_sim.py`, `train/compare_logs.py` | ablation, gap analysis, round-1 simulator, behaviour-diff check |
| `train/*.md`, `train/*.txt`, `train/*.json`, `train/*.html`, `train/gpu_samples.csv` | generated outputs and logs |
| `train/data/` | stress-1..7, replays and final-answer logs (large regenerable files are git-ignored) |
| `requirements.txt`, `requirements-train.txt`, `setup.cfg`, `.gitignore` | runtime (none), training pins, lint settings |
| `ABSTRACT.md`, `docs/DEMO_SCRIPT.md` | submission abstract and 3-minute video script |
