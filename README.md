# AgentX — Knowing When You Can't Be Wrong Yet

**Techfest IIT Bombay 2026–27 · AgentX Challenge 1: Anticipatory Commerce**

A streaming shopping agent that reads a request one word at a time, predicts the shopper's filters,
searches early, and commits to a product **as soon as the guess can no longer be overturned, and never
before**. It is pure Python (standard library), runs on CPU at about 0.2 ms per word, and makes no API calls.

| | Public dev (official `evaluate.py`) | 9,900 fresh, never-seen requests |
|---|---|---|
| **Score** | **45.3** (starter baseline 20.0) | 41.3 – 43.0 per set (baseline 4.7 – 11.9) |
| **Accuracy** | **100%** (baseline 52.7%) | **99.96%** (9,896 / 9,900) |
| **Wrong commits** | **0** | 0 on held-out wording (900 reqs) · 0.40 per 300 on synthetic |
| **Searches / request** | **1.00**, 0 wasted (tunable cap) | 1.00 |

**Contents:**

1. [The problem](#1-the-problem)
2. [Results](#2-results)
3. [Quick start](#3-quick-start)
4. [Architecture](#4-architecture)
5. [Data and training](#5-data-and-training)
6. [Evaluation methodology](#6-evaluation-methodology)
7. [How we got here](#7-how-we-got-here-and-why)
8. [Limitations](#8-limitations-and-future-work)
9. [Repository layout](#9-repository-layout)
10. [Deliverables](#10-submission-deliverables)

---

## 1. The problem

A shopper types or says *"I want Strydo running shoes in white, size nine, sorry, I meant size ten…"*.
The words arrive one at a time. After each word the agent may **commit**, showing a product right now,
or wait. At the end it must return a final product. The products are 1,074 rows over 16 categories,
16 colours, 18 brands and category-specific sizes, and the agent may find them only through a counted
`search` tool.

The official score per request, averaged and multiplied by 100, is:

```text
score = 0.4 · correct  +  0.6 · correct · early_share  −  1.0 · wrong_commits  −  0.02 · min(wasted_searches, 10)
```

Three properties of this objective shape the whole solution:

* **40 is the ceiling of waiting.** A perfect agent that answers only at the last word scores exactly
  40. Every point above 40 comes from correct *anticipation*.
* **Being wrong early is 2.5× worse than being right is good.** One wrong commit (−1.0) erases the
  reward of 2.5 correct answers, so the agent needs calibrated *risk*, not just a good guess.
* **Requests are not monotone.** Mid-request corrections ("black, no wait, white"), late constraints
  ("…oh, and in size M") and Hindi–English code-mixing ("kaala jacket saadhe teen hazaar tak") can
  overturn what was already said.

> So the task is really two ML problems. The first is **perception**: what is the shopper asking for
> so far? The second is **sequential decision-making under uncertainty**: is it safe to act yet?

## 2. Results

### 2.1 Public dev set (300 requests, official evaluator)

| Metric | Starter baseline | **Our agent** |
|---|---:|---:|
| Accuracy | 52.7% | **100%** |
| Wrong commits | 0 | **0** |
| Early share (part of the request still to come at the commit) | 0% | **8.8%** |
| Requests committed early | 0 | **151 / 300** |
| Searches per request (wasted) | 1.53 | **1.00 (0.00)** |
| Latency per word, mean / p95 | — | **0.21 ms / 0.90 ms** |
| Filter accuracy at the last word (category, colour, size, brand, price) | — | **1.00 on every slot** |
| **Score** | 20.0 | **45.3** |

**Robustness by request type** (the problem statement's must-haves):

| Request type | n | Accuracy | Wrong commits | Early share | Score |
|---|---:|---:|---:|---:|---:|
| Mid-request corrections | 55 | 100% | 0 | 14.7% | **48.8** |
| Late constraints | 50 | 100% | 0 | 10.6% | **46.3** |
| Hindi–English code-mixed | 25 | 100% | 0 | 13.2% | **47.9** |
| Plain | 177 | 100% | 0 | 6.4% | 43.8 |

<p align="center"><img src="assets/figures/dev_earliness_by_tag.png" width="760" alt="Earliness on public dev by request type"></p>

Corrections are committed *earliest*. Once a correction is resolved ("…sorry, I meant size ten"), the
request almost never changes again, so the agent can act while the shopper is still talking. The green
bars show the dataset's `earliest` annotation. That annotation waits for the price, whereas our agent
knows the price never changes the answer ([§4.3](#43-the-data-insight-that-removes-the-price-from-search)).
That is why it can be earlier than the annotation on corrections and late constraints.

### 2.2 Generalisation: 12 datasets, 11,134 requests

The dev set is small, and we tuned on it, so we evaluated the final agent on three tiers of data with the
unmodified official evaluator ([`evaluation/final_evaluation/`](evaluation/final_evaluation/)):

1. **Public dev**: 300 requests.
2. **Six research regression sets**: 1,234 requests. These sets found parser bugs, so they are
   *development* data.
3. **Fresh sets generated on 2026-12-01 from seeds never used before**: 3 × 300 *stress* requests,
   whose wording comes from a held-out vocabulary (other synonyms, typos, cues and number formats), and
   3 × 3,000 synthetic requests.

<p align="center"><img src="assets/figures/generalisation_12_datasets.png" width="900" alt="Accuracy and score across 12 datasets"></p>

| Tier | Requests | Accuracy | Wrong commits | Score range |
|---|---:|---:|---:|---|
| Public dev | 300 | 100% | 0 | 45.3 |
| Research regression sets (incl. dev) | 1,234 | **100.00% (1,234)** | 0 | 40.0 – 45.3 |
| **Fresh, held-out-wording stress** | 900 | **99.78% (898)** | **0** | **41.3 – 42.1** |
| **Fresh synthetic** | 9,000 | **99.98%** | 12 (0.40 / 300) | 42.8 – 43.0 |
| Starter baseline on the same fresh sets | 9,900 | 13.0 – 32.0% | 0 | 4.7 – 11.9 |

The agent stays above the 40-point waiting ceiling on every dataset. The Qwen3-4B-distilled multilingual E5 ONNX reader adds up to **+2.67 accuracy points** (+1.06 score points) over the stdlib-only agent on unseen held-out wording, and passes 100% of our adversarial contrastive, negation, zero-shot paraphrase, and Devanagari Hindi tests (`tests/test_adversarial.py`).

### 2.3 Failure analysis: every error, explained

* **All 12 wrong early commits (out of 11,134 requests) share one cause:** a correction that arrives *after
  the request already sounded complete* (0 on public dev, 0 across all 6 research sets, 0 across all 900
  held-out stress requests, 12 on the 9,000 fresh synthetic set = 0.40 per 300, well inside the 1/300 budget).
* **The agent still recovered on all 12.** Every single one ends with the correct final product at `finish()`.
* **Only 4 wrong final answers across all 11,134 requests (99.964% overall accuracy):** two in held-out
  stress (`stress-00192` `"golan"` → gold, `stress-00209` `"kaki"` → khaki/beige) and two in the 9,000 fresh
  synthetic set, all heavy colour typos. Because fuzzy/uncertain readings never trigger commits, **none of
  them caused a wrong commit**.

The full list of failures is in
[`notebooks/15_final_agent_evaluation.ipynb`](notebooks/15_final_agent_evaluation.ipynb) §3.

### 2.4 Cost and latency

| | Our agent | Our Qwen3-4B research agent |
|---|---|---|
| Hardware | 1 CPU core | 1 GPU (T4 class), 3.75 GiB |
| Latency | 0.21 ms per word (7.8 ms when Tier-2 E5 fires) | 8.93 s per request (median) |
| Cost per 1M requests | **under \$0.05** (at \$0.04 per vCPU-hour) | about \$1,300 (T4 on-demand, \$0.526 per hour) |
| Model size | 64.5 MB multilingual E5 int8 ONNX + 114 KB JSON commit model | 4B parameters plus a 126 MB LoRA adapter |
| Final accuracy / score on dev | 100% / **45.3** | 100% / 40.0 |

## 3. Quick start

The only requirement is Python 3.9 or later. Nothing to install.

```bash
python evaluate.py --agent agent.py                                  # → SCORE 45.3
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl  # regenerate the submitted dev output
python -m unittest discover -s tests -v                              # 10 compliance + adversarial tests
python demo.py "I want Strydo running shoes in white, size nine, sorry, I meant size ten"
python demo.py --delay 0.35 "mujhe kaala Urbanyx jacket saadhe teen hazaar tak, M size chahiye"
python demo.py --max-wasted 1 "I want black running shoes from Pacevo size nine under 4000 please"
```

Runtime dependencies ([`requirements.txt`](requirements.txt)): `onnxruntime>=1.16.0` and `numpy>=1.24.0`
enable the SageMaker-trained 12-layer multilingual E5 slot reader (`model/slot_model.int8.onnx`). Without
them, `agent.py` still runs on the Python standard library alone with the same 45.3 dev score.

To rerun the full evaluation and figures:

```bash
pip install -r evaluation/research_comparison/requirements-eval.txt matplotlib pandas nbclient ipykernel
python evaluation/final_evaluation/run_final_evaluation.py   # 12 datasets x 3 configurations, ~2 min
jupyter nbconvert --execute --to notebook --inplace notebooks/15_final_agent_evaluation.ipynb
```

## 4. Architecture

A one-page version is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The complete write-up, with
every ablation, is in [`docs/SOLUTION.md`](docs/SOLUTION.md).

```mermaid
flowchart LR
    W["word t"] --> P["<b>1 · Incremental parser</b><br/>lexicon · number grammar<br/>fuzzy match · last-mention-wins"]
    P --> S["parser state<br/>slots · cues · flags"]
    S -. "unsure" .-> R["<b>3 · MiniLM reader</b><br/>int8 ONNX, fill-only"]
    R -.-> S
    S --> G{"hard guards"}
    G -- fail --> WAIT["wait"]
    G -- pass --> H["<b>2 · calibrated EV rule</b><br/>p = P(product changes)<br/>r = share still to come"]
    H --> D{"(1 − p)·0.6·r > λ·p"}
    D -- no --> WAIT
    D -- yes --> Q["counted search, cached"] --> C["COMMIT"]
    F["finish()"] --> V["re-read full request<br/>verify / re-search"] --> A["final answer"]
```

### 4.1 Perception: an incremental, catalogue-grounded parser

Every word triggers a re-parse of the whole prefix (about 20 tokens, about 0.2 ms):

| Stage | Handles |
|---|---|
| Tokeniser | `₹1,500`, `Rs.`, `0.8k`, `2XL`, `uk8`, `t-shirt`; punctuation kept as boundaries |
| Longest-match lexicon | categories, colours, brands and cues in English and Hindi. Compounds resolve by longest match (*running sneakers* → running shoes, *navy blue* → navy, *floaters* → sandals, *kaala* → black) |
| Number grammar | *forty five hundred*, *pandrah sau*, *saadhe teen hazaar*, *sava do hazaar*, Hindi 21–49 (*chauntees*); values of 100 or more are prices, small values next to a size cue are sizes |
| Size validation | a size is accepted only if the category has it (shoe sizes vs S–XXL vs waist sizes) |
| Fuzzy matching | 1 edit (2 edits for long words), checked against catalogue vocabularies; a tie means no match |
| **Last mention wins, per slot** | corrections and late constraints with no special model; the cue that introduced a change is recorded as a *twist* |

We used a parser rather than a neural tagger as the backbone because the catalogue is closed (16
categories, 16 colours, 18 brands). Exact matching against it is both more accurate and auditable. In
our research track (§7), a fine-tuned 4B-parameter model reached the same 100% dev accuracy at about
50,000× the inference cost.

### 4.2 Decision: a calibrated expected-value commit rule

The agent first applies **hard guards that no model can override.** No commit is considered while:

* a phrase is unfinished ("under four…");
* a slot is missing;
* a word is unknown, or a reading is ambiguous, conflicting or fuzzy;
* a correction cue has been heard but its new value has not arrived.

When the guards pass, a small learned model estimates two quantities from 30 parser-state features:

* **p** = P(the product read now is *not* the final target);
* **r** = the share of the request still to come. The length is unknown at run time, so r is predicted
  too.

The features cover which slots are filled, whether each unfilled slot is *pinned* by the catalogue
(every consistent product agrees on it), cues seen, closing phrase started, the kind of the last token,
position, and whether Hindi is present.

**The agent commits iff `(1 − p) · 0.6 · r > λ · p`**, that is, when the expected gain beats λ times the
expected loss.

| Design choice | Why |
|---|---|
| 5 MLPs (30 → 32 ReLU → p, r), averaged | small, stable, evaluable in pure Python from `model/hazard.json` (117 kB) |
| Isotonic calibration on held-out synthetic replays | the rule multiplies p by costs, so p must be a real probability (ECE 0.024 on dev) |
| Floor p ≥ 0.05 outside structurally safe states | without it the network once extrapolated to p = 0 on unseen wording, just before a correction |
| Margin λ = 2.75 (well above 1) | absorbs residual miscalibration, the 2.5× penalty asymmetry, and the myopia of a one-step rule |

<p align="center"><img src="assets/figures/commit_decision_trace.png" width="900" alt="Word-by-word commit decision trace"></p>

In this trace the first complete reading ("…white, size nine,") is not committed: p = 0.07 is above
the threshold, because a correction could still come. During "sorry, I meant size" the guards block
everything. At "ten" the correction is resolved and every slot is pinned, so p drops to about 0. The
agent commits with 22% of the request still to come.

### 4.3 The data insight that removes the price from search

Exploratory analysis showed that in **300/300 dev requests the target is the cheapest product matching
the requested filters**. If any product fits under the budget, the cheapest match does too, so a price
cap can never change the answer. The agent therefore reads and reports `max_price` but **never searches
with it**, where a misread cap could only empty the result. That gives one search per request, cached
and reused at `finish()`, and zero wasted searches.

### 4.4 Qwen3-4B-distilled multilingual slot reader (`intfloat/multilingual-e5-small`, int8 ONNX)

Trained on AWS SageMaker (`ml.g5.xlarge`, A10G 24 GB) via [`train/sagemaker/train_e5_distill.py`](train/sagemaker/train_e5_distill.py), distilling our fine-tuned Qwen3-4B SFT adapter (`Dash10107/agentx-qwen4b-ddp`) into a 12-layer multilingual E5 backbone with attention pooling, semantic prototype-initialized cosine heads, and lossless Latin+Devanagari SentencePiece pruning (**64.5 MB int8 ONNX**, **7.8 ms/call** on 1 CPU thread, pure-Python Viterbi tokenizer). It is fused via **catalogue-constrained Bayesian posterior decoding** with **asymmetric trust**: it fills empty slots or disambiguates `cat_guess` when rules are unsure, never overriding an exact rule reading and never relaxing hard safety guards. An optional Tier-3 hook (`AGENT_QWEN_ENDPOINT`) can escalate remaining incomplete edge cases at `finish()` to a SageMaker Qwen3-4B endpoint.

### 4.5 Compliance

[`tests/test_compliance.py`](tests/test_compliance.py) checks these properties mechanically:

* A Python audit hook proves the agent opens only `catalogue.csv` (vocabularies and valid attribute
  combinations, with no ids or prices kept) and `model/*`. It never opens `dev.jsonl` or any request
  data.
* Every committed or final product id came from a **counted** `tools.search` call.
* There is exactly one search call site.
* No dev text, product ids or prices appear in the source.

## 5. Data and training

| Model | Training data | Compute | Validation |
|---|---|---|---|
| EV commit model (`model/hazard.json`) | 51,700 eligible prefixes replayed from 20,000 synthetic requests. Correction and late rates 17.5% / 17.0%, matching dev's 18.3% / 16.7%. Plus 6,000 requests for isotonic calibration. | CPU/GPU, minutes | ECE 0.011 on synthetic, 0.024 on dev. λ by 5-fold CV on dev. |
| Slot reader (`model/slot_model.int8.onnx`) | 413,673 prefixes from 30,000 synthetic requests | RTX 4060 laptop GPU, 2 epochs × 3 min, 931 MiB | per-prefix accuracy: category 0.999, colour 0.992, size 0.989, brand 0.989 |

**The synthetic generator** ([`train/gen_synthetic.py`](train/gen_synthetic.py)) is built from the
catalogue and never from dev text. It has two vocabulary splits: *train* wording, and held-out *stress*
wording (other synonyms, typos, cues, closing phrases and number formats) used only for evaluation. Dev
was never used as training data. Every generation is seeded, so all results are reproducible (see
[`docs/SOLUTION.md` §9](docs/SOLUTION.md)).

**Calibration of p on data it was not fitted on:**

| Replay | Eligible prefixes | ECE | Lowest-p bin: observed change rate |
|---|---:|---:|---:|
| Synthetic (4,000 requests) | 10,332 | 0.011 | 0.00% |
| **Public dev** | 1,032 | 0.024 | **0%** |
| Stress-4 | 344 | 0.016 | 0% |

## 6. Evaluation methodology

* **Only the official harness.** `evaluate.py`, `search.py`, `catalogue.csv` and `dev.jsonl` are the
  unmodified starter-kit files. Every number in this README comes from `evaluate.py` or from its
  per-request logs.
* **Honest data tiers.** We separate data that influenced development (dev, the six research sets,
  stress-1 to stress-4) from data that never did: stress-5 to stress-7, and the 9,900 fresh requests
  generated for the final evaluation, with seeds asserted unused in
  [`run_final_evaluation.py`](evaluation/final_evaluation/run_final_evaluation.py).
* **Ablations, not only the headline.** Each component was switched off in turn
  ([`train/ablation_results.md`](train/ablation_results.md)):

| Configuration | Dev score | Dev wrong | Dev early share | Held-out stress-5/6/7 score |
|---|---:|---:|---:|---|
| Starter baseline | 20.0 | 0 | 0.0% | 4.2 / 5.6 / 4.2 |
| Parser only, commit at the last word | 40.0 | 0 | 0.0% | 39.9 / 39.9 / 40.0 |
| + hand-written zero-risk commit states | 43.8 | 0 | 6.3% | 41.4 / 41.6 / 41.4 |
| + EV rule + UCB, λ = 2.5 | 45.9 | **1** | 10.5% | 41.6 / 41.3 / 41.6 (1 wrong) |
| **+ EV rule + UCB (β = 1.5), λ = 2.75 (submitted)** | **45.3** | **0** | **8.8%** | **41.6 / 41.6 / 41.5** (0 wrong) |
| Submitted, standard library only | 45.3 | 0 | 8.8% | 41.0 / 41.2 / 41.3 |

* **Uncertainty, not point estimates.** λ was chosen by cross-validation under a wrong-commit budget,
  and alternatives were compared with a paired bootstrap of 10,000 resamples (§7.4).
* **Reproducibility.** The commit-model training is bit-for-bit reproducible: two runs give 0 different
  decisions out of 11,364. Refactors were checked with behaviour diffs on every dataset
  ([`train/compare_logs.py`](train/compare_logs.py)).

## 7. How we got here (and why)

> In ML the *why* matters as much as the score. This section is the path: what we tried, what each
> experiment taught us, and which decisions those lessons forced.

<p align="center"><img src="assets/figures/score_journey.png" width="900" alt="Score journey from 20 to 45.1"></p>

### 7.1 Understand the environment before choosing a model (Notebook 00)

The exploratory analysis ([`notebooks/00_data_eda.ipynb`](notebooks/00_data_eda.ipynb),
[`analysis.py`](analysis.py)) produced the facts that framed everything else:

* The **baseline fails 142 of 300 requests.** The causes are category synonyms (91), sizes in words
  (65), prices in words or k-notation (64), corrections (29), colour synonyms (19) and Hindi (13).
  This is a **perception** failure first.
* The **target is always the cheapest match**, and dropping `max_price` never changes the answer
  (300/300). This led to one search per request with no price in the search.
* An oracle that commits at each request's annotated `earliest` word scores **49.8**. So the whole
  prize above 40 is about 10 points of **anticipation**, and 102 of 300 requests have no early
  opportunity at all.

### 7.2 Research track: scaling up model capacity (Notebooks 01–14)

We explored the model space systematically. Each notebook asked one question. All notebooks are in
[`notebooks/`](notebooks/), and the full record is
[`research/qwen_fusion/docs/RESEARCH_HANDOVER.md`](research/qwen_fusion/docs/RESEARCH_HANDOVER.md).

| NB | Question | Method | Key result | Lesson |
|---|---|---|---|---|
| 01 | How far do rules go? | symbolic online reader | 100% dev accuracy (final-only) | strong, but tuned on dev, so retrospective |
| 02 | Can we get more data? | template generator, 2,300 requests | 88.4% test / 86.7% stress | synthetic ≠ real; group paraphrases in splits |
| 03–04 | Learn perception? | BM25, char-TF-IDF + LR, entity extraction | up to 96% category; size 94.8 → 99.6% | classical models help per attribute |
| 05 | Track revisions? | explicit state machine | 95.6% test / 90% stress | corrections need explicit state |
| 06 | Forecast the future intent? | per-attribute forecasting | AUROC 95% (category) but **64.8% (revision)** | *whether a correction is coming* is nearly unpredictable |
| 07 | Search or commit early? | XGBoost controllers, fixed gates | 39.2 vs 39.2 (waiting) | learned gates do not beat waiting |
| 08 | Learn the policy with RL? | fitted Q-iteration, Double DQN (28k transitions) | 39.0 / 39.1 vs 39.2 | too few safe commit examples; offline RL does not help |
| 08B | Resolve candidates jointly? | counterfactual candidate resolution | 99% dev accuracy, score 39.6 | resolving products beats predicting attributes separately |
| 09 | Does it generalise? | new robustness benchmark | **99% dev but 81.6% robustness** | near-perfect dev accuracy hid real failures |
| 10A/B | Multilingual neural perception? | DistilBERT multitask + expert fusion | 100% dev, 85.9% robustness, score 39.9 | fusion helps; neural slots alone are weak (joint 18.8%) |
| 11 | Semantic understanding with an SLM? | **Qwen3-4B, QLoRA** (NF4, r = 16, 6k examples, 2 × T4 DDP) | 95.3% robustness, 98.4% paired | big semantic gain, but forecasting the final intent: 16.8% exact |
| 12A/B | Model the future explicitly? | Markov, kNN, GRU and Transformer world models | about 30% joint future coverage | the future of a request is not learnable from prefixes |
| 13 | Plan search and commit with value estimates? | candidate-aware planner | **2–15 wrong commits** per held-out set | learned commitment did not generalise |
| 14 | Integrate the best of it | Qwen + symbolic fusion, WAIT policy | **100% dev, score 40.0**, 8.9 s per request | the waiting ceiling: accuracy solved, anticipation not |

**What the research track established:** final accuracy is solvable, even by a very large model, but
*every learned attempt at early commitment either failed to beat waiting or produced wrong commits*.
The bottleneck is not perception. It is **knowing when it is safe to act**.

### 7.3 Submitted track: make the decision problem small and calibrated

The lessons above shaped a different strategy:

1. **Round 1a: make perception exact and cheap (score 40.0).** The catalogue is closed, so we built
   a catalogue-grounded incremental parser. It reached 100% accuracy at the last word, matching the 4B
   model at CPU cost.
2. **Round 1b: find provably safe states (score 43.6, then 43.8).** We replayed every dev prefix and
   recorded whether the answer read there ever changes later
   ([`train/commit_sim.txt`](train/commit_sim.txt)):

   | State at a prefix (reading complete) | Prefixes | Answer changed later |
   |---|---:|---:|
   | closing phrase started | 250 | **0** |
   | twist already read, all slots pinned by the catalogue | 202 | **0** |
   | no twist yet, all slots pinned, no closing phrase | 256 | 15 (5.9%) |
   | an unsaid slot not pinned | 80 | 40 (50%) |

   Committing only in the first two states gives 43.8 with zero risk. It remains the fallback policy.
3. **Round 2: price the remaining risk (score 45.1).** The third row is where the remaining points are,
   but 6% of those prefixes still change. NB 06 had shown that this cannot be predicted from the words,
   so instead of predicting the correction we **priced it**. A calibrated p, an r estimate, and the
   competition's own reward give an expected-value rule (§4.2).
4. **Round 5: robustness from the research benchmark.** The research track's 1,234-request benchmark
   exposed parser gaps. Examples: fuzzy matches overwriting exact colours ("the size must **read** M"
   → red), "casual trainers" read as running shoes, and Hindi 21–49 missing. Fixing them raised the
   controlled set from 37.5% to 100% accuracy, with dev unchanged and no new wrong commits.

### 7.4 Why λ = 2.75, not the highest-scoring λ

<p align="center"><img src="assets/figures/lambda_tradeoff.png" width="760" alt="Risk vs earliness trade-off of lambda"></p>

Lowering λ commits earlier. On dev the score peaks at **48.3 (λ = 1.5) but with 9 wrong commits**. On
stress sets with new wording, that gain disappears while the wrong commits climb. A paired bootstrap
over 10,000 resamples gives these comparisons:

| If the hidden set looks like… | λ = 1.5 | λ = 2.75 | P(λ = 1.5 is better) | Wrong commits per 300 |
|---|---:|---:|---:|---|
| dev (in-sample, optimistic) | 48.3 | 45.1 | 99% | 9 vs 0 |
| stress-5 to 7 (new wording) | 40.7 | 40.9 | **46%** | 2.7 vs 0 |
| synthetic, 10k requests | 43.7 | 42.8 | 82% | 6.1 vs 0.2 |

The extra dev points are in-sample, but the wrong commits are real. The task says *never commit to the
wrong product*, so we chose λ by 5-fold cross-validation **under an explicit budget of at most 1 wrong
commit per 300 requests**. It selected 2.7 in 12 of 15 folds, and 2.7 and 2.75 are identical on dev.

### 7.5 Decisions we rejected, and why

| Tempting option | Why we did not ship it |
|---|---|
| Qwen3-4B fusion as the submission | same 100% accuracy, but score 40 (no safe anticipation), 8.9 s per request and a GPU |
| RL policy (fitted-Q / DDQN) | no improvement over waiting; too few safe-commit examples; offline distribution shift |
| A learned planner for commits | 2–15 wrong commits per held-out set, below waiting on 4 of 6 sets |
| Retraining the commit model on the research sets | higher in-sample scores, but up to 17 wrong commits in 9,000 fresh requests ([`train/retrain_round5.md`](train/retrain_round5.md)) |
| Letting the neural reader override rules or relax guards | caused held-out errors and a wrong commit |
| λ = 1.5 for the highest dev score | 9 wrong commits on dev; no gain on new wording |

## 8. Limitations and future work

* **Corrections after a complete-sounding request** are the one remaining wrong-commit mode (0.37 per
  300 on fresh synthetic data). A larger λ trades earliness for still fewer of them.
* **At most one correction per request** is assumed; it holds on all of dev. Double corrections would
  raise the risk.
* **Closing phrases and cues come from a lexicon.** An unknown closing phrase only costs earliness. An
  unknown correction cue blocks the commit, which is the safe failure.
* **The synthetic generator was written with dev's style in mind**, so the learned parts are not fully
  independent of dev. The held-out-wording stress sets are the cleaner test. Hidden-test performance is
  unknown.
* **Next steps:** retrain the commit model on the final parser (it scores 46.4 on dev with 0 wrong
  commits, but was not swapped in, to keep the validated behaviour); speech-to-text in front of
  `demo.py`; a POMDP view that values *waiting one more word* instead of a myopic rule.

## 9. Repository layout

```text
agent.py                    the submitted agent (standard library only)
model/                      EV commit model (hazard.json) and optional ONNX slot reader
evaluate.py search.py       official starter kit, unmodified
catalogue.csv dev.jsonl     official starter data, unmodified
demo.py                     live word-by-word demo with counted searches
analysis.py                 Phase-0 analysis of the dev set
outputs/                    per-request results on the public dev set (deliverable)
tests/                      rule-compliance tests
train/                      synthetic generator, commit-model and reader training, λ sweep, ablations
evaluation/
  final_evaluation/         final 12-dataset evaluation (runner, summary, logs, fresh data)
  research_comparison/      1,234-request cross-pipeline benchmark and recheck reviews
notebooks/                  research notebooks 00–14 and 15_final_agent_evaluation (+ executed / legacy)
research/qwen_fusion/       Qwen3-4B + symbolic fusion research track (runtime, adapter, reports)
assets/figures/             figures used here and in the video
docs/                       architecture note, full solution write-up, demo script, problem statement
ABSTRACT.md                 submission abstract (under 500 words)
```

## 10. Submission deliverables

| Deliverable | Where |
|---|---|
| Abstract (under 500 words: impact, cost, innovation, build) | [`ABSTRACT.md`](ABSTRACT.md) |
| Three-page technical PDF: architecture, models, results and constraints | [`AgentX technical write-up`](output/pdf/AgentX-Technical-Writeup.pdf) · [editable source and rebuild instructions](docs/writeup/README.md) |
| One-page architecture note | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| 3-minute demo video | script in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) |
| Code repository | this repository |
| Outputs on the public dev set | [`outputs/dev_results.jsonl`](outputs/dev_results.jsonl) |
| Final evaluation and figures | [`notebooks/15_final_agent_evaluation.ipynb`](notebooks/15_final_agent_evaluation.ipynb) |

---

The starter kit and problem statement belong to the organisers, and all brands and products are
fictional. Cloning the research track's weights needs [Git LFS](https://git-lfs.com); the submitted
agent does not. This project was developed with the help of an AI coding assistant (Claude, by
Anthropic). The team directed and reviewed all experiments.
