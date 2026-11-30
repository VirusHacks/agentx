# Knowing When You Can't Be Wrong Yet: A Safe Anticipatory Shopping Agent

**Problem.** Requests arrive word by word. The agent should show the right product before the shopper
finishes, but a wrong early commit costs 2.5× a correct answer. The hard part is knowing when a guess can
no longer be overturned.

**Build summary.** Fifteen research notebooks covered symbolic parsing, classical ML, state tracking,
forecasting, offline RL, a multilingual transformer, world models and a QLoRA-tuned Qwen3-4B fused with
rules. Qwen reached 100% accuracy but scored only 40: no learned policy committed early safely.
The submitted agent is pure Python and has three layers:

1. **An incremental parser.** It combines a catalogue lexicon, English/Hindi number grammar, typo
   matching and a *last-mention-wins* slot rule. That rule handles corrections ("black, no wait,
   white"), late constraints and code-mixing uniformly.
2. **A calibrated expected-value commit rule.** An MLP ensemble, trained on 20,000 synthetic replays,
   estimates p, the chance the current product changes, and r, the share of the request left. The agent
   commits only when (1 − p)·0.6·r > λ·p, and only after hard safety guards.
3. **An optional MiniLM reader.** It is int8 ONNX, about 4 ms per call, and fills slots the rules
   cannot read, never overriding them.

**Results (official evaluator).**

- **Public dev:** score **45.1** (baseline 20.0), **100% accuracy**, **0 wrong commits** and 1.00
  searches per request. Corrections, late constraints and Hindi–English: all 100%.
- **Regression sets:** 1,232 of 1,234 correct across six sets.
- **Fresh data from never-used seeds:** 9,891 of 9,900 correct. The 900 requests with held-out wording
  had zero wrong commits. The 9,000 synthetic ones had 11 (0.37 per 300), each a correction arriving
  after the request sounded complete.

**Innovation.**

- *Structural safety first.* A slot is "pinned" when every catalogue combination consistent with what
  has been said agrees on it. Fuzzy, unfinished or unresolved readings can never trigger a commit.
- *Data insight.* The target is always the cheapest match, so the budget never changes the answer. The
  agent never searches with it, and one search per request suffices.
- *A risk budget over the dev score.* λ = 1.5 scores 48.3 on dev, but with 9 wrong commits. λ = 2.75 was
  cross-validated under a budget of one wrong commit per 300 requests.
- *Asymmetric trust.* Neural models may add information, but never overrule the rules or relax a guard.

**Impact.** Showing products mid-sentence shortens voice and chat shopping without showing wrong items.
Every decision is explainable through the filters, p and r.

**Cost estimate.** Inference takes about 0.2 ms per word on one CPU core, under 3 ms per request.
At $0.04 per vCPU-hour, a million requests cost under $0.05. The Qwen route would cost about $1,300 at
T4 on-demand pricing. No API fees, no GPU, a 22 MB model, and minutes of laptop-GPU training: deployable
on-premise or on-device.

**Limitations.** The agent assumes at most one correction per request, and cannot foresee a correction
after a complete-sounding request. Hidden-set performance is unknown.

*Developed with assistance from Claude (Anthropic).*
