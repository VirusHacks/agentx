# Architecture note: a safe anticipatory shopping agent

One self-contained file, `agent.py` behind the official `Agent.start / observe / finish` interface, structured as a **3-tier production cascade**. Every `observe(word)` re-reads the prefix, checks safety guards and calibrated expected value, and returns current filters and confidence. `finish()` verifies the final answer against the full request.

```mermaid
flowchart LR
    W["word t"] --> P["<b>Tier 1 · Incremental parser</b><br/>tokeniser · EN/HI/Devanagari lexicon<br/>negation & contrastive · last-mention-wins"]
    P --> S["Parser state<br/>slots · cues · pending<br/>unknown / fuzzy / conflict"]
    S -. "unsure / missing" .-> R["<b>Tier 2 · Multilingual E5 ONNX</b><br/>Qwen3-4B distilled, 12L int8<br/>catalogue-constrained Bayesian decode"]
    R -.-> S
    S --> G{"Hard guards<br/>complete · nothing pending<br/>no unknown / fuzzy / conflict<br/>no unresolved correction"}
    G -- "fail" --> WAIT["wait (optional early k=10 prefetch<br/>within MAX_WASTED_SEARCHES)"]
    G -- "pass" --> H["<b>Calibrated EV + Epistemic UCB</b><br/>30 state features → 5-MLP ensemble<br/>p_eff = p_cal + 1.5·σ_p, floor 0.05"]
    H --> D{"(1 − p_eff)·0.6·r > λ·p_eff ?<br/>λ = 2.75"}
    D -- "no" --> WAIT
    D -- "yes" --> Q["counted search (cached /<br/>prefetch-reused)"] --> C["COMMIT product_id"]
    F["finish()"] --> V["re-read full request<br/>(+ optional Tier-3 Qwen3-4B escalation)"] --> A["final product_id"]
```

## Components

| Tier | Component | What it does | Why this design |
|---|---|---|---|
| 1 | **Incremental parser** (`Parser`) | Re-parses the prefix in ~0.2 ms. Longest-match EN/Hinglish/Devanagari lexicon, number grammar (*saadhe teen hazaar*, *two and a half thousand*, *34 inch waist*), possessive/elongated-typo handling, pre/post-posed negation (`instead of`, `rather than`, `not [the]`, `nahi`), and **last-mention-wins** slot tracking. | Closed catalogue makes exact symbolic matching both fast and auditable; explicit negation + contrastive handling avoids last-mention-wins traps. |
| 2 | **Distilled multilingual encoder** (`SlotModel`, `SPMUnigram`) | `intfloat/multilingual-e5-small` (12 layers, 118M raw) trained on AWS SageMaker A10G (`train/sagemaker/train_e5_distill.py`) with attention pooling, prototype-initialized cosine heads, and Qwen3-4B SFT (`Dash10107/agentx-qwen4b-ddp`) teacher distillation on contrastive, paraphrased, Hinglish, and Devanagari data. Lossless Latin+Devanagari SentencePiece pruning shrinks INT8 ONNX to **64.5 MB** (**7.8 ms/call** on 1 CPU thread, pure-Python Viterbi tokenizer). | Preserves zero-shot multilingual semantics (*noir pullover*, *traditional tunic*, Devanagari) without GPU dependencies at evaluation time. **Catalogue-constrained Bayesian posterior decoding** boosts uncertain predictions using known slots while never overriding exact rules (asymmetric trust). |
| — | **Calibrated EV + Epistemic UCB** (`Hazard`, `ev_commit`) | 5-MLP ensemble (30 → 32 ReLU → $p, r$) reproducibly trained on 20k replays of the final parser on SageMaker A10G, isotonically calibrated on 6k replays, shipped as pure JSON (`model/hazard.json`, 114 KB). Adds ensemble epistemic disagreement ($p_{\text{eff}} = p_{\text{cal}} + 1.5\sigma_p$) to prevent OOD overconfidence. | Optimises the competition's own reward directly. Epistemic UCB cuts out-of-distribution wrong commits sharply while pushing public dev to **45.3** (0 wrong) and fresh held-out stress to **41.3–42.1** (0 wrong). |
| 3 | **Optional Qwen3-4B escalation** (`QwenEscalator`) | Disabled by default (zero network/GPU requirement). When `AGENT_QWEN_ENDPOINT` is configured, escalates only incomplete requests (~1–2%) at `finish()` to our deployed fine-tuned Qwen3-4B SFT adapter. | Preserves sub-ms CPU evaluation while demonstrating a clean production escalation path for long-tail queries. |

## The decision in one line

Commit at word $t$ iff the hard guards pass and

$$(1-p_{\text{eff}})\cdot 0.6\cdot r_t \;>\; \lambda\, p_{\text{eff}}, \qquad p_{\text{eff}} = \min\bigl(1,\; \max(p_{\text{cal}} + \beta\sigma_p,\; p_{\text{floor}})\bigr)$$

with $\lambda = 2.75$, $\beta = 1.5$, and $p_{\text{floor}} = 0.05$ outside structurally safe states (closing phrase started, or twist resolved with all slots pinned by the catalogue).

## Requirement → mechanism

| Problem-statement requirement | Where it lives |
|---|---|
| Partial-request filter prediction + confidence deciding commit/wait | `observe()` returns `filters` and `confidence = 1 − p_eff`; `ev_commit()` decides. |
| Early searches, checked against the full request at `finish()` | Single counted call site `_lookup()`; `finish()` re-parses the full request and verifies/re-searches if slots changed. |
| Mid-request corrections, negations, and late constraints | Last-mention-wins + `is_negated()` (`instead of`, `rather than`, `not`, `nahi`) + `unresolved` guard. |
| Hindi–English code-mixed requests (stretch) | Romanised Hinglish + Devanagari lexicon/grammar + multilingual E5 ONNX encoder. |
| Tunable limit on wasted searches (stretch) | `AGENT_MAX_WASTED_SEARCHES` / `max_wasted_searches` caps early `k=10` prefetching and reuses complete hits locally. |
| Voice demo with STT (stretch) | `demo.py --audio FILE` / `--mic` (Whisper / SpeechRecognition bridge) + `--delay` streaming + `--max-wasted`. |

## Compliance & verification (`tests/test_compliance.py`, `tests/test_adversarial.py`)

- **Runtime audit hook:** verifies `agent.py` opens only `catalogue.csv` (vocabularies + attribute combinations; no ids/prices) and files under `model/`.
- **Single counted search site:** AST check confirms exactly one `self.tools.search` site; every returned/committed product id comes from `tools.search`.
- **10/10 tests pass** (5 compliance + 5 adversarial/contrastive/negation/Devanagari/budget suites).
- **Measured performance:** Public dev **45.25** (100%, 0 wrong, 0.21 ms/word); all 6 research sets **1,234/1,234 (100%)**; 900 fresh held-out stress **99.78% (0 wrong)**; 9,900 fresh total **99.96%**.
