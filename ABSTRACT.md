# Knowing When You Can't Be Wrong Yet: A Safe Anticipatory Shopping Agent

**Problem.** Shopping requests arrive word by word. The agent should surface the right product before the shopper finishes, but a wrong early commit costs 2.5× a correct answer. The core challenge is estimating risk so commits happen only when the answer can no longer be overturned.

**Build summary.** Fifteen research notebooks explored symbolic parsing, classical ML, forecasting, offline RL, world models, and a QLoRA fine-tuned Qwen3-4B (`Dash10107/agentx-qwen4b-ddp`). Qwen reached 100% dev accuracy but scored 40 (no safe early stopping, 8.9 s/request on GPU). We therefore built a **3-tier production cascade**:

1. **Incremental symbolic parser (Tier 1, stdlib).** Catalogue-grounded lexicon, English/Hindi number grammar (romanised and Devanagari), typo normalization, contrastive/negation handling (`instead of`, `rather than`, `not`, `nahi`), and *last-mention-wins* tracking for corrections and late constraints.
2. **Qwen3-4B-distilled multilingual encoder (Tier 2, 65 MB int8 ONNX).** Trained on AWS SageMaker (`ml.g5.xlarge` A10G) by distilling `Dash10107/agentx-qwen4b-ddp` into a 12-layer `intfloat/multilingual-e5-small` backbone with attention pooling, semantic prototype-initialized cosine heads, and lossless Latin+Devanagari SentencePiece pruning (~7.8 ms/call on 1 CPU thread, pure-Python Viterbi tokenizer). Fused via **catalogue-constrained Bayesian posterior decoding** with asymmetric trust.
3. **Calibrated EV commit rule + epistemic uncertainty.** A reproducibly trained 5-MLP ensemble (`model/hazard.json`, 114 KB JSON) estimates change risk $p$ and remaining share $r$, adds a deep-ensemble epistemic UCB penalty ($p_{\text{eff}} = p_{\text{cal}} + 1.5\sigma_p$), and commits only after hard safety guards when $(1-p_{\text{eff}})\cdot 0.6\cdot r > \lambda\, p_{\text{eff}}$ ($\lambda = 2.75$). An optional Tier-3 SageMaker endpoint hook escalates incomplete edge cases to Qwen3-4B, and `AGENT_MAX_WASTED_SEARCHES` tunes early remote prefetching.

**Results (official evaluator).**
- **Public dev (300):** score **45.3** (baseline 20.0), **100% accuracy**, **0 wrong commits**, 1.00 searches/request, 0.21 ms/word. Corrections (48.8), late constraints (46.3), and code-mixed (47.9): all 100%.
- **All 6 research regression sets:** **1,234 / 1,234 (100%)**, 0 wrong commits.
- **Fresh never-seen seeds (9,900):** **9,896 / 9,900 (99.96%)**. Held-out-wording stress (900): **99.78% accuracy, 0 wrong commits**, scores **41.3–42.1** (E5 adds up to +2.7% accuracy over rules alone). Fresh synthetic (9,000): 99.98%, 12 wrong commits (0.40/300).

**Innovation.** Teacher-student distillation from a 4B SFT LLM into a CPU-deployable multilingual streaming encoder; catalogue-constrained Bayesian decoding; deep-ensemble epistemic UCB stopping under an explicit risk budget; and a tunable wasted-search cap with early prefetch reuse.

**Impact & cost.** Sub-millisecond average streaming latency (0.21 ms/word; 7.8 ms when Tier 2 fires) on a single CPU core costs **under \$0.05 per 1M requests** (vs ~\$1,300 for full Qwen3-4B T4 inference), with zero API calls and full decision explainability.

**Limitations.** Single-correction assumption after resolved twists; hidden-set distribution is unseen.

*Developed with assistance from AI coding tools; the team directed, trained, and verified all experiments.*
