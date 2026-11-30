# AgentX — Knowing When You Can't Be Wrong Yet

**Techfest IIT Bombay 2026–27 · AgentX Challenge 1: Anticipatory Commerce**

A streaming shopping agent that reads a request one word at a time, predicts the shopper's filters
(category, colour, size, brand, budget), searches early, and commits to the product **as soon as it is
safe to, and never before**. Runtime is pure Python standard library, with no API calls, and takes under 1 ms per word.

## Results on the public dev set (300 requests, official `evaluate.py`)

| | Starter baseline | **Our agent** |
|---|---:|---:|
| Accuracy | 52.7% | **100%** |
| Wrong commits | 0 | **0** |
| Earliness (share of request remaining at commit) | 0% | **8.5%** (best possible 16.3%) |
| Searches / request (wasted) | 1.53 | **1.00 (0.00)** |
| Latency | — | **0.16 ms / word** (p95 0.79 ms) |
| **Score** | 20.0 | **45.1** |

By request type (the robustness criterion):

| Tag | n | Accuracy | Wrong | Earliness | Score |
|---|---:|---:|---:|---:|---:|
| Mid-request corrections (`correction`) | 55 | 100% | 0 | 14.6% | 48.7 |
| Late constraints (`late_constraint`) | 50 | 100% | 0 | 10.6% | 46.3 |
| Hindi–English (`code_mixed`) | 25 | 100% | 0 | 12.7% | 47.6 |
| Plain | 177 | 100% | 0 | 5.9% | 43.6 |

Beyond dev: **1,232 / 1,234 correct with 0 wrong commits** across six synthetic, stress and paired datasets
([research evaluation](evaluation/research_comparison/README.md)). These sets informed parser fixes, so they
are regression data, not a held-out test. Hidden-test performance is unknown.

Per-request output on the public dev set: [`outputs/dev_results.jsonl`](outputs/dev_results.jsonl).

## Quick start

Python 3.9+. Nothing to install.

```bash
python evaluate.py --agent agent.py                                  # → SCORE 45.1
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl  # regenerate the submitted output
python -m unittest discover -s tests -v                              # rule-compliance tests
python demo.py "I want Strydo running shoes in white, size nine, sorry, I meant size ten"
python demo.py --delay 0.35 "mujhe kaala Urbanyx jacket saadhe teen hazaar tak, M size chahiye"
```

Optional: `pip install onnxruntime==1.32.0 numpy==2.5.5` enables the learned slot reader for unfamiliar
wording. It does not change the dev score.

## How it works

1. **Incremental parser (pure Python).** It re-parses every prefix using a catalogue-derived lexicon (*floaters* →
   sandals, *kaala* → black), a number grammar for English, digits and Hindi, catalogue-checked sizes, fuzzy
   typo matching, and a *last-mention-wins* rule per slot. That rule handles corrections ("black — no wait,
   white"), late constraints and code-mixing.
2. **Calibrated expected-value commit rule.** At each word a small network estimates *p*, the chance that the
   current best product is not the final one, and *r*, the share of the request still to come. It commits only
   when `(1 − p) · 0.6 · r > λ · p`. Hard guards come first: there is no commit while a phrase is unfinished, a word
   is unknown or a reading relies on fuzzy matching. λ = 2.75 was chosen by cross-validation, under a budget of
   one wrong commit per 300 requests. The network was trained on 20,000 synthetic replays, isotonically calibrated,
   and runs in pure Python from `model/hazard.json`.
3. **Optional learned reader.** MiniLM-L6 fine-tuned on 413k synthetic prefixes and exported to int8 ONNX
   (~4 ms/call). It fills only the slots the rules could not read and never overrides them.

The full write-up with ablations, the λ sweep and the evidence is in [`docs/SOLUTION.md`](docs/SOLUTION.md).

## Research track: notebooks 00–14

Alongside the submitted agent we explored a broad model space, from symbolic readers, intent classification,
entity extraction, state tracking and forecasting to offline RL, multilingual transformers, QLoRA fine-tuning of
**Qwen3-4B**, world models and candidate-aware planning. The best of those is a Qwen–symbolic fusion agent:
**100% accuracy, score 40.00** on dev, but with no early commits and a median latency of 8.9 s on GPU. The lightweight
agent above beats it on score, cost and latency, so it is the submission. The Qwen track is kept as a
semantic reference.

- Notebooks 00–14: [`notebooks/`](notebooks/) (index: [`NOTEBOOK_INDEX.md`](research/qwen_fusion/docs/NOTEBOOK_INDEX.md))
- Runtime, LoRA adapter, reports: [`research/qwen_fusion/`](research/qwen_fusion/README.md)

## Repository layout

```text
agent.py                 submitted agent (standard library only)
model/                   commit-rule weights (hazard.json) and optional ONNX slot reader
evaluate.py search.py    official starter kit, unmodified
catalogue.csv dev.jsonl  official starter data, unmodified
demo.py                  live word-by-word demo with counted searches
analysis.py              phase-0 analysis of the dev set
outputs/                 per-request results on the public dev set
tests/                   rule-compliance tests (file access, search counting, dev score)
train/                   synthetic data, commit-model training, λ sweep, ablations, calibration
evaluation/              1,234-request cross-pipeline benchmark and recheck reviews
notebooks/               research notebooks 00–14 (+ executed Kaggle copies, legacy)
research/qwen_fusion/    Qwen3-4B + symbolic fusion research track (Git LFS for weights)
docs/                    problem statement, solution write-up, demo script, handover notes
ABSTRACT.md              submission abstract
```

## Submission deliverables

| Deliverable | Where |
|---|---|
| Abstract (≤ 500 words) | [`ABSTRACT.md`](ABSTRACT.md) |
| 3-minute demo video | script: [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) |
| Code repository | this repository |
| Outputs on the public dev set | [`outputs/dev_results.jsonl`](outputs/dev_results.jsonl) |

## Compliance

The agent opens only `catalogue.csv` (vocabulary and structure, not product IDs) and files under `model/`.
It never reads `dev.jsonl` or any request data, never sees future words, and finds every product through the
counted `search` tool. [`tests/test_compliance.py`](tests/test_compliance.py) enforces all of this.

## Notes

Cloning the research track's weights needs [Git LFS](https://git-lfs.com) (`git lfs install` before cloning).
The submitted agent does not need them. The starter kit and problem statement belong to the organisers. All
brands and products are fictional. Developed with the help of an AI coding assistant (Claude, by Anthropic).
