# CONTEXT.md

A handover note for anyone (person or coding agent) picking up this repository: what it is, where it
stands, what was decided and why, and what is still open. Details and evidence live in
[README_SOLUTION.md](README_SOLUTION.md); this file is the short version.

## What this is

Our entry for **AgentX PS1 (anticipatory commerce)**. A shopping request arrives one word at a time.
`agent.py` reads filters (category, colour, size, brand, max_price) as words stream in, commits to a
product early when that is safe, and returns a product in `finish()`. Scoring rewards accuracy and
earliness; a wrong early commit costs 2.5 times a correct answer.

## Current state

| Metric (dev, 300 requests) | Value |
| --- | --- |
| Score | **45.1** (baseline 20.0) |
| Accuracy | 1.000 |
| Wrong commits | 0 |
| Searches per request | 1.00 |
| Latency | about 0.23 ms per word |

Fresh stress sets 5/6/7 (unseen wording): accuracy 0.997 / 0.990 / 0.993, zero wrong commits.
Runs on Python 3.9 and later with the standard library only; `onnxruntime` and `numpy` are optional.

## Hard rules we work under

- Never read `dev.jsonl` or any test data at run time. Run-time files: `catalogue.csv`,
  `model/hazard.json` and, optionally, `model/labels.json`, `model/vocab.txt` and
  `model/slot_model.int8.onnx`.
- Every committed or returned `product_id` comes from `tools.search(...)`. No local product lookup.
- Never hard-code dev phrases.
- Do not modify `evaluate.py`, `search.py` or the data files.
- Never trade wrong commits for earliness.

`tests/test_compliance.py` checks all of these automatically (run-time file opens, id provenance, one
counted search call site, no ids or prices in the code, the dev score).

## How the agent works

1. **Key fact.** On dev, the target is always the cheapest catalogue product matching the filters. So
   a price cap can never change the answer: the agent reads `max_price` but never searches with it,
   and makes exactly one cached search per request.
2. **Incremental parser (pure Python).** It re-parses the prefix on every word. It combines a
   longest-match lexicon, a number grammar (English, digits, Hindi), "last mention wins" per slot,
   correction and late-constraint events, and fuzzy matching for typos. Fuzzy readings may change the
   final answer but can never enable an early commit.
3. **Commit rule.** Hard guards come first: no unfinished phrase, unknown word, category guess,
   conflict, fuzzy reading or unresolved twist. Then an expected-value rule decides: commit iff
   `(1 − p)·0.6·r > λ·p`, where p = chance the answer still changes and r = share of the request
   left. p and r come from a small calibrated MLP ensemble stored in `model/hazard.json` and evaluated
   in pure Python. **λ = 2.75** (`EV_LAMBDA`) and a floor of 0.05 on p outside safe states
   (`EV_OPEN_FLOOR`). If `hazard.json` is missing, hand-written rules take over (dev 43.8).
4. **Optional slot reader.** MiniLM-L6, int8 ONNX, with a pure-Python tokenizer. It only fills empty
   slots or ambiguous categories and never influences commits.

## Key decisions and why

- **λ = 2.75, not lower.** A sweep from 3.0 to 0.5 showed lower margins score more on dev (λ 1.5
  gives 48.3) but make wrong commits (9 on dev). 2.75 is the lowest margin with at most one wrong
  commit per 300 under cross-validation and zero on every held-out set. Full results are in
  `train/lambda_sweep_results.md` and `train/lambda_sweep.html`.
- **The learned reader never touches commits.** Letting it override rules or relax guards caused
  held-out errors, so it was restricted.
- **The shipped `hazard.json` is kept even though it cannot be reproduced bit-for-bit** (see Open
  decisions).

## History

1. **Round 1.** Parser, one-search design, rule-based commit policy, slot reader trained on GPU.
2. **Round 2.** Gap analysis, EV commit rule, late-constraint logic, robustness on stress sets.
3. **Round 3.** Unconstrained λ sweep with CV, bootstrap and plot; the default was left at 2.75.
4. **Round 4.** Strict audit: dead code removed, magic numbers named, narrow exceptions,
   deterministic seeded training scripts, pinned requirements, `.gitignore`, scrubbed logs, compliance
   tests, every number in the docs re-verified, a "Tools used" section added. Behaviour was proven
   identical: a per-request diff of dev and stress 1–7, with and without the reader, found 0
   differences.

## Open decisions and known risks

- **Possible model swap.** A deterministic retrain with today's code (`train/train_hazard.py`)
  scores **46.4 on dev with 0 wrong commits**, and 41.3 / 40.7 / 40.7 with 0 wrong commits on
  stress-5/6/7. It was not adopted because dev had to stay at 45.1 and λ was validated on the old
  model. This is the owner's call.
- The slot reader is close to reproducible but not exactly: it was trained before seeding.
- Unguarded assumptions: at most one twist per request; nothing important after a closing phrase.
- The synthetic training vocabulary overlaps dev's phrasing (disclosed).
- Known misreadings left unfixed to avoid tuning on held-out sets: "piee", "mehron", "thirty four
  inch waist". None has caused a wrong commit.

## Run it

```bash
python evaluate.py --agent agent.py --log results.jsonl    # expect SCORE 45.1, 0 wrong
python -m unittest discover tests                           # compliance tests
python demo.py --delay 0.35 "Loomsy white dress size M not more than one thousand five hundred"
```

Training and analysis scripts live in `train/`. They need the pinned environment in
`requirements-train.txt`; see "Reproduce" in README_SOLUTION.md.

## Map

| Path | What |
| --- | --- |
| `agent.py` | The agent: parser, commit rule, optional slot reader |
| `model/` | `hazard.json` (commit model), slot-reader ONNX, vocab, labels |
| `tests/test_compliance.py` | Rule-compliance and score tests |
| `train/` | Data generation, training, sweeps, ablations, analysis scripts and their outputs |
| `README_SOLUTION.md` | Full write-up with evidence |
| `ABSTRACT.md`, `DEMO_SCRIPT.md` | Submission abstract and 3-minute demo script |
| `evaluate.py`, `search.py`, `catalogue.csv`, `dev.jsonl` | Starter kit (unmodified) |
