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

## Round-4 audit: gaps found and what changed

Every gap the strict audit caught, with the state before and after the fix. None of the fixes changed
behaviour. A per-request diff of commits, final answers, searches and reported filters (dev and
stress 1–7, with and without the slot reader) found 0 differences, and dev stayed at 45.1 with 0 wrong
commits and 1.00 searches per request.

### Rule compliance

| # | Gap | Severity | Before | After |
| --- | --- | --- | --- | --- |
| 1 | Compliance could not be checked | High | No tests; compliance was only claimed in prose | `tests/test_compliance.py`, 5 stdlib-only tests: an audit hook records every file `agent.py` opens (only `catalogue.csv` and `model/*`); every committed or returned id must come from `tools.search`; exactly one search call site (AST check); no `P####` ids, prices or titles read from the catalogue; dev score 45.1 / 0 wrong / 1.00 searches |
| 2 | Uncounted search in the demo | High | `demo.py` called `search.search()` directly to show the product title, outside `tools.search` and its counter | `demo.py` reads the title from `agent.last_hit`, the hit from the agent's own counted search |
| 3 | A docstring example looked like dev text | Low | A docstring in `agent.py` quoted a dev-style example ("if you have it") | Generalised to a description of the pattern; a scan found only short cue and synonym entries ("as a gift", "pair of jeans") in common with dev |

### Code quality

| # | Gap | Severity | Before | After |
| --- | --- | --- | --- | --- |
| 4 | Stale module docstring | Medium | Described the round-1 rule-based commit policy | Lists the run-time files, the design and the reasoning behind the EV rule and the floor |
| 5 | λ stored in two places | Medium | `model/hazard.json` carried `lambda` and `open_floor` fields that the agent ignored; the sweep script had its own copy of the decision formula | λ and the floor exist only as `EV_LAMBDA` / `EV_OPEN_FLOOR` in `agent.py`; one shared `ev_commit()` is used by the agent and by `train/lambda_sweep.py` |
| 6 | Dead code | Medium | Leftover `_model_agrees` experiment (`AGREE_T`, `CHANGE_T`) and unused variables and state (`kinds`, `price_ctx`, `closer_pos` loop, `tail`, `fuzzy_ok`, `committed_key`, `n_items`, `cat_amb`, `unknown_last`, `n_tokens`); `_merge` returned unused values | All removed; `_merge` returns only the slots; `_edit1` renamed `_edit_distance` |
| 7 | Magic numbers | Medium | Bare literals such as `0.6`, `100`, `50`, `20`, `4`, `3`, `6`, `5` in the parser and commit rule | Named constants: `SCORE_EARLY_WEIGHT`, `PRICE_MIN_VALUE`, `PRICE_MIN_REPORT`, `SIZE_WORD_MAX`, `FUZZY_MIN_LEN`, `FUZZY_COLOUR_MIN_LEN`, `FUZZY_TWO_EDIT_LEN`, `BRAND_FUZZY_MIN_LEN`, `EDIT_FAR`, `MODEL_FILL_MIN_P`, `LOGIT_CLIP` |
| 8 | Error handling | Medium | Broad `except Exception`; files opened without being closed | Narrow types: `(OSError, ValueError, KeyError)`, with `ImportError` handled separately for the optional reader; every file opened in a `with` block |
| 9 | Lint | Low | Two broken line continuations; pyflakes and pycodestyle warnings across scripts | Clean repo-wide; `setup.cfg` sets 120 columns and excludes the starter kit's `evaluate.py` / `search.py` |
| 10 | Superseded scripts | Low | `train/ev_sweep.py`, `plot_sweep.py` and `ev_sweep.{csv,json,html}` left beside the newer sweep | Deleted; `train/lambda_sweep.py` rewritten to do the constrained (≤ 1 wrong per 300) and unconstrained CV selection plus bootstrap; the chart template moved to `train/lambda_sweep_template.html` |

### Reproducibility

| # | Gap | Severity | Before | After |
| --- | --- | --- | --- | --- |
| 11 | Unseeded, nondeterministic training | Medium | `train_hazard.py` shuffled on the GPU without fixed seeds; `train_model.py` had no seed; `assert` used for checks | `train_hazard.py` is deterministic (`torch.use_deterministic_algorithms`, CPU generator for batch order; two runs give bit-identical files); `train_model.py --seed` (default 0); `SystemExit` instead of `assert`; the fp32 model is deleted only once the int8 file exists |
| 12 | No way to verify a reproduction | Medium | Nothing to compare runs or models | `train/compare_logs.py` (behaviour diff of two evaluate logs), `check_hazard_repro.py` (weights, max \|Δp\|, commit flips), `calibration_report.py` (ECE: synthetic 0.011, dev 0.024), `check_slot_model.py` (tokenizer parity 2400/2400, latency, argmax agreement) |
| 13 | Loose requirements | Low | Versions not pinned exactly; Windows-only install notes | `requirements.txt`: no run-time dependencies, optional `onnxruntime==1.32.0` and `numpy==2.5.5`; `requirements-train.txt`: all 64 packages pinned, instructions for both shells |
| 14 | Machine-specific files | Medium | Absolute Windows paths in `train/train_log.txt` and `hazard_log.txt`; `train/train_install.log` committed; no `.gitignore`; 51 MB of regenerable data | Paths scrubbed to `<repo>` / `<home>`; install log deleted; `.gitignore` excludes the venv, caches, the starter zip and regenerable training data; a fresh clone (62 files, 28.3 MB) scores 45.1 on Python 3.9.25 and 3.14.7 |
| 15 | Undisclosed model provenance | Medium | `hazard.json` did not say it predates the final parser fix | Its `trained_on` field and the README state it was trained with an earlier script revision and is not bit-reproducible |

### Honesty of claims

| # | Gap | Severity | Before | After |
| --- | --- | --- | --- | --- |
| 16 | Stale latency figures | Medium | "0.15 ms per word", "3.7 ms per ONNX call" | Re-measured: about 0.2 ms per word (0.23 in the evaluate run), about 4 ms per ONNX call (3.77) |
| 17 | Stale stress claim | Medium | "two fresh stress sets" | "three fresh stress sets": 0.997 / 0.990 / 0.993 accuracy, 0 wrong commits |
| 18 | Stale analysis outputs | Medium | `gap_analysis.txt` and `commit_sim.txt` from an older parser | Regenerated: gap 4.70 points (4.69 from "no closer, no twist"); risk table 250 / 202 / 256 / 80 prefixes |
| 19 | Broken chart reference | Low | `DEMO_SCRIPT.md` pointed to the deleted `ev_sweep.html` | Points to `train/lambda_sweep.html`; all four demo commit points re-verified |
| 20 | Limitations understated | Medium | Assumptions and post-hoc fixes not spelled out | README "Limitations" states the one-twist and closing-phrase assumptions, the stress-6 fix made after scoring, which stress sets were inspected, why λ = 2.75 rather than 1.5, and the overlap between training vocabulary and dev phrasing |
| 21 | No AI-use disclosure | — | Not mentioned | README "Tools used" section naming Claude; one line in `ABSTRACT.md` |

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
