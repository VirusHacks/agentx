# Handover note (submission agent)

A handover note for anyone (person or coding agent) picking up this repository: what it is, where it
stands, what was decided and why, and what is still open. Details and evidence live in
[SOLUTION.md](SOLUTION.md); this file is the short version.

## External research evaluation handoff

The [research evaluation bundle](../evaluation/research_comparison/README.md) contains
1,234 requests across six datasets, the original comparison results, failure
diagnostics, and a standalone CPU runner. Read its findings before optimizing
further: the unchanged agent scored 45.07 on public dev but 15.00 (37.5% accuracy)
on the controlled 64-request set due to colour parsing failures. These results
qualify the earlier dev/stress claims below. The bundle includes reproduction
commands and guidance for the next Claude session; no agent/model changes were
made while packaging it.

## Round 5: parser fixes from the research evaluation

Done after the handoff above. Parser only: the commit model, λ = 2.75, the floor, the slot reader,
`evaluate.py`, `search.py` and all data files are unchanged.

### Results, official `evaluate.py` (reader on)

| Dataset | n | Before: accuracy / score | After: accuracy / score | Wrong commits after |
| --- | --- | --- | --- | --- |
| public dev | 300 | 1.000 / 45.1 | 1.000 / **45.1** | 0 |
| prospective (controlled) | 64 | 0.375 / 15.0 | **1.000 / 40.0** | 0 |
| synthetic test | 250 | 0.920 / 36.8 | **1.000 / 40.5** | 0 |
| synthetic stress | 300 | 0.970 / 38.8 | **0.997 / 40.6** | 0 |
| robustness | 256 | 0.961 / 39.7 | **1.000 / 42.9** | 0 |
| paired ambiguity | 64 | 0.969 / 38.8 | **1.000 / 40.7** | 0 |
| our stress-1 … stress-7 | 7 × 300 | 0.987–1.000 / 40.7–41.2 | 0.987–1.000 / 40.9–41.4 | 0 |
| fresh stress, 3 new seeds (never inspected) | 3 × 300 | 0.990 / 0.987 / 0.993; 40.6 / 40.6 / 40.8 | 0.990 / 0.990 / 0.993; 40.9 / 41.0 / 41.2 | 0 |
| fresh synthetic, new seed (never inspected) | 3,000 | 1.000 / 42.8, 1 wrong | 1.000 / 42.8, 1 wrong (the same one) | 1 |

No dataset got worse. Every stress set scores the same or higher (per set: 40.8 → 41.3,
40.7 → 40.9, 41.1 → 41.3, 41.1 → 41.4, 41.2 → 41.4, 40.7 → 41.2, 40.7 → 40.9). The bundle's own runner
(`run_comparison.py`, all six configurations) reproduces these numbers.

### Gaps found and what changed

| # | Gap (root cause) | Before | After | Effect |
| --- | --- | --- | --- | --- |
| 1 | A fuzzy typo reading overwrote a colour the shopper said exactly | "navy … the size must **read** M" → red (one edit); "on second thought **choose**" → chrome → silver (two edits) | A fuzzy reading may fill an empty slot or replace another fuzzy one. It replaces an exact value only as a misspelt correction: a correction cue between them **and** a single edit ("khaki no no, navvy"). An ignored reading still blocks early commits | All 40 controlled-set misses and 14 synthetic-test misses fixed; misspelt corrections in our stress sets still work |
| 2 | "everyday / casual trainers" read as running shoes | "trainers" was always running shoes | A casual qualifier makes it sneakers ("casual trainers", "everyday trainers", "lifestyle sneakers" …); bare "trainers" is still running shoes | 6 synthetic-test misses and the robustness category misses fixed |
| 3 | Hindi numbers 21–49 missing | "chauntees" (34), "chhattees" (36) waist sizes unread | Full romanised Hindi numbers 21–49 with common spellings; they still need a size cue or multiplier, as before | Robustness waist-size misses fixed |
| 4 | Ordinary English triggered the unknown-word guard, so the agent almost never committed early | "together", "include", "made", "exactly", "following" … were "unknown content" | General English and Hindi vocabulary (words that never name an attribute) added to `KNOWN_WORDS`. Real cues added to their lists: price ("price ceiling", "cannot go over", "not exceed", "stay below"), correction ("replace that with", "scratch", "switch to"), late ("one last", "nearly forgot", "another thing") | Early commits now happen on the research sets (robustness 39.7 → 42.9) |
| 5 | Lists joined by the same cue looked like a resolved twist (found while fixing #4) | "size 9 **also include** white **also include** …" counted each "also" as a late-constraint twist. The state looked safe, skipped the 0.05 floor, and committed just before "replace that with …": 31 wrong commits | A late cue makes a twist only if no late cue repeats; a repeated cue is list structure | Back to 0 wrong commits on every set; dev unchanged |
| 6 | Over-eager vocabulary (found on fresh data) | Adding "up" and "back" as ordinary words let commits through on "up ‖ to 8k, no wait, navy" (3 wrong in 3,000) and broke "jet back" → black | Both removed: they sit next to a price cue or a colour typo, and stay "unknown" | Fresh-set wrong commits back to the old 1 in 3,000 |
| 7 | Benchmark files failed the runner's hash check on Windows | `core.autocrlf` rewrote line endings at checkout | `.gitattributes` marks the bundle's datasets, historical results, baseline and checksums `-text` | Runner works from any checkout |

### What to know before relying on these numbers

- The six research sets were used to find these bugs, so they are **development data now**, not a
  clean test. The fresh seeds above are the honest held-out check, and they come from our own
  generator.
- The commit model (`hazard.json`) was trained on the old parser. It was not retrained. Changes 4 and 5
  alter which prefixes reach it, so its calibration on the new parser is unverified beyond the wrong-
  commit checks above.
- Root `catalogue.csv` in this Windows checkout has CRLF line endings (byte-identical to the starter
  zip); the runner expects the LF bytes stored in Git. Run the runner from an LF checkout
  (`git -c core.autocrlf=false clone …`); the data were not modified.
- Public dev uses 301 searches for 300 requests (dev-0137 searches twice). This is unchanged and
  rounds to 1.00.
- SOLUTION.md, ABSTRACT.md and the tables further down this file describe the round-4 state.
  Their dev numbers still hold; the stress figures are now slightly higher.

### Round 5b: two-edit misspelt corrections

Found by an independent check on stress data from a seed neither round had used (556677): the round-5
rule dropped "…casual shoes of Carrafel … my bad, **bakpak**" (two edits from *backpack*), so the
answer stayed sneakers. A fuzzy reading may now replace an exact value with two edits as well, but
only when the correction cue comes directly before it (fillers and punctuation skipped). One-edit
corrections still only need a cue somewhere in between. "read" / "choose" stay protected, because
`KNOWN_WORDS` are never fuzzy-matched.

| Dataset | Round 5 | Round 5b |
| --- | --- | --- |
| dev, the six research sets, stress-1…7 | as above | identical (accuracy, score, wrong commits) |
| fresh stress, seed 556677 | 0.980 / 40.7 | **0.983 / 40.8** |
| fresh stress, seeds 918273, 314159, 424242, 135791, 802020, 667788 | 0.993–1.000 / 40.9–41.6 | identical |
| fresh synthetic 3,000, seed 271828 / 999331 | 3 / 6 wrong commits | the same 3 / 6 |

All seven fresh stress sets have 0 wrong commits. The 3,000-request synthetic sets show 1–2 wrong
commits per 1,000 under both versions. They are real agent errors, not bad labels: each one commits
before a late brand or colour change ("Zentrail brand or rather Urbanyx"). Every target in every dataset
equals the cheapest product matching its gold filters.

### Round 5c: retraining the commit model (not adopted)

The commit model was retrained on the new parser three ways: synthetic only; plus four research
sets; plus those sets weighted 5×. Prospective-64, dev, stress-1…7 and six fresh seeds were held out,
and each candidate was swept over λ = 2.75–4.0. **None beat the shipped model.** At λ = 2.75 the
shipped model is the only one with dev 45.1 and 0 wrong commits on dev, every research set and every
stress set, with 4 wrong commits in 9,000 fresh synthetic requests. Training on the research sets
raised scores on those sets but added wrong commits on unseen stress sets (2) and fresh data (up to
17 in 9,000). Details: [train/retrain_round5.md](../train/retrain_round5.md). Kept tooling:
`train_hazard.py --extra`, and `AGENT_HAZARD=path` to evaluate a candidate offline.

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

## Score journey: from 20 to 45.1

How the dev score moved through the project: the gap at each stage, what was changed, and the result.
All rows use 1.00 searches per request. Sources: `train/ablation_results.md`,
`train/lambda_sweep_results.md`, `train/gap_analysis.txt`, SOLUTION.md §1, §5, §6 and §8.

| Stage | Gap at this stage | Before | Change made | After (dev score / wrong / earliness) |
| --- | --- | --- | --- | --- |
| Starter kit | — | — | Baseline agent from the kit | **20.0** / 0 / 0.0% (accuracy 0.527) |
| Phase 0: data analysis | Baseline fails 142 of 300 requests: category synonyms (91), sizes in words (65), prices in words or k-notation (64), corrections (29), colour synonyms (19), Hindi (13). Overlapping causes | 1.53 searches per request; price cap sent to search | Found that the target is always the cheapest match (300/300), so `max_price` never changes the answer: one cached search, no price in the search | Design fixed: 1.00 searches per request |
| Round 1a: parser | Wrong readings on those 142 requests | Keyword matching | Incremental parser: longest-match lexicon, English/Hindi number grammar, catalogue-checked sizes, fuzzy matching, "last mention wins" for corrections and late constraints | **40.0** / 0 / 0.0% (accuracy 1.000, but commits only at the last word) |
| Round 1b: hand-written commits | No earliness at all: every answer at the last word | Never commits early | Commits in two states shown to be zero-risk on every dev prefix: closing phrase started (250 prefixes, 0 changed), or twist read and all slots pinned (202, 0 changed) | **43.6** / 0 / about 6% |
| Round 1c: parser fixes | Missed safe commits | "bhaiya, dikhao …" read as a closing phrase; "M size" treated as unfinished | Opener not a closer; complete size phrases recognised | **43.8** / 0 / 6.3% (now the fallback if `hazard.json` is missing) |
| Round 2: EV commit rule | 6.0 points to the 49.8 ceiling; most of it in prefixes where everything is read but a correction could still come (256 prefixes, 15 changed later) | Fixed yes/no rules | Calibrated 5-MLP ensemble estimates p (answer still changes) and r (share left); commit iff `(1 − p)·0.6·r > λ·p`; hard guards; floor p ≥ 0.05 outside safe states; robustness fixes from stress sets | **45.1** / 0 / 8.5% at λ = 2.75 |
| Round 3: λ sweep | Could a lower margin score more? | λ = 2.75 | Swept λ from 3.0 to 0.5 with CV and bootstrap. λ = 2.5 → 46.1 with 1 wrong; λ = 1.5 → 48.3 with 9 wrong (the maximum); on new wording λ = 1.5 gains nothing (−0.1) | Kept **45.1** / 0 / 8.5%: the lowest λ with 0 wrong commits on dev and every stress set |
| Round 4: audit | Code quality, reproducibility, honesty of claims (table below) | — | Cleanup only, behaviour proven identical | **45.1** / 0 / 8.5% (unchanged by design) |

The submitted score is **45.1**, not 45.6.

### The gap that remains (45.1 → 49.8 ceiling)

The ceiling assumes every answer is right and each commit happens at the request's `earliest` word.
The agent reaches 8.5% earliness; the oracle reaches 16.3%. The 4.70 missing points break down as:

| Cause at the oracle's word | Requests | Points lost | Why not taken |
| --- | --- | --- | --- |
| Everything read and pinned, but no closing phrase and no twist yet | 108 | **4.69** | A correction may still come, and nothing in the prefix says which requests will get one. Taking these points means wrong commits (λ = 1.5 gets +3.2 on dev at 9 wrong) |
| A needed slot not read yet | 9 | 0.39 | The product is not known yet |
| Brand still open (not said, not pinned by the catalogue) | 8 | 0.28 | A brand could still arrive and change the answer |
| Other (phrase or price pending) | 7 | 0.20 | Hard guards: an unfinished phrase |

Each request has one cause. The rows add to 5.51, more than the net 4.70, because in some requests the
agent commits before the labelled `earliest` word, which offsets part of the loss (`train/gap_analysis.py`
counts only positive gaps per cause).

Options still open: the retrained deterministic commit model scores **46.4** with 0 wrong commits (see
Open decisions).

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
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl    # expect SCORE 45.1, 0 wrong
python -m unittest discover tests                           # compliance tests
python demo.py --delay 0.35 "Loomsy white dress size M not more than one thousand five hundred"
```

Training and analysis scripts live in `train/`. They need the pinned environment in
`requirements-train.txt`; see "Reproduce" in SOLUTION.md.

## Map

| Path | What |
| --- | --- |
| `agent.py` | The agent: parser, commit rule, optional slot reader |
| `model/` | `hazard.json` (commit model), slot-reader ONNX, vocab, labels |
| `tests/test_compliance.py` | Rule-compliance and score tests |
| `train/` | Data generation, training, sweeps, ablations, analysis scripts and their outputs |
| `docs/SOLUTION.md` | Full write-up with evidence |
| `ABSTRACT.md`, `docs/DEMO_SCRIPT.md` | Submission abstract and 3-minute demo script |
| `evaluate.py`, `search.py`, `catalogue.csv`, `dev.jsonl` | Starter kit (unmodified) |
