# Round 5c: retraining the commit model on the new parser and the research datasets

Question: after the round-5 parser fixes, does a commit model (`model/hazard.json`) retrained on the
new parser, with or without the research evaluation sets, beat the shipped one?
**Answer: no. The shipped model is kept.**

**Reproduction note, 2026-11-30 (IST):** the table below preserves the original team's reported
experiment. A macOS arm64 recheck of the shipped model at λ = 2.75 reproduced paired accuracy
63/64 and score 40.0786, rather than the reported 40.7. Three official-evaluator repetitions agreed.
Candidate-model rows were not rerun. See [the evidence](../docs/SUBMISSION_RECHECK.md).

## What was trained

All candidates use `train/train_hazard.py` (deterministic, RTX 4060) on replays rebuilt with the
round-5b parser (`train/hazard_data.py`, seeds 11 / 12 / 13 as before):

* **A**: 20,000 synthetic requests only (the original recipe, new parser).
* **B**: A plus the eligible prefixes of four research sets (`synthetic_test`, `synthetic_stress`,
  `robustness_256`, `paired_64`), via `--extra`.
* **C**: B with those research prefixes repeated 5 times (`--extra-weight 5`).

Held out from every candidate: dev, `prospective_64`, stress-1…7 and six fresh sets generated
with seeds nobody had used (`gen_synthetic.py`: stress split 90001–90003, train split 90004–90006,
3,000 requests each). Each candidate was evaluated at λ = 2.75, 3.0, 3.5 and 4.0 with the official
`evaluate.py` (slot reader on).

## Results (score / wrong commits)

Research columns: synthetic test / synthetic stress / robustness / paired / prospective.
Stress columns: stress-1 … stress-7. Fresh: wrong commits on the 3 × 300 fresh stress sets and the
3 × 3,000 fresh synthetic sets.

| model | λ | dev | research scores | research wrong | stress scores | stress wrong | fresh stress wrong | fresh 9,000 wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shipped | 2.75 | 45.1 / 0 | 40.5 / 40.6 / 42.9 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.4 / 41.4 / 41.2 / 40.9 | 0 | 0 | 4 |
| shipped | 3.0 | 44.2 / 0 | 40.5 / 40.6 / 42.9 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.2 / 41.4 / 41.2 / 40.9 | 0 | 0 | 1 |
| shipped | 3.5 | 43.7 / 0 | 40.5 / 40.6 / 42.5 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.2 / 41.3 / 41.2 / 40.9 | 0 | 0 | 1 |
| shipped | 4.0 | 43.7 / 0 | 40.5 / 40.6 / 41.7 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.2 / 41.3 / 41.2 / 40.9 | 0 | 0 | 0 |
| A: synthetic only | 2.75 | 45.8 / 1 | 40.5 / 40.6 / 43.0 / 40.7 / 40.0 | 0 | 41.5 / 40.9 / 41.4 / 41.4 / 41.4 / 40.9 / 40.9 | 1 | 0 | 14 |
| A: synthetic only | 3.0 | 44.9 / 1 | 40.5 / 40.6 / 42.9 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.3 / 41.4 / 41.2 / 40.9 | 0 | 0 | 3 |
| A: synthetic only | 3.5 | 43.7 / 0 | 40.5 / 40.6 / 41.8 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.2 / 41.3 / 41.2 / 40.9 | 0 | 0 | 1 |
| A: synthetic only | 4.0 | 43.7 / 0 | 40.5 / 40.6 / 41.7 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.2 / 41.3 / 41.2 / 40.9 | 0 | 0 | 0 |
| B: + 4 research sets | 2.75 | 45.7 / 1 | 40.5 / 40.6 / 42.9 / 40.7 / 40.0 | 0 | 41.4 / 40.6 / 41.4 / 41.5 / 41.1 / 41.2 / 41.1 | 2 | 0 | 17 |
| B: + 4 research sets | 3.0 | 45.1 / 0 | 40.5 / 40.6 / 42.6 / 40.7 / 40.0 | 0 | 41.3 / 40.6 / 41.3 / 41.2 / 41.1 / 41.2 / 41.0 | 2 | 0 | 4 |
| B: + 4 research sets | 3.5 | 43.9 / 0 | 40.5 / 40.6 / 42.3 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.2 / 41.3 / 41.2 / 40.9 | 0 | 0 | 1 |
| B: + 4 research sets | 4.0 | 43.8 / 0 | 40.5 / 40.6 / 41.7 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.2 / 41.3 / 41.2 / 40.9 | 0 | 0 | 0 |
| C: + 4 research sets x5 | 2.75 | 45.9 / 1 | 40.8 / 40.8 / 44.8 / 40.7 / 40.3 | 0 | 41.3 / 40.7 / 41.4 / 41.6 / 41.2 / 41.2 / 41.1 | 2 | 0 | 21 |
| C: + 4 research sets x5 | 3.0 | 45.8 / 0 | 40.6 / 40.8 / 44.7 / 40.7 / 40.3 | 0 | 41.3 / 40.7 / 41.4 / 41.5 / 41.1 / 41.2 / 41.1 | 2 | 0 | 17 |
| C: + 4 research sets x5 | 3.5 | 44.6 / 0 | 40.6 / 40.7 / 44.1 / 40.7 / 40.0 | 0 | 41.3 / 40.6 / 41.3 / 41.4 / 41.4 / 41.2 / 40.9 | 1 | 0 | 6 |
| C: + 4 research sets x5 | 4.0 | 44.4 / 0 | 40.5 / 40.6 / 42.8 / 40.7 / 40.0 | 0 | 41.3 / 40.9 / 41.3 / 41.3 / 41.4 / 41.2 / 40.9 | 0 | 0 | 1 |

## Reading

* **The shipped model at λ = 2.75 is the only setting with dev 45.1 and 0 wrong commits on dev, the six
  research sets and stress-1…7**, at 4 wrong commits in 9,000 fresh synthetic requests (0.13 per 300).
* Retrained models are more confident, so at λ = 2.75 they all make wrong commits (dev, stress, and
  14–21 in 9,000 fresh requests). They need a larger margin, and then they score less on dev.
* Training on the research sets (B, C) raises scores on those same sets (robustness 42.9 → 44.7 for
  C at λ = 3.0), but adds wrong commits on stress-2 and stress-5, which they never saw, and on fresh
  data (17 in 9,000). That is in-sample gain bought with held-out wrong commits, so it was rejected.
* B at λ = 3.0 matches the shipped dev score (45.1 / 0) but makes 2 wrong commits on stress sets.

## Kept from this round

* `train/train_hazard.py --extra FILE ... --extra-weight N` to add real request replays to training.
* `AGENT_HAZARD=path` environment switch in `agent.py`, so a candidate can be evaluated offline
  without overwriting `model/hazard.json`. The default is unchanged.
* The candidate weight files and rebuilt replays were not committed; the committed replays
  (`train/data/hz_dev.json`, `hz_s*.json`) are the round-4 ones. Rebuild with the commands above.
