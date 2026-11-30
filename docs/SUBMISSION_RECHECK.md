# Submission backup and evaluation recheck — 2026-11-30 (IST)

The frozen agent scores **45.0670 on public dev**, with 300/300 correct, zero wrong early
commitments and 301 searches. This is a public-development benchmark score, not a hidden-test
result or the final competition rubric score. Runtime code, model weights and scoring files
were unchanged during this recheck.

## Frozen backup

- Commit: `470aec9c8c89e986fd417c99312bba709c0910b4`.
- Local tag: `submission-backup-20261130-470aec9`.
- Self-contained Git bundle: `../backups/agentx-submission-backup-20261130-470aec9.bundle`.
- Adjacent JSON records the bundle SHA-256. `git bundle verify` passed.
- The bundle includes tracked files and complete history before these documentation corrections.
  Ignored evaluation runs are not part of the bundle. The tag and bundle are local backups.

Restore into a new directory, from this repository's root:

```bash
git clone --branch submission-backup-20261130-470aec9 ../backups/agentx-submission-backup-20261130-470aec9.bundle ../agentx-backup-restored
```

## Fresh results

| Dataset | Correct | Score | Wrong early commits |
| --- | ---: | ---: | ---: |
| Public dev | 300/300 | 45.0670 | 0 |
| Synthetic test | 250/250 | 40.4893 | 0 |
| Synthetic stress | 299/300 | 40.5915 | 0 |
| Robustness | 256/256 | 42.9144 | 0 |
| Paired | 63/64 | 40.0786 | 0 |
| Prospective | 64/64 | 40.0000 | 0 |

Total: 1,232/1,234 correct. These datasets informed parser fixes and are regression data.
The separate 9,000-request experiment reporting four wrong commits is the team's historical
report in `train/retrain_round5.md`; it was not rerun here.

Environment: Python 3.12, macOS arm64, NumPy 2.5.5, ONNX Runtime 1.32.0,
CPUExecutionProvider, MiniLM enabled, shipped hazard model, lambda 2.75, floor 0.05.
All six `AGENT_*` configuration overrides were cleared before loading the agent.
Exact versions and source/model/data hashes are in the [manifest](../evaluation/research_comparison/reviews/submission_recheck_20261130/manifest.json).

## Why paired is 63/64

Three fresh runs through the uninstrumented official evaluator produced identical outcomes
for every request and matched the instrumented run after JSON normalization. The discrepancy
is reproducible locally; it is not caused by the comparison runner's diagnostic hooks.

Request `pair-size-05-1` starts with navy Northweft jeans and a twenty-eight-inch waist,
then corrects that to **“a thirty four inch waist instead.”** The gold product is `P0466`;
the agent returns `P0463`, with no early commitment and one search.

The number parser reads 34, but its size logic requires an adjacent size cue for number words.
`inch` is not a size cue, so it separates the number from `waist`. Both the original 28 and
the corrected 34 are missing from the final rule slots. Minimal parser probes confirm:

| Wording after “denim jeans” | Rule size |
| --- | --- |
| a twenty eight inch waist | missing |
| a thirty four inch waist | missing |
| a thirty four waist | 34 |
| size thirty four | 34 |
| a 34 inch waist | 34 |

The learned reader predicts size 34 at **0.538221**, below `MODEL_FILL_MIN_P = 0.60`.
The final merge therefore leaves size empty and the search returns a different waist size.
This explains the local failure. It does not establish why the team's earlier environment
reported 64/64; that requires their raw outputs and exact runtime environment.
No threshold was lowered and no runtime fix was applied to the frozen candidate.

Evidence: [three repetitions and parser probes](../evaluation/research_comparison/reviews/submission_recheck_20261130/paired_reproduction.json),
[all 64 official outcomes](../evaluation/research_comparison/reviews/submission_recheck_20261130/paired_64_official.jsonl),
[six-set summary](../evaluation/research_comparison/reviews/submission_recheck_20261130/summary.json).

To reproduce from a fresh environment, install `evaluation/research_comparison/requirements-eval.txt`,
clear `AGENT_HAZARD`, `AGENT_MODEL`, `AGENT_COMMIT`, `AGENT_POLICY`, `AGENT_LAMBDA` and `AGENT_FLOOR`, then run:

```bash
python -B evaluate.py --agent agent.py --data evaluation/research_comparison/datasets/paired_64.jsonl --log paired_recheck.jsonl --no-baseline
python -B -m unittest discover -s tests -v
```

The evaluator rounds the paired score to 40.1; its JSONL contains the full per-request scores.
Install the evaluation dependencies: root `requirements.txt` contains comments only and the
agent otherwise permits silent reader fallback.

## Deliverables checked

- All five compliance tests passed in this recheck.
- Public-dev outputs are saved with the evidence alongside the paired outputs.
- Abstract corrected for current results, scoped safety claims and API cost; below 500 words.
- All four demo commands ran successfully, with the reader enabled, committing at words
  14/20, 11/12, 5/12 and 14/16 respectively, using one search each.
- Demo narration and dataset explanation corrected; historical retraining table retained with
  a reproduction note.
- No recorded demo video was verified. Recording, timing and reviewing the video, and checking
  reviewer access to the final submission folder remain outstanding. No submission was uploaded.

The code is a tested submission candidate. The full submission is not yet certified complete.
