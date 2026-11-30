# Final evaluation (2026-12-01)

These are the submitted agent's results from the **unmodified official `evaluate.py`**, on 12 datasets
and 11,134 requests. Each dataset was scored in three configurations:

- with the optional ONNX reader;
- with the standard library only;
- the starter baseline.

```bash
.venv/bin/python evaluation/final_evaluation/run_final_evaluation.py --stdlib-python python3
```

Run this from the repository root. The interpreter running the script needs `onnxruntime` and `numpy`.
`--stdlib-python` must point to a Python without them, and the script checks that it really lacks them.
A full run takes about 2 minutes on one CPU core.

| Tier | Datasets | Status |
|---|---|---|
| Public dev | `dev.jsonl` (300) | official public set; tuned on |
| Research regression | the six sets in `../research_comparison/datasets/` (1,234 including dev) | used to find parser bugs, so these are development data |
| **Fresh** | `data/fresh_stress_2026120{1,2,3}.jsonl` (3 × 300, held-out wording) and `data/fresh_synth_2026120{4,5,6}.jsonl` (3 × 3,000) | generated for this evaluation from seeds asserted unused; never inspected before scoring |

| File | Contents |
|---|---|
| [`results.md`](results.md) | score table for all 12 datasets |
| [`summary.json`](summary.json) | official summaries for every dataset and configuration |
| `logs/<dataset>__<config>.jsonl` | official per-request logs |

The analysis and figures are in
[`notebooks/15_final_agent_evaluation.ipynb`](../../notebooks/15_final_agent_evaluation.ipynb).

**Headline.** 11,123 of 11,134 requests were correct (99.90%). The agent made 0 wrong commits on dev,
on the regression sets and on the fresh held-out-wording stress sets. It made 11 wrong commits on the
9,000 fresh synthetic requests, each a correction that arrived after a complete-sounding request, and
the final answer was still correct in all 11.
