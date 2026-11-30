# Research evaluation handoff

This is the evaluation used to check this agent against the earlier AgentX research
pipeline: **1,234 requests across six datasets**, five agent configurations, the
official baseline, and saved Qwen results. Everything needed for CPU evaluation
is in this repository. No external ZIP, GPU, API key, or Qwen checkpoint is needed.

Start with [the findings](baseline/findings.txt) and [the full score table](baseline/report.txt).
The agent and model files have not been changed by this handoff.

For the current parser's verified results and the frozen submission backup, see
[the 2026-11-30 recheck](../../docs/SUBMISSION_RECHECK.md). The `baseline/` tables below intentionally
retain the original handoff results.

## Run from a fresh clone

Use Python 3.12 (the original evaluation used 3.12.16). From the repository root:

```bash
python3.12 -m venv evaluation/research_comparison/.venv
source evaluation/research_comparison/.venv/bin/activate
python -m pip install -r evaluation/research_comparison/requirements-eval.txt
python -B evaluation/research_comparison/run_comparison.py
```

On Windows, activate with `evaluation\research_comparison\.venv\Scripts\activate`.
Use a checkout that preserves file bytes (`git config core.autocrlf false` before
checkout), because the benchmark integrity checks compare SHA-256 hashes.

New results go to `evaluation/research_comparison/runs/latest/`, which Git ignores.
For subsequent runs, supply a new directory; the runner refuses to overwrite an
existing directory or the committed baseline:

```bash
python -B evaluation/research_comparison/run_comparison.py --output evaluation/research_comparison/runs/parser-v2
```

The full comparison fixes `EV_LAMBDA=2.75` and `EV_OPEN_FLOOR=0.05`, matching the
original experiment, and explicitly switches the reader/commit policy for each
ablation. `claude_current` means the code and models in your current checkout with
those fixed comparison settings, not a copy of the original agent. MiniLM and the
hazard model must load; the runner rejects silent model fallback. Diagnostic hooks
depend on the present agent internals; if you refactor those interfaces, use the
official evaluator below and adapt the hooks separately.

For a quick check using the agent's own default settings and no diagnostic hooks:

```bash
python evaluate.py --agent agent.py --data evaluation/research_comparison/datasets/prospective_64.jsonl
python evaluate.py --agent agent.py --data evaluation/research_comparison/datasets/synthetic_test.jsonl
```

The official evaluator permits optional-reader fallback. Install the requirements
above when comparing with the saved MiniLM-enabled baseline.

## What is included

| Path | Contents |
| --- | --- |
| `datasets/` | Unmodified word-level requests, gold filters, targets, and available family labels |
| `historical/` | Saved earlier Qwen outcomes, re-scored with the official evaluator; not fresh GPU runs |
| `baseline/summary.json`, `baseline/report.txt` | Original comparison: 42 dataset/configuration rows |
| `baseline/logs/` | Per-request official outcomes for each fresh CPU configuration |
| `baseline/diagnostics/` | Parser state, model calls, commit evidence, and search filters |
| `baseline/failures.jsonl` | Errors joined with request text, diagnostics, and the historical result |
| `baseline/family_metrics.json` | Scores broken down by available request family |
| `baseline/paired_comparison.json` | Cases fixed/missed relative to the old pipeline |
| `baseline/*diagnostic.json` | Minimal reproductions of colour overwrites |
| `baseline/prospective_official_check.jsonl` | Independent direct official-evaluator check |
| `baseline/manifest.json` | Original source locations, hashes, settings, and dependency versions |
| `checksums.json` | Integrity hashes for the bundled datasets and historical references |

The original archive's machine-specific path was reduced to its filename in the
baseline manifest. Its archive hash and dataset provenance are preserved.

## Saved results

| Dataset | Requests | Current agent accuracy / score | Historical Qwen accuracy / score |
| --- | ---: | ---: | ---: |
| `public_dev` | 300 | 100.00% / 45.07 | 100.00% / 40.00 |
| `synthetic_test` | 250 | 92.00% / 36.80 | 98.80% / 39.51 |
| `synthetic_stress` | 300 | 97.00% / 38.80 | 97.67% / 39.05 |
| `robustness_256` | 256 | 96.09% / 39.75 | 95.31% / 38.13 |
| `paired_64` | 64 | 95.31% / 38.13 | 93.75% / 37.50 |
| `prospective_64` | 64 | 37.50% / 15.00 | 100.00% / 40.00 |

These rows describe the saved baseline, not future edits. Historical Qwen public
dev and prospective results have live GPU evidence; the other references are
cached replay. The current agent had zero wrong commits in all six datasets, but
only 15 useful early commitments across the 934 non-dev requests. Public dev used
301 searches for 300 requests, not exactly one search per request.

## Handoff for the next Claude session

Read this README and `baseline/findings.txt` before changing the agent. Reproduce
the baseline, then investigate these general failure mechanisms:

1. Weak fuzzy matches overwrite explicit colours: `navy track pants the size must
   read M` becomes red; `choose` can match `chrome` and become silver. All 40 wrong
   prospective answers involved colour misinterpretation. Preserve strong slot
   evidence while still supporting genuine corrections; do not just special-case
   these two words.
2. Contextual category reading: `casual trainers` and `everyday trainers` were
   confused with running shoes where these labels expect sneakers. Hindi waist
   sizes `chauntees` and `chhattees` also caused misses.
3. The reader cannot repair some already-filled bad slots under the present merge
   rule. Compare reader on/off after changes.
4. Unknown surrounding words suppress early decisions. Any relaxed guard or
   changed parser requires renewed risk calibration and wrong-commit checks.

Keep the official evaluator, search implementation, catalogue, dataset labels,
and saved baseline unchanged. The runner checks those benchmark files and records
candidate/model fingerprints. Labels and historical answers are evaluator-only;
the agent must not read this evaluation folder at runtime.

These datasets have now been inspected. Treat them as regression/development
data, not an untouched test or the organizer's hidden set. Generate independently
worded training examples and freeze a separate new test before choosing thresholds
or claiming generalization. Compare final accuracy, score, wrong commits, useful
early commitments, searches, and performance by family—not dev score alone.
