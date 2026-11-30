# Research track: Qwen3-4B + symbolic fusion agent

**Techfest, IIT Bombay — AgentX Challenge 1**  
A streaming shopping-intent agent combining symbolic parsing, classical ML, a fine-tuned Qwen3-4B semantic expert and risk-aware retrieval research.

> This is the **research track** of the repository. The submitted agent is the lightweight streaming agent at the
> [repository root](../../README.md) (dev score 45.1). This track is kept as the semantic reference and evidence of the
> models we explored (notebooks 00–14).

This track's selected agent is the quality-first Qwen–symbolic fusion agent. It prioritizes correct final recommendations and avoids speculative commitments that were not supported by validation. This repository contains the verified runtime, reproducible research notebooks, trained assets and the original evaluation evidence.

## Results

| Benchmark | Accuracy | Official score | Evaluation type |
|---|---:|---:|---|
| Starter baseline (public dev) | 52.67% | 20.00 | Official baseline |
| Public dev (300 requests) | **100%** | **40.00** | Live GPU |
| New controlled benchmark (64) | **100%** | **40.00** | Live GPU, internally generated |
| Synthetic test (250) | 98.80% | 39.51 | Cached replay |
| Synthetic stress (300) | 97.67% | 39.05 | Cached replay |
| Earlier robustness (256) | 95.31% | 38.13 | Cached replay; diagnostic set |
| Paired ambiguity (64) | 93.75% | 37.50 | Cached replay |

On public dev: 300/300 correct, 0 wrong commits, 1 search/request, 0 wasted searches, 300/300 live/cached decision parity. Median final inference 8.93 s, p95 9.90 s, peak allocated GPU memory 3.75 GiB. The selected policy has **0% early share**: 40 is the ceiling for this waiting policy. We do not claim hidden-test accuracy or successful anticipation. See [actual reports](evaluation/final_report/) and [official per-request output](evaluation/final_report/dev_results_live.jsonl).

## Quick start

Install Git LFS before cloning/pushing this repository. The adapter is bundled; the public frozen Qwen base model is not. First GPU use requires internet (or a populated local Hugging Face cache) to retrieve the pinned base revision. CUDA-capable hardware and a compatible CUDA PyTorch installation are required. The verified Kaggle training environment used T4 ×2, CUDA 13.0, bitsandbytes 0.49.0; final live evaluation used a single GPU.

```bash
git lfs install
git lfs pull
python tools/verify_package.py
# In an environment with working PyTorch/CUDA:
python -m pip install -r runtime/requirements.txt
python tools/evaluate_agent.py --mode gpu --limit 5
python tools/evaluate_agent.py --mode gpu
```

The official command, from the repository root, is:

```bash
python evaluation/starter/ps1-anticipatory-commerce/evaluate.py \
  --agent runtime/agent.py --log dev_results.jsonl
```

CPU-only fallback (separate selection; not equivalent to the GPU route). A fresh full public-dev evaluation during repository packaging also scored 40.00 with 300/300 correct; this does not establish parity on harder queries:

```bash
python -m pip install numpy pandas joblib scikit-learn==1.8.0 xgboost
# Install CPU PyTorch if absent, using the official PyTorch installation instructions.
python tools/evaluate_agent.py --mode cpu --limit 10
python tools/demo.py --mode cpu "green Strydo running shoes size nine under six thousand"
```

Demo with live Qwen: replace `--mode cpu` with `--mode gpu`. Run the full baseline with `python tools/evaluate_agent.py --mode baseline`. Results from new runs are saved under `local_runs/`; the uploaded evidence is preserved untouched.

## Repository layout

```text
agent.py                  # Convenience entry point
runtime/                  # Frozen, verified GPU agent + LoRA adapter
fallback/                 # Separate lightweight CPU agent
evaluation/
  starter/                # Official starter kit; harness only
  final_report/           # Actual Notebook 14 live reports and dev output
artifacts/
  inputs/                 # Kaggle inputs and offline prediction caches
  results/                # Experiments 09–14
  checkpoints/            # Smaller model / agent archives (769 MB fusion_agent.zip kept out of git)
  patches/                # Historical compatibility fix
  logs/                   # Historical training/recovery evidence
docs/                     # Architecture, notebook map, missing-artifact checklist
tools/                    # Verification, evaluator wrapper and streaming demo
experiments/              # Early-commit controller experiment

../../notebooks/          # Research notebooks 00–14 (repository root), executed and legacy copies
```

## Reproducing the research

Start with [Notebook 14](../../notebooks/14_final_agentx_architecture.ipynb) and its matching ZIP in `artifacts/inputs/`. Attach the ZIP on Kaggle. For live verification the historical notebook retrieves the private adapter from Hugging Face using `HF_TOKEN`; standalone `runtime/` already contains it, so no private token is needed to run that agent. Earlier notebooks and inputs are indexed in [Notebook index](docs/NOTEBOOK_INDEX.md). The original 00–08B input snapshot is not included in this repository; it was never a runtime dependency.

## Design and limitations

[Architecture and mathematical formulation](docs/ARCHITECTURE.md) explains the actual selected path and experimental controller. [Artifact checklist](docs/ARTIFACTS_TO_ADD.md) records what to add from Kaggle and what is optional. The research compares symbolic rules, intent classification, contextual extraction, state tracking, classical forecasts, RL, joint candidate resolution, mDeBERTa, QLoRA, world modelling and search-value planning. Not every tested model is deployed.

- The live agent only sees observed request words and uses the counted search interface. Research labels and caches are outside `runtime/` and `fallback/`.
- The conservative policy sacrifices earliness to avoid wrong commitments. Qwen inference latency remains a practical limitation.
- The earlier robustness data was inspected during development; even the new controlled set is not an official hidden test.
- The packaged runtime is unchanged from the Kaggle export. Historical notebooks have not all been rerun in the repository layout.

## Sharing and attribution

The original starter kit and problem statement belong to their respective organizers; the Qwen base model is a third-party dependency. No new license is asserted for those artifacts. Keep the full research repository private until competition rules and redistribution permissions are confirmed. Do not commit credentials. Git LFS is configured (repository root `.gitattributes`) for large weights and research archives.
