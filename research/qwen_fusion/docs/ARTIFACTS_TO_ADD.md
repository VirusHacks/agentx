# Remaining artifacts and submission checklist

## Already included

- Original starter kit, full 00–08B research snapshot, later notebooks 09–14, inputs and available results.
- Actual Kaggle-executed 10A and 11-DDP notebooks; local executed 12/13/14 notebooks.
- Full final GPU runtime (adapter and tokenizer included), CPU fallback, Notebook 14 actual live report and per-request public results.
- Notebook 11-DDP prediction cache; Notebook 12 model archive and Notebook 13 trained agent.

## Optional additions from your Kaggle account

| Artifact | Why | Required for frozen final runtime? |
|---|---|---|
| Executed Notebook 10B (fixed) | Evidence of the actual fusion run | No |
| `fusion_agent.zip` from 10B, including mDeBERTa checkpoint | Reproduce optional multilingual neural fusion | No |
| 10B `prediction_cache.zip` and original 10A `multitask_agent.zip` | Reproduce earlier experiments without generation or retraining | No |
| `agentx11_ddp_reports.zip` and `agentx11_ddp_runtime.zip` | Full standalone 11-DDP diagnostics; final runtime already has adapter | No |
| Original single-GPU Notebook 11 executed notebook and results/adapter if finished | Fair comparison of single vs dual GPU | No |
| Actual Kaggle-executed Notebook 12 and 14 | Preserve original cell outputs and environment; reports already present | No |
| Optional 11-DDP resume archive | Exact continuation of training; not needed for inference | No |

Only files accessible during packaging are included. Notebook 14's live report and final runtime were uploaded separately and are sufficient for the currently verified route. Do not start another GPU run merely to create optional archival artifacts. The DDP adapter already exists in the final runtime and in the private Hugging Face repo; a duplicate adapter ZIP is not needed.

## Before submission

- Confirm the competition's repository visibility, model redistribution and external-model/download requirements. This full research archive includes supplied datasets, labels, generated probes, prediction caches and model weights; keep private until sharing is authorized. If public submission is required, publish a permission-cleared submission-only repository and retain the full research archive privately.
- Run `python tools/verify_package.py` after cloning and `git lfs pull`.
- Ensure a judge can access the pinned Qwen base model and GPU dependencies; the adapter is bundled and does not require your private Hugging Face token for runtime inference.
- Verify `evaluation/final_report/dev_results_live.jsonl` (300 rows), link the final abstract and video, and verify reviewer access.
- Do not claim hidden-set accuracy or solved anticipation; selected early policy is WAIT.

The runtime and fallback are untouched copies of their verified exports. Historical notebooks are archived, not all re-executed in the new folder layout. Follow original notebook setup instructions and attach the corresponding input ZIPs in Kaggle/Colab.
