# Notebook sequence and input bundles

| Notebook | Purpose | Input / results location |
|---|---|---|
| 00 | EDA and baseline | early research archive (not included in this repository) |
| 01 | Symbolic online reader | same early archive |
| 02 | Synthetic data engineering | same early archive |
| 03 | Category intent classification | same early archive |
| 04 | Contextual entity extraction | same early archive |
| 05 | State tracking | same early archive |
| 06 | Future-intent forecasting | same early archive |
| 07 | Search and optimal stopping | same early archive |
| 08 | Offline RL | same early archive |
| 08B | Joint candidate resolution | same early archive |
| 09 | Robustness benchmark | `artifacts/inputs/agentx_generalization_outputs.zip`, prior inputs in early archive |
| 10 | Multilingual encoder | `agentx_notebook10_kaggle_inputs.zip` |
| 10B | Fusion | `agentx_notebook10b_inputs_fixed.zip`; requires saved 10A model for full neural experiment |
| 11 | Single-GPU QLoRA | `agentx_notebook11_kaggle_inputs.zip` |
| 11-DDP | Dual-GPU QLoRA | `agentx_notebook11_ddp_inputs.zip` |
| 12A/B | Joint classical/neural world models | `agentx_notebook12_kaggle_inputs.zip` |
| 13 | Candidate-aware planning | `agentx_notebook13_inputs.zip` |
| 14 | Final integrated architecture | `agentx_notebook14_final_inputs.zip` |

Notebooks live in the repository-root [`notebooks/`](../../../notebooks/). Later input ZIPs live in `artifacts/inputs/`. The executed Kaggle notebook originally named `notebook-14.ipynb` is actually Notebook 11-DDP, renamed in `notebooks/executed/` to avoid ambiguity. `multilingual-transformer.ipynb` is the executed 10A notebook. Original files are otherwise copied unchanged. Use the verified `runtime/` instead of rerunning all research notebooks for deployment.

Historical 11-DDP template used bitsandbytes 0.47.0 and a paged optimizer; the actual Kaggle run needed CUDA 13-compatible bitsandbytes 0.49.0 and the PyTorch AdamW patch. See the executed notebook and recovery log for provenance. Do not run the destructive/restart cells from that historical debug notebook if training is already complete.
