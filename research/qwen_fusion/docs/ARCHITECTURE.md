# Architecture and design decisions

## Frozen submission path

```mermaid
flowchart TD
    U[Streaming request: words only] --> S[Buffer observed words]
    S --> G{Selected early policy}
    G -->|WAIT| S
    S -->|finish| B[Symbolic and classical belief extraction]
    S -->|finish| Q[Qwen3-4B NF4 + LoRA]
    Q --> P[Strict JSON parsing / validation]
    B --> F[Symbolic-priority candidate hypothesis union]
    P --> F
    F --> R[Counted search on shared constraints]
    R --> C{Complete retrieval set?}
    C -->|Yes| V[Evaluate candidate hypotheses; prefer singleton]
    C -->|No| D[Counted fallback searches]
    V --> O[Final product ID]
    D --> O
```

`runtime/selection.json` fixes `route=q_union_s` and `early.mode=wait`. Each `observe` appends one word and returns `None` under this mode. At `finish`, the symbolic and classical state is computed, and Qwen is invoked once. The selected final route resolves symbolic and Qwen hypotheses, prioritizing the symbolic hypothesis among singleton groups. Invalid neural output falls back to symbolic parsing. The classical models are loaded as part of the integrated core; their filters are not separately included in the selected final union. The selected route does not use mDeBERTa.

The search adapter uses only `tools.search` and safely reuses complete supersets where the constraints and ranking permit it. No direct runtime catalogue read is needed. The official evaluator and search implementation are provided by the harness. Evaluation datasets, prediction caches and request IDs are not used to resolve live requests.

## Experimental decision controller (not enabled in frozen route)

The research path uses a symbolic eligibility trigger, pre-search value estimation, a Markov-style joint future-intent model, candidate survival features, calibrated post-search correctness, and a threshold on expected reward. It was evaluated against the wait baseline, with risk fitting, calibration and policy selection on separate splits. The selected policy is WAIT because active commitment did not generalize sufficiently. RL, GRU and Transformer world models are ablations rather than production claims.

## Score and trade-offs

Official per-request score (multiplied by 100 after averaging):

```
0.4 * final_correct + 0.6 * early_share - wrong_commits - 0.02 * min(wasted_searches, 10)
```

Early share is zero if the final answer is wrong or any wrong commitment was made. WAIT is limited to score 40 with perfect accuracy and no wasted searches. Our live public result reaches that ceiling, not the ceiling of the competition. The primary remaining research problem is robust early action under partial intent.

## Training and runtime

Qwen3-4B-Instruct-2507, pinned base revision in `runtime/qwen_config.json`, NF4 4-bit weights, LoRA rank 16, 6,000 examples, one epoch, two T4 GPUs, microbatch 1/GPU, accumulation 8, effective batch 16, 375 optimizer updates. The trained adapter is included; frozen base weights are fetched separately. The final live run is single-GPU. Reported median final latency is 8.93 s and peak allocated memory 3.75 GiB; streaming observation latency excludes `finish` and is not end-to-end latency.
