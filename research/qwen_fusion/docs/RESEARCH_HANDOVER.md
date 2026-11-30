# AgentX — Complete Research Context and Technical Handover

**Competition:** Techfest, IIT Bombay 2026–27  
**Track:** AgentX Challenge 1 — Anticipatory Commerce  
**Research progression:** Notebook 00 through Notebook 14  
**Status:** Verified final-intent architecture; anticipatory decision-making remains unresolved.

---

## 1. Objective

The competition challenges participants to build an intelligent shopping agent that understands customer requests arriving one word at a time.

The agent must:

- Predict customer constraints from incomplete requests.
- Maintain a representation of evolving customer intent.
- Perform product searches before the request finishes.
- Determine when it is sufficiently confident to commit to a product.
- Handle corrections, negations and late constraints.
- Verify the final recommendation against the completed request.
- Minimize wrong commitments and unnecessary searches.

Example:

> I want black running shoes from Nike, size nine, under four thousand — actually, make them white.

The agent must progressively understand the request, account for corrections and decide whether acting before completion is worthwhile.

The original problem statement PDF is the authoritative source for competition requirements.

---

## 2. Official Environment

The organizers provide:

- `catalogue.csv`
- `search.py`
- `dev.jsonl`
- `evaluate.py`
- Starter agent and documentation

The development dataset contains approximately 300 requests. Official submission scoring uses a different hidden dataset.

The catalogue contains product categories, colours, sizes, brands and prices.

The agent operates through an interface conceptually equivalent to:

```python
class Agent:
    def __init__(self, tools):
        ...

    def start(self, request_id):
        ...

    def observe(self, word):
        ...

    def finish(self):
        ...
```

The observation method can communicate predicted filters, confidence and a product commitment according to the official interface.

The search tool supports combinations of category, colour, size, brand and price constraints, alongside textual query matching.

Every search is counted.

Search results are ranked using the starter search implementation, including keyword relevance and price ordering.

The runtime should not bypass counted retrieval by directly looking up catalogue products, reading evaluation labels, accessing future words or memorizing evaluation request IDs.

Offline catalogue analysis, vocabulary construction and synthetic training are separate from runtime retrieval.

The exact evaluator and search implementation should be inspected before proposing any algorithm dependent on their detailed behavior.

---

## 3. Mathematical Objective

Our working interpretation of the official per-request reward is:

```text
reward =
    0.4 * final_correct
  + 0.6 * final_correct * early_share
  - wrong_commits
  - 0.02 * min(wasted_searches, 10)
```

The final benchmark score is 100 times the mean reward.

Early share reflects the normalized fraction of the request remaining when a valid early commitment occurs. Incorrect commitments invalidate the early reward under the evaluator's rules.

A correct final answer without early commitment produces 0.4 reward.

An incorrect commitment receives a substantial penalty.

An additional wasted search incurs a smaller penalty.

Consequently:

- Perfect final accuracy with no early commitments produces score 40.
- A score above 40 requires successful anticipation.
- Score 50 requires mean normalized earliness of approximately 16.67%, assuming perfect final accuracy and no penalties.
- The optimal action is not necessarily the most probable product.
- The optimal policy must consider expected reward, uncertainty, search costs and future opportunities.

A simplified incremental commitment value is:

```text
delta =
    0.6 * P(correct_commit) * expected_remaining_fraction
  - P(wrong_commit)
  - expected_additional_search_penalty
```

This is only an approximation. It does not fully account for correlation between final correctness and early commitment, future opportunities, existing commitments or the exact search-cost accounting.

A central research question is whether the problem should be solved as optimal stopping, Bayesian sequential decision-making, a POMDP, or another formulation.

---

## 4. Notebook 00 — Exploratory Data Analysis

We began by understanding the environment rather than immediately selecting a model.

### Catalogue observations

- 1,074 products.
- 16 product categories.
- 18 brands.
- 16 colours.
- Different category-dependent size systems.
- Footwear sizes, clothing sizes and waist sizes have different semantics.
- Some categories do not require a size.

### Development dataset observations

| Metric | Value |
|---|---:|
| Requests | 300 |
| Word-level prefixes | 3,987 |
| Average request length | 13.29 words |
| Unique target products | 239 |
| Correction requests | 55 |
| Late-constraint requests | 50 |
| Code-mixed requests | 25 |

Request-type counts may overlap.

All 300 gold filter combinations retrieved exactly one target product in the observed development dataset.

Gold attribute presence:

| Attribute | Requests |
|---|---:|
| Category | 300 |
| Colour | 300 |
| Size | 262 |
| Brand | 266 |
| Maximum price | 236 |

### Attribute ablation observations

Removing attributes frequently makes the target ambiguous.

Reported ambiguity counts:

- Size: 262/262 applicable requests.
- Colour: 287/300.
- Brand: 207/266.
- Budget: 127/236.
- Category: 91/300.

These are development-set observations rather than general properties of every possible shopping request.

### Baseline

| Metric | Baseline |
|---|---:|
| Final accuracy | 52.67% |
| Benchmark score | 20.00 |
| Searches/request | 1.533 |
| Wrong commitments | 0 |

### Hindsight analysis

The annotated earliest-commit oracle produced a score of approximately 49.78 and mean early share of approximately 16.29%.

102/300 requests had no annotated early-commit opportunity.

This was a retrospective reference, not a mathematically established upper bound.

### Conclusions

1. Final product identification is highly dependent on structured constraint extraction.
2. Many incomplete requests are fundamentally ambiguous.
3. Corrections and late constraints complicate monotonic intent assumptions.
4. Correct early identification and safely knowing that identification is correct are different problems.
5. A successful solution requires both semantic perception and sequential decision-making.

---

## 5. Initial System Decomposition

We decomposed the task into the following components:

```text
Streaming words
    ↓
Intent and entity recognition
    ↓
Dynamic constraint tracking
    ↓
Current intent hypothesis
    ↓
Future intent prediction
    ↓
Product retrieval
    ↓
Candidate correctness estimation
    ↓
Search and commitment policy
    ↓
Final verification
```

We intentionally studied these components separately to understand which bottlenecks mattered.

---

## 6. Notebook 01 — Online Symbolic Reader

We built an incremental symbolic interpretation engine.

Approaches included:

- Vocabulary matching.
- Fuzzy lexical matching.
- Synonyms.
- Category aliases.
- Colour and brand recognition.
- Numerical normalization.
- Context-dependent size parsing.
- Hindi-English expressions.
- Correction detection.
- Negation and replacement handling.
- Constraint-state updates.

Multiple symbolic variants were evaluated.

The final reader achieved 100% accuracy on public development data with a final-only policy and one search per request.

Important qualification: the symbolic reader was iteratively improved using development observations. Its public accuracy is retrospective and must not be treated as unseen generalization.

Additional observations:

- Prefix-level lexical and phrase recognition were strong.
- Pending-revision F1 was approximately 0.747.
- Hand-authored stress probes were only 15/22 correct.

This established a strong, inexpensive baseline but also exposed the limits of manually authored rules.

---

## 7. Notebook 02 — Synthetic Data Engineering

The official dataset was too small to train and evaluate numerous machine learning architectures independently.

We created synthetic shopping requests using catalogue-derived attributes and linguistic templates.

The data included:

- Direct requests.
- Paraphrased constraints.
- Corrections.
- Late constraints.
- Negations.
- Contextual references.
- Multilingual and code-mixed language.
- Distracting phrases.
- Ambiguous prefixes.

### Dataset

| Split | Requests |
|---|---:|
| Training | 1,200 |
| Validation | 300 |
| Calibration | 250 |
| Test | 250 |
| Stress | 300 |
| Total | 2,300 |

Approximately 61,522 prefix records were generated.

Structured intent changes were represented using events such as:

```text
SET(attribute, value)
REPLACE(attribute, old_value, new_value)
REMOVE(attribute)
```

Approximately 11,163 event labels were generated.

### Findings

The symbolic reader achieved approximately:

- 88.4% synthetic test accuracy.
- 86.67% synthetic stress accuracy.

Category interpretation was a major source of failure.

### Limitations

- Template-generated data may not represent genuine customer language.
- Synthetic correction frequencies and ordering may distort conditional future-intent probabilities.
- Structural consistency does not establish semantic quality.
- Paraphrases derived from a common template should remain grouped during splitting.
- Synthetic train/test success must not be confused with hidden-set success.

---

## 8. Notebook 03 — Intent Classification

We evaluated classical machine learning for identifying product categories and intent.

Approaches included:

- BM25.
- Character-level TF-IDF.
- Logistic regression.
- Compact linguistic variants.

Training was expanded to 2,400 requests using compact variants.

Approximately 43,650 prefixes were generated for the experiment.

| Model | Synthetic test | Stress |
|---|---:|---:|
| Category BM25 | 92.8% | 93.0% |
| Character logistic regression | 96.0% | 92.0% |
| BM25 product resolution | 92.4% | 93.33% |

Classical models were particularly useful when category wording differed from manually authored aliases.

We preserved the trained classifiers and retrieval assets.

---

## 9. Notebook 04 — Contextual Entity Extraction

We investigated whether learned contextual extraction could outperform fixed dictionaries.

A BIO-style entity representation was used for recognizing attributes and their contextual boundaries.

### Results

- Size extraction improved from 94.8% to 99.6% on synthetic test data.
- Colour extraction improved from 97.6% to 98.4%.
- Grammar-based budget extraction remained stronger than the learned budget extractor on the synthetic benchmark.
- Integrated product accuracy reached approximately 95.2% on synthetic test and 90.33% on stress.

### Conclusion

Different attributes benefit from different models.

A hybrid attribute-level approach is preferable to assuming one model should extract every field.

---

## 10. Notebook 05 — Dynamic State Tracking

We modeled intent as evolving state rather than independent predictions at each prefix.

We compared learned and rule-based updates for:

- Setting attributes.
- Replacing attributes.
- Removing constraints.
- Tracking unresolved corrections.
- Maintaining pending values.

The rule-based tracker recovered brand removals that learned variants missed.

Pending-revision F1 reached approximately 76.81%.

A small hand-authored test achieved 20/20 correct.

Integrated final product accuracy reached:

- 95.6% on synthetic test.
- 90% on stress.

### Observation

Explicit state transitions are useful because independently classifying each prefix can create inconsistent intent histories.

The synthetic training data contained limited removal diversity and did not adequately represent all forms of exclusion.

---

## 11. Notebook 06 — Future Intent Forecasting

We investigated whether future constraints and correction risks could be predicted from observed prefixes.

Targets included:

- Whether category, colour, size, brand or budget would change.
- Whether a future correction would occur.
- Whether the request was near completion.
- Whether a current candidate would be correct.
- Remaining word count.

Classical probabilistic models were trained over observable features.

The integrated perception engine reached 98% synthetic test accuracy and 97% stress accuracy.

### Forecasting results

| Target | Test AUROC |
|---|---:|
| Future category | 95.1% |
| Future colour | 98.3% |
| Future size | 95.0% |
| Future brand | 85.5% |
| Future budget | 80.3% |
| Future revision | 64.8% |
| Completion | 95.5% |
| Candidate correctness | 95.4% |

Remaining-word regression MAE:

- 6.63 words on synthetic test.
- 9.29 words on stress.

A high-confidence threshold produced zero wrong commitments among 30 synthetic test commitments, but two wrong commitments among 52 stress commitments.

The earliness benefit was small.

### Limitations

Some diagnostics retrieved candidates at every offline prefix. This does not reproduce the search costs or cached state of a real policy.

High AUROC does not imply adequately calibrated probabilities at extreme commitment thresholds.

Predicting individual future attributes also fails to capture dependencies between future intentions.

---

## 12. Notebook 07 — Search Optimization and Optimal Stopping

We compared:

- Final-only retrieval.
- Fixed confidence gates.
- Learned search controllers.
- XGBoost-based decision models.
- Risk-sensitive commitment rules.

This notebook incorporated actual counted searches.

| Policy | Synthetic test score | Stress score |
|---|---:|---:|
| Final-only | 39.20 | 38.80 |
| XGBoost search controller | 39.20 | 38.71 |
| Fixed gate | 39.10 | 38.13 |

The public integrated agent at this stage achieved approximately 92.33% accuracy and score 37.02.

### Conclusion

Early searching and committing did not consistently outperform waiting.

The underlying risk estimates were insufficiently reliable to justify speculative actions.

---

## 13. Notebook 08 — Sequential Environment and Reinforcement Learning

We built a sequential environment with the following actions:

```text
WAIT
SEARCH
COMMIT
```

The environment tracked search results and costs, candidate state and the observed request prefix.

We used approximately 35 observable features.

Offline experience collection included:

- 400 training requests.
- 28,113 transitions.
- 26,527 WAIT transitions.
- 1,161 SEARCH transitions.
- 425 COMMIT transitions.

We investigated:

- Fitted Q-iteration.
- Double DQN.
- Offline experience replay.
- Reward-based decision learning.

### Results

| Policy | Synthetic test score | Stress score |
|---|---:|---:|
| Final-only | 39.20 | 38.80 |
| Fitted Q-iteration | 39.02 | 38.65 |
| Double DQN | 39.11 | 37.77 |

DDQN produced one wrong commitment on test and five on stress.

### Conclusion

RL did not improve the benchmark.

Possible explanations include:

- Insufficient state representation.
- Severe action imbalance.
- Limited safe early-commit examples.
- Offline distribution shift.
- Imperfect candidate probabilities.
- Small synthetic dataset.
- Insufficient counterfactual supervision.

These are hypotheses, not established causal explanations.

We have not yet tested end-to-end reinforcement learning using a pretrained language-model representation as the policy backbone.

---

## 14. Notebook 08B — Counterfactual Candidate Resolution

We identified an architectural weakness in the perception pipeline: choosing a single predicted filter combination too early discarded useful alternatives.

We instead preserved symbolic and learned hypotheses, retrieved using shared constraints and reranked candidate products.

### Results

| Benchmark | Final accuracy |
|---|---:|
| Validation | 99.67% |
| Public development | 99.0% |
| Synthetic test | 98.0% |
| Stress | 98.0% |

Public final-only score: 39.60.

A hindsight policy with one speculative search, one correct commitment and final verification produced the following reference scores:

| Benchmark | Hindsight score |
|---|---:|
| Public development | 47.30 |
| Synthetic test | 44.15 |
| Stress | 44.81 |

This was an oracle-style retrospective reference, not a deployable policy or universal upper bound.

Counterfactual value training used thousands of evaluated search and commitment branches.

The learned policy again preferred waiting.

### Important observation

Candidate-level resolution improved final accuracy more effectively than further independent attribute prediction.

---

## 15. Notebook 09 — Generalization and Hidden-Set Simulation

Public development performance was increasingly affected by iterative tuning.

We generated a new controlled robustness benchmark with 256 requests across eight families, plus 64 paired ambiguity requests.

Families included:

- Elliptical language.
- Contextual constraints.
- Unseen numerical expressions.
- Hindi-English code mixing.
- Distracting information.
- Corrections.
- Late constraints.
- Disfluent language.

The benchmark was frozen before its initial evaluation.

### Results

The Notebook 08B architecture achieved:

- 99% public development accuracy.
- Only 81.64% on the new robustness benchmark.
- 76.56% on paired ambiguity.

This was a major discovery: near-perfect public accuracy concealed semantic generalization problems.

Reported field errors included:

- Budget: 29.
- Size: 16.
- Colour: 4.
- Category: 2.
- Brand: 0.

Examples of failure modes:

- Decimal expressions such as "2.9 thousand".
- Double extra large.
- Hindi number words.
- Age references incorrectly interpreted as sizes.
- Unfamiliar colour expressions.

Unseen numerical requests were particularly difficult.

### Consequence

We shifted our focus towards pretrained neural semantic understanding.

This dataset has since been examined repeatedly and is now a diagnostic benchmark, not a genuinely blind test.

---

## 16. Notebook 10A — Multitask Multilingual Transformer

We fine-tuned mDeBERTa-v3-base, a pretrained multilingual encoder with approximately 276 million parameters.

The model was trained for multiple tasks involving current intent, future constraints, corrections and candidate-related predictions.

Training:

- Kaggle T4.
- Three epochs.
- Approximately 36,340 prefixes.
- Approximately 34.6 minutes.

### Results

Neural-only exact joint intent prediction was weak despite improvements for specific fields.

On the earlier robustness benchmark:

| Attribute | Neural accuracy |
|---|---:|
| Budget | 98.44% |
| Category | 87.50% |
| Brand | 85.55% |
| Colour | 67.19% |
| Size | 46.88% |
| Joint prediction | 18.75% |

### Conclusion

Pretrained language representations can help specific attributes substantially, especially numerical reasoning, without providing reliable complete structured predictions.

We therefore investigated attribute-level fusion.

---

## 17. Notebook 10B — Attribute-Level Expert Fusion

We evaluated approximately 34 configurations involving:

- Symbolic experts.
- Classical ML.
- Multilingual neural predictions.
- Majority voting.
- Learned routing.
- Alternative intent hypotheses.
- Candidate union and resolution.

The validation-selected configuration achieved:

| Benchmark | Accuracy |
|---|---:|
| Public development | 100% |
| Synthetic test | 97.60% |
| Synthetic stress | 95.67% |
| Earlier robustness | 85.94% |
| Paired ambiguity | 84.38% |

Public score: 39.93.

Live parity checks: 10/10.

Reported p95 final latency: approximately 35.8 ms.

A symbolic model with the neural budget expert alone achieved 91.02% on the robustness benchmark, but only 87.33% on public development.

This reinforced the importance of independent routing selection and trade-offs between distributions.

---

## 18. Notebook 11 — Qwen SLM Fine-Tuning

We decided to investigate whether a pretrained instruction-tuned generative model could solve complex semantic failures more effectively than small task-specific models.

### Model

```text
Qwen/Qwen3-4B-Instruct-2507
```

### Training

- 4-bit NF4 quantization.
- QLoRA.
- LoRA rank 16.
- Approximately 33 million trainable parameters.
- 6,000 supervised training examples.
- 600 validation examples.
- Effective batch size 16.
- One epoch.
- 375 optimizer updates.
- Dual Kaggle T4 GPUs using DDP.

A separate original single-GPU experiment was also launched. The results below refer to the completed dual-GPU experiment.

### Training target

Structured JSON containing information about:

- Current constraints.
- Predicted final constraints.
- Future attribute changes.
- Pending constraints.
- Revision risk.
- Remaining words.

The training objective was supervised intent prediction, not direct optimization of the competition's sequential reward.

### Results

| Benchmark | SLM with fallback | Validation-selected fusion |
|---|---:|---:|
| Synthetic test | 99.20% | 98.40% |
| Synthetic stress | 98.67% | 97.33% |
| Earlier robustness | 95.31% | 95.31% |
| Paired ambiguity | 98.44% | 93.75% |
| Public development | 96.00% | 100% |

### Robustness family performance

| Family | Selected policy accuracy |
|---|---:|
| Elliptical | 100% |
| Contextual | 100% |
| Numerical | 100% |
| Corrections | 100% |
| Disfluent | 100% |
| Distractor | 93.75% |
| Late constraints | 93.75% |
| Code-mixed | 75% |

### Future forecasting remained weak

On the robustness benchmark:

- Current prefix intent exact match: approximately 70.80%.
- Predicted final intent exact match at probes: approximately 16.81%.
- Future constraint prediction exact match: approximately 23.45%.
- Revision classification accuracy: approximately 89.38%.

On paired ambiguity probes, predicted exact final intention was 0%, despite very strong completed-request performance.

### Conclusions

The SLM substantially improved semantic understanding.

However:

- Knowing the completed request is not equivalent to forecasting the incomplete request.
- The SLM was not directly trained for product stability or decision value.
- It did not solve anticipation.
- Generation latency is a deployment concern.

### Preserved assets

Private Hugging Face adapter:

`https://huggingface.co/Dash10107/agentx-qwen4b-ddp/`

The adapter is also included in the final runtime archive.

All 1,920 cached request predictions across nine evaluation splits were preserved.

The dual-GPU training and evaluation workflow took approximately six to seven hours in the actual Kaggle session.

---

## 19. Notebook 12A + 12B — Probabilistic and Neural World Models

We explored joint future-intent modeling instead of treating future attributes as independent predictions.

Five models were compared:

1. Independent probabilistic baseline.
2. Markov-style conditional world model.
3. Nearest-neighbour continuation model.
4. GRU autoregressive model.
5. Transformer autoregressive model.

The models used Monte Carlo samples to represent possible future intentions.

Training used approximately 2,400 requests and 23,632 prefixes.

Both neural networks trained for five epochs.

### Joint future coverage

Correct future state present among 48 samples:

| Model | Synthetic test | Earlier robustness |
|---|---:|---:|
| Independent | 31.8% | 32.3% |
| Markov | 32.7% | 30.8% |
| KNN | 30.3% | 29.6% |
| GRU | 31.1% | 32.7% |
| Transformer | 29.0% | 28.0% |

The more complex neural architectures did not consistently outperform classical probability models.

### Decision results

All five models selected conservative waiting.

Public development:

| Policy | Score |
|---|---:|
| Wait | 40.00 |
| Prefetch only | 38.02 |
| Singleton commitment | 40.91 |

The singleton policy produced 20 wrong commitments on public development and 26 on the 64-request paired ambiguity benchmark.

### Architectural weakness

The experiment performed speculative retrieval before deciding whether searching was valuable.

Even without incorrect commitments, unnecessary searches reduced the score.

---

## 20. Notebook 13 — Candidate-Aware Planning

We introduced two decision gates:

1. Estimate the value of searching before calling the search tool.
2. Evaluate commitment risk after retrieval.

The planner reused classical perception experts and the Markov world model.

Training included:

- 835 candidate-risk examples.
- 1,613 pre-search value examples.
- Only 30 incorrect candidates among the risk examples.

### Results

| Benchmark | Waiting score | Learned planner | Wrong commits |
|---|---:|---:|---:|
| Policy selection | 40.00 | 40.17 | 0 |
| Synthetic test | 39.03 | 38.36 | 2 |
| Synthetic stress | 38.92 | 38.93 | 2 |
| Earlier robustness | 32.66 | 32.00 | 3 |
| Public development | 40.00 | 39.32 | 5 |
| Paired ambiguity | 35.00 | 16.41 | 15 |

The planner failed to generalize safely and was not selected for deployment.

The perception backbone differed from the later final Qwen architecture, so these scores should not be interpreted as regressions of that final architecture.

### Main conclusion

Small improvements on policy-selection data were not sufficient evidence of reliable anticipation.

Paired ambiguity tests exposed substantial overconfidence.

---

## 21. Notebook 14 — Final Integrated Architecture

We consolidated the successful components and preserved unsuccessful approaches as research ablations.

### Selected architecture

```text
Streaming request
    ↓
Symbolic reader + classical perception experts
    ↓
Dynamic intent state and alternative hypotheses
    ↓
Experimental world-model and risk controller
    ↓
Conservative waiting policy
    ↓
Fine-tuned Qwen3-4B final semantic prediction
    ↓
Symbolic/Qwen candidate fusion
    ↓
Counted product retrieval
    ↓
Final recommendation
```

The experimental world model and planner are available in the research system but do not produce active early search or commitment in the frozen selected policy.

The mDeBERTa model is not an active dependency in the frozen final runtime.

The final model does not invoke Qwen at every word. Expensive semantic inference happens at final verification.

### Adaptive computation

We evaluated selective Qwen invocation as a cost-saving strategy.

It reduced public Qwen calls by approximately 81% while maintaining public accuracy.

However, earlier robustness accuracy fell from 95.31% to 85.94%.

Consequently, the quality-first architecture was retained.

---

## 22. Final Results

| Benchmark | Accuracy | Official score | Evaluation |
|---|---:|---:|---|
| Starter baseline | 52.67% | 20.00 | Official public baseline |
| Public development, 300 | 100% | 40.00 | Live GPU |
| New controlled benchmark, 64 | 100% | 40.00 | Live GPU |
| Synthetic test, 250 | 98.80% | 39.51 | Cached replay |
| Synthetic stress, 300 | 97.67% | 39.05 | Cached replay |
| Earlier robustness, 256 | 95.31% | 38.13 | Cached replay |
| Paired ambiguity, 64 | 93.75% | 37.50 | Cached replay |

### Public live evaluation

- 300/300 correct recommendations.
- Zero wrong commitments.
- Exactly one search per request.
- Zero wasted searches.
- 300/300 live versus cached decision parity.
- Early commitment share: 0%.

### Runtime performance

| Metric | Result |
|---|---:|
| Median final GPU inference | 8.93 seconds |
| P95 final GPU inference | 9.90 seconds |
| Peak allocated GPU memory | 3.75 GiB |
| Reported p95 streaming observation latency | 0.0025 ms |

The observation latency reflects the inexpensive streaming path, not continuous Qwen reasoning.

The CPU fallback also achieved 100% on public development and the new 64-request controlled benchmark.

Its performance on harder previously studied examples is weaker than the Qwen architecture.

### Interpretation

The system has strong evidence of final-intent understanding and retrieval.

It does not demonstrate successful early commitment.

The official hidden dataset has not been evaluated.

The 64-request controlled benchmark is internally generated and cannot replace the organizers' hidden test.

Zero wrong commitments is partly a consequence of abstaining from all early commitments.

---

## 23. Overall Experimental Journey

| Notebook | Research area | Outcome |
|---|---|---|
| 00 | EDA and oracle analysis | Understood environment |
| 01 | Symbolic parsing | Strong public baseline |
| 02 | Synthetic data engineering | Larger training environment |
| 03 | Intent classification | Useful classical models |
| 04 | Entity extraction | Attribute-specific improvements |
| 05 | State tracking | Explicit revision handling |
| 06 | Future forecasting | Weak actionable calibration |
| 07 | Search optimization | Waiting remained stronger |
| 08 | Fitted Q-learning and DDQN | No consistent improvement |
| 08B | Counterfactual candidate resolution | Improved final accuracy |
| 09 | Robustness benchmark | Exposed semantic failures |
| 10A | Multilingual transformer | Useful individual attributes |
| 10B | Expert fusion | Improved generalization |
| 11 | Qwen QLoRA | Major semantic improvement |
| 12 | Classical and neural world models | Weak future-state coverage |
| 13 | Candidate-aware planning | Failed commitment generalization |
| 14 | Final integrated architecture | Verified score 40 |

Not all investigated techniques are deployed in the selected runtime.

---

## 24. Main Unresolved Problems

### A. Reliable anticipation

The current architecture waits until completion.

We need a reliable method for identifying products that are unlikely to change under plausible future constraints.

### B. Future intent uncertainty

Even strong SLMs struggle to predict user preferences that have not yet been expressed.

There may be irreducible uncertainty in many prefixes.

### C. Product stability

Predicting the exact future intent may be unnecessary.

Different final constraints may still lead to the same product.

The relevant quantity may instead be:

```text
P(final target equals candidate | observed prefix, search history)
```

This probability must be calibrated, particularly for rare, high-confidence commitments.

### D. Search optimization

Searching reveals catalogue information, not unspoken customer preferences.

A policy should determine whether the information obtained by searching justifies its cost.

We have not adequately explored learning the actual search-query action space, including different combinations of known and hypothesized constraints.

### E. Distribution shift

Synthetic training distributions may differ substantially from genuine shopping behavior.

Future-event probabilities may be especially sensitive to artificial template ordering and correction frequency.

### F. Latency

The final Qwen generation path takes approximately nine seconds on Kaggle T4.

A practical streaming architecture may require a smaller encoder or SLM, compact prediction heads, distillation, or other inference optimizations.

### G. Competition compliance

The problem statement explicitly requires early searching and commitment decisions.

Our frozen final-only architecture may not fully satisfy these mandatory capabilities, despite its strong final-accuracy score.

This should be independently assessed before submission.

---

## 25. Proposed Research Directions — Not Yet Validated

We are considering a second-generation architecture, but do not want reviewers to assume these proposals are necessarily optimal.

### 25.1 POMDP formulation

Potential hidden state:

- Complete customer intent.
- Future corrections and constraints.
- Target product.

Potential observations:

- Words received so far.
- Search results.
- Current candidate set.
- Search history.

Potential actions:

- WAIT.
- SEARCH with selected constraints.
- COMMIT to a selected product.
- Final verification.

Potential reward:

The exact official evaluator objective.

The environment must faithfully reproduce the evaluator's timing, search costs, commitment penalties, candidate accessibility and request completion behavior.

### 25.2 Counterfactual continuation groups

Rather than generating unrelated requests, construct multiple plausible continuations sharing an identical prefix.

For example:

```text
Shared prefix:
"I want black running shoes from Nike"

Continuation A:
"size nine under four thousand"

Continuation B:
"size nine under five thousand"

Continuation C:
"size ten under four thousand"

Continuation D:
"actually white, size nine"
```

Some continuations may produce the same target while others change it.

Learn:

- Candidate survival probability.
- Product stability.
- Conditional ambiguity.
- Expected action value.
- When additional words provide meaningful information.

Identical observable histories must not receive contradictory deterministic policy supervision merely because their hidden continuations differ.

Synthetic continuation probabilities must also be assessed for realism.

### 25.3 Smaller language-model controller

Potential backbones:

- Existing Qwen3-4B adapter.
- Qwen3-0.6B.
- Qwen3-1.7B.
- Other efficient pretrained language models.
- Multilingual encoders with specialized prediction heads.

Possible outputs:

- Current intent.
- Candidate stability.
- Revision probability.
- Completion probability.
- Search value.
- Action probabilities.
- Expected future reward.

A smaller streaming model could coexist with the stronger 4B final verification expert.

### 25.4 Supervised learning followed by RL

Potential progression:

```text
Pretrained language model
    ↓
Supervised semantic learning
    ↓
Counterfactual product-stability supervision
    ↓
Imitation learning / action-value prediction
    ↓
Sequential environment interaction
    ↓
Constrained reinforcement learning
    ↓
Independent risk calibration
```

Potential algorithms:

- PPO.
- Constrained PPO.
- GRPO.
- Offline RL.
- Decision Transformer.
- DAgger-style imitation learning.
- Model-based RL.
- Monte Carlo belief-state planning.
- Model predictive control.

We have already tested classical offline RL, but not this proposed pretrained language-model policy formulation.

RL should only be adopted if it outperforms supervised policies and simpler optimal-stopping baselines.

### 25.5 Alternative methods

Other research directions include:

- Bayesian decision theory.
- Value of information.
- Sequential hypothesis testing.
- Distributionally robust decision-making.
- Conformal prediction and selective classification.
- Contrastive product representation learning.
- Knowledge distillation.
- Candidate-set prediction.
- Risk-sensitive optimal stopping.
- Search-query optimization.
- Cost-sensitive classification.

These are candidates for investigation, not claims of successful implementation.

---

## 26. Resources and Constraints

Available resources include:

- Existing trained Qwen3-4B QLoRA adapter.
- Trained classical ML experts.
- Symbolic reader and state tracker.
- Markov, GRU and Transformer world models.
- Previous RL environments and trained controllers.
- Synthetic training datasets.
- Historical evaluation reports.
- All 1,920 cached Qwen predictions.
- Official starter evaluator and search tools.
- Kaggle T4 GPU access.
- Complete research notebook archive.

Training additional large models is expensive relative to the remaining submission timeline.

We would prefer experiments that reuse existing representations and checkpoints where possible.

The verified 40-point architecture should remain unchanged as a fallback while a second-generation policy is developed.

---

## 27. Repository and Verification

Repository archive:

`AgentX_GitHub_Repository.zip`

Reported contents:

- Approximately 255 MiB.
- 793 files.
- 27 notebooks.
- Final GPU runtime.
- CPU fallback.
- Research inputs and results.
- Trained model assets.
- Official evaluator.
- Architecture documentation.
- Abstract draft.
- Verification tools.

Suggested entry points:

```text
README.md
docs/ARCHITECTURE.md
docs/NOTEBOOK_INDEX.md
notebooks/14_final_agentx_architecture.ipynb
evaluation/final_report/
evaluation/starter/
runtime/agent.py
fallback/
research/qwen_fusion/artifacts/results/
research/early_archive/  (not included in this repository)
```

The final runtime includes the trained adapter, tokenizer and configuration. The frozen Qwen base model is downloaded separately using a pinned revision.

The runtime was audited for adapter integrity, Python syntax, official interface compatibility and separation from evaluation datasets and caches.

The live GPU evaluation was performed on Kaggle. Independent local runtime replay using cached predictions reproduced all 300 public decisions, but was not an independent rerun of live CUDA generation.

Historical notebooks are preserved; not every notebook has been rerun in the final repository layout.

---

## 28. Competition Rubric and Submission

According to the original competition PDF:

| Criterion | Points |
|---|---:|
| Benchmark performance | 25 |
| Technical depth | 20 |
| Robustness | 15 |
| Innovation | 15 |
| Feasibility, cost and scale | 15 |
| Presentation and Q&A | 10 |

Round 1 excludes the final presentation component and rescales the remaining 90 points.

Submission deliverables include:

- Abstract, maximum 500 words.
- Three-minute demonstration video.
- Code repository.
- Public development evaluation outputs.

The rubric also references a one-page architecture note.

Round 1 deadline stated in the PDF: November 30, 2026, 11:59 PM IST.

The competition PDF should be consulted for authoritative requirements and any subsequent updates.

---

## 29. Evidence Quality and Review Instructions

The research should be assessed using several evidence levels:

1. Actual live official-evaluator execution.
2. Replay using cached model predictions.
3. Synthetic validation and test experiments.
4. Retrospective development-set analysis.
5. Hindsight oracles.
6. Proposed but untested hypotheses.

These evidence levels are not equivalent.

In particular:

- Public development performance is not hidden-test performance.
- A previously inspected robustness benchmark is not a blind test.
- Synthetic test distributions may share biases with training.
- Cached replay does not establish live inference latency.
- Oracle performance does not establish achievable policy performance.
- Zero wrong commitments does not demonstrate successful anticipation when no early commitments occur.
- Extensive experimentation does not automatically imply architectural optimality.

Historical numerical results in this handover are drawn from recorded notebook summaries and research reports. They should be cross-checked against the original artifacts when conducting a formal reproducibility audit.

---

## 30. Central Questions for Independent Reviewers

We want to understand:

1. Did we formulate the problem correctly?
2. Why have nearly all decision policies preferred waiting?
3. Are we predicting the wrong targets?
4. Is our synthetic environment realistic enough for policy learning?
5. Can a smaller SLM provide a better streaming state representation?
6. Should we train directly for candidate stability and action value?
7. Would language-model reinforcement learning address our previous failures?
8. Would Bayesian planning or simpler optimal stopping be more effective?
9. How can we learn to choose search filters rather than merely deciding whether to search?
10. How can we improve the score from 40 towards 50 without sacrificing generalization?
11. What is the achievable earliness given genuinely indistinguishable prefixes?
12. What would an independent researcher build differently from the beginning?

We are open to substantially changing our architecture if the evidence supports doing so.

The objective is not to defend the current solution. The objective is to discover a better one.