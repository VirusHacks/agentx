# Knowing When You Can't Be Wrong Yet: A Safe Anticipatory Shopping Agent

**Problem.** Shopping requests arrive word by word. The agent must identify and show the right product
early. A wrong early commitment costs 2.5 times the reward for a correct final answer.

**Insight.** In all 300 development requests, the target is the cheapest catalogue product matching
the requested filters. When a matching product is within budget, the price cap does not change
which match is cheapest. This assumes a satisfiable request. Category, colour, size, brand and
corrections move the target. The agent reads the price but never searches with it.

**Approach.** Three layers:

1. *An incremental parser in pure Python.* Each word triggers a prefix parse, combining:
   * a longest-match lexicon from the catalogue vocabulary and general knowledge (*floaters* → sandals,
     *kaala* → black);
   * a number grammar for English, digits and Hindi;
   * catalogue-checked sizes and fuzzy matching for typos;
   * a "last mention wins" rule per slot, handling corrections ("black, oops, grey"), late
     constraints and code-mixing.
2. *A calibrated expected-value commit rule.* At each word, a small network estimates p, the chance the
   current product is not the final one, and r, the share of the request still to come. It commits when
   (1 − p)·0.6·r > λ·p. Trained on a GPU from 20,000 synthetic replays and isotonically calibrated, it
   runs in pure Python. Hard guards come first: nothing is committed while a phrase is unfinished, a
   word is unknown or a reading relies on fuzzy matching. Catalogue consistency helps assess missing
   attributes; later corrections remain a risk. The margin λ = 2.75 was chosen by cross-validation, under a budget of one
   wrong commit per 300 requests.
3. *An optional learned reader.* MiniLM-L6, fine-tuned on 413,000 prefixes from a catalogue-only
   synthetic grammar (RTX 4060, 3 minutes per epoch), exported to int8 ONNX (about 4 ms per call) with
   a pure-Python tokenizer. It runs only on unfamiliar wording, filling only slots the rules could not
   read. Letting it override rules or relax guards caused held-out errors; we removed that. Without
   onnxruntime the rules run alone.

**Results.** On the development set:

| | Baseline | Our agent |
| --- | --- | --- |
| Accuracy | 0.527 | 1.000 |
| Wrong commits | 0 | 0 |
| Searches per request | 1.53 | 1.0033 (301/300) |
| Score | 20.0 | 45.1 |

The latest local check across six datasets answered 1,232/1,234 correctly with zero wrong commits.
Paired-set accuracy was 63/64. These sets informed parser fixes
and are regression data. A separate team-reported evaluation found four wrong commits in 9,000 fresh
synthetic requests. Hidden-test performance is unknown.

**Cost and feasibility.** CPU inference uses local weights and no paid API calls: API cost is $0 per
request. Hardware and electricity costs are excluded. The reader is about 22 MB; training used an
RTX 4060. Total training cost was not recorded.

*Developed with the help of an AI coding assistant (Claude, by Anthropic).*
