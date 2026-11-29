# Knowing When You Can't Be Wrong Yet: A Safe Anticipatory Shopping Agent

**Problem.** A shopping request arrives one word at a time. The agent must read the filters so far,
find the product and show it as early as is safe. A wrong early commit costs 2.5 times a correct
answer, so the real problem is certainty, not speed.

**Insight.** In all 300 development requests, the target is the cheapest catalogue product matching
the requested filters. So one search with the final filters is enough, and a price cap never changes
the answer: if anything fits under the cap, the cheapest does. Only category, colour, size, brand and
corrections move the target. The agent reads the price but never searches with it.

**Approach.** Three layers:

1. *An incremental parser in pure Python.* Every word re-parses the prefix (about 0.2 ms/word),
   combining:
   * a longest-match lexicon from the catalogue vocabulary and general knowledge (*floaters* → sandals,
     *kaala* → black);
   * a number grammar for English, digits and Hindi (*forty five hundred*, *1.5k*, *saadhe teen hazaar*,
     *das number*);
   * catalogue-checked sizes and fuzzy matching for typos;
   * a "last mention wins" rule per slot, handling corrections ("black, oops, grey"), late
     constraints and code-mixing.
2. *A calibrated expected-value commit rule.* At each word, a small network estimates p, the chance the
   current product is not the final one, and r, the share of the request still to come. It commits when
   (1 − p)·0.6·r > λ·p. Trained on a GPU from 20,000 synthetic replays and isotonically calibrated, it
   runs in pure Python. Hard guards come first: nothing is committed while a phrase is unfinished, a
   word is unknown or a reading relies on fuzzy matching. Unfilled attributes pinned by the catalogue
   cannot change the answer. The margin λ = 2.75 was chosen by cross-validation, under a budget of one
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
| Searches per request | 1.53 | 1.00 |
| Score | 20.0 | 45.1 |

On three fresh 300-request stress sets with unseen wording, accuracy was 0.997, 0.990 and 0.993 with
zero wrong commits (a parser bug found on the second was fixed after scoring). A smaller margin scores
48.3 on development data but makes nine wrong commits. We reject that trade: shoppers shown the wrong
product lose trust.

*Developed with the help of an AI coding assistant (Claude, by Anthropic).*
