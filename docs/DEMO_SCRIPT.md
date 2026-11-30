# 3-minute demo video: script

Screen layout: a terminal on the left running `demo.py --delay 0.35` (words stream in one at a time,
with live filters and events). Slides or code on the right when needed. The times are targets.

---

**0:00–0:20 · The problem** (slide: the score formula)

> "A shopper is typing, one word at a time. Our agent has to guess the filters as the words arrive, find
> the product, and show it as early as is *safe*. A wrong early guess costs 2.5 times what a right answer
> earns. So the real task is knowing when you can't be wrong yet."

**0:20–0:45 · The key insight** (slide: the two Phase 0 facts)

> "First we checked public dev: all 300 targets are the cheapest product matching the filters. When that
> match is within budget, the cap doesn't change which product is cheapest. What can change it is a
> colour, size, brand or category that hasn't been said yet, or a correction."

**0:45–1:25 · Demo 1: a correction mid-sentence**

```bash
python demo.py --delay 0.35 "I want Strydo running shoes in white, size nine, sorry, I meant size ten, under four thousand for my sister"
```

Point at the screen as it plays:
> "Category and brand arrive, then white, then size 9. The agent *waits*: a comma could start a correction,
> and here it does. 'sorry, I meant size ten'. The size updates to 10 and the twist is resolved. The price
> phrase can't move the cheapest match, so it commits now, with one search: the white size-10 Strydo
> shoes. Final answer, same product."

**1:25–1:55 · Demo 2: Hindi–English code-mixing**

```bash
python demo.py --delay 0.35 "mujhe kaala Urbanyx jacket saadhe teen hazaar tak, M size chahiye please"
```

> "'kaala' is black, 'saadhe teen hazaar tak' is up to 3,500, 'M size' is medium. When 'chahiye' arrives,
> the request is closing and every slot is filled, so it commits."

**1:55–2:10 · Demo 3: committing early, and when not to**

```bash
python demo.py --delay 0.35 "Loomsy white dress size M not more than one thousand five hundred"
python demo.py --delay 0.35 "show me Tanaro kurta in beige, not more than 1k. oh and like XL for office"
```

> "First request: brand, colour, category and size are all known early. The price can't change the
> cheapest match, and enough of the request is still to come that the expected gain beats the calibrated
> risk: it commits at word 7 of 12. Second request: after '1k.' the size is still missing, and a full
> stop often comes before a late constraint. It waits for 'XL', then commits."

**2:10–2:45 · How it works** (slides: pipeline diagram, then `train/lambda_sweep.html`)

> "Three tiers. First, a pure-Python incremental parser: a longest-match lexicon, English, Hinglish and
> Devanagari Hindi number/colour grammar, explicit negation and contrastive handling ('instead of',
> 'rather than', 'not', 'nahi'), and 'last mention wins' for corrections. Second, a 12-layer multilingual
> E5-small encoder (64.5 MB int8 ONNX, ~7.8 ms on CPU), distilled on AWS SageMaker A10G from our fine-tuned
> Qwen3-4B SFT adapter (`Dash10107/agentx-qwen4b-ddp`) and fused via catalogue-constrained Bayesian decoding
> whenever rules are unsure. Third, a reproducibly trained 5-MLP expected-value commit rule with isotonic
> calibration and deep-ensemble epistemic UCB (lambda = 2.75, beta = 1.5), plus a tunable wasted-search cap
> (`--max-wasted`) and optional speech-to-text voice input (`--audio` / `--mic`)."

**2:45–3:00 · Results** (slide: the ablation table)

> "On public dev: 100% accuracy, zero wrong commits, 301 searches for 300 requests, 0.21 ms per word, and
> a score of 45.25 (baseline 20.0). Across all six research suites: 1,234 of 1,234 (100%) with zero wrong
> commits. Across 900 fresh held-out-wording stress requests: 99.78% accuracy, zero wrong commits, scores
> 41.3 to 42.1. Thank you."

---

Recording tips: run each command once beforehand so the terminal is warm. Use a large font (≥ 16 pt)
and keep the `#  word  category  colour  size  brand  max ₹  event` header visible. Optional bonus clip:
run `python demo.py --max-wasted 1 "I want black running shoes from Pacevo size nine under 4000 please"`
to show early `k=10` remote prefetching + zero-waste reuse, or `"noir Strydo pullover large"` to show
zero-shot multilingual E5 semantic rescue.

Verified on 2026-12-01 (IST), Python 3.12 / macOS arm64 with the SageMaker multilingual E5 reader enabled:
the four commands commit at words 14/20, 11/12, 7/12 and 14/16 respectively, each using one search.
This script is not a recorded video; rehearse and check the final recording stays within three minutes.
