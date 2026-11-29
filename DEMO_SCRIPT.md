# 3-minute demo video: script

Screen layout: a terminal on the left running `demo.py --delay 0.35` (words stream in one at a time,
with live filters and events). Slides or code on the right when needed. The times are targets.

---

**0:00–0:20 · The problem** (slide: the score formula)

> "A shopper is typing, one word at a time. Our agent has to guess the filters as the words arrive, find
> the product, and show it as early as is *safe*. A wrong early guess costs 2.5 times what a right answer
> earns. So the real task is knowing when you can't be wrong yet."

**0:20–0:45 · The key insight** (slide: the two Phase 0 facts)

> "First we checked the data. The target is always the cheapest product matching the filters: 300 out of
> 300. So the price cap can never change the answer, and one search is enough. What *can* change it is a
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

> "First request: brand, colour, category and size are all known by word 5. The price can't change the
> cheapest match, and most of the request is still to come, so the expected gain beats the risk of a late
> correction: it commits at word 5 of 12. Second request: after '1k.' the size is still missing, and a full
> stop often comes before a late constraint. It waits for 'XL', then commits."

**2:10–2:45 · How it works** (slides: pipeline diagram, then `train/lambda_sweep.html`)

> "Three layers. A pure-Python incremental parser: a longest-match lexicon, a number grammar for English
> and Hindi, fuzzy matching for typos, and 'last mention wins' for corrections. An expected-value commit
> rule. A small network, trained on a GPU from replays of 20,000 synthetic requests and calibrated,
> estimates the chance the answer will still change, and how much of the request is left. It commits when
> the expected gain beats the risk by a safety margin. This chart is that margin. Go lower and you score
> more on dev, but wrong commits climb. We picked the lowest margin with zero wrong commits on every held-out
> set. Finally, an optional MiniLM model reads wording the rules don't know."

**2:45–3:00 · Results** (slide: the ablation table)

> "On dev: 100% accuracy, zero wrong commits, exactly one search per request, about 0.2 ms per word.
> The score goes from 20 to 45. On three fresh stress sets of new wording, the agent still makes zero
> wrong commits. Thank you."

---

Recording tips: run each command once beforehand so the terminal is warm. Use a large font (≥ 16 pt)
and keep the `#  word  category  colour  size  brand  max ₹  event` header visible.
