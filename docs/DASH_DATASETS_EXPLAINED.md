# How we used Dash's datasets, in plain language

This note explains, without jargon, what we did with the test datasets Dash added to the repository,
what we changed, and how the scores moved. The technical record lives in `HANDOVER.md` and
`train/retrain_round5.md`.

**Recheck, 2026-11-30 (IST):** the current shipped agent was rerun on all six datasets on macOS
arm64. The paired result below is corrected to 63/64; three direct official-evaluator repetitions
confirmed it. See [the submission recheck](SUBMISSION_RECHECK.md) for evidence and environment details.

## First, what the agent does

Imagine a shopper typing a request one word at a time:
*"I want white Strydo running shoes, size nine, under four thousand…"*

Our agent reads the words as they arrive and works out what the shopper wants: the type of product,
the colour, the size, the brand and the budget. It then picks the right product from the shop's
catalogue. If it is confident early, it can show the product before the shopper has finished typing,
and that earns extra points. But showing a **wrong** product early is heavily punished. So the agent
has to know when it is safe to answer early and when it should wait.

How points work, roughly:

- A correct final answer earns 40 points (the score is an average over all requests).
- Answering early and correctly adds up to 60 points, scaled by the share of words still to arrive.
- An early wrong guess costs far more than a right answer earns.

Perfect final answers with no early commits and one search each score 40. A score above 40 means
early-answer rewards outweighed any penalties; it does not by itself prove there were no wrong commits.

## What Dash gave us

Dash added **1,234 test requests in six sets**, written in styles our agent had not seen before.
These ranged from formal ("Final specs, please: sneakers, white, made by Loomsy…") to long
template-style lists, unusual phrasing and Hindi number words. Dash also included the results of the
team's earlier system on the same sets, so the two could be compared.

## What the tests revealed

Our agent was perfect on its original practice set (score 45.1), but Dash's sets exposed real
weaknesses:

| Test set | Requests | Our accuracy before | Our score before |
| --- | --- | --- | --- |
| Practice set (the original one) | 300 | 100% | 45.1 |
| Controlled new set | 64 | **37.5%** | **15.0** |
| Synthetic test | 250 | 92.0% | 36.8 |
| Synthetic stress | 300 | 97.0% | 38.8 |
| Robustness | 256 | 96.1% | 39.7 |
| Paired ambiguity | 64 | 95.3% | 38.1 |

The controlled set was the big failure: the agent got only 24 of 64 right. The good news was that it
**never showed a wrong product early** on any set. It was simply reading some requests wrongly at the
end.

## Why it went wrong, and what we fixed

We looked at every failed request and found a handful of simple causes.

1. **Over-eager spelling correction.** The agent forgives typos, so "bleu" is read as blue. But it
   was also "correcting" normal words: in *"the size must **read** M"* it read "read" as **red**, and
   in *"on second thought **choose**…"* it read "choose" as **chrome** (silver). That wiped out the
   colour the shopper had clearly said.
   **Fix:** a guessed typo may fill in a missing detail, but it may not overwrite something the
   shopper said clearly. The one exception is a genuine misspelt correction such as "khaki, no no,
   navvy".
2. **"Everyday trainers" meant the wrong shoe.** The agent always read "trainers" as running shoes,
   but "casual trainers" and "everyday trainers" mean sneakers. **Fix:** a casual word in front now
   makes them sneakers.
3. **Missing Hindi numbers.** Waist sizes like *chauntees* (34) and *chhattees* (36) were not in its
   vocabulary. **Fix:** we added the Hindi numbers 21 to 49.
4. **Ordinary words made it too cautious.** Words like "together", "include" and "exactly" were
   treated as unknown, and the agent refuses to answer early when it sees an unknown word. So it
   almost never answered early on these sets. **Fix:** we taught it common everyday words, plus
   phrases that really matter, such as "price ceiling", "cannot go over", "replace that with" and
   "one last requirement".
5. **A mistake we caught in our own fix.** After fix 4, lists like *"size 9, also include white, also
   include…"* made the agent think a change of mind had already happened. It then answered too early,
   just before the shopper really did change their mind, and made 31 wrong early guesses. **Fix:**
   the same connecting phrase repeated is treated as a list, not a change of mind. Wrong guesses went
   back to zero.

## The results after the fixes

| Test set | Accuracy before → after | Score before → after | Wrong early guesses after |
| --- | --- | --- | --- |
| Practice set | 100% → 100% | 45.1 → **45.1** | 0 |
| Controlled new set | 37.5% → **100%** | 15.0 → **40.0** | 0 |
| Synthetic test | 92.0% → **100%** | 36.8 → **40.5** | 0 |
| Synthetic stress | 97.0% → **99.7%** | 38.8 → **40.6** | 0 |
| Robustness | 96.1% → **100%** | 39.7 → **42.9** | 0 |
| Paired ambiguity | 95.3% → **98.4%** | 38.1 → **40.1** | 0 |
| Our own 7 stress sets | 98.7–100% (unchanged or better) | 40.7–41.2 → 40.9–41.4 | 0 |

The six regression sets improved or stayed level, with **zero wrong early guesses on those sets**.
The seven stress-set results above are team-reported and were not repeated in this recheck.

To make sure we had not just memorised Dash's sets, we also created brand-new test requests that
nobody had looked at. The new version scored slightly higher on them than the old one, and it made no
more mistakes than before.

## Did we "train" on Dash's data?

Yes, we tried, in two ways.

**1. Learning from the mistakes (adopted).** The fixes above came from studying where the agent
failed on Dash's sets. This is what moved the scores.

**2. Retraining the decision model (tried, not adopted).** The agent has a small neural network that
decides *when* it is safe to answer early. We retrained it on a laptop GPU in three versions:

- **A** learned from our usual 20,000 made-up practice requests;
- **B** learned from those plus four of Dash's sets;
- **C** learned from the same data as B, with Dash's sets counted five times as heavily.

We kept some data completely away from training to test them fairly: the practice set, Dash's
controlled set, our own stress sets and 9,900 brand-new requests.

| Version | Practice score | Wrong early guesses on our stress sets | Wrong early guesses in 9,000 new requests |
| --- | --- | --- | --- |
| **Current model (kept)** | **45.1** | **0** | **4** |
| B (with Dash's sets) | 45.1 | 2 | 4 |
| C (Dash's sets × 5) | 45.8 | 2 | 17 |

The retrained versions did answer earlier on the data they had studied; C scored 44.7 on the
robustness set, against 42.9. But on requests they had never seen, they made more wrong early guesses.
That is the classic sign of a model learning its homework rather than the subject. Since showing a
wrong product is the one thing we most want to avoid, **we kept the current model**.

## In one paragraph

Dash's new tests showed that our agent misread some kinds of wording, worst of all on one set where it
got only 37.5% right. We found the causes: over-eager typo correction, a shoe-name mix-up, missing
Hindi numbers and too much caution with everyday words. The local recheck found 100% accuracy on
four of the six sets, 99.7% on synthetic stress and 98.4% on paired ambiguity, with zero wrong early
guesses on these six sets. We also tried
retraining the agent's "when to answer" brain on Dash's data. It looked better on the data it had
seen but made more mistakes on new data, so we kept the original. On the original practice set the
score stays at 45.1.

## Honest caveats

- Because we used Dash's sets to find these bugs, they are now "practice material" rather than a
  truly fresh exam. The brand-new requests we generated are the fairer check.
- The real competition will use requests none of us have seen, so scores there may differ.
