# F00053 · A longer absence

**Complete · 2026-12-27** · [Plan](../tasks/00040-long-absence.md) · [Code](../dev/long_absence.py) · [Makefile](Makefile)

**The pair preserved the first skill for 6,656 updates away.** Before any
return examples, a single learner lost 0.408–0.616 bits per byte on familiar
text. The two-branch system slightly improved all four familiar scores.
On the next eight visits, the pair saved 0.163 and 0.171 bits per byte
over the single learner. Both orders passed every primary criterion.

[Explore the two branches](/home/user/data/research/llm-fundamentals/exp_00053/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00053/summary.json)

## Extend one part of the stream

S is normalized Shakespeare and G is GPT-4 TinyStories. Start with the
[F00045](../00045-recruit-on-surprise/README.md) learner in each order.
It pretrained on only the first source, then trained on 256 fresh excerpts
of that source. Its prediction errors triggered an alarm after 7 new
excerpts in SG and 3 in GS. The learner kept its moving average as a
second branch called Saved. This experiment inherits those exact splits.

Recreate the first 512 updates on the new source including that delay.
Use 6,144 more, the first shuffled pass through the new source’s original
F00033 training text, before returning to the F00045 final eight visits.
The extra targets are new to the learner in that direction. Each update
has one excerpt with 128 causal targets. The model sees only the preceding
characters within that excerpt. The branch probabilities carry over between
excerpts and visits. Both predictors run on every target after recruitment.

**Fixed** always updates Live and leaves Saved frozen. Its predictions
can use both models. **Single** is the identical Live learner on its own.
**Winner** updates whichever of its two models predicted the just-observed
excerpt better. Both arms make predictions with a causal mixture based
only on past losses, assuming a 1/256 switch probability per byte. The
controls and Winner use the same low learning rate, 0.0001, with 64-step
warmup on Saved if trained. They have no source labels or training replay.

## Before the first return

Lower bits per byte are better. The probes for each text use two separate
passages. Before means the single learner just before the initial change.
The next column is Winner’s pair after only 512 new updates. All remaining
columns show the scoring point **6,656**. Live and Saved are the two
individual learners of Winner. The pair has no label telling it which one
will do better.

| Order | Probe | Role | Before | Pair at 512 | Single | Live | Saved | Pair |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Original S | Familiar | 2.49008 | 2.47583 | 2.89851 | 2.89932 | 2.47494 | 2.46998 |
| SG | Later S | Familiar | 2.43492 | 2.42223 | 2.84758 | 2.84746 | 2.41983 | 2.41812 |
| SG | Original G | New | 2.58665 | 2.14118 | 1.83230 | 1.83290 | 2.53771 | 1.83348 |
| SG | Later G | New | 2.59300 | 2.10824 | 1.76542 | 1.76620 | 2.54139 | 1.76756 |
| GS | Original G | Familiar | 1.70545 | 1.68996 | 2.24838 | 2.24945 | 1.68977 | 1.68606 |
| GS | Later G | Familiar | 1.61901 | 1.60956 | 2.23452 | 2.23513 | 1.60786 | 1.60703 |
| GS | Original S | New | 3.21794 | 2.66290 | 2.54624 | 2.54814 | 3.16644 | 2.54820 |
| GS | Later S | New | 3.19178 | 2.63790 | 2.47561 | 2.47703 | 3.13761 | 2.47885 |

The extra pass improved the pair on the new probes by 0.308–0.341 in
SG and 0.115–0.159 in GS. The smallest gain exceeded the 0.10 floor.
The worst cost relative to Fixed on the new text was 0.00130. The pair
preserved the first skill because Saved remained available. Live in
Winner forgot about as much as the single model.

## Which branch learned?

During the extra 6,144 updates, Saved won only 28 in SG and 5 in GS.
Winner changed the update recipient 54 and 10 times. Its prediction cost
during this period was slightly higher than Fixed's paired cost by
0.00084 and 0.00029. Both branches continued to make forecasts.

The next 512 updates were eight alternating visits of 64, starting with
the original skill. In SG, Saved learned on all 256 familiar excerpts and
none of the other 256. In GS, Saved learned on 252 familiar excerpts and
none of the other 256. This was measured after observing each excerpt,
with the error filter making the predictions before learning.

| Order | Returning text | Single | Fixed pair | Winner pair |
| --- | --- | ---: | ---: | ---: |
| SG | S | 2.42981 | 2.16956 | 2.16086 |
| SG | G | 1.89162 | 1.89594 | 1.83499 |
| SG | Both | 2.16071 | 2.03275 | 1.99792 |
| GS | G | 1.91766 | 1.64857 | 1.65349 |
| GS | S | 2.28735 | 2.29211 | 2.20990 |
| GS | Both | 2.10251 | 1.97034 | 1.93170 |

Winner saved **0.03482 and 0.03864** over the Fixed pair, passing the
0.03 threshold that SG narrowly missed with only a short absence.
Most of that smaller gain came from protecting the **new** skill
when the old one came back. In GS the familiar TinyStories performance
on returns actually cost 0.00492 more than Fixed.

After all visits the worst familiar probe cost relative to Before was
0.00373. All four new probes improved by at least 0.033 versus Fixed's
pair. No intermediate gate triggered. Fixed still improved over its
512 point on every new probe at the final check.

## Verification and limits

Run `make test run verify page` using the archived F00045 split and the
local F00033 and F00040 texts. All 19 tests passed. The 512 trajectories
reproduced the original F00045 predictions, branch choices, diagnostic
probes and model hashes. A full second run matched every trajectory,
checkpoint, optimizer state and score. The viewer can inspect each of
the 96 additional blocks in each arm.

This is one seed with one split, two familiar text sources, one very
long absence and short visits. Both directions use the same open probes
as earlier experiments. A second forward pass and a second set of
parameters are required. The original skill had more training than
the new one. The result does not yet show that the alarm will work on
an untrained model or that further splits can scale to many skills.
