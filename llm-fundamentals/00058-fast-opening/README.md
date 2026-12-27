# F00058 · Learn faster until a second branch is needed

**Complete · 2026-12-27** · [Plan](../tasks/00045-fast-opening.md) · [Code](../dev/fast_opening.py) · [Makefile](Makefile)

**One order worked from random weights. The other never split.** With
stories first, the new text set off the alarm after three excerpts.
The saved average learned Shakespeare and the original learner kept
stories. During 32 return visits the pair saved 0.09754 bits per byte
over a single learner. With Shakespeare first the alarm stayed quiet
despite a much better initial predictor. We stopped that direction.

[Compare alarms, individual scores and visits](/home/user/data/research/llm-fundamentals/exp_00058/comparison.html) · [All results](/home/user/data/research/llm-fundamentals/exp_00058/summary.json)

## A faster opening

Repeat [F00055](../00055-cold-start/README.md) with the same random
initialization, a single pass of 6,144 updates per source, one 128-target
excerpt per update and 32 return visits of 64 fresh excerpts. Raise the
opening rate from 0.0001 to 0.001, including the triggering update.
After the first alarm use 0.0001 as in F00055. The rate follows the
alarm alone. No source ID or switch time goes to the model. No replay.

S is normalized Shakespeare and G is GPT-4 TinyStories. Each direction
starts from the same 562,176-parameter Transformer. The original and
later tests are disjoint passages, reused open probes. Positive savings
below mean less loss on the first skill than F00055, in bits per byte.

| First skill | Test | Saved at 512 | At 2,048 | At 6,144 |
| --- | --- | ---: | ---: | ---: |
| S | Original | 0.13384 | 0.00508 | 0.40754 |
| S | Later | 0.13325 | 0.00452 | 0.45217 |
| G | Original | 0.13216 | 0.02378 | 0.68312 |
| G | Later | 0.13833 | 0.02706 | 0.73838 |

Neither order triggered early. The alarm compares the latest four
adjusted losses with the prior 128, requiring a rise above 0.1 and
three standard deviations. Each reading is loss less forecast entropy.
In SG the first four new readings averaged 0.38600 against a 0.03776
baseline and a 0.51822 threshold. No crossing in 32 attempts. In GS
the four readings ending at the third new excerpt averaged 0.76699
against a 0.70543 threshold. This window included one old excerpt.
We continued only GS. The complete study therefore failed its
two-direction goal.

## Which branch learned the new text?

At detection the original learner (Live) continued with its AdamW state.
The running average with 32-update half-life became Saved and warmed
up a fresh optimizer. Winner gave the more accurate predictor on each
observed excerpt the update. Its forecasts used a probability mixture
based only on earlier errors. Fixed used the same mixture but updated
only Live. Single is the same Live model in Fixed scored on its own.

Before is the single learner just before the switch. Middle columns
show the end of the second text before returns. The last column shows
Winner after all visits. Lower is better.

| Order | Test | Before | Single | Fixed pair | Winner Live | Winner Saved | Winner pair | After visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GS | Original S | 3.26301 | 2.67847 | 2.68086 | 3.19233 | 2.67640 | 2.67855 | 2.64415 |
| GS | Original G | 2.14262 | 2.41758 | 2.06024 | 2.14328 | 2.41457 | 2.12717 | 2.00672 |
| GS | Later S | 3.24128 | 2.61628 | 2.61926 | 3.16911 | 2.61547 | 2.61863 | 2.59094 |
| GS | Later G | 2.07905 | 2.41796 | 1.99485 | 2.08430 | 2.41349 | 2.07462 | 1.93705 |

Saved won 6,122 of the 6,141 Shakespeare updates after detection. Live
kept TinyStories, losing just 0.00066 and 0.00525 on the two probes
before returns. Single lost 0.275 and 0.339. The pair improved on both
old tests, and on the two new tests it gained 0.584 and 0.623 relative
to the starting predictor. The Fixed pair still had better scores on
the familiar text before returns.

| Return visits | Single | Fixed pair | Winner pair | Winner updates to Saved |
| --- | ---: | ---: | ---: | ---: |
| G | 2.12953 | 2.03699 | 2.01815 | 19 / 1,024 |
| S | 2.44606 | 2.45141 | 2.36236 | 1,024 / 1,024 |
| All | 2.28779 | 2.24420 | 2.19026 | 1,043 / 2,048 |

The competitive pair saved 0.05394 over Fixed on returns, beating the
separate 0.03 margin. The update recipient changed 63 times. Its choices
agreed with the **reversed** roles on 2,029 of 2,048 excerpts. The raw
wrong and lag counts use the original convention that Saved keeps the
old text. They describe how far the assignment moved from that convention.
In [F00053](../00053-long-absence/README.md), Saved kept the original
skill in both directions.

## Verification and limits

Run `make test run verify page` with F00055's archive and the same open
texts. The 28 tests passed. The initial weights and shuffled examples
matched F00055. The full rerun checked training trajectories, alarm
crossings, saved models, branch decisions, optimizer clocks and rates.

This is one successful direction at one seed. Faster initial learning
alone did not make the scalar alarm reliable enough. The experiment
cannot tell whether recruiting in the missed direction would have
helped. A separate detector can test that.
