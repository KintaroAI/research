# F00078 · Can slower averaging protect a learner while the detector waits?

**Complete · Both orders passed · 2026-12-27** · [Plan](../tasks/00065-slower-average.md) · [Code](../dev/slower_average.py) · [Makefile](Makefile)

**A longer average gave the new learner a better starting point.**
The deployed pair improved on both earlier tests in both orders before
any return. The previous [F00072](../00072-ordered-split/README.md)
pair had lost 0.03395 bits per character on the later story passage.
This time it improved by 0.09811 there. The single model still lost
0.28235 on that passage.

[Inspect the training and returns](/home/user/data/research/llm-fundamentals/exp_00078/comparison.html) · [Exact scores](/home/user/data/research/llm-fundamentals/exp_00078/summary.json) · [Matched controls](/home/user/data/research/llm-fundamentals/exp_00078/comparison.json)

## What changed

Double the time scale twice. The moving average of the weights of
a 562,176-parameter Transformer (Live) had a half-life of **128**
updates instead of 32. In each order, present 6,144 excerpts of the
first text followed by 6,144 of the second in document order. S is
Shakespeare and G is GPT-4 TinyStories. Each excerpt starts with one
context character and has 128 targets. There are 32 fresh alternating
visits of 64 excerpts afterwards. No training replay or source flags.

The input detector still watches letter transitions over a window
of 64 excerpts. It requires 32 consecutive threshold crossings.
After 83 SG or 75 GS excerpts of the new text it recruits the
moving average as a second learner (Saved). By then the coefficient
on the pre-change average is 63.8% or 66.6%. With a 32-update
half-life it was 16.6% or 19.7%. These are weight coefficients.
The fraction of a skill left cannot be read directly from them.

Live trains at 0.001 before recruitment. After it both learn at
0.0001 with the original warmups. Both predict, weighted by previous
errors. Winner updates the learner with the better prediction on the
completed excerpt. Fixed always updates Live. Single is the same
Live path scored alone. **Averaging ends at recruitment.**

## At recruitment

Bits per character. Lower is better. Before is Live immediately
before the change and all other scores here are at the alarm.

| Order | Old test | Before | Live | Saved 32 | Saved 128 | Pair 128 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SG | Original S | 2.79870 | 3.08988 | 2.84998 | 2.72162 | 2.72635 |
| SG | Later S | 2.77116 | 3.05769 | 2.82206 | 2.68495 | 2.68961 |
| GS | Original G | 2.24689 | 2.44612 | 2.26298 | 2.15245 | 2.15645 |
| GS | Later G | 2.18660 | 2.42857 | 2.22244 | 2.09214 | 2.09668 |

Saved 128 is ahead of the earlier Live on every old test. That
comparison alone cannot tell how much each average lost from its
own starting point. Smoothing may have helped before the change.

## At the end of the second text

The middle five scores are before any returns. The last column is
Winner after all visits.

| Order | Test | Before | Single | Fixed pair | Winner Live | Winner Saved | Winner pair | After visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Original S | 2.79870 | 3.06454 | 2.71954 | 3.06878 | 2.72126 | 2.72017 | 2.65440 |
| SG | Original G | 2.82307 | 2.05688 | 2.05632 | 2.05882 | 2.55011 | 2.05711 | 2.02376 |
| SG | Later S | 2.77116 | 3.01898 | 2.68055 | 3.02341 | 2.68412 | 2.68066 | 2.61525 |
| SG | Later G | 2.83227 | 1.99562 | 1.99816 | 1.99677 | 2.55678 | 1.99884 | 1.96273 |
| GS | Original S | 3.22070 | 2.69289 | 2.69420 | 2.69313 | 3.08790 | 2.69437 | 2.64142 |
| GS | Original G | 2.24689 | 2.47233 | 2.14279 | 2.47279 | 2.15255 | 2.14314 | 2.08298 |
| GS | Later S | 3.20227 | 2.63284 | 2.63597 | 2.63331 | 3.07246 | 2.63641 | 2.59800 |
| GS | Later G | 2.18660 | 2.46895 | 2.08824 | 2.46971 | 2.09219 | 2.08849 | 2.01668 |

Once recruited, Saved took only 103 of 6,061 second-text updates
in SG and 17 of 6,069 in GS. Previously the counts were 574 and 65.
The largest extra new cost against the Fixed pair was 0.00079 and
0.00044. Both earlier skills were also preserved by Fixed.

## Forecasts on the returns

| Order | Single | Fixed pair | Winner pair | Saved on first text | Live on second |
| --- | ---: | ---: | ---: | ---: | ---: |
| SG | 2.32164 | 2.29318 | 2.23764 | 1,018 / 1,024 | 1,022 / 1,024 |
| GS | 2.34454 | 2.30662 | 2.25332 | 993 / 1,024 | 1,024 / 1,024 |

Winner saved 0.08400 and 0.09122 against Single during returns,
and 0.05554 and 0.05331 against Fixed. The margin over Fixed shrank
from F00072 because Fixed itself benefited from a better average.
Both orders met the 0.03 old cost and new cost ceilings, 0.10
acquisition floor and 0.03 return savings goal.

## Verification and limits

Run `make test run verify page` with F00064, F00071 and F00072.
All 31 tests passed. Compared the detector evidence, pre-split probes,
Live weights and optimizer, and every Single forecast with F00072.
The saved weights changed. A full repeat compared traces, weights,
optimizer states and decisions. This setting was selected after one
failure on these passages. A fresh initialization can test repeatability.
The size and length of the texts, frequency of changes and absence
of overlapping tasks still limit what it says about continual learning.
