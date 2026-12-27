# F00067 · Repeat the local split on a different start

**Complete · 2026-12-27** · [Plan](../tasks/00054-second-opening.md) · [Code](../dev/second_opening.py) · [Makefile](Makefile)

**Both directions passed again.** The longest delay seen by the local
alarm on shuffled text still left the saved average with the original
skill. Over 32 return visits, giving each update to the better learner
saved 0.07654 and 0.09603 bits per character over a single learner.

[Explore the update history](/home/user/data/research/llm-fundamentals/exp_00067/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00067/summary.json)

## One new start

Run [F00064](../00064-local-split/README.md)'s training code with
seed 2841 for initialization and the first shuffle. We chose it
because [F00063](../00063-longer-comparison/README.md) measured a
27-excerpt delay on SG, the longest in its shuffled cases. G uses the
next permutation seed as before. This stresses timing. The four open
probes and all return data are identical to F00064.

In SG a single random 562,176-parameter Transformer first learns
Shakespeare and then GPT-4 TinyStories. GS reverses the order. The
first two stages each have 6,144 excerpts with 128 targets each.
A 32-excerpt comparison of local letter predictions triggers a split
if any temporary table saves more than 64 bits. Live trains at 0.001
through confirmation. Its moving average over a 32-update half-life
then becomes Saved. Both run at 0.0001. The pair combines probabilities
using past errors. Fixed gives all updates to Live, and Single scores
the same Live alone. Winner updates the better predictor on the
completed excerpt. No source labels, switch hints or training replay.

SG triggered after 27 excerpts at 80.74 bits. GS triggered after 15 at
71.01. At that point Saved beat Live on the first original probe by
0.139 and 0.170 respectively. Over the rest of the second source it
took only 22 of 6,117 and 6 of 6,129 updates.

## Loss on the separate passages

Lower bits per character are better. Before shows Live before the
change. The middle columns show the end of the second source before
any returns. The last column shows Winner after the 32 visits.

| Order | Test | Before | Single | Fixed pair | Winner Live | Winner Saved | Winner pair | After visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Original S | 2.78642 | 3.04142 | 2.73248 | 3.03969 | 2.73986 | 2.73162 | 2.63686 |
| SG | Original G | 2.74067 | 1.97685 | 1.97927 | 1.97769 | 2.62104 | 1.97995 | 1.96195 |
| SG | Later S | 2.73250 | 2.99248 | 2.67887 | 2.99297 | 2.68704 | 2.67816 | 2.58867 |
| SG | Later G | 2.75604 | 1.92453 | 1.92794 | 1.92512 | 2.63466 | 1.92851 | 1.90593 |
| GS | Original S | 3.22545 | 2.67933 | 2.68110 | 2.67939 | 3.13121 | 2.68116 | 2.62509 |
| GS | Original G | 2.12807 | 2.40046 | 2.04199 | 2.40065 | 2.05345 | 2.04205 | 1.98760 |
| GS | Later S | 3.20470 | 2.62096 | 2.62252 | 2.62108 | 3.11069 | 2.62262 | 2.57278 |
| GS | Later G | 2.06468 | 2.39680 | 1.98054 | 2.39714 | 1.98685 | 1.98053 | 1.92090 |

The Winner pair improved all four old scores. The least gain on a new
probe was 0.54429. Neither new probe cost 0.001 more than Fixed's pair
at either endpoint. As before, Fixed already protected the first
skill. Competition helped on the return visits.

| Order | Single | Fixed pair | Winner pair | Saved on first | Live on second |
| --- | ---: | ---: | ---: | ---: | ---: |
| SG | 2.26156 | 2.23785 | 2.18502 | 1,016 / 1,024 | 1,022 / 1,024 |
| GS | 2.26353 | 2.22262 | 2.16750 | 1,010 / 1,024 | 1,024 / 1,024 |

These costs charge forecasts before updates on 2,048 fresh excerpts
in alternating visits of 64. Winner saved 0.05284 over Fixed for SG
and 0.05513 for GS. All four order and seed combinations across the
two experiments cleared the main gates and the extra 0.03 margin
against Fixed.

## Limits and verification

We have two starts, with both model weights and initial shuffles
changing together. The second permutation was chosen for its delay.
Both studies use the same normalized texts. The alarm still fails
on document order in F00063. This protocol pays for two forecasts and
stores both learners and optimizers after recruitment.

Run `make test run verify page` with the F00058, F00063 and F00064
archives. All 37 tests passed. The training comparison checked
distinct starts, identical probes and returns, exact alarm readings,
update choices, rates and clocks. Two execution sessions ended early
during the first run. A clean run from scratch reproduced all their
completed intermediate files by value. The full verification run
matched all weights, optimizer states, traces and results.
