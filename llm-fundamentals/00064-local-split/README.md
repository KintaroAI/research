# F00064 · Can the local alarm create two useful specialists?

**Complete · 2026-12-27** · [Plan](../tasks/00051-local-split.md) · [Code](../dev/local_split.py) · [Makefile](Makefile)

**Yes, on the first shuffle.** Starting with random weights, one
Transformer became two after 16 excerpts of the second text in both
directions. Over 32 return visits they saved 0.08643 and 0.10240 bits
per byte over one continually updated learner. When the two could
compete for the update they also beat a pair with one branch locked.

[See who learned every block](/home/user/data/research/llm-fundamentals/exp_00064/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00064/summary.json)

## How the split happened

Use [F00058](../00058-fast-opening/README.md)'s seed 2701, one pass per
text. Each source contributes 6,144 shuffled 128-target excerpts, then
16 visits of 64 fresh excerpts, alternating sources. S is normalized
Shakespeare and G is GPT-4 TinyStories. Both orders start with the
same 562,176-parameter Transformer. No target replay or source labels.

Replace the scalar alarm with [F00063](../00063-longer-comparison/README.md)'s
letter transition test. After 128 excerpts each update starts a temporary
table that has up to 32 excerpts to save more than 64 bits over the
cumulative predictor. This detector sees the text, independently of the
neural predictions. It crossed at 77.43 bits for SG and 68.49 for GS.

Train Live at 0.001 through detection. Its moving average with half-life
32 updates becomes Saved at the split. Slow to 0.0001 on both branches,
retaining Live's optimizer and warming up Saved over its own first 64
updates. Both forecast. Combine probabilities with a filter using only
past errors. After seeing the excerpt, Winner updates the more accurate
branch. Fixed gives every update to Live. Single is Fixed's Live alone.

At the crossing, on the original test of the first skill, Saved already
beat Live by 0.112 for SG and 0.156 for GS. On the incoming text Live
was ahead by 0.077 and 0.134 respectively. Over the remaining 6,128
new excerpts, Saved won only 26 updates in SG and 10 in GS. In F00058
the GS split came after just three excerpts and the roles were reversed.
The timing of the fork may matter for assignment.

## What survived the absence?

Lower is better in bits per byte. Before is Live just before the change.
The middle columns show the end of the second text, before any return.
After visits shows Winner after all 32 visits. Original and Later refer
to two separate open passages in each text.

| Order | Test | Before | Single | Fixed pair | Winner Live | Winner Saved | Winner pair | After visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Original S | 2.77140 | 3.05803 | 2.71398 | 3.05830 | 2.71915 | 2.71229 | 2.65322 |
| SG | Original G | 2.75158 | 2.03531 | 2.03667 | 2.03615 | 2.68377 | 2.03742 | 2.02484 |
| SG | Later S | 2.73014 | 3.01775 | 2.67099 | 3.01838 | 2.67733 | 2.66923 | 2.60584 |
| SG | Later G | 2.78074 | 1.97585 | 1.97886 | 1.97660 | 2.70582 | 1.97958 | 1.96074 |
| GS | Original S | 3.26301 | 2.67534 | 2.67754 | 2.67529 | 3.17211 | 2.67744 | 2.64121 |
| GS | Original G | 2.14262 | 2.42051 | 2.06377 | 2.42178 | 2.07302 | 2.06393 | 2.00601 |
| GS | Later S | 3.24128 | 2.61375 | 2.61666 | 2.61375 | 3.15232 | 2.61659 | 2.58558 |
| GS | Later G | 2.07905 | 2.42254 | 2.00073 | 2.42423 | 2.00506 | 2.00087 | 1.93511 |

Each single learner lost at least 0.277 on its old probes. Winner
improved on every old probe and gained at least 0.585 on every new
one. Fixed's pair also protected the old skill during the absence.
The advantage of learning competitively became visible on return.

| Order | Single | Fixed pair | Winner pair | Saved on first text | Live on second |
| --- | ---: | ---: | ---: | ---: | ---: |
| SG | 2.30928 | 2.28274 | 2.22285 | 1,018 / 1,024 | 1,023 / 1,024 |
| GS | 2.28799 | 2.24670 | 2.18558 | 1,010 / 1,024 | 1,024 / 1,024 |

These costs count forecasts **before** the corresponding updates.
Winner saved 0.05989 and 0.06112 versus Fixed on the 2,048 visits'
excerpts. The update recipient changed 45 and 57 times. Both directions
passed the acquisition, retention and return limits.

## Verification and limits

Run `make test run verify page` with F00058 and F00063's archives.
35 tests passed. Checked opening weights, probe scores and common loss
traces against F00058, and each detector reading against F00063.
The full repeat compared parameters, optimizer states, trajectories,
decisions and reports exactly.

This uses one initialization and repeated open tests. Two models
forecast after the split, which adds compute and memory. Both sources
are normalized to 27 symbols. **The detector fires prematurely in
document order** in F00063. These shuffled results leave that problem
open. A second initialization with a longer delay is the next check.
