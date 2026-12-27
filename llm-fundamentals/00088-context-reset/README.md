# F00088 · Should a predictor forget recent letters but keep its tree?

**Complete · Primary criteria passed · 2026-12-27** · [Plan](../tasks/00075-context-reset.md) · [Code](../dev/context_reset.py) · [Independent checks](../dev/check_context_reset.py) · [Reproduce](Makefile)

**Yes, on these word-boundary tests.** Giving the predictor independent
chances to drop its history and change experts saved about **0.041 bits
per character** over the previous rule that tied them together. It
also saved about **0.011** over Carry, which always supplies the
previous eight characters. Those are the short visits alternating
Shakespeare with GPT-4 TinyStories.

**Most of the gain over Carry appeared on uninterrupted text.**
Shakespeare accounted for the improvement.
On GPT-4 story characters alone the new rule cost slightly more.
It also lost to the old coupled rule on rapid jumps across sources
that often broke words.

[Compare forecasts offline](/home/user/data/research/llm-fundamentals/exp_00088/comparison.html) · [Scores and decisions](/home/user/data/research/llm-fundamentals/exp_00088/summary.json) · [Matched uninterrupted text](/home/user/data/research/llm-fundamentals/exp_00088/matched-solo.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00088/audit.json) · [Checksums](/home/user/data/research/llm-fundamentals/exp_00088/SHA256SUMS)

## What a single letter can change

Consider [F00083](../00083-within-text/README.md)'s first short fixed
jump from one part of GPT-4 stories to another. It joins `as·a·lit`
with `went·for`. Dots mark spaces. Both rules that can drop context
treated the **w** after **lit** as evidence that the recent letters
had become unreliable.

| Rule | Tree 2 before w | Tree 2 before e | Short history before e | Cost of w | Mean cost of first eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carry | 98.77% | 6.47% | 0% | 27.578 | 4.943 |
| Age | 99.58% | 0.43% | 99.9996% | 13.608 | 3.538 |
| Separate | 98.77% | 98.47% | 99.9943% | 13.495 | 2.796 |

**Separate** could still give the story expert 98.47% of the weight
on the next letter. **Age** gave it less than 1%. In the viewer,
choose Within, Fixed, 32, first half and TinyStories, then select
the second letter of jump 1.

There is a reverse example at the same target. When the **w**
followed `bour·bap` in Shakespeare, a change of expert made sense.
Age put 58.55% on the story expert before **e** and Separate only
1.33%. Age then averaged 2.784 bits on the first eight, better than
Separate's 3.298.

## The one change

We kept the [F00076](../00076-split-trees/README.md) trees frozen.
Tree 1 learned Shakespeare and an initial portion of GPT-4 stories.
Tree 2 learned the remaining GPT-4 stories. Each predicts the next
letter or space using up to eight preceding characters.

All three adaptive rules allow a tree switch with probability
**1/256 per character** after the initial prediction. Carry keeps the
full history on a switch. Age switches and resets together. Separate
allows each event independently with probability 1/256. The simpler
Equal control always mixes the two full histories equally.

| Prior transition | Carry | Age | Separate |
| --- | ---: | ---: | ---: |
| Keep both | 99.60938% | 99.60938% | 99.22028% |
| Reset only | 0 | 0 | 0.38910% |
| Switch only | 0.39063% | 0 | 0.38910% |
| Switch and reset | 0 | 0.39063% | 0.00153% |

The marginal switch rate stayed fixed. Age and Separate also share the
same marginal reset rate. The chance of **at least one event** rose
from 0.39063% to 0.77972%. This comparison changes the dependence
between the two decisions, which also changes that combined rate.

Age and Separate mix 18 possibilities for tree and history length.
The predictor scores before seeing each answer. It then multiplies
each weight by that answer's likelihood and normalizes. Separate
mixes the tree probabilities at each depth and assigns reset mass
to history length zero. It advances every other path by one letter
up to eight. There are no hard switches and no source or cut hints.

## Whole words and uninterrupted text

All [59 original streams](../00083-within-text/README.md) and their
target groups stayed fixed. S means Shakespeare, G means GPT-4 stories.
We split each text near its middle. Within alternates S0 with S1 and
G0 with G1 in two streams. Across exchanges halves, alternating S0
with G1 and G0 with S1. Start 0 means both streams begin in a first
half. Start 1 reverses the order. Words moves each visit cut to the
nearest offset after a space. Width is nominal.

Costs are bits per character. Lower is better. Positive savings in
the last two columns favor Separate. Each pooled row combines 131,053
forecasts across two streams, allowing eight warmup characters once
per stream. Within and Across use the same target identities at each
width and start.

| Width | Start | Pairing | Carry | Age | Equal | Separate | vs Carry | vs Age |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0 | Within | 1.93710 | 1.93603 | 2.02569 | 1.92415 | +0.01294 | +0.01188 |
| 32 | 0 | Across | 2.02604 | 2.05720 | 2.02520 | 2.01540 | +0.01064 | +0.04181 |
| 32 | 1 | Within | 1.93636 | 1.93531 | 2.02598 | 1.92355 | +0.01281 | +0.01176 |
| 32 | 1 | Across | 2.02644 | 2.05650 | 2.02543 | 2.01593 | +0.01051 | +0.04058 |
| 256 | 0 | Within | 1.85275 | 1.85157 | 1.96954 | 1.84231 | +0.01044 | +0.00926 |
| 256 | 0 | Across | 1.86406 | 1.86763 | 1.96936 | 1.85396 | +0.01010 | +0.01367 |
| 256 | 1 | Within | 1.85333 | 1.85222 | 1.96968 | 1.84293 | +0.01041 | +0.00929 |
| 256 | 1 | Across | 1.86458 | 1.86770 | 1.97008 | 1.85444 | +0.01014 | +0.01326 |

- **Benefit passed all four comparisons.** At 32 across sources,
  both starts cleared 0.02 against Age and 0.005 against Carry.
  Separate also beat Equal by 0.00980 and 0.00951.
- **Protection passed all 52 checks.** On both widths and starts,
  the allowed cost against each of Carry and Age was 0.005 per pool,
  0.01 per component stream and 0.005 per uninterrupted text.
  Uninterrupted G came closest to its limit, costing 0.00097 against
  Carry.

For uninterrupted texts the last column counts changes of the
higher-weight tree per 1,000 forecasts, using weights before each
answer. Ties favor tree 1. H is the GPT-3.5 stories transfer probe.

| Text | Carry | Age | Equal | Separate | vs Carry | vs Age | Changes, Carry / Age / Separate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 2.28913 | 2.28172 | 2.37724 | 2.26833 | +0.02081 | +0.01340 | 23.35 / 29.76 / 22.80 |
| G | 1.39292 | 1.39808 | 1.54556 | 1.39390 | -0.00097 | +0.00419 | 17.47 / 11.64 / 16.47 |
| H | 1.36585 | 1.37018 | 1.52656 | 1.36412 | +0.00173 | +0.00606 | 19.00 / 14.94 / 17.60 |

## How much depended on the jumps?

After scoring, we [paired each target by its original text and offset](../dev/context_reset_page.py)
with the same target in the uninterrupted control. This uses only
existing forecasts. Starting with the second halves leaves 16 fewer
shared targets because the warmup positions differ. The table covers
the primary short Across Words streams. The difference is the saving
with jumps minus the saving without them.

| Start | Reference | Shared targets | With jumps | Uninterrupted | Difference | First eight difference | Later difference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Carry | 131,053 | +0.01064 | +0.00992 | +0.00073 | +0.00917 | -0.00208 |
| 0 | Age | 131,053 | +0.04181 | +0.00879 | +0.03302 | +0.06844 | +0.02122 |
| 1 | Carry | 131,037 | +0.01049 | +0.00992 | +0.00057 | +0.00819 | -0.00197 |
| 1 | Age | 131,037 | +0.04058 | +0.00879 | +0.03179 | +0.06228 | +0.02162 |

For Carry, the extra saving associated with interleaving was under
**0.0008** overall. The improvement concentrated just after the jump
and partly reversed later. For Age the difference was **0.032–0.033**.
These comparisons measure entire histories. They cannot isolate the
effect of the immediately preceding cut.

On all primary targets, Separate saved 0.02173 and 0.02170 versus
Carry on S, while costing 0.00044 and 0.00069 on G. Both interleaved
streams contained both sources. Their positive totals hide that
asymmetry.

## The tradeoff at fixed character cuts

Fixed uses regular character offsets, often joining parts of two
words. **The within-source mechanism check passed all six tests.**
At 32, Separate saved 0.094–0.097 over Age overall and 0.060–0.062
from character nine onward. Each exceeded 0.02 in both starts.
First-eight savings over Carry exceeded the required 0.05.

**Across sources at 32 the same change cost 0.057–0.059 against
Age.** A broken word and a different source really did arrive
together on many of these jumps. Allowing an independent reset made
that combination much less probable before the observation.

| Width | Start | Pairing | Carry | Age | Equal | Separate | vs Carry | vs Age |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0 | Within | 2.37805 | 2.26790 | 2.40611 | 2.17430 | +0.20375 | +0.09360 |
| 32 | 0 | Across | 2.42955 | 2.21064 | 2.40788 | 2.26771 | +0.16184 | -0.05706 |
| 32 | 1 | Within | 2.38422 | 2.27083 | 2.41447 | 2.17431 | +0.20992 | +0.09652 |
| 32 | 1 | Across | 2.43575 | 2.21100 | 2.41331 | 2.26989 | +0.16586 | -0.05889 |
| 256 | 0 | Within | 1.90643 | 1.89277 | 2.01596 | 1.87284 | +0.03359 | +0.01993 |
| 256 | 0 | Across | 1.91426 | 1.88636 | 2.01686 | 1.88576 | +0.02851 | +0.00060 |
| 256 | 1 | Within | 1.90807 | 1.89383 | 2.01771 | 1.87422 | +0.03385 | +0.01961 |
| 256 | 1 | Across | 1.91374 | 1.88549 | 2.01662 | 1.88538 | +0.02836 | +0.00011 |

## Timing and preferred experts

The first three savings columns compare Separate with Age. The next
compares it with Carry. First eight and later exclude the initial
visit. Short means weight on fewer than eight characters before
forecasting the second character. The last column counts changes in
which tree has more weight per 1,000 forecasts. There were 31.24
actual joins per 1,000 at width 32 and 3.89 at 256. A preference
change can happen far from a join.

**Words**

| Width | Start | Pairing | First | First eight | Later | First eight vs Carry | Short, Age → Separate | Changes, Carry / Age / Separate |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0 | Within | +0.03835 | +0.02026 | +0.00909 | +0.02041 | 5.47% → 5.07% | 24.91 / 25.23 / 23.13 |
| 32 | 0 | Across | +0.04744 | +0.07692 | +0.03012 | +0.01943 | 5.96% → 5.15% | 51.32 / 52.73 / 51.56 |
| 32 | 1 | Within | +0.04098 | +0.01968 | +0.00910 | +0.02014 | 5.53% → 5.11% | 25.28 / 25.40 / 23.66 |
| 32 | 1 | Across | +0.04188 | +0.07073 | +0.03051 | +0.01853 | 5.85% → 5.21% | 51.59 / 51.65 / 52.22 |
| 256 | 0 | Within | +0.03239 | +0.01859 | +0.00896 | +0.02478 | 5.69% → 4.95% | 21.07 / 21.28 / 20.18 |
| 256 | 0 | Across | +0.04313 | +0.09039 | +0.01120 | +0.02273 | 5.89% → 5.13% | 24.32 / 24.82 / 23.72 |
| 256 | 1 | Within | +0.02676 | +0.01833 | +0.00901 | +0.02382 | 5.93% → 5.04% | 20.95 / 21.30 / 20.12 |
| 256 | 1 | Across | +0.02689 | +0.07810 | +0.01119 | +0.02416 | 6.18% → 5.37% | 24.04 / 24.58 / 23.54 |

**Fixed**

| Width | Start | Pairing | First | First eight | Later | First eight vs Carry | Short, Age → Separate | Changes, Carry / Age / Separate |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0 | Within | +0.05622 | +0.19489 | +0.05988 | +0.75845 | 51.69% → 50.06% | 39.12 / 66.74 / 24.17 |
| 32 | 0 | Across | +0.04520 | -0.15527 | -0.02435 | +0.65666 | 53.07% → 50.96% | 54.78 / 55.04 / 53.65 |
| 32 | 1 | Within | +0.05027 | +0.20064 | +0.06183 | +0.78495 | 52.94% → 51.48% | 38.91 / 66.64 / 22.76 |
| 32 | 1 | Across | +0.04575 | -0.16166 | -0.02468 | +0.67485 | 53.47% → 51.26% | 55.18 / 53.83 / 53.76 |
| 256 | 0 | Within | +0.07289 | +0.19846 | +0.01421 | +0.74798 | 51.21% → 49.31% | 22.70 / 26.59 / 20.05 |
| 256 | 0 | Across | +0.04054 | -0.15987 | +0.00574 | +0.63851 | 51.18% → 48.88% | 24.81 / 25.17 / 24.12 |
| 256 | 1 | Within | +0.03710 | +0.19746 | +0.01392 | +0.75335 | 53.03% → 51.65% | 22.53 / 26.39 / 20.12 |
| 256 | 1 | Across | +0.03337 | -0.17245 | +0.00565 | +0.64589 | 52.61% → 51.00% | 24.50 / 25.07 / 24.09 |

On short Fixed jumps within a source, Separate put almost as much
weight on short histories as Age before the second character.
Preferred-tree changes fell from about 67 to 23–24 per 1,000.
On short Words jumps across sources, the two rules changed their
preferred tree about equally often.

<details><summary>Individual stream costs on Words</summary>

The left half starts. These are the component streams used in the
primary benefit and protection tests.

| Width | Halves | Carry | Age | Equal | Separate | vs Carry | vs Age |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | S0 ↔ S1 | 2.32737 | 2.31929 | 2.41005 | 2.30606 | +0.02131 | +0.01323 |
| 32 | G0 ↔ G1 | 1.54683 | 1.55277 | 1.64135 | 1.54225 | +0.00458 | +0.01053 |
| 32 | S0 ↔ G1 | 2.03058 | 2.06198 | 2.02907 | 2.01873 | +0.01185 | +0.04325 |
| 32 | G0 ↔ S1 | 2.02150 | 2.05243 | 2.02132 | 2.01207 | +0.00944 | +0.04037 |
| 32 | S1 ↔ S0 | 2.32850 | 2.32052 | 2.41166 | 2.30716 | +0.02134 | +0.01336 |
| 32 | G1 ↔ G0 | 1.54423 | 1.55012 | 1.64031 | 1.53995 | +0.00428 | +0.01017 |
| 32 | G1 ↔ S0 | 2.03313 | 2.06339 | 2.03093 | 2.02138 | +0.01175 | +0.04201 |
| 32 | S1 ↔ G0 | 2.01974 | 2.04961 | 2.01994 | 2.01047 | +0.00927 | +0.03914 |
| 256 | S0 ↔ S1 | 2.29434 | 2.28654 | 2.38190 | 2.27310 | +0.02124 | +0.01344 |
| 256 | G0 ↔ G1 | 1.41117 | 1.41661 | 1.55720 | 1.41152 | -0.00035 | +0.00508 |
| 256 | S0 ↔ G1 | 1.86786 | 1.87191 | 1.97227 | 1.85705 | +0.01081 | +0.01486 |
| 256 | G0 ↔ S1 | 1.86026 | 1.86334 | 1.96646 | 1.85087 | +0.00939 | +0.01247 |
| 256 | S1 ↔ S0 | 2.29456 | 2.28707 | 2.38187 | 2.27348 | +0.02108 | +0.01359 |
| 256 | G1 ↔ G0 | 1.41212 | 1.41738 | 1.55749 | 1.41238 | -0.00026 | +0.00500 |
| 256 | G1 ↔ S0 | 1.86875 | 1.87235 | 1.97338 | 1.85783 | +0.01092 | +0.01452 |
| 256 | S1 ↔ G0 | 1.86041 | 1.86304 | 1.96678 | 1.85105 | +0.00936 | +0.01199 |

</details>

<details><summary>Individual stream costs on Fixed</summary>

| Width | Halves | Carry | Age | Equal | Separate | vs Carry | vs Age |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | S0 ↔ S1 | 2.72810 | 2.62967 | 2.77573 | 2.56081 | +0.16729 | +0.06887 |
| 32 | G0 ↔ G1 | 2.02801 | 1.90613 | 2.03650 | 1.78780 | +0.24020 | +0.11833 |
| 32 | S0 ↔ G1 | 2.43895 | 2.21707 | 2.41526 | 2.27242 | +0.16652 | -0.05535 |
| 32 | G0 ↔ S1 | 2.42015 | 2.20421 | 2.40050 | 2.26300 | +0.15716 | -0.05878 |
| 32 | S1 ↔ S0 | 2.73322 | 2.63195 | 2.78308 | 2.56238 | +0.17084 | +0.06957 |
| 32 | G1 ↔ G0 | 2.03523 | 1.90971 | 2.04587 | 1.78624 | +0.24899 | +0.12347 |
| 32 | G1 ↔ S0 | 2.44051 | 2.21755 | 2.41632 | 2.27323 | +0.16729 | -0.05568 |
| 32 | S1 ↔ G0 | 2.43099 | 2.20446 | 2.41030 | 2.26655 | +0.16444 | -0.06209 |
| 256 | S0 ↔ S1 | 2.34120 | 2.32283 | 2.42393 | 2.30260 | +0.03860 | +0.02023 |
| 256 | G0 ↔ G1 | 1.47168 | 1.46272 | 1.60801 | 1.44309 | +0.02858 | +0.01963 |
| 256 | S0 ↔ G1 | 1.91807 | 1.89171 | 2.01968 | 1.88959 | +0.02848 | +0.00212 |
| 256 | G0 ↔ S1 | 1.91045 | 1.88101 | 2.01403 | 1.88192 | +0.02854 | -0.00091 |
| 256 | S1 ↔ S0 | 2.34416 | 2.32522 | 2.42729 | 2.30499 | +0.03917 | +0.02024 |
| 256 | G1 ↔ G0 | 1.47199 | 1.46244 | 1.60814 | 1.44346 | +0.02853 | +0.01898 |
| 256 | G1 ↔ S0 | 1.92100 | 1.89202 | 2.02302 | 1.89020 | +0.03080 | +0.00182 |
| 256 | S1 ↔ G0 | 1.90648 | 1.87895 | 2.01021 | 1.88055 | +0.02593 | -0.00160 |

</details>

## What this establishes

Replacing G with H gave similar short Across Words results, about
0.0394 saved against Age and 0.0116 against Carry. The H comparisons
passed the same thresholds as diagnostics only. H never trained the
trees, but this comparison reuses S and the same open materials.

The result supports giving a predictor a way to discard stale context
while retaining its expert. On the chosen whole-word probes Separate
is a reasonable default. The small extra gain over Carry specifically
associated with jumps merits caution. A useful next test would compare
on fresh coherent passages and measure per-source improvements from
the start. None of these frozen evaluations measures forgetting from
weight updates.

## Storage and verification

As in [F00077](../00077-hidden-context/README.md), the trees use
3,883,576 bytes. After an answer, 16 float32 values store each tree's
masses at the advanced lengths 1–8. Separate normalizes on read and
reconstructs both reset masses, fitting the same 64-byte state as
Age. Total persistent bytes were exactly 3,883,640. The input window,
temporary arrays, code and evaluation traces are separate.

All 22 tests passed, including explicit enumeration of short paths.
A fresh run reproduced all 59 traces and the summary byte for byte.
Controls, prior hashes, joins and targets matched F00083. A separate
double-precision product of two transition matrices and direct packed
lookups checked 3,866,034 positions including repeated controls.
Maximum discrepancy was below 0.00000063 against 0.0001 allowed.
Every decision and preferred-tree identity agreed. All 472 mutations
of the target and future preserved the current prediction. Offline
checks covered 1,281 viewer settings and all 64,456 joins.

From here use the project Python environment, the F00076 and F00083
archives and the open F00033 inputs. The first command checks the
existing archive. The remaining commands reproduce the CPU study
and viewer in an empty directory.

```sh
make test verify
make run OUT=/tmp/F88-copy
make verify OUT=/tmp/F88-copy
make page OUT=/tmp/F88-copy
```
