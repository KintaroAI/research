# F00122 · Which learner gets Shakespeare?

**Complete · 28 December 2026** · Source `exp/00122` (`1685767c`) · [Plan](../tasks/00110-natural-practice.md) · [Training](../dev/natural_practice.py) · [Reproduce](Makefile)

**The two identical copies divided practice by writing style.**
Giving the update to whoever predicted the whole passage better
sent **2,046 of 2,048** Shakespeare passages to one copy in each
prior order. The second copy took Shakespeare in SG. The first
took it in GS. The two switched over 3,100 times per run without
style labels.

**The separation protected Shakespeare when it disappeared.**
After 4,096 further stories, Shakespeare loss rose by 0.00019
and 0.00002 bits per character. One learner trained on the
same stream lost 0.27610 and 0.29917. The pair paid about
0.011 on the final story test and twice as many predictions.
A diagnostic using actual source labels for the updates gave
almost the same results as the competing pair.

[Watch the same copy take opposite roles](/home/user/data/research/llm-fundamentals/exp_00122/001_natural/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00122/001_natural/summary.json) · [Predictions and checkpoints](/home/user/data/research/llm-fundamentals/exp_00122/001_natural/)

## What changed

Keep the [F121](../00121-teach-residual/README.md) models,
practice positions and ordinary GPT-3.5 TinyStories (H).
Replace its 2,048 exceptional passages by fresh Shakespeare
(S). Use ordinary spelling throughout. S occupies one quarter
of the first 8,192 passages in random order. Only H appears
for the final 4,096. Neither a spelling map nor a regular
schedule of exceptions gives away the split.

Use [F111 Most](../00111-one-learner/README.md) at 32,768
H passages, seed 2701. In earlier practice SG learned
Shakespeare before GPT-4 TinyStories. GS used the opposite
order. These are fresh passages from previously encountered
styles. Each pair takes identical starting weights, AdamW
moments and clocks from its order. The opportunity to split
is given at the start. No original bank, replay, source cue
or test feedback goes to a deployable learner.

- **Winner** trains the copy with lower loss on all 128
  targets, choosing the first in a tie.
- **Hard** trains the second only if the first's suffix loss
  exceeds 2.36726 in SG or 2.32154 in GS. Use the ordinary
  mean plus three sample standard deviations on the same
  256 earlier H passages as F121.
- **Lag** follows Hard's decisions a passage late, beginning
  with the first copy. Here it matches Hard's update counts
  exactly. It depends on a separate run.
- **Single** does everything alone.
- **Source** receives the true style only to assign practice
  after forecasting. It always gives S to the second copy.
  This diagnostic need not be optimal.

All make one update after the entire passage. A pair gives
each copy equal initial probability on the last 96 targets.
Adjust after each observed character and reset on the next
passage. Real previous characters are available. The learner
trained on a passage never gets to select its own forecast
after the fact. Lower scores are better.

## How quickly did the split emerge?

The first three numeric columns count updates to the **second
copy** out of 6,144 H, 2,048 S and 4,096 returning H passages.
First use is its first update. Switches count changes in who
practiced, including during the return.

| Order | Rule | Stories in mix | Shakespeare in mix | Return | First use | Switches |
|---|---|---:|---:|---:|---:|---:|
| SG | Hard | 48 | 2020 | 28 | 6 | 3124 |
| SG | Winner | 61 | 2046 | 9 | 2 | 3104 |
| SG | Lag | 1542 | 526 | 28 | 7 | 3124 |
| SG | Single | 0 | 0 | 0 | — | 0 |
| SG | Source | 0 | 2048 | 0 | 6 | 3054 |
| GS | Hard | 43 | 2025 | 27 | 6 | 3126 |
| GS | Winner | 6043 | 2 | 4089 | 2 | 3123 |
| GS | Lag | 1544 | 524 | 27 | 7 | 3126 |
| GS | Single | 0 | 0 | 0 | — | 0 |
| GS | Source | 0 | 2048 | 0 | 6 | 3054 |

In the viewer, select Winner in each order. The second copy's
share of S goes to nearly 100% in SG and nearly zero in GS.
Count disagreement after identifying which copy received
more S for analysis only. During the first 256 passages there
were 40 and 67 disagreements. Across 257–2,048 there were 15
and 26. Across 2,049–8,192 there were only eight and ten.
During the absence, nine and seven H updates went to the S
specialist. The units have interchangeable roles. A fixed
copy ID alone would hide the separation.

## Retention, acquisition and costs

Frozen losses are **H / S** in bits per character, 506
unseen passages per style. These passages differ across
styles. Keep both sets fixed at every checkpoint.

| Order | Rule | 0 | 256 | 2,048 | 8,192 | 12,288 |
|---|---|---:|---:|---:|---:|---:|
| SG | Hard | 1.68007 / 3.14979 | 1.68596 / 2.83451 | 1.68489 / 2.56614 | 1.67177 / 2.44616 | 1.64724 / 2.45147 |
| SG | Winner | 1.68007 / 3.14979 | 1.68497 / 2.86332 | 1.68389 / 2.56544 | 1.67173 / 2.44367 | 1.64707 / 2.44385 |
| SG | Lag | 1.68007 / 3.14979 | 1.68035 / 3.00532 | 1.68388 / 2.81236 | 1.67822 / 2.70064 | 1.64211 / 2.82051 |
| SG | Single | 1.68007 / 3.14979 | 1.69550 / 2.95842 | 1.70313 / 2.77178 | 1.68026 / 2.66422 | 1.63672 / 2.94032 |
| SG | Source | 1.68007 / 3.14979 | 1.68596 / 2.83451 | 1.68384 / 2.56499 | 1.67154 / 2.44429 | 1.64679 / 2.44423 |
| GS | Hard | 1.63922 / 3.23543 | 1.64806 / 2.92720 | 1.64694 / 2.61921 | 1.62878 / 2.45395 | 1.61829 / 2.46227 |
| GS | Winner | 1.63922 / 3.23543 | 1.64372 / 2.96772 | 1.64697 / 2.61959 | 1.62900 / 2.45266 | 1.61817 / 2.45269 |
| GS | Lag | 1.63922 / 3.23543 | 1.63981 / 3.08445 | 1.64474 / 2.87117 | 1.63866 / 2.71646 | 1.61014 / 2.86837 |
| GS | Single | 1.63922 / 3.23543 | 1.65468 / 3.03537 | 1.66052 / 2.82297 | 1.64065 / 2.67045 | 1.60732 / 2.96962 |
| GS | Source | 1.63922 / 3.23543 | 1.64806 / 2.92720 | 1.64619 / 2.61723 | 1.62842 / 2.45340 | 1.61803 / 2.45340 |

Both Winner and Hard passed the [planned comparisons](../tasks/00110-natural-practice.md#decision)
in both orders. Both beat Single and Lag on final S by more
than 0.03 while staying within +0.03 on final H. Lag matches
Hard's counts, so comparison with Winner includes a change in
both timing and counts. Neither Winner nor Hard beat the
other by 0.03. Prefer Winner for now because it needs no
calibrated loss threshold.

| Order | Practice | S lost after 8,192 | Final S saving vs Single | Final H cost vs Single |
|---|---|---:|---:|---:|
| SG | Winner | 0.00019 | 0.49647 | 0.01034 |
| SG | Hard | 0.00531 | 0.48885 | 0.01052 |
| GS | Winner | 0.00002 | 0.51693 | 0.01085 |
| GS | Hard | 0.00832 | 0.50735 | 0.01097 |

The following are pre-update scores. Stories and Shakespeare
are within the mix. The final two columns follow the first
and last S passages. Single had the lowest loss during the
return. Winner paid 0.00573 and 0.00623 more there. Its live
S cost against Source was 0.00176 and 0.00252.

| Order | Rule | Mix | Stories | Shakespeare | Return | First 256 shakespeare | Last 256 shakespeare |
|---|---|---:|---:|---:|---:|---:|---:|
| SG | Hard | 1.89877 | 1.67633 | 2.56608 | 1.65560 | 2.84529 | 2.45072 |
| SG | Winner | 1.89899 | 1.67628 | 2.56713 | 1.65550 | 2.85628 | 2.44967 |
| SG | Lag | 1.96272 | 1.67851 | 2.81532 | 1.65343 | 3.02988 | 2.69665 |
| SG | Single | 1.96141 | 1.68865 | 2.77970 | 1.64976 | 3.00513 | 2.65645 |
| SG | Source | 1.89841 | 1.67610 | 2.56537 | 1.65532 | 2.84462 | 2.44981 |
| GS | Hard | 1.88062 | 1.64108 | 2.59925 | 1.62360 | 2.91750 | 2.46953 |
| GS | Winner | 1.88101 | 1.64105 | 2.60087 | 1.62390 | 2.93607 | 2.46849 |
| GS | Lag | 1.94621 | 1.64226 | 2.85803 | 1.62020 | 3.10350 | 2.72674 |
| GS | Single | 1.94205 | 1.65190 | 2.81252 | 1.61767 | 3.06988 | 2.67487 |
| GS | Source | 1.88028 | 1.64093 | 2.59835 | 1.62359 | 2.91684 | 2.46865 |

Individual frozen scores are **first / second**. In GS look
at Winner's first copy and Hard's second. Both know S better.
The single learner remained quite good on H, but lost S.
Its advantage on the H test includes the cost of giving
two readers equal starting probabilities in the deployed pair.

| Order | Rule | Stories 8192 | Shakespeare 8192 | Stories 12288 | Shakespeare 12288 |
|---|---|---:|---:|---:|---:|
| SG | Hard | 1.66146 / 2.19317 | 3.17130 / 2.43609 | 1.63686 / 2.10850 | 3.18872 / 2.44129 |
| SG | Winner | 1.66151 / 2.20751 | 3.18626 / 2.43354 | 1.63666 / 2.19191 | 3.19049 / 2.43376 |
| SG | Lag | 1.68620 / 1.69806 | 2.69616 / 2.78911 | 1.64214 / 1.69470 | 2.97874 / 2.81194 |
| SG | Single | 1.68026 / — | 2.66422 / — | 1.63672 / — | 2.94032 / — |
| SG | Source | 1.66126 / 2.21784 | 3.18348 / 2.43422 | 1.63638 / 2.21784 | 3.18822 / 2.43422 |
| GS | Hard | 1.61849 / 2.11383 | 3.26277 / 2.44377 | 1.60797 / 2.03340 | 3.27785 / 2.45197 |
| GS | Winner | 2.12476 / 1.61873 | 2.44244 / 3.26840 | 2.11197 / 1.60780 | 2.44246 / 3.27837 |
| GS | Lag | 1.64523 / 1.65768 | 2.71045 / 2.83178 | 1.61141 / 1.64966 | 3.02016 / 2.86084 |
| GS | Single | 1.64065 / — | 2.67045 / — | 1.60732 / — | 2.96962 / — |
| GS | Source | 1.61809 / 2.14437 | 3.26442 / 2.44325 | 1.60763 / 2.14437 | 3.27700 / 2.44325 |

## What this supports

Giving the better predictor the update worked on natural
interleaved writing styles as well as word reversals. The same
Hard rule lost 0.119–0.155 on reversals in F121. Its 28 and
27 further H updates were less damaging here. Both experiments
used the same H rows and timing and changed the minority text.
They do not identify which property of those texts matters.
These are small character models on normalized passages. The
result establishes neither text generation quality nor the
ability to decide when to split. Test a single learner that
can invite a backup from its own observed loss.

## Reproduction

Plan `8bcca0cf` preceded implementation. Use [F101's archived
Gutenberg text](../00101-frozen-tree/README.md) and F107's
normalization. With NumPy seed 1222701, shuffle aligned
129-byte blocks, skip 1,335 and retain 2,554. Reject shared
48-byte pieces against the earlier lineage, Tiny Shakespeare,
all F109 practice and tests and the current draw. Rebuild the
24 exclusions in F121 and check its row order and H inputs.
The closed exam stayed sealed.

Each pair forecasts 3,145,728 live targets and 1,295,360
probe targets. Single costs half. Two sets of 562,176 weights
and two moments per weight occupy 13,492,224 bytes, excluding
clocks, gradients and temporary buffers. CPU with eight workers,
one PyTorch thread apiece. All 12,288 steps use AdamW at
0.0001 and norm clipping at 1.

Run `make run page verify`. Repeat with reproduced BASE, SINGLE,
MAP and PAIRED archives into a fresh OUT. From the first run
use `make compare REPEAT=...`. The [independent verifier](../dev/verify_natural.py)
checked source generation, forecasts sampled in double precision,
optimizer clocks, assignments, the causal mixture, costs, scores
and embedded page data.

[Run](/home/user/data/research/llm-fundamentals/exp_00122/run.log) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00122/metrics.log) · [Verification](/home/user/data/research/llm-fundamentals/exp_00122/full.log) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00122/source.sha256)

The [repeat](/home/user/data/research/llm-fundamentals/exp_00122/compare.log) matched data, logical
states, decisions, scores and the viewer. All [22 tests](/home/user/data/research/llm-fundamentals/exp_00122/tests-after.log)
passed before and after. [Offline Chromium](/home/user/data/research/llm-fundamentals/exp_00122/browser.log)
checked 50 combinations and all 960 windows at each of six
widths. [Results](/home/user/data/research/llm-fundamentals/exp_00122/results.sha256).
