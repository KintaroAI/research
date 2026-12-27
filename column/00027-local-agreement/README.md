# c/00027 · Can repeated agreement reveal the right cells sooner?

**Complete · 2026-12-27** · Source `c/00027` · [Plan](../tasks/00018-local-agreement.md) · [Model](../dev/local_agreement.py) · [Makefile](Makefile)

**The right inputs were ready earlier, but the wrong cue kept answering.**
Agreement selected cells 1 and 2 for the A-first branch by the shift in
all four fully visible perfect-shortcut runs. Duel selected the wrong pair
in all four. Yet with clean feedback, Agreement took **119 and 101 updates**
to settle after the shift. Both missed the 64-update deadline. We stopped
before testing 36 flipped feedback bits.

[Follow each switch](/home/user/data/research/column/exp_00027/001_agreement/comparison.html) · [Scores and decisions](/home/user/data/research/column/exp_00027/001_agreement/summary.json) · [Messages and clean tests](/home/user/data/research/column/exp_00027/001_agreement/evidence.json)

In the viewer, choose **seed 1** with the perfect shortcut and clean
feedback. Agreement has both correct pairs at the shift. It promotes A/C
and then A/F before A/B gets its first turn at +102. Change to **18 flips**
and A/B answers at +12. Two seeds and one corruption pattern per seed
give little basis for concluding that noise itself helps.

## What changed

The [Column 26](../00026-short-duels/README.md) learner sees six markers
once each in a new order, with varying gaps, and six fair bits. A before
B calls for AND of cells 1 and 2. B first calls for NAND of 3 and 4.
In the hidden version an independent unseen bit replaces cell 2 in the
target. E/F agrees with A/B with probability 7/8 or perfectly for 1,280
scenes. The final 512 scenes use uniform orders. Clean and noisy runs
share scenes. Noisy runs flip 18 of 1,792 feedback bits.

The leading cue and one rotating challenger each read up to four pairs.
The leader alone answers. Afterward, one correctness bit suffices to
recover the reported binary target. Both active directions learn from
it. Two wins on disagreements within 64 scenes let a challenger take
over while tied for top rank. Receivers retain counts and retire once
every two-input rule has at least `3 + floor(n / 32)` contradictions in
n observations. This threshold was chosen knowing the 1% noise level.
Neither method keeps past scenes for training.

**Duel** prefers pairs with more patches having a clear majority, then
more observations, then reverse lexical order. **Agreement** puts one
new score before those criteria. For each of the ten rules that depend
on both inputs, score each of 00, 01, 10 and 11 by

    (1 + votes matching the rule) / (2 + all votes for this patch)

Use the best four-patch mean. This assumes the known uniform distribution
of the visible bits. A missing patch contributes 1/2. A pair can lead
despite missing entries. Prediction still uses its actual majority or
the direction's overall vote for a missing or tied entry. The extra
computation can change which pairs and cues receive future evidence.

## Gate 1 · Imperfect shortcut

All eight comparisons passed. Visible total errors fell from **1,038 to
628**. Hidden errors fell from 1,731 to 1,709, with two individual
regressions of 9 and 8 errors, within the allowance of 53. Both methods
had the right inputs by update 1,280 and used A/B on scene 1,281 in
every case. Final 512 errors were identical within each comparison, zero
when visible and 68 or 70 when hidden.

Paired entries show **Duel / Agreement**. Stable counts updates until
A/B and the correct complete visible tables stay selected, with any hidden
direction empty. Unique is the first update with only A/B still viable.
The Scores column counts additional local score computations in Agreement.

| Seed | Input 2 | Flips | Stable | Unique | Total errors | Pair messages | Scores |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 826 / 495 | 911 / 1284 | 285 / 184 | 6383 / 6810 | 6362 |
| 0 | Visible | 18 | 737 / 515 | 857 / 1108 | 289 / 181 | 6287 / 6651 | 6203 |
| 0 | Hidden | 0 | 695 / 932 | 729 / 941 | 418 / 427 | 5531 / 5708 | 5259 |
| 0 | Hidden | 18 | 735 / 731 | 793 / 737 | 437 / 413 | 5620 / 5557 | 5108 |
| 1 | Visible | 0 | 617 / 442 | 1291 / 1252 | 223 / 154 | 6770 / 6851 | 6403 |
| 1 | Visible | 18 | 664 / 335 | 1029 / 1179 | 241 / 109 | 6523 / 6789 | 6341 |
| 1 | Hidden | 0 | 776 / 815 | 782 / 821 | 443 / 428 | 5648 / 5654 | 5205 |
| 1 | Hidden | 18 | 699 / 778 | 736 / 778 | 433 / 441 | 5605 / 5503 | 5054 |

## Gate 2 · Perfect shortcut

Clean final errors rose from **184 to 214** across 2,048 scenes. With
18 flips per run they fell from **191 to 157**. The plan required fewer
errors at each dose separately. The small pooled gain of four errors
would have hidden the clean failure.

First is the first A/B prediction after the shift. Stable counts completed
updates since 1,280 with a minimum of zero. Shift shows the cue about to
answer scene 1,281. E/F was always the final rival eliminated, between
48 and 289 updates after the shift for Agreement.

| Seed | Input 2 | Flips | Shift | First | Stable | Last 512 errors | Total errors | Pair messages | Scores |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | EF / EF | 53 / 113 | 76 / **119** | 20 / 38 | 50 / 55 | 7281 / 7265 | 6817 |
| 0 | Visible | 18 | EF / EF | 75 / 38 | 84 / 37 | 26 / 12 | 54 / 38 | 7192 / 6994 | 6546 |
| 0 | Hidden | 0 | EF / EF | 4 / 4 | 3 / 3 | 70 / 70 | 419 / 402 | 6014 / 6038 | 5589 |
| 0 | Hidden | 18 | EF / AB | 4 / 1 | 3 / 0 | 70 / 68 | 417 / 411 | 5923 / 6069 | 5620 |
| 1 | Visible | 0 | EF / EF | 59 / 102 | 106 / **101** | 22 / 32 | 45 / 49 | 7392 / 7274 | 6826 |
| 1 | Visible | 18 | EF / EF | 50 / 12 | 104 / 11 | 21 / 3 | 44 / 21 | 7291 / 7233 | 6785 |
| 1 | Hidden | 0 | AB / EF | 1 / 4 | 61 / 61 | 72 / 74 | 423 / 400 | 5958 / 5961 | 5512 |
| 1 | Hidden | 18 | EF / EF | 4 / 4 | 61 / 61 | 74 / 74 | 437 / 416 | 5865 / 5955 | 5506 |

Of six matched E/F starts, Agreement stabilized sooner in three, tied
twice and slowed once. The clean seed 0 slowdown also failed the strict
speed criterion. The two different starts cannot establish faster switching.

## Who held up the switch?

On clean seed 0, Agreement already had the right A-first pair after 1,280
updates. Its B-first choice was still 2+4. A/F briefly took over from
E/F, and A/B started answering only at +113, still with 2+4. Both full
tables settled by +119. On clean seed 1, both pairs were already correct
at the shift. The delay there was entirely in getting A/B to lead.

Here are the local votes in both clean A-first branches, in patch order
00, 01, 10 and 11. Each entry counts zero/one reports. First samples
the branch just before its first A/B prediction after the shift. The
viewer includes every surviving pair at both times for all cases.

| Seed | Moment | Duel leader | Duel 1+2 | Agreement leader 1+2 |
|---|---|---|---|---|
| 0 | Shift | 2+3 · 5/0 4/0 1/0 1/2 | 1/0 4/0 2/0 0/6 | 6/0 5/0 2/0 0/5 |
| 0 | First | 2+3 · 5/0 4/0 1/0 1/2 | 1/0 4/0 2/0 0/6 | 6/0 6/0 4/0 0/7 |
| 1 | Shift | 5+6 · 1/0 1/3 2/0 3/1 | 2/0 2/0 0/0 0/3 | 4/0 3/0 2/0 0/5 |
| 1 | First | 4+6 · 3/1 2/1 1/0 0/2 | 2/0 2/0 0/0 0/4 | 5/0 8/0 4/0 0/7 |

An incomplete pair could lead. On noisy seed 0, Agreement favored 1+2
with no observations of 00 at the shift. It acquired the missing entry
by its first A/B prediction. Across the four visible shortcut cases,
Duel used a wrong pair on 63 of 1,815 actual A/B predictions and an
incomplete or invalid table on 16. Agreement had 4 and 2 such events in
1,787 predictions. In hidden cases the wrong-pair count rose from
110/2,765 to 192/2,661. A hidden direction should be empty. These counts
can overlap, and the sets of scenes on which A/B answered differed.

Across both streams both methods made 25 promotions. Promotions of cues
other than A/B rose from 10 to 14. Improving agreement at one level
changed the competition at the next. These results cover a single puzzle
with known candidate inputs, known Boolean rule class and binary feedback
that reveals the target once the guess is known.

## Cost and verification

Every run used 1,792 feedback bits and at most eight two-bit messages per
scene. Total pair messages rose from 101,283 to 102,312. Agreement computed
95,136 additional scores, each checking ten four-patch means. Both methods
passed all final exhaustive checks with only A/B and the correct visible
pairs surviving. Visible runs scored 46,080/46,080. With a hidden input,
A-first scored 34,560/46,080 and B-first 46,080/46,080.

Run `make test run verify OUT=/tmp/column27` on a CPU with Python 3.10+
and a new or empty output directory. All [10 tests](../dev/test_local_agreement.py)
passed. All 16 Duel baselines reproduced Column 26. The [independent
recount](../dev/verify_local_agreement.py) used exact distances to the
nearest legal rule. It checked 57,344 scenes, 14,400 receiver states,
203,595 pair messages, all additional score decisions, 15,482,880 clean
test answers and the nested gates. The [offline viewer](../dev/local_agreement.html.in)
was checked at four widths, with 4,416 displayed cue and pair states and
183 rows of patch scores checked against the archive. The repeat produced
byte-identical artifacts. Archived files passed SHA-256 checks and a
fresh recount.
