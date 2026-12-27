# c/00028 · Should good predictions earn a challenger more turns?

**Complete · 2026-12-27** · Source `c/00028` · [Plan](../tasks/00019-prioritize-challengers.md) · [Model](../dev/prioritize_challengers.py) · [Makefile](Makefile)

**Favoring rivals with fewer recent errors made the fully visible puzzle
harder to learn.** Total mistakes rose from **628 to 900** over four runs.
Three exceeded the 53-extra-error allowance. Both methods eventually solved
every case, but Priority took longer to settle in all four visible runs.
The first gate failed. We stopped before the perfect shortcut and blind
seeds, so recovery from the failure in [Column 27](../00027-local-agreement/README.md)
remains untested.

[Inspect who got another turn](/home/user/data/research/column/exp_00028/001_priority/comparison.html) · [Scores and choices](/home/user/data/research/column/exp_00028/001_priority/summary.json) · [Messages and tests](/home/user/data/research/column/exp_00028/001_priority/evidence.json)

Open the viewer at scene 4. D/E has predicted just once and won. Its
estimated error is 46.875%, against 58.98% for E/F after three attempts.
Priority picks D/E again. It wins the disagreement and takes over on scene
5. Ordinary rotation gives the turn to C/E, leaving E/F in charge. Both
incumbents were poor in those first scenes. This early difference changes
which local cells collect evidence next.

## One change to sparse competition

A scene presents six markers once each in a varying order with gaps and
six visible fair bits. A before B calls for AND of cells 1 and 2. B first
calls for NAND of cells 3 and 4. In the hidden condition an independent
unobserved bit replaces cell 2 in the target. E/F agrees with A/B with
probability 7/8 for 1,280 scenes, followed by 512 uniform orders. We used
seeds 0 and 1 with clean feedback and with 18 fixed corruptions per seed.

**Agreement** uses the Column 27 learner. A leader answers and a rotating
rival also predicts. Each active direction asks up to four pairs of cells
for two-bit messages. Both predictions precede learning. A single external
correctness bit and the binary answer determine the reported target.
Both active directions learn locally from it. No past scenes are stored
by the learner.

**Priority** uses one error estimate per cue direction, 30 numbers in all.
Each starts at 1/2. Each time a direction predicts, including by fallback,
it keeps 7/8 of its estimate and adds 1/8 of the reported mistake. Idle
directions keep their values. The cue score averages both directions.
Before each even scene, the best rival tied with the leader in structural
rank gets the challenger seat if its error estimate is at least 6.25
percentage points lower. Equal scores favor reverse lexical order. These
turns leave the rotation cursor unchanged. Every other opportunity follows
ordinary rotation. For diagnostics we recorded the same error estimates
in Agreement, which never used them to select cues.

Both methods rank cues by viable directions, then complete directions.
A tied rival can take over by winning two disagreements within 64 scenes.
The [duel rules](../dev/short_duels.py), [local agreement scores](../dev/local_agreement.py)
and retirement threshold of `3 + floor(n / 32)` contradictions after
n observations stayed fixed. The threshold was chosen knowing the 1%
corruption rate.

## Gate 1 · Imperfect shortcut

Paired values show **Agreement / Priority**. Stable is the first update
after which A/B and the correct complete visible tables stay selected
with any hidden direction empty. Unique is the first update with only
A/B still viable. The priority column counts extra turns awarded to A/B
out of all priority turns.

| Seed | Input 2 | Flips | Total errors | Change | Stable | Unique | A/B priority | Pair messages |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 184 / 251 | **+67** | 495 / 669 | 1284 / 911 | 16 of 43 | 6810 / 6574 |
| 0 | Visible | 18 | 181 / 230 | +49 | 515 / 600 | 1108 / 964 | 14 of 71 | 6651 / 6472 |
| 0 | Hidden | 0 | 427 / 413 | −14 | 932 / 737 | 941 / 737 | 18 of 77 | 5708 / 5542 |
| 0 | Hidden | 18 | 413 / 415 | +2 | 731 / 718 | 737 / 796 | 21 of 58 | 5557 / 5634 |
| 1 | Visible | 0 | 154 / 241 | **+87** | 442 / 659 | 1252 / 986 | 17 of 48 | 6851 / 6595 |
| 1 | Visible | 18 | 109 / 178 | **+69** | 335 / 420 | 1179 / 1219 | 7 of 34 | 6789 / 6832 |
| 1 | Hidden | 0 | 428 / 429 | +1 | 815 / 830 | 821 / 847 | 33 of 66 | 5654 / 5706 |
| 1 | Hidden | 18 | 441 / 406 | −35 | 778 / 732 | 778 / 840 | 5 of 51 | 5503 / 5663 |

Hidden errors fell from 1,709 to 1,663, with small regressions in two
runs. At the shift both methods already led with A/B every time. Its
first use in either seat after the shift was as leader on scene 1,281.
No priority turn occurred in the last 512 scenes. Errors in that interval
were identical for each comparison, zero when visible and 68 or 70 when
hidden. All final exhaustive checks passed. Visible runs scored
46,080/46,080. With a hidden input A-first reached its ceiling of
34,560/46,080, and B-first scored 46,080/46,080.

## How the first 512 scenes changed

The four visible runs show why more time as a challenger can be misleading.

| Scenes | A/B challenged | A/B led | Priority turns for A/B | True errors |
|---|---:|---:|---:|---:|
| 1–128 | 36 / 33 | 0 / 0 | 2 of 44 | 164 / 209 |
| 129–512 | 73 / 110 | 503 / 129 | 13 of 106 | 462 / 545 |
| 513–1,280 | 0 / 65 | 3,072 / 2,732 | 39 of 46 | 2 / 146 |

By scene 512, A/B had earned only **15 of 150** priority turns in the
visible runs. It led on 129 scenes versus 503 under rotation. Later, A/B
won most priority turns while trying to catch up. Agreement had already
selected it as leader on every visible scene from 513 onward.

Across all 196 visible priority turns the favored rival got 112 answers
right against 104 by the incumbent. When the rival was A/B the split was
38 versus 29. Other rivals scored 74 versus 75. Thus even a small
same-scene accuracy advantage on the selected trials was compatible with
more subsequent mistakes. Promotions of other cues rose from 1 to 7 in
visible runs and from 5 to 12 in hidden runs.

There are two reasons for caution. A single early success can buy another
turn before a rival has demonstrated reliable predictions. And a
direction's estimate survives changes in the spatial pair supplying its
answer. Changing the challenger also changes later training. The evidence
does not isolate any one of these effects or tell us whether priority
would help after a fully convincing shortcut.

## Cost and verification

Priority used 448 of 7,300 challenger turns for preferential choices,
including 131 for A/B. Each run used 1,792 external bits and at most
eight pair messages per scene out of 225 cue and pair combinations.
Agreement and Priority used 49,523 and 49,018 messages respectively,
with 45,935 and 45,430 local agreement score computations. Priority made
21,636 directional estimate updates. Exact arithmetic and diagnostic
bookkeeping are additional work outside the message budget.

Run `make test run verify OUT=/tmp/column28` with a new or empty directory
and Python 3.10+ on CPU. All [11 tests](../dev/test_prioritize_challengers.py)
passed and all eight Agreement traces reproduced Column 27. The
[independent recount](../dev/verify_prioritize_challengers.py) tracked
weighted successes with integer numerators and powers of two. It checked
28,672 scenes, 7,200 receiver states, 98,541 messages, 91,365 agreement
scores, 7,741,440 clean answers and the stop decision. The
[offline viewer](../dev/prioritize_challengers.html.in) was tested at four
widths with 2,208 displayed choices and 8,832 error and trial rows
checked. The repeat produced byte-identical artifacts. The archive passed
SHA-256 checks and a fresh recount.
