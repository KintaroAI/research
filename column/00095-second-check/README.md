# c/00095 · Who should get the second check?

**Complete · 2026-12-28** · Source `c/00095` (`983c27ea`) · [Plan](../tasks/00086-second-check.md) · [Runner](../dev/second_check.py) · [Reproduce](Makefile)

**Giving the second check to a strongly ranked pair repaired
all seven remaining wrong rules.** On 16 new layouts with four
flips per step, Target made zero upper test mistakes out of
65,536. Ordinary practice made 1,532 and random assignment
made 2,124. Three new layouts accounted for the entire test
gain. Target also saved 7,424 active training scenes there.

This worked with previously trained XOR readers, reliable
feedback to those readers and no new lower labels. During
practice five of 28 layouts got worse. One wrong assignment
cost a learner 35 useful lessons before it recovered.

[Compare the layouts](/home/user/data/research/column/exp_00095/001_second_check/comparison.html) · [Scores](/home/user/data/research/column/exp_00095/001_second_check/summary.json) · [Histories](/home/user/data/research/column/exp_00095/001_second_check/evidence.json)

## One change to practice

[C92](../00092-ranked-stop/README.md) kept six pairs per lower
cell. Four cells had the right two inputs ranked first by
scene 384 but finished with a different pair. Three of them
together received just one lesson on the right pair during
the final 256 scenes. Can redistributing checks close that gap?

Each lower cell must learn an XOR or XNOR of two hidden inputs
among 24. Both layers predict before feedback. The frozen upper
readers from [C80](../00080-local-readiness/README.md) recover
their true answers from their guesses and correctness bits.
The lower cells agree on output signs around two four-cycles
after the first scene. Then they learn a change if both readers
report one, stability if neither does, and skip a split vote.
Each pair fits the five Boolean functions that depend on both
inputs up to complement. Set each to zero on its first-scene
pattern, including for pairs admitted later.

Every 128 scenes through 896, rank inputs by how often they
changed when both readers changed. The two highest ranked
inputs can freeze as a pair if the second beats the third by
at least four counts. Also require 32 accepted checks, all four
patterns observed, complete votes and at least four fewer
disagreements than the next best function.
If this fails, revise the four retained inputs as in C92.

All methods keep checking and predicting with the leader.
**Ranked** spends the second check on the least observed rival.
When the input margin passes but the pair lacks evidence or
just entered, **Target** reserves the second check for that
pair for the next 128 scenes. **Lottery** makes the same
reservation for a uniformly drawn resident pair. If the
reserved pair leads, check the ordinary rival. Frozen cells keep
predicting with one read. No one gets a third check.

## Four flips per step

Replay 12 C92 layouts. Add 9501–9516 with new lower wiring,
signs, walks and probes on the same four upper networks. Change
four distinct uniformly chosen bits each step. After 1,024
scenes, test on 512 fresh fair vectors outside that layout's
walks and inherited history. Each layout gives eight rules,
eight paths, 8,192 live answers and 4,096 test answers.

| Layouts | Method | Equal work | Final rules | Paths | Active scenes | Live errors | Test errors |
|---|---|---:|---:|---:|---:|---:|---:|
| 12 replays | Ranked | 80 | 92 | 88 | 39,296 | 18,830 | 2,036 |
| 12 replays | Target | 95 | 96 | 96 | 33,920 | 14,786 | 0 |
| 12 replays | Lottery | 70 | 89 | 82 | 44,032 | 23,392 | 3,506 |
| 16 new | Ranked | 103 | 125 | 122 | 55,680 | 27,784 | 1,532 |
| 16 new | Target | 128 | 128 | 128 | 48,256 | 22,230 | 0 |
| 16 new | Lottery | 93 | 124 | 120 | 59,520 | 32,120 | 2,124 |

**Equal work** scores each lower rule at the earliest of that
cell's three stops or 1,024. Compare the frozen rule or current
leader before revision. The evaluator alone uses this cutoff.
Across 28 layouts each method spent 163,840 lower checks and
made 92,488 updates by these cutoffs. Of 111 assignments, Target picked the right
pair 110 times and Lottery 18. Target taught the intended pair
19,515 times against 15,204 for Ranked and 14,669 for Lottery.
Assignments changed 6,920 actual second checks for Target and
9,937 for Lottery. A pair already leading or next in line needs
no redirection.

Allow one common sign reversal per cycle. An intact path needs
two correct lower rules with compatible signs. Target passed
the [transfer criteria](../tasks/00086-second-check.md#decision-before-runs)
in both groups. Upper test errors fell by 4.14 percentage points
on replays and 2.34 on new layouts, with no final regressions.
The fresh repairs were 9507 L1, 9509 L4 and 9511 L6. On 9507
L1, Ranked taught the true pair 50 times through scene 256 and
never again. Target gave it 71 more lessons and froze it at 512.

Target froze all 224 rules correctly by scene 640.
Ranked and Lottery never froze a wrong rule either. Eight and
12 cells respectively reached the end without stopping. Target
passed the separate absolute quality checks on 28 layouts,
Ranked on 21 and Lottery on 18. Swapping messages with 512
donors per layout gave both correct answers on 57,422/57,422
disagreements for Target, 54,639 for Ranked and 53,137 for
Lottery. Noise swaps changed nothing.

## What the second check displaced

By the equal cutoffs Target gained 4,346 accepted lessons on
the true pair and lost 35 against Ranked. All 35 losses came
from 8401 L8. At 128, inputs 14 and 20 topped the ranking
instead of 5 and 20. Four accepted checks went directly from
the right pair to the wrong one. Later choices also changed.
By 256 the right pair had 13 lessons against 48 for Ranked.
It recovered at 384.
On the same layout L3 received 24 more lessons on the correct
pair. Noise narrowed its function lead from four to three,
also delaying its stop by 128. Fifty cells stopped earlier
and just these two later.

Target [fixed 12,270 live answers and lost 2,672](/home/user/data/research/column/exp_00095/details.log).
In 742 losses, two earlier lower mistakes had canceled. In the other
1,930, both lower messages had previously been correct.
[Five layouts](/home/user/data/research/column/exp_00095/hazards.log)
had more live errors overall, including two new ones. Four
of the five had only correct assignments. A rival can still
lead and make mistakes while the reserved pair learns.

## What made ranking informative

A [post-run count](/home/user/data/research/column/exp_00095/mechanism.log)
over all 10,626 possible four-bit changes explains the signal.
The cell and its two neighbors in the cycle use disjoint pairs.
Both readers change when the cell alone toggles among those
three, or when both neighbors toggle without it. The first
case occurs 1,704 times and the second 616. Each intended input
changes with both readers in 856 cases, each other input in
344. This advantage depends on the wiring and the walk.

Even flips preserve raw parity. On the new layouts, 32,656
test answers came from the opposite parity. Ranked missed 752
and Target none. A [separate check](/home/user/data/research/column/exp_00095/holdout.log)
also covered all 16 local input patterns of each frozen Target
path. The 28 layouts share four inherited networks. They give
limited evidence about other readers or tasks.

## Controls and cost

With one or two flips, all three methods learned all 224 rules
and passed every transfer check. There was no remaining test
error to reduce. Counts below sum over 28 layouts per method.

| Flips | Method | Live errors | Last 256 | Lower checks | Updates | Frozen reads | All pair evaluations |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Ranked | 30,162 | 0 | 185,856 | 154,144 | 136,448 | 551,680 |
| 1 | Target | 24,796 | 0 | 160,768 | 133,400 | 148,992 | 539,136 |
| 1 | Lottery | 32,662 | 0 | 190,464 | 158,086 | 134,144 | 553,984 |
| 2 | Ranked | 25,380 | 0 | 146,688 | 104,208 | 156,032 | 532,096 |
| 2 | Target | 22,604 | 0 | 135,168 | 95,944 | 161,792 | 526,336 |
| 2 | Lottery | 26,232 | 0 | 146,176 | 103,826 | 156,288 | 531,840 |
| 4 | Ranked | 46,614 | 1,986 | 189,952 | 107,284 | 134,400 | 553,728 |
| 4 | Target | 37,016 | 0 | 164,352 | 92,780 | 147,200 | 540,928 |
| 4 | Lottery | 55,512 | 3,514 | 207,104 | 117,010 | 125,824 | 562,304 |

Each row includes 229,376 upper reads. The final 256 scenes
supply 57,344 answers. Feedback costs that
many correctness bits, one delivery per lower check, 896
six-bit sign packets and 448 closure bits. Each active lower
scene scores 24 inputs and each accepted check tests five
functions. At four flips Target made 82,176 preference checks
and saved 13.5% of active training and 2.3% of pair evaluations
against Ranked. Lottery made 280 draws. Peak storage stayed
at 48 pairs per layout. Sampled state reached 38–39 kB.
Training and logging over all flip counts took 6.26, 6.52 and
6.96 CPU seconds in table order. The four prior networks cost
65,536 labels and 183,296 pair evaluations.
[Counts](/home/user/data/research/column/exp_00095/counts.json) · [Resources](/home/user/data/research/column/exp_00095/001_second_check/resources.json)

CPU, Python 3.12.3, open probes. Plan `d7d9d072` preceded code.
Run `make run verify OUT=/tmp/c95-new` with pinned C80 and C92.
[102 tests](/home/user/data/research/column/exp_00095/tests-after.log)
passed. Self-review by [independent reconstruction](../dev/check_second_check.py)
[verified](/home/user/data/research/column/exp_00095/verify.log)
1,526,528 checks, 1,301,120 frozen reads, 1,066,682 updates,
5,160,960 probe forecasts, matching budgets and decisions.
A [repeat](/home/user/data/research/column/exp_00095/compare.log)
matched summary, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00095/browser.log)
checked 1,344 views at each of three widths.
[Source hashes](/home/user/data/research/column/exp_00095/source.sha256) · [Results](/home/user/data/research/column/exp_00095/results.sha256)
