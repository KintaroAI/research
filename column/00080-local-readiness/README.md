# c/00080 · Can a lower cell decide when to stop learning?

**Complete · 2026-12-28** · Source `c/00080` (`3ea409fc`) · [Plan](../tasks/00071-local-readiness.md) · [Runner](../dev/local_readiness.py) · [Reproduce](Makefile)

**Yes, with clean local feedback.** All 64 lower cells stopped
with the right inputs and votes. Passing each freed budget to
an upper cell reached six stable paths earlier than fixed staging
on all eight layouts. Both schedules eventually solved **64/64**
paths. Ready made nine late mistakes versus 410 for Staged.

**The timing mattered.** Reusing the same stop times on different
layouts froze 23 incorrect lower cells and left 40 paths incomplete.
This control matched both updates and reads across layouts.
Against Staged, Ready used the same number of updates but **11.7%
more pair evaluations** over the full run because frozen cells
kept sending predictions.

[Inspect the handovers](/home/user/data/research/column/exp_00080/001_local_readiness/comparison.html) · [Scores](/home/user/data/research/column/exp_00080/001_local_readiness/summary.json) · [Histories](/home/user/data/research/column/exp_00080/001_local_readiness/evidence.json)

## Local decisions

Use [C79](../00079-concurrent-messages/README.md)'s four layouts
and four fresh ones. Each lower receiver predicts the XOR of
two adjacent positions on an eight-bit ring hidden among 24 fair
independent bits. The eight predictions occupy fixed random
slots beside 16 fresh distractors. Each upper receiver needs
four-bit parity, the XOR of two true lower answers. The upper
learner sees only the predictions and distractors. All active
learners predict before any local correctness feedback.

A receiver updates the leader and one challenger from six pairs.
Every 128 updates rank 24 inputs and retain four. A consistent
leader with all four patterns seen can reserve its inputs from
the second revision onward. See [Six](../dev/six_start.py).

- **Ready** freezes each lower leader separately at the first
  block end with at least 32 reports, all four patterns seen and
  no contradictions to a two-input rule. This uses [C70](../00070-rule-reset/README.md)'s
  trust test before revising inputs. The frozen cell sends its
  predictions without further feedback. Starting next scene,
  its two checks train a randomly assigned upper receiver.
  Assignment uses no knowledge of useful inputs.
- **Yoked** takes the stop times from Ready on the next layout
  in its group of four, wrapping around. It keeps the recipient's
  random assignment.
- **Staged** releases all eight budgets together after 1,024 scenes.
- **Concurrent** trains both full layers for 1,024 scenes, using
  up the same update budget in half the environment exposure.

The other schedules train eight receivers per scene through 2,048.
Each method receives 16,384 correctness bits and makes 32,768
pair updates per layout. Inactive upper receivers predict zero
on early tests. No probe feedback, true roles or timing cues
reach the readiness decision.

## What survived

Late errors cover the last 512 live scenes of each method.
Each test uses 512 fixed fresh scenes. Each error column has
32,768 answers. Exact paths require the intended upper pair,
both lower pairs and all their votes. Successful swaps require
both answers correct when the donor needs a different answer
and replaces all eight messages. There were 16,372 disagreements.
Noise flips count changes from swapping only distractors.

| Schedule | Bad stops | Lower test | Upper late | Upper test | Paths | Successful swaps | Noise flips |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ready | 0 | 0 | 9 | 0 | 64 | 16,372 | 0 |
| Yoked | 23 | 5,833 | 10,249 | 10,244 | 24 | 6,928 | 5,786 |
| Staged | 0 | 0 | 410 | 0 | 64 | 16,372 | 0 |
| Concurrent | 0 | 0 | 8,795 | 5,081 | 44 | 11,913 | 2,439 |

Ready froze leaders between 128 and 896 scenes. Those leaders
had 110–128 reports each. All were perfect on the lower probe
at release and at the end. Their forecasts matched the lower
Staged forecasts on every scene, including after release.
Concurrent never stopped a lower cell early.

Yoked released 23 cells earlier than Ready, 17 at the same
time and 24 later. **Every early release failed** and every other
release succeeded. The 23 incorrect lower cells served 40 distinct
upper receivers. Those 40 account for every incomplete path
and every upper test error. In **8004, lower cell 3**, Yoked
froze an XOR table on the wrong inputs at 512 and missed 252
test answers. Ready waited to 640.

## When upper practice became useful

At each 128-scene checkpoint count complete paths before any
revision. Report the first checkpoint from which at least six
or all eight remained complete. The last two columns give live
upper errors over the last 512 scenes.

| Layout | Ready six | Staged six | Ready eight | Staged eight | Ready late | Staged late |
|---|---:|---:|---:|---:|---:|---:|
| 7401 | 1,024 | 1,408 | 1,280 | 1,792 | 0 | 126 |
| 7402 | 1,152 | 1,536 | 1,408 | 1,536 | 0 | 0 |
| 7901 | 1,408 | 1,536 | 1,664 | 1,664 | 9 | 6 |
| 7902 | 896 | 1,536 | 896 | 1,536 | 0 | 0 |
| 8001 | 896 | 1,408 | 896 | 1,664 | 0 | 8 |
| 8002 | 1,024 | 1,664 | 1,024 | 1,920 | 0 | 199 |
| 8003 | 1,024 | 1,408 | 1,152 | 1,536 | 0 | 0 |
| 8004 | 1,152 | 1,408 | 1,152 | 1,792 | 0 | 71 |

Median time to sustained six fell by 448 scenes on earlier
layouts and 384 on fresh ones. At scene 1,024 Ready had 50
complete paths versus 44 for Concurrent, with half its updates.
On common late scenes Ready corrected 405 Staged forecasts and
spoiled four. On 32,671 common untied votes it missed three
versus 360. All nine Ready errors came from receivers 2 and 4
on 7901, the only losing layout for late errors.

Of 64 upper cells, 51 started while some lower cells were learning
and 30 started before both required lower cells had frozen.
The received pair gave wrong parity 1,918 times in 103,808
upper training scenes counted across receivers. Only **one**
of 80,039 paid checks of an intended pair received a contradictory
report. On **7902, upper receiver 4**, it happened at scene 386.
The receiver led correctly at 512, lost an input in the revision
and recovered by 896. This was the only reversal visible at
checkpoints. The test gives limited evidence about persistent
bad messages under Ready.

## Cost and limits

Totals across eight layouts. One update here means training one
receiver using two pair checks. Total reads include both checks
and one read per frozen lower message. Timings include logging.

| Schedule | Lower updates | Upper updates | Frozen reads | Total reads | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Ready | 27,264 | 103,808 | 103,808 | 365,952 | 8.38 |
| Yoked | 27,264 | 103,808 | 103,808 | 365,952 | 8.40 |
| Staged | 65,536 | 65,536 | 65,536 | 327,680 | 8.47 |
| Concurrent | 65,536 | 65,536 | 0 | 262,144 | 8.23 |

Every schedule performs 3,145,728 sender updates and 896 rankings.
Ready and Yoked perform 213 readiness and 769 protection checks.
The other schedules log 512 readiness and 768 protection checks.
Ready peaks at 48 active pairs and 1,536 sender counters per
layout plus at most eight frozen pair IDs and tables. Concurrent
peaks at 96 active pairs and 3,072 counters. The timing control
requires another layout's Ready log. Tests cost extra.

Retrospectively, through the first sustained six paths Ready used
178,560 pair evaluations versus 220,160 for Staged, saving reads
on seven layouts. It spent 1,024 more on 7901. The learners
could not see this milestone. Running to the common horizon favors
Staged on total reads. Ready also made more live upper mistakes
overall, 12,113 against 9,736, over 38,272 additional predictions.

All [planned gates](../tasks/00071-local-readiness.md) passed in
both groups. Use local release here for earlier acquisition.
The local tasks and feedback remain supplied. A permanent freeze
can fail after a rule changes. Whether downstream mistakes can
identify which frozen cell needs correction remains open.

## Reproduce

CPU, Python 3.12.3, open probes. Plan `368e42f9` preceded source.
Run `make run verify OUT=/tmp/c80-new` here with pinned C79.
The earlier Staged and Concurrent histories reproduced exactly
through their respective endpoints. [58 tests](/home/user/data/research/column/exp_00080/tests-after.log)
passed. Self-review with [separate reconstruction](../dev/check_local_readiness.py)
[verified](/home/user/data/research/column/exp_00080/verify.log)
1,048,576 training pair calls, 273,152 frozen training reads,
524,288 live predictions and 3,670,016 checkpoint predictions.
The [repeat](/home/user/data/research/column/exp_00080/compare.log)
matched all evidence, scores and viewer bytes.
[Offline Chromium](/home/user/data/research/column/exp_00080/browser.log)
verified 448 selections at each of three widths.
[Totals](/home/user/data/research/column/exp_00080/metrics.log) · [Timing details](/home/user/data/research/column/exp_00080/mechanism.log) · [CPU](/home/user/data/research/column/exp_00080/001_local_readiness/resources.json)
