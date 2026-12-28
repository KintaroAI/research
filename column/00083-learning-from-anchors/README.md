# c/00083 · Can one labeled cell teach its neighbors?

**Complete · 2026-12-28** · Source `c/00083` (`53647f36`) · [Plan](../tasks/00074-learning-from-anchors.md) · [Runner](../dev/learning_from_anchors.py) · [Reproduce](Makefile)

**One directly taught cell per learned cycle was enough.** After
resetting all lower cells, Split learned **32/32 new rules** in
each of two placements. Of those, 24 learned entirely from upper
correctness reports. Putting both anchors in one cycle left
half the network idle.

**Direct lower feedback fell 71–76%. Total feedback rose 5–7%.**
Split replaced lower correctness bits with upper ones and took
longer to learn. Use it here when direct lower feedback is the
scarce resource. Direct supervision of all eight cells won on
total reports and live mistakes.

[Trace when each neighbor starts teaching](/home/user/data/research/column/exp_00083/001_learning_from_anchors/comparison.html) · [Scores](/home/user/data/research/column/exp_00083/001_learning_from_anchors/summary.json) · [Histories](/home/user/data/research/column/exp_00083/001_learning_from_anchors/evidence.json)

## What was given

Keep [C80 Ready](../00080-local-readiness/README.md)'s exact
upper pairs, XOR tables and message positions on layouts
8001–8004. Both layers had direct supervision when those readers
were learned. The four starts together cost 13,312 lower and
52,224 upper correctness bits and 183,296 pair evaluations.
That shared cost precedes the comparison.

Give each network one new task, 8301–8304 respectively. Each
lower cell now needs the XOR of a different pair on a new hidden
eight-bit ring among 24 fair inputs. Reset all lower histories,
wiring and readiness. None of the 32 starting lists contained
its intended pair. No sender kept its own previous pair.

Upper readers stay fixed. Each must predict the XOR of two true
lower answers while seeing their forecasts at fixed slots among
16 distractors. If one input is correct, the reader is correct
exactly when the other input is correct. That gives the second
sender a teaching signal from its own guess and one upper bit.

## Who gets direct labels?

**The experimenter used the entire learned graph** to pick
anchors. Each upper pair connects two physical message slots.
These edges form two cycles of four lower cells. Sort the cycles
by their lowest slot and the slots within each cycle. Try two
placements on the same inputs and starts. These are paired runs
on four layouts.

- **Split** labels the first slot in each cycle on placement 1,
  the second in each on placement 2.
- **Together** labels the first two slots of cycle 1, then
  of cycle 2. In aggregate this matches Split's exact anchor
  histories and direct labels on each layout.
- **Early** uses Split's anchors. Start everyone immediately,
  asking an unreliable reader if neither neighbor is ready.
- **Direct** labels all eight cells from scene one. Run once.

Each active lower cell checks two of six pairs. Every 128 of
its own updates, freeze and signal both neighbors if the leader
has at least 32 checks, covers all four patterns and fits an
allowed two-input rule perfectly. Otherwise reconsider its four
inputs using C80's ranking and support rules.

Except in Early, unanchored cells send zero and wait. Starting
the scene after a neighbor freezes, ask a shared reader for one
correctness bit per update. Prefer a ready neighbor and break
ties by reader ID. All forecasts precede feedback. Only requested
upper bits reach learners. A shared report counts once as external
feedback. Frozen cells predict without further teaching. There
is no scheduled handover or access to the new wiring.

## What transferred

Rows cover four layouts and 32 lower rules each. Exact needs
the intended pair and all four votes. Live counts upper errors
over 65,536 predictions, including waiting. Late covers the last
512 scenes. Late and both frozen probes have 16,384 answers
per column.

| Run | Exact | Wrong teaching targets | Live | Late | Lower probe | Upper probe |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 32 | 0 | 5,262 | 0 | 0 | 0 |
| Split 1 | 32 | 0 | 14,110 | 142 | 0 | 0 |
| Split 2 | 32 | 0 | 13,350 | 0 | 0 | 0 |
| Together 1 | 16 | 0 | 22,374 | 4,196 | 4,148 | 4,170 |
| Together 2 | 16 | 0 | 20,670 | 4,156 | 4,060 | 4,078 |
| Early 1 | 31 | 6,452 | 18,088 | 892 | 243 | 486 |
| Early 2 | 32 | 5,492 | 15,790 | 136 | 0 | 0 |

**Split passed all [transfer gates](../tasks/00074-learning-from-anchors.md).**
Both placements followed the donor on all 8,284 disagreements
when exchanging the eight messages between fresh scenes, with
both original and replacement answers right. Replacing only
distractors never changed a forecast. Every readiness declaration
was correct across all methods.

The unanchored cycle in Together never began learning. Its
four zero messages account for every probe error. Coverage
mattered in both placements. The placement decision itself
required global inspection of the learned graph.

### How long did propagation take?

On **8301, Split 1**, L1 froze at 512. L3 and L7 began the
next scene. When L3 froze at 896, L5 could learn through U3.
It finished at 1,408. The slowest Split network finished at
1,792, compared with 768 under Direct.

On **8302, Early 1**, L2 trained immediately through U2 and got
587 wrong teaching targets from L4's mistakes. It ended with
the right XOR votes on inputs 8 and 9. It needed 8 and 22.
Split 1 waited until L4 froze at 1,152 and then recovered the
pair in 640 updates. That delay cost Split its 142 late upper
mistakes.

Waiting reduced wrong teaching targets and updates in both
placements. Early 2 tied on the final probes, so the stricter
claim that waiting improves final accuracy in both placements
**failed**. Early also made 120 fewer live upper errors on
8301 in placement 1. It lost on the other seven comparisons.

## Feedback and compute

| Run | Lower labels | Upper labels | All labels | Updates | Pair reads | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 12,288 | 0 | 12,288 | 12,288 | 143,360 | 0.87 |
| Split 1 | 3,584 | 9,600 | 13,184 | 13,184 | 131,072 | 0.94 |
| Split 2 | 2,944 | 9,984 | 12,928 | 12,928 | 132,608 | 1.00 |
| Together 1 | 3,840 | 3,584 | 7,424 | 7,424 | 102,016 | 0.58 |
| Together 2 | 2,688 | 3,072 | 5,760 | 5,760 | 101,504 | 0.46 |
| Early 1 | 3,584 | 26,112 | 29,696 | 31,616 | 162,688 | 2.13 |
| Early 2 | 2,944 | 21,760 | 24,704 | 27,392 | 158,464 | 2.05 |

Pair reads include two checks per update plus all frozen lower
and upper reads. Waiting saved reads while producing zero
forecasts. Each update also measured 24 inputs. Split peaked
at 24 active pair histories versus 48 for Direct. Split used
71 and 69 rankings and 64 readiness deliveries per placement.
Early shared 1,920 and 2,688 upper reports respectively. CPU
includes logging. Probes cost extra.

The initial upper interface, clean XOR logic and meaning of
the message slots were preserved. These results leave learning
the interface itself with sparse labels open.

## Reproduce

CPU, Python 3.12.3, open probes. Plan `5c5e93ca` and recipe
correction `ea745282` preceded implementation.
Run `make run verify OUT=/tmp/c83-new` with pinned C80.
[72 tests](/home/user/data/research/column/exp_00083/tests-after.log)
passed. Self-review with [separate reconstruction](../dev/check_learning_from_anchors.py)
[verified](/home/user/data/research/column/exp_00083/verify.log)
all starts, anchor histories, 31,872 lower and 74,112 upper
reports, 221,184 training checks and 573,440 probe predictions.
A [repeat](/home/user/data/research/column/exp_00083/compare.log)
matched scores, evidence and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00083/browser.log)
checked 512 views at each of three widths.
[Breakdown](/home/user/data/research/column/exp_00083/metrics.log) · [CPU](/home/user/data/research/column/exp_00083/001_learning_from_anchors/resources.json)
