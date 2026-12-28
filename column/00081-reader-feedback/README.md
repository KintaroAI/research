# c/00081 · Can two readers teach a changed lower cell?

**Under review · 2026-12-28** · Source `c57e402d` · Viewer `4438c1bb` · [Plan](../tasks/00072-reader-feedback.md) · [Runner](../dev/reader_feedback.py) · [Reproduce](Makefile)

**Yes, for one changed sender and two reliable XOR readers.**
The lower cell found its new input pair and learned all four
votes in **80/80** runs. It matched direct lower feedback through
every update. Neither a one-scene delay in the inferred teaching
target nor leaving all cells frozen recovered any rule.

**Two errors can defeat the signal.** In a four-cell cycle,
opposite faults make every reader fail and implicate all four
senders. Changing all four leaves every reader correct.

[Try the errors and inspect each recovery](/home/user/data/research/column/exp_00081/003_reader_feedback/comparison.html) · [Scores](/home/user/data/research/column/exp_00081/003_reader_feedback/summary.json) · [Inputs and histories](/home/user/data/research/column/exp_00081/003_reader_feedback/evidence.json)

## How a reader reports an error

Start with [C80 Ready](../00080-local-readiness/README.md).
Eight lower cells predict XORs of adjacent bits on a ring hidden
among 24 independent fair inputs. Their predictions occupy eight
slots mixed with 16 fair distractors. Each upper cell learned
to combine two predictions to forecast the XOR of the two
corresponding true answers. Both layers had direct supervision
during this initial learning. All 16 leaders were exact on each
of eight archived and two fresh layouts.

Keep every upper cell fixed. After the whole stack predicts,
send each upper correctness bit back along the two input
connections that leader actually uses. Each lower cell marks
its own prediction wrong **only when both readers fail**.

This works here by construction. A correct XOR reader fails when
exactly one of its inputs is wrong. One mistaken sender therefore
causes both its readers to fail. Every other sender shares at
most one of those readers. This argument still holds when the
changed sender is guessing while relearning. Its prediction and
the two reports together give the exact binary target.

## Learning from the inferred answer

For each layout start from the same learned network eight times,
changing a different lower cell each time. After 1–128 unannounced
scenes replace a random argument of that XOR by an input outside
the ring. Keep its message slot. Update the two upper targets to
use the new truth. Run a ninth episode with no change. Each uses
1,280 live and 512 new test scenes. Exclude earlier raw vectors
within each layout. The eight changes share an initial network.

- **Readers** wakes on the first joint failure. Next scene,
  restart from the cell's original four random senders and
  empty counts. Use only the current two reports and its own
  guess for feedback. No switch cue or lower label.
- **Direct** wakes the same way and gets direct lower
  correctness on each active update. **Lag** also wakes then,
  but teaches the previous scene's inferred answer to the
  current input. It uses the wake scene's answer first.
- All three train for 1,024 updates and freeze again. Check two
  of six pairs per update. Rank all 24 senders every 128 updates
  through 896, protecting consistent leaders from the second
  revision as in C80. **Frozen** keeps all initial forecasts.

The [planned criteria](../tasks/00072-reader-feedback.md)
passed separately on both groups. Counts below cover just the
two affected upper outputs. Each wrong lower forecast costs two
upper errors. Late covers the last 256 scenes. Exact requires
the changed pair and all four XOR entries.

| Layouts | Method | Exact | Live errors | Late errors | Test errors |
|---|---|---:|---:|---:|---:|
| Archived | Readers | 64 | 15,946 | 0 | 0 |
| Archived | Direct | 64 | 15,946 | 0 | 0 |
| Archived | Lag | 0 | 78,084 | 16,442 | 32,396 |
| Archived | Frozen | 0 | 78,394 | 16,302 | 32,878 |
| Fresh | Readers | 16 | 3,728 | 0 | 0 |
| Fresh | Direct | 16 | 3,728 | 0 | 0 |
| Fresh | Lag | 0 | 19,580 | 4,132 | 8,198 |
| Fresh | Frozen | 0 | 19,338 | 4,014 | 8,126 |

Archived layouts 7401, 7402, 7901, 7902 and 8001–8004 give
155,406 live answers after the change, 32,768 late and 65,536
test. Fresh 8101 and 8102 give 39,104, 8,192 and 16,384.
Readers made **19,674 errors in 194,510 live answers**. Compared
with Frozen it corrected 87,798 answers and spoiled 9,740.
Compared with Lag it corrected 86,352 and spoiled 8,362.
It won every changed episode against both controls overall.

## Fast detection, slower recovery

Readers identified every one of its 9,837 wrong lower guesses
and flagged no correct ones. All learning methods woke the same
cell on the same scene. The first changed scene revealed 46/80
substitutions. The longest delay was ten silent scenes before a
mistake. No pre-change, unrelated or stationary mistakes occurred.
No other cell woke.

Only two restarts already had the correct pair among their six.
After 128 updates two leaders were exact, after 256 there were
36 and after 640 all 80. Median time to sustained recovery at
checkpoints was 384 updates. Live lower votes tied 2,269 times
after changes for Readers and 6,777 for Lag. A tie predicts zero.

- **7401, L2** learned S5 and S7 by update 128, then lost S5
  at the first ranking. It made 142 lower mistakes in the next
  256 updates. It led correctly again at 512. This was the only
  reversal seen at checkpoints.
- **7402, L4** woke one scene after the switch. Its new pair
  first entered at 512 and led correctly at 640. It cost 534
  upper errors, the most under Readers, versus 1,342 frozen.

[Paired scores and timing](/home/user/data/research/column/exp_00081/metrics.log) · [Wake and revision details](/home/user/data/research/column/exp_00081/mechanism.log)

## When correct outputs hide bad messages

Each layout has two cycles of four senders. For one cycle at a
time flip each subset of messages and then flip all flagged
senders once. This diagnostic uses frozen predictions. It gives
the same result for all 256 possible message vectors on each
layout. Of the 16 subsets, **five** give the exact error set and
**ten** leave all upper outputs correct after that repair.

| Wrong senders | Subsets | Marked senders | Upper outputs after repair |
|---|---:|---|---|
| None | 1 | None | Correct |
| One | 4 | That sender | Correct |
| Two adjacent | 4 | None | Wrong |
| Two opposite | 2 | All four | Wrong |
| Three | 4 | The only correct sender | Correct |
| Four | 1 | None | Correct |

Three faults and a single fault on the remaining sender give
the same reports. Flipping that sender in the three-fault case
makes all four messages wrong and restores the upper answers.
These reports alone cannot distinguish the two explanations.
The test supports local correction for an isolated change.
It leaves noisy readers and simultaneous relearning open.

## Cost and checks

Each changed episode used 2,048 training and 19,456 frozen
pair evaluations versus 20,480 total for Frozen. Each method
received 10,240 upper reports. Returning each over two learned
connections took 20,480 deliveries. Direct needed 1,024 additional lower
reports. The active cell used six histories, 192 sender counters,
24,576 sender observations and seven rankings. All other
forecasts used frozen tables. Rewiring allocated 2,396 histories
including initial ones across 80 changes for Readers and Direct
each, versus 2,889 for Lag. Including stationary episodes,
Readers took 7.20 CPU seconds, Direct 7.18, Lag 7.74 and Frozen
1.57 with logging. Probe scoring was separate. The ten shared
C80 starts cost 327,680 training and 130,048 frozen reads.

CPU, Python 3.12.3, open probes. Plan `511d831d` preceded
implementation. Run `make run verify OUT=/tmp/c81-new` here with
the pinned C80 archive. [63 tests](/home/user/data/research/column/exp_00081/tests-after.log)
passed. Self-review with [separate reconstruction](../dev/check_reader_feedback.py)
[verified](/home/user/data/research/column/exp_00081/verify-final.log)
all ten starts, 491,520 training pair evaluations, 7,127,040
frozen reads, 3,686,400 inferred flags, 2,949,120 probe
predictions and 81,920 diagnostic cases. A [viewer fix](/home/user/data/research/column/exp_00081/rebuild.log)
gave the cycle diagram a visible width and preserved the original
scores and histories. A [full repeat](/home/user/data/research/column/exp_00081/compare-final.log)
matched those and the updated viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00081/browser.log)
checked 360 views and 320 masks at each of three widths.
[CPU records](/home/user/data/research/column/exp_00081/003_reader_feedback/resources.json)
