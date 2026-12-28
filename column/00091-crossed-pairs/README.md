# c/00091 · Can old readers compute the missing pair messages?

**Complete · 2026-12-28** · Source `c/00091` (`faa01184`) · [Plan](../tasks/00082-crossed-pairs.md) · [Runner](../dev/crossed_pairs.py) · [Reproduce](Makefile)

**Yes, when the old networks grouped the inputs differently.**
Reusing two frozen readers with crossed inputs supplied the
missing pair of messages on all 35 eligible readers. After
eight correctness reports, error on tasks needing those pairs
fell from **36.59% to 10.42%**. Spending the same training
calls on the old connections stayed at 36.59%.

Across all 48 readers, including 13 where this construction
was unavailable, error fell from **17.76% to 11.40%**. The
remaining obstacle was often choosing the new route. On
**583,240** practice subsets an original route tied it with
zero conflicts and kept priority even though the new route
was right on every input.

[Trace the new messages](/home/user/data/research/column/exp_00091/001_crossed_pairs/comparison.html) · [Scores](/home/user/data/research/column/exp_00091/001_crossed_pairs/summary.json) · [Evidence](/home/user/data/research/column/exp_00091/001_crossed_pairs/evidence.json)

## A third grouping from the same bits

[C86](../00086-shared-pairs/README.md) learned two ways to
compute parity over the same four raw inputs. Each sender
learned XOR or its complement. Each upper reader learned
to combine two messages with another signed XOR.

Suppose the Demand network pairs **ab** and **cd** and the
Shuffled network pairs **ac** and **bd**. Take a as the
smallest public address. The other addresses follow from
the old pair lists. Call the frozen Demand upper table on
**ab** and **bd**. The repeated b cancels, leaving **ad** up
to sign. Call the frozen Shuffled upper table on **ab** and
**ac**. The repeated a cancels, leaving **bc** up to sign.

All 70 new messages passed all 16 inputs, with 39 reversed
signs. No raw values reached the new connections. We supplied
this wiring rule using knowledge of parity. The system had
learned the components and addresses, and had to learn to
use the resulting signed messages.

When both networks use the same pairs, their messages encode
just four distinct states. A different partition requires
different answers within a state. Recombining those same
messages cannot recover that information.

## Learning from the first report

Repeat [C88](../00088-transfer-pairs/README.md). Each reader
faces all three pairings of its four inputs. Apply each of
eight nonlinear Boolean rules to the two unsigned pair
parities. Each rule gives one rare entry among four. Start
fresh on every subset of four, eight or twelve of the 16
input patterns. Show each once in increasing binary order.
Test on all remaining patterns. The 1,152 tasks reuse 24
functions across 48 starts.

- **Select** trains two new four-entry readouts on the old
  message pairs. This reproduced C88 on every task and budget.
- **Cross** trains an additional four-entry readout on the
  two newly composed messages from the first observation.
- **Original** pays for the same calls as Cross, giving
  the two old readers their own inputs. Its extra table
  receives two copies of the same old parity output.
- **Direct** is C88's 16-entry raw lookup on the same subsets.

Where the old pairs coincide Cross and Original use Select.
Choose the table with the fewest conflicts before every
forecast and once more before freezing. Sum the smaller count
of zeros and ones per entry. Prefer Demand on ties, then
Shuffled, then the extra table. Each method receives a single
correctness bit after forecasting. Use the recovered answer
to update all available tables. Missing and tied votes fall
back to the observed overall majority, then to zero. No rule,
route hint, held feedback or replay.

## Eight reports

Each task has 12,870 practice subsets. Errors count all
eight unseen answers per subset. The last column requires
Cross to get every one of the 16 patterns right.

| Task group | Tasks | Select | Original | Cross | Direct | Cross perfect |
|---|---:|---:|---:|---:|---:|---:|
| Demand fits | 280 | 2.33% | 2.33% | 2.33% | 26.92% | 95.35% |
| Shuffled fits | 280 | 7.27% | 7.27% | 7.27% | 26.92% | 85.47% |
| Missing partition | 280 | 36.59% | 36.59% | 10.42% | 26.92% | 79.16% |
| All eligible | 840 | 15.40% | 15.40% | 6.67% | 26.92% | 86.66% |
| Same routes, both fit | 104 | 2.33% | 2.33% | 2.33% | 26.92% | 95.35% |
| Same routes, neither fits | 208 | 35.02% | 35.02% | 35.02% | 26.92% | 0.00% |
| All | 1,152 | 17.76% | 17.76% | 11.40% | 26.92% | 71.80% |

Cross saved **7,544,320** errors in 118,609,920 held answers
and improved on each layout. All savings came from the
missing partition. On those tasks neither Select nor Original
ever solved all 16 patterns. Original never chose its extra
table. A parity-only input merges entries of either original
pair of messages. Merging cannot reduce the count of conflicts.

## Availability and use

On the missing partition the third table always fit practice.
It won when both old routes had conflicts, on 2,871,960 of
3,603,600 subsets. Hold every learned table fixed and change
which messages supply the prediction.

| Intervention on those choices | Changed forecasts | Errors in 22,975,680 held answers |
|---|---:|---:|
| Keep Cross | 0 | 77,280 |
| Remove the third route | 7,665,280 | 7,621,600 |
| Flip its first message | 11,506,880 | 11,506,880 |
| Flip its second message | 11,506,880 | 11,506,880 |

Choosing the third route helped 2,860,480 subsets and hurt
11,200. All harmful choices lacked at least one pattern at
the new readout. Zero conflicts alone did not certify coverage.

On the other **731,640** subsets a zero-conflict old route
kept priority. Only one old route fit in 454,720 cases and
both did in 276,920. Keeping them gave 2,927,680 errors.
Forcing the third route on those same subsets gave 594,720.
It was already perfect on 583,240 of them. Forcing it across
all missing tasks gave **2.33%** error. This diagnostic uses
knowledge of which tasks need the third partition.
[Check the ties](/home/user/data/research/column/exp_00091/detail.log).

Try **8602, R1, eight reports, rule 0001, third chosen** in
the viewer. The target needs positions 2 with 10 and 16
with 18. On raw **1001** the four old senders all report one.
The borrowed tables give two zeros. Both signs are reversed
relative to the target inputs. The new readout learned to
answer one on 00. Select misses that row and 1010.
Switch to **Third tied**. All three tables have no conflicts
but miss all four rare answers in that example.

## Cost and limits

| Reports | Select overall | Cross overall | Select on missing | Cross on missing | New route chosen on missing |
|---|---:|---:|---:|---:|---:|
| 4 | 26.64% | 25.59% | 36.08% | 31.76% | 89,600 |
| 8 | 17.76% | 11.40% | 36.59% | 10.42% | 2,871,960 |
| 12 | 18.57% | 7.62% | 45.38% | 0.33% | 507,920 |

After eight reports, errors during practice were 29.10% for
Cross and 30.70% for both controls in the fixed order. Rare
held errors were 27.07% versus 43.07%.

On eligible training rows Cross and Original use nine table
calls against six for Select. The extra work is two frozen
upper calls and a third readout. Six added connections carry
four input bits and two output bits, bringing deliveries
from four to ten. Trainable entries increase from eight to
twelve, with one vote total and conflict count per readout.
The old networks and lower tables remain unchanged.

On the eight-report comparison this costs 971,118,720
training lookups against 711,659,520 for Select. Serving
one old route takes three lookups. Serving the new route
takes six, reusing one of three sender outputs twice.
Held tests require 424,756,800 ordinary lookups for Cross
against 355,829,760 for Select. These are logical counts.
The CPU implementation caches all frozen responses and
batches subsets, including diagnostic forecasts. Across
budgets and the three rerun arms, learning and freezing took
48.25 CPU seconds and scoring took 2.46.
[CPU](/home/user/data/research/column/exp_00091/001_crossed_pairs/resources.json) · [Metrics](/home/user/data/research/column/exp_00091/metrics.log).

Old-task access was supplied. All 768 old answers per network
stayed correct. Whether a later start can save calls without
losing early evidence remains open. The nonzero cost of a
second old network also remains.

## Reproduce

CPU, Python 3.12.3, NumPy 2.4.2. Plan `0bf98811` preceded code.
Run `make run verify OUT=/tmp/c91-new` with pinned C86 and C88.
[Fourteen tests](/home/user/data/research/column/exp_00091/tests-after.log)
passed before and after. Self-review used [separate reconstruction](../dev/check_crossed_pairs.py)
to [verify](/home/user/data/research/column/exp_00091/verify.log)
all starts, signs, choices, reports, forecasts and interventions
over 19,019,520 episodes. A
[repeat](/home/user/data/research/column/exp_00091/compare.log)
matched evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00091/browser.log)
verified 24 aggregate views and 5,976 examples at three widths.
