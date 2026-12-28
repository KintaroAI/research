# c/00103 · Should a tied sender keep learning?

**Complete · 2026-12-28** · Source `c/00103` (`861ef230`) · [Plan](../tasks/00094-wait-for-evidence.md) · [Runner](../dev/wait_for_evidence.py) · [Reproduce](Makefile)

**The advantage over Local at scene 640 failed to repeat.**
On 192 fresh layouts, the two-layer learner solved more
readers in both groups. It made 1,067 fewer test errors in
one group and **109 more** in the other. One slow layout
accounted for the reversal. Both measures favored two layers
at 768 and 896 scenes. At 1,024, both methods made zero
errors in the first group. Local made fewer mistakes during
practice on every fresh layout.

**Waiting cleared [C101](../00101-unique-rule/README.md)'s
only wrong sender.** Thirteen more lessons eliminated all
251 test errors on the old walks. Among 1,536 fresh senders
only one needed an extension. Its forced guess had been right.
Waiting cost 45 extra live errors and left final scores
unchanged. The fresh test of repair is inconclusive.

[Inspect the walks](/home/user/data/research/column/exp_00103/001_wait_for_evidence/comparison.html) · [Scores](/home/user/data/research/column/exp_00103/001_wait_for_evidence/summary.json) · [Histories](/home/user/data/research/column/exp_00103/001_wait_for_evidence/evidence.json)

## What the learners saw

Repeat C101's 48 walks. Add group A, seeds 103001–103096,
and B, 103097–103192. One of 24 raw bits flips at each step.
On a hidden ring of eight positions each neighboring pair
detects a particular two-bit pattern, optionally inverting
its answer. Eight shuffled readers each predict the XOR of
two disjoint detectors two places apart. All start empty.
Guess before receiving one correctness bit per reader and
recover the answer from that bit and the guess. No lower
labels, flip indices, replay or inherited connections.

Each reader counts which raw changes coincide with a change
in its answer. Four distinct positions identify its inputs.
**Local** starts a 16-entry table on that quartet the next
scene. **Direct** waits until every reader is ready. Shared
discovery took 41–623 scenes on fresh layouts, always within
the 768 limit.

**Wait** starts forming pairs at this same shared boundary.
Readers request all six pairs on their quartets. Each chooses
the partition with most requests for its weaker pair, breaking
ties by total requests and then the [C86](../00086-shared-pairs/README.md)
lottery. Share identical pairs. For each sender, its first
subscriber reports one bit each scene saying whether that
reader's answer changed. When a pair changes, the other
pair is fixed. The upper XOR makes the reported change
exactly the change of this sender.

Start with five rules using both inputs, counting complements
as equivalent. Once only one rule explains every change,
choose the sign giving zero at the discovery boundary and
start broadcasting the next scene. Each reader starts a
four-entry vote table once both messages arrive. All methods
guess zero before practice, on missing entries and on ties.
C101's **Unique** forces a choice after 256 lessons by
fewest disagreements and a fixed order. Wait lets only those
still tied continue. An unresolved sender would stay silent.
Every Wait sender finished.

## Fresh test against Local

At each checkpoint freeze all tables. Each group has 768
readers and 393,216 test answers from 512 unseen scenes per
layout. Solving a reader requires the right inputs, practice
on every output entry and a correct function on the full
input domain. Credit an advantage only for **more solved
readers and fewer test errors in each group**. These are
paired comparisons across layouts.

| Scene | A Wait solved | Local | Wait errors | Local | B Wait solved | Local | Wait errors | Local |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 76 | 33 | 132,313 | 71,722 | 112 | 33 | 118,044 | 68,083 |
| 384 | 379 | 226 | 40,662 | 25,008 | 428 | 221 | 34,007 | 24,586 |
| 512 | 595 | 483 | 10,380 | 8,613 | 645 | 505 | 6,792 | 7,666 |
| 640 | 717 | 637 | 1,833 | 2,900 | 728 | 646 | 2,770 | 2,661 |
| 768 | 756 | 725 | 329 | 915 | 754 | 733 | 200 | 802 |
| 896 | 762 | 752 | 125 | 288 | 764 | 760 | 74 | 156 |
| 1,024 | 767 | 766 | 0 | 0 | 767 | 765 | 42 | 95 |

At **640** Wait solved more readers on 49 A layouts and
48 B layouts, fewer on nine in each. It made fewer test
errors on 41 A layouts and 34 B layouts, more on eight and
nine respectively. Pooling hides the failure in B, with
4,603 errors for Wait and 5,561 for Local.

In the viewer choose **103138**. The last reader announced
its inputs at 623. The first output practice began at 656.
At scene 640 all eight still guessed zero, costing **2,066**
test errors against Local's 425. This was the only layout
whose omission reversed B's result. We kept it. In A, two
readers on 103096 were still waiting, costing 633 errors.
The [remaining errors](/home/user/data/research/column/exp_00103/detail.log)
at 640 came from incomplete output tables after practice
began, 1,200 in A and 704 in B.

The leads at **768 and 896** held after dropping any single
layout. At 1,024 Wait tied Local on test errors on all A
layouts and won two in B, tying the rest. Against Direct
the advantage held in each group and after any one omission
at every checkpoint from 384 onward. All fresh 640 and later
scores on solved readers and test errors also held for
Unique. Removing the cap cannot explain these gains.

## The two extended senders

- **10105, sender 5.** After discovery at 146, both 0110
  and 0111 fit through 402. The change at **415** ruled out
  0110. Wait froze 1000 after orienting the surviving rule.
  Readers 3 and 4 started at 416. Their 130 and 121 final
  test errors disappeared, and live errors fell by 148 on
  the layout. Wait solved all 384 readers on reused layouts.
- **103137, sender 0.** The cap at 360 would have chosen
  1011 after orientation. Wait needed 31 more lessons,
  including two pair changes, to confirm it. Readers 0 and
  3 started at 392 instead of 361. At 384 the walk had 525
  test errors against Unique's 63. Both solved all eight
  readers by 1,024.

All other senders kept identical rules and messages. Every
unaffected reader kept its predictions and test scores.
Within both extensions, predictions and correctness histories
matched through the original deadline.

## Final accuracy and timing controls

**Together** and **Barrier** delay every output vote until
the last Wait or Unique sender respectively. Fixed durations
use Unique's tie order after the stated lessons. **Move** and
**Shift** rotate Wait and Unique lesson counts one to seven
steps around the learned sender cycle. Each rotation preserves
both the sender durations and reader starts as multisets.
These retrospective controls receive an external schedule.

Each fresh group made 786,432 live predictions. Rows for
rotations average seven fits on the same data.

| Method | A solved | Test errors | Live errors | B solved | Test errors | Live errors |
|---|---:|---:|---:|---:|---:|---:|
| Wait | 767 | 0 | 108,132 | 767 | 42 | 106,600 |
| Unique | 767 | 0 | 108,132 | 767 | 42 | 106,555 |
| Together | 766 | 0 | 121,440 | 767 | 42 | 118,823 |
| Barrier | 766 | 0 | 121,440 | 767 | 42 | 118,673 |
| Fixed64 | 634 | 19,778 | 134,371 | 640 | 17,675 | 130,188 |
| Fixed128 | 744 | 2,876 | 135,223 | 759 | 1,090 | 133,772 |
| Fixed256 | 762 | 0 | 180,848 | 761 | 112 | 182,029 |
| Move mean | 442.71 | 46,381.71 | 169,841.14 | 416.57 | 50,680.14 | 174,039 |
| Shift mean | 442.71 | 46,381.71 | 169,841.14 | 416.57 | 50,680.14 | 174,015 |
| Direct | 762 | 68 | 88,570 | 759 | 207 | 87,295 |
| Local | 766 | 0 | 55,392 | 765 | 95 | 56,870 |

Wait beat Fixed64, Fixed128 and every rotation on both
measures in both groups. Fixed64 left 321 sender ties and
261 fully visited yet incorrect readers. Every Move used
exactly Wait's teaching and output vote counts. No Move
solved more than 1,023 of 1,536 readers. The evidence
available to each sender mattered even at identical budgets.

**The comparison with Fixed256 failed** on tied errors in A.
Together tied Wait's final errors in both groups. Individual
release saved 25,531 live errors against Together and added
one fully visited reader with an already correct default.

## Coverage and function

All 1,536 fresh Wait senders learned the right pair and
function up to sign. Wait solved **1,534** readers, with
**1,535** correct functions. Local solved **1,531** with
**1,533** correct functions. The only Wait gaps were
unvisited message 10, with zero-based indices below.

- **103060, reader 5** started at 237. All five earlier
  visits preceded that start. Zero was right on all 33 tests
  of the missing entry.
- **103155, reader 2** started at 270. All eleven visits
  to raw quartet 0100 came by scene 94, before discovery
  ended at 259. The correct output was one. Local also
  missed it. Both made 42 test errors here. Local made
  another 22 on 103118 and 31 on 103138.

Replacing all Wait messages with a donor's gave both answers
right on 368,947 of 368,970 differing targets. Flipping
one sender changed 1,572,618 of 1,572,864 subscribed answers
and zero of 4,718,592 off-route answers.

## What waiting cost

Each method received 1,572,864 correctness bits over the
fresh walks. Median time after discovery was 35 lessons per
sender and 53 scenes before a reader had both senders.
Wait made **214,732 live errors** against Local's **112,262**.
Of Wait's total, 163,618 occurred during discovery, 48,043
while waiting for senders and 3,071 during output practice.
Local made 100,009 before its own starts and 12,253 after.

| Method | Raw bit reads | Teaching bits | Sender calls | Output votes | Unused deliveries |
|---|---:|---:|---:|---:|---:|
| Wait | 10,340,160 | 67,488 | 1,178,496 | 1,150,731 | 55,530 |
| Unique | 10,340,160 | 67,457 | 1,178,527 | 1,150,793 | 55,468 |
| Together | 10,340,160 | 67,488 | 1,178,496 | 1,099,656 | 157,680 |
| Fixed64 | 10,340,160 | 98,304 | 1,147,680 | 1,147,680 | 0 |
| Fixed128 | 10,340,160 | 196,608 | 1,049,376 | 1,049,376 | 0 |
| Fixed256 | 10,340,160 | 393,216 | 852,768 | 852,768 | 0 |
| Direct | 12,829,056 | 0 | 0 | 1,245,984 | 0 |
| Local | 10,312,676 | 0 | 0 | 1,371,803 | 0 |

Wait checked for release after each teaching bit, compared
28,110 rules on 5,622 changes and delivered 2,356,992
message bits. Each layout used 192 discovery counters,
eight ready and eight go bits, 48 pair requests and replies,
24 pair counters, 40 rule counters and 16 release bits.
A rotation adds 80 schedule bits for Move or 64 for Shift.
Local skips shared synchronization. Frozen two-layer and
direct networks respectively use 64 and 128 binary entries,
16 and eight calls per scene and 32 input indices each.
Training with logging and serving the fresh tests took
3.86 and 0.68 CPU seconds for Wait, 3.28 and 0.38 for Local.
These short timings depend on implementation.

The result assumes isolated flips, clean feedback, four
relevant inputs per reader, favorable sharing and the upper
XOR relation. **Next test, untried.** Let each reader use a
temporary Local table as soon as it finds four inputs, then
retire it when its learned messages are ready. Measure
whether this protects against late starts at 640 and reduces
live errors, charging for temporary storage and updates.

## Reproduce

CPU, Python 3.12.3. Plan `e1f4de15` preceded code. From this
directory run `make run verify OUT=/tmp/c103-new` with the
pinned C101 archive. [Thirty-nine tests](/home/user/data/research/column/exp_00103/tests-after.log)
passed before and after. Every C101 score and history matched
on reused layouts. [Separate reconstruction](../dev/check_wait_for_evidence.py)
checked [all 5,520 fits](/home/user/data/research/column/exp_00103/verify.log),
including first conflicting transitions, votes, costs,
decisions and substitutions. Each layout's 512 recipients
and 512 donors were disjoint from each other and practice.
Across independently trained layouts, 3,317 distinct test
or donor scenes also appeared in practice and 1,828 on
another test or donor list. No learned state crossed layouts.

A [repeat](/home/user/data/research/column/exp_00103/compare.log)
matched summary, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00103/browser.log)
checked 231 aggregate rows, 44,160 reader views and 222,720
output entries at each of three widths.
[Metrics](/home/user/data/research/column/exp_00103/metrics.log) · [CPU](/home/user/data/research/column/exp_00103/001_wait_for_evidence/resources.json) · [Source hashes](/home/user/data/research/column/exp_00103/source.sha256) · [Result hashes](/home/user/data/research/column/exp_00103/results.sha256)
