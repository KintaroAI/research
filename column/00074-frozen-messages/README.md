# c/00074 · Can learned answers become inputs to another layer?

**Complete · 2026-12-28** · Source `c/00074` (`1116bc8e`) · [Plan](../tasks/00065-frozen-messages.md) · [Runner](../dev/frozen_messages.py) · [Reproduce](Makefile)

**Yes, with separate supervision at each layer.** The upper cells
learned to pick the two useful forecasts among 24 inputs. They
solved all 16 four-bit parity rules on two layouts and made **zero
mistakes in 8,192 fresh predictions**. Independently resampling the
lower forecasts gave 4,024 errors. Giving the same upper learners
the original 24 bits gave 4,143.

When the donor and recipient needed different answers, swapping
the eight lower messages redirected **4,048 of 4,048** predictions
to the donor's answer. Swapping only the 16 distractors changed none.

We supplied the two learning stages and trained each upper receiver
on the combination we tested. Training on both layouts covered all 128
valid eight-bit message vectors. Whether these cells can
discover a decomposition or handle new combinations remains open.

[Try the swap](/home/user/data/research/column/exp_00074/001_messages/comparison.html) · [Scores](/home/user/data/research/column/exp_00074/001_messages/summary.json) · [Training and frozen evidence](/home/user/data/research/column/exp_00074/001_messages/evidence.json) · [Costs](/home/user/data/research/column/exp_00074/001_messages/resources.json)

## Follow one answer

In the viewer choose **7401, receiver 1, Learned, scene 4**.
Receiver 1 needs to know whether an odd number of four raw bits
are on. The lower cells split that into two smaller questions.

| Source | Raw bits 6 and 13 → slot 24 | Raw bits 5 and 9 → slot 3 | Upper answer |
|---|---|---|---|
| Recipient | 1, 0 → 1 | 0, 1 → 1 | 0 |
| Donor | 0, 1 → 1 | 1, 1 → 0 | 1 |

Select **Swap messages**. Slot 3 changes and slot 24 stays high.
With only those two inputs the upper receiver now answers 1.
The 16 distractors stay fixed.

## What each cell learned

The lower task repeats [C72](../00072-six-from-start/README.md)'s
stationary setting on fresh seeds **7401 and 7402**. Hide a ring of
eight positions among 24 independent fair bits. Each of eight
receivers predicts whether one adjacent pair differs. After 1,024
scenes freeze the final leaders, including their actual pair IDs
and four votes. Keep all eight, even if a learner fails.

Give the upper layer another 1,024 scenes. Upper receiver *j*
predicts the XOR of the **correct** lower answers *j* and *j+2*
around the ring. Those answers involve four distinct raw bits.
Each lower answer matters to two upper receivers. Place the eight
messages at randomly permuted positions among 16 new fair bits.
Keep the positions fixed per layout. The upper learners see stable
slots without any indication of which carry messages. They see no
lower scores or lower feedback.

| Upper run | Inputs during both practice and test |
|---|---|
| Learned | The frozen lower predictions on this scene and 16 distractors |
| Oracle | The true lower answers and the same distractors |
| Resampled | The frozen predictions on another raw scene and the same distractors |
| Raw | The original 24 raw bits, including all four needed inputs |

Within a layout all four runs start with the same random four
positions per upper receiver. Each layer uses [Six](../dev/six_start.py). A receiver
predicts from the leader among six pair histories before getting
one correctness bit. Its own guess and that bit determine the
correct answer. The leader and the least checked challenger update
their votes. Missing or tied votes predict zero. We score every
answer including guesses from demoted leaders.

Every 128 scenes through 896 the receiver ranks all 24 senders by
association with the recovered answer within high and low activity
groups. The groups depend on the other 23 bits. It keeps four
positions, reserving the leader's pair from the second revision
onward when all four patterns have consistent support. Surviving
pairs retain votes and new ones start empty.

**Possible shortcuts.** The eight true messages have even parity
because each raw ring bit contributes twice. Resampled replaces
the entire vector together to preserve that dependence. We checked
all 256 ring patterns. For each target, every other pair of message
positions can have either answer for each input pattern. The same
holds for every raw pair. The distractors are independent. No
single two-input readout on Raw can express this rule.

## Acquisition and failures

Both layouts passed all [planned limits](../tasks/00065-frozen-messages.md).
All 16 lower leaders learned the intended adjacent pair and exact
XOR table 0110. Each made zero errors on the 512 recipient scenes
before and after upper training. As a result, Learned and Oracle
produced identical upper inputs, live histories, revisions and tests.
These are two runs with the same evidence once the bottom is exact.

Each row counts 8,192 live predictions, the last 4,096 of those
and 4,096 frozen recipient predictions. The last two columns cover
all live predictions. The flag covers any tied or unseen
vote and any prediction by a demoted leader.

| Seed | Layer or run | Live errors | Late errors | Test errors | Tied or unseen | Flagged |
|---|---|---:|---:|---:|---:|---:|
| 7401 | Bottom | 1,393 | 5 | 0 | 302 | 2,278 |
| 7401 | Learned | 1,282 | 126 | 0 | 272 | 2,159 |
| 7401 | Oracle | 1,282 | 126 | 0 | 272 | 2,159 |
| 7401 | Resampled | 4,147 | 2,053 | 2,033 | 660 | 7,022 |
| 7401 | Raw | 4,035 | 1,992 | 2,042 | 641 | 7,012 |
| 7402 | Bottom | 1,133 | 5 | 0 | 268 | 1,950 |
| 7402 | Learned | 1,058 | 0 | 0 | 244 | 1,751 |
| 7402 | Oracle | 1,058 | 0 | 0 | 244 | 1,751 |
| 7402 | Resampled | 4,108 | 2,008 | 1,991 | 679 | 7,071 |
| 7402 | Raw | 4,006 | 1,997 | 2,101 | 609 | 7,071 |

Raw and Resampled stayed within five percentage points of chance late
and on the frozen test. All their final leaders were demoted.
Learned and Oracle cleared 80% correct late and 85% on test.
The following comparison pairs the same live scenes over the last
512. Saved counts mistakes by the control alone and lost counts
mistakes by Learned alone. Strict keeps only predictions where both
leaders cast untied votes. The margin exceeded the required 20
points on each comparison even on that common subset.

| Seed | Control | Saved | Lost | Strict count | Learned errors there | Control errors there |
|---|---|---:|---:|---:|---:|---:|
| 7401 | Resampled | 1,979 | 52 | 3,799 | 103 | 1,908 |
| 7401 | Raw | 1,926 | 60 | 3,812 | 106 | 1,848 |
| 7402 | Resampled | 2,008 | 0 | 3,834 | 0 | 1,878 |
| 7402 | Raw | 1,997 | 0 | 3,855 | 0 | 1,886 |

### Waiting for the right two positions

None of the 16 initial lists included both intended messages.
[Tracing the histories](/home/user/data/research/column/exp_00074/inspect.log)
placed **2,268 of 2,340 live mistakes** before the first revision
that admitted both. The receivers missed 2,268/4,608 predictions
while waiting and 72/11,776 once admitted. Each learned the exact
rule within 4–28 more scenes and kept it. The last column counts
test disagreements, all of which switched successfully.

| Seed | Receiver | Upper slots | Admitted after | Errors before | Errors after | Disagreements |
|---|---:|---|---:|---:|---:|---:|
| 7401 | 1 | 3, 24 | 256 | 123 | 7 | 252 |
| 7401 | 2 | 17, 19 | 256 | 143 | 3 | 253 |
| 7401 | 3 | 3, 14 | 640 | 315 | 2 | 248 |
| 7401 | 4 | 8, 19 | 128 | 65 | 2 | 261 |
| 7401 | 5 | 14, 15 | 640 | 301 | 4 | 267 |
| 7401 | 6 | 8, 11 | 256 | 122 | 6 | 250 |
| 7401 | 7 | 15, 24 | 128 | 59 | 8 | 249 |
| 7401 | 8 | 11, 17 | 256 | 118 | 4 | 242 |
| 7402 | 1 | 23, 24 | 128 | 63 | 7 | 254 |
| 7402 | 2 | 2, 4 | 384 | 189 | 2 | 259 |
| 7402 | 3 | 1, 24 | 256 | 133 | 6 | 248 |
| 7402 | 4 | 4, 10 | 128 | 70 | 3 | 271 |
| 7402 | 5 | 1, 19 | 384 | 194 | 2 | 247 |
| 7402 | 6 | 10, 13 | 128 | 63 | 6 | 254 |
| 7402 | 7 | 19, 23 | 256 | 122 | 7 | 247 |
| 7402 | 8 | 2, 13 | 384 | 188 | 3 | 246 |

All 126 late mistakes came from receivers 3 and 5 on 7401.
They both had slot 14 by scene 128. At 512 each ranked its missing
partner seventh. [At 640 both partners ranked second](/home/user/data/research/column/exp_00074/slots.log).
Receiver 3 finished learning by 644 and receiver 5 by 652.
No upper or lower exact solution was subsequently lost.

## Swapping the messages

Following [C33](../00033-frozen-tiles/README.md), keep both layers
frozen and pair each recipient with an independent donor. Replace
all eight messages while keeping the 16 recipient distractors.
For Raw replace its eight ring bits. In a separate check exchange
only the 16 distractors. No swap gives feedback.

There were 2,022 target disagreements on 7401 and 2,026 on 7402,
above the required 1,800 per layout. Original and donor count correct
answers before and after the message swap on those disagreements.
The **Both** column counts trials with two correct answers.
**Same flips** counts prediction changes when targets agreed. The final two columns
cover all 4,096 trials on each seed. Oracle matched Learned throughout.

| Seed | Method | Original | Donor | Both | Same flips | Donor correct, all | Distractor flips |
|---|---|---:|---:|---:|---:|---:|---:|
| 7401 | Learned | 2,022 | 2,022 | 2,022 | 0 | 4,096 | 0 |
| 7401 | Resampled | 1,012 | 1,008 | 150 | 317 | 2,056 | 1,486 |
| 7401 | Raw | 1,029 | 993 | 0 | 0 | 2,018 | 1,732 |
| 7402 | Learned | 2,026 | 2,026 | 2,026 | 0 | 4,096 | 0 |
| 7402 | Resampled | 1,031 | 1,010 | 194 | 381 | 2,065 | 504 |
| 7402 | Raw | 992 | 1,016 | 191 | 398 | 2,083 | 967 |

Every complete path followed the donor and left agreements intact.
The controls sometimes got the donor answer right by chance. On
7401 none of Raw's final leaders read any of the eight ring bits,
so replacing the ring never changed the answer.

## What the comparison costs

Per layout each upper run spends **16,384 pair checks**, 172,032
sender count updates, 56 rankings and 48 checks for supported
leaders. Each stores six pair histories and 192 sender counters
per receiver until it discards those counters at 896. Each gets
8,192 correctness bits. The shared lower layer gets one full
training budget of its own. It then exports just eight frozen pair IDs and vote tables.

To supply the 1,024 upper practice scenes, Learned performs another
8,192 frozen pair reads, shared among the upper receivers. Including
lower training this gives **40,960 pair evaluations** versus 16,384
for Raw. Resampled uses the same trained bottom and pays the same
reads as Learned on independent inputs. Oracle needs privileged
answers. The comparison holds upper training cost fixed.

A frozen prediction for all eight receivers uses eight upper reads
plus eight lower reads for Learned or Resampled. Per layout we
compute both methods' 512 recipient and 512 donor vectors once
each after training. Each upper run needs 12,288 reads for the
original, message swap and distractor swap, plus a second 4,096
original reads for error diagnostics. The isolated lower checks
add 4,096 reads before training and 4,096 after.

## Scope and reproduction

[Review of repeated inputs](/home/user/data/research/column/exp_00074/inspect.log)
found 5,120 distinct raw scenes per seed including the independent
resamples. Every complete 24-bit recipient and donor input was new
relative to practice. Yet every one of the 128 possible lower message vectors
occurred during upper training on each layout. The receivers had
clean feedback and practiced the tested combinations. These two
layouts establish a working interface under those conditions.

**Proposed next test** · Hold out half the message vectors. Train
with even parity across lower messages 1, 2, 5 and 6 and test with
odd parity there. Each intended pair spans the two groups. Check
for alternate two-input solutions before training. This would test
familiar local rules in new joint contexts.

CPU only, Python 3.12.3. Plan `e27f94b0` preceded source `1116bc8e`.
Run these commands here with fresh output paths.

```sh
make run verify OUT=/tmp/c74-first
make run verify OUT=/tmp/c74-repeat
make compare OUT=/tmp/c74-first REPEAT=/tmp/c74-repeat
```

[49 tests](/home/user/data/research/column/exp_00074/tests-after.log)
passed. Self-review with a [separate implementation](../dev/check_frozen_messages.py)
rebuilt all inputs, signed votes, ten Boolean rule losses, selection
decisions and direct four-bit targets. It checked 163,840 pair
calls, 81,920 live outputs, 98,304 upper test outputs and all gates
on [the first run](/home/user/data/research/column/exp_00074/verify.log)
and [the repeat](/home/user/data/research/column/exp_00074/repeat.log).
[Evidence, scores and viewer matched byte for byte](/home/user/data/research/column/exp_00074/compare.log).
Only CPU timings differed in the resource logs.
[Offline browser checks](/home/user/data/research/column/exp_00074/browser.log)
covered all frozen upper outputs and 1,536 views at each of three
widths. The closed exam stayed sealed.
