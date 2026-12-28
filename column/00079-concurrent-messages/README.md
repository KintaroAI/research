# c/00079 · Can both layers learn from the first scene?

**Complete · 2026-12-28** · Source `c/00079` (`19f0cf9c`) · [Plan](../tasks/00070-concurrent-messages.md) · [Runner](../dev/concurrent_messages.py) · [Reproduce](Makefile)

**Yes, with enough updates.** Both layers learned continuously
without a supplied transition and solved all 32 paths by scene
2,048. They made no mistakes on 16,384 frozen predictions.
Swapping the messages redirected all 8,142 answers where the
donor and recipient needed different results.

**Staging used half the updates for the same final score.**
At matched updates Concurrent solved 19 paths and made 3,329
test errors. Every incomplete path was missing an input to the
upper cell. All lower cells had already learned their rules.

[Inspect a path over time](/home/user/data/research/column/exp_00079/001_concurrent_messages/comparison.html) · [Scores](/home/user/data/research/column/exp_00079/001_concurrent_messages/summary.json) · [Histories](/home/user/data/research/column/exp_00079/001_concurrent_messages/evidence.json)

## What each layer sees

Repeat [C74](../00074-frozen-messages/README.md) on 7401 and
7402 and add 7901 and 7902. In each layout hide eight positions
among 24 independent fair bits. The eight lower receivers each
predict the XOR of two adjacent positions around that ring.
Place their eight predictions among 16 new fair distractors in
fixed random slots. Upper receiver *j* needs the parity of four
distinct raw bits. Its target is the XOR of the true lower
answers *j* and *j+2*, regardless of any mistakes below.

- **Staged** trains the lower layer for 1,024 scenes, freezes
  its leaders and trains the upper layer for 1,024 more.
- **Concurrent** trains both from scene one. All lower predictions
  go to the upper layer before either layer gets feedback. No
  scores, hidden roles or lower corrections travel with them.
- **Oracle** trains a separate upper layer on the true messages
  from the start. It needs privileged information.

Each learner gets one local correctness bit per prediction.
[Six](../dev/six_start.py) updates the leader and one challenger.
Tied votes predict zero. Every 128 updates until the last block
each receiver ranks 24 inputs by association with the answer
within activity groups. It keeps four slots and six pair histories.
From the second revision, a consistent leader with every pattern
observed can reserve its inputs. Only surviving pairs keep votes.
All methods start with the same upper slots within each layout.

## Two comparisons

Each live column covers the last 512 upper practice scenes up to
its checkpoint. Each test uses the same 512 fresh scenes without
feedback, with both learned layers frozen before any revision due
at that checkpoint. Each column counts 16,384 predictions across
the four layouts. Exact paths require the correct pair and XOR
table in both lower cells and the upper cell. Oracle requires
just the upper solution.

| Method | Scenes | Pair updates per layout | Live errors | Test errors | Exact | Successful swaps | Distractor flips |
|---|---:|---:|---:|---:|---:|---:|---:|
| Staged | 2,048 | 32,768 | 132 | 0 | 32 | 8,142 | 0 |
| Concurrent | 1,024 | 32,768 | 4,612 | 3,329 | 19 | 5,332 | 1,810 |
| Concurrent | 2,048 | 65,536 | 144 | 0 | 32 | 8,142 | 0 |
| Oracle | 1,024 | 16,384 | 77 | 0 | 32 | 8,142 | 0 |
| Oracle | 2,048 | 32,768 | 0 | 0 | 32 | 8,142 | 0 |

Swap all eight messages with an independent donor while keeping
the recipient's distractors. Success requires both answers correct
on a disagreement. Separately swap just the distractors and count
changed answers on all trials.

The [planned thresholds](../tasks/00070-concurrent-messages.md)
require at least 80% live, 85% frozen and 80% joint swap accuracy
on each layout, at least 1,800 disagreements, at most 10% distractor
flips and six exact paths with seven exact lower cells where
applicable. Concurrent may trail either reference by at most
ten points on late live or frozen accuracy.

**Equal updates.** At 1,024 Concurrent failed the planned comparison
on every layout. Even on 7902 with seven paths solved it missed
677 late answers versus nine for Oracle, beyond the ten-point
margin. Staged uses different scenes for its upper practice.
Compare concurrent predictions directly with Oracle on the same
scenes. On 15,616 common untied late predictions, Concurrent
missed 4,236 and Oracle 48.

**Equal environment exposure.** At 2,048 all methods cleared every
applicable threshold. In the second half, each of the 32,768
lower messages agreed with the frozen Staged message. Every
upper input and target then matched. Concurrent corrected 127
late Staged answers and spoiled 139. On 16,325 common untied
predictions it made 127 errors versus 112. Both methods solved
the last remaining paths before the final probe.

| Layout | Missing upper receivers at 1,024 | Concurrent test errors at 1,024 | Concurrent late errors at 2,048 | Staged late errors |
|---|---|---:|---:|---:|
| 7401 | 2, 8 | 534 | 3 | 126 |
| 7402 | 2, 4, 8 | 744 | 0 | 0 |
| 7901 | 1, 2, 3, 4, 5, 7, 8 | 1,803 | 141 | 6 |
| 7902 | 4 | 248 | 0 | 0 |

## Where the delay arose

| Concurrent scenes | Lower exact | Intended upper pair available | Upper exact | Upper test errors |
|---|---:|---:|---:|---:|
| 128 | 1 | 1 | 0 | 8,254 |
| 512 | 26 | 3 | 3 | 7,401 |
| 768 | 30 | 15 | 15 | 4,365 |
| 1,024 | 32 | 19 | 19 | 3,329 |
| 1,536 | 32 | 28 | 28 | 1,001 |
| 1,792 | 32 | 31 | 31 | 245 |
| 2,048 | 32 | 32 | 32 | 0 |

Before both contributing lower cells had settled, the two
messages gave the wrong parity **6,636 times in 13,541**.
But only one intended upper pair ever accumulated a contradictory
vote. On **7902, receiver 4** it recorded 53 contradictions in
112 checks and disappeared at the first revision. It returned
with empty counts at 1,152 and led correctly five updates later.
No intended ballot retained a wrong vote at 1,024. No correct
concurrent path was subsequently lost. Oracle lost upper receiver
4 on 7902 at the first revision and recovered at 269.

Across both halves, **14,090 of 14,281** live upper errors came
while the intended pair was unavailable. Among all 65,536 live
upper predictions, 2,469 involved tied or unseen votes. Replacing
these and all demoted answers with historical majority would
save 5,211 errors and add 5,168. At the revision that
determined the 1,024 test, each missing pair had at least one
slot ranked outside the top four. None was blocked by protection.
The 13 missing pairs entered between 1,024 and 1,792 and took
5–17 further updates to lead correctly.

Earlier history also helped. After the first 128 shared late
scenes, both intended slots ranked in the top four for 26
Concurrent receivers and ten Staged receivers. But on **7901,
receiver 7**, Staged ranked them fourth and first. Concurrent
ranked them 17th and 13th. It needed 384 more scenes to admit
both. Prior experience changed both ranking and competition.
These cases locate the delay, without isolating the causal
effect of clearing any one history.

## Cost and scope

Per layout Staged makes another 8,192 frozen lower reads to
supply its upper training, giving 40,960 total pair evaluations.
Concurrent uses its live lower outputs directly. At matched
updates both receive 16,384 correctness bits and perform 112
rankings. Concurrent retains counters for the next revision,
costing 393,216 sender updates versus 344,064 for Staged.
Through 2,048 it uses 32,768 feedback bits, 240 rankings and
737,280 sender updates. Each active layer holds 48 pair histories
and up to 1,536 sender counters. Staged keeps just eight frozen
leaders while the upper layer trains. Oracle pays one upper
budget at each clock. Probe reads are extra. [Resource logs](/home/user/data/research/column/exp_00079/001_concurrent_messages/resources.json)
time concurrent layers and Oracle together.

This removes the human transition on these stationary streams.
Both layers still have supervised tasks and the decomposition
is given. More updates and more scenes arrive together in the
longer concurrent run. The comparison cannot separate them.
**Proposed next test.** Use an observable measure of lower
readiness to delay upper updates, and charge for those decisions
against Staged and Concurrent.

## Reproduction and self-review

CPU, Python 3.12.3, open probes only. Run `make run verify OUT=/tmp/c79-new`
here with a fresh directory and pinned C74. Plan `8274bdab`
preceded source. An initial synthetic fixture lacked a frozen
score field. After correcting the fixture, the first run stopped
before saving results because of a mistyped C74 checksum. The
[original and repeat](/home/user/data/research/column/exp_00079/anchors.log)
agreed. Correcting the pin in `19f0cf9c` left the design and
learners unchanged. C74's original staged histories and swaps
reproduced exactly. Each layout used 2,048 distinct practice
inputs and 1,024 disjoint recipient and donor inputs.

[53 tests](/home/user/data/research/column/exp_00079/tests-after.log)
passed. [Separate reconstruction](../dev/check_concurrent_messages.py)
[verified](/home/user/data/research/column/exp_00079/verify.log)
524,288 pair calls, 262,144 live predictions, 1,048,576 frozen
predictions across checkpoints and 245,760 endpoint predictions
including interventions. The [repeat](/home/user/data/research/column/exp_00079/compare.log)
matched the evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00079/browser.log)
checked 512 views at each of three widths.
[Totals](/home/user/data/research/column/exp_00079/metrics.log) · [Access](/home/user/data/research/column/exp_00079/mechanism.log) · [Rankings](/home/user/data/research/column/exp_00079/history.log)
