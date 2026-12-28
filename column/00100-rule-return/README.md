# c/00100 · Can a cell recognize its old rule after another silent change?

**Complete · 2026-12-28** · Source `c/00100` (`c648fb01`) · [Plan](../tasks/00091-rule-return.md) · [Runner](../dev/rule_return.py) · [Reproduce](Makefile)

**Recall restored all 56 returns correctly on first use.** Restoring
a saved pair, table and sign after four matches cut live upper
errors from 14,422 to 466. Relearning took a median 386.5
scenes to finish. Recall took 8.5. The learner got no change
signal or direct lower labels.

**Rejecting a wrong memory did not reliably save errors.**
Recall rejected the saved rule for 51 of 56 new replacements.
Only the later layouts beat blind restoration on these changes.
When one rule returned and one was new, Recall avoided 23
wrong restorations but made 1,148 more live mistakes than
Blind on the new rule.

[Inspect a decision](/home/user/data/research/column/exp_00100/001_rule_return/comparison.html) · [Scores](/home/user/data/research/column/exp_00100/001_rule_return/summary.json) · [Histories](/home/user/data/research/column/exp_00100/001_rule_return/evidence.json)

## What a sender knows

Replay [C98 Opposite](../00098-reopen-practice/README.md).
Eight lower cells predict an XOR or XNOR of two raw inputs
among 24. Eight learned upper XOR readers each use two lower
messages. Their connections form two four-cycles. Two opposite
senders on one cycle had to relearn a rule after an argument
changed. Now each sender can save its departing frozen function
A in one slot when it starts learning B. The replay matched
all original messages, alarms, practice and releases.

Continue for 1,280 scenes with four distinct raw bits flipped
uniformly per step and 16 fresh upper distractors. After 1–128
unchanged scenes the same two senders keep B (**Stay**), both
return to A (**Return**), both get new rules (**Novel**), or
one returns and the other gets its Novel rule (**Mixed**).
Each new rule keeps the argument shared by A and B, adds a
distinct unused input and draws a fresh XOR/XNOR sign.
All cases share inputs, timing and tests. The 12 earlier and
16 later layouts share four inherited upper networks. Mixed
reuses the same changes.

Each reader reports success or failure after prediction.
For a frozen sender, including one checking its memory,
two successes support the sent bit. Two failures trigger a
query. If both neighbors’ other readers passed, infer the
opposite bit and sound an alarm. Withhold judgment otherwise.
These inferences work here because the neighbors keep their
rules. Two wrong opposite senders make all four readers fail
and delay detection. Three faults can blame an innocent sender.

- **Relearn** begins C98 practice after an alarm.
- The others keep sending B and check frozen A from the next
  scene. Require four usable checks following [C73](../00073-borrowed-votes/README.md).
  **Probe** always learns, **Blind** always restores and
  **Recall** restores only on four matches. The decision takes
  effect next scene. These three methods match until the first
  decision, which can change the other sender’s feedback.
- Restoration consumes the slot. A subsequent alarm with an
  empty slot starts practice on the next scene. When starting
  practice, memory users save the departing rule. Use the last
  trusted bit and input as the sign reference. Learn from reader
  changes with C98’s two checks and 128-scene reviews. Keep
  monitoring after each release.

## Live errors

Each entry counts affected upper errors over the **first 8 /
first 32 / all** changed scenes. Return and Novel have 896 /
3,584 / 135,516 answers each. The two Mixed rows each have
half those counts. Two readers depend on each changed sender.

| Rules | Relearn | Probe | Blind | Recall |
|---|---:|---:|---:|---:|
| Return | 366 / 1,684 / 14,422 | 380 / 1,766 / 14,836 | 344 / 466 / 466 | 344 / 466 / 466 |
| Novel | 376 / 1,728 / 16,468 | 466 / 1,802 / 16,006 | 460 / 1,814 / 15,636 | 462 / 1,792 / 15,498 |
| Mixed returning | 162 / 898 / 6,726 | 172 / 926 / 7,990 | 160 / 326 / 326 | 160 / 290 / 290 |
| Mixed new | 200 / 888 / 8,002 | 232 / 906 / 8,470 | 228 / 878 / 7,826 | 230 / 882 / 8,974 |

Both groups passed the [return and preservation criteria](../tasks/00091-rule-return.md#decisions-before-seeing-outcomes).
On Return, Recall and Blind matched exactly. The median alarm
was scene three from the change. Counting the change as one,
release took 5–21 scenes. Against Relearn, Recall helped 19
senders and hurt 19 in the first eight scenes. It helped all
56 by scene 32, including all 22 with a different sign from B.
Mixed restored all 28 returning rules correctly on first use
with a median release at scene 11.

Every method recovered all signed rules in the inherited
orientation. Each left 728 unaffected cells untouched across
the four cases. No upper errors occurred before a change, outside
the affected readers, in the last 256 or on 512 fresh fair
tests per layout. Stay never woke. A common reversal on
either cycle leaves its readers unchanged. In each case
100/224 lower rules retained such a reversal, giving 51,200
literal lower test errors and zero after alignment.

## Why fewer wrong recalls did not settle the comparison

| New rules | Group | Wrong recalls | Recall errors | Blind | Relearn | Gate |
|---|---|---:|---:|---:|---:|---|
| Novel | Earlier | 2/24 | 6,836 | 6,688 | 7,248 | Fail |
| Novel | Later | 3/32 | 8,662 | 8,948 | 9,220 | Pass |
| Mixed | Earlier | 3/12 | 3,962 | 3,482 | 3,834 | Fail |
| Mixed | Later | 2/16 | 5,012 | 4,344 | 4,168 | Fail |

All four groups met the one-quarter limit for false recalls.
Only one beat Blind. Mixed later also exceeded the 10% allowance
over Relearn. On Novel, Recall and Blind each won on 26 senders
and tied on four.

A wrong recall can pass four checks without faulty feedback.
All 2,016 accepted checks gave the correct target. Another
633 were withheld. On [9513 Novel, L3](/home/user/data/research/column/exp_00100/mechanism.log),
four accepted bits all equal to one restored a wrong pair at 120.
It first answered correctly, then reopened at 123. Three of
five false recalls on Novel were right on first use. The next
alarm took 3–16 scenes. Mixed’s new rules had four correct
first uses in five wrong recalls. Alarms took 1–6 scenes.

The two rules share an input. Their agreement changes only
when exactly one unshared bit flips, with probability
2 × (4/24) × (20/23) ≈ 0.290 per step. From a random stationary
start four consecutive matches have probability
½ × (1 − 0.290)³ ≈ 0.179. Alarms and withheld checks select
a different sample.

On Mixed’s new rules, Recall saved 74 errors during false
restoration but made 1,222 extra errors during practice relative
to Blind. The verdict changes both the starting pair and the
timing of practice. On 9504, L1 correctly rejected inputs 3
and 9 at scene 30. Blind restored them until 39. Both needed
9 and 22. Recall took 512 practice scenes and made 544 live
errors. Blind took 384 and made 264. Across layouts, Recall
needed more attempts eight times and fewer twice.
[Error breakdown](/home/user/data/research/column/exp_00100/stages.log) · [Paired comparisons](/home/user/data/research/column/exp_00100/details.log)

**Proposed control.** Keep B’s input IDs for the next practice
start even after a false restoration. This would hold the
initial pair fixed while allowing different start times.

## Costs and verification

Totals over four cases. Each checking or practicing sender
uses two pair evaluations instead of one. Practice also scores
24 inputs. On Return alone, Recall used 260 verification
scenes and no practice against Relearn’s 21,120 practice scenes.

| Method | Checks | Practice | Pair updates | All pair evaluations | Neighbor queries | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Relearn | 0 | 64,000 | 73,062 | 2,357,760 | 8,530 | 4.76 |
| Probe | 912 | 63,360 | 72,300 | 2,358,032 | 9,993 | 4.33 |
| Blind | 880 | 30,848 | 35,184 | 2,325,488 | 4,198 | 3.64 |
| Recall | 857 | 31,616 | 36,100 | 2,326,233 | 4,155 | 3.63 |

Each method used 1,146,880 upper reports and 2,293,760 direct
deliveries plus two change bits per practicing sender per step.
A query adds two requests and two replies, each traveling
two edges. Recall added 16,620 logical bits or 33,240 edge
transmissions. It assumes four extra hops fit before the next
guess. Asking only on two failures matched C98’s alarm on
all 256 possible report patterns. On the shared C98
Opposite replay 3,090 queries cost 24,720 edge transmissions against
1,146,880 with routine forwarding. The replay used 594,816
pair evaluations after the [C95 and C80 starts](../00098-reopen-practice/README.md#compute-and-communication).

Each slot holds a pair ID, four table bits and a sign.
Checking uses two counters. Up to 12 pairs trained at once.
Sampled learner state stayed below 18 kB. CPU includes logging and
depends on execution order. [Counts](/home/user/data/research/column/exp_00100/counts.json) · [Resources](/home/user/data/research/column/exp_00100/001_rule_return/resources.json)

CPU and open probes. Plan `0e148c29` preceded code `2e20169d`.
A viewer wording fix yielded [identical data](/home/user/data/research/column/exp_00100/viewer-change.log).
Run `make run verify OUT=/tmp/c100-new` with pinned C80, C95
and C98 archives. [111 tests](/home/user/data/research/column/exp_00100/tests-after.log)
passed. Self-review by [separate reconstruction](../dev/check_rule_return.py)
[verified](/home/user/data/research/column/exp_00100/verify.log)
the streams, slots, decisions, every forecast and update,
costs and hashes. A [repeat](/home/user/data/research/column/exp_00100/compare.log)
matched summary, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00100/browser.log)
checked 5,831 views per width. [Source hashes](/home/user/data/research/column/exp_00100/source.sha256) · [Results](/home/user/data/research/column/exp_00100/results.sha256)
