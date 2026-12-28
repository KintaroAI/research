# c/00098 · Can a frozen learner reopen only where a hidden rule changed?

**Complete · 2026-12-28** · Source `c/00098` (`0a3c2a22`) · [Plan](../tasks/00089-reopen-practice.md) · [Runner](../dev/reopen_practice.py) · [Reproduce](Makefile)

**Relay reopened each of 140 changed cells once, recovered
all 140 rules and left all 756 unaffected cells untouched.**
The learner saw no switch signal or new lower labels. The
extra exchange mattered when two opposite senders on a learned
cycle changed together. Two direct reader errors alone caused
153 false starts there. On separate cycles they sufficed.

The cost of watching was substantial. Relay sent 16 extra bits
per scene even on the stable stream. It used previously learned
XOR readers with reliable feedback. Three simultaneous errors
on a cycle can mimic one error in the innocent sender.

[Replay the alarms](/home/user/data/research/column/exp_00098/001_reopen_practice/comparison.html) · [Scores](/home/user/data/research/column/exp_00098/001_reopen_practice/summary.json) · [Histories](/home/user/data/research/column/exp_00098/001_reopen_practice/evidence.json)

## A change without a cue

Start each case from the 28 frozen four-flip networks in
[C95](../00095-second-check/README.md). Eight lower cells each
learned an XOR or XNOR of two inputs among 24. Eight upper
cells read pairs of lower messages among 16 distractors. The
learned connections form two cycles of four senders.

Continue the walk for 1,280 scenes, flipping four distinct
uniformly drawn raw bits each step. **Stable** changes no
rules. Otherwise after 1–128 unchanged scenes the evaluator
silently replaces one random argument of a random lower rule
with an unused input and independently redraws its XOR/XNOR
sign. **Single** stops there. **Across** changes a second rule
on the other cycle. **Opposite** changes a second rule opposite
the first on its cycle. Both changes happen on the same scene.
The upper targets follow the new truths. Message slots stay put.

Within a layout all cases share the new inputs, change time
and probes. Changed cases share the first substitution. The
two substitutions use distinct new inputs. Score 512 fresh
fair scenes outside the prior and current histories. These are
paired continuations of known layouts sharing four upper
networks. There is one change time per stream.

## A local decision and a sign

**Frozen** keeps the original network. **Readers** reopens a
frozen cell if both readers using its message fail. **Relay**
also asks each neighbor for its other reader's report through
the learned connection, as in [C82](../00082-ambiguous-feedback/README.md).
Both other reports must show success. One wrong sender makes
exactly its two readers fail. Two opposite wrong senders make
all four fail and Relay waits. Each scene's predictions precede
all feedback. The learner sees only its own connections,
forecasts and local reports alongside its inputs.

Any common reversal of the four lower messages leaves every
upper XOR unchanged. We can recover the sign relative to the
unchanged neighbors. On waking, keep the current raw vector
and the complement of the bit just sent. Orient the new table
to zero on that vector and apply this stored bit to its output.

Begin predicting with empty histories next scene. Start on the
deployed input pair plus the two lowest other IDs. Only eight
of Relay's 140 restarts initially included the right pair.
Each reader recovers its true answer from its prediction
and correctness.
Use changes in these answers to train with C95's two checks.
Skip disagreements. Every 128 attempts test the same readiness
margins, revise inputs if needed and direct the second check
as in C95. After freezing, keep monitoring. There is no cap on
restarts. The evaluator alone knows the hidden changes.

## Recovery

| Case | Method | Recovered | False starts | Live errors | Last 256 | Test errors |
|---|---|---:|---:|---:|---:|---:|
| Single | Frozen | 0/28 | 0 | 33,860 | 7,126 | 14,262 |
| Single | Readers or Relay | 28/28 | 0 | 8,362 | 0 | 0 |
| Across | Frozen | 0/56 | 0 | 67,858 | 14,314 | 28,814 |
| Across | Readers or Relay | 56/56 | 0 | 16,900 | 0 | 0 |
| Opposite | Frozen | 0/56 | 0 | 67,698 | 14,394 | 28,532 |
| Opposite | Readers | 17/56 | 153 | 55,600 | 5,742 | 9,214 |
| Opposite | Relay | 56/56 | 0 | 16,480 | 0 | 0 |

Recovery requires stopping again on the new pair and complete
table in the inherited orientation. Errors count affected upper
answers. Single has 67,948 live after the change, 14,336 late
and 28,672 on probes. Across and Opposite each have twice as
many. No arm made a pre-change error or missed an unaffected
upper answer. On Opposite all four readers of the changed
cycle count as affected. Stable had zero errors and zero starts.

Readers and Relay matched through every update on Single and
Across. The [recovery criteria](../tasks/00089-reopen-practice.md#decisions)
passed separately on the earlier twelve and later sixteen
layouts in all three cases for Relay. On Opposite it beat
Readers on live errors in every layout. The two groups had
7,398 and 9,082 Relay mistakes against 24,926 and 30,674 for
Readers. Across both groups Relay fixed 48,830 live answers
and spoiled 9,710 relative to Readers.

Counting the first changed scene as one, median Relay detection
was scene two on Single and Across, three on Opposite. The
longest waits were 8, 11 and 29. Median practice lasted 384
attempts in each case. Median time from the change through
release was 385.5, 385.5 and 386 scenes respectively. All
140 reference bits from the wake scene were right even though 3,916 of 30,942 accepted later
lessons gave the wrong change. A [separate check](/home/user/data/research/column/exp_00098/mechanism.log)
verified every entry of every final Relay rule and all 16
possible input patterns of each upper path.

## When both readers blame the wrong sender

On Opposite the two methods made identical predictions through
the first false start on all 28 layouts. The first visible
mistake implicated all four senders in five layouts. In the
other 23, the ambiguity arose later during relearning. Readers
eventually woke every one of the 56 unchanged neighbors. Of
307 starts, 195 were repeats and 153 involved unchanged cells.
These categories overlap.

On Opposite all 277 completed Readers restarts got the relative
function right, but 138 had reversed signs. Thirty restarts
were still open at the end. Among the 56 changed cells, 45 had the correct
addresses, 20 had the exact signed function and 17 of those
had stopped. Crediting a common reversal per cycle, Readers
kept 203/224 exact rules and 192/224 intact paths. Seventeen
layouts had perfect upper tests, including ten with an entire
cycle reversed.

On [9511](/home/user/data/research/column/exp_00098/details.log),
L7 and L3 changed at scene 4. Both methods woke L3 at 5 and
L7 at 7. At 12 all four readers failed. Readers reopened L1
and L5 too. It finished with every pair right but alternating
signs around that cycle, missing all 2,048 affected tests.
Relay kept L1 and L5 frozen and finished the repairs at 261
and 519.

**Carry** tests just the sign choice on Relay's saved histories.
Keep its new pairs and tables but preserve the old output on
local pattern 00. On the 86 substitutions that kept their
Boolean sign this tied Relay with zero upper errors. On the
54 sign changes it missed all 55,296 affected test answers.
This is a matched readout check. It cannot measure how different
live outputs would alter later alarms.

## Compute and communication

| Case | Method | Active scenes | Pair updates | All pair evaluations | Peak active pairs |
|---|---|---:|---:|---:|---:|
| Stable | Readers or Relay | 0 | 0 | 573,440 | 0 |
| Single | Readers or Relay | 10,752 | 12,258 | 584,192 | 6 |
| Across | Readers or Relay | 22,272 | 25,296 | 595,712 | 12 |
| Opposite | Readers | 103,179 | 116,304 | 676,619 | 24 |
| Opposite | Relay | 21,376 | 24,330 | 594,816 | 12 |

Per case and method, Frozen's 286,720 lower and 286,720 upper
reads are the baseline. Each active lower scene replaces one
read with two and scores 24 inputs. Readers and Relay receive
573,440 report deliveries per case plus two changes per active
scene. Relay adds 573,440 neighbor bits. On Opposite this saved
79.3% of active work and 12.1% of pair evaluations. Across all
cases [only 3,174 frozen decisions](/home/user/data/research/column/exp_00098/requests.log)
saw both readers fail. A next test could ask neighbors only
then and measure the cost of waiting for replies.

Training and logging took 6.26 CPU seconds for Readers and
4.28 for Relay. Sampled state reached 26 and 17 kB respectively.
The shared C95 starts cost 229,376 upper reports and 540,928
pair evaluations after C80's 65,536 labels and 183,296 reads.
[Counts](/home/user/data/research/column/exp_00098/counts.json) · [Resources](/home/user/data/research/column/exp_00098/001_reopen_practice/resources.json)

CPU, Python 3.12.3, open probes. Plan `c8ea20fa` preceded code.
Run `make run verify OUT=/tmp/c98-new` with pinned C80 and C95.
[106 tests](/home/user/data/research/column/exp_00098/tests-after.log)
passed. Self-review by [separate reconstruction](../dev/check_reopen_practice.py)
[verified](/home/user/data/research/column/exp_00098/verify.log)
every alarm, 381,206 training checks, 215,742 updates, 3,250,037
frozen reads, 3,670,016 probe forecasts and decisions.
A [repeat](/home/user/data/research/column/exp_00098/compare.log)
matched summary, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00098/browser.log)
checked 4,040 views at each of three widths.
[Source hashes](/home/user/data/research/column/exp_00098/source.sha256) · [Results](/home/user/data/research/column/exp_00098/results.sha256)
