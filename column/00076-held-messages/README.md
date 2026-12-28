# c/00076 · Can the upper layer use unseen message vectors?

**Complete · 2026-12-28** · Source `c/00076` (`91dfa3ed`) · [Plan](../tasks/00067-held-messages.md) · [Runner](../dev/held_messages.py) · [Reproduce](Makefile)

**Yes, when practice identified a unique pair.** The upper cells
learned from 64 of the 128 possible vectors of lower answers. When
only one pair could explain practice, all 32 receivers found it.
They made **zero mistakes in 16,384 predictions** on the other
64 vectors across four layouts.

When two pairs fit practice equally well, the cells made fewer live
mistakes and still got every familiar vector right. On the unseen half, 16
receivers stayed perfect and 16 got **every answer wrong**. All 32
had learned complete vote tables for both pairs.

Each layer received its own supervised practice. We supplied the
decomposition and each upper cell practiced its four-bit rule.
The new combinations were combinations of lower answers.

[Compare both halves](/home/user/data/research/column/exp_00076/001_held/comparison.html) · [Scores](/home/user/data/research/column/exp_00076/001_held/summary.json) · [Inputs and votes](/home/user/data/research/column/exp_00076/001_held/evidence.json) · [Resources](/home/user/data/research/column/exp_00076/001_held/resources.json)

## Why two receivers chose the same answer

In the viewer choose **7401, Ambiguous, Learned**. Compare
receivers 0 and 4. Receiver 0 needs messages 0 and 2. Receiver 4
needs messages 4 and 6. Both predict whether their two messages
differ. During practice all four messages together contained an
even number of ones, so the two answers always agreed.

Both receivers chose slots 2 and 23, carrying messages 2 and 0.
On every withheld vector the four messages contained an odd
number of ones. The answers now had to disagree. Receiver 0 got
512/512 right and receiver 4 got 0/512. Switch to **Unique**.
Both cells found their own pair and stayed perfect.

## The two tests

[C74](../00074-frozen-messages/README.md) solved every new scene
but covered all 128 message vectors during upper practice. Repeat
its lower training on 7401 and 7402 and add fresh layouts 7601 and
7602. Train eight cells for 1,024 independent fair scenes to predict
adjacent XORs on a hidden ring of eight among 24 bits. The earlier
lower histories, layouts, message positions and initial upper lists
matched the pinned C74 archive. Freeze all eight leaders.

Use zero-based indices modulo eight. Message *j* is the forecast of
the XOR of ring bits *j* and *j+1*. Receiver *j* predicts XOR of
the **true** lower answers *j* and *j+2*. Its target is parity of
four consecutive raw bits. Place the eight messages in fixed random
positions among 16 fresh independent distractors.

Each split trains a new upper layer on even parity of one subset
of the true messages. Withhold all vectors with odd parity there.
Parity over the entire message vector is even because each ring
bit occurs twice. Thus the complement always has the same parity
as the subset.

| Split | Message subset | Equivalent raw parity | Pair consistent with every practice answer |
|---|---|---|---|
| Unique | 0, 1, 4, 5 | 0, 2, 4, 6 | Only *j*, *j+2* |
| Ambiguous | 0, 2, 4, 6 | All eight ring bits | Either *j*, *j+2* or *j+4*, *j+6* |

**Enumeration.** Each half has 128 of the 256 raw rings and 64
message vectors. For either split every message pair takes each
of its four values on 32 rings per half. In Unique the intended
pair spans the two groups. In Ambiguous both inputs belong to one
group. The remaining two members of that group give the same XOR
in practice and the opposite XOR on every withheld vector.
[Counting outcomes](../dev/held_messages.py) and [scoring all
16 Boolean functions](../dev/check_held_messages.py) agreed. All
other message pairs and every raw ring pair split each input
pattern evenly between the two answers. The remaining raw bits
are independent distractors.

### What the learners see

Shuffle eight copies of each allowed practice ring. This gives
1,024 scenes, 16 appearances of each allowed message vector.
Keep the same upper starting lists across splits and runs.
No learner sees group membership, positions marked as relevant,
a schedule cue, another receiver's feedback or any test answer.

- **Learned** receives frozen forecasts. **Oracle** receives the
  true lower answers for the same scenes.
- **Resampled** receives frozen forecasts on an independently
  shuffled balanced stream from the same half. It retains the
  dependence among messages and loses alignment with the target.
- **Raw** receives all 24 original bits. The target depends on
  four of them. Its leader can read only two.

Use [C72's Six](../00072-six-from-start/README.md) at both levels.
A cell with six pair histories predicts from its current leader
before receiving one correctness bit. The leader and least checked
challenger update their tables. The cell ranks all 24 positions
within activity groups every 128 scenes through 896. From the
second ranking, it reserves a fully supported leader's two slots.
No cell learns on the probes. Ties predict zero and all demoted
leaders' predictions count.

Freeze the upper cells. On each half test 512 fresh scenes, eight
per vector. Use a separate set of 512 withheld donors. Never repeat
a 24-bit raw scene across stages or splits within a layout.
[Lower practice covered all 128 message vectors](/home/user/data/research/column/exp_00076/partners.log)
on every layout. The holdout applies only to the upper layer.

## All four layouts passed the planned checks

All 32 lower cells learned their intended pairs and exact XOR
tables. Learned and Oracle therefore received identical inputs
and produced identical histories. The table covers both. All live
counts include 8,192 predictions per row. Late covers the last
4,096. Seen and Held each cover 4,096 frozen predictions on their
respective halves. The final two columns count exact paths out of
eight. Both routes earn full credit on Ambiguous practice.
In the score file, `paths` records the final route used for that
decision. The inherited `exact` sequence tracks only the intended
pair at each checkpoint. Both pairs appear under `routes`.

| Seed | Split | Live errors | Late errors | Seen errors | Held errors | Intended | Alternative |
|---|---|---:|---:|---:|---:|---:|---:|
| 7401 | Unique | 1,634 | 185 | 0 | 0 | 8 | 0 |
| 7401 | Ambiguous | 1,229 | 0 | 0 | 2,048 | 4 | 4 |
| 7402 | Unique | 1,178 | 3 | 0 | 0 | 8 | 0 |
| 7402 | Ambiguous | 902 | 0 | 0 | 2,048 | 4 | 4 |
| 7601 | Unique | 1,100 | 0 | 0 | 0 | 8 | 0 |
| 7601 | Ambiguous | 719 | 0 | 0 | 2,048 | 4 | 4 |
| 7602 | Unique | 2,155 | 420 | 0 | 0 | 8 | 0 |
| 7602 | Ambiguous | 844 | 0 | 0 | 2,048 | 4 | 4 |

Ambiguous made 3,694 live mistakes against 6,067 for Unique
and none in the last 512 scenes on any layout. Unique learned
slowest on fresh 7602. [Receiver 0](/home/user/data/research/column/exp_00076/metrics.log)
first received its pair at 896 and learned the table by 907.
Even on that layout late accuracy cleared the required 80%.
Both splits cleared 85% on Seen, as did Unique on Held.
On every layout Ambiguous exceeded Unique's held error by
50 percentage points against the planned minimum of 20.

### Every failed route

On Ambiguous, receivers *j* and *j+4* started with different
random lists. Their recovered targets matched on every practice
scene. [All 16 such pairs of receivers](/home/user/data/research/column/exp_00076/partners.log)
ranked senders identically, chose the same four slots at all seven
revisions and ended with the same leading pair. Each entry gives
the receiver that stayed correct and the slots both receivers
read. The other receiver in the heading missed all 512 withheld
answers. Slots, messages and receivers start at zero throughout.

| Seed | R0 and R4 | R1 and R5 | R2 and R6 | R3 and R7 |
|---|---|---|---|---|
| 7401 | 0 via 2,23 | 5 via 7,10 | 2 via 2,13 | 7 via 10,16 |
| 7402 | 4 via 0,18 | 1 via 1,3 | 6 via 18,22 | 7 via 1,12 |
| 7601 | 4 via 9,13 | 5 via 3,20 | 2 via 13,15 | 3 via 3,6 |
| 7602 | 0 via 6,22 | 5 via 3,10 | 6 via 9,22 | 3 via 10,13 |

By the last revision every ambiguous list contained **both** valid
pairs. [Recounting votes from the last admission](/home/user/data/research/column/exp_00076/rivals.log)
found both tables complete and consistent for all 32 receivers.
The leader had 629–1,024 checks. The other pair had 85–179.
The leader was admitted first in 25 cases and at the same time as
its rival in seven. More observations confined to these practice
vectors cannot distinguish the rules.

### Does a donor redirect the right prediction?

Swap the eight messages from a fresh donor on the held half while
keeping the recipient's distractors. For Raw swap the eight ring
bits. On target disagreements count both changes of prediction
and **successful switches**, which require correct answers for
the recipient before and the donor after. Each row compares the
same recipient and donor scenes across methods.

| Seed | Split | Disagreements | Learned flips | Learned successes | Raw successes | Resampled successes |
|---|---|---:|---:|---:|---:|---:|
| 7401 | Unique | 2,072 | 2,072 | 2,072 | 164 | 198 |
| 7401 | Ambiguous | 2,096 | 2,096 | 1,048 | 126 | 176 |
| 7402 | Unique | 2,072 | 2,072 | 2,072 | 42 | 158 |
| 7402 | Ambiguous | 2,056 | 2,056 | 1,028 | 0 | 221 |
| 7601 | Unique | 2,052 | 2,052 | 2,052 | 47 | 108 |
| 7601 | Ambiguous | 2,108 | 2,108 | 1,054 | 258 | 180 |
| 7602 | Unique | 2,040 | 2,040 | 2,040 | 61 | 59 |
| 7602 | Ambiguous | 2,012 | 2,012 | 1,006 | 192 | 192 |

Unique got **8,236/8,236** switches right. Ambiguous changed its
answer on all 8,272 disagreements and succeeded on only 4,136.
The alternative followed the wrong pair before and after the swap.
Both splits preserved all answers when the targets agreed. Swapping
only distractors changed none of Learned's answers on either split.

## Controls and cost

Each control score below counts errors out of 4,096. All stayed
within five points of chance. On Ambiguous the exact 50% on Held
has a structural explanation. [Each pair of control receivers](/home/user/data/research/column/exp_00076/partners.log)
also gave identical predictions for opposite targets. Their Seen
scores and both scores on Unique help check for shortcuts.

| Seed | Split | Raw late | Raw Seen | Raw Held | Resampled late | Resampled Seen | Resampled Held |
|---|---|---:|---:|---:|---:|---:|---:|
| 7401 | Unique | 2,034 | 2,012 | 2,031 | 2,045 | 2,091 | 2,042 |
| 7401 | Ambiguous | 2,024 | 2,050 | 2,048 | 2,060 | 2,058 | 2,048 |
| 7402 | Unique | 2,061 | 2,001 | 2,039 | 2,019 | 2,085 | 2,085 |
| 7402 | Ambiguous | 2,046 | 2,046 | 2,048 | 2,058 | 2,026 | 2,048 |
| 7601 | Unique | 2,037 | 2,047 | 2,077 | 2,009 | 2,028 | 1,995 |
| 7601 | Ambiguous | 2,128 | 2,066 | 2,048 | 2,065 | 2,150 | 2,048 |
| 7602 | Unique | 2,012 | 2,071 | 2,088 | 2,038 | 2,043 | 2,043 |
| 7602 | Ambiguous | 2,072 | 2,082 | 2,048 | 2,162 | 2,150 | 2,048 |

Late saved and lost count errors the control or Learned alone
made on the same predictions. Strict compares only late forecasts
with untied votes from both. At least 3,744 of 4,096 remained.
Learned's smallest strict advantage was 39.2 points.

| Seed | Split | Control | Late saved | Late lost | Strict count | Learned errors there | Control errors there |
|---|---|---|---:|---:|---:|---:|---:|
| 7401 | Unique | Raw | 1,949 | 100 | 3,810 | 158 | 1,893 |
| 7401 | Unique | Resampled | 1,932 | 72 | 3,794 | 154 | 1,904 |
| 7401 | Ambiguous | Raw | 2,024 | 0 | 3,782 | 0 | 1,896 |
| 7401 | Ambiguous | Resampled | 2,060 | 0 | 3,832 | 0 | 1,932 |
| 7402 | Unique | Raw | 2,058 | 0 | 3,756 | 2 | 1,888 |
| 7402 | Unique | Resampled | 2,016 | 0 | 3,828 | 1 | 1,887 |
| 7402 | Ambiguous | Raw | 2,046 | 0 | 3,864 | 0 | 1,926 |
| 7402 | Ambiguous | Resampled | 2,058 | 0 | 3,800 | 0 | 1,922 |
| 7601 | Unique | Raw | 2,037 | 0 | 3,849 | 0 | 1,929 |
| 7601 | Unique | Resampled | 2,009 | 0 | 3,779 | 0 | 1,864 |
| 7601 | Ambiguous | Raw | 2,128 | 0 | 3,744 | 0 | 1,958 |
| 7601 | Ambiguous | Resampled | 2,065 | 0 | 3,802 | 0 | 1,920 |
| 7602 | Unique | Raw | 1,765 | 173 | 3,781 | 373 | 1,857 |
| 7602 | Unique | Resampled | 1,783 | 165 | 3,768 | 361 | 1,872 |
| 7602 | Ambiguous | Raw | 2,072 | 0 | 3,842 | 0 | 1,940 |
| 7602 | Ambiguous | Resampled | 2,162 | 0 | 3,792 | 0 | 2,012 |

Each training run costs 16,384 pair checks, 172,032 sender updates,
56 rankings and 8,192 correctness bits. Across the two splits per
layout, Learned costs **65,536 pair evaluations**. Lower training
costs 16,384 once. Each upper run needs 16,384 plus 8,192 lower
reads. Raw uses 32,768 across both splits. Resampled shares the
frozen leaders and pays the same read costs as Learned. Oracle
needs privileged answers. Only upper training budgets match.

Each split adds 12,288 frozen lower reads per method using learned
messages. Each method also makes 16,384 upper predictions
across Seen, Held and the two swaps, plus 4,096 repeated Held reads
for scoring. We also check 4,096 isolated lower predictions per
layout on the Unique held probe.

## Limits and reproduction

Four layouts cover every allowed vector with varied distractors.
The 16,384 answers per split share cells and scenes. The evidence
shows transfer of supervised local rules to unseen joint inputs.
We have yet to show transfer to an untrained rule, discovery of
the intermediate tasks or robustness to imperfect lower forecasts.

**Proposed next test** · Keep both learned pairs. Give each
ambiguous receiver one or two practice scenes where the routes
disagree. Compare with equally many agreeing scenes. Measure
switches to the already trained rival and renewed mistakes on
familiar vectors. Reserve the other new vectors for testing.

CPU only, Python 3.12.3. Plan `953dd190` preceded runner `eb7c3522`.
The [initial replay](/home/user/data/research/column/exp_00076/verify-missing-field.log)
looked for slot positions inside a split. They are shared by both
splits of a layout. Commit `91dfa3ed` passed that field to the
checker and added a regression test. The runner, plan and first
evidence stayed unchanged. Use the pinned C74 archive and run
from this directory with two fresh paths.

```sh
make run verify OUT=/tmp/c76-first
make run verify OUT=/tmp/c76-repeat
make compare OUT=/tmp/c76-first REPEAT=/tmp/c76-repeat
```

[55 tests](/home/user/data/research/column/exp_00076/tests-after.log)
passed. Self-review with the [separate replay](../dev/check_held_messages.py)
regenerated raw rings, inputs, all pair votes and direct four-bit
targets. It verified 589,824 checks, 294,912 live answers, 540,672
frozen answers and the decisions on [the first run](/home/user/data/research/column/exp_00076/audit.log)
and [the repeat](/home/user/data/research/column/exp_00076/repeat.log).
[Evidence, scores and viewer matched byte for byte](/home/user/data/research/column/exp_00076/compare.log).
Only CPU times varied in resource logs.
[Offline browser checks](/home/user/data/research/column/exp_00076/browser.log)
covered all 262,144 Seen and Held predictions and all 512 choices
of layout, split, method, receiver and half at three widths.
The closed exam stayed sealed.
