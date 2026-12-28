# c/00084 · Can temporal changes replace every lower label?

**Complete · 2026-12-28** · Source `c/00084` (`c7c538c2`) · [Plan](../tasks/00075-relative-messages.md) · [Runner](../dev/relative_messages.py) · [Reproduce](Makefile)

**Yes, with an already learned upper network and a walk that
changes one input at a time.** All 32 empty lower cells learned
the right inputs and relative votes by scene 384. They received
no lower labels. Two rounds of communication after training cut
upper errors from **8,192 to zero in 16,384 fresh answers**.

Ordinary input ranking recovered 23/32 rules at the same budget.
Shuffling the same scenes recovered none. The result depends
on how the world changes and on reliable upper supervision.
It gives no recovery guarantee for independent practice scenes.

[Inspect readiness and sign agreement](/home/user/data/research/column/exp_00084/001_relative_messages/comparison.html) · [Scores](/home/user/data/research/column/exp_00084/001_relative_messages/summary.json) · [Histories](/home/user/data/research/column/exp_00084/001_relative_messages/evidence.json)

## Getting a target from two changes

[C83](../00083-learning-from-anchors/README.md) started with
a directly labeled cell on each of two learned four-cell cycles.
Here retain just the frozen [C80](../00080-local-readiness/README.md)
upper pairs, XOR tables and message positions from 8001–8004.
Both original layers had direct feedback during that earlier
learning. Reset every lower cell, including its input list.

On layouts 8401–8404, eight lower targets use neighboring bits
on a new hidden ring among 24 fair inputs. Each target independently
uses XOR or its complement. The upper readers see eight forecasts
mixed among 16 fresh distractors. Each must predict the XOR of
two true lower answers two places apart on the ring.

Start from a random vector. Flip one random raw bit per scene.
If it belongs to the ring, it changes **two** lower truths,
one on each cycle. A lower change flips both its readers' true
answers. Within its cycle every other cell sees at most one
changed reader. This held on all 1,365 ring flips. The other
2,727 flips touched distractor inputs.

Each reader predicts before feedback and recovers its true
answer from its own guess and a correctness bit. Save the first
answer on the edge. Then send each endpoint just the change
bit. A lower cell starts its relative target at zero and toggles
it when both readers change. It learns whether the current
truth differs from its initial truth. No learner sees the raw
change index, intended pairs or target signs.

## Finding the inputs

- **Change** counts how often each raw bit changed at the same
  time as the inferred relative target. With single flips, only
  the two relevant bits can score.
- **Ordinary** gets the same inferred targets on the same walk.
  Use C80's ordinary association with current input values,
  conditioned on the majority of the other inputs.
- **Shuffled** uses Change on the same scenes, including all
  returns. Keep the first scene and permute the remaining 1,023.

Each cell checks two of six pairs per scene. Revise the four
inputs every 128 scenes through 896, protecting consistent
leaders from the second revision onward. Count a leader ready
if it has at least 32 checks, covers all four patterns and fits
a two-input rule without contradiction. This is a diagnostic.
Every method trains through 1,024, even after readiness.

| Method | Toggle errors | Target errors | Pair available after 128 | Exact at 256 | At 384 | At 1,024 |
|---|---:|---:|---:|---:|---:|---:|
| Change | 0 | 0 | 32 | 27 | 32 | 32 |
| Ordinary | 0 | 0 | 3 | 2 | 8 | 23 |
| Shuffled | 15,928 | 16,380 | 0 | 0 | 0 | 0 |

Denominators are 32,736 transitions, 32,768 relative targets
and 32 rules. Exact requires the intended pair and all four
relative votes before the next revision. Change first met
readiness on one cell at 128, 26 more at 256 and the last
five at 384. All stayed correct. On four of those last five
cells the second block lacked a required pattern. On the fifth,
**8401, L1**, the missing pattern occurred 17 times without
a paid check of that pair.

No readiness signal was false. Ordinary dropped a correct
leader at its first revision on **8403, L1** and regained
it by 384. Nine never became ready. None did under Shuffled.
[Input counts and missing patterns](/home/user/data/research/column/exp_00084/detail.log)

## Agreeing on signs

A reader's first answer gives the difference between its
senders' unknown initial signs. After learning, every lower cell
starts with its own physical slot as root and offset zero.
Send the current root and offset to both neighbors. Each neighbor
translates that offset using the saved first answer and keeps
the smallest root ID. Two simultaneous rounds reach the whole
four-cycle. Check every edge once more. Apply the resulting
offset to each forecast without changing any votes.

Either common orientation of a cycle gives the same upper
answers. Credit one orientation for all four cells together.
Count an exact upper path when both intended lower pairs have
complete tables with compatible signs. Each layer has 16,384
frozen test answers from 512 new fair inputs per layout.

| Method | Lower rules after | Lower errors after | Paths after | Upper errors before | Upper errors after |
|---|---:|---:|---:|---:|---:|
| Change | 32 | 0 | 32 | 8,192 | 0 |
| Ordinary | 23 | 2,301 | 16 | 7,622 | 4,114 |
| Shuffled | 0 | 7,996 | 0 | 8,170 | 8,196 |

On each walk exactly four reader truths happened to start at
one. Those four were always wrong on frozen Change predictions
before sign agreement. Afterward, four cycles matched the hidden
lower signs and four reversed all of them. Literal lower
disagreement remained 8,192. **All upper answers were correct.**
Swapping in the eight predictions from 512 donor scenes per
layout gave both answers right on all 8,116 disagreements.
Replacing only distractors changed none.

Agreement alone can hurt imperfect learners. Ordinary went
from 1,520 to 1,556 errors on 8403. Shuffled lost 26 answers
overall. The [planned tests](../tasks/00075-relative-messages.md)
for acquiring the relative rules, using the walk order and
correcting the signs passed for Change.

## Costs and limits

During practice the unaligned upper predictions remained poor.
Change missed 16,358 of 32,768 live answers, Ordinary 15,780
and Shuffled 16,314. The corrected predictions were measured
only **after** the full run. A single wrong inferred toggle can
corrupt later targets until another error cancels it.

Each method used the following resources across four layouts.

- 32,768 upper correctness bits, zero direct lower bits,
  65,536 deliveries of initial answers or changes to endpoints.
- 128 six-bit packets between neighbors via their shared readers
  for sign agreement, then 64 one-bit deliveries to check closure.
  This counts each packet once from sender to neighbor.
- 65,536 lower pair checks, 32,768 frozen upper reads, 786,432
  raw input observations for ranking, 224 rankings and 256
  readiness checks. Peak learning storage was 48 pair histories
  per layout, plus input statistics and previous observations.
- Training including logging and sign exchange took 2.11 CPU
  seconds for Change, 2.12 for Ordinary and 2.38 for Shuffled.
  Probe scoring was separate. The four inherited starts cost
  65,536 earlier labels and 183,296 pair evaluations.

This removes direct supervision of the new lower cells while
using dense upper feedback. The walk separates relevant inputs
especially well. Whether useful learning survives several
simultaneous changes or intermittent reports remains open.

## Reproduce

CPU, Python 3.12.3, open probes. Plan `6cb2785f` preceded code.
Run `make run verify OUT=/tmp/c84-new` with pinned C80.
[76 tests](/home/user/data/research/column/exp_00084/tests-after.log)
passed. Self-review with [separate reconstruction](../dev/check_relative_messages.py)
[verified](/home/user/data/research/column/exp_00084/verify.log)
all starts, 98,304 upper reports, 196,608 training checks,
384 sign packets, 192 closure messages and 393,216 probe
forecasts. A [repeat](/home/user/data/research/column/exp_00084/compare.log)
matched histories, scores and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00084/browser.log)
checked 192 views at each of three widths.
[Metrics](/home/user/data/research/column/exp_00084/metrics.log) · [CPU](/home/user/data/research/column/exp_00084/001_relative_messages/resources.json)
