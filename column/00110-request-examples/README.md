# c/00110 · Can a few chosen examples resolve hidden wiring ties?

**Complete · 2026-12-28** · Source `c/00110` (`0ebdfbc8`) · [Plan](../tasks/00101-request-examples.md) · [Runner](../dev/request_examples.py) · [Reproduce](Makefile)

**On tasks the frozen signals could express, four chosen
reports corrected 1,015 of 1,092 wrong ties. Four random
reports corrected 292.** Both policies saw the
same offers and did the same work. Across all 9,216 tasks,
choosing by disagreement cut held errors from 18,853 to
6,052. Neither policy lost a previously exact function.

**Stopping early saved 93.6% of the four extra reports.**
With 2,350 purchases across all tasks, Guard picked exactly
the same predictor as buying all 32 offers on every task
the frozen signals could express. On impossible tasks it
missed some contradictions and made 220 more held errors
than spending four reports each.

[Follow the questions](/home/user/data/research/column/exp_00110/001_request_examples/comparison.html) · [Scores and votes](/home/user/data/research/column/exp_00110/001_request_examples/summary.json) · [Prefix histories and priorities](/home/user/data/research/column/exp_00110/001_request_examples/evidence.json)

## What the reader can ask

Reuse both groups of 48 [C109](../00109-recombine-detectors/README.md)
layouts. Eight frozen [C107](../00107-context-bits/README.md)
detectors each read a neighboring pair of raw bits. Each of
12 previously unused disjoint sender pairs has eight new tasks.
The target gate has one exceptional input combination, with
either output polarity, applied to the true detector outputs.
The signal order is shuffled and the relevant pair hidden.

**Search** tries 28 pairs of frozen signals and eight gates,
224 candidates. **Scratch** receives eight raw pairs instead,
in the same order. It also tries four patterns per detector,
3,584 candidates. Each reader predicts with its first
minimum-mistake candidate in a fixed random order. Reproduce
the first 32 predictions and correctness reports from C109,
then branch from identical counters within each reader.

Offer the next 32 inputs together, without answers. Request
one unused row and predict before receiving a correctness
bit. This reveals the answer. Update every candidate once.
Repeat up to four times. No target identities, lower labels,
reports from other tasks or test answers guide the requests.

- **Split** adapts [C94](../00094-asking-once/README.md)
  to these larger searches. Count zero and one votes among
  all candidates tied for fewest mistakes. Ask where the
  smaller side is largest. Break ties by a fresh random
  order of the pool each round.
- **Random** computes the same scores and takes the first
  unused row in that random order. Both policies spend
  four reports even on unanimous votes.
- **Guard** follows Search Split until every candidate has
  made a mistake or only one leader remains. Check those
  conditions before screening. Otherwise stop after a scan
  if the leaders agree on every remaining offer. Freeze
  the current predictor even when it contradicts practice.

## Did selection resolve the ties?

The primary test at four purchases per task required more
exact functions and fewer held errors in each group, both
overall and among **solvable tasks tied after 32**. Exhaustive
scoring identifies that subset after learning. Exact means
correct on all 256 ring assignments, with any grouping.
Held errors use rows 65–256 in every comparison, excluding
the entire offer. Each group has 884,736 held answers.

| Policy | Earlier exact | Held errors | Later exact | Held errors |
|---|---:|---:|---:|---:|
| Split | 4,477 | 3,287 | 4,494 | 2,765 |
| Random | 4,121 | 9,512 | 4,127 | 9,341 |
| Guard | 4,477 | 3,334 | 4,494 | 2,938 |
| Scratch Split | 4,429 | 3,016 | 4,437 | 3,084 |
| Scratch Random | 3,670 | 17,011 | 3,713 | 16,869 |

| Initially tied and solvable | Exact of 836 earlier | Held errors | Exact of 958 later | Held errors |
|---|---:|---:|---:|---:|
| Split | 801 | 576 | 916 | 740 |
| Random | 445 | 6,751 | 549 | 7,188 |
| Guard | 801 | 576 | 916 | 740 |
| Scratch Split | 700 | 2,306 | 825 | 2,400 |

**Split passed against Random.** Overall, more tasks were
exact on 44 earlier and 46 later layouts. Errors fell on 46
layouts in each group. Among solvable ties both measures
improved on 44 earlier and 46 later layouts. The remaining
layouts tied. All four leads per group survived deleting
any one layout. Reversing prediction priorities preserved
the verdict. It leaves both the votes and the recovered
answers unchanged.

**Reuse had no consistent advantage over Scratch Split.**
Search solved more tasks in each group but made 271 more
errors on earlier layouts and 319 fewer on later ones.
On 9,048 solvable tasks it made 1,316 errors against Scratch's
5,938. On the other 168 it made 4,736 against 162. Scratch
solved 158 of those tasks by learning the raw rules again.

## How soon to stop

Both groups combined. Each cell gives exact tasks and held
errors. The final column uses C109's 64 reports, including
all 32 offers in their original order.

| Policy | Start | One extra | Two extra | Four extra | Full 64 |
|---|---:|---:|---:|---:|---:|
| Split | 7,956 / 24,367 | 8,682 / 11,419 | 8,921 / 6,914 | 8,971 / 6,052 | 8,971 / 5,882 |
| Random | 7,956 / 24,367 | 8,043 / 22,759 | 8,136 / 20,999 | 8,248 / 18,853 | 8,971 / 5,882 |
| Guard | 7,956 / 24,367 | 8,682 / 11,617 | 8,921 / 7,157 | 8,971 / 6,272 | 8,971 / 5,882 |
| Scratch Split | 6,760 / 46,843 | 7,893 / 24,836 | 8,486 / 13,250 | 8,866 / 6,100 | 9,002 / 3,804 |
| Scratch Random | 6,760 / 46,843 | 6,937 / 43,183 | 7,106 / 39,662 | 7,383 / 33,880 | 9,002 / 3,804 |

Among 20,608 held answers whose four relevant raw bits never
appeared together in practice or the offer, Split missed 610,
Random 852, Guard 610 and Scratch Split 836. Split missed
606 after two reports, so this measure did not improve at
every step.

**A split can narrow a tie but cannot expose the first
contradiction.** If perfect fits disagree, at least one
survives either answer. Only a unanimous mistake can
eliminate every perfect fit. A positive minimum proves the
candidates inadequate under clean feedback. A single
surviving rule can still be wrong.

- **Already inconsistent.** Every candidate already had
  a mistake on 136 of the 168 impossible tasks. Guard
  stopped immediately on all 136.
- **Still consistent.** Of the other 32 impossible tasks,
  20 already had a single perfect fit. Guard spent 20
  reports across the other 12. It discovered zero new
  contradictions. Split and Random each exposed the same
  eight more. Buying every offer exposed 28 more.
- **Solvable.** Of 1,794 tied starts, 702 already selected
  the right rule. Split and Guard corrected 1,015 of the
  other 1,092. Of 77 unresolved mistakes, 75 reached
  agreement across the remaining offers and two ran out
  of budget. All 77 also failed after buying every offer.
  [Comparing choices directly](/home/user/data/research/column/exp_00110/retention.log)
  confirmed identical selected rules on all 9,048 solvable
  tasks for Split, Guard and full practice.

[Inspect three examples](/home/user/data/research/column/exp_00110/detail.log)
with zero-based indices.

1. **10702, senders 0 and 5, gate 0010.** The two leaders
   disagreed on offer 17. On messages 01100001, slots 2
   and 7 gave 11 while slots 2 and 4 gave 10. The prediction
   of zero was wrong. The second pair survived and removed
   all 13 held errors. Random never separated the leaders.
2. **10705, senders 1 and 4, gate 1000.** Two leaders
   agreed on every offer. Even buying all answers left
   16 held errors.
3. **10707, senders 3 and 7, gate 1000.** Guard saw a single
   perfect fit and stopped with 20 held errors. Offer 24,
   the third paid row for Split and Random, contradicted
   it. That exposed the problem but left all 20 errors.

## Prediction, cost and retention

Each policy starts with 294,912 paid reports over all
tasks. Live errors include that prefix. Scans count full
passes over the 32 candidate rows. Guard's cost counts the
prefix of Split it would use on its own. It opened 1,806
pools, including 128 scans that led to stopping on agreement.

| Policy | Extra reports | Scans | Wrong on extra reports | Live errors | Unseen errors |
|---|---:|---:|---:|---:|---:|
| Split | 36,864 | 36,864 | 1,324 | 33,780 | 610 |
| Random | 36,864 | 36,864 | 446 | 32,902 | 852 |
| Guard | 2,350 | 2,478 | 1,182 | 33,638 | 610 |
| Scratch Split | 36,864 | 36,864 | 3,024 | 47,825 | 836 |
| Scratch Random | 36,864 | 36,864 | 898 | 45,699 | 1,322 |

Split made more mistakes while asking. On the 1,794
solvable ties, 2,330 of its 7,176 purchased rows divided
the leaders against 720 for Random. Guard paid for only
those 2,330 on this subset.

A Search scan tallies 32 × 224 cached predictions including
masked entries. Each fixed policy computes 66,060,288
offer predictions and tallies 264,241,152 entries. Each
paid answer updates 224 counters. Scratch costs 16 times
as many candidate operations. A practical random policy
could skip the scans. Guard would compute 12,945,408 offer
predictions, tally 17,762,304 entries and update 526,400
counters. Opening a pool reads 256 frozen message bits
or 512 raw bits for Scratch. The offer cache adds 7,168
or 114,688 logical bits to [C109](../00109-recombine-detectors/README.md)
state, excluding masks, ordering, scratch space and logs.
The implementation shares predictions across eight task
trials. Extra question selection and updates took 1.51
and 1.47 CPU seconds for Split and Random and 2.77 and
2.74 for their Scratch counterparts, excluding preparation
and scoring.

**Signal check.** Split picked the intended pair 8,991
times. All 8,971 exact solutions did so. Over 18,874,368
single-message flips, Split missed 34,832 of 2,359,296
expected changes and added 28,496, including 20,672 on
other senders. Random missed 114,704 and added 110,352.
Every exact Split solution passed every flip. Old tables
and forecasts were unchanged, with 761 correct detectors
up to sign, 748 exact reader functions and 1,023 old errors.

These are new comparisons on previously studied tasks
with shared streams, known boundaries and reliable reports.
**Next test, untried.** When every candidate contradicts
practice, request a different input and compare with
spending the same budget on the current candidates. Include
the impossible tasks that still have a perfect fit.

## Reproduce

CPU, Python 3.12.3, NumPy 2.4.2. Plan `905c5b2e` preceded
code. With the pinned C107 and C109 archives, run
`make run verify OUT=/tmp/c110-new` from this directory.
[All 56 experiment tests](/home/user/data/research/column/exp_00110/tests-after.log)
passed before and after. Self-review by
[separate reconstruction](../dev/check_request_examples.py)
[verified all 147,456 paid questions](/home/user/data/research/column/exp_00110/verify.log)
and Guard's stopping decisions. A [repeat](/home/user/data/research/column/exp_00110/compare.log)
matched the scores, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00110/browser.log)
checked the controls at three widths and 184,320 trace
steps. At this source revision the separate shared smoke
target had the line-break issue documented in C109.

[Metrics](/home/user/data/research/column/exp_00110/metrics.log) · [CPU](/home/user/data/research/column/exp_00110/001_request_examples/resources.json) · [Source hashes](/home/user/data/research/column/exp_00110/source.sha256) · [Result hashes](/home/user/data/research/column/exp_00110/results.sha256)
