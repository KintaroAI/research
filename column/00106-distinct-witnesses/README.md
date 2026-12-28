# c/00106 · Do four different histories make a second derivation credible?

**Complete · 2026-12-28** · Source `c/00106` (`f73362f4`) · [Plan](../tasks/00097-distinct-witnesses.md) · [Runner](../dev/distinct_witnesses.py) · [Reproduce](Makefile)

**On one-bit walks, yes.** At 32 observations, requiring four
different wire histories blocked **49 and 44 wrong additions**
in the two fresh groups. It kept **all 788 and 833 right ones**.
Error on unseen rows rose by 0.026 and 0.024 percentage point.
Some unintended signals helped predict the next task.

**Waiting for the evidence helped.** Checking every eight
scenes and committing at the first success recovered **1,094
and 1,111 of 1,120** available pairs, without mistakes. It
matched the choices at 64 with 38–40% fewer discovery calls.
At equal cost it beat an even allocation by **0.989 and
0.945 point**, both short of the required point. On independently
redrawn scenes, early commitment locked in 41 and 47 mistakes.

[Inspect a rejected mistake and an accepted one](/home/user/data/research/column/exp_00106/001_distinct_witnesses/comparison.html) · [Scores](/home/user/data/research/column/exp_00106/001_distinct_witnesses/summary.json) · [Evidence](/home/user/data/research/column/exp_00106/001_distinct_witnesses/evidence.json)

## Same wires, one new check

Each [C86](../00086-shared-pairs/README.md) reader has two
circuits for the same four-input parity. Each circuit sends
two bits. If they group their inputs differently, the reader
can combine the bits to reconstruct a third grouping. This
is possible in 35 of the 48 frozen readers. The other 13
repeat a grouping. Four more bits come from two circuits
of a rival reader on disjoint inputs. Shuffle all eight wires.

Keep [C102](../00102-rival-messages/README.md)'s observations
and operations. The reader sees the wires and its two old
answers. It has no addresses, raw input values, rival answer,
flip locations or new labels. On each scene call each frozen
operation on all 28 wire pairs. Take one proposal from each
operation. Ignore fixed complements throughout.

- **Both** requires two different bits, each distinct from
  zero, every wire and both answers. Each needs a second
  derivation by the opposite operation on two disjoint wires.
  The first old operation on the proposed bits must reproduce
  its old answer. Take the first passing assignment.
- **Unique** accepts only when all of Both's assignments give
  the same two histories, allowing exchange.
- **Four** checks Unique's choice. For each bit, at least one
  second derivation must use four different histories across
  the two derivations. Every pair of these four wires must
  have agreed and differed. A failed check vetoes the addition.

Right means the two intended signals on **all 256 raw settings**
up to signs and exchange. Wrong includes any addition where
no such pair exists. This score never controls discovery.
All old circuits and their answers stayed intact.

## Fixed at 32 scenes

Each group has 1,536 reader streams. A uses fresh trials 48–79
on each of six layouts. B uses 80–111. Each walk flips one
of 24 inputs at a time. Blind randomly retains as many of
Unique's additions as Four within each layout. Its counts
are exact expectations rounded here. Held and live are errors
on unseen rows and during practice respectively.

| Walks | A right / wrong | A held | A live | B right / wrong | B held | B live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | 788 / 253 | 13.151% | 29.546% | 833 / 248 | 12.896% | 29.481% |
| Unique | 788 / 49 | 13.259% | 29.570% | 833 / 44 | 13.006% | 29.506% |
| Blind | 748.51 / 39.49 | 13.488% | 29.627% | 796.61 / 36.39 | 13.217% | 29.559% |
| Four | 788 / 0 | 13.285% | 29.576% | 833 / 0 | 13.029% | 29.511% |
| No extra | 0 / 0 | 17.760% | 30.700% | 0 / 0 | 17.760% | 30.700% |
| Supplied | 1,120 / 0 | 11.399% | 29.102% | 1,120 / 0 | 11.399% | 29.102% |

**Safety passed in each group.** Four removed every mistake,
kept every correct choice, recovered more than Blind and stayed
within 0.25 point of Both and Unique on held and live error.
Varying only the rival changed a frozen prediction on 0.235%
and 0.212% of held rows under Unique, zero under Four.
The predictive gain test missed. Both held and live errors
rose against Unique. Recovery of 70.36% and 74.38% missed
90% and held error exceeded supplied wiring by over one point.

In the viewer, choose **Find a rejected mistake** in group A.
On layout 8402, trial 66, reader 3, wires 0 and 4 supply the
first bit. Wires 2 and 6 corroborate it. At 32 the histories
repeat in pairs, 0 with 2 and 4 with 6. The second bit uses
1 and 4, so the rival signal on 4 cancels when restoring the
old answer. There is no missing pair here. Keeping the wrong
wiring still cuts held error on this stream from 24.12% to
23.25%. Across the two groups 88 of the 93 vetoes were on
readers with no missing pair. Of the 93, 89 restored the old
answer on the full domain.

## What the walks reveal

[After scoring](/home/user/data/research/column/exp_00106/mechanism.log),
Four accepted at **every** checkpoint where the home groupings
differed and at least three of the four home inputs had changed.
It accepted nowhere else. This holds across all 24,576 walk
decisions. The search never observes this count.

There is a simple explanation specific to signed parity.
On a one-bit walk, each parity changes exactly when one of
its inputs flips. Two histories therefore agree up to sign
exactly when they depend on the same subset of inputs that
have varied. Represent a signal by this subset. Combining
two signals removes inputs that occur twice.

A four-wire witness split two and two between families would
require matching subsets within each family, since the
families share no inputs. Four forbids these repeats. With
a three and one split, the lone wire must be constant, so
one derivation copies its partner and fails novelty. Each
surviving bit therefore comes from just one family. Two
distinct novel bits can restore the home answer only if
both come from home.

The [enumeration](/home/user/data/research/column/exp_00106/mechanism106.py)
checks all 256 subsets of changed inputs for each of the four
combinations of repeated or different groupings. Relabeling
the raw inputs covers every partition. In the 160 of 1,024
cases meeting the condition above, all eight surviving
assignments give the missing pair. In every other case Four
withholds. These are possible patterns, with unequal chances
of occurring on a walk.

## Who should wait?

**First** stops at the first acceptance by Unique. **Wait**
does so with Four. Both check every eight scenes through 64.
A reader that never accepts keeps its original routes. Two
controls spend exactly Wait's total calls, checking Four at
their assigned deadline. **Clock** rotates waits across the
other 31 streams of the same reader. **Pace** distributes time
as evenly as possible, giving 40 scenes to 1,426 readers in A
and 1,242 in B and 32 to the rest. Average every rotation
or uniform allocation exactly. These comparisons use other
streams' times. Wait uses only its own observations.

| Walks | A scenes | A right / wrong | A held | A live | B scenes | B right / wrong | B held | B live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 33.92 | 1,013 / 232 | 11.915% | 29.233% | 33.79 | 1,025 / 211 | 11.862% | 29.219% |
| Wait | 39.43 | 1,094 / 0 | 11.547% | 29.139% | 38.47 | 1,111 / 0 | 11.451% | 29.115% |
| Clock | 39.43 | 657.94 / 0 | 14.024% | 29.761% | 38.47 | 672.55 / 0 | 13.941% | 29.740% |
| Pace | 39.43 | 919.83 / 0 | 12.536% | 29.388% | 38.47 | 944.59 / 0 | 12.396% | 29.352% |
| Both 64 | 64.00 | 1,094 / 257 | 11.402% | 29.107% | 64.00 | 1,111 / 256 | 11.305% | 29.082% |
| Unique 64 | 64.00 | 1,094 / 5 | 11.544% | 29.139% | 64.00 | 1,111 / 0 | 11.451% | 29.115% |
| Four 64 | 64.00 | 1,094 / 0 | 11.547% | 29.139% | 64.00 | 1,111 / 0 | 11.451% | 29.115% |

Wait kept every correct choice by First. Of First's mistakes,
**81 and 86 became correct**. The other 151 and 125 became
refusals. Wait beat Clock by 2.476 and 2.490 held points and
beat both matched deadlines on each layout. Only the one-point
margin against Pace failed. Recovery exceeded 90%, held error
stayed within one point of supplied wiring and held and live
errors stayed within 0.25 point of Both and Unique at 64.
Call savings exceeded 20%.

The extra table won 18.92% and 19.22% of final selections
under Wait. On tasks requiring the missing grouping, held
error fell from 36.59% without it to 11.03% and 10.63%.
[Supplied wiring](../00091-crossed-pairs/README.md) uses known
addresses and reached 10.42%. In group A, Wait fixed
1,901,634,560 held predictions and broke 15,123,456 relative
to no extra, leaving 3,506,184,192 errors in 30,364,139,520
equally weighted answers.

## Redrawing all 24 inputs breaks the guarantee

| Independent | A right / wrong | A held | A live | B right / wrong | B held | B live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both 32 | 1,120 / 256 | 11.254% | 29.070% | 1,120 / 256 | 11.254% | 29.070% |
| Unique or Four 32 | 1,120 / 0 | 11.399% | 29.102% | 1,120 / 0 | 11.399% | 29.102% |
| First | 1,078 / 53 | 11.629% | 29.159% | 1,072 / 69 | 11.660% | 29.168% |
| Wait | 1,079 / 41 | 11.628% | 29.159% | 1,073 / 47 | 11.662% | 29.167% |
| Clock | 933.45 / 34.32 | 12.455% | 29.367% | 926.77 / 39.74 | 12.493% | 29.376% |
| Pace | 1,120 / 0 | 11.399% | 29.102% | 1,119.02 / 0 | 11.405% | 29.104% |

At 32, Unique made no mistakes to repair. Blind and Four tied
it and matched supplied wiring. Every wrong commitment by
Wait occurred at **eight scenes**. Independent inputs can
change together. All 88 mistakes had at least one accidental
linear dependence among the wires after removing signs, as
measured by comparing the observed binary rank to its full
value. Four distinct histories allow such coincidences.

Choose **Find a mistake Four accepts** on independent group A.
Layout 8401, trial 49, reader 6 accepts wires 0 and 4 for
its first bit at eight. At 16, a fresh check replaces them
with 0 and 5. Held error falls from 15.54% to 6.67%.
Wait has already stopped. A previous [C102](../00102-rival-messages/README.md)
stream also produced a false witness at 16.

Wait kept First's correct choices and made fewer mistakes,
exceeded 90% recovery, saved over 62% of calls and stayed
within one point of supplied wiring. It missed safety, both
one-point gains and the 0.25-point bound against Both at 64.
That bound against Unique at 64 passed only in A. Pace used
24 or 32 scenes and did better in both groups.

**Next test.** Keep the first choice provisional through a
fresh block. Compare checking its two derivations again with
simply choosing afresh at the same delayed deadline. Test on
mixed walks and redraws with no announcement of the change.

## Teaching and costs

Freeze wiring before feedback. Reuse [C102](../00102-rival-messages/README.md)'s
24 nonlinear tasks, with all 12,870 subsets of eight out of
16 rows per task. Practice in increasing row order using the
same rival draws. A correctness bit after each prediction
reveals the label for all tables. Select the least conflicted
table, breaking ties by Demand, Shuffled, then extra. A tied
entry uses the overall majority, then zero. Score the eight
unseen rows with all 16 rival inputs. Each pair of complementary
rival inputs gives the same signals. Totals count the eight
equally likely cases once. The audit enumerates all 16.
Only observations and shuffles are fresh. The counts reuse
circuits, voting problems and tasks.

Every 32-scene search receives 256 wire bits and 64 old
answers. It makes **1,792 proposal calls and 25,088 validation
calls**. It pays 70,784 comparisons and stores 4,424 binary
flags. Unique alone could omit 896 comparisons and 56 flags.
Each checkpoint examines 784 assignments and 840 disjoint
witnesses and scans 1,568 comparisons for equivalent messages.
Four adds 420 pair checks across 70 possible sets of four wires
and 840 witness checks. Matched controls pay the full cost.
These are logical counts. A local timer through 64 takes seven
bits and 784 choices plus refusal fit in ten. Flag counts
exclude both, temporary workspace and stored audit histories.

On walks Wait spends **50,870,400 and 49,633,920** proposal
and validation calls against 82,575,360 at 64. Its 60,560 and
59,088 reader scenes include 28,288 and 27,200 on searches
that never open. These are sums over readers, with no claim
of shorter wall time when all readers must finish together.
Waiting uses unlabeled observations and costs no practice
reports in this setup.

All discovery methods pay 13 teaching lookups per example
for eight wires, two operations and three four-entry tables.
A declined addition still computes both operations
on shuffled wires 0 and 1 and trains a third table excluded
from serving. Every such score matched no addition. Skipping
this unused work gives 10.99 and 11.06 mean lookups under
Wait, against six on the two old routes. Each table stores
four vote margins, one overall margin and a conflict count
in six one-byte values per practice subset.

## Reproduce and inspect

CPU only, Python 3.12.3 and NumPy 2.4.2. Plan `c0ae4b86`
preceded source `f73362f4`. Use the pinned C86 and C102
archives and two fresh directories from this folder.

```sh
export OUT=/tmp/c106-first REPEAT=/tmp/c106-repeat
make run verify
make run verify OUT="$REPEAT"
make compare test
```

All 48 tests passed [before](/home/user/data/research/column/exp_00106/test-before.log)
and [after](/home/user/data/research/column/exp_00106/test-after.log).
The [legacy import check](/home/user/data/research/column/exp_00106/topic-after.log)
ran separately. The [independent implementation](../dev/check_distinct_witnesses.py)
for self-review reconstructed every observation, flag, choice,
cost, gate and viewer record. It recovered C102's 819 walk and
1,120 independent successes at 32 and checked 4,464 active or
baseline voting problems and 4,152 disabled ones against C102.
Identical voting problems share computation. [CPU accounting](/home/user/data/research/column/exp_00106/001_distinct_witnesses/resources.json)
records 258.42 worker seconds for search including old controls
and 118.12 for teaching. The closed exam stayed sealed.

[Run](/home/user/data/research/column/exp_00106/run.log) · [Audit](/home/user/data/research/column/exp_00106/verify.log) · [Repeat](/home/user/data/research/column/exp_00106/repeat.log) · [Repeat audit](/home/user/data/research/column/exp_00106/repeat-verify.log) · [Exact comparison](/home/user/data/research/column/exp_00106/compare.log)

Summary, evidence and viewer matched byte for byte.
An [archive wrapper](/home/user/data/research/column/exp_00106/archive-note.log)
stopped after the archived comparison and audit. The remaining
checks completed separately.
[Offline Chromium](/home/user/data/research/column/exp_00106/archive-browser.log)
checked all four summaries at five widths and all 6,144
primary choices. [Report checks](/home/user/data/research/column/exp_00106/check-report.log)
recompute all three tables. See [the breakdown](/home/user/data/research/column/exp_00106/metrics.log)
for per-layout comparisons. Verify [source hashes](/home/user/data/research/column/exp_00106/source.sha256)
from the repository root and [result hashes](/home/user/data/research/column/exp_00106/results.sha256)
from the archive root.
