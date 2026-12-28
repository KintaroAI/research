# c/00108 · Should a reader keep its first explanation for one more block?

**Complete · 2026-12-28** · Source `c/00108` (`80a227d1`) · [Plan](../tasks/00099-provisional-wires.md) · [Runner](../dev/provisional_wires.py) · [Reproduce](Makefile)

**Choose afresh after the extra block.** When independent
scenes gave way to a one-bit walk, eight more observations
cut wrong connections from **142 to 19** in group A and
**153 to 24** in B. Requiring the first explanation to hold
up at that same deadline prevented four and three more
mistakes. It also discarded **138 and 166 correct choices**.
Error on unseen rows rose by 0.392 and 0.471 percentage point.

Even when the first choice was right, one of its supporting
wire pairs could be wrong. In 31 and 39 cases, choosing
afresh kept the exact same wires by accepting better evidence
for them. Confirmation discarded the connections.

[Inspect the two failure modes](/home/user/data/research/column/exp_00108/001_provisional_wires/comparison.html) · [Scores](/home/user/data/research/column/exp_00108/001_provisional_wires/summary.json) · [Evidence](/home/user/data/research/column/exp_00108/001_provisional_wires/evidence.json)

## A hidden change in what varies

Each reader has two frozen [C86](../00086-shared-pairs/README.md)
circuits for the same four-input parity. Each sends two bits.
If their groupings differ, the missing third grouping can
help on a new task. Mix these four signals with four wires from
a rival task on disjoint inputs. Shuffle all eight. Give the
reader its two old answers and access to its two operations.
Keep raw inputs, addresses, rival answers and labels hidden.

[C106](../00106-distinct-witnesses/README.md)'s Four rule
checks every eight scenes. Each operation tries all 28 wire
pairs. Take two novel bits, one per operation, that together
restore the old answer. Both must differ from a constant,
every wire, both old answers and each other, even up to sign.
Each bit needs a second derivation
by the opposite operation on two other wires. All passing
pairs must agree up to sign and exchange. For the first such
pair, each bit must have a witness using four distinct wire
histories across its two derivations. Ignore fixed complements.
C106's early commitments were safe on one-bit walks. They
failed on some independently redrawn scenes.

Here the reader gets **no cue or reset** when the source
changes. Start with a random 24-bit scene. Draw a duration
uniformly from 3 through 15 scenes including the first.

- **Settle**, the primary test, redraws all bits independently
  for that duration, then flips one bit per transition. A
  coincidence may persist if the walk leaves it unchallenged.
- **Scatter** starts with single flips and switches to
  independent redraws. Pair the orders by sharing the initial
  scene, duration, random sources and wire shuffle.

A uses fresh trials 112–175 on each of six layouts, B uses
176–239. Each order and group has 3,072 reader streams.
In 2,240 a third grouping is available. The remaining 832
repeat an old grouping. Only the evaluator knows which.

## One provisional choice

- **Instant** accepts the first Four choice through scene 64.
  Waiting eight scenes and keeping this choice unchanged
  gives the same predictions because teaching starts later.
- **Fresh** triggers at that same first choice. Take eight
  more scenes, then use Four on the entire history. Commit
  once or decline.
- **Confirm** records the two chosen wire pairs and the first
  qualifying witness for each. At Fresh's deadline require a
  current Four choice, both recorded witnesses and recovery
  of the old answer. Each stored claim must keep its original
  sign. If all hold, keep the initial choice. Otherwise decline.

Without a first choice all three stop at 64. A trigger at 64
allows Fresh and Confirm through 72. No retries. The extra
block is always over by 72 and its deadline always follows
the switch in this design. The reader only sees the signals.

**Minimum** accepts the first Four choice at 16 or later
through 64. This cheaper control skips C106's unreliable
early decisions. Fixed uses a single deadline. Blind keeps
a uniform random subset of Fresh's choices, matching Confirm's
count in each layout. Same uses Fresh's wiring exactly where
Confirm accepts. Fractional counts show exact expectations
rounded here. [Supplied](../00091-crossed-pairs/README.md)
uses known addresses.

## Redraws followed by a walk

Scenes are means including searches that never open. Right
and wrong count additions. Right requires both intended bits
across all 256 joint raw settings up to signs and exchange.
Any addition on an unavailable route is wrong. Held and live
are errors on unseen rows and during practice, respectively.

| Settle | A scenes | A right / wrong | A held | A live | B scenes | B right / wrong | B held | B live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Instant | 26.16 | 2,100 / 142 | 11.793% | 29.201% | 25.98 | 2,084 / 153 | 11.839% | 29.212% |
| Fresh | 32.00 | 2,207 / 19 | 11.492% | 29.125% | 31.81 | 2,210 / 24 | 11.484% | 29.123% |
| Confirm | 32.00 | 2,069 / 15 | 11.884% | 29.224% | 31.81 | 2,044 / 21 | 11.955% | 29.242% |
| Same | 32.00 | 2,069 / 15 | 11.884% | 29.224% | 31.81 | 2,044 / 21 | 11.955% | 29.242% |
| Blind | 32.00 | 2,066.14 / 17.86 | 11.892% | 29.226% | 31.81 | 2,042.86 / 22.14 | 11.958% | 29.242% |
| Minimum | 30.25 | 2,208 / 31 | 11.489% | 29.124% | 30.14 | 2,203 / 33 | 11.503% | 29.128% |
| Fixed 16 | 16.00 | 1,948 / 31 | 12.227% | 29.310% | 16.00 | 2,003 / 31 | 12.071% | 29.271% |
| Fixed 64 | 64.00 | 2,239 / 0 | 11.402% | 29.103% | 64.00 | 2,236 / 0 | 11.411% | 29.105% |
| No extra | 0.00 | 0 / 0 | 17.760% | 30.700% | 0.00 | 0 / 0 | 17.760% | 30.700% |
| Supplied | 0.00 | 2,240 / 0 | 11.399% | 29.102% | 0.00 | 2,240 / 0 | 11.399% | 29.102% |

**Confirmation missed both tests in each group.** It kept
92.37% and 91.25% coverage, beat Blind in recoveries, stayed
within one held point of supplied wiring and saved at least
20% of calls against 64. It admitted mistakes and lost correct
choices. Held error exceeded both Fresh and Minimum by more
than the allowed 0.25 point. Live error rose too, by less
than that margin. Neither group achieved the required
0.25-point held gain with no live increase.

Fresh beat Instant on held error on every layout. Its gain
was 0.301 and 0.355 point overall. **Minimum was competitive.**
It used fewer calls and had 0.003 point lower held error in A
and 0.020 point higher in B. It did make 12 and nine more
wrong additions than Fresh. Fresh declined 16 of Instant's
mistakes in A and two in B. It also declined one correct
first choice in B.

### A bad witness can veto a good connection

Fresh corrected 107 and 127 wrong first choices. Confirm
discarded **all** of those corrections. Its other 31 and
39 lost recoveries kept the same physical assignment under
Instant and Fresh. In [the frozen records](/home/user/data/research/column/exp_00108/mechanism.log),
every confirmation that served used exactly the same wires
as Fresh. Thus Same matched Confirm. All differences came
from refusing additions. Even on the seven wrong additions
that Confirm vetoed, it left a net 252,088 more errors in
138,378,240 held predictions. A signal that misses the intended
grouping can still help the new task.

Choose **Find a lost correction** in Settle A. Layout 8401,
trial 115, reader 2 correctly pairs wires 0 and 3 for the
first bit and 0 and 7 for the second at scene eight. Wires
2 and 7 support the first choice, 2 and 3 the second.
Both witnesses fail on scene nine. The proposed bits still
work. Wires **5 and 7** and **3 and 5** corroborate them.
Fresh keeps the pair at 16. Confirm declines and held error
rises from 6.67% to 15.40% on this reader stream.

An [evaluation after scoring](/home/user/data/research/column/exp_00108/support.log)
compared the raw input sets underlying all initial witnesses.
Combining two signed parities cancels inputs present in both.
Equal remaining sets give identical bits up to sign. All 70
of these lost choices already had genuine witnesses for both
bits at the first decision. Remembering just the first
supporting explanation made shuffled order matter.

### A false explanation can survive

In Settle A choose **Find a surviving mistake**. Reader 6
on layout 8401, trial 124 gets three independent scenes.
It first accepts at 16. Both witnesses and the old answer
still agree through 24. Neither witness works on all inputs.

Across the two groups every one of the 36 wrong confirmations
had only single flips during the extra block. In 35 at least
one witness was false on the full domain. In 16 the proposed
bits failed the old-answer test on the full domain. Fifteen
had both failures. Every wrong confirmation encountered
a contradiction by scene 64 in the longer recorded traces.
Stopped readers had no access to that later evidence.

## Walk followed by redraws

| Scatter | A scenes | A right / wrong | A held | A live | B scenes | B right / wrong | B held | B live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Instant | 28.62 | 2,126 / 120 | 11.724% | 29.185% | 28.80 | 2,124 / 119 | 11.727% | 29.184% |
| Fresh | 34.47 | 2,239 / 0 | 11.402% | 29.103% | 34.64 | 2,239 / 0 | 11.402% | 29.103% |
| Confirm | 34.47 | 2,099 / 0 | 11.800% | 29.203% | 34.64 | 2,102 / 0 | 11.791% | 29.200% |
| Same | 34.47 | 2,099 / 0 | 11.800% | 29.203% | 34.64 | 2,102 / 0 | 11.791% | 29.200% |
| Blind | 34.47 | 2,099 / 0 | 11.800% | 29.203% | 34.64 | 2,102 / 0 | 11.791% | 29.201% |
| Minimum | 29.81 | 2,207 / 33 | 11.492% | 29.125% | 29.86 | 2,208 / 32 | 11.488% | 29.124% |
| Fixed 16 | 16.00 | 1,896 / 33 | 12.375% | 29.347% | 16.00 | 1,881 / 32 | 12.417% | 29.358% |
| Fixed 64 | 64.00 | 2,240 / 0 | 11.399% | 29.102% | 64.00 | 2,240 / 0 | 11.399% | 29.102% |
| No extra | 0.00 | 0 / 0 | 17.760% | 30.700% | 0.00 | 0 / 0 | 17.760% | 30.700% |
| Supplied | 0.00 | 2,240 / 0 | 11.399% | 29.102% | 0.00 | 2,240 / 0 | 11.399% | 29.102% |

Here Fresh made no mistakes, so additional prevention was
untested. Confirm discarded 140 and 137 correct choices and
tied Blind on recoveries. It again met coverage, the supplied
margin and call savings. It failed the held bounds against
Fresh and Minimum and the predictive gain test. All 33 and
32 mistakes by Minimum occurred at scene 16.

**Next test.** Compare the fresh choice to a simple deadline
around 32 at the same total cost. Move the hidden switch later
as well as earlier than that deadline. Present results cannot
show that a locally triggered delay earns its cost when a
single deadline gets as much evidence on average.

## Teaching, costs and limits

All old answers stayed intact. Freeze the new wiring before
the first correctness report. Repeat [C102](../00102-rival-messages/README.md)'s
24 nonlinear tasks and all 12,870 practice subsets of eight
of the 16 home inputs. Visit rows in increasing order using
the same rival draws. After each forecast a correctness bit
reveals the answer for all tables. Use the least conflicted
table with ties favoring Demand, Shuffled, then extra. A tied
entry uses overall majority, then zero.

Freeze before scoring the eight unseen rows across all 16
rival settings. Complementing all four rival inputs preserves
the messages, so totals use eight equally weighted cases.
The audit checks all 16. In Settle A, Fresh fixed 3,841,482,464
held predictions and lost 34,992,636 relative to no extra.
It left 6,978,900,764 errors in 60,728,279,040 scores.
Only streams and shuffles are fresh. These comparisons reuse
48 frozen readers, practice draws and tasks.

On Settle tasks requiring the missing grouping, Fresh had
10.80% and 10.77% held error against 12.42% and 12.71% for
Confirm. The extra table won 19.14% and 19.17% of final
selections under Fresh, 17.93% and 17.73% under Confirm.
Varying the rival alone changed a held prediction on 0.023%
and 0.030% of rows for Fresh, 0.019% and 0.026% for Confirm.

Every search pays for eight wires, two answers, 56 proposals,
784 validations and 2,212 comparisons per scene. At each check
it scans 1,568 comparisons, 784 assignments, 420 checks across
quartets of wires and 1,680 witness checks. Fresh and Confirm
pay for identical observations, assignments and calls.
Confirm stores four five-bit pair indices while waiting. It
can record them during the existing scans. At the deadline
it checks three stored relationships using cumulative flags.
That adds 6,726 and 6,711 checks in Settle. The underlying
search takes 4,424 bits for comparisons. A local clock through
72 takes seven bits. Fresh needs a pending bit. Confirm can
encode this with a spare index. Both can store a final
choice or refusal in ten bits. Logical counts exclude
temporary workspace and stored audit histories.

Settle used **82,575,360 and 82,078,080** proposal and
validation calls for Fresh and Confirm, 5.78% and 5.52%
above Minimum. Of their 98,304 and 97,712 reader scenes,
55,800 and 56,280 went to searches that Confirm ended
without an addition. Scatter
used 88,945,920 and 89,396,160 calls, 15.63% and 16.01%
above Minimum. Fixed 64 costs 165,150,720 per group. These
counts sum over readers. Discovery gets unlabeled observations
and delays no paid practice examples here.

All discovery methods pay 13 teaching lookups per example for
eight wires, two operations and three four-entry tables. After
a refusal the extra operations use shuffled wires 0 and 1.
Their table still trains but cannot serve. Every such score
matched no addition. Skipping this work takes six lookups on
refusals. Average cost in Settle falls to 11.07 and 11.09
under Fresh, 10.75 and 10.71 under Confirm. Each table stores
six one-byte values per practice subset.

## Reproduction and self-review

CPU only, four workers, Python 3.12.3 and NumPy 2.4.2.
Plan `db94a0f5` preceded source `80a227d1`. From this directory
with the pinned C86, C102 and C106 archives use fresh paths.

```sh
export OUT=/tmp/c108-first REPEAT=/tmp/c108-repeat
make run verify
make run verify OUT="$REPEAT"
make compare test
```

All 56 unit tests passed [before](/home/user/data/research/column/exp_00108/test-before.log)
and [after](/home/user/data/research/column/exp_00108/test-after.log).
The [legacy import check](/home/user/data/research/column/exp_00108/topic-after.log)
ran separately. The [independent implementation](../dev/check_provisional_wires.py)
reconstructed the paired scenes, decisions, costs, controls
and thresholds. It checked earlier C106 trials 48 and 80 on
each layout and source, and 4,560 voting problems plus 4,152
disabled ones against C102. Identical voting problems share
computation. [CPU accounting](/home/user/data/research/column/exp_00108/001_provisional_wires/resources.json)
records 450.68 worker seconds for search including controls
and 111.99 for voting. The closed exam stayed sealed.

[Run](/home/user/data/research/column/exp_00108/run.log) · [Audit](/home/user/data/research/column/exp_00108/verify.log) · [Repeat](/home/user/data/research/column/exp_00108/repeat.log) · [Repeat audit](/home/user/data/research/column/exp_00108/repeat-verify.log) · [Exact comparison](/home/user/data/research/column/exp_00108/compare.log)

Summary, viewer and evidence matched byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00108/archive-browser.log)
checked four summaries at five widths and all 12,288 reader
streams. [Report checks](/home/user/data/research/column/exp_00108/check-report.log)
recompute both tables. The [breakdown](/home/user/data/research/column/exp_00108/metrics.log)
includes every transition and per-layout error differences.
Verify [source hashes](/home/user/data/research/column/exp_00108/source.sha256)
from the repository root and [result hashes](/home/user/data/research/column/exp_00108/results.sha256)
from the archive root.
