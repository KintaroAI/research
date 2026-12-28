# c/00102 · Can the old answer identify whose messages are useful?

**Complete · 2026-12-28** · Source `c/00102` (`74b98091`) · [Plan](../tasks/00093-rival-messages.md) · [Runner](../dev/rival_messages.py) · [Reproduce](Makefile)

**Yes, when both tasks supplied convincing candidates.** After
32 independent scenes, requiring two derivations found the
right pair of messages in **457 of 960** reader streams.
Also checking that the messages reconstructed the old answer
found **960 of 960**. Error on unseen inputs fell from **11.51%
to 6.67%** at identical search cost and with the same number of
new connections. The old-answer check alone reached 13.84%.

**Repeated wires fooled both checks.** Across all 48 readers,
withholding ambiguous additions prevented 256 mistakes and
recovered all 1,120 available pairs. That safeguard made the
wiring more reliable. It also raised held error slightly,
from 11.25% to 11.40%. Some unwanted messages helped the new
task. On one-bit walks even the safeguard accepted 53 wrong
connections. Neither walk test passed at 32 scenes.

[Try the two counterexamples](/home/user/data/research/column/exp_00102/001_rival_messages/comparison.html) · [Scores](/home/user/data/research/column/exp_00102/001_rival_messages/summary.json) · [Evidence](/home/user/data/research/column/exp_00102/001_rival_messages/evidence.json)

## Give the rival a second circuit

[C86](../00086-shared-pairs/README.md) learned two circuits
for each old four-input parity task. When their groupings differ,
the four incoming messages can supply a third grouping. In
[C97](../00097-distracting-wires/README.md) that grouping could
be identified by finding two ways to compute each new bit.
The two distracting wires came from a single circuit.

Keep the first six wires and add the second circuit of that
same distracting reader. Call each task’s four wires a family.
Each family uses four raw inputs, with no overlap between them.
Insert the new wires in two random slots while preserving
the shuffled order of the other six. Of the 48
readers, **30** have two different groupings on each side.
These form the main comparison. The wider test keeps all
48, including the 13 with no recoverable third grouping.
These categories were fixed from the earlier circuits. Only the
evaluator sees them.

On each scene a search gets eight unlabeled bits, the two
old answers on its own task and calls to its two frozen
operations. It gets no rival answer, addresses, raw inputs,
signs or new task feedback. The environment supplies a pair
of readers of the same task and permits reconnection.

Each operation tries all 28 unordered wire pairs. Consider
the 784 ways to take one proposal per operation. Both proposals
must have agreed and differed with zero, every incoming wire,
both old answers and each other. This rejects copies and
complements. All four rules use this novelty test. Take the
first qualifying assignment in shuffled order, or keep just
the original routes.

- **Twice** requires a second derivation of each bit, up to
  sign, using the other operation on two wires disjoint from the first pair.
  The two selected proposals can still share a wire.
- **Echo** requires the first old operation applied to the
  proposed bits to give its original answer or a fixed complement.
- **Both** requires both checks. This tests the value of Echo
  added to Twice.
- **Unique** accepts Both's choice only when every surviving
  assignment gives the same two histories, allowing a swap and
  fixed complements. This uses the existing comparisons.

## When both tasks can propose a new grouping

Suppose our four wires give the parities of **ab, cd, ac, bd**,
ignoring signs. Combining ab with ac gives bc. Combining cd
with bd gives bc again. The missing bits bc and ad restore
our original parity abcd. Now the other task can do exactly
the same thing on four unrelated inputs. Its proposal restores
the wrong parity.

After 32 independent scenes every choice by Twice among
these 30 readers followed the family of **shuffled wire zero**. Each
family can supply two distinct, novel proposals using that
wire. The first qualifying assignment takes both. All 503
errors used only rival wires. Echo alone admitted 829 wrong
choices, each mixing our signals with the rival's. All 829
restored the old answer on every input. In the viewer, use
**Find a rival that fools Twice** and change the rule to Both.

Each row below covers 480 reader streams at 32 observations.
The C97 group reuses trials 0–15 on each layout. Fresh uses
32–47 on the same networks. Independent scenes redraw all
24 inputs. Walks flip one random bit per step. The three
controls add a route only on Both's openings. Uniform averages
all 784 assignments exactly, including copies. Right and wrong
count Both's choices. Percentages are held error.

| Scenes | Draws | Right | Wrong | Twice | Echo | Uniform | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | C97 | 480 | 0 | 11.57% | 13.96% | 15.38% | 6.67% |
| Independent | Fresh | 480 | 0 | 11.44% | 13.73% | 15.38% | 6.67% |
| Walk | C97 | 347 | 2 | 11.77% | 13.85% | 15.39% | 9.09% |
| Walk | Fresh | 358 | 7 | 11.67% | 14.01% | 15.39% | 8.89% |

**Independent passed separately in each group.** The gain
over matched Twice ranged from 3.75 to 5.40 percentage points
across layouts and groups. Both matched supplied wiring at
6.67%. Just the two original routes gave 15.40%. For tasks
needing the missing grouping, error fell from 36.59% without
an addition to 24.92% with Twice and 10.42% with Both.

Across the two independent groups, Both used the new route
on 26.57% of the final selections.
Relative to the original routes it fixed 1,668,710,400 held
answers and lost 13,271,040, leaving 1,266,647,040 errors in
18,977,587,200 scored answers. Live error fell from 29.06%
with Twice to 27.79% with Both.

## When a copy looks like independent evidence

The [exhaustive check](/home/user/data/research/column/exp_00102/metrics.log)
tested all 784 assignments on all 256 raw inputs per reader.
Twice, Echo and Both count passing assignments **per reader**.
The last two columns count pairs of message histories after
ignoring order and signs. All 1,536 independent searches at
32 scenes reproduced these counts and the full-domain choices.

| Families with different groupings | Readers | Twice | Echo | Both | Pairs under Twice | Pairs under Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both families | 30 | 80 | 24 | 8 | 10 | 1 |
| Ours only | 5 | 40 | 40 | 8 | 3 | 1 |
| Rival only | 5 | 24 | 32 | 0 | 3 | 0 |
| Neither | 8 | 320 | 64 | 64 | 10 | 2 |

When each family repeats its grouping, a wrong connection
can satisfy both checks forever. Call our old signals u and
v and a rival signal d. Both **u XOR d** and **v XOR d** have
second derivations from the copies. Their parity is the right
old answer because d cancels. Taking the other rival signal
instead gives a second valid explanation. Neither supplies
the intended grouping.

Use **Find competing answers** in the viewer. On layout 8403,
stream 0, reader 1, Both takes wires 0 and 1, then 0 and 4.
With our four inputs fixed at 0000, changing the rival input
from 0000 to 0010 changes the messages from 00 to 11. The
reconstructed answer stays zero. Unique sees two possible
pairs and declines both.

### All readers at the same opportunities as Unique

Each row now has 768 streams, 560 with the missing pair
available. Right and wrong are Unique's choices.

| Scenes | Draws | Right | Wrong | Twice | Echo | Uniform | Unique |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | C97 | 560 | 0 | 14.89% | 16.65% | 17.74% | 11.40% |
| Independent | Fresh | 560 | 0 | 14.83% | 16.45% | 17.74% | 11.40% |
| Walk | C97 | 404 | 24 | 15.12% | 16.62% | 17.76% | 13.15% |
| Walk | Fresh | 415 | 29 | 15.08% | 16.68% | 17.76% | 13.02% |

**Independent passed in both groups.** The matched Twice
control reached 14.86% overall. Unique matched supplied
wiring. Both tests required intact old answers, no wrong
additions, 90% recovery, within one percentage point of
supplied wiring, two points better than every matched control
and a gain over Uniform on every layout. The wider test also
required preventing wrong additions.

### Let each rule choose its own openings

Pooling the two groups gives 1,536 streams per scene type.
Varies measures how often changing only the rival inputs
changes a frozen prediction on an unseen row.

| Scenes | Rule | Added | Right | Held error | Live error | Varies |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Independent | Twice | 1,536 | 541 | 15.13% | 30.17% | 4.58% |
| Independent | Echo | 1,536 | 167 | 16.32% | 30.36% | 3.94% |
| Independent | Both | 1,376 | 1,120 | 11.25% | 29.07% | 1.26% |
| Independent | Unique | 1,120 | 1,120 | 11.40% | 29.10% | 0.00% |
| Walk | Twice | 1,444 | 480 | 15.42% | 30.23% | 4.33% |
| Walk | Echo | 1,420 | 159 | 16.42% | 30.38% | 3.58% |
| Walk | Both | 1,076 | 819 | 12.97% | 29.50% | 1.22% |
| Walk | Unique | 872 | 819 | 13.08% | 29.53% | 0.24% |

The 256 independent additions Unique withheld were all
unnecessary. They still carried the old parity. On those
streams, allowing the extra table reduced held error from
24.12% to 23.25%. The safeguard saved calls and removed
sensitivity to the rival at the expense of that gain.

## Where a single surviving answer still failed

At 32 walk scenes Both missed coverage, safety and the
supplied-wiring margin in each group. Unique stopped 204 of
Both's 257 mistakes but missed the same criteria. Its gain
over matched Twice on reused walks was 1.98 points, short
of two. Of its 53 wrong additions, 46 came where a missing
pair was unavailable and 49 perfectly restored the old answer
on the full domain.

The table shows Unique over all readers at separate observation
windows. Only 32 was the primary decision.

| Scenes | Independent right | Wrong | Held error | Walk right | Wrong | Held error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 47 | 381 | 17.491% | 4 | 3 | 17.737% |
| 8 | 899 | 69 | 12.651% | 44 | 78 | 17.488% |
| 16 | 1,119 | 1 | 11.405% | 279 | 122 | 16.126% |
| 32 | 1,120 | 0 | 11.399% | 819 | 53 | 13.082% |
| 64 | 1,120 | 0 | 11.399% | 1,091 | 1 | 11.564% |
| 128 | 1,120 | 0 | 11.399% | 1,120 | 0 | 11.399% |

A [diagnostic after scoring](/home/user/data/research/column/exp_00102/mechanism.log)
found that every available pair on the walks was recovered
once at least three of our four inputs had varied by 32.
None of the other 301 was recovered. A wire that never
changed could also hide a rival explanation. At 64 one failure
remained on layout 8402, reader 3, fresh stream 41. All four
of our inputs had varied, but only one rival input had.

**Next test.** Require both derivations of each proposed bit
to use four different observed histories up to sign. Among
Unique's 32-step walk additions, all 819 correct pairs had
such witnesses and none of the 53 wrong pairs did. This is a
retrospective observation. It cannot help the missing coverage,
and the one independent mistake at 16 scenes also had four
distinct histories. Test on new draws before using it.

## Teaching, cost and limits

Freeze all connections before transfer. Repeat [C91](../00091-crossed-pairs/README.md)
with eight nonlinear rules for each of three partitions of
the relevant inputs. For each of 12,870 subsets of eight of
the 16 rows, present practice rows in increasing order. Use
C97's shared bank of four-bit rival draws, keeping both of
its rival messages unchanged. Each predicted answer earns
one correctness bit. Recover the label and update every
available four-entry table. Choose the least conflicted table
with ties favoring Demand, then Shuffled, then the extra.
A tied entry uses the overall majority, then zero. Correct
wiring requires the two missing signals on the entire domain,
allowing exchange and fixed complements. Only table entry
renamings that preserve all votes share evaluation work.

Freeze before testing the eight unseen rows with all 16
rival inputs. Reversing every rival bit preserves all pair
parities. Count each of the eight equally weighted settings
once. The independent audit uses all 16. Totals include a
factor of 784 for exact uniform averages, removed above.
Tasks, subsets, frozen circuits and practice draws are shared.
These counts measure paired effects on this construction.
The fresh trials vary observations and shuffles only.

Every matched search at 32 scenes paid for 256 incoming bits,
64 old answers, **1,792 proposal calls and 25,088 validation
calls**, plus 69,888 comparisons and 4,368 binary flags.
Each choice checked 840 possible witnesses, scanned 1,568
cross-operation comparisons for equivalent signals and examined
784 assignments. Twice alone could omit all validation calls.
With all branches evaluated, teaching takes six lookups per
example on the original routes. An addition raises that to
13 with four rival wires, two operations and an extra table.
That table stores four vote margins, an overall margin and a
conflict count, six one-byte values per practice subset.

There may be a cheaper validation for signed parity.
All 280 intended assignments shared one wire between the
two chosen pairs. That wire cancels. Calling the old
operation on the other two wires is already part of the
search. The recorded comparison passed for every Both
addition at 32 scenes. Restricting the search this way
remains untested.

## Reproduction and checks

CPU only, Python 3.12.3 and NumPy 2.4.2. Plan `7cbf4fbd`
preceded the source. From this folder with the pinned C86,
C91 and C97 archives, use two fresh directories.

```sh
export OUT=/tmp/c102-first REPEAT=/tmp/c102-repeat
make run verify
make run verify OUT="$REPEAT"
make compare test
```

All 40 tests passed [before](/home/user/data/research/column/exp_00102/test-before.log)
and [after](/home/user/data/research/column/exp_00102/test-after.log).
The legacy import check ran separately.
[Self-review](../dev/check_rival_messages.py) independently
reconstructed every history, decision, gate and 25,536
transfer score records using prefix intersections. It
recovered C91's two baselines and every C97 six-wire
transfer score. All old answers stayed intact. The closed
exam stayed sealed. The [CPU log](/home/user/data/research/column/exp_00102/001_rival_messages/resources.json)
records 188.43 worker seconds for search including C97 checks,
and 355.55 for transfer.

[Run](/home/user/data/research/column/exp_00102/run.log) · [Audit](/home/user/data/research/column/exp_00102/verify.log) · [Clean repeat](/home/user/data/research/column/exp_00102/repeat-clean.log) · [Repeat audit](/home/user/data/research/column/exp_00102/verify-clean.log) · [Exact comparison](/home/user/data/research/column/exp_00102/compare-clean.log)

The [first repeat wrapper](/home/user/data/research/column/exp_00102/replication-note.log)
exited 143 after writing the outputs. Those passed a separate
audit. A further uninterrupted repeat also matched evidence,
summary and viewer byte for byte. [Offline Chromium](/home/user/data/research/column/exp_00102/archive-browser.log)
checked all 48 summaries at five widths and 19,968 main-window
choices across the two scopes. [Report checks](/home/user/data/research/column/exp_00102/check-report.log)
recompute the five tables. Verify [source hashes](/home/user/data/research/column/exp_00102/source.sha256)
from the repository root and [result hashes](/home/user/data/research/column/exp_00102/results.sha256)
from the archive root.
