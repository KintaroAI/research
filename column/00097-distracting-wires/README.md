# c/00097 · Can a reader find useful connections among distracting wires?

**Complete · 2026-12-28** · Source `c/00097` (`b943076d`) · [Plan](../tasks/00088-distracting-wires.md) · [Runner](../dev/distracting_wires.py) · [Reproduce](Makefile)

**Yes, when each new signal had a second derivation from
disjoint wires.** After 32 independent scenes this recovered
**1,120/1,120** available message pairs with no wrong additions.
Error on unseen inputs fell from **17.76% to 11.40%**, matching
the supplied wiring in [C91](../00091-crossed-pairs/README.md).
The best matched control made 15.46% errors.

**Reconstructing the old answer was a weak check.** It found
369 pairs. All 1,167 wrong additions also reconstructed the
answer on every possible input. The same distractor can cancel
out of the old answer and still change what a new task learns.

On one-bit walks **802/1,120** pairs were recovered with zero
wrong additions. This failed the 32-scene test. Every decision
matched [C96](../00096-unfamiliar-messages/README.md) without
distractors. The limiting factor was still variation on the
four relevant inputs.

[Try changing only the distractors](/home/user/data/research/column/exp_00097/001_distracting_wires/comparison.html) · [Scores](/home/user/data/research/column/exp_00097/001_distracting_wires/summary.json) · [Signals, wiring and transfer evidence](/home/user/data/research/column/exp_00097/001_distracting_wires/evidence.json)

## What reached the search

[C86](../00086-shared-pairs/README.md) learned two frozen
circuits for the same four-input parity task. Each receives
two bits from its own senders. In 35 of 48 readers the two
circuits group the inputs differently. They can supply a
third pairing to a new task. In 13 the groupings coincide
and the missing information is unavailable.

Keep C96's four incoming wires and add the two messages
feeding the opposite Demand reader on the same ring. They
come from four disjoint raw inputs. Both are balanced and
independent of each other and of the task on the full domain.
Insert them in random slots while preserving C96's shuffled
order of the original wires. Only six wire values, the two
old answers and calls to the two old operations are available.
No wire origins, raw bits, signs, labels or upcoming tasks
enter discovery. The environment still supplies two readers
of the same task and permission to reconnect them.

Call each frozen operation on all 15 unordered wire pairs.
Take one proposal per operation, giving 225 assignments. Use
the first qualifying assignment in the shuffled order. If
none qualifies, keep only the two original routes.

- **Novel** requires each new bit to have both agreed and
  differed with every incoming wire, both answers and zero.
  The proposed bits must also have agreed and differed with
  each other. This rejects copies up to sign.
- **Echo** additionally requires that calling the first old
  reader on the two proposals reproduces its old answer,
  allowing a fixed complement.
- **Twice** adds a different condition to Novel. Each proposed
  bit must also occur, up to sign, when the other operation
  uses two wires disjoint from that bit's own pair. The two
  selected proposals can share a wire.
- **Both** requires all checks. This was the primary rule.

## Why the extra check matters

Consider old messages encoding the parities of **ab, cd, ac,
bd**, ignoring signs. Combining ab with ac gives bc. Combining
cd with bd gives bc again, on different wires. The same works
for ad. These two messages supply the missing partition.

Now combine a distracting bit x with ab and also with cd.
The two results still reconstruct abcd because x cancels.
For an example, open layout 8401, independent C96 stream 0,
reader 0 in the viewer. Echo chooses wires 0 and 1, then 0
and 5. On input 0000, changing the first distractor turns
the new bits from 01 to 10. The restored answer stays one.

[Enumeration after the run](/home/user/data/research/column/exp_00097/mechanism.log)
checked all 225 assignments on the full domain for each
reader. With different groupings, 152 passed Novel and
16 passed Echo. Eight of those 16 were correct. The other
eight shared a distractor. Twice retained exactly the eight
correct assignments. With identical groupings, 64 passed
Novel, 16 passed Echo and zero passed Twice. The rule takes
the first qualifying assignment, so these counts do not
give its choice probabilities.

## Transfer after 32 observations

Reuse C96's 16 streams on each layout and add 16 fresh
streams per scene type, with 128 observations apiece.
Independent scenes redraw 24 bits. Walks flip one random
bit at a time. Exclude old practice and test vectors on
that layout. The two groups share the same frozen networks.

The table pools both groups. Each scene type has 1,536
reader streams, including 416 with no missing pair available.
Correctness requires both intended signals up to exchange and
complements across all inputs. Variable counts the percentage
of held rows whose **final prediction** changed as we varied
only the two extra messages through all four possibilities.

| Scenes | Rule | Added | Correct | Held error | Live error | Variable |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Independent | Novel | 1,536 | 107 | 17.54% | 30.72% | 5.83% |
| Independent | Echo | 1,536 | 369 | 15.22% | 30.08% | 3.55% |
| Independent | Twice | 1,120 | 1,120 | 11.40% | 29.10% | 0.00% |
| Independent | Both | 1,120 | 1,120 | 11.40% | 29.10% | 0.00% |
| Walk | Novel | 1,527 | 105 | 17.49% | 30.71% | 5.67% |
| Walk | Echo | 1,414 | 296 | 15.68% | 30.19% | 3.32% |
| Walk | Twice | 802 | 802 | 13.21% | 29.56% | 0.00% |
| Walk | Both | 802 | 802 | 13.21% | 29.56% | 0.00% |

A wrong pair could still help. Among the 751 independent
streams where Echo missed an available pair, error averaged
14.97% against 15.40% for the original routes alone. On
the 416 where the two groupings coincided it fell from
24.12% to 23.24%. The extra table could exploit information
about the old answer without learning the desired two bits.

### Same openings for all controls

Here Novel, Echo and Uniform may add only when Both does.
Uniform averages all 225 assignments exactly. All four methods
pay for identical search, additions and readout opportunities.
Each group has 560 available pairs. Percentages are held error.

| Scenes | Streams | Both recovered | Novel | Echo | Uniform | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Independent | C96 | 560 | 17.32% | 15.55% | 17.16% | 11.40% |
| Independent | Fresh | 560 | 17.25% | 15.37% | 17.16% | 11.40% |
| Walk | C96 | 404 | 17.17% | 15.86% | 17.33% | 13.17% |
| Walk | Fresh | 398 | 17.32% | 16.02% | 17.33% | 13.24% |

**Independent passed in both groups.** Require no wrong
additions, 90% recovery, at most one percentage point behind
the supplied 11.40%, at least two points better than each
matched control and a gain over Uniform on all six layouts.
All old answers stayed intact. Walks missed recovery and the
supplied-wiring limit in each group. The gains over Uniform
by layout ranged from 2.96 to 7.90 points on independent
scenes and 1.79 to 5.99 points on walks.

Both and Twice made identical choices at 32. Only the two
shortest windows ever differed. The test gives no reason
to pay for Echo at 32 under these conditions.

## How long to observe

These are separate decisions at each window. No decision
uses later scenes. Errors are for Both.

| Scenes | Independent right | Wrong | Held error | Walk right | Wrong | Held error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 114 | 199 | 17.105% | 4 | 0 | 17.737% |
| 8 | 1,010 | 54 | 12.019% | 42 | 0 | 17.522% |
| 16 | 1,119 | 1 | 11.405% | 275 | 0 | 16.198% |
| 32 | 1,120 | 0 | 11.399% | 802 | 0 | 13.205% |
| 64 | 1,120 | 0 | 11.399% | 1,085 | 0 | 11.598% |
| 128 | 1,120 | 0 | 11.399% | 1,120 | 0 | 11.399% |

The one failure at 16 independent scenes was layout 8602,
stream 13, reader 7. At short windows unrelated signals can
appear equivalent. Across successive windows on independent
scenes, two correct choices even gave way to a wrong choice
or silence. Freezing on the first apparent success is risky.

On walks an extra wire can change only in isolation. Any
proposal containing that wire changes too, while a disjoint
pair stays fixed. That rules out a second derivation. If the
wire never changes, combining it with another wire produces
a copy or complement, which fails novelty. A genuine missing
signal has disjoint derivations from the four original wires.
It cannot be confused with a varying extra wire because
that wire changes alone.

This retrospective explanation relies on signed XOR operations
and disjoint supports. It matched the four-wire choices
on all **9,216** walk decisions, including silence. An available pair appeared once at least three
of the four relevant inputs had varied. Both walk groups passed
at 64 scenes as a diagnostic. The 32-scene failure stands.

## How transfer was measured

Freeze the wiring before any new feedback. Repeat C91's
24 functions, eight nonlinear rules for each of three
partitions of the four target inputs. On each of 12,870
subsets present eight distinct rows in binary order. Vary
the four extra raw bits independently on every training
example. The same bank of draws serves all methods, tasks
and layouts. It supplies one realization per subset.

Predict, then get one correctness bit. Recover the label
and update all available four-entry tables. Use the table
with the fewest conflicting votes, preferring Demand, then
Shuffled, then the extra table. A tied entry uses the overall
majority, then zero. Freeze before testing the remaining
eight rows. All 16 extra raw settings yield four copies
of each of four message values. Score each value once.

Each group and scene type therefore measures 7,591,034,880
held answers. These reuse subsets, 24 functions, observation
histories, six layouts and one bank of distractor draws.
They are not independent samples. Results use a factor of
225 for exact random-control averages. Only equivalent votes
under a fixed renaming of table entries share computation.

On independent scenes the extra route from Both won on
19.37% of all practice subsets. On tasks where the missing
pair was needed, held error fell from 36.59% without an
addition to 10.42%. Across all tasks it fixed 973,414,400
held answers and lost 7,741,440 relative to no addition.
On walks it won 13.87% of the time and missed 17.85% of
answers on tasks needing the missing pair.

## Work and limits

Each 32-scene search has six incoming messages and two old
answers per scene. It pays for **960 proposal calls and
7,200 validation calls**, 23,040 comparisons and 1,440
agreement and disagreement flags. The second derivations
reuse cross-operation comparisons. At each decision check
180 possible witnesses and 225 ordered assignments. Twice
alone could omit the 7,200 validation calls and 450 flags.
That saving follows from the operation counts. All matched
methods actually ran every check.

With all branches evaluated, each teaching example needs
six lookups for the original four messages and two readouts.
An active third route raises that to eleven including the
two distractor messages, two reused operations and one
extra readout. The extra readout has four vote margins and
a conflict count. The discovery cost is large relative to
eight reports. [CPU measurements](/home/user/data/research/column/exp_00097/001_distracting_wires/resources.json)
include 100.09 worker seconds for discovery with its C96
checks and 82.44 for evaluating 315 distinct voting problems.

**Next test.** Offer all four messages from two different
groupings of the opposite reader. That unrelated computation
can then have its own second derivations. Test whether Echo
becomes useful in separating the two families. This proposal
would remove the present advantage that each distractor is
the only wire carrying its particular input pair.

## Reproduction and checks

CPU, Python 3.12.3 and NumPy 2.4.2. Plan `72b2a28a`
preceded the source. From this folder with pinned C86, C91
and C96 archives, use two new directories.

```sh
export OUT=/tmp/c97-first REPEAT=/tmp/c97-repeat
make run verify
make run verify OUT="$REPEAT"
make compare test
```

The [31 tests](/home/user/data/research/column/exp_00097/test-after.log)
passed before and after. The legacy import check ran separately.
[Self-review](../dev/check_distracting_wires.py) independently
rebuilt the frozen starts, six-wire histories, signed comparisons
and vote counts at each training prefix, including all 7,560
transfer score records. It reproduced C91's Select and Cross
on every task and C96's four-wire choices on reused streams.
The closed exam stayed sealed.

[Run](/home/user/data/research/column/exp_00097/run.log) · [Audit](/home/user/data/research/column/exp_00097/verify.log) · [Repeat](/home/user/data/research/column/exp_00097/repeat.log) · [Repeat audit](/home/user/data/research/column/exp_00097/verify-repeat.log) · [Exact comparison](/home/user/data/research/column/exp_00097/compare.log)

Evidence, summary and viewer matched byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00097/archive-browser.log)
checked all 24 summaries at five widths and all 12,288
primary rule choices at desktop width. The
[report check](/home/user/data/research/column/exp_00097/check-report.log)
recomputes all three tables. Inspect [details by group](/home/user/data/research/column/exp_00097/metrics.log)
and [assignment checks](/home/user/data/research/column/exp_00097/mechanism.log).
Verify [source hashes](/home/user/data/research/column/exp_00097/source.sha256)
from the repository root and [result hashes](/home/user/data/research/column/exp_00097/results.sha256)
from the archive root.
