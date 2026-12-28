# c/00090 · Can readers organize nonlinear senders from scratch?

**Complete · 2026-12-28** · Source `c/00090` (`b5e722ff`) · [Plan](../tasks/00081-hidden-logic.md) · [Runner](../dev/hidden_logic.py) · [Reproduce](Makefile)

**Yes on eight of twelve layouts.** Starting both layers empty,
readers that counted demand for pairs solved **87 of 96** tasks.
Shuffling the same replies solved **24**. Demand found the only
viable grouping for all 88 readers that had identified their
four inputs. Eight readers missed inputs. One more relied on a
correct default for an unseen combination.

**The full test failed.** Every layout had to pass. A direct
four-input table solved **88** tasks and made 14,941 live
mistakes against Demand's 26,405. Demand made fewer frozen
mistakes, 956 against 1,044. All of that difference came
from readers with the wrong inputs.

[Inspect each reader, its teacher and all 16 answers](/home/user/data/research/column/exp_00090/001_hidden_logic/comparison.html) · [Scores](/home/user/data/research/column/exp_00090/001_hidden_logic/summary.json) · [Practice and probes](/home/user/data/research/column/exp_00090/001_hidden_logic/evidence.json)

## Why grouping matters here

[C86](../00086-shared-pairs/README.md) learned both layers from
scratch using upper correctness alone. For its four-bit parity
targets every way of grouping four inputs into two pairs worked.
Keep the [same learner](../dev/shared_pairs.py), raw scenes,
addresses and lotteries on those six layouts. Add six fresh
layouts. Change only the hidden lower functions.

Eight of 24 fair raw bits lie on a hidden ring. For each adjacent
pair, independently choose one of its four input patterns and
a sign. Output a bit indicating that pattern, optionally inverted.
This draws uniformly from the eight two-input functions with a
single rare output. For example, one sender might answer one
only on 01. Each reader's answer is the XOR of two hidden
senders two positions apart. Shuffle reader addresses.

**Every target had exactly one decomposition up to sender signs.**
On the four true inputs, check all 16 assignments. For each
of three partitions, try every pair of binary tables and any
upper table. This gives 3 × 16³ = 12,288 implementations including
constants and rules that ignore inputs. Fix the pair order to
avoid counting a wire exchange twice. Just four implementations
worked per target, differing by sender complements with matching
changes in the reader table. The same enumeration gives 12 for
parity, or three after removing signs.

## What the network knows

Start randomly, then flip one uniformly chosen raw position at
each of 1,023 steps. Each reader guesses before receiving one
correctness bit. Its guess and that bit reveal its answer.
There are no lower labels, pretrained readers, supplied routes
or flip indices. Readers can see every raw position in discovery.
They know the stages, arities and candidate class. **Teaching a
sender from a change in the upper answer assumes the XOR
relation.** Only one raw bit changes and the intended pairs are
disjoint. The reader still has to learn its output table.

1. Through **256**, count co-occurring changes of each raw bit
   and each reader's answer. Keep the four highest counts per
   reader, breaking ties by lower raw position.
2. Request all six pairs of the quartet. Each replies with the
   number of requesting readers. **Demand** prefers the grouping
   with the largest smaller count, then the largest sum. Use
   a fixed random order for ties. On the intact ring this favors
   the adjacent pairs, with counts 3 and 3. Merge identical
   selected pairs. The first subscriber by address teaches.
3. Through **512**, give each sender one bit per scene saying
   whether its teacher's answer changed. When the sender's pair
   changes, count mismatches for each of five genuine two-input
   rules up to complement, including XOR. Freeze the least
   mistakes in fixed tie order. Orient its table to output zero
   on the pair's scene 256 pattern.
4. Through **1,024**, compute each sender once per scene. Each
   reader votes for its answer at one of four message patterns.
   Use the majority so far. Ties and early guesses give zero.

**Shuffled** permutes the six replies independently at each
reader and still merges pairs. **Copies** uses Demand's choices
with private copies taught by their own readers. **Private**
takes each reader's first random grouping without consulting
counts and keeps private senders. **Direct** starts a 16-entry
table over the discovered quartet at 257, giving it 256 extra
scenes of output practice. All receive the same upper feedback
budget.

## Which readers succeeded?

A solved reader needs the correct support, all output table
entries visited and all 16 answers correct. If the selected
inputs differ, also check every assignment on the union of
selected and true inputs. Frozen errors count 512 independent
recipient scenes per layout. Each group has 48 readers, 24,576
frozen answers and 49,152 live guesses.

| Method | Reused solved | Frozen errors | Live errors | Fresh solved | Frozen errors | Live errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Demand | 41 | 729 | 12,970 | 46 | 227 | 13,435 |
| Shuffled | 10 | 6,274 | 17,464 | 14 | 5,550 | 17,997 |
| Private | 16 | 4,832 | 16,408 | 17 | 4,827 | 17,500 |
| Copies | 41 | 729 | 12,970 | 46 | 227 | 13,435 |
| Direct | 42 | 791 | 7,381 | 46 | 253 | 7,560 |

Demand beat Shuffled on both prespecified measures in both
groups. Copies matched Demand on every live, frozen and donor
answer. The benefit came from choosing the grouping. Merging
the resulting senders saved work.

| Layout | Correct quartets | Demand solved | Demand errors | Shuffled solved | Direct solved | Demand senders | Shuffled senders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8401 | 8 | 8 | 0 | 0 | 8 | 8 | 13 |
| 8402 | 6 | 6 | 244 | 1 | 6 | 9 | 15 |
| 8403 | 8 | 8 | 0 | 3 | 8 | 8 | 10 |
| 8404 | 8 | 8 | 0 | 2 | 8 | 8 | 13 |
| 8601 | 4 | 4 | 485 | 1 | 4 | 8 | 14 |
| 8602 | 8 | 7 | 0 | 3 | 8 | 8 | 8 |
| 9001 | 8 | 8 | 0 | 2 | 8 | 8 | 12 |
| 9002 | 8 | 8 | 0 | 3 | 8 | 8 | 13 |
| 9003 | 6 | 6 | 227 | 0 | 6 | 8 | 12 |
| 9004 | 8 | 8 | 0 | 4 | 8 | 8 | 13 |
| 9005 | 8 | 8 | 0 | 2 | 8 | 8 | 12 |
| 9006 | 8 | 8 | 0 | 3 | 8 | 8 | 13 |

### Where the failures began

- **Discovery.** Every method missed the same eight quartets.
  After 64, 128 and 192 scenes, 19, 54 and 81 readers had
  observed answer changes for all four positions. The provisional
  rankings got 22, 61 and 85 right, including lucky ties.
  At both 255 and 256, 88 had evidence for all four and the
  same 88 were correct.
- **Grouping.** Of the 88 correct quartets, Demand and Copies
  grouped all 88 correctly. Shuffled chose 56 impossible
  groupings and Private chose 54. C86's tied eight-sender
  alternative on 8602 now solved just three tasks.
- **Sender rules.** Demand selected 97 senders across all
  layouts. Of these, 92 were true ring pairs and all 92 learned
  the true function up to sign. At 288, 320 and 384 scenes,
  51, 82 and 92 had uniquely identified it. All retained that
  distinction at 511 and 512. The two final ties were outside
  the ring. Of the 92, 45 inverted the hidden sign, giving
  23,040 literal errors out of 47,104 and zero after sign
  adjustment. Five selected pairs had no hidden counterpart.
- **Reader evidence.** On 8602, reader 6 saw message counts
  356, 110, 46 and **zero** for 00, 01, 10 and 11. Its unseen
  entry defaulted to the correct zero, including on 37 recipients
  and 26 donors. It answered all 16 assignments correctly.
  The evidence requirement still rejects it. Both Demand and
  Direct computed the right complete function on the same
  88 tasks.

Two [retrospective checks](/home/user/data/research/column/exp_00090/metrics.log)
help explain these results.

On 8402, positions 3 and 6 flipped ten and four times during
discovery without changing the answers of readers 0 and 3.
Their first informative flips came at scenes 273 and 390.
A missing position on 8601 first mattered at 366 or 427,
depending on the reader. On 9003 it first mattered at 344.
No practice was extended to exploit these observations.

Shuffled lost seven more readers after finding viable groupings.
Each used a wrong sender taught by someone whose true task
required a different grouping. **Inspect 8403, Shuffled, reader 1.**
When the pair (6, 8) changed on 14 scenes, its lessons came
from reader 0, whose hidden pairs were (4, 6) and (8, 19).
This also affected reader 3.
Across the 65 ring senders selected by Shuffled, 43/43 were
correct up to sign when the teacher needed that exact pair and
3/22 otherwise. This association does not isolate a causal effect
of changing teachers.

## Sample efficiency and interventions

At each checkpoint freeze the votes so far for evaluation only.
Counts are over all 96 readers and 49,152 recipient answers.
The full [checkpoint series](/home/user/data/research/column/exp_00090/001_hidden_logic/summary.json)
includes both sides of the schedule boundaries.

| Scene | Demand solved | Demand errors | Direct solved | Direct errors |
| --- | ---: | ---: | ---: | ---: |
| 256 | 0 | 25,250 | 0 | 25,250 |
| 384 | 0 | 25,250 | 1 | 7,140 |
| 512 | 0 | 25,250 | 31 | 3,003 |
| 513 | 0 | 16,210 | 33 | 2,961 |
| 544 | 11 | 6,014 | 37 | 2,556 |
| 576 | 30 | 3,574 | 44 | 2,240 |
| 640 | 61 | 1,552 | 62 | 1,640 |
| 768 | 78 | 1,347 | 79 | 1,286 |
| 896 | 85 | 1,026 | 86 | 1,069 |
| 1,024 | 87 | 956 | 88 | 1,044 |

Demand lost 25,276 live answers before output training and
1,129 afterward. Direct lost 12,856 before its earlier start
and 2,085 afterward. After 128 scenes of output voting Demand
had solved 61 tasks and Direct one. Those windows began at
different times on the walk. Neither method won at every
common checkpoint.

Replace each full message vector with one from a fresh donor,
512 per layout. On conflicts require both the recipient answer
and the substituted donor answer to be correct. Demand succeeded on **10,810/11,522** on
reused layouts and **11,334/11,542** on fresh ones. Each layout
had at least 1,800 conflicts. Flipping one sender at a time
changed 95,727 of 98,304 subscribed answers and zero of
299,008 unsubscribed answers. Nine layouts passed these
interventions. Eight also solved every reader with no frozen
errors. The extra call criterion required a strict saving over
each two-layer control on every layout. It failed too, including
a tie with Shuffled on 8602.

## What each method costs

The first three columns after method describe one frozen
network. A call is one sender or reader table lookup. The last
three columns total training work over all 12 layouts.

| Method | Calls | Table entries | Indices | Sender lessons | Rule comparisons | Sender lookups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Demand | 16–17 | 64–68 | 32–34 | 24,832 | 10,860 | 49,664 |
| Shuffled | 16–23 | 64–92 | 32–46 | 37,888 | 16,635 | 75,776 |
| Private | 24 | 96 | 48 | 49,152 | 21,510 | 98,304 |
| Copies | 24 | 96 | 48 | 49,152 | 21,510 | 98,304 |
| Direct | 8 | 128 | 32 | 0 | 0 | 0 |

Each method used 98,304 upper correctness bits, 589,824 raw
observations and 96 input rankings. Discovery kept 192 counters
per layout. Demand, Copies and Shuffled each made 576 requests,
received 576 replies and ranked 288 partitions. A sender stored
five mismatch counts and its initial and last patterns. It read
its pair 257 times including initialization. Each two-layer
method used 192 subscriptions, 98,304 delivered message bits
and 49,152 upper votes. Direct used 73,728 votes. Each network
kept 32 upper margins, or 128 for Direct, plus entry coverage.
The three methods using requests needed 24–30 distinct pair
counters per layout.
These are logical sizes. [CPU timings](/home/user/data/research/column/exp_00090/001_hidden_logic/resources.json)
separate training, serving and diagnostic work. Training including
logging took 0.209 seconds for Demand and 0.177 for Direct.
Recipient forecasts took 0.038 and 0.021 seconds respectively.

**Next test.** Let readers request pairs once each has seen
four distinct positions change its answer. Compare against
a fixed wait with the same total scenes. Track whether shorter
sender practice then creates new failures. The current result
depends on single flips, reliable upper reports, visible raw
inputs and a favorable ring structure.

## Reproduction and checks

CPU, Python 3.12.3. From here with C86's pinned evidence
and summary, use two fresh directories.

```sh
export OUT=/tmp/c90-first REPEAT=/tmp/c90-repeat
make run verify
make run verify OUT="$REPEAT"
make compare
make test
```

Plan `ea761547` preceded implementation. The final viewer added
the pair replies and teacher assignments. Both runs were repeated
from the committed source. The [16 tests](/home/user/data/research/column/exp_00090/tests-after.log)
passed before and after. The legacy import check is separate.
[Self-review](../dev/check_hidden_logic.py) independently
reconstructed all five methods, clocks, costs, manipulations
and full truth tables from the [raw evidence](/home/user/data/research/column/exp_00090/001_hidden_logic/evidence.json).
No within-layout probe duplicated practice or another probe.
Across independently trained layouts, 11 probe vectors coincided
with practice and five with other probes. No weights transferred.
The closed exam stayed sealed.

[Run](/home/user/data/research/column/exp_00090/run.log) · [Audit](/home/user/data/research/column/exp_00090/verify.log) · [Repeat](/home/user/data/research/column/exp_00090/repeat.log) · [Exact comparison](/home/user/data/research/column/exp_00090/compare.log)

The histories, scores and standalone page matched byte for byte.
[All four tables](/home/user/data/research/column/exp_00090/check-report.log)
were checked against the archived scores.
[Offline Chromium](/home/user/data/research/column/exp_00090/browser.log)
checked 480 reader views and 7,200 checkpoint selections at each
of five widths from 320 to 1,080 pixels. Check the
[source hashes](/home/user/data/research/column/exp_00090/source.sha256)
from the repository root and [result hashes](/home/user/data/research/column/exp_00090/results.sha256)
from the archive root.
