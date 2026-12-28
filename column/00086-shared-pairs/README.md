# c/00086 · Can readers build a shared layer from scratch?

**Complete · 2026-12-28** · Source `c/00086` (`890c3cd2`) · [Plan](../tasks/00077-shared-pairs.md) · [Runner](../dev/shared_pairs.py) · [Reproduce](Makefile)

**Yes on a one-bit walk.** Eight readers found eight shared
senders on each of six layouts. They learned both layers using
only upper correctness bits. All **48 reader functions** were
exact, with **zero mistakes in 24,576 fresh answers**. Every
control was also exact.

**The planned saving over shuffled counts remains unresolved.**
Demand needed eight sender calls per scene. Shuffled needed
10–15 on five layouts but **tied at eight on fresh layout 8602**
using a different grouping. Private senders took 16. A direct
four-bit table used half as many total calls as Demand and
twice as many table entries. It made fewer live mistakes.

[Inspect the groupings](/home/user/data/research/column/exp_00086/001_shared_pairs/comparison.html) · [Scores](/home/user/data/research/column/exp_00086/001_shared_pairs/summary.json) · [Histories](/home/user/data/research/column/exp_00086/001_shared_pairs/evidence.json)

## Building both layers

[C74](../00074-frozen-messages/README.md) taught each layer
separately. [C84](../00084-relative-messages/README.md) reset
the lower cells but kept the trained upper readers. Here both
layers start empty. Every reader can inspect the raw inputs
during discovery. It proposes its own message sources. There
is no second search among distractor message slots.

Reuse just the raw C84 walks and probes for 8401–8404. Add two
new walks 8601–8602. Start from 24 fair bits and flip one
random bit on each of the next 1,023 scenes. Eight hidden
positions form a ring. Each adjacent pair gives an XOR with
a random fixed sign. The upper targets are the XORs of these
hidden answers two positions apart. Assign them to readers
in random order. No learner sees the ring, signs, lower
targets, intended grouping or change index.

1. **Find four inputs by scene 256.** On every scene each
   reader predicts and gets one correctness bit. Its guess and
   this bit recover the answer. Count how often a raw position
   and that answer both change. Only the needed positions
   scored, each 3–19 times. All 48 quartets were correct.
2. **Choose two pairs.** Each reader requests the six pairs of
   its top four inputs. A pair replies with the number of
   requesting readers. Of three full partitions prefer the one
   with the largest minimum count, then the largest sum. Break
   ties in random order. On this ring the adjacent partition
   scores 3 and 3. The alternatives score 2 and 2 or 3 and 1.
   **Demand** creates one sender per distinct selected pair.
3. **Learn the senders through 512.** The first subscriber by
   address sends one bit per scene indicating whether its own
   answer changed. When the sender's inputs change, compare
   this bit with the change predicted by each of five genuine
   two-input functions up to complementation. Choose the fewest
   mismatches. Orient the frozen table to give zero at its
   scene 256 input. Every Demand sender had 14–35 changes,
   one unique winner and no contradictions.
4. **Learn the readers through 1,024.** Each sender computes
   one bit per scene. Each reader learns one four-entry table
   of signed votes from its two messages and recovered answers.
   Early guesses and tied votes predict zero. The reader table
   absorbs either sender sign.

**Shuffled** permutes the same six replies independently at
each reader and still merges identical pairs. **Private** takes
the first partition in each reader's random order and keeps
its senders private. **Copies** uses Demand's partition with
separate copies for each reader. **Direct** learns 16 votes
over the four raw inputs, starting at 257. All methods use
the same observations, correctness budget and discovery rule.

## Two ways to use eight senders

| Walk | Demand senders | Shuffled senders | Shuffled ring paths | Live two layers | Live Direct | Successful swaps |
|---|---:|---:|---:|---:|---:|---:|
| 8401 | 8 | 13 | 0 | 1,936 | 1,022 | 2,034 |
| 8402 | 8 | 15 | 1 | 2,112 | 1,134 | 2,046 |
| 8403 | 8 | 10 | 5 | 1,972 | 1,040 | 2,050 |
| 8404 | 8 | 13 | 2 | 2,084 | 1,096 | 1,986 |
| 8601 | 8 | 15 | 1 | 2,110 | 1,092 | 2,040 |
| 8602 | 8 | 8 | 4 | 2,058 | 1,026 | 2,084 |

Each sender runs once per scene. Demand and Copies
recovered all eight ring paths on each walk. Every two-layer
method had the same live error total and swap successes per
walk. A ring path requires both intended pairs with complete
tables, allowing either sign. For functional credit any pairing
can pass. Require the correct quartet, all reader table entries
observed and all 16 outputs correct by enumeration.

On the four reused layouts Shuffled recovered **8/32** ring
paths and on the fresh layouts **5/16**. Private got 9/32 and
9/16. All selected alternatives also worked. Across Demand's 48
senders, 16 reversed the hidden sign. That gave 8,192 literal
lower errors in 24,576 and zero after allowing either sign.

In the viewer choose **8602, R1**. Demand groups positions
2 with 18 and 10 with 16. Shuffled groups 2 with 16 and 10
with 18. Either pair of messages suffices. Across this layout
Demand's eight senders each served two readers. Shuffled used
four senders three times each and four only once.

Eight is a lower bound **within this pair architecture**.
Each ring position starts one required quartet and ends
another. Those quartets have no other position in common,
so each position needs at least two distinct partners.
Eight positions with at least two partners need at least
eight pairs. The tie shows why a unique hidden grouping
cannot be inferred from accuracy and call count here.

## Do the messages matter?

Freeze all tables. Test 512 fresh scenes per walk. Replace
all messages with those from 512 independent donors. Each
two-layer method answered both ways correctly on **8,116/8,116**
disagreements on the reused layouts and **4,124/4,124** on
the new ones. Flipping one Demand sender at a time changed
all **49,152** subscribed answers and none of **147,456**
unsubscribed answers. These checks passed the functional
criteria. The separate call criterion required a strict
saving over each two-layer control on every walk.

No probe repeated within a layout or overlapped its practice.
Across independently trained layouts one old donor matched
another layout's practice vector and one matched another
layout's recipient. Neither overlap involved a fresh layout.

## Costs and limits

| Method | Total calls per scene | Frozen entries | Live errors | Teacher bits | Rule comparisons | Sender reads |
|---|---:|---:|---:|---:|---:|---:|
| Demand | 16 | 64 | 12,272 | 12,288 | 5,390 | 24,576 |
| Shuffled | 16–23 | 64–92 | 12,272 | 18,944 | 8,375 | 37,888 |
| Private | 24 | 96 | 12,272 | 24,576 | 10,780 | 49,152 |
| Copies | 24 | 96 | 12,272 | 24,576 | 10,780 | 49,152 |
| Direct | 8 | 128 | 6,410 | 0 | 0 | 0 |

The first two columns describe one frozen network. Count
one table lookup per sender or reader. Demand also needs
32 input indices, the same as Direct. Shuffled needs 32–46,
Private and Copies 48. These are logical sizes. Training
logs and Python objects take additional space.

The last four columns cover training on all six walks.
Each method used 49,152 upper correctness bits and zero lower
labels. Discovery required 192 counters per network, 294,912
raw input observations and 48 rankings in total. Demand,
Shuffled and Copies each made 288 requests, got 288 replies
and scored 144 partitions. Each two-layer method had 96
subscriptions, sent 49,152 message bits during reader training
and made 24,576 reader updates. A sender kept five mismatch
counters and sampled its pair 257 times including the start.

Demand lost **12,176** answers before reader training and 96
afterward. Direct lost 6,026 before training and 384 across
its 36,864 updates. Its 256-scene head start matters. CPU
seconds for training including logging were 0.093 for Demand,
0.101 for Shuffled, 0.110 for Private, 0.109 for Copies and
0.079 for Direct. Ordinary recipient forecasts took 0.019,
0.023, 0.049, 0.027 and 0.011 seconds respectively. These
short timings are descriptive. [Diagnostics timed separately](/home/user/data/research/column/exp_00086/001_shared_pairs/resources.json).

The schedule, arities and access to every raw input were
supplied. The one-bit walk isolates each change. This tests
sharing across current tasks. A next test could freeze these
different solutions and compare transfer to unfamiliar
combinations at equal data access.

## Reproduce

CPU, Python 3.12.3, open probes. Plan `d5629bd3` preceded code.
Run `make run verify OUT=/tmp/c86-new` with pinned C84 evidence.
[Eight tests](/home/user/data/research/column/exp_00086/tests-after.log)
passed before and after. Self-review used a
[separate reconstruction](../dev/check_shared_pairs.py) of
each route, update, cost and probe.
[Verification](/home/user/data/research/column/exp_00086/verify.log) · [Metrics](/home/user/data/research/column/exp_00086/metrics.log).
A [repeat](/home/user/data/research/column/exp_00086/compare.log)
matched histories, scores and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00086/browser.log)
checked all 240 views at each of three widths.
