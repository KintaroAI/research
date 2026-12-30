# F416 · Where should the search spend its budget?

**Dual missed the target. Grouped beat Time.**
[Plan](../tasks/00404-subword-twotrees.md) · [Checks](../tasks/00404-subword-twotrees.json)
· [Trees](../dev/twotrees_index.py) · [Reader](../dev/subword_twotrees.py)
· [Scoring](../dev/twotrees_probe.py) · [Tests](../dev/test_subword_twotrees.py)
· [CPU audit](../dev/audit416.py) · Source `9e730372` · `exp/00416`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00416/001_twotrees/verified.json)

**Give similarity the whole search budget on this stream.**
At equal numbers of comparisons, grouping passages by similarity
saved 0.02048 bits per new subword over recent text alone. Searching
both similarity and arrival order saved 0.01858. Arrival order alone
saved 0.00850. Its advantage was much cheaper construction.

## What entered memory

We reused [F389](../00389-subword-streambank/README.md)'s 3,840
open TinyStories and two rolling banks of 24,576 passages each.
Each query had 96 visible subwords followed by 32 predictions.
One bank contained an earlier 64-subword passage from that story.
The other lacked it. Each story had three isolated replays, placing
0, 32 or 96 missing subwords between record and query. That gives
11,520 trials in each support condition. We held all six trials
of each story together when estimating uncertainty.

Across six writing waves, append passages and drop the oldest
ones. Half of the questions come two waves after writing, after
at least 6,144 further writes. **Arrival order is real but stories
are interleaved randomly.** Only one record per queried story is
in its bank. This leaves no chain of contiguous passages from
the same story to follow.

## One budget, four layouts

Use the same [F370](../00370-subword-offset/README.md) frozen
record and query encoders and normalized summaries everywhere.

* **Grouped** rebuilds the balanced tree by learned similarity.
* **Time** places records oldest to newest in the same tree.
* **Dual** splits the comparison budget between both trees.
* **Shuffle** changes only the second tree in Dual, permuting
  arrivals before building it.

Neither timing labels nor the source location enter the score.
Both single trees keep at most 64 branches per level. A split
search keeps 28 per tree where possible through depth 11, then
29 and 28 at depth 12 and 32 each at depth 13. Each path opens
three records per final group. That costs exactly 1,022 internal
scores and 192 record scores per query for every method. Score
the repeated addresses too, then collapse duplicates. Dual repeated
66,106 checks across 23,040 trials, or 2.87 per query.

Price the best two distinct matches on their ability to predict
the visible 96 subwords. The winner supplies its exact text.
Use [F395](../00395-subword-streammix/README.md)'s Soft mixture
of the frozen reader with and without the extra passage. Its
weight starts at 75% on acceptance and 6.25% otherwise, then
updates only after each true subword. All trials count.

## What did the second tree recover?

Each retrieval count below is out of 11,520 source-present trials.
Visited counts the source among the 192 record checks. Priced
counts it among the two finalists. Won means the source gave
the better prediction of the visible query. The final two
columns measure bits saved per new subword over recent text alone.

| Layout | Visited | Priced | Won | Present saving | Missing saving |
|---|---:|---:|---:|---:|---:|
| Grouped | 6,519 | 4,008 | 3,866 | 0.020484 | 0.002150 |
| Time | 1,719 | 1,361 | 1,325 | 0.008504 | 0.001937 |
| Dual | 5,463 | 3,577 | 3,452 | 0.018577 | 0.002145 |
| Shuffle | 5,432 | 3,563 | 3,441 | 0.018197 | 0.002060 |

Inside Dual, the narrower Grouped search visited 5,080 true
sources. Time added 383 more, of which 185 reached the final
two and 177 won. A shuffled second tree added 352, with 165
priced and 160 winners. **The second path found real evidence,
but reducing the first path's budget cost more.** Compared with
full-width Grouped, Dual added 189 true sources among the two
finalists and lost 620. After pricing, it added 196 winners and
lost 610. The two comparisons use different baselines.

| Difference in savings | Present estimate and 95% interval | Missing estimate and 95% interval |
|---|---:|---:|
| Dual − Grouped | −0.001907 [−0.002472, −0.001354] | −0.000005 [−0.000222, +0.000211] |
| Dual − Shuffle | +0.000380 [−0.000006, +0.000786] | +0.000085 [−0.000095, +0.000269] |
| Grouped − Time | +0.011980 [+0.010636, +0.013336] | +0.000213 [−0.000258, +0.000689] |

Dual needed to beat Grouped by 0.001 bits and Shuffle by more
than zero, with positive lower bounds. The first failed and
the second was uncertain. The secondary comparison of Grouped
against Time cleared the 0.001 margin with a positive lower
bound. All missing-source lower bounds stayed above −0.001.
Intervals use 5,000 paired story resamples, seed 4162, fixing
the two banks' schedules and learned models.

### Did the ordering change with distance?

Each gap column has 3,840 trials and each delay column 5,760.
All entries are source-present savings. Delay counts writes
after the record, independently of the gap in the story.

| Layout | Gap 0 | Gap 32 | Gap 96 | Same wave | Two waves later |
|---|---:|---:|---:|---:|---:|
| Grouped | .02239 | .01865 | .02041 | .02055 | .02042 |
| Time | .00914 | .00815 | .00823 | .00888 | .00813 |
| Dual | .01966 | .01720 | .01888 | .01903 | .01813 |
| Shuffle | .01950 | .01693 | .01817 | .01842 | .01797 |

## How much did arrival order save on rebuilds?

Batched seconds for all 23,040 queries and 36 live index builds
on CPU and an RTX 4090. Charge each layout for shared work.
Build includes materializing live records and encoding keys.
Search includes query projection. Pricing includes both prices,
the reference and the decision. Views includes reading recent
text, the retrieved version and mixing. Ready is total after
building. Exclude archive checks, instrumentation and I/O.

| Layout | Build | Search | Pricing | Views | Ready | Total |
|---|---:|---:|---:|---:|---:|---:|
| Grouped | 101.324 | 9.254 | 26.966 | 6.766 | 42.987 | 144.311 |
| Time | 2.668 | 9.186 | 26.837 | 6.765 | 42.787 | 45.455 |
| Dual | 102.819 | 9.263 | 26.826 | 6.768 | 42.857 | 145.676 |
| Shuffle | 103.118 | 9.305 | 26.839 | 6.763 | 42.907 | 146.025 |

All use 1,238 logical reader positions per query, 28,523,520
total. Each bank needs 3,145,728 bytes for UInt16 text and
6,291,456 for FP16 keys. Each layout adds 4,193,792 bytes of
node summaries and 98,304 bytes of addresses, including the
implicit order in Time. A single tree and text use 13,729,280
bytes. Two use 18,021,376 with shared keys and text. These
are array sizes, excluding the common model and temporary state.

The ready costs were close. Time spent far less on rebuilding,
and kept 41.5% of Grouped's prediction benefit. The implementation
rebuilt from scratch in each wave. These shared-load measurements
do not establish the cost of incremental updates or single-query
latency. This study varies an external retrieval index. Attention
inside the reader is unchanged.

## What to check next

On stories with actual sequences of adjacent records, test
whether searching by similarity and reading temporal neighbors
beats dividing the routing budget. Keep a length-matched control
that reads unrelated neighbors. For changing banks the other
question is whether cheaper updates can preserve Grouped's
retrieval advantage.

## Reproduce and verify

Use [the Makefile](Makefile) with the verified open F257, F258,
F370, F376, F386, F389 and F395 archives in `DATA`. The F258 and
F370 checkpoints are frozen. No training or closed exam access.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
# Check setup.json against the registered gates before continuing.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Five tests passed. On 256 separate pilot stories, supplying the
true record saved .07436, .06972 and .07881 bits, above .02 at
each gap. Exhaustive traversal matched a dense scan on three
layouts and all 16 self-queries. It also detected the displaced-label
control. Setup replayed 32 original queries per bank and verified
the first-target mask. Grouped matched every F389 route, price
and winner and every F395 per-story gain. A fresh process checked
all recorded arrays. The separate CPU audit compared Grouped to
the audited F389 paths, reconstructed the other searches, verified
the paired trials, repeated the price decisions, recomputed the
mixture from joint likelihoods and recounted the intervals.
