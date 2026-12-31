# F451 · Can a growing content index keep the value of a static one?

[Plan](../tasks/00439-subword-runs.md)
· [Gates](../tasks/00439-subword-runs.json)
· [Index](../dev/runstream_tree.py)
· [Measurements](../dev/runstream_measure.py)
· [Scoring](../dev/runstream_probe.py)
· [Study](../dev/subword_runs.py)
· [Tests](../dev/test_subword_runs.py)
· [Independent CPU check](../dev/audit451.py)
· Source `0cf17085` · `exp/00451`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00451/001_runs/verified.json)

**Both online merges missed the prediction target.** Log
retained 86.58% of Static's savings and Align retained
68.17%. Log almost matched Static for the oldest half
of the bank. The newest four chunks received just 5.99
of 192 scored records per query, half their share by size.
Keeping each 384-record chunk fixed saved almost as many
bits as Log at much lower maintenance cost.

## End of the stream

Each row covers 1,396 stories with the source and the
same 1,396 without it. Reached counts the source in the
192 comparisons, finalist among the two priced candidates,
and winner after pricing. Savings measure bits per new
subword over Recent. Positive is better.

| Index | Reached | Finalist | Winner | Present savings | Retained | Missing savings |
|---|---:|---:|---:|---:|---:|---:|
| Static | 922 | 548 | 513 | .028380 | 100% | .002419 |
| Time | 225 | 166 | 160 | .009759 | 34.39% | .002100 |
| Chunks | 555 | 384 | 362 | .023954 | 84.41% | .002195 |
| Log | 830 | 493 | 463 | .024572 | 86.58% | .002265 |
| Align | 464 | 320 | 305 | .019347 | 68.17% | .002441 |

The clearest gain came from grouping within the initial
chunks. Log found 109 more true finalists than Chunks, yet
saved only .000618 more bits per new subword. Their descriptive
paired interval was [−.003318, +.004427]. Align was both
slower to maintain and less accurate than leaving those
initial chunks alone.

### Decision checks

Each row gives a difference and 95% paired percentile interval.
Resample all methods and both banks together 5,000 times
with seed 4511. Each draw has 1,396 whole stories.

| Test | Log | Align |
|---|---:|---:|
| Present savings minus Static | −.003807 [−.007090, −.000721] | −.009032 [−.012784, −.005056] |
| Present savings minus 95% of Static | −.002388 [−.005559, +.000608] | −.007613 [−.011284, −.003730] |
| Present savings minus 90% of Static | −.000969 [−.004056, +.001959] | −.006194 [−.009788, −.002408] |
| Finalist rate minus Static, percentage points | −3.94 [−5.80, −2.08] | −16.33 [−18.84, −13.75] |
| Missing savings over Recent | +.002265 [+.000946, +.003796] | +.002441 [+.001096, +.003985] |
| Missing savings minus Static | −.000155 [−.000963, +.000650] | +.000022 [−.001288, +.001343] |

Both missed the 95% retention point and 90% lower-bound
requirements. Both also exceeded the allowed two percentage
points of lost finalist coverage and five points at the lower
bound. Log gained 61 true finalists over Static and lost 116.
Align gained 71 and lost 299. Both methods cleared the work
gates. Log barely passed both missing-source limits of −.001,
with .000037 bits of margin. Align missed the relative limit
on the lower bound.

## Where Log lost evidence

The oldest half had 700 stories with sources. Log kept
275 of 700 in the finalist set against 277 for Static.
Both selected 263. Across the remaining 696, Log had 218
finalists against 271 and selected 200 against 250.
The final four chunks show the largest deficit relative
to their size.

| Chunks, oldest first | Stories | Static finalists | Log finalists | Chunks finalists | Align finalists | Mean records scored by Static / Log |
|---|---:|---:|---:|---:|---:|---:|
| 0–31 | 700 | 277 | 275 | 205 | 155 | 96.65 / 109.10 |
| 32–47 | 345 | 129 | 112 | 84 | 71 | 47.34 / 47.43 |
| 48–55 | 166 | 60 | 55 | 42 | 37 | 23.68 / 20.04 |
| 56–59 | 98 | 40 | 32 | 27 | 30 | 12.33 / 9.44 |
| 60–63 | 87 | 42 | 19 | 26 | 27 | 12.01 / 5.99 |

Log examined no records from the last four chunks on 24.8%
of queries across both banks. Static always examined at
least one on this panel. This supports testing budget
allocation by block size. Age, group size and content vary
together here. More slots alone may be insufficient.
Align scored 16.66 records in the newest four chunks but
found just 27 of 87 true finalists there.

### As the bank grew

Count a story at a checkpoint only if its true source had
arrived. The figures below are true finalists at fixed work.
The story subsets grow and overlap. No additional language
forecast is counted at these earlier checkpoints.

| Records | Comparisons | Eligible | Static | Time | Chunks | Log | Align |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | 446 | 23 | 14 | 14 | 14 | 14 | 14 |
| 768 | 574 | 43 | 27 | 27 | 28 | 28 | 28 |
| 1,536 | 702 | 85 | 57 | 53 | 58 | 56 | 57 |
| 3,072 | 830 | 172 | 98 | 79 | 100 | 96 | 96 |
| 6,144 | 958 | 373 | 192 | 110 | 188 | 196 | 175 |
| 12,288 | 1,086 | 700 | 325 | 148 | 279 | 309 | 246 |
| 24,576 | 1,214 | 1,396 | 548 | 166 | 384 | 493 | 320 |

## What the growing index does

[F389](../00389-subword-streambank/README.md) spent much of its
time rebuilding a bank. [F341](../00341-subword-forest/README.md)
showed that pending merges can hurt nearest-neighbor recall.
[F347](../00347-subword-entry/README.md) saw a sharp disadvantage
for smaller trees even when the same records rotated through them.
Here we test what happens to **actual language predictions**
and compare two ways to maintain the search tree.

Append the 24,576 records in each [F447](../00447-subword-padfold/README.md)
bank in their stored order. This simulates arrivals in a
randomized order. Within each 128-subword record, both
halves are consecutive. The append offset serves as immutable
address. Neither the subwords nor the 128-coordinate summed
key ever change. A separate ordering of addresses groups
related records into triples.

* **Static** runs the original F447 Regroup build on the
  entire bank at each of seven snapshots.
* **Time** groups triples in append order.
* **Chunks** uses five balanced split rounds in each
  successive block of 384 records. Keep its ordering forever.
* **Log** starts like Chunks. When a third same-sized block
  arrives, merge the oldest two by repeating all content
  splits across the combined range. Repeat on overflow at
  the next size.
* **Align** merges with the same schedule. For each pair of
  subtrees, compare their two child directions. Pair left
  with left if this gives at least as much total similarity
  as pairing left with right. One dot product of the two
  left-minus-right vectors makes this decision. Descend both
  pairs and interleave the matched triples. Each original
  triple survives. Only the address order and aggregate
  directions change.

Above these blocks, chronological parent nodes summarize the
actual records on each side. One beam of at most 64 branches
competes across the entire tree. At full size each query
pays 1,022 node scores and 192 record comparisons. No separate
beam or traversal uses the number of blocks as a multiplier.
Before each block fills, also score its unfinished tail of
up to 383 records directly. At incomplete boundaries we
charge both child positions even where one is empty. Empty
positions never read an unwritten record.

At 64 blocks the merged ranges contain 32, 16, 8, 4, 2,
1 and 1 chunks in arrival order. This deferred merge schedule
keeps the final comparison meaningful. Immediately merging
every equal pair in Log would rebuild the entire Static tree
at this power of two.

## How we test predictions

Use the same 1,396 open F376 stories as F447. Each source
ends 96 subwords before the 96 visible subwords. Each story
has one bank with the correct source and another without it.
Compare all five methods on both banks. Price the two best
addresses on visible text alone. Archive the choices before
scoring the next 32 subwords with the same frozen F258 reader.
The retrieved view starts with 75% mixture weight on acceptance
and 6.25% otherwise. The other view uses recent text alone.
Update weights as each true answer arrives. Every arm pays
1,302 logical reader positions per query. This is a frozen
reader with no writer drift, training or new calibration.

## What the updates cost

Each bank receives 24,576 individual appends and 64 flushes.
There are 57 promotions. The per-level counts below include
the initial content build for both merged methods. A projection
is a dot product involving one 128-coordinate vector.
The alignment column counts sibling pair decisions after
the initial content build.

| Records per range | Builds | Address writes | Log projections | Align pair comparisons |
|---:|---:|---:|---:|---:|
| 384 | 64 | 24,576 | 1,204,224 | — |
| 768 | 31 | 23,808 | 1,333,248 | 3,937 |
| 1,536 | 15 | 23,040 | 1,451,520 | 3,825 |
| 3,072 | 7 | 21,504 | 1,505,280 | 3,577 |
| 6,144 | 3 | 18,432 | 1,419,264 | 3,069 |
| 12,288 | 1 | 12,288 | 1,032,192 | 2,047 |

Log made 7,945,728 projection comparisons, or 323.31 per
arrival. Align made 1,204,224 initial projections and 16,455
pair comparisons, totaling 49.67 per arrival. Both cleared
the target of at least four times fewer comparisons than
rebuilding every live Log block at every flush (55,716,864
projections). This reset is a calculated work baseline.
Align used **6.51 times fewer** comparisons than Log.

Static needs 2,236,416 projections for one final build or
4,115,328 for all seven snapshots. The latter only publishes
seven times. Log's advantage over resetting 64 times depends
on how often the index must be current.

Log sorted 6,810,624 entries across 246,570 group sorts.
Align and Chunks each sorted 1,032,192 entries across
48,768 sorts. Both merged methods rewrote 123,648 addresses
and 82,311 normalized nodes plus 465 bridge summaries.
Time and Chunks wrote 24,576 addresses and 16,320 nodes
plus 522 bridges. The heaviest flush was number 63. A chain
of five merges rewrote 24,192 addresses and took 1,878,912
projections for Log or 22,779 vector comparisons for Align.

## Measured time

Single-thread CPU index work over frozen vectors. The times
include append operations, content splits, ordering and
summary updates. Separate search timings include ranking the
192 records. Exclude model execution, probe copies and writes
to the audit archive. Warm up first, vary method order three
times in each of two banks, then take medians of six runs.
Brackets show minimum and maximum. A flush includes all
384 individual appends since the last boundary. Typical
and slowest columns give medians of within-run medians and
maxima. This was a shared machine.

| Method | Total seconds per bank | Typical flush ms | Slowest flush ms | Final 256 searches ms |
|---|---:|---:|---:|---:|
| Static once | 1.738 [1.621, 1.869] | — | — | 89.16 [88.33, 90.88] |
| Static seven snapshots | 2.813 [2.720, 2.979] | — | — | same final snapshot |
| Time | 0.090 [0.088, 0.092] | 1.40 | 1.70 | 88.65 [87.83, 89.52] |
| Chunks | 0.821 [0.815, 0.826] | 12.76 | 13.64 | 89.93 [88.22, 90.08] |
| Log | 4.378 [4.314, 4.405] | 13.38 | 1,082.87 | 90.75 [88.92, 91.07] |
| Align | 0.961 [0.949, 0.981] | 13.50 | 46.96 | 88.32 [87.78, 88.98] |

A batch of 256 Log queries took median times of 35.04,
43.38, 51.77, 60.84, 69.86, 79.39 and 90.75 ms as the
bank doubled from 384 to 24,576. All five methods have
nearly identical search work at these snapshots. The
practical cost difference was in keeping the index current.

## Scaling and space

With fixed vector width, block size and beam, the search
scores at most 128 child vectors per depth plus 192 records
and the bounded tail. Its work is **O(log N)** per query.
In these banks the largest partial budget was 1,595 at
24,575 records, compared with 1,214 at the last full snapshot.
The bounds cover branch scoring, stable selection and
candidate ranking. Inputs and forecasts have fixed length.

At each content partition the [batched split](../dev/indexbatch_tree.py)
uses two seed and five assignment projections per row.
Each group sorts by address once and by projection five times.
Thus Static uses O(N log N) projection work and up to
O(N log² N) comparisons under a comparison sort.
A passage in Log may be repartitioned at each doubling.
Log therefore takes O(N log² N) projection work and up to
O(N log³ N) sorting comparisons across all appends.
Counting sorted entries is distinct from timing comparisons.

Align pays the same fixed-size initial splits. Each later
merge visits each child pair once and rewrites a linear
number of addresses and summaries. Recomputing the bridge
between active ranges costs O(log N) per completed block.
Together this gives **O(N log N) total maintenance** for Align,
or O(log N) amortized per append. One carry chain can still
take linear time. The study measures synchronous updates
and makes no latency guarantee for individual arrivals.

Each growing index at capacity allocates 6,291,456 bytes
each for exact subwords and FP16 keys, 98,304 for the
32-bit ordering, and 4,194,048 for summary vectors including
the root. The counters, offsets and FP64 sums reserve
14,407 bytes, including a logical eight-byte append counter.
Active metadata at the end uses 7,211 of those bytes. Total
allocation is 16,889,671 bytes per bank, 14,663 above F447.
The implementation preallocates a known capacity. These
figures exclude Python objects and archived evidence.

The largest online replacement covers 12,288 records.
Normalizing the range takes a 12 MiB FP64 matrix. Gathering
the same rows to rebuild summaries uses another 12 MiB
and a 4 MiB sum array. These are principal temporaries.
Sorting and tensor workspaces can add to the peak. No
query needs a contiguous copy of the full index. The
archival exports are outside the timed paths.

## Controls and reproduction

On the same RTX 4090, the F447 passage keys, full queries,
both Recent controls, Static layouts and known prices matched.
On 86 separate pilot stories the correct record cost 2.159307
bits per new subword against 2.268587 for Recent and 2.405998
for a rotated record. Both gaps cleared .02. Changing hidden
words left the visible passages unchanged. Altering later
answers preserved the first cost.

Exhaustive checks for all four append methods matched direct
scoring before and after carries. Live checks included the
first two records, a 383-record tail, incomplete hierarchies
and the boundaries surrounding flushes 3 and 63. During
prediction the two banks each used full 1,536-row batches.
Exclude the last 140 copies per bank from every estimate.
Including copies costs 3,729,408 search comparisons and
3,999,744 logical reader positions per arm at the final
snapshot.

For reproduction use [the Makefile](Makefile) with a fresh
`OUT`, F447 and its dependencies under `DATA`, and the
original TinyStories data47. Run `make test preflight`,
check the gates and run `make run verify`.
Replay rebuilds the indexes, reverses question order and
changes which rows are duplicated. The retained arrays
must agree exactly. The separate CPU audit reconstructs
layouts, ranking, prices, mixtures, work counts, timings
from the archived trials, intervals and both decisions.

The following descriptive checks use NumPy in the
[`001_runs` folder](/home/user/data/research/llm-fundamentals/exp_00451/001_runs).
Count visits across both banks, assigning address ranges
from oldest to newest. Compute the additional Log versus
Chunks interval with the same whole-story draws.

```python
import numpy as np

edges = np.array([0, 32, 48, 56, 60, 64]) * 384
for arm in ("Static", "Log", "Align"):
    seen = np.vstack([np.load(f"b{b}-{arm}.npz")["24576-visited"]
                      for b in (0, 1)])
    print(arm, np.histogram(seen, edges)[0] / len(seen))
    print("No recent visit", (seen.max(1) < edges[-2]).mean())

paired = np.load("paired.npz")
change = paired["Log"][0] - paired["Chunks"][0]
draw = np.random.default_rng(4511).integers(1396, size=(5000, 1396))
print(change.mean(), np.percentile(change[draw].mean(1), [2.5, 97.5]))
```

## Limits and next test

The histories are reused development evidence. This measures
append maintenance with precomputed keys on two fixed streams.
It cannot establish retention under continued model training,
eviction, asynchronous publication, natural chronological
correlations or a much larger address space. The GPU reader
and key extraction are outside CPU timing. Reader speed and
end-to-end latency remain open.

Keep Chunks as a cheap control. Next, hold Log's exact layout
fixed and reserve part of each level's beam proportional to
block size. Compare with equal-sized blocks formed by finishing
the pending merges only in the younger half. Check whether
recent coverage recovers without sacrificing older records
or increasing work. Repeat at a non-power-of-two stream
length to catch an endpoint advantage.
