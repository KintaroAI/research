# F455 · Can recent records compete in a growing content index?

[Plan](../tasks/00443-subword-runfair.md)
· [Gates](../tasks/00443-subword-runfair.json)
· [Schedules and beam](../dev/runfair_tree.py)
· [Measurements](../dev/runfair_bench.py)
· [Scoring](../dev/runfair_probe.py)
· [Study](../dev/subword_runfair.py)
· [Tests](../dev/test_subword_runfair.py)
· [Independent CPU audit](../dev/audit455.py)
· Source `54adde65` · `exp/00455`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00455/001_runfair/verified.json)

**No candidate retained 95% of Static's savings.** Reserving
twice as much search for the newest records increased correct
selections there from 16 to 19. Completing more content
merges raised the count to 35. The cheaper Pages index
selected 33 and retained 92.24% of Static's savings while
keeping total work within O(N log N). At an earlier snapshot
with an unfinished page, its lead over Log disappeared.

## Final snapshot at 24,576 records

Each row gives results for 1,396 histories. Reached counts
the true record among 192 scored, finalist among two priced
and winner after pricing. Savings measure bits per upcoming
subword over the recent-only reader. Each story supplies
a second trial with its earlier record absent.

| Index | Reached | Finalist | Winner | Present savings | Retained | Missing savings |
|---|---:|---:|---:|---:|---:|---:|
| Static | 922 | 548 | 513 | .028380 | 100% | .002419 |
| Log | 830 | 493 | 463 | .024572 | 86.58% | .002265 |
| Fair | 828 | 499 | 469 | .024111 | 84.96% | .002224 |
| Catch | 891 | 532 | 500 | .026142 | 92.12% | .002297 |
| Chunks | 555 | 384 | 362 | .023954 | 84.41% | .002195 |
| Pages | 832 | 504 | 473 | .026177 | 92.24% | .001618 |
| Align | 464 | 320 | 305 | .019347 | 68.17% | .002441 |
| FairAlign | 459 | 320 | 305 | .018868 | 66.48% | .002453 |

Catch chose 27 more correct sources than Pages, yet their
prediction savings were almost identical. A source count
can miss changes in how well the reader uses its selection.

### What the latest records gained

Recent means the last four chunks, or 1,536 records.
Slots are average comparisons spent there out of 192.
Empty counts queries spending zero there, out of 2,792
trials across both banks. The last two columns count
individual wins gained and lost relative to Log.

| Index | Slots | Empty | Recent finalists / 87 | Recent wins / 87 | Earlier wins / 1,309 | Recent + / − | Earlier + / − |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 12.01 | 0 | 42 | 38 | 475 | 22 / 0 | 89 / 61 |
| Log | 5.99 | 693 | 19 | 16 | 447 | — | — |
| Fair | 12.00 | 0 | 23 | 19 | 450 | 4 / 1 | 10 / 7 |
| Catch | 12.09 | 0 | 39 | 35 | 465 | 21 / 2 | 57 / 39 |
| Chunks | 12.49 | 161 | 26 | 23 | 339 | 10 / 3 | 94 / 202 |
| Pages | 11.92 | 1 | 36 | 33 | 440 | 19 / 2 | 65 / 72 |
| Align | 16.66 | 83 | 27 | 26 | 279 | 13 / 3 | 81 / 249 |
| FairAlign | 12.00 | 0 | 22 | 21 | 284 | 10 / 5 | 79 / 242 |

Fair restored proportional access and eliminated empty
visits. With nearly the same number of recent comparisons,
Catch found 16 more true finalists there than Fair.
The organization of the records still matters. On Align,
the quota cut an above-average share of recent comparisons
back to 12, losing five recent wins and adding five earlier
ones.

### Registered checks

Use 5,000 paired whole-story resamples with seed 4551 for
the complete bank. Each draw keeps both bank conditions
and every method together. Intervals use the 2.5th and
97.5th percentiles. Test Fair, Catch, Pages and FairAlign
separately. Each must retain 95% of Static's mean savings
with a 90% lower bound. The table gives paired differences
against each fraction, so the thresholds are both zero.

| Candidate | Savings − 95% Static | Savings − 90% Static | Finalist change in points |
|---|---:|---:|---:|
| Fair | −.002850 [−.006020, +.000157] | −.001431 [−.004490, +.001464] | −3.51 [−5.37, −1.65] |
| Catch | −.000819 [−.003599, +.001891] | +.000600 [−.002081, +.003255] | −1.15 [−2.87, +.57] |
| Pages | −.000784 [−.004056, +.002366] | +.000635 [−.002540, +.003719] | −3.15 [−5.09, −1.29] |
| FairAlign | −.008093 [−.011284, −.004171] | −.006674 [−.010520, −.002850] | −16.33 [−18.91, −13.75] |

Only Catch kept finalist coverage within two percentage
points at the mean and five at the lower bound. The
intervals against 95% include zero for Fair, Catch and
Pages. The negative decision follows the missed point
requirement. The exact magnitude of the loss is uncertain.

| Candidate | Missing vs Recent | Missing vs Static | Present vs Log, descriptive |
|---|---:|---:|---:|
| Fair | +.002224 [+.000742, +.003865] | −.000195 [−.001128, +.000713] | −.000462 [−.001791, +.000639] |
| Catch | +.002297 [+.000903, +.003798] | −.000122 [−.001005, +.000786] | +.001570 [−.000889, +.004164] |
| Pages | +.001618 [+.000391, +.002959] | −.000801 [−.001887, +.000156] | +.001604 [−.001046, +.004366] |
| FairAlign | +.002453 [+.001140, +.003879] | +.000034 [−.001279, +.001381] | −.005705 [−.009461, −.001850] |

Both missing-source comparisons had to exceed −.001
including lower bounds. All four cleared this over Recent.
All four missed it against Static at the lower bound. Catch
missed by only .0000051. No candidate had a clearly positive
forecast advantage over Log in these intervals.

## Before the last page closed

The earlier snapshot at 21,504 records kept all 1,211
paired histories with an available source. The newest
four chunks contained 82 sources, the rest 1,129. Empty
counts use 2,422 trials. Here the reference is Log at
the same size. Use 5,000 paired draws, seed 4552.

| Index | Recent slots | Empty | Recent finalists | Recent wins | Earlier wins | Present savings | Change vs Log |
|---|---:|---:|---:|---:|---:|---:|---:|
| Log | 7.64 | 391 | 20 | 19 | 404 | .029641 | — |
| Fair | 13.19 | 0 | 23 | 21 | 398 | .029510 | −.000131 [−.001996, +.001741] |
| Catch | 10.99 | 16 | 26 | 23 | 405 | .028197 | −.001444 [−.004592, +.001491] |
| Chunks | 13.22 | 120 | 22 | 20 | 316 | .025580 | −.004061 [−.008553, +.000287] |
| Pages | 6.06 | 655 | 18 | 17 | 395 | .029005 | −.000636 [−.003176, +.001948] |
| Align | 18.14 | 54 | 25 | 23 | 262 | .021450 | −.008191 [−.012770, −.003808] |
| FairAlign | 14.97 | 0 | 21 | 19 | 259 | .020794 | −.008847 [−.013682, −.004197] |

Pages scored no recent records on 27.0% of earlier trials.
The incomplete page held eight individually grouped chunks.
It lost two recent wins and nine older ones against Log.
Fair gained two recent wins and lost six older ones. Catch
gained four recent wins and one older one. None of these
three had a positive mean forecast change at this snapshot.
The newest stories differ across snapshots, so this cannot
isolate the effect of closing a page on the same records.

## Two changes to try

[F451](../00451-subword-runs/README.md) mapped 24,576
records to a growing content index. Its Log schedule found
as many correct sources as a static build on the oldest half
but lost 50 on the newer half. [F347](../00347-subword-entry/README.md)
found that protecting recent groups in a different search
could displace older evidence. Test whether changing the
search budget helps, and separately whether putting more
work into the index helps.

**Fair** leaves every Log record, summary and ordering
unchanged. Reserve a share of the 64 surviving positions
at each depth proportional to the size of each active
range. Round down. Select the highest scores inside each
range, then fill unclaimed slots by global score. Preserve
prior visit order on ties. Only children wholly inside
a range are eligible for its quota. Apply the same rule
to the cheaper Align layout as **FairAlign**.

**Catch** keeps global score competition. Complete all
equal-size mergers except a final pair covering the entire
bank. Each promotion applies the same five-round content
splits as Log over the whole merged range. Measure the
work synchronously. This tests the layout a reader could
see once pending work finishes. No background overlap
is assumed.

**Pages** keeps each new 384-record chunk in its own
content order until 16 chunks fill a page. Then build
the 6,144-record page just once. Larger parents only
link groups chronologically. An incomplete page stays
as separate chunks.

| Index | Content ranges at 56 chunks | Content ranges at 64 chunks |
|---|---|---|
| Log, Fair, Align, FairAlign | 16, 16, 8, 8, 4, 2, 1, 1 | 32, 16, 8, 4, 2, 1, 1 |
| Catch | 32, 16, 8 | 32, 32 |
| Pages | 16, 16, 16 plus eight singles | 16, 16, 16, 16 |
| Chunks | 56 singles | 64 singles |
| Static | — | 64 |

Ranges are in chunks and run oldest to newest. Chunks
and Log use balanced content splits. Align pairs similar
child directions at each merge while keeping triples
together. Static is [F447](../00447-subword-padfold/README.md)'s
one-time content build. The fair quotas total 62 at the
earlier snapshot and 64 at the final one.

## Matched predictions

Append each record in F451's randomized order. Its two
consecutive 64-subword halves, their summed F370 key and
the append address stay fixed. One bank includes each
true source, the other excludes it. After 96 hidden
subwords, the same 96 visible subwords prompt every
forecast. Pay 992 or 1,022 node comparisons at 56 or
64 chunks and score 192 exact record keys. Price two
choices, then predict 32 subwords with the frozen F258
reader. The retrieved view starts at 75% weight on
acceptance or 6.25% otherwise, with the rest on Recent.
Update only as true answers arrive. Every method pays
1,302 logical reader positions per query.

All routes and prices are archived before scoring.
Search every question at both stops. Use all 1,396
stories for the final comparison. At 56 chunks retain
only the 1,211 whose sources have arrived and their
opposite missing controls. These are overlapping open
development histories. No new training, calibration
or closed exam.

## Cost of staying up to date

All methods append one record at a time. A flush covers
384 appends. The content work includes the two seed and
five assignment projections per split entry and all Align
pair comparisons. The limit was one quarter of 55,716,864
projections for rebuilding all active Log ranges on every
flush. All four candidates passed. The reset figure is a
work count, with no measured timing.

| Schedule | Dots at 56 chunks | Dots at 64 | Dots per append | Peak per flush | Sort entries | Address writes | Summary writes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Log, Fair | 5,709,312 | 7,945,728 | 323.31 | 1,878,912 | 6,810,624 | 123,648 | 82,776 |
| Catch | 7,569,408 | 9,805,824 | 399.00 | 1,878,912 | 8,404,992 | 147,456 | 98,442 |
| Chunks | 1,053,696 | 1,204,224 | 49.00 | 18,816 | 1,032,192 | 24,576 | 16,842 |
| Pages | 2,472,960 | 3,096,576 | 126.00 | 491,904 | 2,654,208 | 49,152 | 33,017 |
| Align, FairAlign | 1,065,552 | 1,220,679 | 49.67 | 22,779 | 1,032,192 | 123,648 | 82,776 |

Counts after the first column refer to the complete bank.
Summary writes include chronological bridges. Log and Align
did 57 mergers after the 64 initial chunk builds. Catch did
62. Pages had 63 carries, of which only four rebuilt
content. Each page rewrote 6,144 addresses, giving a peak
of 6,528 including the latest chunk. Log, Catch and Align
could rewrite 24,192 addresses in one flush.

### CPU timing

Use one CPU thread, precomputed keys, three warmed-up
orders and two banks. Timings show medians of six runs
with ranges in brackets. Slowest is the median of each
run's slowest flush. Query times include ranking and any
reservation work. Exclude GPU forecasting, key generation
and extra exports for audits. The host was shared.

| Method | Total build seconds | Slowest flush ms | 256 searches at 56 chunks, ms | At 64 chunks, ms |
|---|---:|---:|---:|---:|
| Log | 4.403 [4.352, 4.515] | 1,092 | 87.38 | 89.28 [88.29, 90.08] |
| Fair | same as Log | 1,092 | 96.28 | 96.77 [96.26, 97.34] |
| Catch | 5.451 [5.409, 5.527] | 1,086 | 87.36 | 89.64 [88.01, 90.65] |
| Chunks | .817 [.808, .827] | 13.7 | 87.93 | 90.16 [88.50, 90.68] |
| Pages | 1.845 [1.815, 1.862] | 271.9 | 87.85 | 89.72 [87.64, 90.83] |
| Align | .961 [.949, .976] | 48.1 | 87.08 | 89.13 [88.52, 90.86] |
| FairAlign | same as Align | 48.1 | 96.64 | 97.10 [96.20, 98.72] |

Fair added 8.4% to the full-bank search time over Log,
despite equal dot counts. Pages took about a third of
Catch's total maintenance time. These figures concern
the index on this machine.

Each index uses [F451's preallocated arrays](../00451-subword-runs/README.md#scaling-and-space)
of 16,889,671 bytes per bank with 14,407 bytes of reserved
metadata. The range rules cost an additional 96 bytes at
56 chunks and 84 at 64. The temporary active lists and
vector sums grow logarithmically. Workspace for content
splits scales with the largest rewritten range. In Pages
the normalized FP64 matrix for that range is 6 MiB versus
12 MiB for Catch. The figures exclude Python containers,
tensor workspaces and archival copies.

## Which approaches keep O(N log N)?

For N appends and N queries with fixed beam width,
key dimension, text length and maximum page size,
every method uses O(N log N) search work. At most
128 children compete at each depth. An unfinished
chunk adds at most 383 exact record scores. The same
beam covers all ranges. The fair methods inspect the
O(log N) active ranges to compute reservations. At
most 64 receive a positive quota, so the additional
work per depth is bounded. It still costs real time.

* **Pages and Chunks** cap the size of every content
  build. Every record enters at most two such builds.
  Updating chronological parents and the active range
  list costs O(log N) per flush. Total index maintenance
  and search stay within O(N log N).
* **Align and FairAlign** do linear work per merge
  after the initial chunk build. At most logarithmically
  many merges can touch one record. Total work also stays
  within O(N log N), although one flush can be linear.
* **Log, Fair and Catch** can repartition every passage
  at each doubling. They take O(N log² N) projections,
  with up to O(N log³ N) comparisons when implementing
  all their sorts by comparison sorting. The fixed
  Static reference has a single O(N log N) projection
  build, up to O(N log² N) comparisons for sorting.

These bounds concern operations. They provide no guarantee
that a fixed-size page or a narrow beam will find useful
records at much larger scales.

## Setup and verification

Pinned F451, F447 and their upstream data, reader, writer
and original prices. On the original RTX 4090, recent-only
and supplied-source controls matched token by token.
The separate 86-story pilot cost 2.159307 bits with
the supplied source versus 2.268587 for Recent and
2.405998 after rotating the source. Both gains exceeded
.02. Changing later answers preserved the first score.
Damaging hidden words left observed prompts intact.

Exhaustive opening matched direct ranking on synthetic
prefixes. Visibility checks in the two new schedules
included the first two records, partial chunks, closures
and the next record after closure. Log, Chunks and Align
had to reproduce F451's complete-bank layouts, finalists,
prices and forecasts exactly. Match every copy to its
original, discard all padding and restore original order.

On each new arm the scoring batches contain 3,072 queries
at each stop across the two banks. This includes 280
copies at each stop and 370 real rows excluded from the
earlier estimates because their histories have yet to
arrive. The two searches cost 3,637,248 and 3,729,408
comparisons per arm, with a logical 3,999,744 reader
positions per stop and arm. Static's final scores are the
verified F451 reference.

Use [the Makefile](Makefile) with a fresh `OUT`, the
verified dependencies from F451 and earlier under
`DATA`, the original TinyStories data47 and the same
GPU type. Run `make test preflight`, inspect the gates,
then run `make run verify`. Fresh replay reverses queries
and changes which stories supply padding. The independent
CPU audit reconstructs both layouts, carry counts, observed
prices, candidate selection, chronological eligibility,
mixtures, timing summaries and paired intervals.

## What to test next

Keep the page cap fixed as the stream grows. Try closing
intermediate groups at 3,072 records as well as 6,144
and 12,288, so a half-finished page can compete on content.
At these two endpoints this should reproduce Catch's group
sizes using bounded work. Confirm identical retrieval before
varying search. Check an additional arrival count where the
groups actually differ.

A separate test could give the beam more slots early and
fewer late, then reverse the schedule, keeping the exact
same number of scores. Record where true evidence drops
out and compare both against the fixed beam. The existing
[width experiment](../00376-subword-width/README.md)
changed total work. The current results give little
reason to keep a rigid reservation by block size.
