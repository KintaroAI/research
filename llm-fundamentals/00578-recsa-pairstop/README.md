# F578 · When can unordered pair lookup stop?

[Plan](../tasks/00566-recsa-pairstop.md) · [Checks](../tasks/00566-recsa-pairstop.json)
· [Native code](../dev/recsa_pairstop.cpp) · [Format](../dev/recsa_pairstop_index.py)
· [Runner](../dev/recsa_pairstop.py) · [Replay](../dev/recsa_pairstop_data.py)
· [Measurement](../dev/recsa_pairstop_stats.py) · [Tests](../dev/test_recsa_pairstop.py)
· [Audit](../dev/audit578.py) · [Probe reconstruction](../dev/audit578_search.py)
· Source `c44b2a66` · Tag `exp/00578`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00578/001_pairstop/verified.json)

**The combined method passed all three resource tests. All four implementations
returned the same ordered visits and the same two choices on
each of 12,288 trials.**

The compact directory reduced the space per bank from 22.28 MB
to **14.40 MB**, or 64.64% of Original. With early stopping, the
average number of second-tag comparisons fell from 996.48 to
**232.74**. Logical bytes read from the pair directory fell
from 2,589 to **856**. Including the unchanged Sample index,
the two lexical indexes now need about 28.81 MB per bank using
the same packed estimates as [F571](../00571-recsa-pairclue/README.md).
This excludes the tree, learned components and stored passages.

Most avoided comparisons came from early stopping. The compact
format alone **increased** logical traffic by 8.2% because it
read many more row boundaries. The combined method probed
36.83 of 120 possible pairs on average. Some questions still
required all 120. The combined method processes 31.88 pair postings
and 33.53 Sample postings on average, the same as before.

The paired median CPU lookup time fell by **10.8%**. The code
still enumerates and sorts all 120 requests before it starts
looking them up. Testing a lazy merge of already ordered pair
streams could address that cost. The speed result applies to
the pair lookup stage alone.

All 2,260 successful source selections carried over. F571's
.022533 balanced bits per predicted subword are inherited
from exactly matching its choices. We did no new language
model scoring here.

## Why early stopping preserves the result

For each stored 128-subword passage keep the same eight rare
subwords as [F571](../00571-recsa-pairclue/README.md), using
[F471](../00471-subword-tags/README.md)'s fixed training
frequencies. Each record adds 28 unordered pairs. The visible
96 subwords supply 16 distinct rare IDs and 120 possible pairs.
Use Half's original quota, at most 64 postings. Enumerate all
120 requests. **Original** probes every pair, then sorts the
matching lists by decreasing combined rarity weight, shorter
list and increasing pair IDs. Finish with evenly spaced
midpoints from a partial list.

**Stop** sorts the requests by the same weights before probing.
After recording every match tied at a given weight, check
whether the cumulative list sizes meet the quota. The remaining
requests all have lower priority. Sorting the matches again,
including their lengths, preserves the original cutoff and
midpoints. A miss can still require the entire search. Duplicate
postings count before the quota is applied, so the stopping rule
does not depend on the number of distinct records.

**Compact** replaces per-pair list offsets with 16 consecutive
ranges in each first-tag row. The second tag determines the
range by integer division by 625. Store one copy of the sorted
second tag per posting. For a match, binary search for the first
position. Exponential steps and a second binary search locate the
end. Read selected addresses separately from three packed little-
endian bytes each. **Both** applies the early stop to this format.

All policies receive the same query IDs, weights and legal budget.
After confirming the ordered visits, replay the unchanged Sample
visits, lexical scores, alternation with the F561 tree and both
Found choices once for the identical inputs. Reuse the archived
candidate features only after matching the entire shortlist.
Neither the source label nor the cost of predicting subsequent
words participates in selection.

## Pair directory and lookup work

One bank has 2,752,512 postings. Both layouts exclude the shared
lexical table, tree, learned modules and original text from the
pair directory figures. The three requirements for Both were
at most 65% of the original pair bytes in each bank, at most
70% of pooled second-tag comparisons and no additional logical
pair traffic. Check exact decisions first.

| Bank | Format | Row bytes | Second-tag bytes | List offset bytes | Address bytes | Total |
|---|---|---:|---:|---:|---:|---:|
| 1 | Original | 40,004 | 3,743,188 | 7,486,380 | 11,010,048 | 22,279,620 |
| 1 | Compact | 640,004 | 5,505,024 | 0 | 8,257,536 | 14,402,564 |
| 2 | Original | 40,004 | 3,743,294 | 7,486,592 | 11,010,048 | 22,279,938 |
| 2 | Compact | 640,004 | 5,505,024 | 0 | 8,257,536 | 14,402,564 |

Each logical read costs four bytes for a row or list offset,
two bytes for a second-tag comparison and four or three bytes
for an address. These are explicit accesses to the dictionary
and posting arrays. They exclude local scratch, sorting, the
shared weights, output writes, cache lines and comparisons
between weights. Means use 12,288 trials. The request sort
column counts descriptor inputs. Every implementation also
sorts each matching list descriptor once.

| Lookup | Request sort | Pairs probed | Matches sorted | Row offsets | List offsets | Tag comparisons | Addresses | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.00 | 120.00 | 43.59 | 30.00 | 87.17 | 996.48 | 31.88 | 2,589.18 |
| Stop | 120.00 | 36.83 | 10.69 | 22.89 | 21.37 | 304.17 | 31.88 | 912.93 |
| Compact | 0.00 | 120.00 | 43.59 | 240.00 | 0.00 | 872.88 | 31.88 | 2,801.42 |
| Both | 120.00 | 36.83 | 10.69 | 73.66 | 0.00 | 232.74 | 31.88 | 855.75 |

| Slice | Lookup | Probed mean / max | Comparisons mean / max | Addresses mean / max | Bytes mean / max |
|---|---|---:|---:|---:|---:|
| Pooled | Original | 120.00 / 120 | 996.48 / 1,175 | 31.88 / 64 | 2,589.18 / 3,370 |
| Pooled | Stop | 36.83 / 120 | 304.17 / 1,036 | 31.88 / 64 | 912.93 / 2,570 |
| Pooled | Compact | 120.00 / 120 | 872.88 / 1,360 | 31.88 / 64 | 2,801.42 / 3,821 |
| Pooled | Both | 36.83 / 120 | 232.74 / 841 | 31.88 / 64 | 855.75 / 2,719 |
| Bank 1 | Original | 120.00 / 120 | 996.25 / 1,175 | 31.88 / 64 | 2,588.88 / 3,338 |
| Bank 1 | Stop | 36.88 / 120 | 304.59 / 1,026 | 31.88 / 64 | 913.98 / 2,550 |
| Bank 1 | Compact | 120.00 / 120 | 872.95 / 1,360 | 31.88 / 64 | 2,801.54 / 3,821 |
| Bank 1 | Both | 36.88 / 120 | 232.99 / 835 | 31.88 / 64 | 856.67 / 2,704 |
| Bank 2 | Original | 120.00 / 120 | 996.72 / 1,168 | 31.88 / 64 | 2,589.48 / 3,370 |
| Bank 2 | Stop | 36.78 / 120 | 303.75 / 1,036 | 31.88 / 64 | 911.89 / 2,570 |
| Bank 2 | Compact | 120.00 / 120 | 872.82 / 1,353 | 31.88 / 64 | 2,801.29 / 3,817 |
| Bank 2 | Both | 36.78 / 120 | 232.49 / 841 | 31.88 / 64 | 854.82 / 2,719 |
| Earlier | Original | 120.00 / 120 | 994.09 / 1,175 | 32.30 / 64 | 2,586.83 / 3,370 |
| Earlier | Stop | 36.90 / 120 | 303.94 / 1,036 | 32.30 / 64 | 914.89 / 2,570 |
| Earlier | Compact | 120.00 / 120 | 872.12 / 1,360 | 32.30 / 64 | 2,801.15 / 3,821 |
| Earlier | Both | 36.90 / 120 | 232.84 / 772 | 32.30 / 64 | 857.81 / 2,635 |
| Later | Original | 120.00 / 120 | 998.87 / 1,171 | 31.46 / 64 | 2,591.52 / 3,236 |
| Later | Stop | 36.76 / 120 | 304.39 / 993 | 31.46 / 64 | 910.98 / 2,466 |
| Later | Compact | 120.00 / 120 | 873.65 / 1,340 | 31.46 / 64 | 2,801.68 / 3,817 |
| Later | Both | 36.76 / 120 | 232.63 / 841 | 31.46 / 64 | 853.68 / 2,719 |

## Native lookup timing

The comparison used g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 with
`-std=c++17 -Wall -Wextra -Werror -O3 -ffp-contract=off -shared -fPIC`. One thread was pinned to
logical CPU 127 on AMD EPYC 7702P 64-Core Processor.
Each bank got one warmup and eight rounds with rotating order.
Each call handles 6,144 queries, from query tags and visit budgets
through enumerating pairs, sorting, probing, sampling addresses
and writing the counters. Setup, allocating output buffers,
tag selection, lexical scoring, Found, Shared and equality checks
are outside timing. Ratios are the medians of per-round times
divided by Original within each matched round. Wall ranges show the
smallest and largest observations. CPU is thread time.

| Rounds | Lookup | Wall median ms | Range ms | Paired wall ratio | CPU median ms | Paired CPU ratio |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Original | 57.62 | 57.13–62.99 | 1.000 | 57.60 | 1.000 |
| Pooled | Stop | 54.04 | 53.13–57.53 | 0.928 | 54.03 | 0.928 |
| Pooled | Compact | 57.91 | 55.56–60.78 | 1.003 | 57.89 | 1.003 |
| Pooled | Both | 52.26 | 51.03–54.61 | 0.892 | 52.26 | 0.892 |
| Bank 1 | Original | 62.46 | 57.13–62.99 | 1.000 | 62.45 | 1.000 |
| Bank 1 | Stop | 55.95 | 53.26–57.53 | 0.899 | 55.94 | 0.899 |
| Bank 1 | Compact | 60.20 | 55.56–60.78 | 0.964 | 60.19 | 0.964 |
| Bank 1 | Both | 52.39 | 51.03–54.61 | 0.843 | 52.38 | 0.843 |
| Bank 2 | Original | 57.45 | 57.32–57.69 | 1.000 | 57.44 | 1.000 |
| Bank 2 | Stop | 53.41 | 53.13–54.18 | 0.930 | 53.40 | 0.930 |
| Bank 2 | Compact | 57.83 | 57.61–58.10 | 1.007 | 57.83 | 1.007 |
| Bank 2 | Both | 51.93 | 51.32–53.08 | 0.905 | 51.92 | 0.905 |

The host was shared. Thread time as a fraction of elapsed time
had median 99.99% and minimum 99.68%. CPU placement limits scheduler
variation but cannot exclude shared memory contention or
hypervisor delays. These timings describe this lookup only.

Qualification matched 128 actual trials across both banks and
arrival cohorts. Rotating the pair requests changed 128
ordered lists. Synthetic checks covered duplicate postings,
saturated lists, exact ties, absent terms, zero budget, partial
midpoints and address boundaries. An initial local unit test
used a repeated-column bound for the distinct-column reference.
Correcting the test's width assumption made both checks pass
before qualification.

## Limits and reproduction

The packed directory supports fewer than 2²⁴ physical addresses and
32-bit cumulative posting counts. Larger banks may need a wider
format. This offline conversion starts with the original arrays,
then materializes the new offsets, repeated tags and packed slots.
It temporarily holds both directories and sorting buffers.
The resident-size comparison assumes the other representation
can be discarded. Neither method solves incremental insertion.
Queries use 120 pair descriptors and at most 120 matches as
scratch, in addition to the shared tags, weights, counters and
64 output positions.

The comparison covers two fixed banks of 98,304 passages each.
These are F571's previously tested open stories. Each question
is asked with and without its source. The resumption point after
the 96-subword interruption is known. Document-level protections
and the trained ranking and reading assumptions come from F571.
This test checks the implementation at one configuration.
All prediction results are inherited and the closed exam
remained sealed.

Use the [Makefile](Makefile), C++17, pinned input releases under
`DATA` and a fresh `OUT`. Run `make test preflight`, inspect and
admit, then `make run verify`. Both development suites passed.
Fresh replay recompiled the kernel, checked every result and
retained the observed timing trace. Independent Python checks
rebuilt posting lists, recovered the cutoff and all selected
addresses, counted search paths by their target positions and
checked costs, timings and the decision.
