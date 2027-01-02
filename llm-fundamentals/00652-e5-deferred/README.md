# F652 · Spending scores on semantic links cleared the four-order floor

[Plan](../tasks/00640-e5-deferred.md) · [Traces and metrics](/home/user/data/research/llm-fundamentals/exp_00652/001_deferred/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The primary Cheap graph passed.** On the hardest order the number of
retained old hits rose from 520 to 529 of 580. All four orders now
cleared 522. Across all four, **493 of the same old hits** survived,
up from 482. These are different tests. The intersection itself was
85.0%. It remains below the 528 shared hits with more expensive stock
HNSW in [F640](../00640-e5-placement/README.md).

There was no real-data rescue from the chronological queue. All 7,472
endpoint searches had enough semantic neighbors to spend their entire
budget. On these graphs the result is identical to following only
similarity links at query time. An alternate graph also cleared the
four floors but failed the required comparison with its controls.

## What was held constant

Each snapshot contains the same 131,072 E5 vectors. Its base graph has
up to 30 stored semantic neighbors and two guaranteed links to adjacent
arrivals. Original places the old block first, Last puts it at the end,
Shuffle disperses it, and Half rotates the shuffled order. Keep all
eight saved graphs, the upper route, 32 pending candidates, four results
and the cap of 1,010 scores including descent.

[Pending](../00649-e5-pending/README.md) inspects chronological
neighbors first at every expansion. **Last in list** puts those two
neighbors at the end of each expansion. Both reach exactly the same
candidates through all complete lists. A final interrupted expansion
changed six Cheap and five Path top-four lists but no old hit totals.
**Deferred** stores adjacent IDs separately. Only an empty semantic
frontier can trigger a search of this queue, skipping IDs scored
elsewhere in the meantime. See [the traversal](../dev/e5_memory/deferred.cpp)
and [trace contract](trace.md).

## Retention under placement changes

Exhaustive search solved 580 of 638 old questions. Each number below
counts only those successes. “Same” is the intersection by query ID.

| Graph and query | Original | Last | Shuffle | Half | Same |
|---|---:|---:|---:|---:|---:|
| Cheap · Pending | 558 | 520 | 535 | 530 | 482 |
| Cheap · Last in list | 558 | 520 | 535 | 530 | 482 |
| Cheap · Deferred | 558 | 529 | 539 | 536 | 493 |
| Path · Pending | 558 | 521 | 535 | 537 | 488 |
| Path · Last in list | 558 | 521 | 535 | 537 | 488 |
| Path · Deferred | 562 | 526 | 539 | 538 | 492 |

Cheap gained 12 common hits and lost one against Pending, +1.90
percentage points (paired 95% interval +0.93 to +3.03). The numbers
were the same against Last in list. [Path](../00642-e5-edge/README.md)
gained seven and lost three, +0.69 points (−0.33 to +1.72).
Matching the three searches to their shortest trace per request
changed no count. We drew all 43 source articles with replacement
20,000 times with seed 652. The orders and graphs share the same
questions. This is repeated open evaluation at a single archive size.

| Changes from Pending | Original | Last | Shuffle | Half |
|---|---:|---:|---:|---:|
| Cheap gains / losses | 1 / 1 | 10 / 1 | 4 / 0 | 6 / 0 |
| Path gains / losses | 4 / 0 | 8 / 3 | 5 / 1 | 3 / 2 |

Chronological links sometimes mattered. In 77 of 2,143 successful
query-order combinations with Cheap Pending, the original base
discovery path included at least one chronological link. Only one
used it on the last hop. Both lost hits used one somewhere in their
path. The analogous figures on Path were 75 of 2,151 and six losses.
Tracing an edge in an observed path cannot establish necessity.

Of the 158 remaining Cheap misses, one target had no incoming semantic
link. Search never saw such a predecessor in 69 cases and saw one
without expanding it in 86. Two expansions stopped partway through
the neighbor list. No eligible scored target was omitted from the
returned four. These offline diagnostics never enter the search.

## Other groups

Ordinary complete-evidence counts include requests missed by the
exhaustive reference. Each list follows the order of the table above.
Last in list matched the Pending counts in this table.

| Graph and query | Old /638 | Newer /168 | Two sources /64 |
|---|---|---|---|
| Flat | 580 throughout | 146 throughout | 13 throughout |
| Cheap · Pending | 559, 521, 535, 531 | 137, 136, 135, 134 | 11, 11, 11, 11 |
| Cheap · Deferred | 559, 530, 539, 537 | 138, 136, 135, 134 | 12, 11, 11, 11 |
| Path · Pending | 558, 521, 535, 538 | 136, 136, 139, 132 | 12, 11, 11, 12 |
| Path · Deferred | 562, 526, 539, 539 | 137, 137, 139, 135 | 12, 12, 11, 12 |

Common newer hits rose from 125 to 126 on Cheap and 127 to 131 on
Path. Every method including Flat recovered only one complete
three-source set and zero four-source sets out of 32 each.

## Work and limits

For each method, charge the original four builds once, 349,194,217
scores on Cheap and 354,877,289 on Path, plus 3,773,360 lookup
scores per graph family. The stored chronology edges also affected
construction. Removing them from construction is a different test.

| Graph and order of scoring | Semantic scores | Adjacent scores | All edges inspected | Queue checks | Queue writes |
|---|---:|---:|---:|---:|---:|
| Cheap · Pending | 3,023,269 | 420,910 | 5,589,683 | 29,679,693 | 25,653,070 |
| Cheap · Last in list | 3,029,624 | 414,555 | 5,594,724 | 28,970,458 | 24,938,836 |
| Cheap · Deferred | 3,444,179 | 0 | 6,418,777 | 29,264,335 | 27,031,104 |
| Path · Pending | 3,033,239 | 410,940 | 5,463,537 | 29,668,481 | 25,443,378 |
| Path · Last in list | 3,039,708 | 404,471 | 5,468,564 | 28,966,247 | 24,736,163 |
| Path · Deferred | 3,444,179 | 0 | 6,264,063 | 29,194,372 | 26,711,073 |

The first two columns exclude upper scores and the base entry.
Cheap Deferred made 483,720 FIFO writes and zero removals. Peak
occupancy was 230 entries. Path used 471,036 writes and peaked at
222. All variants reserved 8,088 FIFO bytes, 440 extra ranked-list
bytes and 52,520 trace/event bytes per call at this cap, beyond
the original graph buffers. The arrays for all searches took
1,018,986,720 bytes before compression and 154,851,156 after.
Additional expansions and edge inspections prevent a speed claim.
A simpler implementation should test semantic search at earlier
prefix sizes before assuming it can always fill the allowance.

## Verification

All 27 admission checks passed. The three searches got 186 of 192
early cues and two under displacement. Synthetic controls included
rescue on a chain, a semantic bridge, repeated offers, ties and
truncated expansions. We reproduced every F649 Pending trace and
verified actual similarity calls on both original and altered routes.
An [independent base replay](../dev/e5_memory/deferred_verify.py)
rebuilt neighbor visits and queues. The [outcome audit](../dev/e5_memory/deferred_audit.py)
reconstructed top four, earlier paths, intersections, matched cutoffs
and paired effects. No closed exam access.

Use the F649 environment and inputs plus its eight archived traces.

```sh
cd llm-fundamentals/00652-e5-deferred
out=$(mktemp -d)
make setup check OUT="$out"
make run replay score audit OUT="$out"
```
