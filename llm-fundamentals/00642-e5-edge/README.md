# F642 · Keeping a two-step route when replacing a link

[Plan](../tasks/00630-e5-edge.md) · [Data, work logs and snapshots](/home/user/data/research/llm-fundamentals/exp_00642/001_edge/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The rule did not pass.** More vertices kept an incoming link, but
only **460 of 580** original successes survived every placement, against
458 before. It gained 21 and lost 19. The paired difference was +0.34
percentage points with a 95% interval of −1.88 to +2.74. Two orders
missed the 522 requirement. Do not replace the baseline with this rule.

## One change at publication

When a new point v selects u, it also offers u → v. A full base list
of 30 semantic links can accept the offer if it beats the worst link.
[Bound](../00639-e5-cap/README.md) evicts that worst link.
**Path** first looks for an alternative u → w that can be replaced by
u → v → w. Require v to have already selected w, and each of the two
new legs to be strictly shorter than u → w. Remove the farthest
qualifying link, or the original worst if none qualifies. This ensures
a path at publication time. Subsequent writes or limited search can
still make it unusable.

The [build](../dev/e5_memory/edge_build.py) overlays one
[store method](../dev/e5_memory/edge_store.hpp) on pinned F639 sources
in a temporary directory. Query code, upper-level rules, eligibility
and distance budgets are unchanged. The rule uses cached distances
and at most 16 × 30 × 16 extra ID tests per write. It adds no direct
similarity calls. Later searches can still visit different points.

## Four arrival orders

Rebuild the four [F640](../00640-e5-placement/README.md) streams.
Original places old records first, Last puts that block at the end,
Shuffle scatters them and Half rotates the same scatter by half the
archive. Ask the same 934 endpoint questions. All controls come from
the matching order. Same runs the same bounded traversal on the more
expensive stock graph. Each old count is a subset of the **same 580**
exact successes among 638 old questions. Require all support in four
returned passages. Gains and losses are against Bound among those 580.

| Order | Same | Bound | Path | Gained | Lost | Path all old / 638 | Path versus Bound, points [95%] |
|---|---:|---:|---:|---:|---:|---:|---|
| Original | 561 | 545 | 549 | 11 | 7 | 549 | +0.69 [−0.66, +2.09] |
| Last | 549 | 514 | 509 | 10 | 15 | 509 | −0.86 [−2.45, +0.74] |
| Shuffle | 554 | 519 | 520 | 15 | 14 | 520 | +0.17 [−2.17, +2.88] |
| Half | 555 | 517 | 527 | 19 | 9 | 528 | +1.72 [+0.26, +3.48] |
| All four | 528 | 458 | 460 | 21 | 19 | — | +0.34 [−1.88, +2.74] |

The primary shared comparison resamples 43 source articles together
across orders, 20,000 draws with seed 642. The apparently better Half
result is one of four correlated secondary comparisons. On newer
records Path kept 133, 133, 136 and 131 of 146 exact hits, with 123
in common versus Bound's 115. For two sources it kept 11, 11, 11
and 12 out of 13. Both graphs kept the one successful three-source
case in every order. Flat and both graphs failed all four-source cases.

## Were old targets isolated?

A semantic incoming link excludes both temporal neighbors and all
upper levels. The [topology check](../dev/e5_memory/edge_geometry.py)
works offline. The last two columns use distinct target positions for
the exact old successes.

| Order | No inbound link in all 131,072, Bound → Path | Old targets with none | Mean inbound links to old targets |
|---|---:|---:|---:|
| Original | 385 → 247 | 1 → 0 | 34.9 → 38.4 |
| Last | 368 → 226 | 0 → 0 | 13.2 → 13.4 |
| Shuffle | 423 → 284 | 0 → 0 | 20.1 → 20.1 |
| Half | 351 → 233 | 0 → 0 | 20.9 → 21.3 |

Zero incoming links cannot explain the previous failures on changed
orders. Early arrivals had many more incoming links than late ones.
This association does not show that increasing degree alone would help.
A better diagnostic would trace whether a query reached any useful
predecessor and which other branches consumed its budget.

## Work including all writes

| Order | Victim changed | Extra ID tests | Scores inserting | Scores searching | Total | Write max | Search max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 206,532 | 104,327,110 | 88,515,926 | 713,608 | 89,229,534 | 1,100 | 1,010 |
| Last | 208,370 | 105,084,549 | 88,353,763 | 687,577 | 89,041,340 | 1,107 | 1,010 |
| Shuffle | 208,695 | 105,070,371 | 89,089,865 | 698,412 | 89,788,277 | 1,080 | 1,010 |
| Half | 209,119 | 105,573,018 | 88,917,735 | 693,791 | 89,611,526 | 1,108 | 1,010 |

All individual caps held. Each total was less than the 122,421,248
scores of Flat. The rule changed the victim on 832,716 offers across
the builds, using up to 5,529 extra ID checks in one insertion and
14.58–14.68 million extra cached-distance comparisons per build before
checking the second legs. Hardware time cannot be inferred from the
score difference. Owned graph allocation was 504,501,392 bytes plus
168 bytes of instrumentation per serial worker. Snapshots took
423.69–423.74 MB each. Four single-thread workers ran concurrently for
46.31 s including saves. Offline reload and query checks took 10.86 s
more. These timings use temporary memory-backed storage.

## Reproduction

[Admission](../dev/e5_memory/edge_gate.py) passed 24 checks. The new
binary replayed all 3,736 old endpoint answers with matching counters.
For the early 192 distinct targets, Flat, stock, Same and Path found
190, 189, 188 and 187 respectively, with two after displacement for
each. The original kernel counter probe, an [alternate link fixture](../dev/e5_memory/edge_probe.cpp),
reload checks and [synthetic topology tests](../dev/e5_memory/test_edge_geometry.py)
ran first. The [runner](../dev/e5_memory/edge_run.py) saved and
replayed every graph, including all cached distances and query traces.
A [separate audit](../dev/e5_memory/edge_audit.py) verified the
[scored](../dev/e5_memory/edge_score.py) decisions, remapped distances,
operation accounting and paired intervals. One seed, related placements,
no new texts, no language training or closed exam.

Verified 1 January 2027 · Tag `exp/00642`. Plan `c2110c7e`,
replacement `9705c064`, admission `2cbf49ba`, execution `1d860fff`,
scoring `928852f8`, audit `df898b79`. Requires the F640 archives
and their prerequisites, the same Linux AVX2 setup and enough working
memory for four concurrent builds.

```sh
make -C llm-fundamentals/00642-e5-edge all OUT="$(mktemp -d)"
```
