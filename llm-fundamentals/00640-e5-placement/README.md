# F640 · Does retrieval survive a different arrival order?

[Compare orders and shared successes](/home/user/data/research/llm-fundamentals/exp_00640/001_placement/index.html) · [Artifacts](/home/user/data/research/llm-fundamentals/exp_00640/001_placement/) · [Plan](../tasks/00628-e5-placement.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**No, by the predeclared standard.** The cheaper graph retained 545
of 580 old hits when the targets were near the beginning. On changing
only their placement, retention fell to **514, 519 and 517**. Each
missed the target of 522. Every order still used fewer similarity
scores than scanning the archive. Keeping the original expensive graph
and limiting its search met the quality floor in every order.

**458 of the same 580 successes** survived all four orders with cheap
construction. Stock HNSW kept 528 in common. The two-tree method kept
only 45. The cheaper graph remains useful as a baseline, especially on
dispersed targets. A single favorable order overstates its reliability.

## Same questions, four placements

Freeze the [F624](../00624-e5-growth/README.md) E5 embeddings and all
934 questions. Query once per question at 131,072 visible passages.
Original reuses [F639](../00639-e5-cap/README.md). Last moves the
first 1,024 to the end. Shuffle permutes all records with seed 632.
Half rotates that same permutation by 65,536. Rebuild both graphs from
scratch per changed order. Each build inserts one vector at a time with
seed 624. The two scattered orders are related. This experiment measures
retrieval from a completed archive under different build histories.

A hit needs all annotated evidence in four returned IDs. Of 638 old
questions, a full scan solved the same 580 across all four placements.
Every table entry below counts **only those that Flat solved**.
H32 is [F631](../00631-e5-graph/README.md) stock HNSW, width 32.
Cut truncates its score trace, Same uses bounded traversal of stock,
Bound uses the same traversal after cheaper construction. The three
[F632](../00632-e5-dual/README.md) tree paths each use 2,020 scores
per request, twice the final ceiling of the bounded graph.

| Method | Original | Last | Shuffle | Half | All four | At least one |
|---|---:|---:|---:|---:|---:|---:|
| WideTime | 325 | 485 | 88 | 77 | 48 | 502 |
| WideNear | 291 | 409 | 211 | 195 | 75 | 502 |
| Dual | 381 | 521 | 127 | 122 | 45 | 543 |
| H32 | 561 | 549 | 554 | 555 | 528 | 571 |
| Cut | 561 | 549 | 554 | 555 | 528 | 571 |
| Same | 561 | 549 | 554 | 555 | 528 | 571 |
| Bound | 545 | 514 | 519 | 517 | 458 | 566 |

Bound kept 458 hits in all four orders, 64 in three, 27 in two and 17
in one. Fourteen never survived. The union is a diagnostic. A deployed
index cannot pick the favorable order using the answer. Dual actually
beat Bound by seven on Last, then lost by 392 and 395 on the two
scattered streams.

| Order | Bound all / 638 | Lost from Flat | Gained outside Flat | Retention [95%] | vs Same in percentage points [95%] |
|---|---:|---:|---:|---|---|
| Original | 547 | 35 | 2 | 94.0% [91.5, 96.2] | −2.76 [−5.19, −0.56] |
| Last | 516 | 66 | 2 | 88.6% [84.7, 92.2] | −6.03 [−8.83, −3.61] |
| Shuffle | 519 | 61 | 0 | 89.5% [86.3, 92.5] | −6.03 [−9.29, −3.02] |
| Half | 518 | 63 | 1 | 89.1% [85.5, 92.4] | −6.55 [−9.43, −3.85] |

Resample the 43 source articles in pairs, 20,000 draws with seed
640. The target applies to point estimates. All three new intervals
include 90%. A change of seed, placement or article population could
change the result. The losses against Same consistently exclude zero.
Timing and query differences do not explain this comparison. Several
construction rules changed together.

## Other cases and work

| Bound cases | Flat successes | Original | Last | Shuffle | Half |
|---|---:|---:|---:|---:|---:|
| One old question per target, 192 | 171 | 161 | 158 | 159 | 154 |
| Newer, 168 | 146 | 135 | 129 | 130 | 131 |
| Two sources, 64 | 13 | 11 | 11 | 11 | 11 |
| Three sources, 32 | 1 | 1 | 1 | 1 | 1 |
| Four sources, 32 | 0 | 0 | 0 | 0 | 0 |

Of the 146 exact newer hits, 115 survived all orders. Bound found
at least one witness in 23, 18, 17 and 20 four-source requests,
without once returning a complete set. The task does not test answering.

| Order | Bound inserts | 934 reads | Combined | H32 combined | Write p95 / max | Read p95 / max |
|---|---:|---:|---:|---:|---:|---:|
| Original | 87,094,009 | 701,700 | 87,795,709 | 428,546,736 | 886 / 1,100 | 989 / 1,010 |
| Last | 86,950,495 | 681,464 | 87,631,959 | 429,144,162 | 882 / 1,108 | 969 / 1,010 |
| Shuffle | 87,638,360 | 690,939 | 88,329,299 | 429,361,582 | 886 / 1,080 | 1,010 / 1,010 |
| Half | 87,511,353 | 678,510 | 88,189,863 | 428,972,513 | 882 / 1,106 | 970 / 1,010 |

Full scan costs 122,421,248 scores here. The hard upper bound of
146,347,134 for all Bound operations exceeds that, while the observed
bill was lower on all four streams. F639 also paid for 5,362 earlier
requests. Do not compare totals across the two workloads. Each row
counts a single deployment. Extra diagnostic stock lookups and offline
audits are excluded. Native insertions took 38.6–40.4 s for each new
bounded build. The three paired builds ran concurrently for 197.1 s
including tracing, stock controls and saves. This is no speed benchmark.

## Verification

All 24 [admission checks](../dev/e5_memory/place_gate.py) passed. A
fresh full-archive scan reproduced all 934 rankings in every placement.
There were no top-four boundary ties. Deliberately using arrival positions
as original IDs kept 0/580 on every changed order. The first 192 unique
early targets reproduced F639's 190 exact, 189 stock, 188 Same and
186 Bound hits. All four got two after displacement. Instrumented kernel,
edge replacement, tie and reload checks ran again before admission.

The [runner](../dev/e5_memory/place_run.py) saved each graph and replayed
all four traces per query. The three replays took 18.0 s in parallel,
checking 6,120,704 trace scores and 7,453,477 cached edge scores.
All nodes were reachable. Maximum new score error against float64 was
below 2 × 10⁻⁷. The [scorer](../dev/e5_memory/place_score.py) translates
graph IDs once and leaves canonical tree IDs intact. The
[independent audit](../dev/e5_memory/place_audit.py) checked every
order, source, cost, saved index, outcome and interval against the
recorded decisions. The [core](../dev/e5_memory/cap_index.hpp) is unchanged.

Verified 1 January 2027 · Tag `exp/00640`. Plan `89cd6101`, execution
and independent verification `f026e73e`. Use the archived F624, F631,
F632, F639 results and F631 hnswlib source package on a compatible
Linux AVX2 machine. No training or closed exam.

```sh
make -C llm-fundamentals/00640-e5-placement all OUT="$(mktemp -d)"
```
