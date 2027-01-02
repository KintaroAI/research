# F655 · Semantic search stayed above 96% as memory grew

[Plan](../tasks/00643-e5-walk.md) · [Artifacts](/home/user/data/research/llm-fundamentals/exp_00655/001_walk/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The growing graph passed both requirements at all eight sizes.**
It kept 558 of 580 exact old hits at the end. **539 of those 580**
remained correct at every size. The earlier Pending search kept 540
throughout at the same score cost. This stream shows no clear advantage
for deferring chronological links. No lookup used the fallback.

Search plus construction took 91.44 million similarity comparisons,
41.18% of exhaustive search on these requests. The semantic traversal
inspected 16.4% more graph edges than Pending. Counting scores alone
cannot show a speedup.

## Which answers survived?

Replay only the [Cheap graph](../00639-e5-cap/README.md) available at
each point in the original arrival order. **Flat** counts how many of
the 638 original questions have their supporting passage in the exact top
four. Other columns count those same hits retained. **Bound** is the
original beam. **Pending** keeps additional candidates and follows
adjacent arrivals immediately. **Deferred** saves those links until
it runs out of semantic candidates, as in [F652](../00652-e5-deferred/README.md).
Both charge the descent against the stated score cap. **Throughout**
requires success with exact and Deferred search at every size so far.

| Passages | Cap | Flat | Bound | Pending | Deferred | Retained | Throughout | Returned | Dropped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 352 | 632 | 627 | 627 | 627 | 99.21% | 627 | — | — |
| 2,048 | 446 | 631 | 626 | 626 | 625 | 99.05% | 622 | 0 | 4 |
| 4,096 | 540 | 628 | 619 | 619 | 620 | 98.73% | 617 | 2 | 4 |
| 8,192 | 634 | 624 | 618 | 618 | 619 | 99.20% | 610 | 5 | 3 |
| 16,384 | 728 | 616 | 609 | 609 | 608 | 98.70% | 599 | 2 | 5 |
| 32,768 | 822 | 606 | 584 | 589 | 591 | 97.52% | 582 | 1 | 8 |
| 65,536 | 916 | 596 | 572 | 575 | 575 | 96.48% | 560 | 7 | 13 |
| 131,072 | 1,010 | 580 | 545 | 558 | 558 | 96.21% | 539 | 6 | 9 |

Returned means an earlier hit missed at the previous size and found
again. Dropped requires that Flat still succeeds. Flat itself lost 52
of its initial hits as other passages arrived. At the last doubling two
earlier graph misses fell out of the reference. Among the final 558,
19 had been missed at some intermediate size. These are retrieval
changes with fixed embeddings. There was no learning or weight drift.

At the endpoint Deferred lost 22 of Flat's successes and found one
other old target. Its retention interval was 94.27–97.89%. Against
Pending it gained one hit and lost one. The difference interval was
−0.48 to +0.53 percentage points. Every earlier interval also contained
zero (20,000 paired draws across 43 articles, seed 655). The same
questions recur. Retention over one arrival order differs from [the
four-order test](../00652-e5-deferred/README.md), which favored Deferred.

| Final complete retrieval | Flat | Bound | Pending | Deferred |
|---|---:|---:|---:|---:|
| First question for each old target /192 | 171 | 162 | 164 | 164 |
| New questions /168 | 146 | 135 | 137 | 138 |
| Two supports /64 | 13 | 11 | 11 | 12 |
| Three supports /32 | 1 | 1 | 1 | 1 |
| Four supports /32 | 0 | 0 | 0 | 0 |

The result is strongest on a single old source. Even exhaustive
ranking rarely retrieves every required source on multi-fact questions.

## What did it cost?

| Passages | Cumulative Deferred | Cumulative Flat |
|---:|---:|---:|
| 1,024 | 598,100 | 784,384 |
| 2,048 | 1,361,711 | 2,353,152 |
| 4,096 | 2,796,619 | 5,490,688 |
| 8,192 | 5,635,093 | 11,765,760 |
| 16,384 | 11,294,138 | 24,315,904 |
| 32,768 | 22,529,209 | 49,416,192 |
| 65,536 | 45,122,222 | 99,616,768 |
| 131,072 | 91,436,857 | 222,038,016 |

Each method pays for earlier writes once and every eligible lookup,
766 requests through each of seven sizes and 934 at the end.
Construction accounted for 87,094,009 graph comparisons. Both extended
traversals used 4,342,848, the full allowance at every lookup. Matching
the shorter trace or removing any rescues left the results unchanged.
Edge inspections totaled 6,772,267 for Pending and 7,880,864 for Deferred.
Neither the ratio nor a latency advantage follows for other read rates.

**Path control.** Only the final altered graph was archived in
[F642](../00642-e5-edge/README.md). Deferred reproduced 562/580
there versus 558 with Pending and 549 with the original beam. No
earlier graph was inferred from it.

## Verification

The [prerequisites](../dev/e5_memory/walk_gate.py) checked the source
hashes, all 7,230 original beam responses, 3,736 prior traversal traces,
192 actual and displaced targets, and native control fixtures. The
[replay](../dev/e5_memory/growth_walk.py) validated addresses, queue
events, candidate distances and endpoints. An independent [audit](../dev/e5_memory/walk_audit.py)
recounted [the scores](../dev/e5_memory/walk_score.py), costs, intervals
and IDs. Open data, CPU only, code at `6e6697f1`. Use the archived
snapshots and pinned HNSW source. The closed exam stayed sealed.

```sh
cd llm-fundamentals/00655-e5-walk
out=$(mktemp -d)
make setup check OUT="$out"
make run replay score audit OUT="$out"
```
