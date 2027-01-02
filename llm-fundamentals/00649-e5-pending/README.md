# F649 · Continuing graph search recovered old answers in every order

[Inspect the queues](/home/user/data/research/llm-fundamentals/exp_00649/001_pending/index.html) · [Traces and reports](/home/user/data/research/llm-fundamentals/exp_00649/001_pending/) · [Plan](../tasks/00637-e5-pending.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The original search stopped too soon on some questions.** On
the cheaper graph, 482 of the same 580 old successes survived all
four insertion orders, up from 458. No previously shared success
was lost. The control that continued by taking the middle candidate
kept 474. The lead over that control is uncertain. We also missed the
per-order target of 522 by two when older passages were inserted last.
Both graphs failed the full test.

## Why keep a second list?

[The original search](../00639-e5-cap/README.md) keeps the 32 closest
passages it has scored. Some have already had their links explored.
Once all 32 have been explored, search stops even if it has hundreds
of similarity checks left. The next closest passage can still have
a useful link.

Keep a second list for the best 32 waiting passages, removing each
as its links are explored. This list also drops worse candidates
when full. Keep the best four answers separately. Reproduce the
original score sequence and decision exactly before extending it.
**Pending** next opens the closest waiting candidate. **Shift**
instead takes the middle one on each additional expansion. Neither
sees the expected answers. Both reached exactly 1,010 similarity
scores for every request, so cutting each pair to equal length changed
nothing. We did not equalize CPU operations or wall time.

## Which hits survive placement?

Use the [F640](../00640-e5-placement/README.md) cheap construction and
the [F642](../00642-e5-edge/README.md) alternate edge replacement
on the same 131,072 E5 passages. Last moves the original 1,024 to
the end. Half rotates Shuffle by half the archive. A hit requires all
evidence within four returned IDs. Entries below count only the 580
of 638 old questions solved by exhaustive search.

| Graph and method | Original | Last | Shuffle | Half | Same hits in all four |
|---|---:|---:|---:|---:|---:|
| Cheap · Base | 545 | 514 | 519 | 517 | 458 |
| Cheap · Shift | 547 | 520 | 524 | 525 | 474 |
| Cheap · Pending | 558 | 520 | 535 | 530 | 482 |
| Path · Base | 549 | 509 | 520 | 527 | 460 |
| Path · Shift | 552 | 516 | 528 | 535 | 472 |
| Path · Pending | 558 | 521 | 535 | 537 | 488 |

On Cheap, Pending gained 24 common hits over Base, +4.14 percentage
points (paired 95% interval +2.45 to +6.02). Compared with Shift
it gained 16 and lost eight, +1.38 points (−0.23 to +3.11). On
Path the gains were +4.83 points over Base (+3.01 to +6.76) and
+2.76 over Shift (+1.02 to +4.58). Path still missed the floor by
one. Both use the same 43 source articles resampled in 20,000 paired
draws with seed 649. The second graph is a sensitivity check on the
same questions. The more expensive stock graph retained 528 common
hits in F640.

## Where did the extra hits come from?

Each gained old answer arrived via a semantic link on the final hop.
The path back to the original frontier began with a candidate that
Base had dropped (39/48 on Cheap, 33/46 on Path) or rejected outright.
These are query and placement combinations, including repeated questions.
An earlier chronological link could still have helped.

For each remaining miss, find every base passage with a semantic
link to the target. Count the furthest search got along any such
path. When search found a target it always returned it in these
eligible cases. The main losses happen before the target is scored.

| Furthest stage on an old miss | Cheap Base | Cheap Pending | Path Base | Path Pending |
|---|---:|---:|---:|---:|
| No semantic link into target | 1 | 1 | 0 | 0 |
| No predecessor reached | 104 | 73 | 95 | 71 |
| Best progress was rejection | 57 | 25 | 57 | 23 |
| Entered list and later dropped | 61 | 42 | 63 | 36 |
| Still waiting at limit | 2 | 34 | 0 | 38 |
| Interrupted while scanning neighbors | 0 | 2 | 0 | 1 |
| Target scored but absent from top four | 0 | 0 | 0 | 0 |

[The diagnostic](../dev/e5_memory/pending_paths.py) inspects incoming
links only after the searches finish. None of this information is
available to the running search. A useful next control is to spend
fewer scores on chronological neighbors, keeping the same stored graph
and maximum work. On scattered input these neighbors may add little,
but dropping them can hurt on coherent input. Require both.

## Ordinary retrieval and multiple sources

These counts include all annotated requests, including any that flat
search missed. Each list follows Original, Last, Shuffle, Half.

| Graph and method | Old /638 | Newer /168 | Two /64 |
|---|---|---|---|
| Flat | 580 in all | 146 in all | 13 in all |
| Cheap · Base | 547, 516, 519, 518 | 135, 129, 131, 132 | 11, 11, 11, 11 |
| Cheap · Shift | 548, 521, 524, 526 | 138, 136, 131, 133 | 12, 11, 11, 11 |
| Cheap · Pending | 559, 521, 535, 531 | 137, 136, 135, 134 | 11, 11, 11, 11 |
| Path · Base | 549, 509, 520, 528 | 133, 133, 136, 132 | 11, 11, 11, 12 |
| Path · Shift | 552, 516, 528, 536 | 135, 134, 138, 133 | 12, 12, 11, 12 |
| Path · Pending | 558, 521, 535, 538 | 136, 136, 139, 132 | 12, 11, 11, 12 |

For three sources all methods got one complete set in 32. For four
all got zero in 32, even with exact search. Better graph traversal
alone cannot make a single similarity ranking solve this task.

## Work and verification

Across four orders, each with 934 endpoint queries, Cheap used
349,194,217 build scores, Path 354,877,289. These were charged from
the archived insertions, with no rebuild. Include those costs once
per order for each strategy.

| Graph and search | Query scores | Inspected edges | Queue checks | Queue writes |
|---|---:|---:|---:|---:|
| Cheap · Base | 2,752,613 | 3,753,984 | 11,355,798 | 7,350,841 |
| Cheap · Shift | 3,773,360 | 5,459,301 | 29,387,034 | 24,052,812 |
| Cheap · Pending | 3,773,360 | 5,589,683 | 29,679,693 | 25,653,070 |
| Path · Base | 2,793,388 | 3,739,921 | 11,414,307 | 7,373,556 |
| Path · Shift | 3,773,360 | 5,350,508 | 29,402,989 | 23,955,491 |
| Path · Pending | 3,773,360 | 5,463,537 | 29,668,481 | 25,443,378 |

Cheap used 736.8 scores per query before continuation, Path 747.7.
Each could extend 3,572/3,736 queries. More scores and queue work
paid for the gains. The fixed queues and degree preserve the original
logarithmic score bound at fixed vector dimension. This is an endpoint
quality check. No latency or scaling advantage was tested.

Each graph reported 504,501,392 allocated bytes and 136,192 scratch
bytes. The extra ranked lists occupied 440 bytes, and per-call trace
and event buffers reserved 48,480 bytes. Both policies across all
snapshots produced 618,950,720 array bytes, compressed to 102,153,135.
Interpreter, replay and offline inspection memory cost extra.

All 30 admission checks passed. On 192 early questions both new
methods got 186, versus two with displaced targets. All 7,472 old
lookups reproduced the saved decisions and work counters. The
[native extension](../dev/e5_memory/pending.cpp) checked each original
expansion. We verified every score against the original vectors,
[rebuilt both queues](../dev/e5_memory/pending_verify.py) from
the saved edges and events, and [independently reranked](../dev/e5_memory/pending_audit.py)
all cutoffs and counted successes using persistent IDs. The original
route verifies upper-level traversal. The independent walk checker
reconstructs the base only. The viewer passed 16 offline desktop and mobile
views and 880 example selections. The closed exam stayed sealed.

## Reproduce

Use the archived F624, F631, F632, F639, F640 and F642 outputs, AVX2,
the pinned F631 source archive and the existing CPU environment.
See [the trace format](trace.md) and [scoring](../dev/e5_memory/pending_score.py).

```sh
cd llm-fundamentals/00649-e5-pending
out=$(mktemp -d)
make setup check OUT="$out"
make run replay score audit page OUT="$out"
```
