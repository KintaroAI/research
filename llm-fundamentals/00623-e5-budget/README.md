# F623 · Where should 16 extra comparisons go?

[Inspect 500 requests](/home/user/data/research/llm-fundamentals/exp_00623/001_budget/index.html) · [Plan](../tasks/00611-e5-budget.md) · [F622](../00622-e5-middle/README.md) · [Logs and rankings](/home/user/data/research/llm-fundamentals/exp_00623/001_budget/)

**Opening more pairs reached 392/470 complete conversation returns.**
Opening more groups of eight stayed at 388. Both changes cost exactly
8,000 extra comparisons over 500 requests. The final expansion cleared
the target of 390 below 133,692 comparisons. Its lead is uncertain.
The seven new losses all happened during ranking.

**Verified 1 January 2027** · Source `exp/00623`, live search at
`a1460086`. One CPU replay with frozen E5-base-v2. No training,
generated answers on public data, or access to the closed exam.

## The comparison

Each history contains only observations up to its query. Build
[F615](../00615-e5-short/README.md) windows of 120 content WordPieces
with eight overlap. Reuse the cached 768-dimensional vectors and group
by F444 similarity with seed 610 before seeing the cue. Pair adjacent
windows. Recursively normalize the sum of each pair, passing a lone
child through. Use float64 for pairs and float32 above them.

| Search | Octets kept | Quartets kept | Pairs kept | Original windows scored |
|---|---:|---:|---:|---:|
| A | 32 | 16 | 8 | ≤16 |
| Early | 40 | 16 | 8 | ≤16 |
| Late | 32 | 16 | 16 | ≤32 |

Score eligible children only. Rank distinct sessions by their best
visited original window and break ties by first occurrence. The final
reader gets at most four original records in every arm. A query still
scores **all** octets. That step is linear in history length. This is
an allocation test for a fixed tree. The [next study](../../MEMORY_SIX_HOURS.md)
addresses online insertion and growing depth.

## LongMemEval S

All columns except work count questions. All 14 requiring more than
four sessions remain in the denominator. All 30 without support
returned evidence and count toward work. No refusal policy was applied.

| Search | All /470 | Any /470 | Single /170 | Multiple /300 | Reads /500 |
|---|---:|---:|---:|---:|---:|
| A | 388 | 454 | 159 | 229 | 119,168 |
| Early | 388 | 453 | 158 | 230 | 127,168 |
| Late | **392** | **455** | 159 | **233** | 127,168 |

| Change | Retained | Gained | Lost | Net 95% interval | Sign p |
|---|---:|---:|---:|---:|---:|
| Early over A | 386 | 2 | 2 | −4 to 4 | 1.00 |
| Late over A | 381 | 11 | 7 | −4 to 12 | .481 |
| Late over Early | 380 | 12 | 8 | −5 to 13 | .503 |

Question-level paired resampling used 20,000 draws, seed 617. The
intervals include zero and omit seed variation and repeated reuse of
the panel. Late improved two-session returns from 201 to 204 of 229
and three-session returns from 24 to 26 of 39. Four-session returns
fell from four to three of 18. Confirm on fresh histories before adopting.

A descriptive [overlap check](overlap.py) puts the total in context.
The F612 scan with 480-token windows also got 392, at 133,692 comparisons.
Late kept 374, lost 18 and gained 18. Against the **same short windows**
scanned exhaustively, it kept 385/407, lost 22 and gained seven. The
short scan used 503,731 comparisons. Embedding length matters for the
first comparison. Neither scan ran inside the search.

## What became reachable?

| Search | All sources after first cut | After middle | At leaf scoring | Final four |
|---|---:|---:|---:|---:|
| A | 470 | 460 | 414 | 388 |
| Early | 470 | 459 | 415 | 388 |
| Late | 470 | 460 | 441 | 392 |

* Early kept every required session's globally strongest window at
  the first cut on 409 questions, up from 392. At the next cut both
  were back to 325. On the six F618 losses where the best **previously
  visited** passage was lost early, Early restored it on one and solved
  one. Late solved two with different windows.
* Of 46 questions that lost a required session at A's pair selection,
  Late returned all sessions to the candidate pool on 27. Only eight
  made the final four. In 19 cases reranking could still help. Early
  restored three to the pool and solved one. The two cohorts overlap.
* Late preserved every window visited by A. A new competing passage
  can still raise another session above a needed one. This explains
  all seven Lost cases. The number of requests returning fewer than
  four distinct sessions dropped from 19 to one.

## Work and other checks

| Search | Octet / quartet / pair / leaf comparisons | Cached p50 / p95 ms | Mean returned bytes |
|---|---|---:|---:|
| A | 63,185 / 31,986 / 15,998 / 7,999 | .303 / .546 | 51,033 |
| Early | 63,185 / 39,986 / 15,998 / 7,999 | .334 / .585 | 51,172 |
| Late | 63,185 / 31,986 / 15,998 / 15,999 | .322 / .564 | 50,905 |

Rotated CPU query order on one host, including cached vector lookup.
No online encoder timing. Mean build time was about 40.25 ms per
history including 37.43 ms for ordering and preparing ordered vectors.
Each tree stored an average of 4,259,543 bytes of summaries and
3,094,923 bytes of leaf vectors, excluding text, addresses and workspace.
The comparison counts exclude independent auditing and full-table replay.

| Other open retrieval checks | A all / any | Early | Late |
|---|---:|---:|---:|
| MuSiQue /2,417 | 623 / 2,276 | 623 / 2,276 | 636 / 2,284 |
| LoCoMo-Plus /401 | 1 / 33 | 1 / 33 | 1 / 29 |
| Original NoLiMa 16 and 256 /58 each, all | 42 and 15 | 42 and 15 | 42 and 16 |
| Fixed NoLiMa 16 and 256 /58 each, all | 18 and 3 | 18 and 3 | 18 and 3 |

Late gained 20 MuSiQue questions and lost seven. It spent 129,778
comparisons against 101,300 for each other search. Those archives were
too small for Early to spend its allowance. No matched-cost claim there.
Rotating the fixed NoLiMa cues left one and zero hits. Synthetic copy
with complete evidence recovered seven of eight at each size for all
arms. The local chains got one complete set of three at each size
despite finding at least one source on each question. See `open.json`
for each panel and the individual rows under `open/`.

## Reproduce and check

From the root, with the topic virtual environment and the archived
inputs from F615, F618 and F622, run

```sh
fresh="$(mktemp -d)"
make -C llm-fundamentals/00623-e5-budget all OUT="$fresh"
```

[Qualification](../dev/e5_memory/budget_gate.py) passed 19 checks.
The open suite verified the six pinned input files, gold and damaged
controls. Both planted boundary misses were restored only by widening
the intended cut. All arms passed 32 tied and incomplete lengths, four
real exhaustive searches including a singleton tail, and the fixed
upstream choices for Late. The implementation reproduced F622 A across
3,637 questions and independently replayed all 10,911 rankings and
charged reads. [The audit](../dev/e5_memory/budget_audit.py) recounted
the denominator, previous cohorts, losses and confidence intervals.
The setup and final CUDA tests passed. The offline page passed five
viewport checks at 320–1,200 pixels. See [search](../dev/e5_memory/budget.py)
and [the matched evaluation loop](../dev/e5_memory/middle_open.py).
