# F663 · Six-bit graphs cleared the retrieval floor in every placement

[Inspect placements and individual hits](/home/user/data/research/llm-fundamentals/exp_00663/001_six/index.html) · [Plan](../tasks/00651-e5-six.md) · [Data](/home/user/data/research/llm-fundamentals/exp_00663/001_six/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Passed on four known orders.** At 131,072 passages the worst case
retained **533/580** raw exact hits (91.90%), 11 above the floor.
Each index took about 97 MB on disk against 424 MB raw. All four
builds and their queries individually used fewer scores than an
exhaustive endpoint scan. Lookup still expands the vectors. There is
no demonstrated reduction in resident memory.

## What changed?

After [F661](../00661-e5-orders/README.md) missed the floor in two
orders, change only passage key precision. Encode each row as
768 signed six-bit values with one float32 scale (580 bytes).
The native index uses the decoded, normalized keys for construction,
navigation and scoring. Preserve the same graph seed, query vectors,
Deferred traversal, four returned addresses and order maps. Charge
a full build plus 934 queries for each order. Compare the previous
four-bit graph, the raw graph, and exhaustive search.

| Order | Raw hits | Four-bit | Six-bit | Gained vs raw | Lost vs raw | Difference vs raw, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|
| Original | 558 | 545 | 557 | 8 | 9 | −1.15 to +0.69 |
| First 1,024 last | 529 | 514 | 533 | 23 | 19 | −2.69 to +3.74 |
| Shuffle | 539 | 520 | 536 | 11 | 14 | −2.12 to +1.03 |
| Rotated shuffle | 536 | 529 | 538 | 18 | 16 | −1.83 to +2.71 |
| Same hits in all orders | 493 | 460 | 492 | 25 | 26 | −2.99 to +3.06 |

The last row is a stricter diagnostic. The six-bit intersection
retained 84.83%, below 90%. Of the 580 raw exact successes, 11 never
survived any order. Eight survived once, 19 twice and 50 three times.
Compared with four bits the intersection added 55 and lost 23
(+5.52 points, interval +1.10 to +9.57). Compared with raw it shared
467. Similar totals can hide different losses.

Use the same 20,000 paired resamples of 43 articles (seed 663),
masking by raw exact hits in each draw. Six bits minus four in order
had intervals +0.56 to +3.46, +0.42 to +6.07, +0.36 to +5.49 and
−1.26 to +4.57 points. The tests reuse one open corpus after a
precision failure. These intervals are descriptive and establish
neither equivalence nor generalization to arbitrary placements.

## What still fails?

The exhaustive six-bit scan retained **all 580** eligible old hits.
Across four orders every graph miss was absent from the scored base
set. None could be recovered by reranking those candidates. The
per-order counts were 23, 47, 44 and 42. No arrival rescue fired.
Zero boundary ties affected graph choices. More precision alone is
unlikely to solve this remaining discovery problem.

| Six-bit graph | Old /638 | First /192 | Newer /168 | Two /64 | Three /32 | Four /32 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 560 | 165 | 139 | 11 | 1 | 0 |
| Last | 536 | 162 | 136 | 12 | 1 | 0 |
| Shuffle | 538 | 163 | 138 | 11 | 1 | 0 |
| Rotated shuffle | 540 | 159 | 136 | 11 | 1 | 0 |

All required addresses must appear. Old includes additional hits
beyond the raw 580, First uses one question per target. Raw exhaustive
counts were 580, 171, 146, 13, one and zero respectively. Multi-source
evidence is still a weakness even with the exhaustive reference.

## Storage, scores and verification

| Order | Raw file bytes | Six-bit file bytes | Six-bit build + lookup scores |
|---|---:|---:|---:|
| Original | 423,575,600 | 96,961,208 | 88,087,527 |
| Last | 423,622,872 | 97,002,096 | 87,947,358 |
| Shuffle | 423,590,032 | 96,970,368 | 88,661,343 |
| Rotated shuffle | 423,625,408 | 96,997,088 | 88,463,503 |

Each packed image used about 22.9% of raw disk bytes including
76,021,760 bytes for keys. Re-expansion adds 326,631,424 bytes.
Native allocation was 504,501,392 bytes. An explicit changed-order
ID map adds 1,048,576 bytes. Source data and cues take 20,781,571 and
2,869,248 bytes separately. Archived per-order traces took 6.51–6.58 MB.
Lookup used 943,340 scores per order, 1,010 per query. Realized charges
were below 122,421,248 for the full scan. The loose worst-case bound
was 146,347,134. The four observed graph totals sum to 353,159,731
excluding exhaustive verification. No wall-clock speed claim follows.

The signed format reserved −32 and rounded nearest-even to ±31.
All 131,072 payloads were distinct. The minimum and mean decoding
cosines were 0.99868 and 0.99928. On the 1,024-key admission fixture
the graph retrieved 189/192 targets and one displaced target, against
186 and two for raw. The independent checks covered payloads, packed
round trips from standalone files, edge scores, insertion ledgers,
candidate traces, exact search, mapping and paired hit identities.
In summary.json QQ and QFlat use six bits, Four uses the earlier
four-bit graph. The viewer reads the two completed audits directly.
Offline browser checks verified 16 chart and cost views, 100 filters
and 19,140 query cells at desktop and mobile widths.

Use the earlier runs named in the [Makefile](Makefile). From here run
the following with a new output directory.

```sh
make setup check OUT=/tmp/six-new
make live replay score audit page OUT=/tmp/six-new
```
