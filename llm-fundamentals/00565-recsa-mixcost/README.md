# F565 · Measuring two searches through one final prediction

[Plan](../tasks/00553-recsa-mixcost.md) · [Checks](../tasks/00553-recsa-mixcost.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00565/001_mixcost/verified.json)
· [Timing records](/home/user/data/research/llm-fundamentals/exp_00565/001_mixcost/timings.json)
· [Compiled search](../dev/recsa_mixcost.cpp) · [Runner](../dev/recsa_mixcost.py)
· [Benchmark](../dev/recsa_mixcost_timing.py) · [CPU audit](../dev/audit565.py)
· Source `36cc5d37` · `exp/00565`

**Both the mixed search and compiled traversal passed.** Mix took
**115.8 ms per 128 questions** and saved **.024690 bits per subword**
over Recent, which took 14.4 ms. Mix had better predictions than
either full search alone. It took 12.46% more time than searching
just the full tree and 21.64% less time than the full lexical search.

If prediction quality is the priority, Wide had the highest savings,
**.027372 bits per subword**, at 168.8 ms. Using both indexes also
raises persistent storage and cold setup cost. These results apply
when a story resumes at a known time.

## A fair comparison of search budgets

Use the same two open [F542](../00542-recsa-calibration/README.md)
banks of 49,152 passages. Each of 3,072 stories has its earlier
128 subwords stored in one of the two banks. Both contain many
other passages and differ by a group of stories. Skip the next
96 subwords, show 96 and forecast 32. The resumption time is given.
The reader sees previous true answers after each prediction.

The tree groups earlier passages by content. It scores children of
promising nodes and keeps a beam of 29 or 64. At the last level
each active node leads to three records. The other index lists the
first 16 passages containing each subword with letters and adjacent
pair with a letter in either token. Visit the lists for the rarest
eight or 16 known clues, then score reached records using all shared
clues. Keep 16 finalists from each search.

| Policy | Beam | Tree node scores | Tree leaves | Lexical clues | Max posting visits |
|---|---:|---:|---:|---:|---:|
| Tree | 29 | 584 | 87 | — | — |
| Even | 64 | 1,150 | 192 | — | — |
| Lex | — | — | — | 8 | 128 |
| RareKeys | — | — | — | 16 | 256 |
| Mix | 29 | 584 | 87 | 8 | 128 |
| Wide | 64 | 1,150 | 192 | 16 | 256 |

Mix and Wide share a single query key across both searches.
Alternate results, starting with the tree, skip repeats and stop at
16 distinct proposals. All six policies use [F548](../00548-recsa-admitted/README.md)'s
705-parameter Found to choose two of the 16. As in
[F557](../00557-recsa-liverank/README.md), compute the two half keys
for just these 16 at query time. Exact is a diagnostic using Mix's
same nominees and selecting two by FP64 cosine.

Shared always weights the recent forecast and two passage-conditioned
forecasts from their fit to visible words. The weights update after
each true outcome. This costs 637 hidden positions and 352 vocabulary
projections per query. Recent, the no-search control, uses only its
own forecast at 127 positions and 32 projections.

## Predictions and costs

Use [F555](../00555-recsa-blendlist/README.md)'s paired forecast
evidence after matching its candidates, choices and per-target costs.
Savings are bits per predicted subword over Recent. Balanced averages
source-present and source-missing trials equally. In 16 and In two
count sources among the finalists and the chosen pair, out of 3,072.
Harmed is the number of missing-source continuations made more
expensive than Recent. The last column is measured here.

| Policy | In 16 | In two | Present | Missing | Balanced | Harmed | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tree | 1,062 | 928 | 0.031212 | 0.004568 | 0.017890 | 2,058 | 93.2 |
| Lex | 996 | 914 | 0.031217 | 0.003599 | 0.017408 | 2,118 | 103.9 |
| Even | 1,346 | 1,160 | 0.039209 | 0.004576 | 0.021893 | 2,089 | 102.9 |
| RareKeys | 1,295 | 1,155 | 0.041050 | 0.004573 | 0.022812 | 2,065 | 147.4 |
| Mix | 1,536 | 1,319 | 0.044610 | 0.004770 | 0.024690 | 2,066 | 115.8 |
| Wide | 1,769 | 1,474 | 0.048988 | 0.005756 | 0.027372 | 2,047 | 168.8 |
| Exact | 1,536 | 1,039 | 0.035225 | 0.004567 | 0.019896 | 2,075 | 100.2 |

Mix improved on Even by .002797 balanced bits per subword and on
RareKeys by .001878. Wide gained another .002682 over Mix. With the
same nominees, Found saved .004794 more than picking by cosine.
These are the original stories and readers. This timing study
provides no new independent evidence of generalization.

## Time for 128 questions

Use 64 questions from each bank without replacement, the same as
F557 with seed 5501. One warmup and ten rotating rounds. Each column
gives the median across rounds in milliseconds. Brackets give the
total range. The final column gives the median of paired ratios
against Recent. Timings include all input transfers and synchronized
GPU work on one RTX 4090. We checked for exclusive GPU compute at
each round boundary. Both searches ran serially on one AMD EPYC 7702P
CPU thread. Model loading, compilation and index creation are separate.

Key includes live F370 query encoding. Tree and Post cover the two
independent traversals. Merge alternates lists. Rank includes
records, half encodings as needed, features, selection and cosines.
Read scores the complete 32-subword target. NumPy variants use the
original F555 tree procedure. Both Mix variants have the same native
posting search.

| Method | Key | Tree | Post | Merge | Rank | Read | Total [range] | / Recent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recent | — | — | — | — | — | 14.35 | 14.4 [14.3, 14.5] | 1.00 |
| Tree | 2.41 | 9.71 | — | — | 17.29 | 63.85 | 93.2 [92.5, 94.1] | 6.51 |
| Lex | 2.26 | — | 20.98 | — | 16.82 | 63.54 | 103.9 [102.3, 107.0] | 7.24 |
| Even | 2.31 | 18.68 | — | — | 17.90 | 64.00 | 102.9 [102.1, 104.2] | 7.19 |
| RareKeys | 2.26 | — | 64.02 | — | 17.24 | 63.84 | 147.4 [146.1, 148.5] | 10.29 |
| Mix | 2.27 | 9.66 | 20.95 | 0.98 | 17.71 | 64.03 | 115.8 [114.9, 204.9] | 8.06 |
| Wide | 2.29 | 18.50 | 64.29 | 1.10 | 18.65 | 64.12 | 168.8 [166.5, 170.0] | 11.81 |
| NumPyEven | 2.33 | 52.02 | — | — | 19.40 | 64.28 | 138.1 [134.2, 139.4] | 9.63 |
| NumPyMix | 2.26 | 26.71 | 20.99 | 0.96 | 18.41 | 63.94 | 133.4 [130.0, 135.1] | 9.33 |
| Exact | 2.42 | 9.62 | 20.97 | 0.98 | 1.73 | 64.31 | 100.2 [96.8, 100.9] | 6.97 |

| Paired total time ratio | Limit | Measured |
|---|---:|---:|
| Mix / Even | 1.25 | 1.1246 |
| Mix / RareKeys | 1.25 | .7836 |
| Mix / Wide | .95 | .6856 |
| Mix / NumPyMix, separate optimization check | .95 | .8656 |

The compiled tree traversal in Mix took 9.66 ms, compared with
26.71 ms for the NumPy traversal. The full pipeline saved 13.44%
and finished sooner in nine of ten rounds. One Mix trial took
204.9 ms. The measured list combination stage took 89.11 ms
in that round compared to a .98 ms median. We kept it. These
timings do not identify the cause.

Mix also scored fewer lexical candidates than a simple halving
would suggest. Across all 6,144 questions, eight clues led to
270,072 full candidate scans, including 1,685 fallback records.
With 16 clues there were 871,277 scans. The full tree needed
exactly twice the number of scores as the reduced tree. The
reader was the largest individual stage of Mix.

## Storage and setup

A bank uses 12 MiB of original text and 12 MiB of FP16 folded
keys. The tree adds 8.20 MiB of node summaries, addresses and
metadata, while the posting index adds 24.76 MiB including
frequencies and spare capacity. A tree alone takes **32.20 MiB**,
a lexical search alone takes **48.76 MiB**, and Mix, Wide or
Exact use **56.96 MiB**. The implementations share the original
text and keys, and the two traversals use the same underlying
nodes. These are per-method payload and container sizes, excluding
transient buffers, weights, allocator overhead and the benchmark's
reference copies.

| Bank | Folded keys, s | Tree setup, s | Posting setup, s |
|---|---:|---:|---:|
| 0 | .396 | 7.749 | .178 |
| 1 | .272 | 8.026 | .197 |

These are single cold observations from the existing token IDs.
Tree construction uses the original page builder, including a final
packing of node arrays. It was much more expensive than building
the postings. Only query timing used the reserved GPU window.

Found needs 4 KiB of record text, 4 KiB of folded keys and 8 KiB
of temporary half keys per query before conversion. Recomputing
the halves costs 32 encodings of 64 subwords per query. It avoids
24 MiB of additional persistent vectors per bank. The query encoder
uses F557's usual padding of 64 queries to 512. The reader runs
32 rows per batch. These timings describe batch scoring at known
resumptions. They exclude new arrivals, retrieval triggers and
single-token generation.

## Exact decisions and verification

The compiled traversal expands FP16 components only for visited
nodes and records, using F16C and AVX2 and accumulating in FP64.
It retains the earlier child on internal ties and the smaller address
at the leaves. The posting path uses F550's native containers and
exact integer weight sums. It partially sorts only the top 16
after evaluating every reached candidate. Alternate lists and
rank them in the same order as the original reader. The CPU code
uses g++ 13.3, C++17 and no fast math or fused contractions.
The vector reduction can differ in rounding from NumPy. The
agreement claim concerns actual visited IDs and ranks.

Pilot checks covered 32 real questions per bank, a damaged
combination and a synthetic tree where every score tied. Both
traversals agreed in visited order and final choices. On all
6,144 bank questions the original and compiled traversals visited
the same records in the same order at both beam widths. Both
posting budgets reproduced the seven counters, nominees and
ranking inputs. All measured and replayed answer costs matched the
original costs exactly, inside the specified 2 × 10⁻¹¹ tolerance.

A fresh process reproduced choices and per-target costs, reusing
the timed observations. Independent CPU replay reconstructed the
beams, candidate sets, overlap and comparator scores, compared
reader costs with the archived forecasts and checked workload,
timing arithmetic and paired decisions. Both development suites
passed.

Use the [Makefile](Makefile) with a fresh `OUT`, pinned inputs
under `DATA` and a CPU supporting AVX2 and F16C. Run
`make test preflight`, check admission, then `make run verify`. All models
remained frozen. The closed exam stayed sealed.

**Next** measure how often to pay the extra lookup and reader cost
when the resumption time is unknown. [F567](../00567-recsa-tape/README.md)
did not establish specific passage gains on uninterrupted text
with its reader. Test gains against both using the recent prompt
alone and reading equally costly displaced memories.
